use super::anthropic::{count_tokens_on, counted_ref, relay_anthropic_messages};
use super::backend::would_use_mlx;
use super::hybrid::{request_pin, with_hybrid_fallback};
use super::openai::{
    apply_default_repeat_penalty, decode_f32s, encode_f32s, forward_openai_request, handle_tts,
    proxy_openai_generation_to, DEFAULT_TRANSCRIPTION_PROMPT,
};
use super::refusal::{explain_missing_route, unsupported_on_wire};
use super::responses::{remote_responses, RESPONSES_INPUT_TOKENS_ROUTE, RESPONSES_ROUTE};
use super::sched::{reap_idle_models_once, DEFAULT_KEEP_ALIVE};
use super::stream::stream_ollama;
#[cfg(unix)]
use super::test_support::running_container_fixture;
use super::test_support::{
    claim_running, headers_with, ledger_of, mock_peer, multipart_parts, multipart_upload, node,
    remote_target, remote_target_on, rendered_registry, running_model_fixture,
    running_model_fixture_with_engine, serve_router, serve_router_with, shell_token_protocol,
    test_inner, test_state, test_state_at, test_state_with_budget, ws_upgrade, HOSTED, PAIR,
    SHELL_TOKEN,
};
use super::*;
use crate::reasoning::EFFORT_BUDGET_MESSAGE;
use crate::wire::ollama::fold_ollama_lines;

/// The diffusion and speech workers re-resolve the reference they are
/// handed, so `resolve_target` passes them the digest-pinned spelling
/// `verify_layers_found` returned; the argv must carry it untouched,
/// or a tag repointed after the parent's check would load unverified.
#[test]
fn mediagen_worker_argv_carries_the_pinned_reference_verbatim() {
    let pinned = "example.com/ai/model:q4@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    assert_eq!(
        mediagen_backend_args(pinned, 8_123),
        ["serve", pinned, "--port", "8123"]
    );
}

/// The help is for users, who cannot look up a name in the source.
#[test]
fn serve_help_names_no_code() {
    let mut cmd = ServeArgs::augment_args(clap::Command::new("serve"));
    let help = cmd.render_long_help().to_string();
    assert!(!help.contains("::"), "{help}");
}

#[test]
fn detached_serve_forwards_configuration_without_detaching_the_child() {
    let args = ServeArgs {
        model: Some("docker.io/ai/model:latest".into()),
        detach: true,
        runtime: Runtime::Path,
        no_hardened: false,
        llama_cpp_version: Some("b1234".into()),
        vllm_version: None,
        vllm_image: Some("example/vllm:1".into()),
        sglang_version: Some("v0.5".into()),
        pull_only: false,
        defer_runtime: false,
        port: None,
        host: "127.0.0.1".parse().unwrap(),
    };
    assert_eq!(
        args.detached_child_args(),
        [
            "--runtime",
            "path",
            "--llama-cpp-version",
            "b1234",
            "--vllm-image",
            "example/vllm:1",
            "--sglang-version",
            "v0.5",
        ]
    );
}

/// Hardening is on unless `--no-hardened` asks otherwise, and a detached
/// daemon gets the opt-out forwarded like `--runtime`.
#[test]
fn hardened_is_on_by_default_and_the_opt_out_reaches_the_detached_child() {
    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: ServeArgs,
    }
    let parse = |argv: &[&str]| {
        <Cli as clap::Parser>::try_parse_from(["serve"].iter().chain(argv))
            .map(|c| c.args)
            .expect("serve args parse")
    };
    let on = parse(&[]);
    assert!(!on.no_hardened);
    assert!(test_state().0.hardened);
    assert_eq!(on.detached_child_args(), ["--runtime", "auto"]);
    let off = parse(&["--no-hardened"]);
    assert!(off.no_hardened);
    assert_eq!(
        off.detached_child_args(),
        ["--runtime", "auto", "--no-hardened"]
    );
}

/// `--defer-runtime` parses, is hidden from `--help`, and conflicts with the options that need the runtime first.
#[test]
fn defer_runtime_parses_stays_hidden_and_excludes_what_needs_the_runtime() {
    use clap::{CommandFactory, Parser};
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: ServeArgs,
    }
    let parse = |argv: &[&str]| Cli::try_parse_from(["serve"].iter().chain(argv));
    assert!(!parse(&[]).unwrap().args.defer_runtime);
    let deferred = parse(&["--defer-runtime"]).unwrap().args;
    assert!(deferred.defer_runtime);
    assert_eq!(deferred.detached_child_args(), ["--runtime", "auto"]);
    assert!(parse(&["--defer-runtime", "--pull-only"]).is_err());
    assert!(parse(&["--defer-runtime", "--detach"]).is_err());
    let help = Cli::command().render_long_help().to_string();
    assert!(!help.contains("defer-runtime"), "{help}");
}

/// `llmman serve --help` lists the environment variables users set most,
/// as docs/configuration.md documents them.
#[test]
fn help_lists_the_documented_environment_variables() {
    use clap::{Args, Command};
    let help = ServeArgs::augment_args(Command::new("serve"))
        .render_long_help()
        .to_string();
    let listed: Vec<&str> = help
        .lines()
        .skip_while(|line| *line != "Environment Variables:")
        .filter(|line| line.starts_with("      "))
        .flat_map(|line| line.trim_start().split("  ").next())
        .flat_map(|names| names.split(" / "))
        .collect();
    for name in [
        "LLMMAN_MODEL_DIRS",
        "LLMMAN_RANGE_STREAMS",
        "LLMMAN_SEARCH_PROVIDER",
        "LLMMAN_SEARCH_FETCH",
        "LLMMAN_SEARCH_<ID>_URL",
        "LLMMAN_TORRENT_LISTEN",
        "LLMMAN_TORRENT_SEED",
        "LLMMAN_TORRENT_DHT",
        "LLMMAN_VERIFY",
        "LLMMAN_VERIFY_SOURCES",
        "LLMMAN_VERIFY_LAYERS",
        "LLMMAN_PULL_PICKLE",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    ] {
        assert!(listed.contains(&name), "{name} is missing from {help}");
    }
}

/// `LLMMAN_NO_HARDENED` reads like `LLMMAN_NOHISTORY` (`yes` is set,
/// `off` and a blank are not), and either it or the flag turns the
/// hardening off. The value is injected: no process environment.
#[test]
fn hardened_from_turns_off_on_the_flag_or_the_variable() {
    for (no_hardened, env, expected) in [
        (false, None, true),
        (false, Some(""), true),
        (false, Some("0"), true),
        (false, Some("Off"), true),
        (false, Some("1"), false),
        (false, Some("yes"), false),
        (true, None, false),
        (true, Some("0"), false),
    ] {
        assert_eq!(
            hardened_from(no_hardened, env),
            expected,
            "--no-hardened={no_hardened} LLMMAN_NO_HARDENED={env:?}"
        );
    }
}

// -- pull/push progress relay -------------------------------------------

/// Regression test for tagless pulls losing their bar: the shim
/// must get the reference the daemon polls under, not the
/// tag-normalized one.
#[test]
fn ffi_pull_ref_is_the_polled_key_not_the_tag_normalized_ref() {
    assert_eq!(
        ffi_pull_ref("docker.io/ai/qwen3.8", "docker.io/ai/qwen3.8:latest"),
        "docker.io/ai/qwen3.8"
    );
    // An already-tagged reference classifies to itself.
    assert_eq!(
        ffi_pull_ref("docker.io/ai/qwen3.8:0.8b", "docker.io/ai/qwen3.8:0.8b"),
        "docker.io/ai/qwen3.8:0.8b"
    );
}

// -- request targets (local backend vs remote provider) -----------------

/// A local target must keep producing byte-for-byte the same loopback
/// URLs the `format!("http://127.0.0.1:{port}{path}")` calls this
/// replaced did — every existing route depends on it.
#[test]
fn a_local_target_addresses_loopback_unchanged() {
    let target = Target::Local(17434);
    assert_eq!(
        target.url("/v1/chat/completions"),
        "http://127.0.0.1:17434/v1/chat/completions"
    );
    assert_eq!(
        target.url("/v1/audio/transcriptions"),
        "http://127.0.0.1:17434/v1/audio/transcriptions"
    );
    assert_eq!(
        target.url("/v1/responses/input_tokens"),
        "http://127.0.0.1:17434/v1/responses/input_tokens"
    );
    assert!(!target.is_remote());
}

/// A remote target re-bases llmman's internal `/v1/...` route onto
/// whatever version segment the provider published, which is often not
/// `/v1` and sometimes absent — getting this wrong yields a doubled
/// `/v1/v1/` or a dropped path segment.
#[test]
fn a_remote_target_rebases_routes_onto_the_provider_url() {
    assert_eq!(
        remote_target("https://openrouter.ai/api/v1").url("/v1/chat/completions"),
        "https://openrouter.ai/api/v1/chat/completions"
    );
    assert_eq!(
        remote_target("https://generativelanguage.googleapis.com/v1beta/openai")
            .url("/v1/chat/completions"),
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    );
    assert_eq!(
        remote_target("https://api.perplexity.ai").url("/v1/chat/completions"),
        "https://api.perplexity.ai/chat/completions"
    );
    assert!(remote_target("https://example.invalid/v1").is_remote());
}

/// Both spellings the surfaces here accept, so a provider key reaches
/// an already-running daemon whichever integration sent it.
#[test]
fn client_api_key_reads_bearer_and_x_api_key() {
    let mut headers = HeaderMap::new();
    headers.insert("authorization", "Bearer sk-openai-style".parse().unwrap());
    assert_eq!(
        client_api_key(Some(&headers)),
        Some("sk-openai-style".to_string())
    );

    let mut headers = HeaderMap::new();
    headers.insert("x-api-key", "sk-anthropic-style".parse().unwrap());
    assert_eq!(
        client_api_key(Some(&headers)),
        Some("sk-anthropic-style".to_string())
    );

    // Authorization wins when a client sends both.
    let mut headers = HeaderMap::new();
    headers.insert("authorization", "Bearer sk-bearer".parse().unwrap());
    headers.insert("x-api-key", "sk-other".parse().unwrap());
    assert_eq!(
        client_api_key(Some(&headers)),
        Some("sk-bearer".to_string())
    );
}

/// `cmd::launch` gives locally-served integrations a placeholder key
/// because several refuse to start without one. Treating it as a real
/// credential would forward a meaningless token to a real provider
/// (which rejects it with an opaque 401) instead of falling back to
/// the daemon's own configured key.
#[test]
fn client_api_key_ignores_the_local_placeholder_and_empty_values() {
    for header in [
        "Bearer llmman",
        "Bearer no-key-required",
        "Bearer ollama-local",
        "Bearer ",
        "Bearer    ",
        "",
    ] {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", header.parse().unwrap());
        assert_eq!(
            client_api_key(Some(&headers)),
            None,
            "{header:?} was treated as a credential"
        );
    }

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-api-key",
        crate::providers::PLACEHOLDER_API_KEY.parse().unwrap(),
    );
    assert_eq!(client_api_key(Some(&headers)), None);

    assert_eq!(client_api_key(None), None);
    assert_eq!(client_api_key(Some(&HeaderMap::new())), None);
}

/// A malformed or non-bearer `Authorization` is not a key — llmman
/// must fall through to its own configured one rather than forwarding
/// something that was never a bearer token.
#[test]
fn client_api_key_ignores_non_bearer_authorization() {
    for header in ["Basic dXNlcjpwYXNz", "sk-no-scheme", "Bearer"] {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", header.parse().unwrap());
        assert_eq!(
            client_api_key(Some(&headers)),
            None,
            "{header:?} was treated as a bearer token"
        );
    }
}

/// RFC 7235 makes the scheme case-insensitive and clients do send
/// `bearer`. Matching one spelling silently drops a real key, and on
/// a daemon that won't use its own there is nothing to fall back to.
#[test]
fn client_api_key_accepts_any_spelling_of_bearer() {
    for header in ["Bearer sk-real", "bearer sk-real", "BEARER sk-real"] {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", header.parse().unwrap());
        assert_eq!(
            client_api_key(Some(&headers)),
            Some("sk-real".to_string()),
            "{header:?}"
        );
    }
}

/// Each header is judged on its own: an unusable `Authorization` must
/// not shadow a real `x-api-key`, which is exactly what a client that
/// hardcodes one and configures the other sends.
#[test]
fn client_api_key_falls_through_an_unusable_authorization() {
    for header in ["Bearer llmman", "Bearer ", "Basic dXNlcjpwYXNz"] {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", header.parse().unwrap());
        headers.insert("x-api-key", "sk-real".parse().unwrap());
        assert_eq!(
            client_api_key(Some(&headers)),
            Some("sk-real".to_string()),
            "{header:?} shadowed a real x-api-key"
        );
    }
}

/// OpenAI-wire-format does not mean every OpenAI route: `anthropic`
/// and `mistral` 404 on `/v1/responses` where `openai`, `groq` and
/// `openrouter` answer it. Codex uses only that route, so the bare
/// 404 it would otherwise show has to become an explanation.
#[tokio::test]
async fn a_providers_missing_responses_route_is_explained() {
    let remote = remote_target("https://example.invalid/v1");
    let not_found = (StatusCode::NOT_FOUND, "{}").into_response();
    let explained = explain_missing_route(&remote, "/v1/responses", not_found);
    assert_eq!(explained.status(), StatusCode::NOT_IMPLEMENTED);
    let body = axum::body::to_bytes(explained.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("mockprov"), "{body}");
    assert!(body.contains("Responses API"), "{body}");

    // The token-counting route is the same story.
    let counted = explain_missing_route(
        &remote,
        "/v1/responses/input_tokens",
        (StatusCode::NOT_FOUND, "{}").into_response(),
    );
    assert_eq!(counted.status(), StatusCode::NOT_IMPLEMENTED);

    // Everything else is relayed untouched. A 404 on another route is
    // an unknown model, not a missing API, and answering it with the
    // wrong explanation is worse than passing the provider's own.
    for (target, route, status) in [
        (&remote, "/v1/chat/completions", StatusCode::NOT_FOUND),
        (&remote, "/v1/embeddings", StatusCode::NOT_FOUND),
        (
            &Target::Local(17434),
            "/v1/responses",
            StatusCode::NOT_FOUND,
        ),
        (&remote, "/v1/responses", StatusCode::OK),
        (&remote, "/v1/responses", StatusCode::UNAUTHORIZED),
    ] {
        let resp = explain_missing_route(target, route, (status, "{}").into_response());
        assert_eq!(resp.status(), status, "{route} {status}");
    }
}

/// A fake provider for `remote_responses`: `/v1/responses` answers
/// with `native`, `/v1/chat/completions` streams one "OK" reply.
async fn fake_provider(native: StatusCode) -> String {
    let chat = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n\
         data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
         data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n\
         data: [DONE]\n\n";
    fake_provider_with_chat(native, chat).await
}

async fn fake_provider_with_chat(native: StatusCode, chat: &'static str) -> String {
    use axum::routing::post;
    let app = Router::new()
        .route(
            "/v1/responses",
            post(move || async move {
                (
                    native,
                    [("x-provider", "native")],
                    r#"{"error":{"message":"native"}}"#,
                )
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move || async move { ([("content-type", "text/event-stream")], chat) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}/v1")
}

async fn call_remote_responses_target(
    target: Target,
    stream: bool,
) -> (StatusCode, HeaderMap, String) {
    let state = test_state();
    let req = serde_json::json!({ "model": "mock-model", "input": "hi", "stream": stream });
    let resp = remote_responses(
        &state.0.client,
        &target,
        &HeaderMap::new(),
        req,
        None,
        ActivityGuard::new(&state, "m"),
        "llmman.provider/mockprov/mock-model".to_string(),
    )
    .await
    .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, headers, String::from_utf8_lossy(&body).into_owned())
}

async fn call_remote_responses(base_url: &str, stream: bool) -> (StatusCode, HeaderMap, String) {
    call_remote_responses_target(remote_target(base_url), stream).await
}

/// Truncated text can still be displayed, but a tool call can end in
/// the middle of a JSON string.
#[tokio::test]
async fn translated_responses_report_a_truncated_tool_call() {
    let chat = r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"weather","arguments":"{}"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Pra"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}

data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}

data: [DONE]

"#;
    let base = fake_provider_with_chat(StatusCode::NOT_FOUND, chat).await;
    for stream in [false, true] {
        let (status, _, body) = call_remote_responses(&base, stream).await;
        assert_eq!(status, StatusCode::OK);
        let response: serde_json::Value = if stream {
            let events = sse_payloads(&body);
            let last = events.last().unwrap();
            assert_eq!(last["type"], "response.incomplete");
            last["response"].clone()
        } else {
            serde_json::from_str(&body).unwrap()
        };
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(response["output"][0]["status"], "completed");
        assert_eq!(response["output"][1]["status"], "incomplete");
        assert_eq!(response["output"][1]["arguments"], r#"{"city":"Pra"#);
        assert_eq!(response["usage"]["total_tokens"], 4);
    }
}

/// The provider's own answer on `/v1/responses` decides: a missing or
/// broken route falls back to a chat completion translated both ways,
/// anything else is relayed as it came.
#[tokio::test]
async fn remote_responses_falls_back_only_on_a_missing_or_broken_route() {
    for native in [StatusCode::NOT_FOUND] {
        let base = fake_provider(native).await;
        let (status, headers, body) = call_remote_responses(&base, true).await;
        assert_eq!(status, StatusCode::OK, "{native}");
        assert_eq!(headers["content-type"], "text/event-stream");
        assert!(body.contains("event: response.created"), "{body}");
        assert!(body.contains("\"delta\":\"OK\""), "{body}");
        assert!(body.contains("event: response.completed"), "{body}");
        assert!(
            body.contains("\"model\":\"llmman.provider/mockprov/mock-model\""),
            "{body}"
        );

        let (status, headers, body) = call_remote_responses(&base, false).await;
        assert_eq!(status, StatusCode::OK, "{native}");
        assert_eq!(headers["content-type"], "application/json");
        let response: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"][0]["content"][0]["text"], "OK");
        assert_eq!(response["usage"]["total_tokens"], 4);
    }

    for native in [
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::BAD_GATEWAY,
        StatusCode::SERVICE_UNAVAILABLE,
    ] {
        let base = fake_provider(native).await;
        let target = Target::Remote(Arc::new(RemoteTarget {
            provider: "opencode".into(),
            base_url: base,
            wire: Wire::OpenAi,
            model: "mock-model".into(),
            max_output: None,
            cost: None,
            credential: Some(crate::credentials::Resolved::from_key(
                "sk-test".into(),
                "test",
            )),
            auth: Default::default(),
            session: None,
        }));
        let (status, headers, body) = call_remote_responses_target(target, true).await;
        assert_eq!(status, StatusCode::OK, "{native}");
        assert_eq!(headers["content-type"], "text/event-stream");
        assert!(body.contains("event: response.completed"), "{body}");
    }

    for native in [
        StatusCode::OK,
        StatusCode::UNAUTHORIZED,
        StatusCode::TOO_MANY_REQUESTS,
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::BAD_GATEWAY,
        StatusCode::SERVICE_UNAVAILABLE,
    ] {
        let base = fake_provider(native).await;
        let (status, headers, body) = call_remote_responses(&base, true).await;
        assert_eq!(status, native);
        assert!(body.contains("\"native\""), "{native}: {body}");
        // Relayed whole or re-streamed line by line, the provider's
        // own headers reach the client either way.
        assert!(headers.contains_key("x-provider"), "{native}");
    }
}

/// Starts a stand-in llama-server and returns its port and the last request
/// it received.
async fn fake_local_chat() -> (u16, Arc<std::sync::Mutex<Option<serde_json::Value>>>) {
    use axum::routing::post;
    let seen = Arc::new(std::sync::Mutex::new(None));
    let seen_by_engine = seen.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<serde_json::Value>| {
            let seen_by_engine = seen_by_engine.clone();
            async move {
                *seen_by_engine.lock().unwrap() = Some(body);
                (
                    [("content-type", "text/event-stream")],
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"muse_write_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}]},\"finish_reason\":null}]}\n\n\
                     data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n\
                     data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n\
                     data: [DONE]\n\n",
                )
            }
        }),
    );
    let counted_by_engine = seen.clone();
    let app = app.route(
        CHAT_INPUT_TOKENS_ROUTE,
        post(move |Json(body): Json<serde_json::Value>| {
            *counted_by_engine.lock().unwrap() = Some(body);
            async {
                Json(serde_json::json!({"input_tokens": 356, "object": "response.input_tokens"}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, seen)
}

/// A local `/v1/responses` request reaches the engine as a chat completion,
/// with the three things llama-server's own route breaks on: a `namespace`
/// tool, a `reasoning` item without `content`, and streamed events that
/// need a `sequence_number`. The engine's own settings come along.
#[tokio::test]
async fn a_local_responses_request_is_translated_to_a_chat_completion() {
    let req = serde_json::json!({
        "model": "qwen3.5:0.8b",
        "stream": true,
        "repeat_penalty": 1.3,
        "top_k": 20,
        "reasoning_budget_tokens": 64,
        "reasoning": {"effort": "none"},
        "store": false,
        "instructions": "You are Muse Code.",
        "tools": [{
            "type": "namespace",
            "name": "muse",
            "description": "Muse Code tool set.",
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
                {"type": "function", "name": "write_file", "parameters": {"type": "object"}}
            ]
        }],
        "input": [
            {"type": "message", "role": "developer", "content": "Work in /tmp."},
            {"type": "message", "role": "user", "content": "write a.txt"},
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "", "summary": []},
            {"type": "function_call", "call_id": "call_0", "name": "write_file", "namespace": "muse", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_0", "output": "wrote 0 bytes"}
        ]
    });
    let (port, seen) = fake_local_chat().await;
    let state = test_state();
    let resp = proxy_openai_generation_to(
        &state,
        &HeaderMap::new(),
        req,
        RESPONSES_ROUTE,
        "qwen3.5:0.8b",
        "qwen3.5:0.8b".to_string(),
        Target::Local(port),
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);

    let sent = seen.lock().unwrap().clone().expect("the engine was asked");
    let offered: Vec<&str> = sent["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(offered, ["muse_read_file", "muse_write_file"]);
    let messages = sent["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool"], "{sent:#}");
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["name"],
        "muse_write_file"
    );
    assert_eq!(sent["repeat_penalty"], 1.3);
    assert_eq!(sent["top_k"], 20);
    assert_eq!(sent["reasoning_budget_tokens"], 64);
    assert_eq!(sent["chat_template_kwargs"]["enable_thinking"], false);
    assert!(sent.get("store").is_none(), "{sent:#}");
    assert!(sent.get("input").is_none(), "{sent:#}");

    let events: Vec<serde_json::Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let numbers: Vec<u64> = events
        .iter()
        .map(|e| e["sequence_number"].as_u64().expect("numbered"))
        .collect();
    assert_eq!(numbers, (0..events.len() as u64).collect::<Vec<_>>());
    let call = events
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call")
        .expect("a function_call item");
    assert_eq!(call["item"]["name"], "write_file", "{body}");
    assert_eq!(call["item"]["namespace"], "muse", "{body}");
    assert_eq!(call["item"]["arguments"], r#"{"path":"a.txt"}"#);
}

#[tokio::test]
async fn a_local_input_tokens_count_uses_the_translated_chat_completion() {
    let req = serde_json::json!({
        "model": "qwen3.5:0.8b",
        "reasoning": {"effort": "none"},
        "instructions": "You are Muse Code.",
        "tools": [{
            "type": "namespace",
            "name": "muse",
            "description": "Muse Code tool set.",
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
                {"type": "function", "name": "write_file", "parameters": {"type": "object"}}
            ]
        }],
        "input": [
            {"type": "message", "role": "developer", "content": "Work in /tmp."},
            {"type": "message", "role": "user", "content": "write a.txt"}
        ]
    });
    let (port, counted) = fake_local_chat().await;
    let state = test_state();
    let resp = forward_openai_request(
        &state,
        &headers_with(&[("content-type", "application/json")]),
        req,
        Target::Local(port),
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
        None,
        RESPONSES_INPUT_TOKENS_ROUTE,
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"input_tokens": 356, "object": "response.input_tokens"})
    );

    let sent = counted
        .lock()
        .unwrap()
        .clone()
        .expect("the engine was asked");
    let offered: Vec<&str> = sent["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(offered, ["muse_read_file", "muse_write_file"]);
    let roles: Vec<&str> = sent["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user"], "{sent:#}");
    assert_eq!(sent["chat_template_kwargs"]["enable_thinking"], false);
    assert!(sent.get("input").is_none(), "{sent:#}");
}

/// A local engine's error reaches the client with its own status, headers
/// and body, as the passthrough routes relay it.
#[tokio::test]
async fn a_local_engines_error_keeps_its_status_and_retry_after() {
    use axum::routing::post;
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [("retry-after", "3"), ("content-type", "application/json")],
                r#"{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}"#,
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let state = test_state();
    let resp = proxy_openai_generation_to(
        &state,
        &HeaderMap::new(),
        serde_json::json!({ "model": "qwen3.5:0.8b", "input": "hi", "stream": true }),
        RESPONSES_ROUTE,
        "qwen3.5:0.8b",
        "qwen3.5:0.8b".to_string(),
        Target::Local(port),
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers()["retry-after"], "3");
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&body).contains("Loading model"));
}

/// Nothing is stored to resolve `previous_response_id` against, so a local
/// request naming one is refused before the engine is asked.
#[tokio::test]
async fn a_local_responses_request_with_a_previous_response_id_is_refused() {
    let (port, seen) = fake_local_chat().await;
    let state = test_state();
    let req = serde_json::json!({
        "model": "qwen3.5:0.8b",
        "input": "and then?",
        "previous_response_id": "resp_1"
    });
    let Err(err) = proxy_openai_generation_to(
        &state,
        &HeaderMap::new(),
        req,
        RESPONSES_ROUTE,
        "qwen3.5:0.8b",
        "qwen3.5:0.8b".to_string(),
        Target::Local(port),
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
    )
    .await
    else {
        panic!("previous_response_id was accepted");
    };
    assert_eq!(err.1, StatusCode::BAD_REQUEST);
    assert!(format!("{:#}", err.0).contains("previous_response_id"));
    assert!(seen.lock().unwrap().is_none(), "the engine was asked");
}

/// A peer daemon translates for its own engine, so it receives a generation
/// and a token count exactly as the client sent them.
#[tokio::test]
async fn a_peer_gets_a_responses_request_as_sent() {
    let (origin, seen) = mock_peer(node(0, &[], &[])).await;
    let state = test_state();
    let req = serde_json::json!({
        "model": "qwen3.5:0.8b",
        "input": "hi",
        "tools": [{
            "type": "namespace",
            "name": "muse",
            "tools": [{"type": "function", "name": "read_file"}]
        }]
    });
    let target = Target::Peer(Arc::new(PeerTarget {
        origin,
        api_key: None,
    }));
    proxy_openai_generation_to(
        &state,
        &HeaderMap::new(),
        req.clone(),
        RESPONSES_ROUTE,
        "qwen3.5:0.8b",
        "qwen3.5:0.8b".to_string(),
        target.clone(),
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    forward_openai_request(
        &state,
        &HeaderMap::new(),
        req,
        target,
        ActivityGuard::new(&state, "qwen3.5:0.8b"),
        None,
        RESPONSES_INPUT_TOKENS_ROUTE,
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    let seen = seen.lock().await;
    let paths: Vec<&str> = seen.iter().map(|(path, _, _)| path.as_str()).collect();
    assert_eq!(paths, [RESPONSES_ROUTE, RESPONSES_INPUT_TOKENS_ROUTE]);
    for (_, _, body) in seen.iter() {
        let body: serde_json::Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["tools"][0]["type"], "namespace", "{body:#}");
        assert!(body.get("messages").is_none(), "{body:#}");
    }
}

/// A page the user merely visits can POST here — CORS gates reading
/// the reply, not sending a "simple" request, and these handlers
/// never check `Content-Type`. It must not be able to spend the key
/// in the daemon's environment; not seeing the answer is no comfort
/// once the money is gone.
#[test]
fn only_a_browser_acting_for_another_site_is_refused_the_daemons_key() {
    for site in ["cross-site", "same-site", "Cross-Site", " cross-site "] {
        let mut headers = HeaderMap::new();
        headers.insert("sec-fetch-site", site.parse().unwrap());
        assert!(is_cross_site(Some(&headers)), "{site:?}");
    }
    // llmman's own web UI, and a typed URL.
    for site in ["same-origin", "none"] {
        let mut headers = HeaderMap::new();
        headers.insert("sec-fetch-site", site.parse().unwrap());
        assert!(!is_cross_site(Some(&headers)), "{site:?}");
    }
    // A CLI integration sends no such header, which is the whole
    // reason this can gate on it without breaking them.
    assert!(!is_cross_site(Some(&HeaderMap::new())));
    assert!(!is_cross_site(None));
}

/// The key is the one field of a remote target that must never reach
/// a log line, so it cannot be reachable through `Debug` either.
#[test]
fn a_remote_targets_debug_output_omits_the_key() {
    let rendered = format!("{:?}", remote_target("https://example.invalid/v1"));
    assert!(!rendered.contains("sk-test"), "{rendered}");
    assert!(rendered.contains("mockprov"), "{rendered}");
}

/// `repeat_penalty` is a llama.cpp extension. A local backend wants
/// llmman's default; a provider rejects the request over it.
#[test]
fn repeat_penalty_is_local_only() {
    assert!(repeat_penalty_applies(&Target::Local(17434)));
    assert!(!repeat_penalty_applies(&remote_target(
        "https://example.invalid/v1"
    )));
}

/// A bad provider key must reach the user as the 401 it is. Burying
/// it in llmman's blanket 500 is what makes "check your key" look
/// like "llmman is broken" — while a local backend, whose failures
/// really are llmman's own, keeps the 500 it always returned (bar a 400).
#[test]
fn a_providers_own_status_is_not_buried_in_a_500() {
    let remote = remote_target("https://example.invalid/v1");
    assert_eq!(
        remote_status(&remote, StatusCode::UNAUTHORIZED),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        remote_status(&remote, StatusCode::TOO_MANY_REQUESTS),
        StatusCode::TOO_MANY_REQUESTS
    );
    // Not the caller's fault, and not llmman's either.
    assert_eq!(
        remote_status(&remote, StatusCode::BAD_GATEWAY),
        StatusCode::BAD_GATEWAY
    );
    assert_eq!(
        remote_status(&remote, StatusCode::INTERNAL_SERVER_ERROR),
        StatusCode::BAD_GATEWAY
    );

    let local = Target::Local(17434);
    for upstream in [StatusCode::UNAUTHORIZED, StatusCode::INTERNAL_SERVER_ERROR] {
        assert_eq!(
            remote_status(&local, upstream),
            StatusCode::INTERNAL_SERVER_ERROR,
            "a local backend's status changed"
        );
    }
    // Except a request it refuses.
    assert_eq!(
        remote_status(&local, StatusCode::BAD_REQUEST),
        StatusCode::BAD_REQUEST
    );

    // And the message says which of the two failed, without the key.
    assert_eq!(local.describe(), "inference backend");
    assert_eq!(remote.describe(), "provider mockprov");
}

/// What a provider actually receives, checked against a real HTTP
/// server rather than inferred from the pieces: the route re-based
/// onto its own base URL, the bearer token, the model under the id it
/// knows, and no llama.cpp-only field for it to reject.
#[tokio::test]
async fn a_remote_request_reaches_the_provider_as_plain_openai() {
    let seen = Arc::new(tokio::sync::Mutex::new(None));
    let captured = seen.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|headers: HeaderMap, body: Bytes| async move {
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let auth = headers["authorization"].to_str().unwrap().to_string();
            *captured.lock().await = Some((auth, body));
            ([("content-type", "application/json")], "{}")
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    // `/v1` on the base and `/v1/...` on the route must not double up.
    let target = remote_target(&format!("http://127.0.0.1:{}/v1", addr.port()));
    let mut req = OAIChatRequest {
        model: "mock-model".into(),
        stream: false,
        repeat_penalty: Some(1.1),
        top_k: Some(40),
        min_p: Some(0.05),
        chat_template_kwargs: Some(serde_json::json!({ "enable_thinking": true })),
        ..Default::default()
    };
    let _body = post_chat(&Client::new(), &target, &mut req).await.unwrap();

    let (auth, body) = seen.lock().await.take().expect("provider was not called");
    assert_eq!(auth, "Bearer sk-test");
    assert_eq!(body["model"], "mock-model");
    for field in ["repeat_penalty", "top_k", "min_p", "chat_template_kwargs"] {
        assert!(
            body.get(field).is_none(),
            "llama.cpp-only field {field} sent to a provider: {body}"
        );
    }
    // A bare `think: true` says nothing to an OpenAI provider.
    assert!(body.get("reasoning_effort").is_none(), "{body}");
}

/// A provider is asked for JSON in the prompt too; a local engine and a peer
/// get the messages as written.
#[tokio::test]
async fn post_chat_asks_only_a_provider_for_json() {
    let (origin, seen) = mock_peer(node(0, &[], &[])).await;
    let port = origin.rsplit(':').next().unwrap().parse().unwrap();
    for (target, messages) in [
        (remote_target(&format!("{origin}/v1")), 2),
        (Target::Local(port), 1),
        (aggregation::target(&test_state(), origin.clone()), 1),
    ] {
        let mut req = OAIChatRequest {
            messages: vec![OAIMessage::text("user", "List three colors")],
            response_format: Some(serde_json::json!({ "type": "json_object" })),
            ..Default::default()
        };
        let _body = post_chat(&Client::new(), &target, &mut req).await.unwrap();
        let (_, _, body) = seen.lock().await.pop().unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["messages"].as_array().unwrap().len(),
            messages,
            "{body}"
        );
        assert_eq!(body["response_format"]["type"], "json_object");
    }
}

/// A mock Messages API: records requests, answers `/v1/messages` with
/// `reply`, 404s everything else.
async fn mock_anthropic(
    reply: &'static str,
) -> (
    String,
    Arc<tokio::sync::Mutex<Vec<(String, HeaderMap, serde_json::Value)>>>,
) {
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let captured = seen.clone();
    let app = Router::new()
        .route(
            "/v1/messages",
            post(move |headers: HeaderMap, body: Bytes| async move {
                let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                captured
                    .lock()
                    .await
                    .push(("/v1/messages".to_string(), headers, body));
                (
                    [
                        ("content-type", "text/event-stream"),
                        ("request-id", "req_mock"),
                    ],
                    reply,
                )
            }),
        )
        .fallback(|req: Request| async move {
            (
                StatusCode::NOT_FOUND,
                format!("no such route: {}", req.uri().path()),
            )
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!(
        "http://127.0.0.1:{}/v1",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (base, seen)
}

const MOCK_MESSAGES_STREAM: &str = "event: message_start\n\
        data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-x\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n\
        event: content_block_start\n\
        data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
        event: content_block_delta\n\
        data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi there\"}}\n\n\
        event: message_delta\n\
        data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n\
        event: message_stop\n\
        data: {\"type\":\"message_stop\"}\n\n";

/// An Anthropic-wire provider gets `/v1/messages`, `x-api-key`, the
/// version header and a Messages body; what comes back is the
/// chat-completion SSE every consumer here reads.
#[tokio::test]
async fn a_typed_request_to_an_anthropic_provider_speaks_messages() {
    let (base, seen) = mock_anthropic(MOCK_MESSAGES_STREAM).await;
    let target = remote_target_on(&base, Wire::Anthropic);
    let mut req = OAIChatRequest {
        model: "mock-model".into(),
        messages: vec![
            OAIMessage::text("system", "be brief"),
            OAIMessage::text("user", "hello"),
        ],
        stream: true,
        repeat_penalty: Some(1.1),
        ..Default::default()
    };
    let body = post_chat(&Client::new(), &target, &mut req).await.unwrap();
    let lines: Vec<String> = bytes_to_lines(body).collect().await;

    let calls = seen.lock().await;
    let (path, headers, sent) = &calls[0];
    assert_eq!(path, "/v1/messages");
    assert_eq!(headers["x-api-key"], "sk-test");
    assert_eq!(
        headers["anthropic-version"],
        crate::wire::anthropic::VERSION
    );
    assert!(
        headers.get("authorization").is_none(),
        "bearer sent to Anthropic"
    );
    assert_eq!(sent["model"], "mock-model");
    assert_eq!(sent["system"][0]["text"], "be brief");
    assert_eq!(sent["messages"][0]["role"], "user");
    assert_eq!(sent["messages"][0]["content"][0]["text"], "hello");
    // Prompt caching on by default; no thinking, so no beta header.
    assert_eq!(sent["system"][0]["cache_control"]["type"], "ephemeral");
    assert!(headers.get("anthropic-beta").is_none());
    assert_eq!(
        sent["max_tokens"],
        crate::wire::anthropic::DEFAULT_MAX_TOKENS
    );
    assert_eq!(sent["stream"], true);
    assert!(sent.get("repeat_penalty").is_none(), "{sent}");

    // Decoded exactly as a llama-server stream would be.
    let fold = fold_ollama_lines(lines);
    assert_eq!(fold.content, "hi there");
    assert!(fold.done);
}

/// A `stream: false` caller gets one object, folded from the stream
/// the provider was asked for regardless.
#[tokio::test]
async fn a_non_streaming_request_to_an_anthropic_provider_is_folded() {
    let (base, seen) = mock_anthropic(MOCK_MESSAGES_STREAM).await;
    let target = remote_target_on(&base, Wire::Anthropic);
    let req = serde_json::json!({
        "model": "mock-model",
        "messages": [{ "role": "user", "content": "hello" }],
        "stream": false
    });
    let upstream = send_chat_completion(
        &Client::new(),
        &target,
        &req,
        "llmman.provider/mockprov/mock-model",
    )
    .await
    .unwrap();
    assert_eq!(upstream.status, StatusCode::OK);
    assert_eq!(upstream.headers["content-type"], "application/json");
    assert!(upstream.headers.get("content-length").is_none());
    // The provider's own headers survive translation.
    assert_eq!(upstream.headers["request-id"], "req_mock");
    let body: serde_json::Value = serde_json::from_str(&upstream.text().await).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "llmman.provider/mockprov/mock-model");
    assert_eq!(body["choices"][0]["message"]["content"], "hi there");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["total_tokens"], 5);
    assert_eq!(seen.lock().await[0].2["stream"], true);
}

/// `max_tokens` is clamped to the catalog's ceiling; without one it
/// passes as asked.
#[tokio::test]
async fn max_tokens_is_clamped_to_the_catalogs_ceiling_for_an_anthropic_provider() {
    let (base, seen) = mock_anthropic(MOCK_MESSAGES_STREAM).await;
    let capped = Target::Remote(Arc::new(RemoteTarget {
        provider: "mockprov".into(),
        base_url: base.clone(),
        wire: Wire::Anthropic,
        model: "mock-model".into(),
        max_output: Some(64_000),
        cost: None,
        credential: Some(crate::credentials::Resolved::from_key(
            "sk-test".into(),
            "test",
        )),
        auth: Default::default(),
        session: None,
    }));
    let send = |target: &Target, req: serde_json::Value| {
        let target = target.clone();
        async move {
            send_chat_completion(&Client::new(), &target, &req, "m")
                .await
                .unwrap()
        }
    };
    let ask = |max_tokens: u64| {
        serde_json::json!({
            "model": "mock-model",
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": max_tokens
        })
    };
    send(&capped, ask(65_535)).await;
    send(&capped, ask(1_000)).await;
    send(&remote_target_on(&base, Wire::Anthropic), ask(65_535)).await;
    let calls = seen.lock().await;
    assert_eq!(calls[0].2["max_tokens"], 64_000);
    assert_eq!(calls[1].2["max_tokens"], 1_000);
    assert_eq!(calls[2].2["max_tokens"], 65_535);
}

/// `reasoning_effort` reaches Sonnet 5 as adaptive thinking and effort
/// without a beta, and an older Claude as the budget with it.
#[tokio::test]
async fn a_thinking_level_reaches_each_claude_in_its_own_form() {
    let (base, seen) = mock_anthropic(MOCK_MESSAGES_STREAM).await;
    for (model, effort) in [
        ("claude-sonnet-5", "high"),
        ("claude-sonnet-5", "none"),
        ("claude-sonnet-4-5", "high"),
    ] {
        let target = Target::Remote(Arc::new(RemoteTarget {
            provider: "anthropic".into(),
            base_url: base.clone(),
            wire: Wire::Anthropic,
            model: model.into(),
            max_output: Some(64_000),
            cost: None,
            credential: Some(crate::credentials::Resolved::from_key(
                "sk-test".into(),
                "test",
            )),
            auth: Default::default(),
            session: None,
        }));
        let req = serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": "hello" }],
            "reasoning_effort": effort, "max_tokens": 64_000, "temperature": 0.2
        });
        let upstream = send_chat_completion(&Client::new(), &target, &req, "m")
            .await
            .unwrap();
        assert_eq!(upstream.status, StatusCode::OK, "{model} {effort}");
    }
    let calls = seen.lock().await;

    let (_, headers, sent) = &calls[0];
    assert_eq!(
        sent["thinking"],
        serde_json::json!({ "type": "adaptive", "display": "summarized" })
    );
    assert_eq!(
        sent["output_config"],
        serde_json::json!({ "effort": "high" })
    );
    assert!(sent.get("temperature").is_none(), "{sent}");
    assert!(headers.get("anthropic-beta").is_none(), "{headers:?}");

    let (_, headers, sent) = &calls[1];
    assert_eq!(
        sent["thinking"],
        serde_json::json!({ "type": "between_tools" })
    );
    assert!(sent.get("output_config").is_none(), "{sent}");
    assert!(headers.get("anthropic-beta").is_none());

    let (_, headers, sent) = &calls[2];
    assert_eq!(
        sent["thinking"],
        serde_json::json!({ "type": "enabled", "budget_tokens": 16_384 })
    );
    assert!(sent.get("output_config").is_none(), "{sent}");
    assert_eq!(
        headers["anthropic-beta"],
        crate::reasoning::INTERLEAVED_THINKING_BETA
    );
}

/// Answers every request with `reply`, recording its path and body.
async fn mock_count(
    reply: serde_json::Value,
) -> (u16, Arc<StdMutex<Vec<(String, serde_json::Value)>>>) {
    let seen = Arc::new(StdMutex::new(Vec::new()));
    let record = seen.clone();
    let app = Router::new().fallback(
        move |uri: axum::http::Uri, Json(body): Json<serde_json::Value>| async move {
            record.lock().unwrap().push((uri.path().to_string(), body));
            Json(reply)
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, seen)
}

/// Counts a request with a system prompt and a tool on `target`.
async fn count_on(target: Target) -> Result<serde_json::Value, AppError> {
    let state = test_state();
    let raw = serde_json::json!({
        "model": "asked",
        "system": "be brief",
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [{ "name": "read_file", "input_schema": { "type": "object" } }]
    });
    let guard = ActivityGuard::new(&state, "m");
    let resp = count_tokens_on(&state, &HeaderMap::new(), &raw, "m".into(), target, guard).await?;
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    Ok(serde_json::from_slice(&body).unwrap())
}

/// An engine without a count route of its own is asked for one token.
#[tokio::test]
async fn a_messages_token_count_is_the_engines_prompt_tokens() {
    let usage = serde_json::json!({ "usage": { "prompt_tokens": 42, "completion_tokens": 1 } });
    let (port, seen) = mock_count(usage).await;
    let reply = count_on(Target::Local(port)).await;
    let reply = reply.unwrap_or_else(|e| panic!("{:#}", e.0));
    assert_eq!(reply, serde_json::json!({ "input_tokens": 42 }));

    let calls = seen.lock().unwrap().clone();
    let [(path, sent)] = calls.as_slice() else {
        panic!("{calls:?}");
    };
    assert_eq!(path, CHAT_COMPLETIONS_ROUTE);
    assert_eq!(sent["messages"][0]["role"], "system");
    assert_eq!(sent["messages"][0]["content"], "be brief");
    assert_eq!(sent["tools"][0]["function"]["name"], "read_file");
    assert_eq!(sent["max_tokens"], 1);
    assert_eq!(sent["stream"], false);
    assert!(sent.get("stream_options").is_none(), "{sent}");

    // No number is an error, never a zero.
    let (port, _) = mock_count(serde_json::json!({ "choices": [] })).await;
    let error = count_on(Target::Local(port)).await.unwrap_err();
    assert_eq!(error.1, StatusCode::BAD_GATEWAY);
}

/// A provider that speaks Messages counts for itself; another is not made
/// to generate, which could cost money.
#[tokio::test]
async fn a_messages_token_count_never_generates_on_a_provider() {
    let (port, seen) = mock_count(serde_json::json!({ "input_tokens": 7 })).await;
    let base = format!("http://127.0.0.1:{port}/v1");

    let reply = count_on(remote_target_on(&base, Wire::Anthropic)).await;
    let reply = reply.unwrap_or_else(|e| panic!("{:#}", e.0));
    assert_eq!(reply, serde_json::json!({ "input_tokens": 7 }));
    let calls = seen.lock().unwrap().clone();
    assert_eq!(calls[0].0, "/v1/messages/count_tokens");
    assert_eq!(calls[0].1["model"], "mock-model");
    assert!(calls[0].1.get("max_tokens").is_none());

    let error = count_on(remote_target(&base)).await.unwrap_err();
    assert_eq!(error.1, StatusCode::NOT_IMPLEMENTED);
    assert!(error.0.to_string().contains("mockprov"), "{}", error.0);
    assert_eq!(seen.lock().unwrap().len(), 1, "the provider was asked");
}

/// A count route that is missing, and only that, is made up for with one
/// token: on llama-server and on a peer, which is asked for its own first.
#[tokio::test]
async fn a_messages_token_count_falls_back_only_from_a_missing_route() {
    const COUNT: &str = "/v1/messages/count_tokens";
    let raw = serde_json::json!({
        "model": "gemma3:1b", "max_tokens": 4096, "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
    });
    for (status, answer, asked) in [
        (StatusCode::NOT_FOUND, StatusCode::OK, 2),
        (StatusCode::BAD_REQUEST, StatusCode::BAD_REQUEST, 1),
    ] {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let record = seen.clone();
        // `Json` refuses a body not sent as JSON.
        let backend = Router::new().fallback(
            move |uri: axum::http::Uri, Json(body): Json<serde_json::Value>| async move {
                let chat = uri.path() == CHAT_COMPLETIONS_ROUTE;
                record.lock().unwrap().push((uri.path().to_string(), body));
                let usage = serde_json::json!({ "usage": { "prompt_tokens": 23 } });
                (if chat { StatusCode::OK } else { status }, Json(usage))
            },
        );

        // As curl sends it without a `-H`.
        let base = serve_over("gemma3:1b", backend.clone()).await;
        let form = "application/x-www-form-urlencoded";
        let request = stand_in_client().post(format!("{base}{COUNT}"));
        let request = request.header("content-type", form).body(raw.to_string());
        assert_eq!(request.send().await.unwrap().status(), answer);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
        let state = test_state();
        let peer = aggregation::target(&state, origin);
        let guard = ActivityGuard::new(&state, "m");
        let got = count_tokens_on(&state, &HeaderMap::new(), &raw, "m".into(), peer, guard).await;
        assert_eq!(got.map_or_else(|e| e.1, |r| r.status()), answer);

        let calls = seen.lock().unwrap();
        let paths: Vec<_> = calls.iter().map(|(path, _)| path.as_str()).collect();
        let (local, peer) = paths.split_at(asked);
        assert_eq!(
            local,
            &[CHAT_INPUT_TOKENS_ROUTE, CHAT_COMPLETIONS_ROUTE][..asked]
        );
        assert_eq!(peer, &[COUNT, CHAT_COMPLETIONS_ROUTE][..asked]);
        let sent = serde_json::json!({ "model": "m", "messages": raw["messages"] });
        assert_eq!(calls[asked].1, sent);
    }
}

/// A pair is counted here, however long the prompt, unless pinned away.
#[tokio::test]
async fn a_hybrid_pairs_token_count_stays_on_the_local_half() {
    let backend = RoleStandin::new(None);
    let mut inner = test_inner(std::env::temp_dir());
    inner.hybrid_local_bytes = Some(1);
    inner.hybrid_local_bytes_explicit = true;
    let state = AppState(Arc::new(inner));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
    loaded.port = listener.local_addr().unwrap().port();
    let router = backend.router.clone();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let key = running_key(&state, "gemma3:1b");
    state.0.manager.lock().await.running.insert(key, loaded);
    let base = serve_router(state).await;
    let body = serde_json::json!({
        "model": "llmman.hybrid/gemma3:1b,no-such-provider/m",
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let route = "/v1/messages/count_tokens";
    let reply = post_with(&base, route, body, serde_json::json!({})).await;
    let reply: serde_json::Value = reply.json().await.unwrap();
    assert_eq!(reply, serde_json::json!({ "input_tokens": 3 }));

    let headers = |side| headers_with(&[(crate::hybrid::ROUTE_HEADER, side)]);
    let pinned = |side| counted_ref(PAIR, &headers(side));
    assert_eq!(pinned("local").map_err(|e| e.1), Ok("gemma4"));
    assert_eq!(pinned("cloud").map_err(|e| e.1), Ok(PAIR));
    // A model that is no pair has no use for the header, as in a message.
    let plain = counted_ref("gemma4", &headers("elsewhere"));
    assert_eq!(plain.map_err(|e| e.1), Ok("gemma4"));
}

/// A reply cut short is no count, though what came of it reads as one.
#[tokio::test]
async fn a_token_count_cut_short_is_an_error() {
    let whole = Bytes::from_static(br#"{"input_tokens": 3}"#);
    let target = Target::Local(1);
    let body = futures::stream::iter([Ok(whole.clone())]).boxed();
    let read = token_count(&target, body, "/input_tokens").await;
    assert_eq!(read.map_err(|e| e.1), Ok(3));

    let broken = Client::new().get("http://[").build().unwrap_err();
    let body = futures::stream::iter([Ok(whole), Err(broken)]).boxed();
    let read = token_count(&target, body, "/input_tokens").await;
    assert_eq!(read.map_err(|e| e.1), Err(StatusCode::BAD_GATEWAY));
}

/// `/v1/messages` is relayed whole, `model` rewritten, the client's
/// `anthropic-beta` forwarded and its credential not.
#[tokio::test]
async fn an_inbound_messages_request_is_relayed_to_an_anthropic_provider_intact() {
    let (base, seen) = mock_anthropic(MOCK_MESSAGES_STREAM).await;
    let target = remote_target_on(&base, Wire::Anthropic);
    let state = test_state();
    let raw = serde_json::json!({
        "model": "llmman.provider/mockprov/mock-model",
        "max_tokens": 32,
        "stream": true,
        "system": [{ "type": "text", "text": "sys", "cache_control": { "type": "ephemeral" } }],
        "messages": [{ "role": "user", "content": "hi" }],
        "thinking": { "type": "enabled", "budget_tokens": 1024 },
        "tools": [{ "name": "f", "input_schema": { "type": "object" } }]
    });
    let mut headers = HeaderMap::new();
    headers.insert(
        "anthropic-beta",
        "interleaved-thinking-2025-05-14".parse().unwrap(),
    );
    headers.insert("anthropic-version", "2024-01-01".parse().unwrap());
    headers.insert("x-api-key", "the-clients-own-key".parse().unwrap());
    let activity = begin_activity(ActivityGuard::new(&state, "m"), None).await;
    let resp = relay_anthropic_messages(
        &Client::new(),
        &target,
        crate::wire::anthropic::MESSAGES_ROUTE,
        &headers,
        &raw,
        "mock-model",
        activity,
    )
    .await
    .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["request-id"], "req_mock");
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);
    // The provider's `model` echo is rewritten back to the client's.
    assert!(
        body.contains("\"model\":\"llmman.provider/mockprov/mock-model\""),
        "{body}"
    );
    assert!(!body.contains("claude-x"), "{body}");

    let calls = seen.lock().await;
    let (_, sent_headers, sent) = &calls[0];
    assert_eq!(
        sent_headers["anthropic-beta"],
        "interleaved-thinking-2025-05-14"
    );
    // The client's version replaces the default: one value only.
    let versions: Vec<_> = sent_headers.get_all("anthropic-version").iter().collect();
    assert_eq!(versions, ["2024-01-01"]);
    // The target's key, never the client's header relayed as-is.
    assert_eq!(sent_headers["x-api-key"], "sk-test");
    let mut expected = raw.clone();
    expected["model"] = serde_json::json!("mock-model");
    assert_eq!(*sent, expected);
}

/// Routes without a Messages equivalent are refused before any
/// request leaves; the two that reach it, and other targets, are not.
#[test]
fn routes_without_a_messages_equivalent_are_refused_up_front() {
    let anthropic = remote_target_on("https://api.anthropic.com/v1", Wire::Anthropic);
    for route in [
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses/input_tokens",
    ] {
        let refusal = unsupported_on_wire(&anthropic, route)
            .unwrap_or_else(|| panic!("{route} was not refused"));
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
    }
    for route in [CHAT_COMPLETIONS_ROUTE, RESPONSES_ROUTE] {
        assert!(unsupported_on_wire(&anthropic, route).is_none(), "{route}");
    }
    let openai = remote_target("https://api.openai.com/v1");
    assert!(unsupported_on_wire(&openai, "/v1/embeddings").is_none());
    assert!(unsupported_on_wire(&Target::Local(1), "/v1/embeddings").is_none());
}

fn remote(provider: &str, model: &str, wire: Wire) -> RemoteTarget {
    RemoteTarget {
        provider: provider.into(),
        base_url: "https://example.invalid/v1".into(),
        wire,
        model: model.into(),
        max_output: None,
        cost: None,
        credential: Some(crate::credentials::Resolved::from_key("k".into(), "test")),
        auth: Default::default(),
        session: None,
    }
}

/// Ollama's `think` reaches a provider as `reasoning_effort`: any
/// explicit level everywhere; a bare `true`/`false` only on the
/// Anthropic wire, where it is a budget rather than a 400.
#[test]
fn provider_compat_translates_think_per_wire() {
    let with = |remote: &RemoteTarget, kwargs: serde_json::Value| {
        let mut req = serde_json::json!({ "model": "m", "chat_template_kwargs": kwargs });
        provider_compat(remote, &mut req);
        assert!(req.get("chat_template_kwargs").is_none());
        req.get("reasoning_effort").cloned()
    };
    let openrouter = remote("openrouter", "some/model", Wire::OpenAi);
    let anthropic = remote("anthropic", "claude", Wire::Anthropic);
    let level = serde_json::json!({ "enable_thinking": true, "reasoning_effort": "high" });
    assert_eq!(with(&openrouter, level.clone()), Some("high".into()));
    assert_eq!(with(&anthropic, level), Some("high".into()));
    let on = serde_json::json!({ "enable_thinking": true });
    assert_eq!(with(&openrouter, on.clone()), None);
    assert_eq!(with(&anthropic, on), Some("medium".into()));
    let off = serde_json::json!({ "enable_thinking": false });
    assert_eq!(with(&anthropic, off), Some("none".into()));
}

/// OpenAI's reasoning models take `max_completion_tokens` and reject
/// sampling overrides; its other models reject `reasoning_effort`.
/// Other providers are left alone beyond the llama.cpp fields.
#[test]
fn provider_compat_applies_openais_reasoning_model_rules() {
    let mut req = serde_json::json!({
        "model": "o3", "max_tokens": 100, "temperature": 0.2, "top_p": 0.9,
        "presence_penalty": 0.1, "stop": ["x"], "reasoning_effort": "high",
        "n_probs": 5, "cache_prompt": true, "json_schema": {}, "repeat_last_n": 64,
        "n_predict": 8, "grammar_lazy": true, "grammar_triggers": [], "preserved_tokens": []
    });
    provider_compat(&remote("openai", "o3", Wire::OpenAi), &mut req);
    assert_eq!(
        req,
        serde_json::json!({
            "model": "o3", "max_completion_tokens": 100, "stop": ["x"], "reasoning_effort": "high"
        })
    );

    let mut gpt5 = serde_json::json!({ "model": "gpt-5", "temperature": 1, "stop": ["x"], "logit_bias": {}, "max_completion_tokens": 7, "max_tokens": 9 });
    provider_compat(&remote("openai", "gpt-5", Wire::OpenAi), &mut gpt5);
    assert_eq!(
        gpt5,
        serde_json::json!({ "model": "gpt-5", "temperature": 1, "max_completion_tokens": 7 })
    );

    let mut plain = serde_json::json!({ "model": "gpt-4o", "temperature": 0.2, "reasoning_effort": "high", "max_tokens": 5 });
    provider_compat(&remote("openai", "gpt-4o", Wire::OpenAi), &mut plain);
    assert_eq!(
        plain,
        serde_json::json!({ "model": "gpt-4o", "temperature": 0.2, "max_tokens": 5 })
    );

    let mut other = serde_json::json!({ "model": "o3-mini", "temperature": 0.2, "max_tokens": 5, "top_k": 3, "stream_options": { "include_usage": true } });
    provider_compat(&remote("groq", "o3-mini", Wire::OpenAi), &mut other);
    assert_eq!(
        other,
        serde_json::json!({ "model": "o3-mini", "temperature": 0.2, "max_tokens": 5, "stream_options": { "include_usage": true } })
    );
    let mut cohere =
        serde_json::json!({ "model": "c", "stream_options": { "include_usage": true } });
    provider_compat(&remote("cohere", "c", Wire::OpenAi), &mut cohere);
    assert_eq!(cohere, serde_json::json!({ "model": "c" }));

    for (model, reasoning) in [
        ("o1", true),
        ("o4-mini", true),
        ("openai/o3", true),
        ("gpt-5-mini", true),
        ("gpt-5-chat-latest", false),
        ("gpt-4o", false),
        ("omni", false),
    ] {
        assert_eq!(
            crate::reasoning::openai_reasoning_model(model),
            reasoning,
            "{model}"
        );
    }
}

/// Claude on the Anthropic wire loses `top_p` beside `temperature`, and
/// both after Opus 4.6 (bar `temperature` 1.0); other wires and vendors
/// keep theirs.
#[test]
fn provider_compat_drops_claudes_rejected_sampling_parameters() {
    let both =
        serde_json::json!({ "model": "m", "temperature": 0.2, "top_p": 0.9, "max_tokens": 5 });
    let with = |provider: &str, model: &str, wire: Wire, req: &serde_json::Value| {
        let mut req = req.clone();
        provider_compat(&remote(provider, model, wire), &mut req);
        req
    };
    // agy: sonnet-5 with both set, which is what 400'd.
    assert_eq!(
        with("anthropic", "claude-sonnet-5", Wire::Anthropic, &both),
        serde_json::json!({ "model": "m", "max_tokens": 5 })
    );
    let one = serde_json::json!({ "model": "m", "temperature": 1.0, "top_p": 0.9 });
    assert_eq!(
        with("anthropic", "claude-opus-4-7", Wire::Anthropic, &one),
        serde_json::json!({ "model": "m", "temperature": 1.0 })
    );
    // Up to Opus 4.6: temperature wins over top_p; top_p alone stays.
    assert_eq!(
        with(
            "anthropic",
            "claude-sonnet-4-5-20250929",
            Wire::Anthropic,
            &both
        ),
        serde_json::json!({ "model": "m", "temperature": 0.2, "max_tokens": 5 })
    );
    let nucleus = serde_json::json!({ "model": "m", "top_p": 0.9, "temperature": null });
    assert_eq!(
        with("anthropic", "claude-opus-4-6", Wire::Anthropic, &nucleus),
        nucleus
    );
    assert_eq!(
        with(
            "openrouter",
            "anthropic/claude-sonnet-5",
            Wire::OpenAi,
            &both
        ),
        both
    );
    assert_eq!(with("minimax", "MiniMax-M2", Wire::Anthropic, &both), both);
}

// -- aggregation (peer daemons) ------------------------------------------

#[test]
fn a_peer_target_is_a_local_backend_in_all_but_address() {
    let peer = aggregation::target(&test_state(), "http://spark:17434".into());
    assert_eq!(
        peer.url("/v1/chat/completions"),
        "http://spark:17434/v1/chat/completions"
    );
    assert!(!peer.is_remote(), "a peer accepts llama.cpp extensions");
    assert!(repeat_penalty_applies(&peer));
    assert_eq!(peer.describe(), "peer http://spark:17434");
    for upstream in [
        StatusCode::NOT_FOUND,
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::INTERNAL_SERVER_ERROR,
    ] {
        assert_eq!(remote_status(&peer, upstream), upstream);
    }
}

/// Store tags `docker.io/ai/m:latest` with no blobs, so a local load
/// fails offline instead of pulling.
fn state_with_peers(peers: Vec<String>, memory: u64) -> AppState {
    AppState(Arc::new(inner_with_peers(peers, memory)))
}

/// Writes a minimal valid empty-layers OCI manifest into `store` so tests that
/// exercise `ensure_model` against a stubbed stored ref pass cached manifest
/// validation before reaching `check_running_by_digest` or `resolve_model`.
fn write_empty_manifest(store: &OciStore) -> crate::storage::oci::Descriptor {
    let config = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();
    store
        .write_manifest(&crate::storage::oci::Manifest {
            schema_version: 2,
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            artifact_type: None,
            config,
            layers: Vec::new(),
            annotations: None,
        })
        .unwrap()
}

/// [`state_with_peers`]'s `Inner`, for a test that sets more.
fn inner_with_peers(peers: Vec<String>, memory: u64) -> Inner {
    let dir = std::env::temp_dir().join(format!(
        "llmman-aggregation-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let store = OciStore::open(&dir).unwrap();
    let desc = write_empty_manifest(&store);
    store.tag(desc, "docker.io/ai/m:latest").unwrap();
    let mut inner = test_inner(dir);
    inner.peers = peers;
    inner.memory = memory;
    inner
}

/// A peer gets llmman's own dialect, the hop marker, no credential.
#[tokio::test]
async fn a_peer_request_carries_the_hop_marker_and_nothing_else() {
    let (origin, seen) = mock_peer(node(0, &[], &[])).await;
    let mut req = OAIChatRequest {
        model: "docker.io/ai/m:latest".into(),
        ..Default::default()
    };
    let _body = post_chat(
        &Client::new(),
        &aggregation::target(&test_state(), origin),
        &mut req,
    )
    .await
    .unwrap();

    let calls = seen.lock().await;
    let (path, headers, body) = &calls[0];
    assert_eq!(path, "/v1/chat/completions");
    assert_eq!(headers[aggregation::HOP], "1");
    assert!(headers.get("authorization").is_none());
    let body: serde_json::Value = serde_json::from_slice(body).unwrap();
    assert_eq!(body["repeat_penalty"], DEFAULT_REPEAT_PENALTY);
}

/// A model a peer has loaded is served there; a hopped request or a
/// pre-load stays put.
#[tokio::test]
async fn ensure_model_forwards_to_the_peer_that_has_the_model_loaded() {
    let (origin, _) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let state = state_with_peers(vec![origin.clone()], 0);

    let (name, target, _) = ensure_model(&state, "docker.io/ai/m", Some(&HeaderMap::new()), None)
        .await
        .unwrap();
    assert_eq!(name, "docker.io/ai/m:latest");
    assert!(
        matches!(&target, Target::Peer(p) if p.origin == origin),
        "{target:?}"
    );

    // Hopped once: load here (failing on the fixture), never bounce.
    let mut hopped = HeaderMap::new();
    hopped.insert(aggregation::HOP, "1".parse().unwrap());
    let err = ensure_model(&state, "docker.io/ai/m", Some(&hopped), None)
        .await
        .err()
        .expect("the fixture has no blobs to load");
    assert!(
        format!("{:#}", err.0).contains("resolve model"),
        "{:#}",
        err.0
    );

    // A pre-load names a model for *this* node.
    let err = ensure_model(&state, "docker.io/ai/m", None, None)
        .await
        .err()
        .unwrap();
    assert!(
        format!("{:#}", err.0).contains("resolve model"),
        "{:#}",
        err.0
    );
}

/// A cold model goes to the roomiest node that has it stored; a dead
/// peer is ignored and one that would have to pull loses to this node.
#[tokio::test]
async fn ensure_model_places_a_cold_model_on_the_roomiest_reachable_node() {
    let (roomy, _) = mock_peer(node(128 << 30, &[], &["docker.io/ai/m:latest"])).await;
    let state = state_with_peers(vec![roomy.clone()], 8 << 30);
    let (_, target, _) = ensure_model(&state, "docker.io/ai/m", Some(&HeaderMap::new()), None)
        .await
        .unwrap();
    assert!(
        matches!(&target, Target::Peer(p) if p.origin == roomy),
        "{target:?}"
    );

    // A dead peer, and a listening one that would have to pull.
    let (bare, _) = mock_peer(node(128 << 30, &[], &[])).await;
    let dead = "http://127.0.0.1:9".to_string();
    let state = state_with_peers(vec![dead, bare], 8 << 30);
    let err = ensure_model(&state, "docker.io/ai/m", Some(&HeaderMap::new()), None)
        .await
        .err()
        .expect("loads (and fails on the fixture) locally");
    assert!(
        format!("{:#}", err.0).contains("resolve model"),
        "{:#}",
        err.0
    );
}

/// `/llmman/node` says how busy each loaded model is, and leaves out what it
/// does not know. A request that spills gives up its claim here.
#[tokio::test]
async fn a_node_reports_its_load_and_spills_when_its_slots_are_busy() {
    let model = "docker.io/ai/m:latest";
    let mut idle = node(8 << 30, &[model], &[model]);
    let load = aggregation::Load {
        slots: Some(1),
        ..Default::default()
    };
    idle.load = Some(HashMap::from([(model.to_string(), load)]));
    let (origin, seen) = mock_peer(idle).await;
    let state = state_with_peers(vec![origin], 8 << 30);
    let mut busy = running_model_fixture(None, Duration::ZERO, 2);
    busy.parallel_slots = Some(2);
    let other = running_model_fixture(None, Duration::ZERO, 0);
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(model.into(), busy);
        mgr.running.insert("other:latest".into(), other);
    }
    let url = serve_router(state.clone()).await;
    let node = || async {
        let reply = Client::new().get(format!("{url}/llmman/node")).send();
        reply
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()
    };
    let want = serde_json::json!({
        model: { "in_flight": 2, "slots": 2 },
        "other:latest": { "in_flight": 0 },
    });
    assert_eq!(node().await["load"], want);

    let body = serde_json::json!({ "model": model, "messages": [
        { "role": "user", "content": "hi" },
    ] });
    let sent = Client::new()
        .post(format!("{url}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(sent.status(), StatusCode::OK);
    let calls = seen.lock().await;
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].0, "/v1/chat/completions");
    assert_eq!(calls[0].1[aggregation::HOP], "1");
    let released = async {
        while node().await["load"] != want {
            sleep(Duration::from_millis(5)).await;
        }
    };
    let limit = Duration::from_secs(60);
    let released = tokio::time::timeout(limit, released).await;
    released.expect("the claim here is given up");
}

/// Listings cover the peers' models too, unless a peer is asking.
#[tokio::test]
async fn listings_cover_the_aggregation_except_for_a_peer_asking() {
    let ps = serde_json::json!({ "models": [{
        "name": "docker.io/ai/m:latest", "model": "docker.io/ai/m:latest",
        "expires_at": null, "digest": "sha256:aa", "size": 1, "size_vram": 0,
        "pid": null, "port": 1, "processor": "GPU", "context_length": null,
        "started_at": "2026-01-01T00:00:00Z"
    }]});
    let tags = serde_json::json!({ "models": [{
        "name": "docker.io/ai/m:latest", "model": "docker.io/ai/m:latest",
        "size": 1, "digest": "sha256:aa", "modified_at": "2026-01-01T00:00:00Z",
        "details": { "format": "gguf", "family": "", "parameter_size": "", "quantization_level": "" }
    }]});
    let models = serde_json::json!({ "object": "list", "data": [
        { "id": "docker.io/ai/m:latest", "object": "model", "created": 0,
          "owned_by": "llmman", "status": { "value": "loaded" } }
    ]});
    let app = Router::new()
        .route("/api/ps", get(move || async move { Json(ps) }))
        .route("/api/tags", get(move || async move { Json(tags) }))
        .route("/v1/models", get(move || async move { Json(models) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let dir = std::env::temp_dir().join(format!(
        "llmman-aggregation-listings-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    OciStore::open(&dir).unwrap();
    let mut inner = test_inner(dir);
    inner.peers = vec![origin.clone()];
    let state = AppState(Arc::new(inner));

    async fn body(resp: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }
    let mut hopped = HeaderMap::new();
    hopped.insert(aggregation::HOP, "1".parse().unwrap());

    let ps = body(
        handle_ps(State(state.clone()), HeaderMap::new())
            .await
            .into_response(),
    )
    .await;
    assert_eq!(ps["models"][0]["name"], "docker.io/ai/m:latest");
    assert_eq!(ps["models"][0]["node"], origin);
    let own = body(
        handle_ps(State(state.clone()), hopped.clone())
            .await
            .into_response(),
    )
    .await;
    assert_eq!(own["models"].as_array().unwrap().len(), 0);

    let tags = body(
        handle_tags(State(state.clone()), HeaderMap::new())
            .await
            .unwrap()
            .into_response(),
    )
    .await;
    assert_eq!(tags["models"][0]["name"], "docker.io/ai/m:latest");
    assert!(!tags.to_string().contains("\"node\""));
    let own = body(
        handle_tags(State(state.clone()), hopped.clone())
            .await
            .unwrap()
            .into_response(),
    )
    .await;
    assert_eq!(own["models"].as_array().unwrap().len(), 0);

    let models = body(
        handle_openai_models(State(state.clone()), HeaderMap::new())
            .await
            .unwrap()
            .into_response(),
    )
    .await;
    assert_eq!(models["data"][0]["id"], "docker.io/ai/m:latest");
    assert_eq!(models["data"][0]["status"]["value"], "loaded");
    let own = body(
        handle_openai_models(State(state), hopped)
            .await
            .unwrap()
            .into_response(),
    )
    .await;
    assert_eq!(own["data"].as_array().unwrap().len(), 0);
}

/// A peer that never answers is left out of the next listing without being
/// asked; one that answers with an error is asked every time.
#[tokio::test]
async fn a_listing_does_not_wait_again_for_a_peer_that_gave_no_answer() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let asleep = format!("http://127.0.0.1:{}", silent.local_addr().unwrap().port());
    let accepted = Arc::new(AtomicUsize::new(0));
    let count = accepted.clone();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((conn, _)) = silent.accept().await {
            count.fetch_add(1, Ordering::SeqCst);
            held.push(conn);
        }
    });
    let hits = Arc::new(AtomicUsize::new(0));
    let hit = hits.clone();
    let app = Router::new().fallback(move || async move {
        hit.fetch_add(1, Ordering::SeqCst);
        StatusCode::NOT_FOUND
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let missing = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let state = state_with_peers(vec![asleep, missing], 0);

    let list = || async {
        let started = std::time::Instant::now();
        let resp = handle_ps(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(resp.into_response().status(), StatusCode::OK);
        started.elapsed()
    };
    list().await;
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let again = list().await;
    assert!(again < Duration::from_secs(1), "{again:?}");
    assert_eq!(
        accepted.load(Ordering::SeqCst),
        1,
        "the silent peer is left alone"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 2, "a 404 is an answer");
}

/// An Ollama request bound for a peer goes there as-is.
#[tokio::test]
async fn an_ollama_request_reaches_a_peer_natively() {
    let (origin, seen) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let state = state_with_peers(vec![origin], 0);
    let req: OllamaGenerateRequest = serde_json::from_value(
        serde_json::json!({ "model": "docker.io/ai/m", "keep_alive": "1h" }),
    )
    .unwrap();
    let resp = handle_ollama_generate(State(state), HeaderMap::new(), Json(req))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let calls = seen.lock().await;
    let (path, headers, body) = &calls[0];
    assert_eq!(path, "/api/generate");
    assert_eq!(headers[aggregation::HOP], "1");
    let body: serde_json::Value = serde_json::from_slice(body).unwrap();
    assert_eq!(body["model"], "docker.io/ai/m");
    assert_eq!(body["keep_alive"], "1h");
    assert_eq!(body["prompt"], "");
    assert!(body.get("think").is_none(), "{body}");
}

/// A peer gets the half chosen here, never the pair: it has no pin
/// to route on and must not send a `local` request to a provider.
#[tokio::test]
async fn a_pair_reaches_a_peer_as_its_chosen_half() {
    let (origin, seen) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let state = state_with_peers(vec![origin], 0);
    let req: OllamaGenerateRequest = serde_json::from_value(serde_json::json!({
        "model": "llmman.hybrid/docker.io/ai/m,anthropic/claude-sonnet-5",
    }))
    .unwrap();
    let headers = headers_with(&[("x-llmman-route", "local")]);
    let resp = handle_ollama_generate(State(state), headers, Json(req))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let calls = seen.lock().await;
    let body: serde_json::Value = serde_json::from_slice(&calls[0].2).unwrap();
    assert_eq!(body["model"], "docker.io/ai/m:latest");
}

#[tokio::test]
async fn ollama_embed_sends_load_options_to_the_peer() {
    assert_embedding_options_reach_peer("/api/embed", "input").await;
}

#[tokio::test]
async fn ollama_embeddings_sends_load_options_to_the_peer() {
    assert_embedding_options_reach_peer("/api/embeddings", "prompt").await;
}

async fn assert_embedding_options_reach_peer(route: &str, input_field: &str) {
    use serde_json::{json, Value};
    use tower::ServiceExt as _;

    const MODEL: &str = "docker.io/ai/m:latest";
    const HYBRID: &str = "llmman.hybrid/docker.io/ai/m,anthropic/claude-sonnet-5";
    let calls = Arc::new(Mutex::new(Vec::new()));
    let captured = calls.clone();
    let peer = Router::new()
        .route(
            "/llmman/node",
            get(|| async { Json(node(8 << 30, &[MODEL], &[])) }),
        )
        .fallback(
            move |uri: axum::http::Uri, headers: HeaderMap, Json(body): Json<Value>| async move {
                let path = uri.path();
                let load_only = body["input"] == "" || body["prompt"] == "";
                let embedding: &[f64] = if load_only { &[] } else { &[0.6, 0.8] };
                let reply = match path {
                    "/api/embed" => json!({
                        "model": body["model"],
                        "embeddings": if load_only { json!([]) } else { json!([embedding]) },
                        "total_duration": 31,
                        "load_duration": 13,
                        "prompt_eval_count": if load_only { 0 } else { 2 },
                    }),
                    "/api/embeddings" => json!({ "embedding": embedding }),
                    "/v1/embeddings" => json!({
                        "data": [{ "index": 0, "embedding": [3.0, 4.0] }],
                        "usage": { "prompt_tokens": 2 },
                    }),
                    _ => panic!("unexpected embedding route {path}"),
                };
                captured
                    .lock()
                    .await
                    .push((path.to_string(), headers, body));
                Json(reply)
            },
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, peer).await.unwrap() });

    let mut inner = inner_with_peers(vec![origin], 0);
    inner.peer_key = Some("fixture-peer-key".to_string());
    let app = build_router(AppState(Arc::new(inner)), false);
    let mut request = json!({ "model": HYBRID, "keep_alive": "30m" });
    request[input_field] = json!("sample");
    if route == "/api/embed" {
        request["options"] = json!({ "num_ctx": 2048 });
        request["dimensions"] = json!(2);
        request["truncate"] = json!(false);
    } else {
        request["options"] = json!({ "num_thread": 3 });
    }
    let mut preload = request.clone();
    preload[input_field] = json!("");
    preload["options"] = json!({ "num_ctx": 3072, "num_thread": 4 });
    let mut default = request.clone();
    default.as_object_mut().unwrap().remove("options");

    let send = async |body: &Value, hopped: bool| {
        let mut req = axum::http::Request::post(route)
            .header("content-type", "application/json")
            .header(crate::hybrid::ROUTE_HEADER, "local")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        if hopped {
            req.headers_mut()
                .insert(aggregation::HOP, "1".parse().unwrap());
        }
        req.extensions_mut()
            .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
                [127, 0, 0, 1],
                1,
            ))));
        app.clone().oneshot(req).await.unwrap()
    };
    let mut replies = Vec::new();
    for body in [&request, &preload, &default] {
        let response = send(body, false).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        replies.push(serde_json::from_slice::<Value>(&bytes).unwrap());
    }
    // A forwarded request tries the local fixture, which has no model blobs.
    assert_eq!(
        send(&request, true).await.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );

    let calls = calls.lock().await;
    let paths: Vec<&str> = calls.iter().map(|(path, _, _)| path.as_str()).collect();
    assert_eq!(
        paths,
        [route, route, "/v1/embeddings"],
        "embedding and load-only peer calls, followed by the default route"
    );
    for ((_, headers, actual), expected) in calls.iter().zip([&request, &preload]) {
        assert_eq!(headers[aggregation::HOP], "1");
        assert_eq!(headers["authorization"], "Bearer fixture-peer-key");
        let mut expected = expected.clone();
        expected["model"] = json!(MODEL);
        assert_eq!(actual, &expected);
    }
    if route == "/api/embed" {
        assert_eq!(replies[0]["model"], MODEL);
        assert_eq!(replies[0]["embeddings"], json!([[0.6, 0.8]]));
        assert_eq!(replies[0]["total_duration"], 31);
        assert_eq!(replies[0]["load_duration"], 13);
        assert_eq!(replies[0]["prompt_eval_count"], 2);
        assert_eq!(replies[1]["embeddings"], json!([]));
        assert_eq!(replies[1]["prompt_eval_count"], 0);
    } else {
        assert_eq!(replies[0], json!({ "embedding": [0.6, 0.8] }));
        assert_eq!(replies[1], json!({ "embedding": [] }));
    }
}

/// `llmman stop` reaches a model wherever the aggregation loaded it.
#[tokio::test]
async fn an_unload_is_forwarded_to_every_peer() {
    let (origin, seen) = mock_peer(node(0, &[], &[])).await;
    let state = state_with_peers(vec![origin], 0);
    unload_everywhere(&state, "docker.io/ai/m", &HeaderMap::new())
        .await
        .unwrap();
    let calls = seen.lock().await;
    let (path, headers, body) = &calls[0];
    assert_eq!(path, "/api/generate");
    assert_eq!(headers[aggregation::HOP], "1");
    let body: serde_json::Value = serde_json::from_slice(body).unwrap();
    assert_eq!(body["model"], "docker.io/ai/m");
    assert_eq!(body["keep_alive"], 0);
    drop(calls);

    // A peer asking does not fan out again.
    let mut hopped = HeaderMap::new();
    hopped.insert(aggregation::HOP, "1".parse().unwrap());
    unload_everywhere(&state, "docker.io/ai/m", &hopped)
        .await
        .unwrap();
    assert_eq!(seen.lock().await.len(), 1, "forwarded a forwarded unload");
}

// -- hybrid pairs (one reference, a local and a hosted half) -------------

fn pair(reference: &'static str) -> crate::hybrid::Pair<'static> {
    crate::hybrid::split_ref(reference).expect("test reference must be a pair")
}

/// The half a generation request goes to.
async fn resolve_hybrid_side(
    state: &AppState,
    pair: &crate::hybrid::Pair<'_>,
    headers: Option<&HeaderMap>,
) -> Result<String, AppError> {
    let opts = LoadOptions::default();
    let chosen =
        super::hybrid::resolve_hybrid_side(state, pair, headers, opts, Task::Generate).await?;
    Ok(chosen.model)
}

/// What comes back is one half's own ordinary reference, with
/// nothing left for anything downstream to special-case.
#[tokio::test]
async fn a_pair_resolves_to_an_ordinary_reference_for_the_half_it_picks() {
    let state = test_state();
    let local = resolve_hybrid_side(&state, &pair(PAIR), Some(&headers_with(&[])))
        .await
        .unwrap();
    assert_eq!(local, "gemma4");

    let cloud = resolve_hybrid_side(
        &state,
        &pair(PAIR),
        Some(&headers_with(&[("x-llmman-route", "cloud")])),
    )
    .await
    .unwrap();
    assert_eq!(cloud, HOSTED);
    assert!(crate::providers::is_remote_ref(&cloud));
}

/// A surface with no headers to offer keeps a pair local.
#[tokio::test]
async fn a_pair_without_headers_stays_local() {
    let state = test_state();
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), None)
            .await
            .unwrap(),
        "gemma4"
    );
}

/// The one automatic rule that sends data off the machine, wired to
/// a real `Content-Length` and a real budget.
#[tokio::test]
async fn a_request_too_large_for_this_host_goes_to_the_hosted_half() {
    let state = test_state_with_budget(262_144);
    let fits = headers_with(&[("content-length", "262144")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&fits))
            .await
            .unwrap(),
        "gemma4"
    );
    let does_not = headers_with(&[("content-length", "262145")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&does_not))
            .await
            .unwrap(),
        HOSTED
    );
}

/// `LLMMAN_HYBRID_LOCAL_BYTES=0`: size alone never routes away.
#[tokio::test]
async fn without_a_budget_size_never_routes_a_pair_away() {
    let state = test_state();
    let huge = headers_with(&[("content-length", "999999999")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&huge))
            .await
            .unwrap(),
        "gemma4"
    );
}

/// `/v1/audio/transcriptions` relays multipart bytes it cannot
/// rewrite, so a pair takes its local half regardless of size there,
/// consulting the pin only.
#[tokio::test]
async fn a_transcription_pair_takes_its_local_half_whatever_its_size() {
    let state = test_state_with_budget(1);
    let huge = headers_with(&[("content-length", "99999999")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&huge))
            .await
            .unwrap(),
        HOSTED,
        "the generic path still routes on size"
    );
    assert_eq!(request_pin(Some(&huge)).unwrap(), None);
    let pinned = headers_with(&[("x-llmman-route", "cloud")]);
    assert_eq!(
        request_pin(Some(&pinned)).unwrap(),
        Some(crate::hybrid::Side::Cloud),
        "an explicit cloud pin is still refused by that handler"
    );
}

/// A multipart `/tts` is routed by its `model` form field like a
/// transcription: without one, or with a provider's, it is a 400.
#[tokio::test]
async fn a_multipart_tts_request_needs_a_local_model() {
    let form = |model: Option<&str>| {
        let field = |name: &str, value: &str| {
            format!("--B\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
        };
        let mut body = String::new();
        if let Some(model) = model {
            body.push_str(&field("model", model));
        }
        body.push_str(&field("input", "hello"));
        body.push_str("--B--\r\n");
        Bytes::from(body)
    };
    let headers = headers_with(&[("content-type", "multipart/form-data; boundary=B")]);
    for (model, expected) in [
        (None, "missing a required \"model\" form field"),
        (Some(HOSTED), "does not route /tts to a provider"),
    ] {
        let response = handle_tts(State(test_state()), headers.clone(), Checked(form(model)))
            .await
            .unwrap_or_else(IntoResponse::into_response);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let error = body["error"].as_str().unwrap_or_default();
        assert!(error.contains(expected), "{body}");
    }
}

/// A JSON `/tts` naming a provider's model is a 400 too, before any credential
/// is looked up.
#[tokio::test]
async fn a_json_tts_request_for_a_provider_model_is_a_400() {
    let headers = headers_with(&[("content-type", "application/json")]);
    let body = Bytes::from(format!(r#"{{"model":"{HOSTED}","input":"hello"}}"#));
    let response = handle_tts(State(test_state()), headers, Checked(body))
        .await
        .unwrap_or_else(IntoResponse::into_response);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// A page on another site can send a form or `text/plain` body without a
/// preflight; neither reaches a model, and the body is not even read.
#[tokio::test]
async fn a_cross_site_upload_is_refused() {
    let url = serve_router(test_state()).await;
    for path in ["/tts", "/v1/audio/transcriptions", "/audio/transcriptions"] {
        for content_type in ["multipart/form-data; boundary=B", "text/plain"] {
            let resp = Client::new()
                .post(format!("{url}{path}"))
                .header("content-type", content_type)
                .header("origin", "https://evil.example")
                .body("{}")
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "{path} {content_type}"
            );
        }
    }
}

/// Malformed JSON is the client's error.
#[tokio::test]
async fn a_malformed_tts_body_is_a_400() {
    let headers = headers_with(&[("content-type", "application/json")]);
    let response = handle_tts(State(test_state()), headers, Checked(Bytes::from("{")))
        .await
        .unwrap_or_else(IntoResponse::into_response);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// An unreadable pin is a 400, not a guess. See `hybrid::parse_pin`.
#[tokio::test]
async fn an_unreadable_route_header_is_rejected_rather_than_guessed() {
    let state = test_state();
    let headers = headers_with(&[("x-llmman-route", "on-device")]);
    let err = resolve_hybrid_side(&state, &pair(PAIR), Some(&headers))
        .await
        .expect_err("an unknown side must not be guessed at");
    assert_eq!(err.into_response().status(), StatusCode::BAD_REQUEST);
}

/// `LLMMAN_CONTEXT_LENGTH=0` means the model's trained context, not
/// "no window": recording `None` for it would leave a hybrid pair with
/// no budget at all and the size rule silently off.
#[test]
fn a_zero_context_length_records_the_trained_context_it_stands_for() {
    assert_eq!(
        loaded_context_window(Engine::LlamaServer, Some(0), Some(32_768), None, true),
        Some(32_768)
    );
    // --ctx-size 0 cannot be scaled up, so llama-server splits the
    // trained context across the slots and a request gets one slot's.
    assert_eq!(
        loaded_context_window(Engine::LlamaServer, Some(0), Some(32_768), Some(4), true),
        Some(8_192)
    );
    // Nothing to stand in for: a GGUF whose header names no context.
    assert_eq!(
        loaded_context_window(Engine::LlamaServer, Some(0), None, None, true),
        None
    );
}

/// Each engine reports the window it was handed, and `None` where it
/// was left to choose.
#[test]
fn a_loads_window_is_the_one_its_own_engine_was_given() {
    // The ordinary case: the clamped, possibly shrunk --ctx-size.
    assert_eq!(
        loaded_context_window(Engine::LlamaServer, Some(32_768), Some(32_768), None, false),
        Some(32_768)
    );
    // vLLM only gets --max-model-len for an explicit length; left to
    // its own, the daemon does not know what it chose.
    assert_eq!(
        loaded_context_window(Engine::Vllm, Some(8_192), None, None, true),
        Some(8_192)
    );
    assert_eq!(
        loaded_context_window(Engine::Vllm, Some(8_192), None, None, false),
        None
    );
    // MLX takes no window at all.
    assert_eq!(
        loaded_context_window(Engine::Mlx, Some(8_192), Some(8_192), None, true),
        None
    );
    // ds4 gets --ctx under vLLM's rule.
    assert_eq!(
        loaded_context_window(Engine::Ds4, Some(65_536), Some(1_048_576), None, true),
        Some(65_536)
    );
    assert_eq!(
        loaded_context_window(Engine::Ds4, Some(262_144), Some(1_048_576), None, false),
        None
    );
}

/// ds4-server has no `/health`; it only listens once loaded.
#[test]
fn only_ds4_is_probed_somewhere_other_than_health() {
    assert_eq!(Engine::Ds4.ready_path(), "/v1/models");
    for engine in [
        Engine::LlamaServer,
        Engine::Vllm,
        Engine::VllmOmni,
        Engine::Sglang,
        Engine::Mlx,
        Engine::Speech,
    ] {
        assert_eq!(engine.ready_path(), "/health");
    }
}

/// The loaded window, not the daemon-wide default, is what a pair is
/// routed against: a half loaded with 32k tokens holds 128 KiB, so a
/// 200 KB body leaves the machine even though the daemon started with
/// a 256k default.
#[tokio::test]
async fn a_pair_routes_against_the_window_its_local_half_actually_loaded_with() {
    // The default budget: DEFAULT_CTX_SIZE tokens' worth.
    let state = test_state_with_budget(262_144 * 4);
    let big = headers_with(&[("content-length", "200000")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&big))
            .await
            .unwrap(),
        "gemma4",
        "nothing is loaded yet, so the daemon-wide budget stands"
    );

    let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
    loaded.context_window = Some(32_768);
    let key = running_key(&state, "gemma4");
    state.0.manager.lock().await.running.insert(key, loaded);

    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&big))
            .await
            .unwrap(),
        HOSTED,
        "past the 32k this half loaded with, whatever the daemon's default"
    );
    let fits = headers_with(&[("content-length", "131072")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&fits))
            .await
            .unwrap(),
        "gemma4"
    );
    // A chunked request declares no size, so there is nothing to
    // compare a budget against and none is resolved.
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&headers_with(&[])))
            .await
            .unwrap(),
        "gemma4"
    );
}

/// A crashed runner keeps its entry until the next `check_running`
/// reaps it, but not its window: routing on a dead process's figure
/// sends every large request away, so nothing ever notices it died.
#[tokio::test]
async fn a_dead_local_half_is_budgeted_as_if_it_were_not_loaded() {
    let state = test_state_with_budget(262_144 * 4);
    let big = headers_with(&[("content-length", "200000")]);

    let mut dead = running_model_fixture(None, Duration::ZERO, 0);
    dead.context_window = Some(32_768);
    match &mut dead.process {
        ModelProcess::Local(_, child, _) => {
            child.kill().await.expect("kill the placeholder process")
        }
        ModelProcess::Container(_, _, container) => container
            .kill()
            .await
            .expect("kill the placeholder process"),
    }
    let key = running_key(&state, "gemma4");
    state.0.manager.lock().await.running.insert(key, dead);

    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&big))
            .await
            .unwrap(),
        "gemma4",
        "the daemon-wide budget stands, so ensure_model still reloads it"
    );
    // And it is that budget, not no budget: past it, the pair still
    // routes away.
    let past_the_daemons_own = headers_with(&[("content-length", "2000000")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&past_the_daemons_own))
            .await
            .unwrap(),
        HOSTED
    );
}

/// An explicit `LLMMAN_HYBRID_LOCAL_BYTES` is not replaced by a load,
/// however small the window that load ended up with.
#[tokio::test]
async fn a_stated_budget_is_not_overridden_by_the_loaded_window() {
    let mut inner = test_inner(std::env::temp_dir());
    inner.hybrid_local_bytes = Some(1_000_000);
    inner.hybrid_local_bytes_explicit = true;
    let state = AppState(Arc::new(inner));

    let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
    loaded.context_window = Some(4_096);
    let key = running_key(&state, "gemma4");
    state.0.manager.lock().await.running.insert(key, loaded);

    let big = headers_with(&[("content-length", "999999")]);
    assert_eq!(
        resolve_hybrid_side(&state, &pair(PAIR), Some(&big))
            .await
            .unwrap(),
        "gemma4"
    );
}

/// An invalid local half is rejected exactly as a bare one is (see
/// `ensure_model_rejects_an_invalid_ref_with_400`), which only
/// happens if the half was substituted in first.
#[tokio::test]
async fn ensure_model_validates_the_local_half_of_a_pair() {
    let state = test_state();
    let headers = headers_with(&[("x-llmman-route", "local")]);
    let err = ensure_model(
        &state,
        "llmman.hybrid/hf.co/../x,anthropic/claude-sonnet-4-5",
        Some(&headers),
        None,
    )
    .await
    .err()
    .expect("an invalid local half must be rejected");
    assert_eq!(err.into_response().status(), StatusCode::BAD_REQUEST);
}

/// The retry that makes a pair useful to an agent: a request the
/// byte budget let through but llama-server refused goes to the
/// hosted half instead of coming back as an error the client would
/// compact its history over.
#[test]
fn a_local_context_refusal_is_recognised_in_every_shape_it_arrives_in() {
    let llama = r#"{"error":{"code":400,"message":"request (5213 tokens) exceeds the available context size (2048 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":5213,"n_ctx":2048}}"#;
    let expected =
        "request (5213 tokens) exceeds the available context size (2048 tokens), try increasing it";
    assert_eq!(
        context_overflow_message(StatusCode::BAD_REQUEST, llama).as_deref(),
        Some(expected)
    );
    // post_chat's message prefixes the body with the target.
    assert_eq!(
        context_overflow_message(
            StatusCode::BAD_REQUEST,
            &format!("inference backend 400 Bad Request: {llama}")
        )
        .as_deref(),
        Some(expected)
    );
    // vLLM's wording, no type field.
    let vllm = r#"{"object":"error","message":"This model's maximum context length is 2048 tokens. However, you requested 5213 tokens.","type":"BadRequestError","code":400}"#;
    assert!(context_overflow_message(StatusCode::BAD_REQUEST, vllm).is_some());

    // Anything else is not: another 400, a 500, a non-JSON body.
    for (status, body) in [
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"message":"invalid grammar","type":"invalid_request_error"}}"#,
        ),
        (StatusCode::INTERNAL_SERVER_ERROR, llama),
        (StatusCode::BAD_REQUEST, "not json"),
    ] {
        assert_eq!(
            context_overflow_message(status, body),
            None,
            "{status} {body}"
        );
    }
}

/// Two pins is no pin: the header decides where data goes, so it is
/// never resolved by header order.
#[test]
fn a_repeated_route_header_is_rejected() {
    let mut headers = headers_with(&[("x-llmman-route", "local")]);
    headers.append("x-llmman-route", "cloud".parse().unwrap());
    let err = request_pin(Some(&headers)).expect_err("two pins must not resolve");
    assert_eq!(err.into_response().status(), StatusCode::BAD_REQUEST);
}

/// The retry end to end: a local refusal, as an error or a relayed
/// 400, sends once more with the hosted target; anything else, or a
/// local pin, does not.
#[tokio::test]
async fn a_local_refusal_is_retried_on_the_hosted_half_unless_pinned() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let state = test_state();
    let refusal = r#"{"error":{"code":400,"message":"request (9 tokens) exceeds the available context size (8 tokens), try increasing it","type":"exceed_context_size_error"}}"#;
    // ensure_model, minus the store: a pair resolves to its local half.
    let resolve = |m: String| {
        let state = state.clone();
        async move {
            let m = crate::hybrid::local_half(&m).to_string();
            let target = if crate::providers::is_remote_ref(&m) {
                Target::Remote(Arc::new(RemoteTarget {
                    provider: "mockprov".into(),
                    base_url: "http://provider".into(),
                    wire: Wire::OpenAi,
                    model: "claude".into(),
                    max_output: None,
                    cost: None,
                    credential: Some(crate::credentials::Resolved::from_key("k".into(), "test")),
                    auth: Default::default(),
                    session: None,
                }))
            } else {
                Target::Local(1)
            };
            Ok((m.clone(), target, ActivityGuard::new(&state, &m)))
        }
    };
    // What `send` does on the local target; the hosted one answers 200.
    enum Local {
        Error,
        Relayed,
        Fine,
        OtherError,
    }
    let run = |local: Local, headers: HeaderMap| async move {
        let calls = AtomicUsize::new(0);
        let remote_seen = AtomicUsize::new(0);
        let (calls, remote_seen, local) = (&calls, &remote_seen, &local);
        let send = |model: String, target: Target, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if target.is_remote() {
                    remote_seen.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(model, HOSTED);
                    return Ok(StatusCode::OK.into_response());
                }
                assert_eq!(model, "gemma4");
                match local {
                    Local::Error => Err(AppError(
                        anyhow::Error::new(ContextOverflow {
                            message: refusal.into(),
                            refusal: refusal.into(),
                        }),
                        StatusCode::INTERNAL_SERVER_ERROR,
                    )),
                    Local::Relayed => Ok(Response::builder()
                        .status(StatusCode::BAD_REQUEST)
                        .body(Body::from(refusal))
                        .unwrap()),
                    Local::Fine => Ok(StatusCode::OK.into_response()),
                    Local::OtherError => Err(AppError::status(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "backend died",
                    )),
                }
            }
        };
        let retry = |_, _| async { true };
        let result = with_hybrid_fallback(PAIR, Some(&headers), resolve, retry, send).await;
        (
            result.map(|r| r.status()).map_err(|e| e.1),
            calls.load(Ordering::SeqCst),
            remote_seen.load(Ordering::SeqCst),
        )
    };

    let none = HeaderMap::new();
    assert_eq!(
        run(Local::Error, none.clone()).await,
        (Ok(StatusCode::OK), 2, 1)
    );
    assert_eq!(
        run(Local::Relayed, none.clone()).await,
        (Ok(StatusCode::OK), 2, 1)
    );
    assert_eq!(
        run(Local::Fine, none.clone()).await,
        (Ok(StatusCode::OK), 1, 0)
    );
    assert_eq!(
        run(Local::OtherError, none).await,
        (Err(StatusCode::INTERNAL_SERVER_ERROR), 1, 0)
    );
    // Pinned local: the refusal reaches the client, data stays here.
    let pinned = headers_with(&[("x-llmman-route", "local")]);
    assert_eq!(
        run(Local::Error, pinned.clone()).await,
        (Err(StatusCode::INTERNAL_SERVER_ERROR), 1, 0)
    );
    assert_eq!(
        run(Local::Relayed, pinned).await,
        (Ok(StatusCode::BAD_REQUEST), 1, 0)
    );
}

// -- format -> response_format (structured output) -----------------------

// -- apply_default_repeat_penalty (/v1/chat/completions, /v1/completions,
//    /v1/responses — the raw OpenAI-passthrough generation routes) -----

#[test]
fn apply_default_repeat_penalty_sets_default_when_absent() {
    let mut req = serde_json::json!({"model": "qwen3.5:0.8b", "messages": []});
    apply_default_repeat_penalty(&mut req);
    assert_eq!(
        req["repeat_penalty"],
        serde_json::json!(DEFAULT_REPEAT_PENALTY)
    );
}

#[test]
fn apply_default_repeat_penalty_preserves_an_explicit_value() {
    // Deliberately not DEFAULT_REPEAT_PENALTY's own value (1.0) — this
    // has to prove the caller's *explicit* choice survives, which a
    // value indistinguishable from the default couldn't.
    let mut req = serde_json::json!({"model": "qwen3.5:0.8b", "repeat_penalty": 1.3});
    apply_default_repeat_penalty(&mut req);
    assert_eq!(req["repeat_penalty"], serde_json::json!(1.3));
}

// -- apply_default_repeat_penalty_typed (every typed request — /api/chat,
//    /api/generate, the Anthropic Messages API — via post_chat) --------

fn oai_chat_request_with_repeat_penalty(repeat_penalty: Option<f32>) -> OAIChatRequest {
    OAIChatRequest {
        model: "qwen3.5:0.8b".into(),
        stream: true,
        repeat_penalty,
        ..Default::default()
    }
}

#[test]
fn apply_default_repeat_penalty_typed_sets_default_when_absent() {
    let mut oai = oai_chat_request_with_repeat_penalty(None);
    apply_default_repeat_penalty_typed(&mut oai);
    assert_eq!(oai.repeat_penalty, Some(DEFAULT_REPEAT_PENALTY));
}

#[test]
fn apply_default_repeat_penalty_typed_preserves_an_explicit_value() {
    // Same rationale as apply_default_repeat_penalty_preserves_an_explicit_value
    // above — 1.3 rather than DEFAULT_REPEAT_PENALTY's own 1.0.
    let mut oai = oai_chat_request_with_repeat_penalty(Some(1.3));
    apply_default_repeat_penalty_typed(&mut oai);
    assert_eq!(oai.repeat_penalty, Some(1.3));
}

// -- OllamaMessage -> OAIMessage (vision, tool calls, tool results) -----

/// Regression test: back-to-back calls to `gen_id()` (as happen once per
/// tool call in a single message) must return distinct ids so a strict
/// id-matching chat template never mismatches tool results.
#[test]
fn ollama_message_to_oai_gives_each_tool_call_a_distinct_id_even_with_identical_names() {
    let m = OllamaMessage {
        role: "assistant".into(),
        tool_calls: Some(vec![
            OllamaToolCall {
                id: None,
                function: OllamaToolCallFunction {
                    index: 0,
                    name: "get_weather".into(),
                    arguments: serde_json::json!({ "city": "nyc" }),
                },
            },
            OllamaToolCall {
                id: None,
                function: OllamaToolCallFunction {
                    index: 0,
                    name: "get_weather".into(),
                    arguments: serde_json::json!({ "city": "sf" }),
                },
            },
        ]),
        ..Default::default()
    };
    let oai = ollama_message_to_oai(&m);
    let calls = oai.tool_calls.expect("tool_calls must be carried over");
    assert_eq!(calls.len(), 2);
    assert_ne!(
        calls[0].id, calls[1].id,
        "two tool calls in one message must never share an id"
    );
}

/// `/api/generate` fields Ollama renders itself are refused, not
/// silently dropped; `system` and `images` are honoured.
#[tokio::test]
async fn generate_refuses_what_it_cannot_render() {
    for (field, value) in [
        ("raw", serde_json::json!(true)),
        ("suffix", serde_json::json!("}")),
        ("template", serde_json::json!("{{ .Prompt }}")),
    ] {
        let mut body = serde_json::json!({ "model": "docker.io/ai/m", "prompt": "x" });
        body[field] = value;
        let req: OllamaGenerateRequest = serde_json::from_value(body).unwrap();
        let err = handle_ollama_generate(State(test_state()), HeaderMap::new(), Json(req))
            .await
            .err()
            .unwrap_or_else(|| panic!("{field} accepted"));
        assert_eq!(err.1, StatusCode::BAD_REQUEST, "{field}");
        assert!(err.0.to_string().contains(field), "{field}: {}", err.0);
    }
    // `raw: false` and an empty suffix are the defaults, not a request.
    let req: OllamaGenerateRequest = serde_json::from_value(
        serde_json::json!({ "model": "docker.io/ai/m", "prompt": "", "raw": false, "suffix": "" }),
    )
    .unwrap();
    assert!(!req.raw);
}

/// Ollama's own range and message, on both routes, before a model is loaded.
#[tokio::test]
async fn ollama_routes_refuse_a_top_logprobs_out_of_range() {
    for top_logprobs in [-1, 21] {
        let body = serde_json::json!({
            "model": "docker.io/ai/m", "prompt": "x", "logprobs": true, "top_logprobs": top_logprobs,
            "messages": [{ "role": "user", "content": "x" }],
        });
        let req: OllamaGenerateRequest = serde_json::from_value(body.clone()).unwrap();
        let generate =
            handle_ollama_generate(State(test_state()), HeaderMap::new(), Json(req)).await;
        let chat = handle_ollama_chat(
            State(test_state()),
            HeaderMap::new(),
            Json(chat_request(body)),
        )
        .await;
        for reply in [generate, chat] {
            let Err(err) = reply else {
                panic!("{top_logprobs} accepted");
            };
            assert_eq!(err.1, StatusCode::BAD_REQUEST);
            assert_eq!(err.0.to_string(), "top_logprobs must be between 0 and 20");
        }
    }
}

#[test]
fn ollama_message_to_oai_sends_wav_as_input_audio() {
    use base64::Engine as _;
    let mut wav = b"RIFF\x58\x02\x00\x00WAVEfmt ".to_vec();
    wav.resize(64, 0);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
    let m = OllamaMessage {
        role: "user".into(),
        content: "transcribe".into(),
        images: Some(vec![b64.clone()]),
        ..Default::default()
    };
    let oai = ollama_message_to_oai(&m);
    assert_eq!(
        oai.content,
        serde_json::json!([
            { "type": "text", "text": "transcribe" },
            { "type": "input_audio", "input_audio": { "data": b64, "format": "wav" } }
        ])
    );
    assert!(!is_wav_base64("Zm9v"));
    assert!(!is_wav_base64("data:image/png;base64,Zm9v"));
}

// -- Streaming tool-call accumulation (/api/chat) -------------------------

// -- llmman's own API ----------------------------------------------------

/// A catalog to serve, without the network. Its key variable is one
/// nothing exports, so `key_set` is false even in a shell that has a
/// real OpenRouter key.
fn fixture_catalog() -> crate::providers::Catalog {
    crate::providers::Catalog::from_json(
        br#"{
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider",
                    "env": ["LLMMAN_TEST_PROVIDER_KEY_UNSET"],
                    "models": {
                        "z-model": { "cost": { "input": 2.5, "output": 10 } },
                        "a-model": {}
                    }
                }
            }"#,
    )
    .expect("fixture parses")
}

/// "Which providers are there" gets a count, not every model id.
#[test]
fn the_provider_listing_reports_model_counts_not_model_ids() {
    let catalog = fixture_catalog();
    let summaries: Vec<ProviderSummary> = catalog
        .iter()
        .map(|p| ProviderSummary::new(&test_state(), p))
        .collect();
    let json = serde_json::to_value(&summaries).unwrap();
    assert_eq!(json[0]["id"], "openrouter");
    assert_eq!(json[0]["name"], "OpenRouter");
    assert_eq!(json[0]["key_env"], "LLMMAN_TEST_PROVIDER_KEY_UNSET");
    assert_eq!(json[0]["models"], 2);
    assert_eq!(json[0]["key_set"], false);
    assert_eq!(json[0]["key_usable"], false);
}

/// The per-provider route carries the models themselves, sorted by
/// id (`list --provider` prints them straight through) and priced
/// where models.dev prices them.
#[test]
fn a_single_provider_carries_its_models_and_their_prices() {
    let catalog = fixture_catalog();
    let provider = catalog.get("openrouter").unwrap();
    let json = serde_json::to_value(ProviderResponse::new(&test_state(), provider)).unwrap();
    assert_eq!(json["base_url"], "https://openrouter.ai/api/v1");
    assert_eq!(
        json["models"],
        serde_json::json!([
            { "id": "a-model", "chat": true, "vision": false },
            { "id": "z-model", "chat": true, "vision": false,
              "cost": { "input": 2.5, "output": 10.0 } },
        ])
    );
}

/// `key_set` is the whole of what a client is told about a key.
#[test]
fn provider_responses_carry_no_api_key() {
    let catalog = fixture_catalog();
    let provider = catalog.get("openrouter").unwrap();
    for json in [
        serde_json::to_value(ProviderSummary::new(&test_state(), provider)).unwrap(),
        serde_json::to_value(ProviderResponse::new(&test_state(), provider)).unwrap(),
    ] {
        let fields: Vec<&String> = json.as_object().unwrap().keys().collect();
        assert!(
            !fields.iter().any(|f| f.contains("api_key")),
            "{fields:?} carries a key"
        );
    }
}

/// A provider `llmman.conf` defines tells its clients it takes no
/// key and names no variable, so `launch`/`run` know not to demand
/// one — and the listing does not print a `null` where a variable
/// name goes.
#[test]
fn a_configured_provider_reports_its_key_as_optional() {
    let catalog = fixture_catalog().with_configured(&[crate::config::ConfiguredProvider {
        id: "inferencebox".into(),
        name: "Inference box".into(),
        base_url: "http://inferencebox:8000/v1".into(),
        wire: Wire::OpenAi,
        key_env: None,
    }]);
    let provider = catalog.get("inferencebox").unwrap();
    let json = serde_json::to_value(ProviderSummary::new(&test_state(), provider)).unwrap();
    assert_eq!(json["key_optional"], true);
    assert_eq!(json["key_set"], false);
    assert!(json.get("key_env").is_none(), "{json}");
    assert_eq!(json["base_url"], "http://inferencebox:8000/v1");
    // The catalog entry is untouched, and still demands its key.
    let json = serde_json::to_value(ProviderSummary::new(
        &test_state(),
        catalog.get("openrouter").unwrap(),
    ))
    .unwrap();
    assert_eq!(json["key_optional"], false);
}

/// A keyless target sends no credential header at all — not an empty
/// bearer, which vLLM and llama-server reject as a malformed token —
/// while the Anthropic wire still gets its version header.
#[test]
fn a_keyless_remote_target_sends_no_credential_header() {
    let client = Client::new();
    let keyless = |wire: Wire| {
        Target::Remote(Arc::new(RemoteTarget {
            provider: "inferencebox".into(),
            base_url: "http://inferencebox:8000/v1".into(),
            wire,
            model: "m".into(),
            max_output: None,
            cost: None,
            credential: None,
            auth: Default::default(),
            session: None,
        }))
    };
    let headers = |target: &Target| {
        target
            .authorize(client.post("http://inferencebox:8000/v1/x"))
            .build()
            .unwrap()
            .headers()
            .clone()
    };
    let openai = headers(&keyless(Wire::OpenAi));
    assert!(
        openai.get(reqwest::header::AUTHORIZATION).is_none(),
        "{openai:?}"
    );
    let anthropic = headers(&keyless(Wire::Anthropic));
    assert!(anthropic.get("x-api-key").is_none(), "{anthropic:?}");
    assert_eq!(
        anthropic.get("anthropic-version").unwrap(),
        crate::wire::anthropic::VERSION
    );
    // And with a key, the header is back.
    let keyed = headers(&remote_target_on(
        "http://inferencebox:8000/v1",
        Wire::OpenAi,
    ));
    assert_eq!(
        keyed.get(reqwest::header::AUTHORIZATION).unwrap(),
        "Bearer sk-test"
    );
}

/// opencode's Go gateway needs a session id and an identifying User-Agent
/// on every request. A daemon-wide id stands in when the caller sent none,
/// stays stable across requests, and gives way to the caller's own id.
#[test]
fn an_opencode_go_target_sends_a_session_and_user_agent() {
    let client = Client::new();
    let build = |target: RemoteTarget| {
        Target::Remote(Arc::new(target))
            .authorize(client.post("http://x/v1/chat/completions"))
            .build()
            .unwrap()
    };

    let req1 = build(remote("opencode-go", "m", Wire::OpenAi));
    let session1 = req1
        .headers()
        .get("x-opencode-session")
        .expect("x-opencode-session missing")
        .to_str()
        .unwrap()
        .to_owned();
    assert!(!session1.is_empty());
    let ua1 = req1
        .headers()
        .get(reqwest::header::USER_AGENT)
        .expect("User-Agent missing")
        .to_str()
        .unwrap();
    assert!(
        ua1.starts_with("llmman/"),
        "expected llmman/<ver>, got {ua1}"
    );

    // A second build must reuse the same daemon session id.
    let req2 = build(remote("opencode-go", "m", Wire::OpenAi));
    let session2 = req2
        .headers()
        .get("x-opencode-session")
        .unwrap()
        .to_str()
        .unwrap();
    assert_eq!(session1, session2, "daemon session must be stable");

    // A caller's own session id is sent in place of the daemon's.
    let with_session = RemoteTarget {
        session: Some("conv-1".into()),
        ..remote("opencode-go", "m", Wire::OpenAi)
    };
    let req3 = build(with_session);
    assert_eq!(
        req3.headers()
            .get("x-opencode-session")
            .unwrap()
            .to_str()
            .unwrap(),
        "conv-1"
    );

    // Other providers must not get the header.
    for provider in ["openrouter", "opencode", "anthropic"] {
        let req = build(remote(provider, "m", Wire::OpenAi));
        assert!(
            req.headers().get("x-opencode-session").is_none(),
            "{provider} should not send x-opencode-session"
        );
    }
}

/// `client_opencode_session` reads the caller's header trimmed, and treats
/// an empty or absent one as no session at all.
#[test]
fn client_opencode_session_reads_the_callers_header() {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
    let mut h = HeaderMap::new();
    h.insert(
        HeaderName::from_static("x-opencode-session"),
        HeaderValue::from_static(" conv-1 "),
    );
    assert_eq!(client_opencode_session(Some(&h)), Some("conv-1".to_owned()));

    // Empty value -> None.
    let mut h2 = HeaderMap::new();
    h2.insert(
        HeaderName::from_static("x-opencode-session"),
        HeaderValue::from_static("   "),
    );
    assert_eq!(client_opencode_session(Some(&h2)), None);

    // Missing header -> None.
    assert_eq!(client_opencode_session(Some(&HeaderMap::new())), None);

    // No headers at all -> None.
    assert_eq!(client_opencode_session(None), None);
}

#[test]
fn only_an_opencode_go_target_adopts_the_callers_session() {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
    let mut h = HeaderMap::new();
    h.insert(
        HeaderName::from_static(OPENCODE_SESSION_HEADER),
        HeaderValue::from_static("conv-1"),
    );

    // opencode-go adopts the caller's session
    let mut t = remote("opencode-go", "m", Wire::OpenAi);
    t.adopt_session(Some(&h));
    assert_eq!(t.session, Some("conv-1".into()));

    // other providers do not
    for provider in ["openrouter", "opencode", "anthropic"] {
        let mut t = remote(provider, "m", Wire::OpenAi);
        t.adopt_session(Some(&h));
        assert!(t.session.is_none(), "{provider} should not adopt a session");
    }

    // opencode-go with no headers also produces None (daemon fallback applies in authorize)
    let mut t = remote("opencode-go", "m", Wire::OpenAi);
    t.adopt_session(None);
    assert!(t.session.is_none());
}

/// `resolve_remote_target` is where a caller's `x-opencode-session` is
/// adopted: an opencode-go target keeps it, any other provider drops it.
/// Pins the production call to `adopt_session`, not just the method.
#[tokio::test]
async fn resolve_remote_target_adopts_the_session_for_opencode_go_only() {
    // Takes the lock every catalog-holding test shares; the catalog it
    // holds is replaced with one that knows both providers below.
    let _fx = ProviderKeyFixture::new("resolve-opencode-session");
    crate::providers::hold_catalog_for_tests(
        r#"{
            "opencode-go": {"id": "opencode-go", "name": "OpenCode Go",
                "api": "https://opencode.ai/zen/go/v1",
                "npm": "@ai-sdk/openai-compatible",
                "env": ["LLMMAN_TEST_PROVIDER_KEY_UNSET"],
                "models": {"m": {}}},
            "openrouter": {"id": "openrouter", "name": "OpenRouter",
                "api": "https://openrouter.ai/api/v1",
                "npm": "@openrouter/ai-sdk-provider",
                "env": ["LLMMAN_TEST_PROVIDER_KEY_UNSET"],
                "models": {"m": {}}}
        }"#,
    );
    let state = test_state();
    // The caller's own key, so the daemon's environment never matters.
    let headers = headers_with(&[
        ("authorization", "Bearer sk-test"),
        (OPENCODE_SESSION_HEADER, "conv-1"),
    ]);

    let Some(Target::Remote(go)) =
        resolve_remote_target(&state, "llmman.provider/opencode-go/m", Some(&headers))
            .await
            .unwrap()
    else {
        panic!("an opencode-go reference resolves to a remote target");
    };
    assert_eq!(go.session.as_deref(), Some("conv-1"));

    let Some(Target::Remote(other)) =
        resolve_remote_target(&state, "llmman.provider/openrouter/m", Some(&headers))
            .await
            .unwrap()
    else {
        panic!("an openrouter reference resolves to a remote target");
    };
    assert!(
        other.session.is_none(),
        "openrouter must not adopt the caller's session"
    );
}

/// A stand-in for opencode's Go gateway, which answers 400 MissingSessionID
/// to any request without `x-opencode-session`. Both routes below must get
/// past it, so the test fails if `authorize` stops sending the header.
#[tokio::test]
async fn opencode_go_requests_carry_a_session_on_both_routes() {
    use axum::routing::post;
    async fn gateway(headers: HeaderMap) -> Response {
        if headers.get("x-opencode-session").is_none() {
            return (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"type":"MissingSessionID"}}"#,
            )
                .into_response();
        }
        (
            [("content-type", "application/json")],
            r#"{"id":"r1","object":"response","model":"m","output":[]}"#,
        )
            .into_response()
    }
    let app = Router::new()
        .route("/v1/responses", post(gateway))
        .route("/v1/chat/completions", post(gateway));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let target = Target::Remote(Arc::new(RemoteTarget {
        base_url: format!("http://{addr}/v1"),
        ..remote("opencode-go", "m", Wire::OpenAi)
    }));

    let chat = serde_json::json!({
        "model": "m",
        "messages": [{ "role": "user", "content": "hello" }]
    });
    let upstream = send_chat_completion(&Client::new(), &target, &chat, "m")
        .await
        .unwrap();
    assert_eq!(upstream.status, StatusCode::OK);

    let state = test_state();
    let responses = serde_json::json!({ "model": "m", "input": "hi", "stream": false });
    let resp = remote_responses(
        &state.0.client,
        &target,
        &HeaderMap::new(),
        responses,
        None,
        ActivityGuard::new(&state, "m"),
        "llmman.provider/opencode-go/m".to_string(),
    )
    .await
    .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

/// The models of a configured provider come from its own `/models`,
/// so `list --provider inferencebox` shows what the box actually serves; a
/// box that is down or lacks the route costs an empty list, never an
/// error, since requests can still go to it.
#[tokio::test]
async fn a_configured_providers_models_are_asked_of_its_endpoint() {
    // A mock vLLM: `/v1/models` in OpenAI's list shape, recording the
    // headers it was sent; nothing else.
    let seen: Arc<tokio::sync::Mutex<Vec<HeaderMap>>> = Arc::default();
    let captured = seen.clone();
    let app = Router::new().route(
        "/v1/models",
        get(move |headers: HeaderMap| async move {
            captured.lock().await.push(headers);
            Json(serde_json::json!({ "object": "list", "data": [
                { "id": "qwen3-coder", "object": "model" },
                { "id": "gemma4", "object": "model", "context_length": 131072,
                  "architecture": { "input_modalities": ["text", "image"] },
                  "top_provider": { "max_completion_tokens": 8192 } },
                { "id": "gemma4", "object": "model" }
            ]}))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!(
        "http://127.0.0.1:{}/v1",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let provider =
        crate::providers::Provider::from_configured(&crate::config::ConfiguredProvider {
            id: "inferencebox".into(),
            name: "inferencebox".into(),
            base_url: base.clone(),
            wire: Wire::OpenAi,
            key_env: None,
        });
    let state = test_state();
    let models = configured_provider_models(&state, &provider).await;
    assert_eq!(
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["gemma4", "qwen3-coder"]
    );
    assert_eq!(
        (models[0].max_context, models[0].max_output),
        (Some(131_072), Some(8192))
    );
    assert!(models[0].caps.vision && !models[1].caps.vision);
    let calls = seen.lock().await;
    assert!(
        calls[0].get("authorization").is_none(),
        "a keyless provider was sent a bearer: {:?}",
        calls[0]
    );
    drop(calls);

    // Nothing listening: an empty list, not a failure.
    let mut down = provider.clone();
    down.base_url = "http://127.0.0.1:9/v1".into();
    assert!(configured_provider_models(&state, &down).await.is_empty());

    // The Anthropic wire has no /models, and is not asked.
    let mut anthropic = provider.clone();
    anthropic.wire = Wire::Anthropic;
    assert!(configured_provider_models(&state, &anthropic)
        .await
        .is_empty());
    assert_eq!(seen.lock().await.len(), 1, "no second request was made");
}

/// A model list past the size read is no list, rather than memory spent.
#[tokio::test]
async fn an_oversized_model_list_is_not_read() {
    let app = Router::new().route(
        "/v1/models",
        get(|| async {
            let padding = " ".repeat(CONFIGURED_MODELS_MAX_BYTES);
            format!(r#"{{"data":[{{"id":"gemma4"}}]{padding}}}"#)
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let provider = crate::providers::Provider::new("box", &base, Wire::OpenAi);
    assert!(configured_provider_models(&test_state(), &provider)
        .await
        .is_empty());
}

/// A configured provider's `/v1/models` names every kind of model it
/// serves; only what can chat is offered, and an embedding or speech id is
/// never a provider's default start.
#[test]
fn a_configured_providers_non_chat_ids_are_not_chat_models() {
    for id in [
        "text-embedding-3-small",
        "bge-reranker-v2",
        "whisper-1",
        "kokoro-tts",
        "gpt-image-1",
        "dall-e-3",
    ] {
        assert!(!crate::providers::Model::new(id).caps.chat, "{id}");
    }
    for id in ["qwen3-coder", "gemma4", "gpt-4o-audio-preview"] {
        assert!(crate::providers::Model::new(id).caps.chat, "{id}");
    }
}

/// `GET /llmman/models` answers with the stored models when the hosted
/// catalog cannot be had: no cache, no configured provider, no network.
#[tokio::test]
async fn the_model_list_is_answered_without_a_provider_catalog() {
    let dir = fresh_store_dir("models-offline");
    let state = test_state_at(dir.clone());
    let store = OciStore::open(&dir).unwrap();
    store_one_model(&store, "offline-a", "text/plain", "README.md", b"a");
    let answer = models_answer(
        &state,
        Err(AppError(anyhow!("no route"), StatusCode::BAD_GATEWAY)),
    )
    .await;
    let _ = std::fs::remove_dir_all(&dir);
    let answer = serde_json::to_value(answer.ok().unwrap().0).unwrap();
    assert_eq!(answer["providers"], serde_json::json!([]));
    assert_eq!(answer["local"][0]["name"], "docker.io/ai/offline-a:latest");
}

/// An older fetch that finishes after a newer one does not replace its list.
#[test]
fn an_older_configured_models_fetch_does_not_replace_a_newer_one() {
    let (older, newer) = (Instant::now(), Instant::now() + Duration::from_secs(1));
    let id = "remember-test";
    let model = |id: &str| [crate::providers::Model::new(id)];
    remember_configured_models(id, newer, &model("new"));
    remember_configured_models(id, older, &model("old"));
    assert_eq!(CONFIGURED_MODELS.lock().unwrap()[id].1, model("new"));
    remember_configured_models(id, newer + Duration::from_secs(1), &model("newest"));
    assert_eq!(CONFIGURED_MODELS.lock().unwrap()[id].1, model("newest"));
}

// -- Idle-timeout auto-unload reaper --------------------------------------

/// The container arm reports the engine it runs, not the runtime that
/// runs it. `tokio::test` because the fixture spawns a real child.
#[tokio::test]
async fn the_engine_label_names_the_engine_not_the_runtime() {
    for (engine, expected) in [
        (Engine::LlamaServer, "llama-server"),
        (Engine::Vllm, "vllm"),
        (Engine::VllmOmni, "vllm-omni"),
        (Engine::Sglang, "sglang"),
        (Engine::Mlx, "mlx"),
        (Engine::Ds4, "ds4"),
        (Engine::Speech, "speech"),
    ] {
        assert_eq!(
            running_model_fixture_with_engine(engine, None).engine_label(),
            expected
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn backend_wire_model_is_the_canonical_name_for_every_engine_except_mlx() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "llama-model".into(),
            running_model_fixture_with_engine(Engine::LlamaServer, None),
        );
        mgr.running.insert(
            "vllm-model".into(),
            running_model_fixture_with_engine(Engine::Vllm, None),
        );
        mgr.running.insert(
            "sglang-model:latest".into(),
            running_model_fixture_with_engine(Engine::Sglang, Some("sglang-model-latest")),
        );
        mgr.running.insert(
            "mlx-model".into(),
            running_model_fixture_with_engine(Engine::Mlx, Some("/cache/mlx-model/abcd")),
        );
        mgr.running.insert(
            "ds4-model".into(),
            running_model_fixture_with_engine(Engine::Ds4, None),
        );
    }

    assert_eq!(
        backend_wire_model(&state, &Target::Local(0), "llama-model").await,
        "llama-model"
    );
    assert_eq!(
        backend_wire_model(&state, &Target::Local(0), "vllm-model").await,
        "vllm-model"
    );
    assert_eq!(
        backend_wire_model(&state, &Target::Local(0), "ds4-model").await,
        "ds4-model"
    );
    // sglang: the colon-free --served-model-name (see sglang_served_model_name).
    assert_eq!(
        backend_wire_model(&state, &Target::Local(0), "sglang-model:latest").await,
        "sglang-model-latest"
    );
    assert_eq!(
            backend_wire_model(&state, &Target::Local(0), "mlx-model").await,
            "/cache/mlx-model/abcd",
            "an Engine::Mlx backend must be addressed by its real directory path, not its human-readable name"
        );
    let peer = aggregation::target(&state, "http://peer".into());
    assert_eq!(
        backend_wire_model(&state, &peer, "mlx-model").await,
        "mlx-model",
        "the path is this node's"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn backend_wire_model_falls_back_to_the_canonical_name_when_not_running() {
    let state = test_state();
    assert_eq!(
        backend_wire_model(&state, &Target::Local(0), "not-running").await,
        "not-running"
    );
}

/// A remote provider knows nothing of `providers::REMOTE_PREFIX` — it
/// must receive its own bare model id, with the routing prefix llmman
/// added stripped back off, and without consulting `running` at all
/// (a provider-routed model is never in it).
#[tokio::test(flavor = "multi_thread")]
async fn backend_wire_model_strips_the_routing_prefix_for_a_remote_target() {
    let state = test_state();
    let target = remote_target("https://example.invalid/v1");
    assert_eq!(
        backend_wire_model(&state, &target, "llmman.provider/mockprov/mock-model").await,
        "mock-model"
    );
}

/// Regression test for a CodeRabbit nitpick in review:
/// `proxy_openai_passthrough`'s `/v1/embeddings` guard must be able
/// to answer "would this already-running model be served by
/// Engine::Mlx" from a plain map lookup — no backend spawn, no
/// model load — for the common case of a repeated embeddings
/// request against a model that's already loaded.
#[tokio::test(flavor = "multi_thread")]
async fn would_use_mlx_finds_an_already_running_mlx_model_without_touching_disk_or_a_process() {
    let state = test_state();
    // A reference already in canonical form (host + owner/repo +
    // explicit tag) so shortnames::resolve/default_tag
    // and canonical_ref (which no-ops against this test's empty
    // store — see its own doc comment) all leave it unchanged,
    // matching the same key this inserts into `mgr.running` under.
    let model_ref = "hf.co/mlx-community/foo:latest";
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            model_ref.to_string(),
            running_model_fixture_with_engine(Engine::Mlx, Some("/cache/foo/abcd")),
        );
    }
    assert_eq!(
        would_use_mlx(&state, model_ref).await,
        Some(model_ref.to_string())
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn would_use_mlx_is_none_for_an_already_running_non_mlx_model() {
    let state = test_state();
    let model_ref = "hf.co/mlx-community/foo:latest";
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            model_ref.to_string(),
            running_model_fixture_with_engine(Engine::LlamaServer, None),
        );
    }
    assert_eq!(would_use_mlx(&state, model_ref).await, None);
}

/// `would_use_mlx` must say `None` for a model that isn't running yet
/// at all: on a host `use_mlx_for_safetensors` rules out (not Apple
/// Silicon macOS) trivially, and on one it doesn't because the test
/// state's empty store has nothing to resolve the reference to — in
/// neither case does it touch a process or install anything.
#[tokio::test(flavor = "multi_thread")]
async fn would_use_mlx_is_none_when_not_running_and_this_host_never_uses_mlx() {
    let state = test_state();
    assert_eq!(
        would_use_mlx(&state, "hf.co/mlx-community/not-loaded-yet:latest").await,
        None
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn reap_idle_models_unloads_only_idle_expired_models_not_in_flight_or_forever() {
    // Holds the counter lock: this unloads through the production
    // path, so its increment must not land inside another test's
    // before/after window (see `metrics::GLOBAL_COUNTER_TEST_LOCK`).
    let _serialised = metrics::GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "expired-and-idle".into(),
            running_model_fixture(Some(Duration::from_secs(1)), Duration::from_secs(10), 0),
        );
        mgr.running.insert(
            "expired-but-in-flight".into(),
            running_model_fixture(Some(Duration::from_secs(1)), Duration::from_secs(10), 1),
        );
        mgr.running.insert(
            "expired-but-forever".into(),
            running_model_fixture(None, Duration::from_secs(10), 0),
        );
        mgr.running.insert(
            "not-yet-expired".into(),
            running_model_fixture(Some(Duration::from_secs(300)), Duration::from_secs(1), 0),
        );
        let mut speech = running_model_fixture_with_engine(Engine::Speech, None);
        speech.keep_alive = Some(Duration::from_secs(1));
        speech.last_active = Instant::now() - Duration::from_secs(10);
        mgr.running.insert("expired-speech-worker".into(), speech);
    }

    reap_idle_models_once(&state).await;

    let mgr = state.0.manager.lock().await;
    assert!(
        !mgr.running.contains_key("expired-and-idle"),
        "an idle model past its keep_alive deadline must be unloaded"
    );
    assert!(
        !mgr.running.contains_key("expired-speech-worker"),
        "a speech worker is unloaded like every other local process"
    );
    assert!(
        mgr.running.contains_key("expired-but-in-flight"),
        "a model with an in-flight request must survive regardless of its deadline"
    );
    assert!(
        mgr.running.contains_key("expired-but-forever"),
        "keep_alive: None (forever) must never be reaped"
    );
    assert!(
        mgr.running.contains_key("not-yet-expired"),
        "a model whose keep_alive deadline hasn't passed yet must survive"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn evict_other_models_evicts_everything_except_the_target_and_in_flight_models() {
    // Holds the counter lock: this unloads through the production
    // path, so its increment must not land inside another test's
    // before/after window (see `metrics::GLOBAL_COUNTER_TEST_LOCK`).
    let _serialised = metrics::GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "the-model-being-loaded".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
        mgr.running.insert(
            "idle-other-model".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
        mgr.running.insert(
            "busy-other-model".into(),
            running_model_fixture(None, Duration::from_secs(0), 1),
        );
    }

    let evicted_anything = evict_other_models(&state, "the-model-being-loaded").await;
    assert!(evicted_anything);

    let mgr = state.0.manager.lock().await;
    assert!(
        mgr.running.contains_key("the-model-being-loaded"),
        "the model ensure_model is trying to load isn't itself an eviction target"
    );
    assert!(
        !mgr.running.contains_key("idle-other-model"),
        "an idle other model should be evicted to free memory"
    );
    assert!(
        mgr.running.contains_key("busy-other-model"),
        "a model with an in-flight request must survive eviction, same as reap_idle_models"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_image_model_load_unloads_only_idle_image_models() {
    let _serialised = metrics::GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let state = test_state();
    let media = |in_flight| {
        let mut m = running_model_fixture(None, Duration::ZERO, in_flight);
        m.media = true;
        m
    };
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert("idle-image".into(), media(0));
        mgr.running.insert("busy-image".into(), media(1));
        mgr.running.insert(
            "idle-chat".into(),
            running_model_fixture(None, Duration::ZERO, 0),
        );
    }
    let slot = super::media::evict_idle_media_models(&state, "new-image").await;
    {
        let mgr = state.0.manager.lock().await;
        assert!(!mgr.running.contains_key("idle-image"));
        assert!(mgr.running.contains_key("busy-image"));
        assert!(mgr.running.contains_key("idle-chat"));
        // the freed slot is the new load's, reserved in the same step
        assert_eq!(mgr.pending_loads, 1);
    }
    assert!(slot.is_some());
    // nothing to unload: nothing reserved
    assert!(super::media::evict_idle_media_models(&state, "new-image")
        .await
        .is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn evict_other_models_reports_nothing_evicted_when_nothing_is_evictable() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "the-model-being-loaded".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
    }

    assert!(!evict_other_models(&state, "the-model-being-loaded").await);
}

/// Regression test: a cache hit must claim `in_flight`, exactly like
/// a fresh load's own insert, so `enforce_max_loaded_models` can
/// never see it as idle in the window between `ensure_model`
/// returning and the caller's own `begin_activity`/
/// `refresh_activity` — see `check_running`'s doc comment.
#[tokio::test(flavor = "multi_thread")]
async fn check_running_claims_in_flight_on_a_live_hit() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running
            .insert("m".into(), running_model_fixture(None, Duration::ZERO, 0));
    }

    // Held, not dropped immediately — otherwise its own release
    // could already have run by the next line.
    let (_, _guard) = check_running(&state, "m").await.unwrap();
    assert_eq!(
        state.0.manager.lock().await.running["m"].in_flight,
        1,
        "a cache hit must claim in_flight so it can't be evicted before the caller claims it"
    );
}

/// Regression test: the claim `check_running`/`ensure_model` hands
/// back must release itself even if the caller's task is dropped
/// before ever reaching `begin_activity`/`refresh_activity` — the
/// whole point of returning an [`ActivityGuard`] instead of a plain
/// bool/count.
#[tokio::test(flavor = "multi_thread")]
async fn an_unclaimed_activity_guard_still_releases_on_drop() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running
            .insert("m".into(), running_model_fixture(None, Duration::ZERO, 0));
    }

    let (_, guard) = check_running(&state, "m").await.unwrap();
    assert_eq!(state.0.manager.lock().await.running["m"].in_flight, 1);

    drop(guard); // simulates the caller's task being cancelled here
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        state.0.manager.lock().await.running["m"].in_flight,
        0,
        "the claim must still be released even if never handed off"
    );
}

#[test]
fn try_admit_rejects_once_the_cap_is_reached_and_releases_on_drop() {
    // A dedicated counter, not the real PENDING_REQUESTS — isolates
    // this from other tests running in parallel.
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    let first = try_admit_against(&COUNTER, 1).expect("first admission under the cap must succeed");
    assert!(
        try_admit_against(&COUNTER, 1).is_err(),
        "a second admission at the cap must be rejected"
    );

    drop(first);
    assert!(
        try_admit_against(&COUNTER, 1).is_ok(),
        "dropping an admitted guard must free its slot for the next caller"
    );
}

#[test]
fn try_admit_with_a_zero_cap_admits_one_at_a_time_not_none_or_unbounded() {
    // Approximates Ollama's own unbuffered pendingReqCh at
    // OLLAMA_MAX_QUEUE=0 — neither "reject everything" nor
    // "unbounded".
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let first = try_admit_against(&COUNTER, 0).expect("one admission must still succeed");
    assert!(
        try_admit_against(&COUNTER, 0).is_err(),
        "a second concurrent admission must still be rejected"
    );
    drop(first);
    assert!(
        try_admit_against(&COUNTER, 0).is_ok(),
        "dropping the first must free the slot for the next caller"
    );
}

#[test]
fn default_allowed_origins_covers_every_scheme_and_localhost_spelling() {
    let origins = default_allowed_origins();
    for expected in [
        "http://localhost:*",
        "https://localhost:*",
        "http://127.0.0.1:*",
        "https://127.0.0.1:*",
        "http://0.0.0.0:*",
        "https://0.0.0.0:*",
        "http://[::1]:*",
        "https://[::1]:*",
    ] {
        assert!(
            origins.iter().any(|o| o == expected),
            "missing default origin pattern {expected:?}"
        );
    }
}

#[test]
fn origin_matches_a_trailing_wildcard_port_pattern() {
    assert!(origin_matches(
        "http://localhost:3000",
        "http://localhost:*"
    ));
    assert!(origin_matches("http://localhost:1", "http://localhost:*"));
    assert!(origin_matches("http://localhost:", "http://localhost:*"));
    assert!(!origin_matches(
        "http://evil.example:3000",
        "http://localhost:*"
    ));
    assert!(!origin_matches(
        "http://localhost.evil.example",
        "http://localhost:*"
    ));
}

#[test]
fn origin_matches_a_wildcard_anywhere_in_the_pattern() {
    // Subdomain wildcard, mirroring gin-contrib/cors's own
    // AllowWildcard (not just llmman's default `:*` port entries).
    assert!(origin_matches(
        "https://foo.example.com",
        "https://*.example.com"
    ));
    assert!(!origin_matches(
        "https://example.com",
        "https://*.example.com"
    ));
    // A bare "*" allows every origin.
    assert!(origin_matches("https://anything.at.all", "*"));
    // More than one '*' never matches.
    assert!(!origin_matches("https://example.com", "https://*.*.com"));
}

#[test]
fn origin_matches_a_plain_pattern_only_byte_for_byte() {
    assert!(origin_matches("https://example.com", "https://example.com"));
    assert!(!origin_matches(
        "https://example.com:8080",
        "https://example.com"
    ));
    assert!(!origin_matches("http://example.com", "https://example.com"));
}

#[test]
fn allowed_origins_from_env_always_includes_the_localhost_defaults() {
    let origins = allowed_origins_from_env();
    assert!(origins.iter().any(|o| o == "http://localhost:*"));
}

/// Unbounded is the default, so skipping the reservation here would
/// leave `llmman_models_loading` reading zero on almost every daemon.
#[tokio::test(flavor = "multi_thread")]
async fn enforce_max_loaded_models_evicts_nothing_but_still_reserves_when_unbounded() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "m1".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
    }
    let mut guard = enforce_max_loaded_models(&state, "wanted", 0)
        .await
        .expect("unbounded admits every load");
    {
        let mut mgr = state.0.manager.lock().await;
        assert_eq!(mgr.running.len(), 1, "nothing was evicted");
        assert_eq!(mgr.pending_loads, 1, "the load is still counted as loading");
        guard.release_into(&mut mgr);
        assert_eq!(mgr.pending_loads, 0);
    }
}

/// `Drop` can only *spawn* the decrement, so a load released that way
/// is briefly in `running` and still reserved. `release_into` puts the
/// release in the same locked step as the insert.
#[tokio::test(flavor = "multi_thread")]
async fn releasing_a_reservation_into_the_lock_leaves_no_double_counted_window() {
    let state = test_state();
    let mut guard = enforce_max_loaded_models(&state, "wanted", 0)
        .await
        .unwrap();

    let mut mgr = state.0.manager.lock().await;
    mgr.running.insert(
        "just-loaded".into(),
        running_model_fixture(None, Duration::from_secs(0), 1),
    );
    guard.release_into(&mut mgr);
    assert_eq!(mgr.running.len(), 1);
    assert_eq!(mgr.pending_loads, 0);
    drop(mgr);

    // And Drop must not release it a second time.
    drop(guard);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state.0.manager.lock().await.pending_loads, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn enforce_max_loaded_models_evicts_the_least_recently_active_idle_model_first() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "oldest-idle".into(),
            running_model_fixture(None, Duration::from_secs(300), 0),
        );
        mgr.running.insert(
            "newest-idle".into(),
            running_model_fixture(None, Duration::from_secs(1), 0),
        );
    }

    // Already at the cap (2 running, max_loaded 2) — a caller about
    // to insert a third must first free exactly one slot.
    assert!(enforce_max_loaded_models(&state, "wanted", 2).await.is_ok());

    let mgr = state.0.manager.lock().await;
    assert_eq!(mgr.running.len(), 1);
    assert!(
        !mgr.running.contains_key("oldest-idle"),
        "the least-recently-active idle model must be evicted first"
    );
    assert!(mgr.running.contains_key("newest-idle"));
}

/// Regression test: the freed slot from an eviction must already be
/// reserved (`pending_loads`) for the caller that triggered it, in
/// the same locked step as the removal — not left open for a
/// concurrent caller to steal while `stop_and_wait` is in flight.
#[tokio::test(flavor = "multi_thread")]
async fn enforce_max_loaded_models_reserves_its_own_slot_when_evicting() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "victim".into(),
            running_model_fixture(None, Duration::from_secs(300), 0),
        );
    }

    let guard = enforce_max_loaded_models(&state, "wanted", 1)
        .await
        .unwrap();
    let mgr = state.0.manager.lock().await;
    assert_eq!(mgr.running.len(), 0, "the sole idle model must be evicted");
    assert_eq!(
        mgr.pending_loads, 1,
        "the freed slot must already be reserved for this caller"
    );
    drop(mgr);
    drop(guard);
}

/// The loaded-model limit's own promise: once an eviction returns, the
/// evicted model's container is gone, not merely its `docker run` client,
/// so the next load does not start beside it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn eviction_stops_the_evicted_models_container_before_returning() {
    use crate::container::fake_runtime::{ended, FakeRuntime};
    let runtime = FakeRuntime::new("evict");
    let state = test_state();
    let (victim, container) = running_container_fixture(&runtime, Duration::from_secs(300));
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("victim".into(), victim);

    let guard = enforce_max_loaded_models(&state, "wanted", 1)
        .await
        .unwrap();

    assert!(ended(container), "the evicted container is still running");
    drop(guard);
}

#[cfg(unix)]
#[tokio::test]
async fn stopping_a_worker_group_leaves_nothing_for_drop_to_signal() {
    for engine in [Engine::Vllm, Engine::VllmOmni, Engine::Sglang] {
        let child = test_support::spawn_placeholder_process();
        let pid = child.id().unwrap();
        // Killing only the leader would leave this worker running.
        let mut worker = tokio::process::Command::new("sleep")
            .arg("60")
            .process_group(pid.try_into().unwrap())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut process = ModelProcess::Local(engine, child, Some(pid));

        process.stop_and_wait().await.unwrap();

        assert!(process.exit_status().is_some());
        tokio::time::timeout(Duration::from_secs(5), worker.wait())
            .await
            .expect("worker survived the group stop")
            .unwrap();
        assert!(matches!(process, ModelProcess::Local(_, _, None)));
    }
}

#[cfg(unix)]
#[tokio::test]
async fn stopping_a_missing_worker_group_is_a_noop() {
    // The child inherits our group. Its live PID cannot name another group.
    let mut child = tokio::process::Command::new("sleep")
        .arg("60")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut group = Some(child.id().unwrap());

    ModelProcess::stop_worker_group(&mut group).unwrap();
    assert_eq!(group, None);
    assert!(child.try_wait().unwrap().is_none());
    child.kill().await.unwrap();
}

/// A model that has left `running` for good keeps its slot taken until its
/// container is gone.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_unloaded_models_slot_is_reserved_until_its_container_is_gone() {
    use crate::container::fake_runtime::{ended, FakeRuntime};
    let runtime = FakeRuntime::new("slot");
    let state = test_state();
    let (model, pid) = running_container_fixture(&runtime, Duration::ZERO);
    let unloaded = {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert("m".into(), model);
        let unloaded = take_reserved(&state, &mut mgr, "m").unwrap();
        assert_eq!((mgr.running.len(), mgr.pending_loads), (0, 1));
        unloaded
    };

    stop_all(&state, vec![unloaded]).await.unwrap();

    assert!(ended(pid));
    for _ in 0..100 {
        if state.0.manager.lock().await.pending_loads == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the slot was never released");
}

/// A container whose stop failed is not a crashed backend: it stays listed
/// so a later stop retries it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_unconfirmed_container_is_not_dropped_as_a_crashed_backend() {
    use crate::container::fake_runtime::FakeRuntime;
    let runtime = FakeRuntime::new("unconfirmed-kept");
    let state = test_state();
    let (mut model, pid) = running_container_fixture(&runtime, Duration::ZERO);
    let ModelProcess::Container(_, _, container) = &mut model.process else {
        unreachable!()
    };
    FakeRuntime::lose_cli(container);
    let digest = model.digest.clone();
    let unloaded = {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert("m".into(), model);
        take_reserved(&state, &mut mgr, "m").unwrap()
    };
    assert!(stop_all(&state, vec![unloaded]).await.is_err());

    assert!(check_running(&state, "m").await.is_none());
    assert!(
        check_running_by_digest(&state, "m", &digest, None, &mut None)
            .await
            .is_none()
    );
    let err = refuse_unconfirmed(&state, "m", &digest).await.unwrap_err();
    assert_eq!(err.1, StatusCode::SERVICE_UNAVAILABLE);
    assert!(state.0.manager.lock().await.running.contains_key("m"));
    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
}

/// The slot stays taken while the container is still stopping.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn the_slot_stays_taken_while_the_container_is_stopping() {
    use crate::container::fake_runtime::FakeRuntime;
    let runtime = FakeRuntime::new("slot-held");
    runtime.stop_delay(2);
    let state = test_state();
    let (model, _) = running_container_fixture(&runtime, Duration::ZERO);
    let unloaded = {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert("m".into(), model);
        take_reserved(&state, &mut mgr, "m").unwrap()
    };
    let stop = tokio::spawn({
        let state = state.clone();
        async move { stop_all(&state, vec![unloaded]).await }
    });

    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(!stop.is_finished());
    assert_eq!(state.0.manager.lock().await.pending_loads, 1);
    stop.await.unwrap().unwrap();
}

/// A stop the runtime cannot confirm is reported, and the model stays in
/// `running` so its slot is not handed to another load.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_unconfirmed_stop_fails_the_unload_and_keeps_the_model() {
    use crate::container::fake_runtime::FakeRuntime;
    let runtime = FakeRuntime::new("unconfirmed-unload");
    let state = test_state();
    let (mut model, pid) = running_container_fixture(&runtime, Duration::ZERO);
    let ModelProcess::Container(_, _, container) = &mut model.process else {
        unreachable!()
    };
    FakeRuntime::lose_cli(container);
    let unloaded = {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert("m".into(), model);
        take_reserved(&state, &mut mgr, "m").unwrap()
    };

    let err = stop_all(&state, vec![unloaded]).await.unwrap_err();

    assert_eq!(err.1, StatusCode::SERVICE_UNAVAILABLE);
    assert!(state.0.manager.lock().await.running.contains_key("m"));
    assert!(check_running(&state, "m").await.is_none());
    assert!(state.0.manager.lock().await.running.contains_key("m"));
    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
}

/// Eviction must not start a replacement beside a container it could not
/// stop.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn eviction_fails_when_the_victims_container_cannot_be_confirmed_gone() {
    use crate::container::fake_runtime::FakeRuntime;
    let runtime = FakeRuntime::new("unconfirmed-evict");
    let state = test_state();
    let (mut victim, pid) = running_container_fixture(&runtime, Duration::from_secs(300));
    let ModelProcess::Container(_, _, container) = &mut victim.process else {
        unreachable!()
    };
    FakeRuntime::lose_cli(container);
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("victim".into(), victim);

    let err = enforce_max_loaded_models(&state, "wanted", 1)
        .await
        .unwrap_err();

    assert_eq!(err.1, StatusCode::SERVICE_UNAVAILABLE);
    assert!(state.0.manager.lock().await.running.contains_key("victim"));
    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn evicting_for_an_oom_retry_stops_the_containers_it_frees() {
    use crate::container::fake_runtime::{ended, FakeRuntime};
    let _serialised = metrics::GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let runtime = FakeRuntime::new("evict-oom");
    let state = test_state();
    let (idle, container) = running_container_fixture(&runtime, Duration::ZERO);
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("idle".into(), idle);

    assert!(evict_other_models(&state, "the-new-model").await);

    assert!(ended(container), "the evicted container is still running");
}

/// An expired keep-alive drops the model without waiting on it, so its
/// container has to be stopped by the drop.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn the_reaper_stops_an_expired_models_container() {
    use crate::container::fake_runtime::{ended, FakeRuntime};
    let runtime = FakeRuntime::new("reap");
    let state = test_state();
    let (mut expired, container) = running_container_fixture(&runtime, Duration::from_secs(10));
    expired.keep_alive = Some(Duration::from_secs(1));
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("expired".into(), expired);

    reap_idle_models_once(&state).await;
    tokio::task::spawn_blocking(|| crate::container::wait_for_stops(Duration::from_secs(30)))
        .await
        .unwrap();

    assert!(
        !state.0.manager.lock().await.running.contains_key("expired"),
        "the model is still listed"
    );
    assert!(ended(container), "the container is still running");
}

/// What the daemon does on SIGTERM or SIGINT, after the listener closes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn clearing_the_running_models_stops_every_container() {
    use crate::container::fake_runtime::{ended, FakeRuntime};
    let runtime = FakeRuntime::new("clear");
    let state = test_state();
    let mut pids = Vec::new();
    for name in ["one", "two"] {
        let (model, pid) = running_container_fixture(&runtime, Duration::ZERO);
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert(name.into(), model);
        pids.push(pid);
    }

    state.0.manager.lock().await.running.clear();
    tokio::task::spawn_blocking(|| crate::container::wait_for_stops(Duration::from_secs(30)))
        .await
        .unwrap();

    for pid in pids {
        assert!(ended(pid), "a container is still running");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn enforce_max_loaded_models_rejects_with_503_when_every_loaded_model_is_busy() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "busy-1".into(),
            running_model_fixture(None, Duration::from_secs(0), 1),
        );
    }

    let err = enforce_max_loaded_models(&state, "wanted", 1)
        .await
        .expect_err("every model at/over the cap is busy, so this must reject");
    assert_eq!(err.1, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        err.0.to_string(),
        "cannot load wanted now: LLMMAN_MAX_LOADED_MODELS is 1 and busy-1 is busy. \
         Try again when it is done, or raise the limit."
    );

    // Nothing evicted — a busy model must survive.
    assert_eq!(state.0.manager.lock().await.running.len(), 1);
}

#[test]
fn the_busy_error_names_every_busy_model_in_alphabetical_order() {
    let busy = ["b".to_string(), "c".to_string(), "a".to_string()];
    assert_eq!(
        every_model_busy_error("wanted", 3, busy.iter()),
        "cannot load wanted now: LLMMAN_MAX_LOADED_MODELS is 3 and a, b, c are busy. \
         Try again when one of them is done, or raise the limit."
    );
}

#[test]
fn the_ready_line_shows_the_slots_and_context_that_are_known() {
    let line = |slots, context| ready_line("m", 40123, slots, context);
    assert_eq!(
        line(Some(4), Some(65536)),
        "m ready on port 40123 (4 slots, context 65536)"
    );
    assert_eq!(line(Some(1), None), "m ready on port 40123 (1 slot)");
    assert_eq!(
        line(None, Some(4096)),
        "m ready on port 40123 (context 4096)"
    );
    assert_eq!(line(None, None), "m ready on port 40123");
}

/// Each backend says a different window than the 2048 configured here.
#[tokio::test]
async fn the_ready_line_context_is_the_one_the_backend_reports() {
    let cases = [
        (
            Engine::LlamaServer,
            serde_json::json!({"meta": {"n_ctx": 4096, "n_ctx_train": 32768}}),
            Some(4096),
        ),
        (
            Engine::Vllm,
            serde_json::json!({"max_model_len": 8192}),
            Some(8192),
        ),
        (
            Engine::Sglang,
            serde_json::json!({"max_model_len": 8192}),
            Some(8192),
        ),
        (
            Engine::Ds4,
            serde_json::json!({"context_length": 16384}),
            Some(16384),
        ),
        (Engine::LlamaServer, serde_json::json!({}), None),
        (Engine::Vllm, serde_json::json!({}), None),
        (Engine::Ds4, serde_json::json!({}), None),
    ];
    for (engine, entry, expected) in cases {
        let case = format!("{engine:?} {entry}");
        let app = Router::new().route(
            "/v1/models",
            get(move || async move { Json(serde_json::json!({"data": [entry]})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let (_, facts) =
            resolve_model_facts(&reqwest::Client::new(), engine, false, port, Some(2048)).await;
        assert_eq!(reported_context(&facts), expected, "{case}");
    }
}

/// Regression test: a second concurrent load of a *different* model
/// must not also pass the `max_loaded` check while a first load is
/// still pending (not yet in `running`) — see
/// `enforce_max_loaded_models`'s doc comment on the reservation this
/// closes a race on.
#[tokio::test(flavor = "multi_thread")]
async fn enforce_max_loaded_models_reserves_a_pending_slot_for_an_in_flight_load() {
    let state = test_state();
    let guard1 = enforce_max_loaded_models(&state, "wanted", 1)
        .await
        .unwrap();
    assert_eq!(state.0.manager.lock().await.pending_loads, 1);

    let state2 = state.clone();
    let second = tokio::spawn(async move { enforce_max_loaded_models(&state2, "wanted", 1).await });

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !second.is_finished(),
        "a second load must wait for the first reservation, not double up on it"
    );

    drop(guard1);
    tokio::time::timeout(Duration::from_secs(2), second)
        .await
        .expect("second load must proceed once the first reservation is released")
        .unwrap()
        .expect("second load must succeed once a slot is actually free");
}

#[tokio::test(flavor = "multi_thread")]
async fn begin_activity_marks_in_flight_and_its_drop_releases_it_and_updates_keep_alive() {
    let state = test_state();
    // in_flight: 1, as ensure_model's own claim (fresh load or
    // cache hit — either way it always claims one) already left
    // it before this test's begin_activity call, same as a real
    // handler would see it.
    let claim = claim_running(
        &state,
        "m",
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 1),
    )
    .await;
    let guard = begin_activity(claim, Some(Some(Duration::from_secs(42)))).await;
    {
        let mgr = state.0.manager.lock().await;
        let m = &mgr.running["m"];
        assert_eq!(
            m.in_flight, 1,
            "begin_activity must not add a second claim on top of ensure_model's own"
        );
        assert_eq!(m.keep_alive, Some(Duration::from_secs(42)));
    }

    drop(guard);
    // ActivityGuard::drop can't be async, so it spawns a task to
    // finish the update — give it a moment to run.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mgr = state.0.manager.lock().await;
    let m = &mgr.running["m"];
    assert_eq!(
        m.in_flight, 0,
        "dropping the guard must release the in-flight count"
    );
    assert_eq!(m.keep_alive, Some(Duration::from_secs(42)));
}

/// A request that ends after its runner was unloaded and the model loaded
/// again must not release, re-time or re-configure the new runner.
#[tokio::test(flavor = "multi_thread")]
async fn a_guard_outliving_its_runner_leaves_the_runner_that_replaced_it_alone() {
    let state = test_state();
    // The runner the request claimed is gone: unloaded, and loaded again.
    let old = running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 1);
    let claim = ActivityGuard::for_runner(&state, "m", old.runner_id);
    drop(old);
    let replacement_idle_for = Duration::from_secs(120);
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "m".into(),
            running_model_fixture(Some(DEFAULT_KEEP_ALIVE), replacement_idle_for, 1),
        );
    }

    let guard = begin_activity(claim, Some(None)).await;
    drop(guard);
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mgr = state.0.manager.lock().await;
    let m = &mgr.running["m"];
    assert_eq!(m.in_flight, 1, "the replacement's own claim was released");
    assert_eq!(m.keep_alive, Some(DEFAULT_KEEP_ALIVE));
    assert!(
        m.last_active.elapsed() >= replacement_idle_for,
        "the replacement's idle clock was reset"
    );
}

/// Regression test: a `None` `keep_alive` override (what the
/// OpenAI-compatible and Anthropic Messages routes pass, since
/// neither has a `keep_alive` field of its own to read one from) must
/// leave a model's existing `keep_alive` completely untouched, both
/// immediately and on the guard's drop — e.g. a model pinned via
/// `/api/chat`'s `keep_alive: -1` ("never unload") must not have that
/// silently downgraded to the daemon default just because an
/// OpenAI-compatible request also happens to hit it. `last_active`
/// (the idle clock) is still expected to refresh either way — a
/// `None` override only means "don't touch keep_alive", not "don't
/// count as activity".
#[tokio::test(flavor = "multi_thread")]
async fn begin_activity_with_no_override_never_touches_an_existing_keep_alive() {
    let state = test_state();
    // "Forever" — as if pinned via `/api/chat`'s `keep_alive: -1`.
    // in_flight: 1, as ensure_model's own prior claim.
    let claim = claim_running(
        &state,
        "m",
        running_model_fixture(None, Duration::from_secs(600), 1),
    )
    .await;
    let guard = begin_activity(claim, None).await;
    {
        let mgr = state.0.manager.lock().await;
        let m = &mgr.running["m"];
        assert_eq!(m.in_flight, 1);
        assert_eq!(
            m.keep_alive, None,
            "a None override must not touch the model's existing keep_alive"
        );
        assert!(
            m.last_active.elapsed() < Duration::from_secs(600),
            "the idle clock must still refresh even without a keep_alive override"
        );
    }

    drop(guard);
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mgr = state.0.manager.lock().await;
    assert_eq!(
        mgr.running["m"].keep_alive, None,
        "dropping the guard must still leave keep_alive untouched"
    );
}

/// Regression test: the load-only `/api/generate` path calls
/// `refresh_activity` instead of `begin_activity` — it must release
/// `ensure_model`'s own provisional claim itself, since no
/// `ActivityGuard` will ever do it.
#[tokio::test(flavor = "multi_thread")]
async fn refresh_activity_releases_ensure_models_own_claim() {
    let state = test_state();
    let claim = claim_running(
        &state,
        "m",
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 1),
    )
    .await;

    refresh_activity(claim, None).await;
    // The guard's own Drop (releasing the claim) spawns a task —
    // give it a moment to run, same as every other ActivityGuard
    // drop test in this file.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        state.0.manager.lock().await.running["m"].in_flight,
        0,
        "refresh_activity must release ensure_model's claim, with no guard to do it later"
    );
}

/// Regression test for `serve_async`'s `ServeArgs::model` pre-load:
/// without an explicit pin, a freshly loaded model sits at the
/// daemon default `keep_alive` (5 minutes) — the idle reaper would
/// unload a model asked for on the command line before it's ever
/// actually used, defeating the whole point of pre-loading it.
/// `refresh_activity(guard, None)` (what the pre-load task now calls
/// right after `ensure_model` succeeds) must pin it to "never
/// unload" instead.
#[tokio::test(flavor = "multi_thread")]
async fn refresh_activity_with_none_pins_a_model_to_never_unload() {
    let state = test_state();
    // in_flight: 1, as ensure_model's own prior claim.
    let claim = claim_running(
        &state,
        "preloaded",
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 1),
    )
    .await;

    refresh_activity(claim, None).await;

    let mgr = state.0.manager.lock().await;
    assert_eq!(
        mgr.running["preloaded"].keep_alive, None,
        "a pre-loaded model must be pinned to never unload, not left at the daemon default"
    );
}

// -- /api/chat's message-less load/unload idiom ---------------------------

/// Deserialized, not struct-literal, so `stream` picks up its serde
/// default of `true` — both branches must answer with a single JSON
/// object even then.
fn chat_request(body: serde_json::Value) -> OllamaChatRequest {
    serde_json::from_value(body).expect("valid OllamaChatRequest")
}

async fn chat_response_json(resp: Response) -> serde_json::Value {
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

/// `{"messages": [], "keep_alive": 0}` is ollama's unload idiom — see
/// `handle_ollama_chat` for what the request did before this branch
/// existed. Asserts both halves of the contract that regressed: the
/// reply names the unload, and the model actually leaves the manager.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_chat_with_no_messages_and_keep_alive_zero_unloads_the_model() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "docker.io/ai/m:latest".into(),
            running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
        );
    }

    let resp = handle_ollama_chat(
        State(state.clone()),
        HeaderMap::new(),
        Json(chat_request(serde_json::json!({
            "model": "docker.io/ai/m:latest",
            "messages": [],
            "keep_alive": 0,
        }))),
    )
    .await
    .expect("unload must not error");

    let value = chat_response_json(resp).await;
    assert_eq!(value["done_reason"], "unload");
    assert_eq!(value["message"]["content"], "");
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m:latest"),
        "keep_alive: 0 with no messages must actually unload the model"
    );
}

/// `test_state`'s store path is an empty temp dir, so `canonical_ref`
/// finds nothing and returns the reference untouched — the same
/// position a real daemon is in once the model has been removed from
/// the store while still running. `default_tag` has to supply the
/// `:latest` on its own, or the remove looks up `docker.io/ai/m` and
/// misses the entry entirely while still reporting `"unload"`.
#[tokio::test(flavor = "multi_thread")]
async fn a_tagless_unload_still_finds_a_model_running_under_latest() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "docker.io/ai/m:latest".into(),
            running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
        );
    }

    let resp = handle_ollama_chat(
        State(state.clone()),
        HeaderMap::new(),
        Json(chat_request(serde_json::json!({
            "model": "docker.io/ai/m",
            "messages": [],
            "keep_alive": 0,
        }))),
    )
    .await
    .expect("unload must not error");

    assert_eq!(chat_response_json(resp).await["done_reason"], "unload");
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m:latest"),
        "a tagless unload must reach the model stored under :latest"
    );
}

/// The store, not `running`, separates a model llmman has no record of
/// from one it holds but has not loaded: ollama 404s the first and
/// plainly succeeds the second, and `llmman stop` renders only that
/// 404 as an error of its own. `test_state`'s store is an empty temp
/// directory, so nothing resolves in it.
#[tokio::test(flavor = "multi_thread")]
async fn unloading_a_model_llmman_does_not_have_is_a_404() {
    let state = test_state();
    let err = unload_model(&state, "docker.io/ai/nothing-here")
        .await
        .expect_err("an unknown model must not report a successful unload");
    assert_eq!(err.1, StatusCode::NOT_FOUND);
    // `llmman stop` tells this 404 from any other by its body, so the
    // body as rendered has to pass the check on the client side.
    let body = axum::body::to_bytes(err.into_response().into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(
        crate::daemon::is_model_not_found_body(
            std::str::from_utf8(&body).unwrap(),
            "docker.io/ai/nothing-here"
        ),
        "daemon::is_model_not_found_body must accept the body unload_model sends"
    );
}

/// The 404 above is keyed on a model being absent from `running` and
/// from the store, and a provider-routed one is served elsewhere, so
/// it is in neither. Naming it in an unload still has to succeed.
#[tokio::test(flavor = "multi_thread")]
async fn unloading_a_provider_routed_model_is_not_a_404() {
    let state = test_state();
    unload_model(&state, "llmman.provider/openrouter/qwen/qwen3-coder")
        .await
        .expect("a provider-routed unload must succeed");
}

/// A model removed from the store while it is still loaded has to stay
/// unloadable — `running` is consulted before the store for exactly
/// this case, or the 404 above would strand a live `llama-server` with
/// no way to stop it.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_gone_from_the_store_but_still_loaded_unloads_without_a_404() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "docker.io/ai/orphan:latest".into(),
            running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
        );
    }

    unload_model(&state, "docker.io/ai/orphan")
        .await
        .expect("a loaded model must unload even with nothing in the store");

    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/orphan:latest"),
        "the running entry must be gone"
    );
}

/// An unload by digest of a model stored, and loaded, under a tag
/// other than `:latest`. The running key comes from the digest
/// spelling itself; resolving the lock key instead, which folds the
/// digest onto `:latest`, looked for a tag the model is not under and
/// reported it missing with the process still up.
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_by_digest_reaches_the_entry_stored_under_another_tag() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-unload-digest-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state = test_state_at(dir.clone());
    let desc = crate::storage::oci::Descriptor {
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        digest: "sha256:a1b2".into(),
        size: 0,
        annotations: None,
    };
    OciStore::open(&dir)
        .unwrap()
        .tag(desc, "docker.io/ai/m-tagged:v9")
        .unwrap();
    state.0.manager.lock().await.running.insert(
        "docker.io/ai/m-tagged:v9".into(),
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
    );

    unload_model(&state, "docker.io/ai/m-tagged@sha256:a1b2")
        .await
        .expect("the digest spelling must unload the model loaded under its tag");
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m-tagged:v9"),
        "the entry under the tag must be gone"
    );

    // Stored but no longer loaded is a plain success, as for a tag.
    unload_model(&state, "docker.io/ai/m-tagged@sha256:a1b2")
        .await
        .expect("a stored model must unload without a 404 whether or not it is loaded");
    // A digest nothing in the store carries is the missing-model case.
    let err = unload_model(&state, "docker.io/ai/m-tagged@sha256:ffff")
        .await
        .expect_err("a digest the store does not hold must be a 404");
    assert_eq!(err.1, StatusCode::NOT_FOUND);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The store has lost the entry while the model runs (`rm` on a loaded
/// model), so the digest cannot be resolved to the key it runs under;
/// the digest each `running` entry records is what finds it, the
/// spelled tag first when two entries hold the same content.
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_by_digest_reaches_a_loaded_model_the_store_has_lost() {
    let state = test_state();
    let running = |digest: &str| {
        let mut m = running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0);
        m.digest = digest.into();
        m
    };
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running
            .insert("docker.io/ai/m-gone:v8".into(), running("sha256:a1b2"));
        mgr.running
            .insert("docker.io/ai/m-gone:v9".into(), running("sha256:a1b2"));
        mgr.running
            .insert("docker.io/ai/other:v9".into(), running("sha256:a1b2"));
    }

    unload_model(&state, "docker.io/ai/m-gone:v9@sha256:A1B2")
        .await
        .expect("the digest must reach the model running under its lost tag");
    let keys = |mgr: &ModelManager| {
        let mut k: Vec<String> = mgr.running.keys().cloned().collect();
        k.sort();
        k
    };
    assert_eq!(
        keys(&*state.0.manager.lock().await),
        ["docker.io/ai/m-gone:v8", "docker.io/ai/other:v9"],
        "the spelled tag goes first; the other tag and the other repository stay"
    );
    unload_model(&state, "docker.io/ai/m-gone@sha256:a1b2")
        .await
        .expect("with no spelled tag, the remaining entry with the digest is it");
    assert_eq!(
        keys(&*state.0.manager.lock().await),
        ["docker.io/ai/other:v9"]
    );
    let err = unload_model(&state, "docker.io/ai/m-gone@sha256:a1b2")
        .await
        .expect_err("nothing running or stored with it is the 404 case");
    assert_eq!(err.1, StatusCode::NOT_FOUND);
}

/// Digest first: the load by digest registered the process under the
/// digest-named key its pull recorded, and the tag's own pull has
/// landed since. A load and an unload by the tag must both reach that
/// process, by content, rather than start or strand a second one.
#[tokio::test(flavor = "multi_thread")]
async fn a_tag_reaches_the_process_a_load_by_digest_registered() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-digest-first-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state = test_state_at(dir.clone());
    let store = OciStore::open(&dir).unwrap();
    let desc = write_empty_manifest(&store);
    let digest_ref = format!("docker.io/ai/m-df@{}", desc.digest);
    store.tag(desc.clone(), &digest_ref).unwrap();
    store.tag(desc.clone(), "docker.io/ai/m-df:latest").unwrap();
    {
        let mut running = running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0);
        running.digest = desc.digest;
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert(digest_ref.clone(), running);
    }

    let (key, target, guard) = ensure_model(&state, "docker.io/ai/m-df", None, None)
        .await
        .expect("the tag must find the running content rather than load again");
    assert_eq!(key, digest_ref);
    assert!(matches!(target, Target::Local(0)));
    drop(guard);

    unload_model(&state, "docker.io/ai/m-df:latest")
        .await
        .expect("the tag must unload the process running under the digest key");
    assert!(
        state.0.manager.lock().await.running.is_empty(),
        "the digest-keyed entry must be gone"
    );
    // Stored and not running: a plain success, as for any tag.
    unload_model(&state, "docker.io/ai/m-df").await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// An unload that arrives while a first load of the same model is in
/// flight blocks on the load lock. By the time it runs, the pull has
/// landed and the loader has inserted under the key `canonical_ref`
/// now refines to, which can differ from the key both sides locked
/// on. Resolving before the lock and removing that stale spelling
/// misses the entry, finds the pulled model in the store, and reports
/// success with the model still loaded.
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_waiting_on_a_load_removes_the_key_that_load_inserted() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-unload-race-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state = test_state_at(dir.clone());

    // What ensure_model locks on before its pull, and what load_identity
    // resolves to whatever the store holds.
    let pre_pull_key = "docker.io/ai/m:latest";
    let loading = acquire_load_lock(pre_pull_key).await;

    let unloader = state.clone();
    let unload = tokio::spawn(async move { unload_model(&unloader, "docker.io/ai/m").await });
    // Let the unload reach the lock and park on it.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // The pull lands with the tagless spelling as the stored reference,
    // and the loader inserts under that refined key.
    let desc = crate::storage::oci::Descriptor {
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        digest: "sha256:0000".into(),
        size: 0,
        annotations: None,
    };
    OciStore::open(&dir)
        .unwrap()
        .tag(desc, "docker.io/ai/m")
        .unwrap();
    state.0.manager.lock().await.running.insert(
        "docker.io/ai/m".into(),
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
    );
    drop(loading);

    unload
        .await
        .unwrap()
        .expect("the unload must not error once the load releases the lock");
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m"),
        "the unload must remove the key the load inserted, not the one it resolved before waiting"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `m@sha256:…`, `m` and `m:latest` name one stored model and must
/// share a load lock; the digest form used to keep its own because
/// `default_tag` reads the `:` inside the digest as a tag. With the
/// store empty the digest folds onto `:latest`.
#[test]
fn load_identity_folds_the_digest_spelling_onto_the_tag_spelling() {
    let store = std::env::temp_dir();
    let latest = load_identity(&store, "docker.io/ai/m:latest").unwrap();
    assert_eq!(load_identity(&store, "docker.io/ai/m").unwrap(), latest);
    assert_eq!(
        load_identity(&store, "docker.io/ai/m@sha256:0000000000000000").unwrap(),
        latest
    );
    assert_eq!(
        load_identity(&store, "docker.io/ai/m:v9@sha256:0000000000000000").unwrap(),
        "docker.io/ai/m:v9"
    );
}

/// With the content in the store under a tag, a digest locks as that
/// tag, whatever tag it spells itself; content the store holds only
/// under a digest-named entry, or not at all, still folds.
#[test]
fn load_identity_takes_the_tag_the_store_holds_a_digest_under() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-identity-store-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let store = OciStore::open(&dir).unwrap();
    let desc = |digest: &str| crate::storage::oci::Descriptor {
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        digest: digest.into(),
        size: 0,
        annotations: None,
    };
    store
        .tag(desc("sha256:aaaa"), "docker.io/ai/m-key:v9")
        .unwrap();
    store
        .tag(desc("sha256:bbbb"), "docker.io/ai/m-key@sha256:bbbb")
        .unwrap();

    assert_eq!(
        load_identity(&dir, "docker.io/ai/m-key@sha256:aaaa").unwrap(),
        "docker.io/ai/m-key:v9"
    );
    assert_eq!(
        load_identity(&dir, "docker.io/ai/m-key:latest@sha256:aaaa").unwrap(),
        "docker.io/ai/m-key:v9",
        "the tag the content is under wins over the one spelled"
    );
    assert_eq!(
        load_identity(&dir, "docker.io/ai/m-key@sha256:bbbb").unwrap(),
        "docker.io/ai/m-key:latest",
        "a digest-named entry is what a pull by digest writes; it folds"
    );
    assert_eq!(
        load_identity(&dir, "docker.io/ai/m-key@sha256:ffff").unwrap(),
        "docker.io/ai/m-key:latest"
    );
    assert_eq!(
        load_identity(&dir, "docker.io/ai/m-key:v9").unwrap(),
        "docker.io/ai/m-key:v9"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The load side of that key: a load by digest waits on the lock a
/// load by tag holds, `:v9` here, not `:latest`, and once through it
/// takes the process that load started rather than starting its own.
/// With `ensure_model` keying
/// its lock on the digest spelling, as it did before it went through
/// `load_identity`, nothing here would block.
#[tokio::test(flavor = "multi_thread")]
async fn a_load_by_digest_waits_on_the_tag_spellings_lock_and_takes_its_process() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-load-digest-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state = test_state_at(dir.clone());
    // The pull by tag has landed...
    let desc = crate::storage::oci::Descriptor {
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        digest: "sha256:d16e".into(),
        size: 0,
        annotations: None,
    };
    OciStore::open(&dir)
        .unwrap()
        .tag(desc, "docker.io/ai/m-digest:v9")
        .unwrap();
    // ...and that load still holds its lock.
    let loading =
        acquire_load_lock(&load_identity(&dir, "docker.io/ai/m-digest:v9").unwrap()).await;

    let loader = state.clone();
    let load = tokio::spawn(async move {
        ensure_model(&loader, "docker.io/ai/m-digest@sha256:d16e", None, None).await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !load.is_finished(),
        "a load by digest must wait on the lock the tag spelling holds"
    );

    state.0.manager.lock().await.running.insert(
        "docker.io/ai/m-digest:v9".into(),
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
    );
    drop(loading);

    let (model_ref, target, _guard) = load
        .await
        .unwrap()
        .expect("the load by digest must succeed once the lock releases");
    assert_eq!(model_ref, "docker.io/ai/m-digest:v9");
    assert!(
        matches!(target, Target::Local(0)),
        "the process the tag spelling started must be the one handed back"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The wider window: the pull has landed but the loader, still holding
/// its lock, has not yet inserted into `running`. An unload resolving
/// through the store now gets the refined spelling and locks on that
/// instead, so nothing makes it wait, and the sibling test's outcome
/// follows before the loader's entry even exists. Locking on
/// `load_identity`, which does not consult the store, parks it.
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_after_the_pull_but_before_the_insert_still_waits_for_the_load() {
    let dir = std::env::temp_dir().join(format!(
        "llmman-unload-postpull-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state = test_state_at(dir.clone());

    // The pull has already recorded the tagless spelling...
    let desc = crate::storage::oci::Descriptor {
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        digest: "sha256:0000".into(),
        size: 0,
        annotations: None,
    };
    OciStore::open(&dir)
        .unwrap()
        .tag(desc, "docker.io/ai/m")
        .unwrap();
    // ...and the loader still holds the lock it took before pulling.
    let loading = acquire_load_lock(&load_identity(&dir, "docker.io/ai/m").unwrap()).await;

    let unloader = state.clone();
    let unload = tokio::spawn(async move { unload_model(&unloader, "docker.io/ai/m").await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !unload.is_finished(),
        "the unload must block on the load in flight, not resolve past it"
    );

    state.0.manager.lock().await.running.insert(
        "docker.io/ai/m".into(),
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
    );
    drop(loading);

    unload
        .await
        .unwrap()
        .expect("the unload must succeed once the load releases");
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m"),
        "the entry the load inserted must be gone"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `{"messages": []}` alone is ollama's pre-load idiom: load the model,
/// answer with an empty message, generate nothing. `ensure_model` short-
/// circuits at `check_running` for the already-running fixture, so this
/// exercises the handler branch without a backend. Before this branch
/// existed the same request returned arbitrary generated prose with
/// `done_reason: "stop"`.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_chat_with_no_messages_loads_without_generating() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "docker.io/ai/m:latest".into(),
            running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
        );
    }

    let resp = handle_ollama_chat(
        State(state.clone()),
        HeaderMap::new(),
        Json(chat_request(serde_json::json!({
            "model": "docker.io/ai/m:latest",
            "messages": [],
        }))),
    )
    .await
    .expect("pre-load must not error");

    let value = chat_response_json(resp).await;
    assert_eq!(value["done_reason"], "load");
    assert_eq!(value["message"]["content"], "");
    assert!(
        state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("docker.io/ai/m:latest"),
        "a pre-load must leave the model loaded"
    );
}

// -- vLLM-Omni (Diffusers-layout models) -----------------------------------

#[test]
fn vllm_omni_engine_has_its_own_label() {
    assert_eq!(Engine::VllmOmni.label(), "vllm-omni");
}

/// Only a JSON content type is left alone by `accept_any_content_type`.
#[test]
fn is_json_content_type_matches_json_and_json_suffixed_types_only() {
    assert!(is_json_content_type("application/json"));
    assert!(is_json_content_type("Application/JSON; charset=utf-8"));
    assert!(is_json_content_type("application/vnd.api+json"));
    assert!(!is_json_content_type("text/plain;charset=UTF-8"));
    assert!(!is_json_content_type("application/x-www-form-urlencoded"));
    assert!(!is_json_content_type(""));
}

/// Ollama's `/api/*` routes accept a JSON body under any (or no)
/// `Content-Type` — except with an `Origin` CORS wouldn't allow, which
/// is refused.
#[tokio::test]
async fn ollama_routes_accept_json_without_a_json_content_type() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), false);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let url = format!("http://127.0.0.1:{}/api/show", addr.port());
    let post = |content_type: Option<&str>, origin: Option<&str>| {
        let mut req = Client::new()
            .post(&url)
            .body(r#"{"model":"hf:///bad ref"}"#);
        if let Some(ct) = content_type {
            req = req.header("content-type", ct);
        }
        if let Some(origin) = origin {
            req = req.header("origin", origin);
        }
        req.send()
    };
    for content_type in [None, Some("text/plain;charset=UTF-8")] {
        let resp = post(content_type, None).await.unwrap();
        // Past the extractor: the handler's own 400, not a 415.
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{content_type:?}");
    }
    // A page on an allowed origin (localhost, any port) is fine.
    let resp = post(Some("text/plain"), Some("http://localhost:3000"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let resp = post(Some("text/plain"), Some("https://evil.example"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    let resp = post(None, Some("https://evil.example")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

/// `/api/create` refuses the Modelfile fields it can't honour, by
/// name, rather than dropping them — and doesn't refuse the empty
/// placeholders clients send for fields they aren't using.
#[tokio::test]
async fn create_refuses_unsupported_modelfile_fields_by_name() {
    let state = test_state();
    let req: OllamaCreateRequest = serde_json::from_value(serde_json::json!({
        "model": "mine", "from": "gemma4",
        "system": "be terse", "quantize": "q4_K_M", "template": "", "adapters": null
    }))
    .unwrap();
    let resp = handle_create(State(state), Json(req)).await.into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);
    // Sorted, and only the two non-empty ones: "" and null are the
    // placeholders a client sends for fields it isn't using.
    assert!(
        body.contains("/api/create: quantize, system not supported"),
        "{body}"
    );
}

#[tokio::test]
async fn create_needs_exactly_one_of_from_or_files() {
    let state = test_state();
    for body in [
        serde_json::json!({"model": "mine"}),
        serde_json::json!({"model": format!("mine@sha256:{}", "a".repeat(64)), "from": "a"}),
        serde_json::json!({"model": "mine", "from": "a", "files": {"m.gguf": "sha256:00"}}),
    ] {
        let req: OllamaCreateRequest = serde_json::from_value(body).unwrap();
        let resp = handle_create(State(state.clone()), Json(req))
            .await
            .into_response();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
}

const ABC_DIGEST: &str = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

fn blob_upload_state(cache: &Path) -> AppState {
    let mut inner = test_inner(cache.to_path_buf());
    inner.cache_path = cache.to_path_buf();
    AppState(Arc::new(inner))
}

fn chunked_body(chunks: &[&'static str]) -> Body {
    let chunks: Vec<Result<&'static str, std::io::Error>> =
        chunks.iter().map(|chunk| Ok(*chunk)).collect();
    Body::from_stream(futures::stream::iter(chunks))
}

#[tokio::test]
async fn blob_upload_stores_a_body_that_matches_its_digest() {
    let cache = tempfile::tempdir().unwrap();
    let resp = handle_blob_upload(
        State(blob_upload_state(cache.path())),
        Checked(UrlPath(ABC_DIGEST.to_string())),
        chunked_body(&["a", "bc"]),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let staging = cache.path().join("blobs");
    let stored = staging.join(ABC_DIGEST.trim_start_matches("sha256:"));
    assert_eq!(std::fs::read(stored).unwrap(), b"abc");
    assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 1);
}

#[tokio::test]
async fn blob_upload_refuses_a_body_that_does_not_match_and_keeps_nothing() {
    let cache = tempfile::tempdir().unwrap();
    let resp = handle_blob_upload(
        State(blob_upload_state(cache.path())),
        Checked(UrlPath(format!("sha256:{}", "0".repeat(64)))),
        chunked_body(&["a", "bc"]),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains(ABC_DIGEST), "{body}");
    let staging = cache.path().join("blobs");
    assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
}

#[tokio::test]
async fn create_rejects_invalid_split_gguf_and_leaves_store_clean() {
    use sha2::Digest as _;
    let dir = tempfile::tempdir().unwrap();
    let store_path = dir.path().join("store");
    let cache_path = dir.path().join("cache");
    let mut inner = test_inner(store_path.clone());
    inner.cache_path = cache_path;
    let state = AppState(Arc::new(inner));

    let bytes = crate::gguf::test_split_gguf_bytes(0, 2);
    let digest = format!("sha256:{:x}", sha2::Sha256::digest(&bytes));

    let up = handle_blob_upload(
        State(state.clone()),
        Checked(UrlPath(digest.clone())),
        Body::from(bytes),
    )
    .await
    .into_response();
    assert_eq!(up.status(), StatusCode::CREATED);

    let req: OllamaCreateRequest = serde_json::from_value(serde_json::json!({
        "model": "bad-split",
        "files": { "only-part.gguf": digest },
        "stream": false
    }))
    .unwrap();
    let resp = handle_create(State(state), Json(req)).await.into_response();
    assert!(
        resp.status().is_client_error() || resp.status().is_server_error(),
        "expected /api/create to reject incomplete split, got {}",
        resp.status()
    );
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("declares 2 shards"), "{body}");
    let store = OciStore::open(&store_path).unwrap();
    assert!(store.list().unwrap().is_empty());
}

/// A state with its own store and cache under one directory.
async fn import_daemon() -> (AppState, String, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let mut inner = test_inner(dir.path().join("store"));
    inner.cache_path = dir.path().join("cache");
    let state = AppState(Arc::new(inner));
    let base = serve_router(state.clone()).await;
    (state, base, dir)
}

/// Uploads `bytes` as `file`, then creates `model` from it.
async fn import_gguf(base: &str, model: &str, file: &str, bytes: &[u8]) {
    use sha2::Digest as _;
    let client = Client::new();
    let digest = format!("sha256:{:x}", sha2::Sha256::digest(bytes));
    let up = client
        .post(format!("{base}/api/blobs/{digest}"))
        .body(bytes.to_vec())
        .send()
        .await
        .unwrap();
    assert!(up.status().is_success(), "{model}: {}", up.status());
    let created = client
        .post(format!("{base}/api/create"))
        .json(&serde_json::json!({"model": model, "files": {file: digest}, "stream": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK, "{model}");
}

/// `model` as `/api/show` and as the `details` of its `/api/tags` row.
async fn show_and_tag(base: &str, model: &str) -> (serde_json::Value, serde_json::Value) {
    let client = Client::new();
    let show = client
        .post(format!("{base}/api/show"))
        .json(&serde_json::json!({ "model": model }))
        .send()
        .await
        .unwrap();
    assert_eq!(show.status(), StatusCode::OK, "{model}");
    let tags = client.get(format!("{base}/api/tags")).send().await.unwrap();
    assert_eq!(tags.status(), StatusCode::OK, "{model}");
    let tags: serde_json::Value = tags.json().await.unwrap();
    let row = tags["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == model)
        .unwrap_or_else(|| panic!("{model} not listed: {tags}"));
    (show.json().await.unwrap(), row["details"].clone())
}

/// A GGUF imported by `/api/create` is described like the same file pulled,
/// without unpacking it, and a first load changes nothing.
#[tokio::test]
async fn a_created_gguf_shows_its_details_before_any_load() {
    let template = "{%- if tools %}{{- tools | tojson }}{%- endif %}\
                    {%- if enable_thinking %}<think>{%- endif %}";
    let bytes = crate::gguf::test_gguf_bytes_with_strings(
        &[("general.file_type", 15)],
        &[("tokenizer.chat_template", template)],
    );

    let (state, base, _dir) = import_daemon().await;
    let (pulled, created) = ("docker.io/ai/pulled:latest", "docker.io/ai/created:latest");
    store_one_model(
        &OciStore::open(&state.0.store_path).unwrap(),
        "pulled",
        GGUF_V3,
        "m.gguf",
        &bytes,
    );
    import_gguf(&base, created, "m.gguf", &bytes).await;

    let (show, details) = show_and_tag(&base, created).await;
    assert_eq!(details["family"], "llama");
    assert_eq!(details["parameter_size"], "32");
    assert_eq!(details["quantization_level"], "Q4_K_M");
    assert_eq!(show["details"], details);
    assert_eq!(show["template"], template);
    assert_eq!(
        show["capabilities"],
        serde_json::json!(["completion", "tools", "thinking"])
    );
    assert_eq!(
        (show.clone(), details.clone()),
        show_and_tag(&base, pulled).await
    );

    // Only the upload is in the cache: neither route unpacked the layer.
    let cached: Vec<_> = std::fs::read_dir(&state.0.cache_path)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(cached, ["blobs"]);

    crate::modelpack::resolve_model(&state.0.store_path, &state.0.cache_path, created).unwrap();
    assert_eq!((show, details), show_and_tag(&base, created).await);
}

/// An upload is untrusted: a header that is cut off or lies about its sizes
/// leaves the fields empty.
#[tokio::test]
async fn a_created_gguf_with_a_hostile_header_shows_empty_details() {
    fn header(tensors: u64, kvs: u64, rest: &[&[u8]]) -> Vec<u8> {
        let mut buf = b"GGUF\x03\0\0\0".to_vec();
        buf.extend(tensors.to_le_bytes());
        buf.extend(kvs.to_le_bytes());
        buf.extend(rest.concat());
        buf
    }
    let key = [&1u64.to_le_bytes()[..], b"k"].concat();
    let array = 9u32.to_le_bytes();
    let whole = gguf_bytes(&[]);
    // One byte short, so the tar padding after it would complete the header.
    let cut = &whole[..whole.len() - 1];
    let nested: Vec<u8> = [&array[..], &1u64.to_le_bytes()].concat().repeat(4096);
    let cases = [
        ("cut", cut.to_vec()),
        ("magic", b"GGUF".to_vec()),
        ("empty", Vec::new()),
        ("kvs", header(0, u64::MAX, &[])),
        ("tensors", header(u64::MAX, 0, &[])),
        ("string", header(0, 1, &[&u64::MAX.to_le_bytes()])),
        (
            "array",
            header(
                0,
                1,
                &[&key, &array, &0u32.to_le_bytes(), &u64::MAX.to_le_bytes()],
            ),
        ),
        // Within the limit on lengths, but past the end of the file.
        (
            "skip",
            header(
                0,
                1,
                &[
                    &key,
                    &array,
                    &0u32.to_le_bytes(),
                    &9_000_000u64.to_le_bytes(),
                ],
            ),
        ),
        ("nested", header(0, 1, &[&key, &array, &nested])),
    ];
    let (_state, base, _dir) = import_daemon().await;
    for (name, bytes) in cases {
        let model = format!("docker.io/ai/hostile-{name}:latest");
        import_gguf(&base, &model, "m.gguf", &bytes).await;
        let (show, details) = show_and_tag(&base, &model).await;
        assert_eq!(details["format"], "gguf", "{name}");
        for field in ["family", "parameter_size", "quantization_level"] {
            assert_eq!(details[field], "", "{name}: {field}");
        }
        assert_eq!(show["details"], details, "{name}");
        assert_eq!(show["model_info"], serde_json::json!({}), "{name}");
        assert_eq!(show["template"], serde_json::Value::Null, "{name}");
        assert_eq!(
            show["capabilities"],
            serde_json::json!(["completion"]),
            "{name}"
        );
    }
}

#[test]
fn validate_pulled_gguf_splits_skips_image_indexes_and_validates_manifests() {
    let dir = tempfile::tempdir().unwrap();
    let store = OciStore::open(dir.path()).unwrap();

    // 1. OCI image index and Docker manifest list have no config/layers; pull-time
    // split validation must skip them rather than failing `read_manifest`.
    for (name, media_type) in [
        (
            "example.invalid/multiarch-oci:v1",
            crate::storage::oci::MEDIA_TYPE_OCI_INDEX,
        ),
        (
            "example.invalid/multiarch-docker:v1",
            crate::storage::oci::MEDIA_TYPE_DOCKER_MANIFEST_LIST,
        ),
    ] {
        let index_json = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": media_type,
            "manifests": []
        });
        let desc = store
            .write_blob(media_type, &serde_json::to_vec(&index_json).unwrap())
            .unwrap();
        store.tag(desc, name).unwrap();
        let stored = store.find(name).unwrap();
        validate_pulled_gguf_splits(&store, dir.path(), &stored)
            .unwrap_or_else(|e| panic!("expected index {media_type} to pass, got {e:#}"));
    }

    // 2. Single-image manifests still run split validation and fail on incomplete splits.
    let shard_bytes = crate::gguf::test_split_gguf_bytes(0, 2);
    let mut layer = store
        .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, &shard_bytes)
        .unwrap();
    layer.annotations = Some(
        [(
            "org.cncf.model.filepath".to_string(),
            "m-00001-of-00002.gguf".to_string(),
        )]
        .into(),
    );
    let cfg = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config: cfg,
        layers: vec![layer],
        annotations: None,
    };
    let m_desc = store.write_manifest(&manifest).unwrap();
    store.tag(m_desc, "example.invalid/bad-split:v1").unwrap();
    let bad_stored = store.find("example.invalid/bad-split:v1").unwrap();
    let err = validate_pulled_gguf_splits(&store, dir.path(), &bad_stored).unwrap_err();
    assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");

    // 3. Valid OCI image manifests omitting the optional body `mediaType` pass
    // (for both non-GGUF and valid split GGUF images) while still enforcing split validation.
    let non_gguf_layer = store
        .write_blob("application/vnd.oci.image.layer.v1.tar", b"hello")
        .unwrap();
    let omit_mt_non_gguf = serde_json::json!({
        "schemaVersion": 2,
        "config": &manifest.config,
        "layers": [non_gguf_layer]
    });
    let omit_mt_bytes = serde_json::to_vec(&omit_mt_non_gguf).unwrap();
    let parsed_hf: crate::hf::oci::Manifest = serde_json::from_slice(&omit_mt_bytes).unwrap();
    assert!(parsed_hf.media_type.is_empty());
    let omit_mt_desc = store
        .write_blob("application/vnd.oci.image.manifest.v1+json", &omit_mt_bytes)
        .unwrap();
    store
        .tag(omit_mt_desc, "example.invalid/omit-mediatype-ok:v1")
        .unwrap();
    let omit_mt_stored = store.find("example.invalid/omit-mediatype-ok:v1").unwrap();
    validate_pulled_gguf_splits(&store, dir.path(), &omit_mt_stored).unwrap();

    let omit_mt_bad_split = serde_json::json!({
        "schemaVersion": 2,
        "config": &manifest.config,
        "layers": &manifest.layers
    });
    let omit_mt_bad_desc = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&omit_mt_bad_split).unwrap(),
        )
        .unwrap();
    store
        .tag(
            omit_mt_bad_desc,
            "example.invalid/omit-mediatype-bad-split:v1",
        )
        .unwrap();
    let omit_mt_bad_stored = store
        .find("example.invalid/omit-mediatype-bad-split:v1")
        .unwrap();
    let err = validate_pulled_gguf_splits(&store, dir.path(), &omit_mt_bad_stored).unwrap_err();
    assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");

    // 4. Corrupt single-image manifests missing required fields or with invalid types are still rejected.
    for (idx, raw) in [
        br#"{"schemaVersion":2}"#.as_slice(),
        br#"{"config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":"sha256:0000","size":2},"layers":[]}"#.as_slice(),
        br#"{"schemaVersion":2,"config":{"digest":"sha256:0000","size":2},"layers":[]}"#.as_slice(),
        br#"{"schemaVersion":2,"mediaType":null,"config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":"sha256:0000","size":2},"layers":[]}"#.as_slice(),
    ]
    .into_iter()
    .enumerate()
    {
        let corrupt = store
            .write_blob("application/vnd.oci.image.manifest.v1+json", raw)
            .unwrap();
        let name = format!("example.invalid/corrupt-manifest-{idx}:v1");
        store.tag(corrupt, &name).unwrap();
        let corrupt_stored = store.find(&name).unwrap();
        assert!(
            validate_pulled_gguf_splits(&store, dir.path(), &corrupt_stored).is_err(),
            "expected corrupt manifest case {idx} to fail"
        );
    }
}

#[tokio::test]
async fn pull_checked_validates_cached_stored_refs_without_removing_them() {
    let dir = tempfile::tempdir().unwrap();
    let store = OciStore::open(dir.path()).unwrap();
    let cfg = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();

    let raw_layer = |filename: &str, bytes: &[u8]| {
        let mut layer = store
            .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, bytes)
            .unwrap();
        layer.annotations =
            Some([("org.cncf.model.filepath".to_string(), filename.to_string())].into());
        layer
    };
    let tag_layers = |reference: &str, layers: Vec<crate::storage::oci::Descriptor>| {
        let desc = store
            .write_manifest(&crate::storage::oci::Manifest {
                schema_version: 2,
                media_type: "application/vnd.oci.image.manifest.v1+json".into(),
                artifact_type: None,
                config: cfg.clone(),
                layers,
                annotations: None,
            })
            .unwrap();
        store.tag(desc.clone(), reference).unwrap();
        desc
    };

    let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
    let s1 = crate::gguf::test_split_gguf_bytes(1, 2);

    // 1. Pre-existing incomplete split GGUFs fail cached pulls across OCI, HF,
    // and local-path refs, while leaving the stored refs intact (non-destructive).
    for reference in [
        "example.invalid/cached-bad-split:v1",
        "hf.co/o/cached-bad-split:latest",
        "/models/cached-bad-split",
    ] {
        let desc = tag_layers(reference, vec![raw_layer("m-00001-of-00002.gguf", &s0)]);
        let err = pull_checked(dir.path(), reference, None).await.unwrap_err();
        assert!(
            format!("{err:#}").contains("declares 2 shards"),
            "{reference}: {err:#}"
        );
        assert_eq!(
            store.find(reference).unwrap().digest,
            desc.digest,
            "cached pull validation must not remove pre-existing ref {reference}"
        );
    }

    // 2. Unreadable split-suffixed GGUF also fails cached pull and keeps the ref.
    let corrupt_ref = "example.invalid/cached-corrupt-split:v1";
    let corrupt_desc = tag_layers(
        corrupt_ref,
        vec![raw_layer("m-00001-of-00002.gguf", b"GGUF truncated")],
    );
    let err = pull_checked(dir.path(), corrupt_ref, None)
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("m-00001-of-00002.gguf"),
        "{err:#}"
    );
    assert_eq!(store.find(corrupt_ref).unwrap().digest, corrupt_desc.digest);

    // 3. Valid cached split GGUF passes without touching any remote source.
    let ok_ref = "example.invalid/cached-good-split:v1";
    tag_layers(
        ok_ref,
        vec![
            raw_layer("m-00001-of-00002.gguf", &s0),
            raw_layer("m-00002-of-00002.gguf", &s1),
        ],
    );
    let notices = pull_checked(dir.path(), ok_ref, None).await.unwrap();
    assert!(notices.is_empty());

    // 4. Cached OCI image index and omitted-mediaType manifest keep compatibility,
    // while an omitted-mediaType manifest with an invalid split is still rejected.
    let index_bytes = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "mediaType": crate::storage::oci::MEDIA_TYPE_OCI_INDEX,
        "manifests": []
    }))
    .unwrap();
    let index_desc = store
        .write_blob(crate::storage::oci::MEDIA_TYPE_OCI_INDEX, &index_bytes)
        .unwrap();
    store
        .tag(index_desc, "example.invalid/cached-index:v1")
        .unwrap();
    assert!(
        pull_checked(dir.path(), "example.invalid/cached-index:v1", None)
            .await
            .unwrap()
            .is_empty()
    );

    let non_gguf = store
        .write_blob("application/vnd.oci.image.layer.v1.tar", b"hello")
        .unwrap();
    let omit_ok_bytes = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "config": &cfg,
        "layers": [non_gguf]
    }))
    .unwrap();
    let omit_ok_desc = store
        .write_blob("application/vnd.oci.image.manifest.v1+json", &omit_ok_bytes)
        .unwrap();
    store
        .tag(omit_ok_desc, "example.invalid/cached-omit-mt-ok:v1")
        .unwrap();
    assert!(
        pull_checked(dir.path(), "example.invalid/cached-omit-mt-ok:v1", None)
            .await
            .unwrap()
            .is_empty()
    );

    let omit_bad_bytes = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "config": &cfg,
        "layers": [raw_layer("m-00001-of-00002.gguf", &s0)]
    }))
    .unwrap();
    let omit_bad_desc = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &omit_bad_bytes,
        )
        .unwrap();
    let omit_bad_ref = "example.invalid/cached-omit-mt-bad:v1";
    store.tag(omit_bad_desc.clone(), omit_bad_ref).unwrap();
    let err = pull_checked(dir.path(), omit_bad_ref, None)
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");
    assert_eq!(
        store.find(omit_bad_ref).unwrap().digest,
        omit_bad_desc.digest
    );
}

#[tokio::test]
async fn pull_checked_rejects_non_regular_cached_blobs_promptly() {
    let dir = tempfile::tempdir().unwrap();
    let store = OciStore::open(dir.path()).unwrap();
    let cfg = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();
    let gguf = crate::gguf::test_gguf_bytes_with(&[]);

    let tag_single = |reference: &str, media_type: &str, filename: &str, bytes: &[u8]| {
        let mut layer = store.write_blob(media_type, bytes).unwrap();
        layer.annotations =
            Some([("org.cncf.model.filepath".to_string(), filename.to_string())].into());
        let desc = store
            .write_manifest(&crate::storage::oci::Manifest {
                schema_version: 2,
                media_type: "application/vnd.oci.image.manifest.v1+json".into(),
                artifact_type: None,
                config: cfg.clone(),
                layers: vec![layer.clone()],
                annotations: None,
            })
            .unwrap();
        store.tag(desc.clone(), reference).unwrap();
        (desc, layer)
    };

    // 1. Regular cached GGUF blob passes.
    let ok_ref = "example.invalid/cached-regular:v1";
    tag_single(
        ok_ref,
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &gguf,
    );
    assert!(pull_checked(dir.path(), ok_ref, None)
        .await
        .unwrap()
        .is_empty());

    // 2. Layer blob replaced by a directory fails with "regular file" and keeps the ref.
    let dir_layer_ref = "example.invalid/cached-dir-layer:v1";
    let (dir_desc, dir_layer) = tag_single(
        dir_layer_ref,
        "application/vnd.docker.ai.gguf.v3",
        "model-dir.gguf",
        &crate::gguf::test_gguf_bytes_with(&[("llama.context_length", 1024)]),
    );
    let dir_blob_path = store.blob_path(&dir_layer.digest).unwrap();
    std::fs::remove_file(&dir_blob_path).unwrap();
    std::fs::create_dir(&dir_blob_path).unwrap();
    let err = pull_checked(dir.path(), dir_layer_ref, None)
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("regular file"), "{err:#}");
    assert_eq!(store.find(dir_layer_ref).unwrap().digest, dir_desc.digest);

    // 3. Manifest blob replaced by a directory fails promptly with "regular file".
    let dir_manifest_ref = "example.invalid/cached-dir-manifest:v1";
    let (dir_mdesc, _) = tag_single(
        dir_manifest_ref,
        crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
        "manifest-dir.gguf",
        &gguf,
    );
    let dir_mpath = store.blob_path(&dir_mdesc.digest).unwrap();
    std::fs::remove_file(&dir_mpath).unwrap();
    std::fs::create_dir(&dir_mpath).unwrap();
    let err = pull_checked(dir.path(), dir_manifest_ref, None)
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("regular file"), "{err:#}");
    assert_eq!(
        store.find(dir_manifest_ref).unwrap().digest,
        dir_mdesc.digest
    );

    #[cfg(unix)]
    {
        let replace_with_fifo = |path: &std::path::Path| {
            std::fs::remove_file(path).unwrap();
            let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
            // SAFETY: `c_path` is a valid NUL-terminated string for the call.
            assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        };

        // 4. Layer blob replaced by a symlink is rejected without following it.
        let link_target = dir.path().join("outside-regular.gguf");
        std::fs::write(&link_target, &gguf).unwrap();
        let sym_ref = "example.invalid/cached-sym-layer:v1";
        let (sym_desc, sym_layer) = tag_single(
            sym_ref,
            "application/vnd.docker.ai.gguf.v3",
            "model-sym.gguf",
            &crate::gguf::test_gguf_bytes_with(&[("llama.context_length", 2048)]),
        );
        let sym_path = store.blob_path(&sym_layer.digest).unwrap();
        std::fs::remove_file(&sym_path).unwrap();
        std::os::unix::fs::symlink(&link_target, &sym_path).unwrap();
        let err = pull_checked(dir.path(), sym_ref, None).await.unwrap_err();
        assert!(format!("{err:#}").contains("regular file"), "{err:#}");
        assert_eq!(store.find(sym_ref).unwrap().digest, sym_desc.digest);

        // 5. Layer blob replaced by a FIFO (no writer) fails promptly instead of hanging.
        let fifo_layer_ref = "example.invalid/cached-fifo-layer:v1";
        let (fifo_desc, fifo_layer) = tag_single(
            fifo_layer_ref,
            "application/vnd.docker.ai.gguf.v3",
            "model-fifo.gguf",
            &crate::gguf::test_gguf_bytes_with(&[("llama.context_length", 4096)]),
        );
        replace_with_fifo(&store.blob_path(&fifo_layer.digest).unwrap());
        let err = pull_checked(dir.path(), fifo_layer_ref, None)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("regular file"), "{err:#}");
        assert_eq!(store.find(fifo_layer_ref).unwrap().digest, fifo_desc.digest);

        // 6. Manifest blob replaced by a FIFO (for both OCI and HF refs, exercising
        // `is_stale_stored_model` as well) fails promptly instead of hanging.
        for (idx, mref) in [
            "example.invalid/cached-fifo-manifest:v1",
            "hf.co/o/cached-fifo-manifest:latest",
        ]
        .into_iter()
        .enumerate()
        {
            let (mdesc, _) = tag_single(
                mref,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                &format!("fifo-manifest-{idx}.gguf"),
                &gguf,
            );
            replace_with_fifo(&store.blob_path(&mdesc.digest).unwrap());
            let err = pull_checked(dir.path(), mref, None).await.unwrap_err();
            assert!(
                format!("{err:#}").contains("regular file"),
                "{mref}: {err:#}"
            );
            assert_eq!(store.find(mref).unwrap().digest, mdesc.digest);
        }
    }
}

#[test]
fn reject_stored_removes_matching_digest_and_preserves_concurrent_copy() {
    let dir = tempfile::tempdir().unwrap();
    let store_path = dir.path().join("store");
    let cache_path = dir.path().join("cache");
    let store = OciStore::open(&store_path).unwrap();

    let cfg = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();
    let bad_layer = store
        .write_blob("application/vnd.oci.image.layer.v1.tar", b"bad-layer")
        .unwrap();
    let good_layer = store
        .write_blob("application/vnd.oci.image.layer.v1.tar", b"good-layer")
        .unwrap();

    let bad_manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config: cfg.clone(),
        layers: vec![bad_layer],
        annotations: None,
    };
    let good_manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config: cfg,
        layers: vec![good_layer],
        annotations: None,
    };
    let bad_desc = store.write_manifest(&bad_manifest).unwrap();
    let good_desc = store.write_manifest(&good_manifest).unwrap();
    assert_ne!(bad_desc.digest, good_desc.digest);

    let target = "example.invalid/target:v1";
    let source = "example.invalid/good-source:v1";
    store.tag(good_desc.clone(), source).unwrap();

    // 1. Normal rollback: `target` still points to `bad_desc.digest` -> removed.
    store.tag(bad_desc.clone(), target).unwrap();
    let err = reject_stored(
        &store_path,
        target,
        &bad_desc.digest,
        anyhow::anyhow!("split validation failed"),
    );
    assert!(
        format!("{err:#}").contains("split validation failed"),
        "{err:#}"
    );
    assert!(store.find(target).is_err());

    // 2. Concurrent copy replaces `target` with `good_desc` before rollback runs ->
    // `reject_stored` still returns the original rejection error but preserves `good_desc`.
    store.tag(bad_desc.clone(), target).unwrap();
    crate::cmd::cp::copy(&store, &cache_path, source, target).unwrap();
    assert_eq!(store.find(target).unwrap().digest, good_desc.digest);

    let err = reject_stored(
        &store_path,
        target,
        &bad_desc.digest,
        anyhow::anyhow!("split validation failed"),
    );
    assert!(
        format!("{err:#}").contains("split validation failed"),
        "{err:#}"
    );
    assert_eq!(store.find(target).unwrap().digest, good_desc.digest);
}

#[test]
fn keyed_lock_is_per_key_and_release_only_drops_unreferenced_entries() {
    let registry: StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>> =
        StdMutex::new(HashMap::new());

    let a1 = keyed_lock(&registry, "model-a");
    let a2 = keyed_lock(&registry, "model-a");
    assert!(Arc::ptr_eq(&a1, &a2), "same key must return the same lock");

    let b = keyed_lock(&registry, "model-b");
    assert!(
        !Arc::ptr_eq(&a1, &b),
        "different keys must not share a lock"
    );

    // Caller 1 finishes and releases its own clone — but caller 2's
    // clone (a2) is still outstanding, so the entry must survive.
    drop(a1);
    release_keyed_lock(&registry, "model-a");
    assert!(registry.lock().unwrap().contains_key("model-a"));

    // Caller 2 finishes too — now only the registry itself references
    // it, so releasing removes the entry.
    drop(a2);
    release_keyed_lock(&registry, "model-a");
    assert!(!registry.lock().unwrap().contains_key("model-a"));

    drop(b);
}

#[tokio::test(flavor = "multi_thread")]
async fn load_lock_serializes_same_model_but_not_different_models() {
    let slow = load_lock("test-load-lock-slow-model");
    let guard = slow.lock().await; // simulates a mid-flight cold start

    // A different model's load must acquire immediately.
    let other = load_lock("test-load-lock-other-model");
    let _other_guard = tokio::time::timeout(std::time::Duration::from_millis(200), other.lock())
        .await
        .expect("a different model's load must not block on an unrelated one");

    // The same model's load must not acquire until the first releases.
    let same = load_lock("test-load-lock-slow-model");
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(50), same.lock())
            .await
            .is_err(),
        "a second load of the same model must block while the first is in flight"
    );

    drop(guard);
    let same_guard = tokio::time::timeout(std::time::Duration::from_millis(200), same.lock())
        .await
        .expect("must acquire promptly once the first load releases");

    drop(same_guard);
    drop(_other_guard);
    drop(same);
    drop(other);
    drop(slow);
    release_load_lock("test-load-lock-slow-model");
    release_load_lock("test-load-lock-other-model");
}

/// Regression: aliases of an unpulled model must key into one lock
/// (see `ensure_model`'s `default_tag` call).
#[test]
fn ensure_model_key_pipeline_converges_aliases_before_the_lock() {
    let store = std::env::temp_dir();
    let tagless = load_identity(&store, "regression-test-model").unwrap();
    let tagged = load_identity(&store, "regression-test-model:latest").unwrap();
    let digest = load_identity(&store, "regression-test-model@sha256:0000").unwrap();
    assert_eq!(
        tagless, tagged,
        "tagless and :latest aliases must resolve to one key"
    );
    assert_eq!(
        tagless, digest,
        "the digest spelling must resolve to the same key"
    );

    let a = load_lock(&tagless);
    let b = load_lock(&tagged);
    let c = load_lock(&digest);
    assert!(
        Arc::ptr_eq(&a, &b) && Arc::ptr_eq(&a, &c),
        "all three aliases must take the same load lock"
    );

    drop(a);
    drop(b);
    drop(c);
    release_load_lock(&tagless);
}

/// An invalid client ref is rejected at the top of `ensure_model`, before
/// any resolve/pull/network work runs. The reference error is built as a
/// 400 right at the resolve site (`AppError::bad_request`), so it must
/// survive `into_response` unchanged.
#[tokio::test]
async fn ensure_model_rejects_an_invalid_ref_with_400() {
    let state = test_state();
    let err = ensure_model(&state, "hf.co/../x", None, None)
        .await
        .err()
        .expect("invalid ref must be rejected");
    assert_eq!(err.into_response().status(), StatusCode::BAD_REQUEST);
}

/// /api/delete resolves (and so validates) the client ref before it ever
/// opens the store: an invalid ref returns a 400 and touches nothing.
#[tokio::test]
async fn handle_delete_rejects_an_invalid_ref_with_400() {
    let state = test_state();
    let req = OllamaDeleteRequest {
        model: "hf.co//foo".to_string(),
        name: None,
    };
    let resp = handle_delete(State(state), Json(req)).await.into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

/// Deleting a loaded model stops it, whether it is named with its tag,
/// without one or by digest. A failed delete, and other models, are left alone.
#[tokio::test]
async fn handle_delete_unloads_only_the_deleted_model() {
    let deleted = "docker.io/ai/deleted:latest";
    let other = "docker.io/ai/other:latest";
    let state = test_state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    let running = || async {
        let mut keys: Vec<String> = (state.0.manager.lock().await.running.keys())
            .cloned()
            .collect();
        keys.sort();
        keys
    };
    let delete = |model: String| {
        let state = state.clone();
        async move {
            let req = OllamaDeleteRequest { model, name: None };
            handle_delete(State(state), Json(req))
                .await
                .into_response()
                .status()
        }
    };
    for spelling in ["docker.io/ai/deleted", deleted, "digest"] {
        store_one_model(
            &store,
            "deleted",
            "application/vnd.cncf.model.weight.v1.raw",
            "model.gguf",
            b"weights",
        );
        for key in [deleted, other] {
            let fixture = running_model_fixture(None, Duration::ZERO, 0);
            let mut mgr = state.0.manager.lock().await;
            mgr.running.insert(key.into(), fixture);
        }

        let missing = delete("docker.io/ai/missing".into()).await;
        assert_eq!(missing, StatusCode::NOT_FOUND);
        assert_eq!(running().await, [deleted, other]);

        let model = match spelling {
            "digest" => {
                let digest = store.find(deleted).unwrap().digest;
                format!("docker.io/ai/deleted@{digest}")
            }
            tag => tag.to_owned(),
        };
        assert_eq!(delete(model).await, StatusCode::OK, "{spelling}");
        assert_eq!(running().await, [other], "{spelling}");
    }
}

/// `/api/delete`, the route behind the web UI's Delete action, frees the
/// deleted model's blobs immediately, as `llmman rm` does, while blobs another
/// tag still holds stay on disk.
#[tokio::test]
async fn handle_delete_frees_the_deleted_models_blobs_and_keeps_shared_ones() {
    let state = test_state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    let shared = b"shared layer bytes";
    store_one_model(
        &store,
        "kept",
        "application/vnd.cncf.model.weight.v1.raw",
        "shared.bin",
        shared,
    );
    store_one_model(
        &store,
        "dropped",
        "application/vnd.cncf.model.weight.v1.raw",
        "only.bin",
        b"only this model",
    );
    let kept = store.find("docker.io/ai/kept:latest").unwrap();
    let dropped = store.find("docker.io/ai/dropped:latest").unwrap();
    let kept_manifest = store.read_manifest(&kept.digest).unwrap();
    let dropped_manifest = store.read_manifest(&dropped.digest).unwrap();
    let shared_blob = kept_manifest.layers[0].digest.clone();
    let unique_blob = dropped_manifest.layers[0].digest.clone();
    assert!(store.blob_path(&unique_blob).unwrap().is_file());

    let resp = handle_delete(
        State(state.clone()),
        Json(OllamaDeleteRequest {
            model: "docker.io/ai/dropped:latest".into(),
            name: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(store.find("docker.io/ai/dropped:latest").is_err());
    assert!(
        !store.blob_path(&unique_blob).unwrap().exists(),
        "the deleted model's unique layer must be freed"
    );
    assert!(
        store.blob_path(&shared_blob).unwrap().is_file(),
        "a layer the kept model still uses must stay"
    );
    assert!(
        !store.blob_path(&dropped.digest).unwrap().exists(),
        "the deleted model's manifest blob must be freed"
    );
    assert!(store.find("docker.io/ai/kept:latest").is_ok());
}

#[tokio::test]
async fn handle_delete_waits_for_a_pull_reusing_the_layer() {
    let state = test_state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    let key = "docker.io/ai/reused:latest";
    store_one_model(
        &store,
        "reused",
        "application/vnd.cncf.model.weight.v1.raw",
        "a.bin",
        b"shared",
    );
    let desc = store.find(key).unwrap();
    let layer = store.read_manifest(&desc.digest).unwrap().layers[0]
        .digest
        .clone();
    let transfer = TRANSFERS.read().await;
    let delete = tokio::spawn(async move {
        handle_delete(
            State(state),
            Json(OllamaDeleteRequest {
                model: key.into(),
                name: None,
            }),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while store.find(key).is_ok() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(!delete.is_finished());
    // The waiting delete does not hold up another transfer.
    sleep(Duration::from_millis(200)).await;
    let another = tokio::time::timeout(Duration::from_secs(5), TRANSFERS.read()).await;
    drop(another.expect("a new transfer must not queue behind the delete"));
    store.tag(desc, "docker.io/ai/another:latest").unwrap();
    drop(transfer);
    assert_eq!(
        delete.await.unwrap().unwrap().into_response().status(),
        StatusCode::OK
    );
    assert!(store.blob_path(&layer).unwrap().is_file());
}

#[tokio::test]
async fn copy_waits_for_reclamation_before_publishing_the_destination() {
    let state = test_state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    store_one_model(
        &store,
        "source",
        "application/vnd.cncf.model.weight.v1.raw",
        "a.bin",
        b"weights",
    );
    let guard = TRANSFERS.write().await;
    let copy = tokio::spawn({
        let state = state.clone();
        async move {
            handle_copy(
                State(state),
                Json(OllamaCopyRequest {
                    source: "docker.io/ai/source:latest".into(),
                    destination: "docker.io/ai/copy:latest".into(),
                }),
            )
            .await
            .into_response()
            .status()
        }
    });
    sleep(Duration::from_millis(100)).await;
    assert!(
        !copy.is_finished(),
        "the copy must wait before reading the source"
    );
    drop(guard);
    assert_eq!(copy.await.unwrap(), StatusCode::OK);
    assert!(store.find("docker.io/ai/copy:latest").is_ok());
    assert!(store.find("docker.io/ai/source:latest").is_ok());
}

/// A delete waits for a load of the same model, so the runner that load
/// registers is stopped too.
#[tokio::test]
async fn handle_delete_waits_for_a_load_in_flight() {
    let key = "docker.io/ai/delete-while-loading:latest";
    let state = test_state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    store_one_model(
        &store,
        "delete-while-loading",
        "application/vnd.cncf.model.weight.v1.raw",
        "model.gguf",
        b"weights",
    );
    let loading = acquire_load_lock(&load_identity(&state.0.store_path, key).unwrap()).await;
    let req = OllamaDeleteRequest {
        model: key.into(),
        name: None,
    };
    let delete = tokio::spawn({
        let state = state.clone();
        async move {
            handle_delete(State(state), Json(req))
                .await
                .into_response()
                .status()
        }
    });
    sleep(Duration::from_millis(100)).await;
    assert!(!delete.is_finished(), "the delete must wait for the load");
    assert!(store.find(key).is_ok(), "nothing is removed before that");

    let fixture = running_model_fixture(None, Duration::ZERO, 0);
    let mut mgr = state.0.manager.lock().await;
    mgr.running.insert(key.into(), fixture);
    drop(mgr);
    drop(loading);
    assert_eq!(delete.await.unwrap(), StatusCode::OK);
    assert!(state.0.manager.lock().await.running.is_empty());
}

/// Stores `docker.io/ai/{name}:latest` in `store` as one model whose
/// single layer is `(media_type, filepath, blob)`.
fn store_one_model(store: &OciStore, name: &str, media_type: &str, filepath: &str, blob: &[u8]) {
    store_one_model_with_config(store, name, media_type, filepath, blob, b"{}");
}

/// [`store_one_model`] with `config` as the manifest's config blob.
fn store_one_model_with_config(
    store: &OciStore,
    name: &str,
    media_type: &str,
    filepath: &str,
    blob: &[u8],
    config: &[u8],
) {
    let mut layer = store.write_blob(media_type, blob).unwrap();
    layer.annotations = Some(HashMap::from([(
        "org.cncf.model.filepath".to_string(),
        filepath.to_string(),
    )]));
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", config)
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config,
        layers: vec![layer],
        annotations: None,
    };
    let mdesc = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    store
        .tag(mdesc, &format!("docker.io/ai/{name}:latest"))
        .unwrap();
}

/// A fresh store directory under the temp dir, unique per call.
fn fresh_store_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "llmman-show-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The `/api/show` body for a store holding one model whose single
/// layer is `(media_type, filepath, blob)`. The two cases below differ
/// only in that layer, and in what they then assert.
async fn show_one_model(
    name: &str,
    media_type: &str,
    filepath: &str,
    blob: &[u8],
) -> serde_json::Value {
    let dir = fresh_store_dir(name);
    let state = test_state_at(dir.clone());
    store_one_model(
        &OciStore::open(&dir).unwrap(),
        name,
        media_type,
        filepath,
        blob,
    );

    let req = OllamaShowRequest {
        model: format!("docker.io/ai/{name}"),
        name: None,
    };
    let resp = handle_show(State(state), Json(req)).await.into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    serde_json::from_slice(&body).unwrap()
}

/// [`show_one_model`] for a GGUF with these header `u32s` and chat `template`.
async fn show_with_template(name: &str, u32s: &[(&str, u32)], template: &str) -> serde_json::Value {
    let path =
        crate::gguf::write_test_gguf_with_strings(u32s, &[("tokenizer.chat_template", template)]);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    show_one_model(
        name,
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    )
    .await
}

/// The whole `/api/show` wiring over a stored GGUF: the fields below are
/// public API, and a handler that read the architecture into the wrong
/// one would still pass the unit tests for the pieces.
#[tokio::test]
async fn handle_show_reports_the_stored_ggufs_own_metadata() {
    // file_type 15 is Q4_K_M while the fixture's lone tensor is Q4_K, so
    // the assertion below says which of the two sources won.
    let path = crate::gguf::write_test_gguf_with(&[("general.file_type", 15)]);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let v = show_one_model(
        "showmeta",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    )
    .await;

    // write_test_gguf_with's header: llama, 4096, one 2-D Q4_K tensor.
    assert_eq!(v["details"]["format"], "gguf");
    assert_eq!(v["details"]["family"], "llama");
    assert_eq!(v["details"]["families"], serde_json::json!(["llama"]));
    assert_eq!(v["details"]["quantization_level"], "Q4_K_M");
    assert_eq!(v["model_info"]["general.architecture"], "llama");
    assert_eq!(v["model_info"]["llama.context_length"], 4096);
    // The old stub keys are gone.
    assert_eq!(v["model_info"].get("digest"), None);
    assert_eq!(v["model_info"].get("size"), None);
}

/// The other half: a checkout-layout model has no GGUF header, so the
/// format must be its own rather than the `"gguf"` this handler used to
/// hardcode, and the metadata fields stay empty rather than guessing.
#[tokio::test]
async fn handle_show_reports_a_safetensors_model_as_safetensors() {
    let v = show_one_model(
        "showst",
        "application/vnd.cncf.model.weight.v1.tar",
        "model.safetensors",
        b"weights",
    )
    .await;

    assert_eq!(v["details"]["format"], "safetensors");
    assert_eq!(v["details"]["family"], "");
    assert_eq!(v["details"]["families"], serde_json::json!([]));
    assert_eq!(v["model_info"], serde_json::json!({}));
    assert_eq!(v["template"], serde_json::Value::Null);
}

/// `tools` and `thinking` come off the GGUF's chat template, `embedding`
/// off its pooling key and `decision` off its decision type.
#[tokio::test]
async fn handle_show_reports_what_the_chat_template_handles() {
    async fn capabilities(
        name: &str,
        u32s: &[(&str, u32)],
        template: &str,
    ) -> (serde_json::Value, serde_json::Value) {
        let v = show_with_template(name, u32s, template).await;
        (v["capabilities"].clone(), v["template"].clone())
    }
    let template = "{%- if tools %}{{- tools | tojson }}{%- endif %}\
                    {%- if enable_thinking %}<think>{%- endif %}";

    let (caps, shown) = capabilities("showtools", &[], template).await;
    assert_eq!(caps, serde_json::json!(["completion", "tools", "thinking"]));
    assert_eq!(shown, template);

    let (caps, _) = capabilities("showplain", &[], "{{ messages[0].content }}").await;
    assert_eq!(caps, serde_json::json!(["completion"]));

    let (caps, _) = capabilities("showembed", &[("llama.pooling_type", 1)], template).await;
    assert_eq!(caps, serde_json::json!(["embedding"]));

    let path = crate::gguf::write_test_gguf_with_strings(
        &[],
        &[
            ("tokenizer.chat_template", template),
            ("llama.decision.type", "clef"),
        ],
    );
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let v = show_one_model(
        "showdecision",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    )
    .await;
    assert_eq!(v["capabilities"], serde_json::json!(["decision"]));
}

/// `thinking` is what a client reads to offer a model's levels (#816).
#[tokio::test]
async fn handle_show_reports_the_thinking_values_the_template_takes() {
    async fn thinking(name: &str, template: &str) -> Option<serde_json::Value> {
        show_with_template(name, &[], template)
            .await
            .get("thinking")
            .cloned()
    }
    // A switch is reported as thinking whichever way the template reads
    // it, since llama-server defines `enable_thinking` itself (#888):
    // Qwen3 0.6B's `is false`, Qwen3.5 0.8B's `is true`. llmman bounds
    // the levels either way.
    for (name, template) in [
        (
            "showqwen3",
            "{%- if enable_thinking is defined and enable_thinking is false %}\
             <think></think>{%- endif %}",
        ),
        (
            "showqwen35",
            "{%- if enable_thinking is defined and enable_thinking is true %}<think>\
             {%- else %}<think></think>{%- endif %}",
        ),
    ] {
        assert_eq!(
            thinking(name, template).await,
            Some(serde_json::json!({
                "values": [false, "minimal", "low", "medium", "high"],
                "default": "medium",
            })),
            "{name}"
        );
    }
    // Levels the template names are the only ones.
    let levels = "{%- if reasoning_effort not in ('low', 'medium', 'xhigh') %}\
                  {{ raise_exception('think') }}{%- endif %}";
    assert_eq!(
        thinking("showlevels", levels).await,
        Some(serde_json::json!({
            "values": [false, "low", "medium", "xhigh"],
            "default": "medium",
        }))
    );
    // No thinking, no field.
    assert_eq!(
        thinking("showplainthink", "{{ messages[0].content }}").await,
        None
    );
}

/// A launch starting on no named model prefers the one loaded now, else the
/// one pulled last; `GET /llmman/models` says both without loading anything.
#[tokio::test]
async fn local_models_say_which_is_loaded_and_when_each_was_pulled() {
    let dir = fresh_store_dir("local-models");
    let state = test_state_at(dir.clone());
    let store = OciStore::open(&dir).unwrap();
    store_one_model(&store, "lm-a", "text/plain", "README.md", b"a");
    store_one_model(&store, "lm-b", "text/plain", "README.md", b"bb");
    let digest = store.find("docker.io/ai/lm-b:latest").unwrap().digest;
    let mut fixture = running_model_fixture(None, Duration::ZERO, 0);
    fixture.digest = digest;
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("docker.io/ai/lm-b:latest".into(), fixture);

    let rows = ollama::local_models(&state).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let rows = serde_json::to_value(rows).unwrap();
    let row = |name: &str| {
        rows.as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == format!("docker.io/ai/{name}:latest"))
            .unwrap_or_else(|| panic!("{name} not listed: {rows}"))
            .clone()
    };
    assert_eq!(row("lm-b")["loaded"], true);
    assert!(row("lm-a").get("loaded").is_none());
    for name in ["lm-a", "lm-b"] {
        assert!(
            row(name)["pulled"].as_u64().unwrap() > 1_600_000_000,
            "{name}"
        );
    }
}

/// `/api/tags` reads each model's format the way `/api/show` does,
/// rather than calling everything `"gguf"`.
#[tokio::test]
async fn handle_tags_reports_each_models_own_format() {
    let dir = fresh_store_dir("tags");
    let state = test_state_at(dir.clone());
    let store = OciStore::open(&dir).unwrap();
    let path = crate::gguf::write_test_gguf_with(&[]);
    let gguf = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    store_one_model(
        &store,
        "tagsgguf",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &gguf,
    );
    store_one_model(
        &store,
        "tagsst",
        "application/vnd.cncf.model.weight.v1.tar",
        "model.safetensors",
        b"weights",
    );
    store_one_model(&store, "tagsnone", "text/plain", "README.md", b"no weights");

    let resp = handle_tags(State(state), HeaderMap::new())
        .await
        .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let format = |name: &str| {
        v["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == format!("docker.io/ai/{name}:latest"))
            .unwrap_or_else(|| panic!("{name} not listed: {v}"))["details"]["format"]
            .clone()
    };
    assert_eq!(format("tagsgguf"), "gguf");
    assert_eq!(format("tagsst"), "safetensors");
    // Nothing servable: empty, not a guess.
    assert_eq!(format("tagsnone"), "");
}

/// /api/show resolves (and so validates) the client ref before it ever
/// opens the store: an invalid ref returns a 400 and touches nothing.
#[tokio::test]
async fn handle_show_rejects_an_invalid_ref_with_400() {
    let state = test_state();
    let req = OllamaShowRequest {
        model: "hf:///foo".to_string(),
        name: None,
    };
    let resp = handle_show(State(state), Json(req)).await.into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn handle_show_answers_404_for_a_model_not_in_the_store() {
    let state = test_state();
    let req = OllamaShowRequest {
        model: "docker.io/ai/nothing-here".to_string(),
        name: None,
    };
    let resp = handle_show(State(state), Json(req)).await.into_response();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

/// Regression: a call site that drops its guard but not its own `Arc`
/// clone before calling `release_load_lock` leaves the entry stuck.
#[tokio::test]
async fn load_lock_release_actually_removes_the_entry_once_unused() {
    let key = "test-load-lock-release-cleanup";
    let lock = load_lock(key);
    let guard = lock.lock().await;
    drop(guard);
    drop(lock);
    release_load_lock(key);
    assert!(
        !LOAD_LOCKS.lock().unwrap().contains_key(key),
        "release_load_lock must drop the registry entry once nothing else references it"
    );
}

/// Regression: aborting a task while it holds a `LoadLockGuard` must
/// still release the registry entry. `acquire_load_lock`'s caller
/// (`ensure_model`, the unload handler) can itself be cancelled by axum
/// mid-`.await` (a dropped client connection) — code placed after an
/// `.await` doesn't run in that case, so cleanup must live in `Drop`.
#[tokio::test(flavor = "multi_thread")]
async fn load_lock_guard_releases_on_task_cancellation() {
    let key = "test-load-lock-guard-cancel";
    let started = Arc::new(tokio::sync::Notify::new());
    let started_tx = started.clone();
    let handle = tokio::spawn(async move {
        let _guard = acquire_load_lock("test-load-lock-guard-cancel").await;
        started_tx.notify_one();
        std::future::pending::<()>().await;
    });
    started.notified().await;
    handle.abort();
    let _ = handle.await;

    assert!(
        !LOAD_LOCKS.lock().unwrap().contains_key(key),
        "aborting a task holding LoadLockGuard must still release the registry entry"
    );
}

// -- stream_ollama over a mock SSE backend --------------------------------

const MOCK_SSE: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\", world\"},\"finish_reason\":\"stop\"}]}\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":3}}\n",
    "data: [DONE]\n",
);

/// Runs one request through `stream_ollama` against a real HTTP backend
/// serving `MOCK_SSE`, returning its content type and body. The fold
/// tests alone would still pass if the branch, its content type, or a
/// handler's flag forwarding regressed.
async fn run_stream_ollama_sse(
    streaming: bool,
    sse: &'static str,
) -> Result<(String, String), AppError> {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || async move { ([("content-type", "text/event-stream")], sse) }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let resp = stream_ollama(
        streaming,
        Client::new(),
        Target::Local(addr.port()),
        OAIChatRequest {
            messages: vec![OAIMessage::text("user", "hi".to_string())],
            stream: true,
            ..Default::default()
        },
        ActivityGuard::new(&test_state(), "m"),
        Instant::now(),
        Duration::from_millis(1),
        |delta| OllamaChatChunk {
            model: "m".into(),
            created_at: now_rfc3339(),
            message: OllamaMessage {
                role: "assistant".into(),
                content: delta.content,
                thinking: delta.thinking,
                tool_calls: delta.tool_calls,
                ..Default::default()
            },
            done: delta.done,
            done_reason: delta.done_reason,
            logprobs: delta.logprobs,
            metrics: delta.metrics,
        },
    )
    .await?;

    let ct = resp.headers()["content-type"].to_str().unwrap().to_string();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    Ok((ct, String::from_utf8(body.to_vec()).unwrap()))
}

async fn run_stream_ollama(streaming: bool) -> (String, String) {
    run_stream_ollama_sse(streaming, MOCK_SSE)
        .await
        .expect("mock backend answers")
}

#[tokio::test]
async fn stream_ollama_false_returns_one_json_object() {
    let (content_type, body) = run_stream_ollama(false).await;
    assert_eq!(content_type, "application/json");
    let one: serde_json::Value =
        serde_json::from_str(&body).expect("the whole body is one JSON object");
    assert_eq!(one["message"]["content"], "Hello, world");
    assert_eq!(one["done"], true);
    assert_eq!(one["done_reason"], "stop");
    // Ollama's metrics, from the usage chunk and llmman's clock.
    assert_eq!(one["prompt_eval_count"], 4);
    assert_eq!(one["eval_count"], 3);
    assert_eq!(one["load_duration"], 1_000_000);
    assert!(one["total_duration"].is_u64());
    // No llama-server timings in the mock: no guessed eval_duration.
    assert!(one.get("eval_duration").is_none());
}

#[tokio::test]
async fn stream_ollama_true_returns_ndjson_chunks() {
    let (content_type, body) = run_stream_ollama(true).await;
    assert_eq!(content_type, "application/x-ndjson");
    let chunks: Vec<serde_json::Value> = body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("each line is its own object"))
        .collect();
    assert!(chunks.len() > 1, "got {} chunks", chunks.len());
    let joined: String = chunks
        .iter()
        .map(|c| c["message"]["content"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(joined, "Hello, world");
    // Exactly one done chunk, and only it carries the metrics.
    let done: Vec<_> = chunks.iter().filter(|c| c["done"] == true).collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["eval_count"], 3);
    assert!(chunks[0].get("eval_count").is_none());
}

const MOCK_SSE_MIDSTREAM_ERROR: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n",
    "data: {\"error\":{\"message\":\"overloaded\"}}\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\" ignored\"},\"finish_reason\":\"stop\"}]}\n",
    "data: [DONE]\n",
);

const MOCK_SSE_MIDSTREAM_RAW_ERROR: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n",
    "data: {\"error\":{\"code\":503,\"type\":\"server_error\"}}\n",
    "data: [DONE]\n",
);

const MOCK_SSE_TRUNCATED: &str =
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n";

#[tokio::test]
async fn stream_ollama_forwards_midstream_engine_error() {
    // Non-streaming: 502 with error.message.
    let err = run_stream_ollama_sse(false, MOCK_SSE_MIDSTREAM_ERROR)
        .await
        .expect_err("mid-stream error fails non-streaming reply");
    assert_eq!(err.1, StatusCode::BAD_GATEWAY);
    assert_eq!(err.0.to_string(), "overloaded");

    // Non-streaming without error.message: 502 with the whole error value.
    let err = run_stream_ollama_sse(false, MOCK_SSE_MIDSTREAM_RAW_ERROR)
        .await
        .expect_err("raw mid-stream error fails non-streaming reply");
    assert_eq!(err.1, StatusCode::BAD_GATEWAY);
    assert_eq!(err.0.to_string(), r#"{"code":503,"type":"server_error"}"#);

    // Streaming: text chunk followed by one final {"error": "..."} line and nothing after.
    let (content_type, body) = run_stream_ollama_sse(true, MOCK_SSE_MIDSTREAM_ERROR)
        .await
        .expect("streaming response starts before mid-stream error");
    assert_eq!(content_type, "application/x-ndjson");
    let chunks: Vec<serde_json::Value> = body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("each line is valid JSON"))
        .collect();
    assert_eq!(chunks.len(), 2, "got {chunks:?}");
    assert_eq!(chunks[0]["message"]["content"], "Hello");
    assert_eq!(chunks[0]["done"], false);
    assert_eq!(chunks[1], serde_json::json!({ "error": "overloaded" }));

    // Streaming without error.message: falls back to whole error value.
    let (_, body) = run_stream_ollama_sse(true, MOCK_SSE_MIDSTREAM_RAW_ERROR)
        .await
        .expect("streaming response starts before raw error");
    let chunks: Vec<serde_json::Value> = body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("each line is valid JSON"))
        .collect();
    assert_eq!(chunks.len(), 2, "got {chunks:?}");
    assert_eq!(
        chunks[1],
        serde_json::json!({ "error": r#"{"code":503,"type":"server_error"}"# })
    );
}

#[tokio::test]
async fn stream_ollama_truncated_without_error_keeps_existing_behavior() {
    let err = run_stream_ollama_sse(false, MOCK_SSE_TRUNCATED)
        .await
        .expect_err("truncated non-streaming reply fails with 502");
    assert_eq!(err.1, StatusCode::BAD_GATEWAY);
    assert_eq!(
        err.0.to_string(),
        "inference backend closed the connection before finishing"
    );

    let (_, body) = run_stream_ollama_sse(true, MOCK_SSE_TRUNCATED)
        .await
        .expect("truncated streaming reply returns chunks sent so far");
    let chunks: Vec<serde_json::Value> = body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("each line is valid JSON"))
        .collect();
    assert_eq!(chunks.len(), 1, "got {chunks:?}");
    assert_eq!(chunks[0]["message"]["content"], "Hello");
    assert_eq!(chunks[0]["done"], false);
    assert!(chunks[0].get("error").is_none());
}

/// One model's unload counter from the process-wide registry; `0`
/// while the series does not exist yet.
fn unload_count(model: &str, reason: &str) -> u64 {
    let rendered = rendered_registry();
    let needle = format!("llmman_model_unloads_total{{model=\"{model}\",reason=\"{reason}\"}} ");
    rendered
        .lines()
        .find_map(|l| l.strip_prefix(needle.as_str()))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// `oom` cannot be provoked against a real daemon without genuine
/// memory exhaustion, so the eviction path is driven directly.
#[tokio::test]
async fn evicting_for_an_oom_retry_counts_every_model_it_freed() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running.insert(
            "loading-now".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
        mgr.running.insert(
            "evictable-a".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
        mgr.running.insert(
            "evictable-b".into(),
            running_model_fixture(None, Duration::from_secs(0), 0),
        );
        // In flight, so it must be left alone and not counted.
        mgr.running.insert(
            "busy".into(),
            running_model_fixture(None, Duration::from_secs(0), 1),
        );
    }

    let evicted = evict_other_models(&state, "loading-now").await;

    assert!(evicted, "two idle models were evictable");
    // Model names unique to this test, so these are absolute counts.
    assert_eq!(unload_count("evictable-a", "oom"), 1);
    assert_eq!(unload_count("evictable-b", "oom"), 1);
    assert_eq!(
        unload_count("busy", "oom"),
        0,
        "the in-flight model was left alone, so it must not be counted"
    );

    let mgr = state.0.manager.lock().await;
    assert!(mgr.running.contains_key("loading-now"));
    assert!(mgr.running.contains_key("busy"));
    assert!(!mgr.running.contains_key("evictable-a"));
    assert!(!mgr.running.contains_key("evictable-b"));
}

/// `check_running` only inspects a process when a request arrives for
/// it, so a backend that died and was never asked for again reaches
/// its keep_alive deadline looking exactly like a healthy idle model.
#[tokio::test]
async fn the_reaper_labels_an_already_dead_backend_crashed_not_idle() {
    let state = test_state();
    {
        let mut mgr = state.0.manager.lock().await;
        let mut dead =
            running_model_fixture(Some(Duration::from_secs(1)), Duration::from_secs(10), 0);
        match &mut dead.process {
            ModelProcess::Local(_, child, _) => {
                child.kill().await.expect("kill the placeholder process")
            }
            ModelProcess::Container(_, _, container) => container
                .kill()
                .await
                .expect("kill the placeholder process"),
        }
        mgr.running.insert("died-then-expired".into(), dead);
    }

    reap_idle_models_once(&state).await;

    assert_eq!(
        unload_count("died-then-expired", "crashed"),
        1,
        "a backend already dead when the reaper reached it must count as crashed"
    );
    assert_eq!(
        unload_count("died-then-expired", "idle"),
        0,
        "and must not also be counted idle"
    );
    assert!(
        !state
            .0
            .manager
            .lock()
            .await
            .running
            .contains_key("died-then-expired"),
        "it must still be unloaded"
    );
}

/// A label taken from the raw URI grows a series per distinct path,
/// without bound. Against a real router, because what makes this true
/// is axum inserting `MatchedPath` before the layer runs.
#[tokio::test]
async fn the_metrics_route_label_is_the_template_not_the_request_path() {
    let app = Router::new()
        .route(
            "/test-matched-path/:id",
            get(|| async { StatusCode::NO_CONTENT }),
        )
        .layer(middleware::from_fn(track_metrics));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    Client::new()
        .get(format!(
            "http://127.0.0.1:{}/test-matched-path/abc123",
            addr.port()
        ))
        .send()
        .await
        .expect("request reaches the test router");

    // Route template unique to this test, so this is an absolute count.
    let rendered = rendered_registry();
    assert!(
        rendered.contains(
            "llmman_http_requests_total{route=\"/test-matched-path/:id\",status=\"204\"} 1\n"
        ),
        "{rendered}"
    );
    assert!(!rendered.contains("abc123"), "{rendered}");
}

/// `GET /metrics` of `state`, as text.
async fn scrape(state: &AppState) -> String {
    let resp = handle_metrics(State(state.clone())).await.into_response();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(body.to_vec()).unwrap()
}

/// An engine whose `/metrics` answers `status` with `body`; its port.
async fn fake_metrics_engine(status: StatusCode, body: &'static str) -> u16 {
    let app = Router::new().route("/metrics", get(move || async move { (status, body) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

/// One loaded model's engine families are in the scrape; a second model of
/// any engine takes them out, and unloading it brings them back.
#[tokio::test]
async fn the_scrape_carries_the_engines_families_while_one_model_is_loaded() {
    const VLLM: &str = "# TYPE vllm:num_requests_waiting gauge\n\
                        vllm:num_requests_waiting{engine=\"0\"} 2.0\n";
    let state = test_state();
    assert!(!scrape(&state).await.contains("vllm:"));

    let vllm = fake_metrics_engine(StatusCode::OK, VLLM).await;
    mark_loaded(&state, "a:latest", Engine::Vllm, vllm).await;
    let one = scrape(&state).await;
    assert!(one.ends_with(VLLM), "{one}");
    assert!(one.contains("llmman_models_loaded 1\n"), "{one}");

    mark_loaded(&state, "b:latest", Engine::Vllm, vllm).await;
    let two = scrape(&state).await;
    assert!(!two.contains("vllm:"), "{two}");
    assert!(two.contains("llmman_models_loaded 2\n"), "{two}");

    let key = running_key(&state, "b:latest");
    state.0.manager.lock().await.running.remove(&key);
    assert_eq!(scrape(&state).await.matches(VLLM).count(), 1);
}

/// A scrape is not use: it must not keep an idle model loaded.
#[tokio::test]
async fn an_engine_that_does_not_report_leaves_llmmans_own_families() {
    for (engine, status) in [
        // llama-server without --metrics.
        (Engine::LlamaServer, StatusCode::NOT_IMPLEMENTED),
        // No such route: never asked.
        (Engine::Mlx, StatusCode::OK),
    ] {
        let state = test_state();
        let port = fake_metrics_engine(status, "llamacpp:requests_deferred 1\n").await;
        mark_loaded(&state, "a:latest", engine, port).await;
        let last_active = |mgr: &ModelManager| mgr.running.values().next().unwrap().last_active;
        let before = last_active(&*state.0.manager.lock().await);
        let scrape = scrape(&state).await;
        assert!(!scrape.contains("llamacpp:"), "{scrape}");
        assert!(scrape.contains("llmman_models_loaded 1\n"), "{scrape}");
        assert_eq!(last_active(&*state.0.manager.lock().await), before);
    }
}

/// Three in flight on one slot means two are queued.
#[tokio::test]
async fn the_scrape_shows_requests_queued_behind_the_parallel_slots() {
    let state = test_state();
    let mut model = running_model_fixture(None, Duration::ZERO, 3);
    model.parallel_slots = Some(1);
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("queued-model:latest".into(), model);

    let resp = handle_metrics(State(state)).await.into_response();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let scrape = String::from_utf8(body.to_vec()).unwrap();
    for expected in [
        "llmman_requests_in_flight{model=\"queued-model:latest\"} 3\n",
        "llmman_requests_queued{model=\"queued-model:latest\"} 2\n",
    ] {
        assert!(scrape.contains(expected), "{expected} in:\n{scrape}");
    }
}

/// With `LLMMAN_NUM_PARALLEL` unset, `resolve_parallel_slots` reads
/// `total_slots` from llama-server's `/props` so `llmman_requests_queued`
/// still exports once a model has loaded.
#[tokio::test]
async fn queued_metric_uses_props_total_slots_when_num_parallel_is_unset() {
    let port = mock_llama_server(&[("/props", serde_json::json!({"total_slots": 4}))]).await;
    let state = test_state();

    let slots = resolve_parallel_slots(
        &state.0.client,
        Engine::LlamaServer,
        false,
        None,
        false,
        port,
    )
    .await;
    assert_eq!(slots, Some(4));

    let mut model = running_model_fixture(None, Duration::ZERO, 6);
    model.parallel_slots = slots;
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("auto-slots:latest".into(), model);

    let resp = handle_metrics(State(state)).await.into_response();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let scrape = String::from_utf8(body.to_vec()).unwrap();
    for expected in [
        "llmman_requests_in_flight{model=\"auto-slots:latest\"} 6\n",
        "llmman_requests_queued{model=\"auto-slots:latest\"} 2\n",
    ] {
        assert!(scrape.contains(expected), "{expected} in:\n{scrape}");
    }
}

#[tokio::test]
async fn resolve_parallel_slots_honors_explicit_parallel_and_fallbacks() {
    let props_port = mock_llama_server(&[("/props", serde_json::json!({"total_slots": 4}))]).await;
    let empty_props_port = mock_llama_server(&[("/props", serde_json::json!({}))]).await;
    let client = reqwest::Client::new();

    // Explicit `LLMMAN_NUM_PARALLEL` wins over `/props` when user args don't override it.
    assert_eq!(
        resolve_parallel_slots(
            &client,
            Engine::LlamaServer,
            false,
            Some(2),
            false,
            props_port
        )
        .await,
        Some(2)
    );
    // User-set `--parallel` in extra args / env falls through to `/props`.
    assert_eq!(
        resolve_parallel_slots(
            &client,
            Engine::LlamaServer,
            false,
            Some(2),
            true,
            props_port
        )
        .await,
        Some(4)
    );
    // Diffusion and non-llama-server backends do not query `/props` slots.
    assert_eq!(
        resolve_parallel_slots(&client, Engine::LlamaServer, true, None, false, props_port).await,
        None
    );
    assert_eq!(
        resolve_parallel_slots(&client, Engine::Vllm, false, None, false, props_port).await,
        None
    );
    // Missing `total_slots` or an unreachable port returns `None`.
    assert_eq!(
        resolve_parallel_slots(
            &client,
            Engine::LlamaServer,
            false,
            None,
            false,
            empty_props_port
        )
        .await,
        None
    );
    assert_eq!(
        resolve_parallel_slots(&client, Engine::LlamaServer, false, None, false, 0).await,
        None
    );
}

/// Any localhost page is an allowed origin, so one that can reach the
/// daemon could otherwise read a scrape out of a browser. What makes
/// this true is `/metrics` being merged *after* `.layer(cors_layer())`
/// in [`build_router`]; an edit moving it up compiles.
#[tokio::test]
async fn the_scrape_endpoint_is_outside_the_cors_layer() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), true);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let get = |path: &'static str| {
        let url = format!("http://127.0.0.1:{}{path}", addr.port());
        async move {
            Client::new()
                .get(url)
                .header("origin", "http://localhost:3000")
                .send()
                .await
                .expect("request reaches the test router")
        }
    };

    // The control: the same origin on an ordinary route *is* allowed.
    let version = get("/api/version").await;
    assert_eq!(
        version
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000"),
        "a page served from localhost is meant to be an allowed origin"
    );

    let scrape = get("/metrics").await;
    assert_eq!(scrape.status(), StatusCode::OK, "the scrape route answers");
    assert!(
        !scrape.headers().contains_key("access-control-allow-origin"),
        "a browser page can read the scrape endpoint"
    );
}

/// `latest` when unpinned, beside the identity fields older clients read.
#[tokio::test]
async fn api_version_reports_the_engine_settings_the_daemon_started_with() {
    let version_of = |inner: Inner| async move {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(AppState(Arc::new(inner)), false);
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Client::new()
            .get(format!("http://127.0.0.1:{}/api/version", addr.port()))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()
    };

    let mut pinned = test_inner(std::env::temp_dir());
    pinned.llama_cpp_version = crate::llama_release::LlamaPin::Explicit("b12503".into());
    pinned.sglang_version = Some("v0.5.19".into());
    let body = version_of(pinned).await;
    assert_eq!(body["llama_cpp_version"], "b12503");
    assert_eq!(body["sglang_version"], "v0.5.19");
    assert!(body["vllm_version"].is_null());
    assert_eq!(body["version"], env!("LLMMAN_VERSION"));
    assert_eq!(body["pid"], std::process::id());

    let body = version_of(test_inner(std::env::temp_dir())).await;
    assert_eq!(body["llama_cpp_version"], "latest");
}

/// A 404 rather than a 403, so a disabled endpoint is indistinguishable
/// from a build that never had one; and nothing is recorded either.
#[tokio::test]
async fn the_scrape_endpoint_is_absent_unless_the_operator_enabled_it() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), false);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let url = format!("http://127.0.0.1:{}", addr.port());
    let scrape = Client::new()
        .get(format!("{url}/metrics"))
        .send()
        .await
        .expect("request reaches the test router");
    assert_eq!(scrape.status(), StatusCode::NOT_FOUND);

    // The control: the rest of the daemon is unaffected.
    let version = Client::new()
        .get(format!("{url}/api/version"))
        .send()
        .await
        .expect("request reaches the test router");
    assert_eq!(version.status(), StatusCode::OK);

    // Off means off — see `build_router`. `/ui/*path` because the
    // registry is process-wide and this asserts an absence: no other
    // test requests it, so the series exists only if this disabled
    // router wrote it, whatever status the handler returned.
    Client::new()
        .get(format!("{url}/ui/index.html"))
        .send()
        .await
        .expect("request reaches the test router");
    assert!(
        !rendered_registry().contains("route=\"/ui/*path\""),
        "a router built with metrics disabled must not write to the registry"
    );
}

// -- /llmman/shell ------------------------------------------------------

fn shell_state(policy: shell::Policy) -> AppState {
    let mut inner = test_inner(std::env::temp_dir());
    inner.shell = policy;
    AppState(Arc::new(inner))
}

/// A plain GET reports the policy; an upgrade under a disabled policy
/// is refused with the same reason, so the UI can explain rather than
/// show a dead terminal.
#[tokio::test]
async fn a_disabled_shell_reports_why_and_refuses_the_upgrade() {
    let url = serve_router(shell_state(shell::Policy {
        disabled: Some("LLMMAN_SHELL is off".into()),
        origins: default_allowed_origins(),
        command: Vec::new(),
        token_digest: auth::digest(SHELL_TOKEN),
        token_unsaved: Default::default(),
    }))
    .await;
    let client = Client::new();
    let status: shell::Status = client
        .get(format!("{url}/llmman/shell"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        status,
        shell::Status {
            enabled: false,
            reason: Some("LLMMAN_SHELL is off".into()),
            token_required: true,
        }
    );
    let upgrade = ws_upgrade(&client, &format!("{url}/llmman/shell"), None)
        .send()
        .await
        .unwrap();
    assert_eq!(upgrade.status(), StatusCode::FORBIDDEN);
    assert_eq!(upgrade.text().await.unwrap(), "LLMMAN_SHELL is off");
}

/// Browsers do not apply CORS to WebSockets, so the route checks
/// `Origin` itself: a page on another site is refused, a localhost
/// page or a client with no page at all is not.
#[tokio::test]
async fn only_a_page_the_daemon_would_answer_cors_for_may_open_a_shell() {
    let url = serve_router(shell_state(shell::Policy {
        disabled: None,
        origins: default_allowed_origins(),
        command: Vec::new(),
        token_digest: auth::digest(SHELL_TOKEN),
        token_unsaved: Default::default(),
    }))
    .await;
    let client = Client::new();
    let shell_url = format!("{url}/llmman/shell");

    let evil = ws_upgrade(&client, &shell_url, Some("https://evil.example"))
        .send()
        .await
        .unwrap();
    assert_eq!(evil.status(), StatusCode::FORBIDDEN);
    assert!(evil.text().await.unwrap().contains("evil.example"));

    let status: shell::Status = client
        .get(&shell_url)
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        !status.enabled,
        "the status reply must agree with the refusal"
    );

    for origin in [
        None,
        Some("http://localhost:3000"),
        Some("http://127.0.0.1"),
    ] {
        let status: shell::Status = {
            let mut req = client.get(&shell_url);
            if let Some(o) = origin {
                req = req.header("origin", o);
            }
            req.send().await.unwrap().json().await.unwrap()
        };
        assert!(status.enabled, "{origin:?} should be admitted");
    }
}

/// The whole protocol over a real socket: bytes in, output out, the
/// exit status as the closing text frame. A fixed program, not the
/// runner's login shell. ConPTY asks the terminal for its cursor
/// position (`ESC[6n`) and holds the child until answered; xterm.js
/// does that in the browser, so the test does it here.
#[tokio::test]
async fn a_shell_session_round_trips_bytes_and_reports_the_exit_status() {
    use futures::SinkExt as _;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest as _;
    use tokio_tungstenite::tungstenite::Message as WsMessage;

    #[cfg(windows)]
    let command = ["cmd.exe", "/c", "echo got:marker& exit 7"];
    #[cfg(not(windows))]
    let command = ["sh", "-c", "read line; echo \"got:$line\"; exit 7"];
    let url = serve_router(shell_state(shell::Policy {
        disabled: None,
        origins: default_allowed_origins(),
        command: command.map(str::to_string).to_vec(),
        token_digest: auth::digest(SHELL_TOKEN),
        token_unsaved: Default::default(),
    }))
    .await;
    let ws_url = format!("{}/llmman/shell", url.replace("http://", "ws://"));
    let mut request = ws_url.into_client_request().unwrap();
    request.headers_mut().insert(
        "sec-websocket-protocol",
        shell_token_protocol().parse().unwrap(),
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();

    ws.send(WsMessage::Text(
        r#"{"resize":{"cols":120,"rows":40}}"#.into(),
    ))
    .await
    .unwrap();
    #[cfg(not(windows))]
    ws.send(WsMessage::Binary(b"marker\r".to_vec()))
        .await
        .unwrap();

    let mut output = Vec::new();
    let mut exit = None;
    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => panic!("no exit frame; output so far: {:?}", String::from_utf8_lossy(&output)),
            frame = ws.next() => match frame {
                Some(Ok(WsMessage::Binary(bytes))) => {
                    if bytes.windows(4).any(|w| w == b"\x1b[6n") {
                        ws.send(WsMessage::Binary(b"\x1b[1;1R".to_vec())).await.unwrap();
                    }
                    output.extend_from_slice(&bytes);
                }
                Some(Ok(WsMessage::Text(text))) => {
                    exit = Some(serde_json::from_str::<serde_json::Value>(&text).unwrap());
                }
                Some(Ok(WsMessage::Close(_))) | None => break,
                Some(Ok(_)) => {}
                Some(Err(e)) => panic!("socket error: {e}"),
            }
        }
    }
    let text = String::from_utf8_lossy(&output);
    assert!(text.contains("got:marker"), "{text:?}");
    assert_eq!(exit, Some(serde_json::json!({ "exit": 7 })), "{text:?}");
}

/// Hyper derives `Content-Length` from the body's size hint, and a
/// wrapped stream has none: wrapping every body made every JSON reply
/// chunked. Nothing but a live response proves the header survived.
#[tokio::test]
async fn timing_a_response_does_not_cost_it_its_content_length() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), true);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let url = format!("http://127.0.0.1:{}", addr.port());
    for route in ["/api/version", "/metrics"] {
        let response = Client::new()
            .get(format!("{url}{route}"))
            .send()
            .await
            .expect("request reaches the test router");
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        assert!(
            response.headers().contains_key("content-length"),
            "{route} lost its content-length: {:?}",
            response.headers()
        );
        assert!(
            !response.headers().contains_key("transfer-encoding"),
            "{route} was made chunked: {:?}",
            response.headers()
        );
    }
}

/// A wrapper that recorded at header time would make this equal to
/// TTFB, which is the conflation the split exists to end.
#[tokio::test]
async fn the_total_duration_clock_stops_at_the_end_of_the_body_not_the_headers() {
    let app = Router::new()
        .route(
            "/test-slow-body",
            get(|| async {
                // Headers immediately, body 200ms later.
                Body::from_stream(futures::stream::once(async {
                    sleep(Duration::from_millis(200)).await;
                    Ok::<_, std::convert::Infallible>(Bytes::from_static(b"done"))
                }))
            }),
        )
        .layer(middleware::from_fn(track_metrics));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let body = Client::new()
        .get(format!("http://127.0.0.1:{}/test-slow-body", addr.port()))
        .send()
        .await
        .expect("request reaches the test router")
        .text()
        .await
        .expect("the body arrives in full");
    assert_eq!(body, "done");

    let rendered = rendered_registry();
    // TTFB landed in the fastest bucket; total duration did not.
    assert!(
        rendered.contains(
            "llmman_http_request_ttfb_seconds_bucket{route=\"/test-slow-body\",le=\"0.05\"} 1\n"
        ),
        "headers were ready immediately:\n{rendered}"
    );
    assert!(
            rendered.contains(
                "llmman_http_request_duration_seconds_bucket{route=\"/test-slow-body\",le=\"0.05\"} 0\n"
            ),
            "the body took 200ms, so total duration cannot be under 50ms:\n{rendered}"
        );
    assert!(
        rendered
            .contains("llmman_http_request_duration_seconds_count{route=\"/test-slow-body\"} 1\n"),
        "the body ended, so it was recorded exactly once:\n{rendered}"
    );
}

/// Only generation routes are logged, and the handler still gets the
/// whole body — an echo handler proves it without a model to load.
#[tokio::test]
async fn record_prompt_logs_generation_requests_and_hands_the_body_on() {
    let log =
        std::env::temp_dir().join(format!("llmman-record-prompt-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let mut inner = test_inner(std::env::temp_dir());
    inner.prompt_log = Some(log.clone());
    let state = AppState(Arc::new(inner));

    let echo = || post(|body: Bytes| async move { body });
    let app = Router::new()
        .route("/api/chat", echo())
        .route("/api/embed", echo())
        .route("/v1/chat/completions", echo())
        .route("/v1beta/models/*path", echo())
        .route("/gemini/:model/*gemini_path", echo())
        .layer(middleware::from_fn_with_state(state.clone(), record_prompt))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let send = |route: &str, body: &'static str, headers: &'static [(&str, &str)]| {
        let url = format!("http://127.0.0.1:{}{route}", addr.port());
        async move {
            let mut map = reqwest::header::HeaderMap::new();
            for (k, v) in [
                ("user-agent", "test-agent/1"),
                ("content-type", "application/json"),
            ]
            .iter()
            .chain(headers)
            {
                map.insert(*k, v.parse().unwrap());
            }
            Client::new()
                .post(url)
                .headers(map)
                .body(body)
                .send()
                .await
                .expect("request reaches the test router")
                .text()
                .await
                .unwrap()
        }
    };

    let chat = r#"{"model":"m","messages":[{"role":"user","content":"hello there"}]}"#;
    assert_eq!(
        send("/api/chat", chat, &[]).await,
        chat,
        "the handler got the body"
    );
    // Not prompts: another route, a load/unload request, a browser's
    // forged cross-site request, a method the route doesn't take.
    send("/api/embed", r#"{"model":"m","input":"vector me"}"#, &[]).await;
    send("/api/chat", r#"{"model":"m","messages":[]}"#, &[]).await;
    send(
        "/api/chat",
        chat,
        &[
            ("content-type", "text/plain"),
            ("origin", "https://evil.example"),
        ],
    )
    .await;
    Client::new()
        .get(format!("http://127.0.0.1:{}/api/chat", addr.port()))
        .body(chat)
        .send()
        .await
        .expect("request reaches the test router");
    // Nor on the OpenAI routes, which `refuse_cross_site` turns away too.
    send(
        "/v1/chat/completions",
        chat,
        &[
            ("content-type", "text/plain"),
            ("origin", "https://evil.example"),
        ],
    )
    .await;
    send("/v1/chat/completions", chat, &[]).await;

    let gemini = r#"{"model":"ignored-body-model","contents":[{"role":"user","parts":[{"text":"describe this"},{"inlineData":{"mimeType":"image/png","data":"aGVsbG8="}}]}]}"#;
    let encoded_model = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(PAIR);
    let base = format!("/gemini/{encoded_model}/v1beta/models/agy-helper-model");
    assert_eq!(
        send(&format!("{base}:streamGenerateContent"), gemini, &[]).await,
        gemini
    );
    send(&format!("{base}:countTokens"), gemini, &[]).await;
    send(
        "/gemini/invalid!/v1beta/models/m:streamGenerateContent",
        gemini,
        &[],
    )
    .await;
    // AGY switched models: the path names the one that serves the request.
    send(
        &format!("/gemini/{encoded_model}/v1beta/models/llmman.provider/openai/gpt-5:streamGenerateContent"),
        gemini,
        &[],
    )
    .await;
    // Gemini's own path. It logs no count and no unknown method.
    for method in ["generateContent", "countTokens", "embedContent"] {
        let path = format!("/v1beta/models/docker.io/ai/gemma4:e2b:{method}");
        assert_eq!(send(&path, gemini, &[]).await, gemini);
    }

    let entries = crate::promptlog::read(&log).unwrap();
    let _ = std::fs::remove_file(&log);
    let routes: Vec<&str> = entries.iter().map(|e| e.route.as_str()).collect();
    assert_eq!(
        routes,
        [
            "/api/chat",
            "/v1/chat/completions",
            "/gemini/:model/*gemini_path",
            "/gemini/:model/*gemini_path",
            "/v1beta/models/*path"
        ],
        "{entries:?}"
    );
    assert_eq!(entries[0].model, "m");
    assert_eq!(entries[0].prompt, "hello there");
    assert_eq!(entries[0].client.as_deref(), Some("test-agent/1"));
    assert_eq!(entries[2].model, PAIR);
    assert_eq!(entries[2].prompt, "describe this");
    assert_eq!(entries[2].client.as_deref(), Some("test-agent/1"));
    assert_eq!(entries[3].model, "llmman.provider/openai/gpt-5");
    assert_eq!(entries[4].model, "docker.io/ai/gemma4:e2b");
    assert_eq!(entries[4].prompt, "describe this");
}

/// Every route that takes a generation body.
const GENERATION_ROUTES: [&str; 10] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/v1/responses/input_tokens",
    "/api/chat",
    "/api/generate",
    "/v1beta/models/m:generateContent",
    "/gemini/m/v1beta/models/m:generateContent",
];

/// The router answering `body` posted to `route` in memory, no socket.
///
/// A refused body must never cross loopback: the server answers 413 and
/// closes with the rest of the upload unread, which resets the connection
/// and, on Windows, discards the 413 the client has not read yet (a
/// `send()` error on the 32 MiB test). The extractor and the logging
/// middleware, which enforce the cap, run the same without a transport.
async fn post_in_memory(
    app: &Router,
    route: &str,
    body: axum::body::Body,
) -> axum::http::StatusCode {
    use tower::ServiceExt as _;
    let mut request = axum::http::Request::builder()
        .method("POST")
        .uri(route)
        .header("content-type", "application/json")
        .body(body)
        .unwrap();
    request
        .extensions_mut()
        .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            1,
        ))));
    app.clone().oneshot(request).await.unwrap().status()
}

/// Exercise the real router, including the logger that reads before handlers.
#[tokio::test]
async fn generation_routes_accept_large_bodies_and_keep_the_32_mib_cap() {
    let dir = tempfile::tempdir().unwrap();
    // Malformed JSON reaches parsing only if body extraction succeeds.
    let body = Bytes::from(vec![b' '; GENERATION_BODY_LIMIT_BYTES + 1]);
    for logging in [false, true] {
        let mut inner = test_inner(dir.path().to_path_buf());
        if logging {
            inner.prompt_log = Some(dir.path().join("prompts.jsonl"));
        }
        let app = build_router(AppState(Arc::new(inner)), false);
        for route in GENERATION_ROUTES {
            for (size, too_large) in [
                (GENERATION_BODY_LIMIT_BYTES, false),
                (GENERATION_BODY_LIMIT_BYTES + 1, true),
            ] {
                // A known length is refused up front, an unknown one only
                // once the stream passes the cap.
                let bytes = body.slice(..size);
                let streamed = axum::body::Body::from_stream(futures::stream::once({
                    let bytes = bytes.clone();
                    async { Ok::<_, std::io::Error>(bytes) }
                }));
                for (how, body) in [
                    ("sized", axum::body::Body::from(bytes)),
                    ("streamed", streamed),
                ] {
                    let status = post_in_memory(&app, route, body).await;
                    // Spaces are not JSON, so an accepted body still fails in
                    // the handler (400 or 500, depending on the route). It
                    // must not be the limit's 413. One byte over must be.
                    assert_eq!(
                        status == StatusCode::PAYLOAD_TOO_LARGE,
                        too_large,
                        "{route}, logging={logging}, size={size}, {how}, status={status}"
                    );
                }
            }
        }
        let show_body = || axum::body::Body::from(vec![b' '; 3 * 1024 * 1024]);
        assert_eq!(
            post_in_memory(&app, "/api/show", show_body()).await,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }
}

/// A body of exactly the cap crosses a real socket, which the in-memory
/// test above does not exercise. Only accepted bodies go over the wire:
/// the server reads all of them, so no connection is closed with upload
/// left. Each request gets a fresh connection, never a pooled one the
/// server may be closing.
#[tokio::test]
async fn a_body_of_the_32_mib_cap_is_accepted_over_a_socket() {
    let dir = tempfile::tempdir().unwrap();
    let body = Bytes::from(vec![b' '; GENERATION_BODY_LIMIT_BYTES]);
    for logging in [false, true] {
        let mut inner = test_inner(dir.path().to_path_buf());
        if logging {
            inner.prompt_log = Some(dir.path().join("prompts.jsonl"));
        }
        let url = serve_router(AppState(Arc::new(inner))).await;
        let client = Client::builder().pool_max_idle_per_host(0).build().unwrap();
        let bytes = body.clone();
        let status = client
            .post(format!("{url}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(reqwest::Body::wrap_stream(futures::stream::once(async {
                Ok::<_, std::io::Error>(bytes)
            })))
            .send()
            .await
            .unwrap()
            .status();
        assert_ne!(status, StatusCode::PAYLOAD_TOO_LARGE, "logging={logging}");
    }
}

/// An over-limit body is refused as the extractor would refuse it.
/// The limit is lowered to 64 bytes rather than exceeding the 2 MB
/// default: a 413 sent while the client still has megabytes to send
/// is a client-side ConnectionAborted on Windows.
#[tokio::test]
async fn record_prompt_keeps_the_body_limit() {
    let mut inner = test_inner(std::env::temp_dir());
    inner.prompt_log = Some(std::env::temp_dir().join("llmman-unwritten.jsonl"));
    let state = AppState(Arc::new(inner));
    let app = Router::new()
        .route("/api/chat", post(|body: Bytes| async move { body }))
        .layer(middleware::from_fn_with_state(state.clone(), record_prompt))
        .layer(DefaultBodyLimit::max(64))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let send = |len: usize| {
        let url = format!("http://127.0.0.1:{}/api/chat", addr.port());
        async move {
            Client::new()
                .post(url)
                .body(vec![b' '; len])
                .send()
                .await
                .expect("request reaches the test router")
                .status()
        }
    };
    assert_eq!(send(256).await, StatusCode::PAYLOAD_TOO_LARGE);
    // The control: under the limit, the body reaches the handler.
    assert_eq!(send(32).await, StatusCode::OK);
}

// -- API keys (the `auth` module) -----------------------------------------

fn keyed_state(keys: &[&str]) -> AppState {
    let mut inner = test_inner(std::env::temp_dir());
    inner.auth = auth::Policy::with_keys(keys.iter().copied());
    AppState(Arc::new(inner))
}

/// Every route but the UI's own files wants the key, in either header
/// spelling; a wrong or missing one is a 401 with a challenge.
#[tokio::test]
async fn a_keyed_daemon_refuses_everything_but_its_own_page_without_the_key() {
    let url = serve_router_with(keyed_state(&["k1", "k2"]), true).await;
    let client = Client::new();

    for path in [
        "/api/version",
        "/v1/models",
        "/llmman/node",
        "/llmman/connect",
        "/llmman/devices",
        "/llmman/search?q=qwen",
        "/llmman/search/popular",
        "/llmman/search/model?name=hf.co/o/r",
        "/llmman/search/avatar?name=hf.co/o/r",
        "/llmman/shell",
        "/metrics",
    ] {
        let r = client.get(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(r.headers()["www-authenticate"], "Bearer realm=\"llmman\"");
        let body: serde_json::Value = r.json().await.unwrap();
        let error = match path.starts_with("/v1/") {
            true => &body["error"]["message"],
            false => &body["error"],
        };
        assert!(error.as_str().unwrap().contains("API key"), "{body}");

        let wrong = client
            .get(format!("{url}{path}"))
            .bearer_auth("k3")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED, "{path}");
    }

    // A POST route too, with a body that would otherwise be a 400.
    let r = client
        .post(format!("{url}/api/show"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);

    // Either spelling, either key.
    let bearer = client
        .get(format!("{url}/api/version"))
        .bearer_auth("k1")
        .send()
        .await
        .unwrap();
    assert_eq!(bearer.status(), StatusCode::OK);
    let x_api_key = client
        .get(format!("{url}/api/version"))
        .header("x-api-key", "k2")
        .send()
        .await
        .unwrap();
    assert_eq!(x_api_key.status(), StatusCode::OK);
    for (key, expected) in [("k2", StatusCode::OK), ("k3", StatusCode::UNAUTHORIZED)] {
        let response = client
            .get(format!("{url}/api/version"))
            .header("x-goog-api-key", key)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }
    let scrape = client
        .get(format!("{url}/metrics"))
        .bearer_auth("k2")
        .send()
        .await
        .unwrap();
    assert_eq!(scrape.status(), StatusCode::OK);

    // The page loads, so it can ask for the key. Metrics off: another test
    // asserts the process-wide registry never sees `/ui/*path`.
    let url = serve_router(keyed_state(&["k1"])).await;
    for path in ["/", "/ui/index.html"] {
        let r = client.get(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::OK, "{path}");
        let r = client.head(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::OK, "HEAD {path}");
    }
    // So do its other routes; an API path does not, HTML or not.
    for (path, expected) in [
        ("/models", StatusCode::OK),
        ("/api/version", StatusCode::UNAUTHORIZED),
        ("/api/nope", StatusCode::UNAUTHORIZED),
        ("//evil.example/c/x", StatusCode::UNAUTHORIZED),
    ] {
        let r = client
            .get(format!("{url}{path}"))
            .header("accept", "text/html")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), expected, "{path}");
    }
}

/// Probes carry no key. Only `GET` and `HEAD` of the two exact paths are open.
#[tokio::test]
async fn health_needs_no_key_and_opens_nothing_else() {
    let client = Client::new();
    let open = serve_router(keyed_state(&[])).await;
    let keyed = serve_router(keyed_state(&["k1"])).await;
    for url in [&open, &keyed] {
        for path in ["/health", "/v1/health"] {
            let r = client.get(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(r.status(), StatusCode::OK, "{path}");
            let body: serde_json::Value = r.json().await.unwrap();
            assert_eq!(body, serde_json::json!({"status": "ok"}));
            let r = client.head(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(r.status(), StatusCode::OK, "HEAD {path}");
        }
    }
    for (method, path) in [
        ("GET", "/api/version"),
        ("GET", "/health/x"),
        ("GET", "/healthz"),
        ("GET", "/v1/health/x"),
        ("POST", "/health"),
        ("POST", "/v1/health"),
    ] {
        let r = client
            .request(method.parse().unwrap(), format!("{keyed}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "{method} {path}");
    }
    // Not a page of the web UI either, for a browser.
    let r = client
        .get(format!("{open}/health/x"))
        .header("accept", "text/html")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
}

/// A browser's preflight carries no credential; refusing it would make
/// every cross-origin page fail before it could send the key.
#[tokio::test]
async fn a_keyed_daemon_still_answers_cors_preflights() {
    let url = serve_router(keyed_state(&["k1"])).await;
    let r = Client::new()
        .request(
            reqwest::Method::OPTIONS,
            format!("{url}/v1/chat/completions"),
        )
        .header("origin", "http://localhost:3000")
        .header("access-control-request-method", "POST")
        .header(
            "access-control-request-headers",
            "authorization,content-type",
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(
        r.headers()["access-control-allow-origin"],
        "http://localhost:3000"
    );
}

/// The key that opened the daemon is not a provider key, and must not be
/// relayed as one — while a provider key in the other header still is.
#[tokio::test]
async fn the_daemon_key_is_stripped_before_the_handler_sees_the_headers() {
    let state = keyed_state(&["daemon-key"]);
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::<HeaderMap>::new()));
    let captured = seen.clone();
    let app = Router::new()
        .route(
            "/api/version",
            get(move |headers: HeaderMap| async move {
                captured.lock().await.push(headers);
                "ok"
            }),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_key,
        ))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://127.0.0.1:{}/api/version",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = Client::new();

    client
        .get(&url)
        .bearer_auth("daemon-key")
        .send()
        .await
        .unwrap();
    client
        .get(&url)
        .bearer_auth("sk-provider")
        .header("x-api-key", "daemon-key")
        .send()
        .await
        .unwrap();
    client
        .get(&url)
        .bearer_auth("daemon-key")
        .header("x-api-key", "sk-provider")
        .send()
        .await
        .unwrap();
    client
        .get(&url)
        .bearer_auth("daemon-key")
        .header("x-api-key", "daemon-key")
        .header("x-goog-api-key", "daemon-key")
        .send()
        .await
        .unwrap();

    client
        .get(&url)
        .header("x-goog-api-key", "daemon-key")
        .send()
        .await
        .unwrap();
    client
        .get(&url)
        .bearer_auth("daemon-key")
        .header("x-goog-api-key", "sk-provider")
        .send()
        .await
        .unwrap();

    let seen = seen.lock().await;
    assert_eq!(seen.len(), 6);
    assert!(seen[0].get("authorization").is_none());
    assert_eq!(client_api_key(Some(&seen[0])), None);
    assert!(seen[1].get("x-api-key").is_none());
    assert_eq!(
        client_api_key(Some(&seen[1])).as_deref(),
        Some("sk-provider")
    );
    assert!(seen[2].get("authorization").is_none());
    assert_eq!(
        client_api_key(Some(&seen[2])).as_deref(),
        Some("sk-provider")
    );
    assert!(seen[3].get("x-goog-api-key").is_none());
    assert_eq!(client_api_key(Some(&seen[3])), None);
    assert!(seen[4].get("x-goog-api-key").is_none());
    assert_eq!(client_api_key(Some(&seen[4])), None);
    assert_eq!(seen[5]["x-goog-api-key"], "sk-provider");
}

/// An authenticated caller is the operator, so the daemon's own provider
/// key is spent for it however the daemon is bound — `key_usable` says so.
#[test]
fn an_authenticated_caller_may_spend_the_daemon_provider_key() {
    let mut cross_site = HeaderMap::new();
    cross_site.insert("sec-fetch-site", "cross-site".parse().unwrap());
    let keyed = keyed_state(&["k"]);
    assert!(daemon_key_spendable(&keyed, None));
    assert!(daemon_key_spendable(&keyed, Some(&cross_site)));
    // Open: the loopback rule, as before (the test process's LLMMAN_HOST
    // decides the first half; the cross-site half is refused regardless).
    assert!(!daemon_key_spendable(&test_state(), Some(&cross_site)));
}

/// Setting a provider key follows the rule for spending one: a keyed
/// daemon's caller may, an open daemon's page on another site may not.
#[test]
fn provider_keys_are_set_only_by_whoever_may_spend_them() {
    let mut cross_site = HeaderMap::new();
    cross_site.insert("sec-fetch-site", "cross-site".parse().unwrap());
    let keyed = keyed_state(&["k"]);
    assert_eq!(provider_key_write_refusal(&keyed, &cross_site), None);
    assert_eq!(provider_key_write_refusal(&keyed, &HeaderMap::new()), None);
    assert!(provider_key_write_refusal(&test_state(), &cross_site)
        .is_some_and(|r| r.contains("another site")));
}

/// A daemon whose provider keys live in one temporary llmman.conf, and
/// a catalog that knows `anthropic` without asking models.dev. Holds the
/// provider-key lock for as long as the guard lives.
struct ProviderKeyFixture {
    dir: std::path::PathBuf,
    path: std::path::PathBuf,
    _one: std::sync::MutexGuard<'static, ()>,
}

impl ProviderKeyFixture {
    fn new(name: &str) -> Self {
        let one = crate::config::PROVIDER_KEYS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = std::env::temp_dir().join(format!("llmman-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("llmman.conf");
        *crate::config::TEST_PROVIDER_FILES.lock().unwrap() = vec![path.clone()];
        crate::providers::hold_catalog_for_tests(
            r#"{"anthropic": {"id": "anthropic", "name": "Anthropic",
                "npm": "@ai-sdk/anthropic", "env": ["ANTHROPIC_API_KEY"],
                "models": {"claude-sonnet-5": {}}}}"#,
        );
        Self {
            dir,
            path,
            _one: one,
        }
    }
}

impl Drop for ProviderKeyFixture {
    fn drop(&mut self) {
        crate::config::TEST_PROVIDER_FILES.lock().unwrap().clear();
        let _ = crate::config::reload_provider_keys();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// PUT then DELETE, end to end: the file holds the key (owner-only), no
/// reply carries it, `env_override` matches the daemon's environment, and
/// the very next request spends what the file now says.
#[tokio::test]
async fn a_provider_key_put_then_delete_takes_effect_at_once() {
    let fx = ProviderKeyFixture::new("provider-key-e2e");
    let url = serve_router(keyed_state(&["k"])).await;
    let client = Client::new();
    let route = format!("{url}/llmman/providers/anthropic/key");
    let secret = "sk-e2e-0123456789";

    let r = client
        .put(&route)
        .bearer_auth("k")
        .json(&serde_json::json!({ "api_key": secret }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let body = r.text().await.unwrap();
    assert!(!body.contains(secret), "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["id"], "anthropic");
    assert_eq!(v["key_env"], "ANTHROPIC_API_KEY");
    assert_eq!(
        v["env_override"],
        crate::providers::key_from_env("ANTHROPIC_API_KEY").is_some()
    );
    assert_eq!(v["key_usable"], true);
    assert!(std::fs::read_to_string(&fx.path).unwrap().contains(secret));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&fx.path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    assert_eq!(
        crate::config::provider_api_key("anthropic").as_deref(),
        Some(secret),
        "spent from the next request on"
    );

    let r = client.delete(&route).bearer_auth("k").send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert!(!std::fs::read_to_string(&fx.path).unwrap().contains(secret));
    assert_eq!(crate::config::provider_api_key("anthropic"), None);

    // Nothing left to remove still reloads, and still answers 200.
    let r = client.delete(&route).bearer_auth("k").send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
}

/// A config file that no longer parses: the route fails without quoting
/// it (a parse error echoes the line, here an `api_key`), and the keys in
/// force stay as they were.
#[tokio::test]
async fn a_malformed_config_never_reaches_the_reply() {
    let fx = ProviderKeyFixture::new("provider-key-redact");
    let leaked = "sk-must-not-leak-42";
    std::fs::write(
        &fx.path,
        format!("[providers.anthropic]\napi_key = \"{leaked}\n"),
    )
    .unwrap();
    let url = serve_router(keyed_state(&["k"])).await;
    let client = Client::new();
    let route = format!("{url}/llmman/providers/anthropic/key");

    let put = client
        .put(&route)
        .bearer_auth("k")
        .json(&serde_json::json!({"api_key": "sk-new-one"}))
        .send()
        .await
        .unwrap();
    let delete = client.delete(&route).bearer_auth("k").send().await.unwrap();
    for r in [put, delete] {
        assert_eq!(r.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = r.text().await.unwrap();
        assert!(!body.contains(leaked), "{body}");
        assert!(!body.contains("api_key ="), "{body}");
        assert!(body.contains("log"), "{body}");
    }
}

/// `PUT|DELETE /llmman/providers/:id/key` sit behind the daemon's key
/// like every route, refuse an open daemon's cross-site page, and take
/// one non-blank line; none of their answers carries a key.
#[tokio::test]
async fn the_provider_key_route_checks_before_it_writes() {
    let mut inner = test_inner(std::env::temp_dir());
    inner.auth = auth::Policy::with_keys(["k"]);
    let keyed = serve_router(AppState(Arc::new(inner))).await;
    let client = Client::new();
    let route = format!("{keyed}/llmman/providers/anthropic/key");

    let anonymous = client
        .put(&route)
        .json(&serde_json::json!({"api_key": "sk-secret"}))
        .send()
        .await
        .unwrap();
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let anonymous = client.delete(&route).send().await.unwrap();
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);

    for blank in ["", "  ", "sk-a\nsk-b"] {
        let r = client
            .put(&route)
            .bearer_auth("k")
            .json(&serde_json::json!({ "api_key": blank }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "{blank:?}");
        assert!(!r.text().await.unwrap().contains("sk-"), "{blank:?}");
    }

    let open = serve_router(test_state()).await;
    let r = client
        .put(format!("{open}/llmman/providers/anthropic/key"))
        .header("sec-fetch-site", "cross-site")
        .json(&serde_json::json!({"api_key": "sk-secret"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    assert!(!r.text().await.unwrap().contains("sk-secret"));
}

/// A client with no `Origin` (not a browser) and no API key needs the token.
#[tokio::test]
async fn a_keyless_daemon_opens_a_shell_only_with_its_token() {
    let url = serve_router(shell_state(shell::Policy {
        disabled: None,
        origins: default_allowed_origins(),
        command: Vec::new(),
        token_digest: auth::digest(SHELL_TOKEN),
        token_unsaved: Default::default(),
    }))
    .await;
    let client = Client::new();
    let shell_url = format!("{url}/llmman/shell");

    let bare = ws_upgrade(&client, &shell_url, None).send().await.unwrap();
    assert_eq!(bare.status(), StatusCode::UNAUTHORIZED);
    assert!(bare
        .text()
        .await
        .unwrap()
        .contains("the shell needs the token"));

    let wrong = ws_upgrade(&client, &shell_url, None)
        .header("sec-websocket-protocol", "llmman.shell.nope")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
    assert!(wrong
        .text()
        .await
        .unwrap()
        .contains("the shell needs the token"));

    let protocol = shell_token_protocol();
    let opened = ws_upgrade(&client, &shell_url, None)
        .header("sec-websocket-protocol", protocol.as_str())
        .send()
        .await
        .unwrap();
    assert_eq!(opened.status(), StatusCode::SWITCHING_PROTOCOLS);
    assert_eq!(
        opened.headers()["sec-websocket-protocol"],
        protocol.as_str()
    );
}

/// The browser cannot set a header on an upgrade, so the shell takes
/// the key and the token as subprotocols and echoes the token's, as the
/// handshake requires. The key alone opens no shell.
#[tokio::test]
async fn a_shell_upgrade_presents_its_key_as_a_subprotocol() {
    let mut inner = test_inner(std::env::temp_dir());
    inner.auth = auth::Policy::with_keys(["k"]);
    inner.shell = shell::Policy {
        disabled: None,
        origins: default_allowed_origins(),
        command: Vec::new(),
        token_digest: auth::digest(SHELL_TOKEN),
        token_unsaved: Default::default(),
    };
    let url = serve_router(AppState(Arc::new(inner))).await;
    let client = Client::new();
    let shell_url = format!("{url}/llmman/shell");

    let bare = ws_upgrade(&client, &shell_url, None).send().await.unwrap();
    assert_eq!(bare.status(), StatusCode::UNAUTHORIZED);

    let wrong = ws_upgrade(&client, &shell_url, None)
        .header("sec-websocket-protocol", crate::auth::ws_protocol("nope"))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

    let protocol = crate::auth::ws_protocol("k");
    let key_only = ws_upgrade(&client, &shell_url, None)
        .header("sec-websocket-protocol", format!("chat, {protocol}"))
        .send()
        .await
        .unwrap();
    assert_eq!(key_only.status(), StatusCode::UNAUTHORIZED);
    assert!(key_only
        .text()
        .await
        .unwrap()
        .contains("the shell needs the token"));

    let token = shell_token_protocol();
    let keyed = ws_upgrade(&client, &shell_url, None)
        .header(
            "sec-websocket-protocol",
            format!("chat, {protocol}, {token}"),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(keyed.status(), StatusCode::SWITCHING_PROTOCOLS);
    assert_eq!(keyed.headers()["sec-websocket-protocol"], token.as_str());
}

/// A peer is sent this node's peer key along with the hop marker.
#[tokio::test]
async fn a_peer_request_carries_the_peer_key_when_there_is_one() {
    let (origin, seen) = mock_peer(node(0, &[], &[])).await;
    let mut inner = test_inner(std::env::temp_dir());
    inner.peers = vec![origin.clone()];
    inner.peer_key = Some("pool-key".into());
    let state = AppState(Arc::new(inner));

    let mut req = OAIChatRequest {
        model: "docker.io/ai/m:latest".into(),
        ..Default::default()
    };
    let _body = post_chat(
        &Client::new(),
        &aggregation::target(&state, origin),
        &mut req,
    )
    .await
    .unwrap();
    let mut headers = HeaderMap::new();
    aggregation::unload(&state, "docker.io/ai/m:latest", &headers).await;
    headers.insert(aggregation::HOP, "1".parse().unwrap());
    assert!(
        !aggregation::unload(&state, "docker.io/ai/m:latest", &headers).await,
        "a hopped request is not forwarded again"
    );

    let calls = seen.lock().await;
    assert_eq!(calls.len(), 2, "{calls:?}");
    for (_, headers, _) in calls.iter() {
        assert_eq!(headers[aggregation::HOP], "1");
        assert_eq!(headers["authorization"], "Bearer pool-key");
    }
}

/// Under `LLMMAN_AUTH=off` a configured key is still recognized and
/// stripped, never relayed as the caller's own; nothing is refused.
#[tokio::test]
async fn an_unenforced_policy_strips_its_keys_without_refusing_anyone() {
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::<HeaderMap>::new()));
    let captured = seen.clone();
    let mut inner = test_inner(std::env::temp_dir());
    inner.auth = auth::Policy::with_keys(["daemon-key"]).optional();
    let state = AppState(Arc::new(inner));
    let app = Router::new()
        .route(
            "/api/version",
            get(move |headers: HeaderMap| async move {
                captured.lock().await.push(headers);
                "ok"
            }),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_key,
        ))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://127.0.0.1:{}/api/version",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = Client::new();

    let bare = client.get(&url).send().await.unwrap();
    assert_eq!(bare.status(), StatusCode::OK);
    let keyed = client
        .get(&url)
        .bearer_auth("daemon-key")
        .header("x-api-key", "sk-provider")
        .header("x-goog-api-key", "daemon-key")
        .send()
        .await
        .unwrap();
    assert_eq!(keyed.status(), StatusCode::OK);
    let seen = seen.lock().await;
    assert!(seen[1].get("authorization").is_none());
    assert!(seen[1].get("x-goog-api-key").is_none());
    assert_eq!(
        client_api_key(Some(&seen[1])).as_deref(),
        Some("sk-provider")
    );
}

// -- usage ledger ------------------------------------------------------------

fn temp_log(label: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "llmman-{label}-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&path);
    path
}

/// A peer with `docker.io/ai/m:latest` loaded that streams as llama-server
/// does: `timings` on the finish chunk, or with `include_usage` on the
/// usage chunk after it. Records each request body.
async fn usage_peer() -> (String, Arc<tokio::sync::Mutex<Vec<serde_json::Value>>>) {
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let captured = seen.clone();
    let node = node(8 << 30, &["docker.io/ai/m:latest"], &[]);
    let app = Router::new()
        .route("/llmman/node", get(move || async move { Json(node) }))
        .route(
            "/v1/chat/completions",
            post(move |Json(req): Json<serde_json::Value>| async move {
                captured.lock().await.push(req.clone());
                let usage = serde_json::json!({
                    "prompt_tokens": 120, "completion_tokens": 7,
                    "prompt_tokens_details": { "cached_tokens": 100 }
                });
                if req["stream"] != true {
                    let body = serde_json::json!({
                        "choices": [{ "message": { "content": "hi" } }],
                        "usage": usage,
                    });
                    return ([("content-type", "application/json")], body.to_string());
                }
                let timings =
                    serde_json::json!({ "prompt_n": 20, "cache_n": 100, "predicted_n": 7 });
                let finish =
                    serde_json::json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }] });
                let mut sse =
                    String::from("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
                if req["stream_options"]["include_usage"] == true {
                    let last =
                        serde_json::json!({ "choices": [], "usage": usage, "timings": timings });
                    sse.push_str(&format!("data: {finish}\n\ndata: {last}\n\n"));
                } else {
                    let mut finish = finish;
                    finish["timings"] = timings;
                    sse.push_str(&format!("data: {finish}\n\n"));
                }
                sse.push_str("data: [DONE]\n\n");
                ([("content-type", "text/event-stream")], sse)
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (origin, seen)
}

/// llama-server's keep-alive comments reach every client but the OpenAI Go
/// SDK's, which reads one as an event with no data and fails.
#[tokio::test]
async fn a_keep_alive_comment_is_dropped_for_the_openai_go_sdk_only() {
    const SSE: &str =
        ":\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n:\n\ndata: [DONE]\n\n";
    let node = node(8 << 30, &["docker.io/ai/m:latest"], &[]);
    let app = Router::new()
        .route("/llmman/node", get(move || async move { Json(node) }))
        .route(
            "/v1/chat/completions",
            post(|| async { ([("content-type", "text/event-stream")], SSE) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base = serve_router(AppState(Arc::new(inner_with_peers(vec![origin], 0)))).await;

    let stream_as = |agent: &'static str| {
        let url = format!("{base}/v1/chat/completions");
        async move {
            Client::new()
                .post(url)
                .header("user-agent", agent)
                .json(&serde_json::json!({
                    "model": "docker.io/ai/m",
                    "stream": true,
                    "messages": [{ "role": "user", "content": "hello" }],
                }))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap()
        }
    };
    assert_eq!(stream_as("test-agent/1").await, SSE);
    let go = stream_as("OpenAI/Go 1.3.0").await;
    assert!(go.lines().all(|line| !line.starts_with(':')), "{go}");
    assert_eq!(go.matches("data: ").count(), 2, "{go}");
    assert!(go.ends_with("data: [DONE]\n\n"), "{go}");
    assert!(!go.starts_with('\n'), "{go}");
}

/// A local stream is not asked for usage (its `timings` report it), so the
/// client's stream is untouched; each request is one ledger line, joined
/// to the prompt log.
#[tokio::test]
async fn the_usage_ledger_records_each_reply_and_leaves_the_stream_as_asked() {
    let (origin, seen) = usage_peer().await;
    let usage_log = temp_log("usage");
    let prompt_log = temp_log("prompts");
    let mut inner = inner_with_peers(vec![origin], 0);
    inner.usage_log = Some(usage_log.clone());
    inner.prompt_log = Some(prompt_log.clone());
    let base = serve_router(AppState(Arc::new(inner))).await;

    let chat = |extra: serde_json::Value| {
        let mut body = serde_json::json!({
            "model": "docker.io/ai/m",
            "messages": [{ "role": "user", "content": "hello" }],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let url = format!("{base}/v1/chat/completions");
        async move {
            let resp = Client::new()
                .post(url)
                .header("user-agent", "test-agent/1")
                .json(&body)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            resp.text().await.unwrap()
        }
    };

    let unasked = chat(serde_json::json!({ "stream": true })).await;
    assert!(unasked.ends_with("data: [DONE]\n\n"), "{unasked}");
    assert!(!unasked.contains("usage"), "not asked for: {unasked}");
    assert!(unasked.contains("\"timings\""), "{unasked}");
    assert!(seen.lock().await[0].get("stream_options").is_none());

    let asked = chat(serde_json::json!({
        "stream": true, "stream_options": { "include_usage": true }
    }))
    .await;
    assert!(asked.contains("\"prompt_tokens\":120"), "{asked}");

    let whole = chat(serde_json::json!({})).await;
    assert!(whole.contains("\"usage\""), "{whole}");
    assert!(
        seen.lock().await[2].get("stream_options").is_none(),
        "an unstreamed request is left alone"
    );

    let entries = ledger_of(&usage_log, 3).await;
    let prompts = crate::promptlog::read(&prompt_log).unwrap();
    let _ = std::fs::remove_file(&usage_log);
    let _ = std::fs::remove_file(&prompt_log);
    assert_eq!(entries.len(), 3, "{entries:?}");
    assert_eq!(prompts.len(), 3, "{prompts:?}");
    for (entry, prompt) in entries.iter().zip(&prompts) {
        assert_eq!(entry.id, prompt.id, "the two logs join");
        assert_eq!(entry.route, "/v1/chat/completions");
        assert_eq!(entry.model, "docker.io/ai/m:latest");
        assert_eq!(entry.provider, None, "a peer is not a provider");
        assert_eq!(entry.client.as_deref(), Some("test-agent/1"));
        assert_eq!(entry.tokens, crate::usage::Tokens::new(120, 100, 0, 7));
        assert_eq!((entry.rate, entry.cost), (None, None), "no price, not free");
    }
}

/// A rerank reply reports the prompt tokens it read, as an embeddings one does.
#[tokio::test]
async fn the_usage_ledger_records_a_rerank_reply() {
    let node = node(8 << 30, &["docker.io/ai/m:latest"], &[]);
    let reply = serde_json::json!({
        "results": [{ "index": 0, "relevance_score": 0.9 }],
        "usage": { "prompt_tokens": 20, "total_tokens": 20 },
    });
    let app = Router::new()
        .route("/llmman/node", get(move || async move { Json(node) }))
        .route("/v1/rerank", post(move || async move { Json(reply) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let usage_log = temp_log("usage-rerank");
    let mut inner = inner_with_peers(vec![origin], 0);
    inner.usage_log = Some(usage_log.clone());
    let base = serve_router(AppState(Arc::new(inner))).await;

    let ask = serde_json::json!({ "model": "docker.io/ai/m", "query": "q", "documents": ["d"] });
    let resp = post_with(&base, "/v1/rerank", ask, serde_json::json!({})).await;
    assert_eq!(resp.status(), StatusCode::OK);
    resp.bytes().await.unwrap();

    let entries = ledger_of(&usage_log, 1).await;
    let _ = std::fs::remove_file(&usage_log);
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].route, "/v1/rerank");
    assert_eq!(entries[0].model, "docker.io/ai/m:latest");
    assert_eq!(entries[0].tokens, crate::usage::Tokens::new(20, 0, 0, 0));
}

/// A provider's reply is priced and keeps its `Content-Length`, even under
/// a (client-settable) hop header; a provider stream is asked for usage,
/// which the client then doesn't see. No target, a failure, or a local
/// reply to a hop records nothing.
#[tokio::test]
async fn the_usage_ledger_prices_a_provider_reply_and_skips_the_rest() {
    let usage_log = temp_log("usage-priced");
    let mut inner = test_inner(std::env::temp_dir());
    inner.usage_log = Some(usage_log.clone());
    let state = AppState(Arc::new(inner));

    fn routed() {
        let cost = crate::providers::Cost {
            cache_read: Some(0.3),
            cache_write: Some(3.75),
            ..crate::providers::Cost::flat(3.0, 15.0)
        };
        let target = Target::Remote(Arc::new(RemoteTarget {
            provider: "openrouter".into(),
            base_url: "https://openrouter.invalid/api/v1".into(),
            wire: Wire::OpenAi,
            model: "anthropic/claude-sonnet-4".into(),
            max_output: None,
            cost: Some(cost),
            credential: None,
            auth: Default::default(),
            session: None,
        }));
        usage::note_target(
            "llmman.provider/openrouter/anthropic/claude-sonnet-4",
            &target,
        );
    }
    let messages = r#"{"type":"message","usage":{"input_tokens":130,"cache_read_input_tokens":17010,"cache_creation_input_tokens":1000,"output_tokens":412}}"#;
    let app = Router::new()
        .route(
            "/v1/messages",
            post(move || async move {
                routed();
                ([("content-type", "application/json")], messages)
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                // No target: an error before resolution, say.
                r#"{"usage":{"prompt_tokens":5,"completion_tokens":5}}"#
            }),
        )
        .route(
            "/v1/completions",
            post(|| async {
                let mut req = serde_json::json!({ "stream": true });
                usage::ask_for_stream_usage(&mut req);
                assert_eq!(req["stream_options"]["include_usage"], true);
                routed();
                let sse = "data: {\"choices\":[{\"text\":\"hi\",\"finish_reason\":\"stop\"}]}\n\n\
                    data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\n\
                    data: [DONE]\n\n";
                let body = futures::stream::iter(sse.as_bytes().chunks(7).map(|c| {
                    Ok::<_, std::convert::Infallible>(Bytes::copy_from_slice(c))
                }));
                ([("content-type", "text/event-stream")], Body::from_stream(body))
            }),
        )
        .route(
            "/api/generate",
            post(|| async {
                usage::note_target("m", &Target::Local(1));
                r#"{"done":true,"prompt_eval_count":5,"eval_count":5}"#
            }),
        )
        .route(
            "/api/chat",
            post(|| async {
                routed();
                (
                    StatusCode::BAD_GATEWAY,
                    r#"{"prompt_eval_count":5,"eval_count":5}"#,
                )
            }),
        )
        .layer(middleware::from_fn_with_state(
            (state.clone(), false),
            usage::record_usage,
        ))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let client = Client::new();
    let resp = client
        .post(format!("{base}/v1/messages"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers().get("content-length").map(|v| v.as_bytes()),
        Some(messages.len().to_string().as_bytes()),
        "an in-memory reply stays unchunked"
    );
    assert_eq!(resp.text().await.unwrap(), messages);
    let stream = client
        .post(format!("{base}/v1/completions"))
        .send()
        .await
        .unwrap();
    assert!(!stream.text().await.unwrap().contains("usage"));
    for route in ["/v1/chat/completions", "/api/chat"] {
        client.post(format!("{base}{route}")).send().await.unwrap();
    }
    for route in ["/api/generate", "/v1/messages"] {
        client
            .post(format!("{base}{route}"))
            .header(aggregation::HOP, "1")
            .send()
            .await
            .unwrap();
    }

    let mut entries = ledger_of(&usage_log, 3).await;
    let _ = std::fs::remove_file(&usage_log);
    assert_eq!(entries.len(), 3, "{entries:?}");
    let streamed = entries
        .iter()
        .position(|e| e.route == "/v1/completions")
        .unwrap();
    assert_eq!(
        entries.remove(streamed).tokens,
        crate::usage::Tokens::new(10, 0, 0, 1)
    );
    assert_eq!(entries[0].tokens, entries[1].tokens);
    let entry = &entries[0];
    assert_eq!(entry.id.len(), 40);
    assert_eq!(entry.provider.as_deref(), Some("openrouter"));
    assert_eq!(
        entry.tokens,
        crate::usage::Tokens::new(18_140, 17_010, 1_000, 412)
    );
    let want = (130.0 * 3.0 + 17_010.0 * 0.3 + 1_000.0 * 3.75 + 412.0 * 15.0) / 1e6;
    assert!((entry.cost.unwrap() - want).abs() < 1e-12, "{entry:?}");
    assert_eq!(entry.rate.unwrap().cache_read, 0.3);
}

/// A blank `?model=` names nothing, so it must not trigger a catalog fetch.
#[test]
fn a_blank_model_hint_is_no_hint() {
    let hint = |model: Option<&str>| {
        super::ProviderQuery {
            model: model.map(str::to_string),
        }
        .model()
        .map(str::to_string)
    };
    assert_eq!(hint(None), None);
    assert_eq!(hint(Some("")), None);
    assert_eq!(hint(Some("  \t")), None);
    assert_eq!(
        hint(Some(" claude-sonnet-5-5 ")),
        Some("claude-sonnet-5-5".into())
    );
}

// -- /v1 replies from a llama-server that answers under its own path ----

/// The `model` llama-server puts in every reply: its own weights path.
const BACKEND_MODEL_PATH: &str =
    "/models/bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517";

/// A llama-server stand-in answering every `/v1` route under that path.
fn llama_server_standin() -> Router {
    let completion = || {
        Json(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": BACKEND_MODEL_PATH,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Hello" },
                "finish_reason": "stop"
            }],
        }))
    };
    let sse = |body: String| ([("content-type", "text/event-stream")], body).into_response();
    Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(req): Json<serde_json::Value>| async move {
                if req["stream"] != true {
                    return completion().into_response();
                }
                let chunk = |content: &str, finish: Option<&str>| {
                    let chunk = serde_json::json!({
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": BACKEND_MODEL_PATH,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": content },
                            "finish_reason": finish,
                        }],
                    });
                    format!("data: {chunk}\n\n")
                };
                sse(format!(
                    "{}{}data: [DONE]\n\n",
                    chunk("Hel", None),
                    chunk("lo", Some("stop"))
                ))
            }),
        )
        .route("/v1/completions", post(move || async move { completion() }))
        .route(
            "/v1/embeddings",
            post(|Json(req): Json<serde_json::Value>| async move {
                let embedding = if req["encoding_format"] == "base64" {
                    serde_json::json!(encode_f32s(&[3.0, 4.0, 12.0]))
                } else {
                    serde_json::json!([3.0, 4.0, 12.0])
                };
                Json(serde_json::json!({
                    "object": "list",
                    "model": BACKEND_MODEL_PATH,
                    "data": [{ "object": "embedding", "index": 0, "embedding": embedding }],
                    "usage": { "prompt_tokens": 2, "total_tokens": 2 },
                }))
            }),
        )
}

/// A decision model's llama-server stand-in: answers `/v1/systemone` with
/// the request's raw text as `received`, so nothing here can sort it.
fn decision_server_standin() -> Router {
    Router::new().route(
        "/v1/systemone",
        post(|body: String| async move {
            let received = serde_json::to_string(&body).unwrap();
            let usage = r#"{"input_tokens":3,"output_tokens":0}"#;
            // Out of alphabetical order on purpose.
            (
                [("content-type", "application/json")],
                format!(
                    r#"{{"model":"{BACKEND_MODEL_PATH}","answers":{{"zebra?":{{"type":"noul","noul":0.9}},"apple?":{{"type":"noul","noul":0.1}}}},"usage":{usage},"received":{received}}}"#
                ),
            )
        })
        // No limit of its own: what is under test is the daemon's.
        .layer(DefaultBodyLimit::disable()),
    )
}

/// The daemon's router, with `model` loaded as a local backend served by
/// `backend`.
async fn serve_over(model: &str, backend: Router) -> String {
    serve_over_state(model, backend, false).await.0
}

/// [`serve_over`], returning the state too, the model a decision model if `decision`.
async fn serve_over_state(model: &str, backend: Router, decision: bool) -> (String, AppState) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
    // A dead fixture is no loaded model: the request would pull the real
    // one, and a pull in flight outlives the test. Fail before any request.
    sleep(Duration::from_millis(250)).await;
    assert!(
        loaded.process.is_alive(),
        "the placeholder process exited as soon as it was spawned"
    );
    loaded.port = listener.local_addr().unwrap().port();
    loaded.decision = decision;
    tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let state = test_state();
    let key = running_key(&state, model);
    state.0.manager.lock().await.running.insert(key, loaded);
    (serve_router(state.clone()).await, state)
}

/// A client for [`serve_over_state`]'s daemons that gives up: a stalled
/// request should fail, not hang CI.
fn stand_in_client() -> Client {
    Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

/// POSTs `body` with the fields of `extra` added.
async fn post_with(
    base: &str,
    route: &str,
    mut body: serde_json::Value,
    extra: serde_json::Value,
) -> reqwest::Response {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let resp = stand_in_client()
        .post(format!("{base}{route}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{route}");
    resp
}

/// The `data:` payloads of an SSE body, `[DONE]` excluded.
fn sse_payloads(stream: &str) -> Vec<serde_json::Value> {
    stream
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect()
}

/// Replies name the client's model, not llama-server's own path.
#[tokio::test(flavor = "multi_thread")]
async fn openai_replies_name_the_model_the_client_asked_for() {
    let base = serve_over("qwen3.5:0.8b", llama_server_standin()).await;
    let ask = |route: &'static str, extra: serde_json::Value| {
        let body = serde_json::json!({
            "model": "qwen3.5:0.8b",
            "messages": [{ "role": "user", "content": "hi" }],
            "prompt": "hi",
            "input": "hi",
            "max_tokens": 8,
        });
        let base = base.clone();
        async move { post_with(&base, route, body, extra).await }
    };
    let stream = serde_json::json!({ "stream": true });

    for route in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
        let body: serde_json::Value = ask(route, serde_json::json!({}))
            .await
            .json()
            .await
            .unwrap();
        assert_eq!(body["model"], "qwen3.5:0.8b", "{route}");
    }

    let text = ask("/v1/chat/completions", stream.clone())
        .await
        .text()
        .await
        .unwrap();
    assert!(
        !text.contains("/models/") && text.ends_with("data: [DONE]\n\n"),
        "{text}"
    );
    let chunks = sse_payloads(&text);
    assert_eq!(chunks.len(), 2, "{text}");
    for chunk in &chunks {
        assert_eq!(chunk["model"], "qwen3.5:0.8b");
        assert_eq!(chunk["id"], "chatcmpl-1");
    }
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "lo");

    // The Responses API nests the model inside `response`; `event:` lines stay.
    let text = ask("/v1/responses", stream).await.text().await.unwrap();
    assert!(!text.contains("/models/"), "{text}");
    assert_eq!(sse_payloads(&text)[0]["response"]["model"], "qwen3.5:0.8b");
    assert!(
        text.contains("event: response.output_text.delta\n"),
        "{text}"
    );
}

/// A model fills a schema in the order it is given, so properties reach the
/// engine in the order the client wrote them.
#[tokio::test(flavor = "multi_thread")]
async fn object_members_reach_the_engine_in_the_order_written() {
    const ANSWER: &str =
        r#""properties":{"reasoning":{"type":"string"},"answer":{"type":"string"}}"#;
    const PARAMETERS: &str = r#""properties":{"z":{"type":"string"},"a":{"type":"string"}}"#;
    let schema = format!(r#"{{"type":"object",{ANSWER},"required":["reasoning","answer"]}}"#);
    let parameters = format!(r#"{{"type":"object",{PARAMETERS},"required":["z","a"]}}"#);
    let function = format!(r#""name":"f","parameters":{parameters}"#);
    let messages = r#""messages":[{"role":"user","content":"hi"}]"#;

    let seen = Arc::new(StdMutex::new(Vec::new()));
    let engine = {
        let seen = seen.clone();
        Router::new().fallback(move |body: String| async move {
            seen.lock().unwrap().push(body);
            Json(serde_json::json!({
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "{}" },
                    "finish_reason": "stop"
                }],
            }))
        })
    };
    let base = serve_over("qwen3.5:0.8b", engine).await;
    let mut reordered = Vec::new();
    for (route, rest) in [
        (
            "/api/chat",
            format!(
                r#"{messages},"format":{schema},"tools":[{{"type":"function","function":{{{function}}}}}]"#
            ),
        ),
        (
            "/v1/chat/completions",
            format!(
                r#"{messages},"response_format":{{"type":"json_schema","json_schema":{{"name":"r","schema":{schema}}}}},"tools":[{{"type":"function","function":{{{function}}}}}]"#
            ),
        ),
        (
            "/v1/responses",
            format!(
                r#""input":"hi","text":{{"format":{{"type":"json_schema","name":"r","schema":{schema}}}}},"tools":[{{"type":"function",{function}}}]"#
            ),
        ),
        (
            "/v1/messages",
            format!(
                r#""max_tokens":8,{messages},"output_format":{{"type":"json_schema","schema":{schema}}},"tools":[{{"name":"f","input_schema":{parameters}}}]"#
            ),
        ),
    ] {
        stand_in_client()
            .post(format!("{base}{route}"))
            .header("content-type", "application/json")
            .body(format!(
                r#"{{"model":"qwen3.5:0.8b","stream":false,{rest}}}"#
            ))
            .send()
            .await
            .unwrap();
        let sent = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(sent.len(), 1, "{route}");
        if !sent[0].contains(ANSWER) || !sent[0].contains(PARAMETERS) {
            reordered.push((route, sent));
        }
    }
    assert!(reordered.is_empty(), "{reordered:#?}");
}

/// A backend dying mid-reply aborts the client's stream rather than
/// ending it cleanly.
#[tokio::test(flavor = "multi_thread")]
async fn a_backend_dying_mid_stream_aborts_the_clients_stream() {
    use futures::StreamExt as _;
    let dying = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let first = futures::stream::once(async {
                Ok::<_, std::io::Error>(Bytes::from("data: {\"model\":\"x\"}\n\n"))
            });
            let then = futures::stream::once(async {
                sleep(Duration::from_millis(50)).await;
                Err(std::io::Error::other("backend died"))
            });
            (
                [("content-type", "text/event-stream")],
                axum::body::Body::from_stream(first.chain(then)),
            )
        }),
    );
    let base = serve_over("qwen3.5:0.8b", dying).await;
    let body = serde_json::json!({
        "model": "qwen3.5:0.8b", "messages": [{ "role": "user", "content": "hi" }],
    });
    let resp = post_with(
        &base,
        "/v1/chat/completions",
        body,
        serde_json::json!({ "stream": true }),
    )
    .await;
    let err = resp
        .text()
        .await
        .expect_err("a truncated reply must not look complete");
    // A stalled stream also ends in a timeout, without the abort arriving.
    assert!(
        !err.is_timeout(),
        "the abort must reach the client before its timeout: {err}"
    );
}

// -- options.num_ctx sizes the load -------------------------------------------

/// A llama-server model loaded with `window`, from a model trained on `trained`.
fn loaded_with(window: Option<u32>, trained: Option<u32>) -> RunningModel {
    let mut model = running_model_fixture(None, Duration::ZERO, 0);
    model.context_window = window;
    model.trained_ctx = trained;
    model
}

/// A request's `num_ctx` is met by a load at that window, floored at 4 and cut
/// to the trained context as Ollama does; only llama-server loads take one.
#[tokio::test]
async fn num_ctx_is_applied_as_ollama_applies_it() {
    assert_eq!(effective_ctx(4096, Some(40960)), 4096);
    assert_eq!(effective_ctx(1 << 20, Some(40960)), 40960);
    assert_eq!(effective_ctx(1 << 20, None), 1 << 20);
    assert_eq!(effective_ctx(1, Some(40960)), 4);

    let model = loaded_with(Some(8192), Some(40960));
    assert!(!model.needs_context(Some(8192)) && !model.needs_context(None));
    assert!(model.needs_context(Some(4096)) && model.needs_context(Some(1 << 20)));
    assert!(!loaded_with(Some(40960), Some(40960)).needs_context(Some(1 << 20)));
    // An unrecorded window counts as different: the reload records one.
    assert!(loaded_with(None, Some(4096)).needs_context(Some(4096)));
    for engine in [Engine::Mlx, Engine::Vllm, Engine::Sglang, Engine::VllmOmni] {
        let mut other = running_model_fixture_with_engine(engine, None);
        other.context_window = Some(8192);
        assert!(!other.needs_context(Some(4096)), "{engine:?}");
    }

    let gguf = ModelPath::Gguf(PathBuf::from("m.gguf"), None);
    assert_eq!(ctx_for_load(Some(4096), &gguf, false), Some(4096));
    assert_eq!(ctx_for_load(Some(4096), &gguf, true), None, "ds4");
    assert_eq!(ctx_for_load(None, &gguf, false), None);
    let diffusion = ModelPath::Diffusion(Default::default());
    assert_eq!(ctx_for_load(Some(4096), &diffusion, false), Some(4096));
    for other in [
        ModelPath::SafeTensors(PathBuf::from("m")),
        ModelPath::Omni(PathBuf::from("m")),
        ModelPath::OpenVino(PathBuf::from("m")),
    ] {
        assert_eq!(ctx_for_load(Some(4096), &other, false), None);
    }
}

/// A model at another window is neither claimed nor dropped by the lookup;
/// no window, or the one it has, uses it as before.
#[tokio::test]
async fn a_model_at_another_window_is_not_reused_for_a_request_that_names_one() {
    let state = test_state();
    let key = running_key(&state, "qwen3:0.6b");
    let in_flight = |state: &AppState, key: &str| {
        let (state, key) = (state.clone(), key.to_string());
        async move { state.0.manager.lock().await.running[&key].in_flight }
    };
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.clone(), loaded_with(Some(40960), Some(40960)));

    assert!(check_running_for(&state, &key, Some(4096), &mut None)
        .await
        .is_none());
    assert_eq!(in_flight(&state, &key).await, 0);
    for ctx in [None, Some(40960), Some(1 << 20)] {
        let (_, guard) = check_running_for(&state, &key, ctx, &mut None)
            .await
            .unwrap();
        assert_eq!(in_flight(&state, &key).await, 1);
        drop(guard);
        for _ in 0..100 {
            if in_flight(&state, &key).await == 0 {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(in_flight(&state, &key).await, 0, "{ctx:?}");
    }
}

/// An idle model at another window is unloaded, and only that one; the slot
/// comes back reserved for its replacement.
#[tokio::test]
async fn retiring_a_model_for_its_window_unloads_only_a_mismatch() {
    let state = test_state();
    let key = running_key(&state, "qwen3:0.6b");
    let other = running_key(&state, "gemma3:1b");
    {
        let mut mgr = state.0.manager.lock().await;
        mgr.running
            .insert(key.clone(), loaded_with(Some(40960), Some(40960)));
        mgr.running
            .insert(other.clone(), loaded_with(Some(8192), Some(40960)));
    }
    for ctx in [None, Some(40960), Some(1 << 20)] {
        assert!(
            retire_for_context(&state, &key, ctx).await.is_none(),
            "{ctx:?}"
        );
    }
    let never = "docker.io/ai/never-loaded:latest";
    assert!(retire_for_context(&state, never, Some(4096))
        .await
        .is_none());
    assert_eq!(state.0.manager.lock().await.pending_loads, 0);

    let reserved = retire_for_context(&state, &key, Some(4096)).await;
    let mgr = state.0.manager.lock().await;
    assert!(reserved.is_some() && mgr.pending_loads == 1);
    assert!(!mgr.running.contains_key(&key));
    assert!(
        mgr.running.contains_key(&other),
        "another model is untouched"
    );
}

/// With room for one model, another model's load waits for the slot a
/// retired model frees instead of starting while the old backend stops.
#[tokio::test(flavor = "multi_thread")]
async fn the_slot_a_retired_model_frees_is_kept_for_its_replacement() {
    let mut inner = test_inner(std::env::temp_dir());
    inner.max_loaded_models = 1;
    let state = AppState(Arc::new(inner));
    let key = running_key(&state, "qwen3:0.6b");
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.clone(), loaded_with(Some(40960), Some(40960)));

    let reserved = retire_for_context(&state, &key, Some(4096)).await.unwrap();
    let competitor = {
        let state = state.clone();
        tokio::spawn(async move { enforce_max_loaded_models(&state, "wanted", 1).await })
    };
    sleep(Duration::from_millis(300)).await;
    assert!(!competitor.is_finished(), "it must not take the room");
    drop(reserved);
    let slot = tokio::time::timeout(Duration::from_secs(10), competitor)
        .await
        .expect("takes the room once it is released")
        .unwrap();
    assert!(slot.is_ok());
}

/// A model waiting to be retired keeps what it is serving and takes no new
/// requests, whatever they ask: left taking them, traffic could keep it busy
/// and the reload would never come. A retirer that gives up clears the mark.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_waiting_to_be_retired_takes_no_new_requests() {
    let state = test_state();
    let key = running_key(&state, "qwen3:0.6b");
    let mut busy = loaded_with(Some(40960), Some(40960));
    busy.in_flight = 1;
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.clone(), busy);
    let retire = || {
        let (state, key) = (state.clone(), key.clone());
        tokio::spawn(async move { retire_for_context(&state, &key, Some(4096)).await })
    };
    let retiring = || async {
        for _ in 0..200 {
            if state.0.manager.lock().await.running[&key]
                .retiring
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return true;
            }
            sleep(Duration::from_millis(10)).await;
        }
        false
    };

    let waiting = retire();
    assert!(retiring().await, "it marks the model");
    assert!(!waiting.is_finished(), "and waits for the request");
    for ctx in [None, Some(40960), Some(4096)] {
        assert!(
            check_running_for(&state, &key, ctx, &mut None)
                .await
                .is_none(),
            "{ctx:?}"
        );
    }
    assert_eq!(state.0.manager.lock().await.running[&key].in_flight, 1);

    waiting.abort();
    let _ = waiting.await;
    let (_, guard) = check_running_for(&state, &key, None, &mut None)
        .await
        .unwrap();
    drop(guard);

    let waiting = retire();
    assert!(retiring().await);
    change_loaded(&state, "qwen3:0.6b", |m| m.in_flight = 0).await;
    let reserved = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect("retires once idle")
        .unwrap();
    assert!(reserved.is_some());
    assert!(!state.0.manager.lock().await.running.contains_key(&key));
}

/// The same content under another name is not this load's to unload.
#[tokio::test]
async fn retiring_leaves_the_same_content_under_another_name_alone() {
    let state = test_state();
    let by_digest = "docker.io/ai/m@sha256:d16e".to_string();
    let mut model = loaded_with(Some(40960), Some(40960));
    model.digest = "sha256:d16e".into();
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(by_digest.clone(), model);

    let retired = retire_for_context(&state, "docker.io/ai/m:v1", Some(4096)).await;
    assert!(retired.is_none());
    assert!(state
        .0
        .manager
        .lock()
        .await
        .running
        .contains_key(&by_digest));
}

/// Not a test: the `llama-server` [`FakeLlamaServer`] runs, this binary
/// re-entered through its script. It answers `/v1/models` with the `meta`
/// llama-server reports for its flags and every other request on `--port`
/// with `200 {}` until killed, and does nothing run on its own.
#[cfg(unix)]
#[test]
#[ignore = "entered by FakeLlamaServer, not a test of its own"]
fn fake_llama_server_child() {
    use std::io::{Read, Write};
    // One argument per line, so a path keeps its spaces.
    let Ok(args) = std::env::var("LLMMAN_FAKE_LLAMA_ARGS") else {
        return;
    };
    let flag = |name: &str| {
        args.lines()
            .skip_while(|arg| *arg != name)
            .nth(1)
            .map(str::to_string)
    };
    let number = |name: &str| flag(name).and_then(|n| n.parse::<u64>().ok());
    let port = number("--port").expect("--port <n>");
    let model = flag("--model").expect("--model <path>");
    let info = crate::gguf::read_info(std::path::Path::new(&model))
        .unwrap_or_else(|e| panic!("unreadable --model {model}: {e}"));
    // Mirror llama.cpp's `llama_get_list_splits` / `llama_split_prefix`: split
    // GGUF sets must be named `<prefix>-NNNNN-of-MMMMM.gguf` (lowercase) and
    // every sibling shard must sit beside the first shard with that exact name.
    if let Some(split_count) = info.metadata.get("split.count").and_then(|v| v.as_u64()) {
        if split_count > 1 {
            let split_no = info
                .metadata
                .get("split.no")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let postfix = format!("-{:05}-of-{:05}.gguf", split_no + 1, split_count);
            let prefix = model
                .strip_suffix(&postfix)
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| panic!("invalid split file name: {model}"));
            for idx in 0..split_count {
                let shard = format!("{prefix}-{:05}-of-{:05}.gguf", idx + 1, split_count);
                let shard_info = crate::gguf::read_info(std::path::Path::new(&shard))
                    .unwrap_or_else(|e| panic!("failed to load GGUF split from {shard}: {e}"));
                assert_eq!(
                    shard_info.metadata.get("split.no").and_then(|v| v.as_u64()),
                    Some(idx),
                    "unexpected split.no in {shard}"
                );
            }
        }
    }
    let trained = info
        .context_length()
        .expect("a --model with a trained context");
    // llama-server's `n_ctx_slot`: `--ctx-size` (none or 0 is the trained
    // context) rounded up to 256, over `--parallel` slots rounded up again,
    // or all of it for the unified slots it picks without one; never past
    // the trained context.
    let pad = |n: u64| n.div_ceil(256) * 256;
    let n_ctx = pad(number("--ctx-size").filter(|n| *n > 0).unwrap_or(trained));
    let slot = number("--parallel")
        .map_or(n_ctx, |slots| pad(n_ctx / slots))
        .min(trained);
    let models = serde_json::json!({
        "data": [{ "meta": { "n_ctx": slot, "n_ctx_train": trained } }],
    })
    .to_string();
    let listener = std::net::TcpListener::bind(("127.0.0.1", port as u16)).unwrap();
    for stream in listener.incoming().flatten() {
        let mut stream = stream;
        let mut request = [0u8; 1024];
        let read = stream.read(&mut request).unwrap_or(0);
        let body = if request[..read].starts_with(b"GET /v1/models ") {
            models.as_str()
        } else {
            "{}"
        };
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
    }
}

#[cfg(unix)]
const FAKE_LLAMA_VERSION: &str = "version: 1 (fake)";

/// A `llama-server` the daemon can really spawn: a script that logs its
/// arguments, then becomes [`fake_llama_server_child`]. It knows no
/// `--spec-type`, and exits on it as on any unknown flag.
#[cfg(unix)]
struct FakeLlamaServer {
    dir: PathBuf,
    bin: PathBuf,
    log: PathBuf,
    /// Holds what it says to `--version`.
    version: PathBuf,
}

#[cfg(unix)]
impl FakeLlamaServer {
    /// One that does not know `--spec-type`.
    fn new(name: &str) -> Self {
        let refuse = "echo 'error: invalid argument: --spec-type' >&2; exit 1";
        Self::with_spec_type(name, refuse)
    }

    /// One that runs the shell commands `on_spec_type` if given that flag.
    fn with_spec_type(name: &str, on_spec_type: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let dir = fresh_store_dir(name);
        std::fs::create_dir_all(&dir).unwrap();
        let (bin, log) = (dir.join("llama-server"), dir.join("args.log"));
        let version = dir.join("version");
        std::fs::write(&version, FAKE_LLAMA_VERSION).unwrap();
        // libtest lists tests without the crate name.
        let test = format!(
            "{}::fake_llama_server_child",
            module_path!().split_once("::").unwrap().1
        );
        let script = format!(
            "#!/bin/sh\ncase \"$1\" in --selftest) exit 0;; --version) cat '{}'; exit 0;; esac\n\
             echo \"$*\" >> '{}'\n\
             case \"$*\" in *--spec-type*) {on_spec_type};; esac\n\
             LLMMAN_FAKE_LLAMA_ARGS=\"$(printf '%s\\n' \"$@\")\" exec '{}' --ignored --exact '{test}'\n",
            version.display(),
            log.display(),
            std::env::current_exe().unwrap().display(),
        );
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        // A fork in another test while the script was open for writing
        // leaves it "text file busy" to exec for a moment.
        for attempt in 0.. {
            match std::process::Command::new(&bin).arg("--selftest").status() {
                Ok(status) if status.success() => break,
                Err(e) if e.raw_os_error() == Some(26) && attempt < 100 => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                other => panic!("the fake llama-server will not run: {other:?}"),
            }
        }
        Self {
            dir,
            bin,
            log,
            version,
        }
    }

    /// A daemon that runs it, over a store holding `docker.io/ai/ctxmodel`.
    fn state(&self) -> AppState {
        self.state_with("ctxmodel", &[], &[], |_| {})
    }

    /// [`Self::state`] over `docker.io/ai/<name>`, with `u32s` and `strings`
    /// added to its GGUF header and `configure` applied to the daemon.
    fn state_with(
        &self,
        name: &str,
        u32s: &[(&str, u32)],
        strings: &[(&str, &str)],
        configure: impl FnOnce(&mut Inner),
    ) -> AppState {
        let store = self.dir.join("store");
        let gguf = crate::gguf::write_test_gguf_with_strings(u32s, strings);
        let bytes = std::fs::read(&gguf).unwrap();
        let _ = std::fs::remove_file(&gguf);
        store_one_model(
            &OciStore::open(&store).unwrap(),
            name,
            "application/vnd.docker.ai.gguf.v3",
            "model.gguf",
            &bytes,
        );
        let mut inner = test_inner(store);
        inner.runtime = runtime::Lazy::new(
            runtime::Runtime::Path,
            crate::llama_release::LlamaPin::Latest,
            true,
            Some(runtime::Resolved::Local {
                source: runtime::Runtime::Path,
                bin: self.bin.clone(),
            }),
        );
        configure(&mut inner);
        AppState(Arc::new(inner))
    }

    /// The `--ctx-size` of each spawn so far, in order.
    fn ctx_sizes(&self) -> Vec<String> {
        std::fs::read_to_string(&self.log)
            .unwrap_or_default()
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .skip_while(|arg| *arg != "--ctx-size")
                    .nth(1)
                    .unwrap_or("(none)")
                    .to_string()
            })
            .collect()
    }
}

#[cfg(unix)]
impl Drop for FakeLlamaServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A load that is another node's further copy neither pulls nor evicts: it
/// is refused, and what was loaded stays.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_further_copy_loads_only_into_free_room() {
    let fake = FakeLlamaServer::new("replica");
    let model = "docker.io/ai/ctxmodel";
    let headers = headers_with(&[(aggregation::HOP, "1"), ("x-llmman-replica", "1")]);
    let load = |state: AppState, model: &'static str| {
        let headers = headers.clone();
        async move {
            let opts = LoadOptions::default();
            ensure_model_for(&state, model, Some(&headers), opts, Task::Other)
                .await
                .map(|(_, target, _)| target)
        }
    };
    let state = |max_loaded_models, memory| {
        fake.state_with("ctxmodel", &[], &[], |inner| {
            inner.max_loaded_models = max_loaded_models;
            inner.memory = memory;
        })
    };
    let refused = |result: Result<Target, AppError>, why: &str| {
        let err = result.expect_err(why);
        assert_eq!(err.1, StatusCode::SERVICE_UNAVAILABLE, "{why}: {:#}", err.0);
    };

    let full = state(1, 8 << 30);
    let idle = running_model_fixture(None, Duration::ZERO, 0);
    full.0
        .manager
        .lock()
        .await
        .running
        .insert("idle".into(), idle);
    refused(load(full.clone(), model).await, "it would evict");
    assert!(full.0.manager.lock().await.running.contains_key("idle"));
    refused(
        load(state(0, 8 << 30), "docker.io/ai/absent").await,
        "it would pull",
    );
    refused(load(state(0, 1), model).await, "it does not fit");
    assert_eq!(
        fake.ctx_sizes(),
        Vec::<String>::new(),
        "nothing was started"
    );

    let target = load(state(0, 8 << 30), model).await;
    assert!(
        matches!(target, Ok(Target::Local(_))),
        "{:?}",
        target.err().map(|e| e.0)
    );
}

/// Every copy elsewhere is full and there is room here: this node loads one,
/// and serves the next request itself.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_node_with_room_loads_its_own_copy_of_a_busy_model() {
    let fake = FakeLlamaServer::new("own-replica");
    let model = "docker.io/ai/ctxmodel:latest";
    let mut busy = node(8 << 30, &[model], &[model]);
    let load = aggregation::Load {
        in_flight: 4,
        slots: Some(4),
        context: Some(3072),
    };
    busy.load = Some(HashMap::from([(model.to_string(), load)]));
    let (origin, _) = mock_peer(busy).await;
    let state = fake.state_with("ctxmodel", &[], &[], |inner| {
        inner.peers = vec![origin];
        inner.memory = 8 << 30;
    });
    let headers = HeaderMap::new();
    let ensure = || ensure_model(&state, model, Some(&headers), None);
    let (_, target, _) = ensure().await.unwrap();
    assert!(matches!(target, Target::Peer(_)), "{target:?}");
    let loaded = async {
        while !state.0.manager.lock().await.running.contains_key(model) {
            sleep(Duration::from_millis(10)).await;
        }
    };
    let limit = Duration::from_secs(60);
    let loaded = tokio::time::timeout(limit, loaded).await;
    loaded.expect("a copy is loaded here");
    let (_, target, _) = ensure().await.unwrap();
    assert!(matches!(target, Target::Local(_)), "{target:?}");
    assert_eq!(fake.ctx_sizes(), ["3072"], "the busy copy's window");
}

/// Loads a model that has a profile with `settings`; returns the arguments of
/// each start of the engine.
#[cfg(unix)]
async fn starts_with_profile(
    fake: &FakeLlamaServer,
    state: AppState,
    settings: crate::tune::Settings,
) -> Vec<String> {
    use crate::tune::{tests::profile, Engine, Hardware, Stored};
    let model = "docker.io/ai/ctxmodel";
    let mut profile = profile(Engine::LlamaServer, settings);
    let store = OciStore::open(&state.0.store_path).unwrap();
    profile.key.model = store.find(model).unwrap().digest;
    profile.key.version = FAKE_LLAMA_VERSION.into();
    profile.key.hardware = Hardware::detect().clone();
    let stored = Stored {
        model: model.into(),
        profile,
        pulled_from: None,
    };
    state.0.profiles.save(&stored).unwrap();

    let opts = LoadOptions::default();
    let (_, target, _) = ensure_model_for(&state, model, None, opts, Task::Other)
        .await
        .unwrap_or_else(|e| panic!("{:#}", e.0));
    assert!(matches!(target, Target::Local(_)), "{target:?}");
    let log = std::fs::read_to_string(&fake.log).unwrap();
    log.lines().map(String::from).collect()
}

#[cfg(unix)]
fn draft_settings(reference: &str, digest: String) -> crate::tune::Settings {
    crate::tune::Settings {
        batch: Some(4096),
        speculative: Some(crate::tune::Speculative::Draft {
            reference: reference.into(),
            digest,
            tokens: 6,
        }),
        ..Default::default()
    }
}

/// An engine that does not know a setting of the profile is started again on
/// its defaults.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_profile_the_engine_refuses_falls_back_to_its_defaults() {
    let fake = FakeLlamaServer::new("refused-profile");
    let settings = crate::tune::Settings {
        speculative: Some(crate::tune::Speculative::Mtp { tokens: 2 }),
        ..Default::default()
    };
    let starts = starts_with_profile(&fake, fake.state(), settings).await;
    let with_profile: Vec<_> = starts.iter().map(|a| a.contains("--spec-")).collect();
    assert_eq!(with_profile, [true, false], "{starts:?}");
}

/// A build that does not say which it is may not be the one measured.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_profile_is_left_out_when_the_engine_names_no_version() {
    let settings = || crate::tune::Settings {
        batch: Some(4096),
        ..Default::default()
    };
    for (version, applied) in [(FAKE_LLAMA_VERSION, true), ("usage: llama-server", false)] {
        let fake = FakeLlamaServer::new("no-version");
        std::fs::write(&fake.version, version).unwrap();
        let starts = starts_with_profile(&fake, fake.state(), settings()).await;
        assert_eq!(starts.len(), 1, "{starts:?}");
        assert_eq!(
            starts[0].contains("--batch-size 4096"),
            applied,
            "{starts:?}"
        );
    }
}

/// None of the profile is used: the rest was measured with the draft.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_profile_is_left_out_when_its_draft_model_is_not_here() {
    let fake = FakeLlamaServer::new("no-draft");
    let settings = draft_settings("docker.io/ai/draft", crate::tune::tests::digest('b'));
    let starts = starts_with_profile(&fake, fake.state(), settings).await;
    assert_eq!(starts.len(), 1, "{starts:?}");
    for flag in ["--batch-size 4096", "--spec-", "--model-draft"] {
        assert!(!starts[0].contains(flag), "{starts:?}");
    }
}

/// The engine gets the draft model without a kind, and decides itself.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_draft_model_of_unknown_kind_is_loaded_without_naming_one() {
    let fake = FakeLlamaServer::new("new-draft");
    let state = fake.state();
    let store = OciStore::open(&state.0.store_path).unwrap();
    let bytes = crate::gguf::test_gguf_bytes_raw(
        &[],
        &[("general.architecture", "something-new")],
        &[],
        &["blk.0.attn_q.weight"],
    );
    store_one_model(
        &store,
        "draft",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    );
    let draft = "docker.io/ai/draft";
    let settings = draft_settings(draft, store.find(draft).unwrap().digest);
    let starts = starts_with_profile(&fake, state, settings).await;
    assert_eq!(starts.len(), 1, "{starts:?}");
    for flag in ["--batch-size 4096", "--spec-draft-n-max 6", "--model-draft"] {
        assert!(starts[0].contains(flag), "{starts:?}");
    }
    assert!(!starts[0].contains("--spec-type"), "{starts:?}");
}

/// Stores a model with a draft model beside it, and returns its name.
#[cfg(unix)]
fn store_with_draft(fake: &FakeLlamaServer, state: &AppState) -> &'static str {
    let context = fake.dir.join("context");
    std::fs::create_dir(&context).unwrap();
    for (file, arch) in [("m.gguf", "llama"), ("dflash-m.gguf", "dflash")] {
        let arch = [("general.architecture", arch)];
        let keys = [("llama.context_length", 4096), ("dflash.block_size", 16)];
        let gguf = crate::gguf::test_gguf_bytes_raw(&keys, &arch, &[], &["blk.0.weight"]);
        std::fs::write(context.join(file), gguf).unwrap();
    }
    let model = "example.invalid/with-draft:v1";
    OciStore::open(&state.0.store_path)
        .unwrap()
        .build(&context, model, &Default::default(), true)
        .unwrap();
    model
}

/// Not a test: one load of a model with a bundled draft, in the environment
/// the test below gives this process. Prints llama-server's arguments.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "entered by the test below, not a test of its own"]
async fn load_with_a_bundled_draft_child() {
    let fake = FakeLlamaServer::with_spec_type("user-draft-flags", ":");
    let state = fake.state();
    let model = store_with_draft(&fake, &state);
    let opts = LoadOptions::default();
    let loaded = ensure_model_for(&state, model, None, opts, Task::Other).await;
    assert!(loaded.is_ok());
    let log = std::fs::read_to_string(&fake.log).unwrap();
    println!("\nstarted with {log}");
}

/// The user's own draft length goes with the bundled draft model; their own
/// kind of speculation replaces it, and the log says so.
#[cfg(unix)]
#[test]
fn a_users_draft_length_keeps_the_bundled_draft_and_a_kind_does_not() {
    const ARGS: &str = "LLMMAN_LLAMA_ARGS";
    let length = "LLAMA_ARG_SPEC_DRAFT_N_MAX";
    let child = format!(
        "{}::load_with_a_bundled_draft_child",
        module_path!().split_once("::").unwrap().1
    );
    for (var, value, lengths, left_out_by) in [
        (ARGS, "--spec-draft-n-max 6", 1, None),
        (ARGS, "--draft-max 6", 0, None),
        // llama-server reads it itself; a flag would override it.
        (length, "6", 0, None),
        (ARGS, "--spec-type none", 0, Some("--spec-type")),
        (
            "LLAMA_ARG_SPEC_TYPE",
            "none",
            0,
            Some("LLAMA_ARG_SPEC_TYPE"),
        ),
        (
            "LLMMAN_BUNDLED_DRAFT",
            "off",
            0,
            Some("LLMMAN_BUNDLED_DRAFT=off"),
        ),
    ] {
        let mut run = std::process::Command::new(std::env::current_exe().unwrap());
        for (name, _) in std::env::vars_os() {
            let set = name.to_string_lossy();
            if set.starts_with("LLAMA_ARG_") || set.starts_with("LLMMAN_") {
                run.env_remove(&name);
            }
        }
        let out = run
            .args(["--ignored", "--exact", &child, "--nocapture"])
            .env(var, value)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let what = format!("{var}={value}\n{stdout}\n{stderr}");
        assert!(out.status.success(), "{what}");
        let starts: Vec<_> = stdout
            .lines()
            .filter_map(|l| l.strip_prefix("started with "))
            .collect();
        let [args] = starts[..] else { panic!("{what}") };
        let count = |flag| args.split_whitespace().filter(|a| *a == flag).count();
        let bundled = usize::from(left_out_by.is_none());
        assert_eq!(count("--model-draft"), bundled, "{what}");
        assert_eq!(
            args.matches("--spec-type draft-dflash").count(),
            bundled,
            "{what}"
        );
        assert_eq!(count("--spec-draft-n-max"), lengths, "{what}");
        let said: Vec<_> = stderr
            .lines()
            .filter_map(|l| l.split_once(" is left out because of "))
            .map(|(_, flag)| flag)
            .collect();
        assert_eq!(said, Vec::from_iter(left_out_by), "{what}");
    }
}

/// A model with a draft model beside it is loaded a second time, without the
/// draft, unless the engine's error is about the model itself.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_load_that_fails_with_the_bundled_draft_is_tried_once_without_it() {
    if !tuned::uses_bundled_draft(crate::tune::Engine::LlamaServer) {
        return;
    }
    let line = |level, text| format!("echo '0.01.000.000 {level} {text}' >&2");
    let model_failed = line("E", "srv    load_model: failed to load model, m.gguf");
    let model_failed = model_failed.replace("m.gguf", "'\\''m.gguf'\\''");
    let no_room = "common_params_fit_impl: cannot meet free memory target of 1024 MiB, \
                   need to reduce device memory by 500 MiB";
    // What the engine does with the draft, and whether each start had it.
    for (name, with_draft, starts, loads) in [
        (
            "draft-refused",
            "echo 'error: invalid argument: --spec-type' >&2; exit 1".to_string(),
            &[true, false][..],
            true,
        ),
        // It would go on to load the model with less.
        ("draft-no-room", line("I", no_room), &[true, false], true),
        ("draft-fits", ":".to_string(), &[true], true),
        (
            "draft-model-broken",
            format!("{model_failed}; exit 1"),
            &[true],
            false,
        ),
        (
            "draft-oom",
            format!("{}; {model_failed}; exit 1", line("E", "out of memory")),
            &[true, false],
            true,
        ),
    ] {
        let fake = FakeLlamaServer::with_spec_type(name, &with_draft);
        let state = fake.state();
        let model = store_with_draft(&fake, &state);

        let opts = LoadOptions::default();
        let loaded = ensure_model_for(&state, model, None, opts, Task::Other).await;
        let log = std::fs::read_to_string(&fake.log).unwrap();
        let had_draft: Vec<_> = log.lines().map(|l| l.contains("--spec-type")).collect();
        assert_eq!(had_draft, starts, "{name}: {log}");
        assert_eq!(loaded.is_ok(), loads, "{name}");
    }
}

/// A model with a sliding window is loaded with all of it in memory. What does
/// not fit goes one by one: that first, then the bundled draft.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_load_short_of_memory_drops_the_full_window_before_the_draft() {
    if !tuned::uses_bundled_draft(crate::tune::Engine::LlamaServer) {
        return;
    }
    let no_room = "echo '0.01.000.000 I common_params_fit_impl: cannot meet free memory \
                   target of 1024 MiB, need to reduce device memory by 500 MiB' >&2";
    let window_too_big = format!("case \"$*\" in *--swa-full*) {no_room};; esac");
    // For each start, whether it had the full window and the draft.
    let all = [(true, true), (false, true), (false, false)];
    for (name, with_draft, starts) in [
        ("window-fits", ":", &all[..1]),
        ("window-no-room", &window_too_big, &all[..2]),
        ("window-draft-no-room", no_room, &all[..]),
    ] {
        let fake = FakeLlamaServer::with_spec_type(name, with_draft);
        let state = fake.state();
        let context = fake.dir.join("context");
        std::fs::create_dir(&context).unwrap();
        for (file, arch) in [("m.gguf", "llama"), ("dflash-m.gguf", "dflash")] {
            let arch = [("general.architecture", arch)];
            let keys = [
                ("llama.context_length", 4096),
                ("llama.attention.sliding_window", 512),
            ];
            let gguf = crate::gguf::test_gguf_bytes_raw(&keys, &arch, &[], &["blk.0.weight"]);
            std::fs::write(context.join(file), gguf).unwrap();
        }
        let model = "example.invalid/with-window:v1";
        OciStore::open(&state.0.store_path)
            .unwrap()
            .build(&context, model, &Default::default(), true)
            .unwrap();

        let opts = LoadOptions::default();
        let loaded = ensure_model_for(&state, model, None, opts, Task::Other).await;
        let log = std::fs::read_to_string(&fake.log).unwrap();
        let had = |line: &str, flag: &str| line.split(' ').any(|arg| arg == flag);
        let seen: Vec<_> = log
            .lines()
            .map(|l| (had(l, "--swa-full"), had(l, "--spec-type")))
            .collect();
        assert_eq!(seen, starts, "{name}: {log}");
        for line in log.lines() {
            // The slots share no prompt with both.
            let shifts = had(line, "--context-shift");
            assert_eq!(shifts, !had(line, "--swa-full"), "{name}: {line}");
        }
        assert!(loaded.is_ok(), "{name}");
    }
}

/// A reranker's header starts llama-server with `--reranking`, another
/// pooling model's with `--embeddings`, and a chat model's with neither.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_reranker_is_started_with_reranking_in_place_of_embeddings() {
    let fake = FakeLlamaServer::new("reranking");
    for (name, pooling, want) in [
        ("reranker", &[("llama.pooling_type", 4)][..], "--reranking"),
        ("embedder", &[("llama.pooling_type", 1)], "--embeddings"),
        ("chat", &[], ""),
    ] {
        let state = fake.state_with(name, pooling, &[], |_| {});
        let model = format!("docker.io/ai/{name}");
        let opts = LoadOptions::default();
        let (_, _, guard) = ensure_model_for(&state, &model, None, opts, Task::Other)
            .await
            .unwrap_or_else(|e| panic!("{name}: {:#}", e.0));
        drop(guard);
        let log = std::fs::read_to_string(&fake.log).unwrap();
        let start = log.lines().last().unwrap();
        let given: Vec<&str> = start
            .split_whitespace()
            .filter(|arg| matches!(*arg, "--reranking" | "--embeddings"))
            .collect();
        assert_eq!(given.join(" "), want, "{name}: {start}");
    }
}

/// `num_ctx` is the window a model is loaded with (cut to the trained
/// context); a different one reloads it, while none uses what is loaded.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn num_ctx_sizes_the_load_and_a_different_one_reloads_it() {
    let fake = FakeLlamaServer::new("num-ctx");
    let state = fake.state();
    let model = "docker.io/ai/ctxmodel";
    // The fixture is trained on 4096; a request for more is cut to that.
    let mut ports = Vec::new();
    for (ctx, spawns, window) in [
        (Some(2048), vec!["2048"], 2048),
        (Some(2048), vec!["2048"], 2048),
        (None, vec!["2048"], 2048),
        (Some(3072), vec!["2048", "3072"], 3072),
        (Some(1 << 20), vec!["2048", "3072", "4096"], 4096),
        (Some(4096), vec!["2048", "3072", "4096"], 4096),
        (Some(1 << 20), vec!["2048", "3072", "4096"], 4096),
    ] {
        let opts = LoadOptions {
            ctx,
            ..Default::default()
        };
        let (name, target, guard) = ensure_model_for(&state, model, None, opts, Task::Other)
            .await
            .unwrap_or_else(|e| panic!("{ctx:?}: {:#}", e.0));
        let Target::Local(port) = target else {
            panic!("{ctx:?}: not a local target");
        };
        ports.push(port);
        drop(guard);
        assert_eq!(fake.ctx_sizes(), spawns, "{ctx:?}");
        // The next request reloads only once nothing is using the model.
        for _ in 0..200 {
            if state
                .0
                .manager
                .lock()
                .await
                .running
                .values()
                .all(|m| m.in_flight == 0)
            {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        let mgr = state.0.manager.lock().await;
        assert_eq!(mgr.running.len(), 1, "{ctx:?}: the old load is gone");
        assert_eq!(mgr.running[&name].context_window, Some(window), "{ctx:?}");
    }
    // One port per load: the reuses kept theirs, the reloads took new ones.
    assert_eq!(
        ports
            .iter()
            .map(|p| ports.iter().position(|q| q == p).unwrap())
            .collect::<Vec<_>>(),
        [0, 0, 0, 3, 4, 4, 4]
    );
}

/// A split `.gguf_v2` model with arbitrary/mixed-case shard filenames is
/// linked in `split.no` order as `model-NNNNN-of-MMMMM.gguf` and loads cleanly
/// through the real `ensure_model` -> `resolve_model` -> `spawn_llama_server`
/// path.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn split_gguf_v2_model_stages_normalized_shards_and_loads_through_serve() {
    let fake = FakeLlamaServer::new("split-gguf-v2");
    let store_path = fake.dir.join("store");
    let store = OciStore::open(&store_path).unwrap();

    let shard1 = crate::gguf::test_gguf_version(crate::gguf::test_split_gguf_bytes(0, 2), 2);
    let shard2 = crate::gguf::test_gguf_version(crate::gguf::test_split_gguf_bytes(1, 2), 2);
    let mmproj = crate::gguf::test_gguf_version(crate::gguf::test_gguf_bytes_with(&[]), 2);

    // Put `split.no = 1` first both in layer order and lexicographically to
    // verify staging follows `split.no` rather than original filenames.
    let mut layers = Vec::new();
    for (filepath, bytes) in [
        ("Q8_0/aaa-part-2.GGUF_V2", shard2.as_slice()),
        ("Q8_0/zzz-1-of-2.gguf_v2", shard1.as_slice()),
        ("mmproj-F16.gguf_v2", mmproj.as_slice()),
    ] {
        let mut layer = store
            .write_blob("application/vnd.docker.ai.gguf.v3", bytes)
            .unwrap();
        layer.annotations = Some(HashMap::from([(
            "org.cncf.model.filepath".to_string(),
            filepath.to_string(),
        )]));
        layers.push(layer);
    }
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config,
        layers,
        annotations: None,
    };
    let mdesc = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    store.tag(mdesc, "docker.io/ai/splitv2:latest").unwrap();

    let mut inner = test_inner(store_path);
    inner.runtime = runtime::Lazy::new(
        runtime::Runtime::Path,
        crate::llama_release::LlamaPin::Latest,
        true,
        Some(runtime::Resolved::Local {
            source: runtime::Runtime::Path,
            bin: fake.bin.clone(),
        }),
    );
    let state = AppState(Arc::new(inner));

    let (_name, target, guard) = ensure_model_for(
        &state,
        "docker.io/ai/splitv2",
        None,
        LoadOptions::default(),
        Task::Other,
    )
    .await
    .unwrap_or_else(|e| panic!("split .gguf_v2 failed to load: {:#}", e.0));
    assert!(matches!(target, Target::Local(_)));
    drop(guard);

    let logged = std::fs::read_to_string(&fake.log).unwrap();
    let tokens: Vec<&str> = logged.split_whitespace().collect();
    let model_arg = tokens
        .iter()
        .skip_while(|a| **a != "--model")
        .nth(1)
        .copied()
        .expect("--model argument");
    let mmproj_arg = tokens
        .iter()
        .skip_while(|a| **a != "--mmproj")
        .nth(1)
        .copied()
        .expect("--mmproj argument");
    assert!(
        model_arg.ends_with("model-00001-of-00002.gguf"),
        "expected model-00001-of-00002.gguf path, got {model_arg}"
    );
    assert!(
        std::path::Path::new(model_arg)
            .parent()
            .unwrap()
            .join("model-00002-of-00002.gguf")
            .is_file(),
        "expected model-00002-of-00002.gguf beside first shard"
    );
    assert!(
        mmproj_arg.ends_with("mmproj-F16.gguf_v2"),
        "expected mmproj path, got {mmproj_arg}"
    );
}

/// The `meta.n_ctx` an unloaded model is listed with is the one llama-server
/// reports once `ensure_model` has loaded it, so the prediction cannot drift
/// from the load (llmmanorg/llmman#755).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_unloaded_models_n_ctx_is_what_its_load_reports() {
    // Each kind of model llama-server serves, by the GGUF keys that mark it.
    type Header = (
        &'static str,
        &'static [(&'static str, u32)],
        &'static [(&'static str, &'static str)],
    );
    let kinds: [Header; 3] = [
        ("text", &[], &[]),
        ("embedding", &[("llama.pooling_type", 1)], &[]),
        ("decision", &[], &[("llama.decision.type", "clef")]),
    ];
    // (LLMMAN_CONTEXT_LENGTH, explicitly set, LLMMAN_NUM_PARALLEL,
    // LLMMAN_EMBEDDING_CONTEXT_LENGTH), for the fixture's trained context
    // of 4096.
    let configs = [
        (Some(DEFAULT_CTX_SIZE), false, None, None),
        (Some(DEFAULT_CTX_SIZE), false, Some(4), None),
        (Some(2048), true, None, None),
        (Some(65536), true, None, None),
        (Some(0), true, None, None),
        (Some(0), true, Some(2), None),
        (Some(2048), true, Some(4), None),
        (Some(DEFAULT_CTX_SIZE), false, None, Some(512)),
        (Some(DEFAULT_CTX_SIZE), false, Some(2), Some(0)),
    ];
    let cases = configs
        .into_iter()
        .flat_map(|config| kinds.map(|kind| (config, kind)))
        .enumerate();
    // The space puts one in every `--model` path the fake reads.
    let fake = FakeLlamaServer::new("ctx parity");
    // One model and daemon per case, each loaded on its own task: the load
    // path blocks, and loads of one name queue behind each other.
    let tasks: Vec<_> = cases
        .map(
            |(
                i,
                ((ctx_size, explicit, num_parallel, embedding_ctx_size), (kind, u32s, strings)),
            )| {
                let case = format!(
                    "{kind}: ctx_size {ctx_size:?} explicit {explicit} parallel {num_parallel:?} \
                     embedding {embedding_ctx_size:?}"
                );
                let name = format!("ctxparity{i}");
                let state = fake.state_with(&name, u32s, strings, |inner| {
                    inner.ctx_size = ctx_size;
                    inner.ctx_size_explicit = explicit;
                    inner.num_parallel = num_parallel;
                    inner.embedding_ctx_size = embedding_ctx_size;
                });
                tokio::spawn(async move {
                    let base = serve_router(state.clone()).await;
                    let n_ctx = |v: &serde_json::Value| {
                        let row = listed(v, &name);
                        (row["status"]["value"].clone(), row["meta"]["n_ctx"].clone())
                    };
                    let (_, v) = get_json(&base, "/v1/models").await;
                    let (status, predicted) = n_ctx(&v);
                    assert_eq!(status, "unloaded", "{case}");
                    assert!(predicted.is_u64(), "{case}: {predicted}");

                    let model = format!("docker.io/ai/{name}");
                    // Another bind can take the port `ensure_model` picked
                    // before llama-server binds it, likelier with every case
                    // loading at once.
                    let mut attempts = 0;
                    let (_, _, guard) = loop {
                        let opts = LoadOptions::default();
                        match ensure_model_for(&state, &model, None, opts, Task::Other).await {
                            Ok(loaded) => break loaded,
                            Err(e)
                                if attempts < 3
                                    && format!("{:#}", e.0).contains("Address already in use") =>
                            {
                                attempts += 1;
                            }
                            Err(e) => panic!("{case}: {:#}", e.0),
                        }
                    };
                    let (_, v) = get_json(&base, "/v1/models").await;
                    drop(guard);
                    assert_eq!(n_ctx(&v), ("loaded".into(), predicted), "{case}");
                })
            },
        )
        .collect();
    for task in tasks {
        if let Err(e) = task.await {
            std::panic::resume_unwind(e.into_panic());
        }
    }
}

// -- consecutive same-role messages ------------------------------------------

/// A llama-server stand-in that may refuse two messages of one role in a row,
/// and records every chat request it gets.
struct RoleStandin {
    router: Router,
    seen: Arc<StdMutex<Vec<serde_json::Value>>>,
}

impl RoleStandin {
    /// Refuses such a request with a 400 saying `refusal`, as llama-server
    /// does when the model's template needs alternation (`None`: the
    /// template takes any order).
    fn new(refusal: Option<&'static str>) -> Self {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let record = seen.clone();
        let answer = move |uri: axum::http::Uri, Json(req): Json<serde_json::Value>| {
            let record = record.clone();
            async move {
                record.lock().unwrap().push(req.clone());
                let roles: Vec<&str> = req["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m["role"].as_str().unwrap_or(""))
                    .filter(|role| *role != "system")
                    .collect();
                if let Some(message) = refusal.filter(|_| roles.windows(2).any(|w| w[0] == w[1])) {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "error": {
                            "code": 400, "message": message, "type": "invalid_request_error",
                        } })),
                    )
                        .into_response();
                }
                if uri.path() == CHAT_INPUT_TOKENS_ROUTE {
                    return Json(serde_json::json!({
                        "input_tokens": 3, "object": "response.input_tokens",
                    }))
                    .into_response();
                }
                let delta = |content: &str, finish: serde_json::Value| {
                    let chunk = serde_json::json!({
                        "id": "chatcmpl-1", "object": "chat.completion.chunk",
                        "model": BACKEND_MODEL_PATH,
                        "choices": [{ "index": 0, "delta": { "content": content },
                                      "finish_reason": finish }],
                    });
                    format!("data: {chunk}\n\n")
                };
                if req["stream"] == true {
                    let body = format!(
                        "{}{}data: [DONE]\n\n",
                        delta("Hel", serde_json::Value::Null),
                        delta("lo", "stop".into())
                    );
                    return ([("content-type", "text/event-stream")], body).into_response();
                }
                Json(serde_json::json!({
                    "id": "chatcmpl-1", "object": "chat.completion",
                    "model": BACKEND_MODEL_PATH,
                    "choices": [{ "index": 0, "finish_reason": "stop",
                                  "message": { "role": "assistant", "content": "Hello" } }],
                    "usage": { "prompt_tokens": 3, "completion_tokens": 1 },
                }))
                .into_response()
            }
        };
        let router = Router::new()
            .route("/v1/chat/completions", post(answer.clone()))
            .route(CHAT_INPUT_TOKENS_ROUTE, post(answer));
        Self { router, seen }
    }

    /// The `[role, content]` pairs of each request received, in order.
    fn requests(&self) -> Vec<Vec<(String, String)>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|req| {
                req["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| {
                        (
                            m["role"].as_str().unwrap().to_string(),
                            m["content"].as_str().unwrap_or_default().to_string(),
                        )
                    })
                    .collect()
            })
            .collect()
    }
}

/// A `low` `reasoning_effort` gets a thinking budget only on a model with
/// `effort_budget` set, and other models get the request unchanged.
#[tokio::test(flavor = "multi_thread")]
async fn low_effort_gets_a_thinking_budget_only_on_a_model_flagged_for_one() {
    let standin = RoleStandin::new(None);
    let (base, state) = serve_over_state("qwen3:0.6b", standin.router.clone(), false).await;
    let send = || {
        post_with(
            &base,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen3:0.6b",
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 120,
                "reasoning_effort": "low",
            }),
            serde_json::json!({}),
        )
    };
    let last = || standin.seen.lock().unwrap().last().unwrap().clone();

    send().await;
    let sent = last();
    assert!(sent.get("reasoning_budget_tokens").is_none(), "{sent}");
    assert!(sent.get("reasoning_budget_message").is_none(), "{sent}");

    change_loaded(&state, "qwen3:0.6b", |m| m.effort_budget = true).await;
    send().await;
    let sent = last();
    assert_eq!(sent["reasoning_budget_tokens"], 30, "{sent}");
    assert_eq!(
        sent["reasoning_budget_message"],
        "Okay, I have to answer now."
    );
    assert_eq!(
        sent["chat_template_kwargs"],
        serde_json::json!({ "enable_thinking": true, "reasoning_effort": "low" })
    );

    // Set at load when LLMMAN_LLAMA_ARGS has --reasoning-budget-message.
    change_loaded(&state, "qwen3:0.6b", |m| m.effort_budget_message = false).await;
    send().await;
    let sent = last();
    assert_eq!(sent["reasoning_budget_tokens"], 30, "{sent}");
    assert!(sent.get("reasoning_budget_message").is_none(), "{sent}");
}

async fn change_loaded(state: &AppState, model: &str, change: impl FnOnce(&mut RunningModel)) {
    let key = running_key(state, model);
    change(state.0.manager.lock().await.running.get_mut(&key).unwrap());
}

/// `/api/chat` and `/api/generate` give a `think` level the budget
/// `/v1/chat/completions` gives `reasoning_effort`, sized from
/// `num_predict`; `think: true` names no level.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_think_levels_get_a_thinking_budget_only_on_a_model_flagged_for_one() {
    for (route, input) in [("/api/chat", "messages"), ("/api/generate", "prompt")] {
        let standin = RoleStandin::new(None);
        let (base, state) = serve_over_state("qwen3:0.6b", standin.router.clone(), false).await;
        let send = |think: serde_json::Value| {
            let mut body = serde_json::json!({
                "model": "qwen3:0.6b",
                "stream": false,
                "think": think,
                "options": { "num_predict": 120 },
            });
            body[input] = if input == "messages" {
                serde_json::json!([{ "role": "user", "content": "hi" }])
            } else {
                serde_json::json!("hi")
            };
            post_with(&base, route, body, serde_json::json!({}))
        };
        let last = || standin.seen.lock().unwrap().last().unwrap().clone();

        send(serde_json::json!("low")).await;
        let sent = last();
        assert!(
            sent.get("reasoning_budget_tokens").is_none(),
            "{route}: {sent}"
        );

        change_loaded(&state, "qwen3:0.6b", |m| m.effort_budget = true).await;
        send(serde_json::json!("low")).await;
        let sent = last();
        assert_eq!(sent["reasoning_budget_tokens"], 30, "{route}: {sent}");
        assert_eq!(sent["reasoning_budget_message"], EFFORT_BUDGET_MESSAGE);
        assert_eq!(
            sent["chat_template_kwargs"],
            serde_json::json!({ "enable_thinking": true, "reasoning_effort": "low" })
        );

        send(serde_json::json!("minimal")).await;
        assert_eq!(last()["reasoning_budget_tokens"], 15, "{route}");

        send(serde_json::json!(true)).await;
        let sent = last();
        assert!(
            sent.get("reasoning_budget_tokens").is_none(),
            "{route}: {sent}"
        );

        // Set at load when LLMMAN_LLAMA_ARGS has --reasoning-budget-message.
        change_loaded(&state, "qwen3:0.6b", |m| m.effort_budget_message = false).await;
        send(serde_json::json!("low")).await;
        let sent = last();
        assert_eq!(sent["reasoning_budget_tokens"], 30, "{route}: {sent}");
        assert!(
            sent.get("reasoning_budget_message").is_none(),
            "{route}: {sent}"
        );
    }
}

/// `think` is resolved against the model's `thinking`: a level it does not
/// take becomes its default; one it takes, and a switch, go through.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_think_a_level_the_model_does_not_take_gets_its_default() {
    for (route, input) in [("/api/chat", "messages"), ("/api/generate", "prompt")] {
        let standin = RoleStandin::new(None);
        let (base, state) = serve_over_state("qwen3:0.6b", standin.router.clone(), false).await;
        change_loaded(&state, "qwen3:0.6b", |m| {
            m.thinking = Some(crate::chat_template::Thinking {
                values: vec![false.into(), "low".into(), "medium".into(), "xhigh".into()],
                default: "medium".into(),
            });
        })
        .await;
        let body = |think: serde_json::Value| {
            let mut body = serde_json::json!({ "model": "qwen3:0.6b", "stream": false });
            body["think"] = think;
            body[input] = if input == "messages" {
                serde_json::json!([{ "role": "user", "content": "hi" }])
            } else {
                serde_json::json!("hi")
            };
            body
        };
        let kwargs = |think: serde_json::Value| {
            let (base, standin, body) = (&base, &standin, body(think));
            async move {
                post_with(base, route, body, serde_json::json!({})).await;
                let sent = standin.seen.lock().unwrap().last().unwrap().clone();
                sent["chat_template_kwargs"].clone()
            }
        };
        let on =
            |level: &str| serde_json::json!({ "enable_thinking": true, "reasoning_effort": level });

        assert_eq!(
            kwargs(serde_json::json!("xhigh")).await,
            on("xhigh"),
            "{route}"
        );
        assert_eq!(
            kwargs(serde_json::json!("high")).await,
            on("medium"),
            "{route}"
        );
        assert_eq!(kwargs(serde_json::json!("low")).await, on("low"), "{route}");
        assert_eq!(
            kwargs(serde_json::json!(false)).await,
            serde_json::json!({ "enable_thinking": false }),
            "{route}"
        );

        // Neither a boolean nor a string: refused before anything runs.
        for think in [serde_json::json!(3), serde_json::json!({ "level": "low" })] {
            let resp = stand_in_client()
                .post(format!("{base}{route}"))
                .json(&body(think))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
            assert!(resp
                .text()
                .await
                .unwrap()
                .contains("think must be a boolean or string"));
        }
    }
}

/// A `format` llmman would drop is refused before anything runs; an empty one
/// is the same as none.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_format_neither_json_nor_a_schema_is_a_400() {
    let standin = RoleStandin::new(None);
    let base = serve_over("qwen3:0.6b", standin.router.clone()).await;
    for route in ["/api/chat", "/api/generate"] {
        let status = |format: serde_json::Value| {
            let mut body = serde_json::json!({
                "model": "qwen3:0.6b", "stream": false, "format": format
            });
            if route == "/api/chat" {
                body["messages"] = serde_json::json!([{ "role": "user", "content": "hi" }]);
            } else {
                body["prompt"] = serde_json::json!("hi");
            }
            let request = stand_in_client().post(format!("{base}{route}")).json(&body);
            async move {
                let resp = request.send().await.unwrap();
                (resp.status(), resp.text().await.unwrap())
            }
        };

        let before = standin.requests().len();
        for bad in [serde_json::json!("JSON"), serde_json::json!(true)] {
            let (code, text) = status(bad).await;
            assert_eq!(code, StatusCode::BAD_REQUEST, "{route}: {text}");
            assert!(text.contains("format must be"), "{route}: {text}");
        }
        assert_eq!(standin.requests().len(), before, "{route}");

        for ok in [serde_json::json!(""), serde_json::json!("json")] {
            let (code, text) = status(ok).await;
            assert_eq!(code, StatusCode::OK, "{route}: {text}");
        }
    }
}

/// An option llmman reads but cannot use, such as a number sent as text, is
/// refused with a 400 that names it, on both Ollama routes.
#[tokio::test(flavor = "multi_thread")]
async fn ollama_option_with_the_wrong_type_is_a_400() {
    let standin = RoleStandin::new(None);
    let base = serve_over("qwen3:0.6b", standin.router.clone()).await;
    for route in ["/api/chat", "/api/generate"] {
        let status = |options: serde_json::Value| {
            let mut body = serde_json::json!({
                "model": "qwen3:0.6b", "stream": false, "options": options
            });
            if route == "/api/chat" {
                body["messages"] = serde_json::json!([{ "role": "user", "content": "hi" }]);
            } else {
                body["prompt"] = serde_json::json!("hi");
            }
            let request = stand_in_client().post(format!("{base}{route}")).json(&body);
            async move {
                let resp = request.send().await.unwrap();
                (resp.status(), resp.text().await.unwrap())
            }
        };

        let before = standin.requests().len();
        for bad in [
            serde_json::json!({"temperature": "0.2"}),
            serde_json::json!({"stop": [1]}),
        ] {
            let (code, text) = status(bad).await;
            assert_eq!(code, StatusCode::BAD_REQUEST, "{route}: {text}");
            assert!(text.contains("must be a"), "{route}: {text}");
        }
        assert_eq!(standin.requests().len(), before, "{route}");

        for ok in [
            serde_json::json!({"temperature": 0.2, "num_predict": -1, "seed": -1}),
            serde_json::json!({"temperature": null, "stop": ["a"]}),
            serde_json::json!({"num_predict": -1.9, "seed": -1.9}),
        ] {
            let (code, text) = status(ok).await;
            assert_eq!(code, StatusCode::OK, "{route}: {text}");
        }

        let (code, text) =
            status(serde_json::json!({"num_predict": 10.5, "top_k": 2.9, "seed": 42.7})).await;
        assert_eq!(code, StatusCode::OK, "{route}: {text}");
        let sent = standin.seen.lock().unwrap().last().cloned().unwrap();
        assert!(
            sent["max_tokens"] == 10 || sent["max_completion_tokens"] == 10,
            "{route}: {sent}"
        );
        assert_eq!(sent["top_k"], 2, "{route}: {sent}");
        assert_eq!(sent["seed"], 42, "{route}: {sent}");
    }
}

const ALTERNATION_REFUSAL: &str = "Unable to generate parser for this template. Automatic parser \
     generation failed: Conversation roles must alternate user/assistant/user/assistant/...";

fn turns(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(role, content)| (role.to_string(), content.to_string()))
        .collect()
}

/// A template that needs alternating roles gets a client's adjacent turns
/// merged, on every surface, instead of a 400.
#[tokio::test(flavor = "multi_thread")]
async fn a_template_that_needs_alternation_is_sent_merged_turns() {
    let standin = RoleStandin::new(Some(ALTERNATION_REFUSAL));
    let base = serve_over("gemma3:1b", standin.router.clone()).await;
    // The request the stand-in saw last: the retry, after its refusal.
    let last = |standin: &RoleStandin| standin.requests().pop().unwrap();

    // /v1/chat/completions: refused once, then the merged request.
    let reply: serde_json::Value = post_with(
        &base,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "gemma3:1b",
            "messages": [
                { "role": "system", "content": "be terse" },
                { "role": "user", "content": "one" },
                { "role": "user", "content": "two" },
            ],
        }),
        serde_json::json!({}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "Hello");
    assert_eq!(
        standin.requests(),
        [
            turns(&[("system", "be terse"), ("user", "one"), ("user", "two")]),
            turns(&[("system", "be terse"), ("user", "one\n\ntwo")]),
        ]
    );

    // The same, streamed.
    let text = post_with(
        &base,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "gemma3:1b",
            "messages": [
                { "role": "user", "content": "a" },
                { "role": "assistant", "content": "b" },
                { "role": "user", "content": "c" },
                { "role": "user", "content": "d" },
            ],
        }),
        serde_json::json!({ "stream": true }),
    )
    .await
    .text()
    .await
    .unwrap();
    assert!(
        text.contains("Hel") && text.ends_with("data: [DONE]\n\n"),
        "{text}"
    );
    assert_eq!(
        last(&standin),
        turns(&[("user", "a"), ("assistant", "b"), ("user", "c\n\nd")])
    );

    // /api/chat goes out as a typed request.
    let reply: serde_json::Value = post_with(
        &base,
        "/api/chat",
        serde_json::json!({
            "model": "gemma3:1b",
            "messages": [
                { "role": "user", "content": "x" },
                { "role": "user", "content": "y" },
            ],
        }),
        serde_json::json!({ "stream": false }),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply["message"]["content"], "Hello");
    assert_eq!(reply["done"], true);
    assert_eq!(last(&standin), turns(&[("user", "x\n\ny")]));

    // So does /v1/messages, where two user turns in a row are legal.
    let reply: serde_json::Value = post_with(
        &base,
        "/v1/messages",
        serde_json::json!({
            "model": "gemma3:1b",
            "max_tokens": 8,
            "messages": [
                { "role": "user", "content": "p" },
                { "role": "user", "content": "q" },
            ],
        }),
        serde_json::json!({}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply["content"][0]["text"], "Hello");
    assert_eq!(last(&standin), turns(&[("user", "p\n\nq")]));

    // A Responses token count is retried with merged turns too.
    let reply: serde_json::Value = post_with(
        &base,
        "/v1/responses/input_tokens",
        serde_json::json!({
            "model": "gemma3:1b",
            "input": [
                { "type": "message", "role": "user", "content": "r" },
                { "type": "message", "role": "user", "content": "s" },
            ],
        }),
        serde_json::json!({}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply["input_tokens"], 3);
    assert_eq!(last(&standin), turns(&[("user", "r\n\ns")]));

    // And a Messages token count, which llama-server's own route answers.
    let reply: serde_json::Value = post_with(
        &base,
        "/v1/messages/count_tokens",
        serde_json::json!({
            "model": "gemma3:1b",
            "messages": [
                { "role": "user", "content": "t" },
                { "role": "user", "content": "u" },
            ],
        }),
        serde_json::json!({}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply, serde_json::json!({ "input_tokens": 3 }));
    assert_eq!(last(&standin), turns(&[("user", "t\n\nu")]));
    let sent = standin.seen.lock().unwrap().last().unwrap().clone();
    assert_ne!(sent["max_tokens"], 1, "asked for a token: {sent}");
}

/// Merging follows a refusal: a lenient template gets the turns as written,
/// once, and any other 400 reaches the client untouched.
#[tokio::test(flavor = "multi_thread")]
async fn turns_are_merged_only_for_a_template_that_refused_them() {
    let two_user_turns = serde_json::json!({
        "model": "qwen3.5:0.8b",
        "messages": [
            { "role": "user", "content": "one" },
            { "role": "user", "content": "two" },
        ],
    });

    let lenient = RoleStandin::new(None);
    let base = serve_over("qwen3.5:0.8b", lenient.router.clone()).await;
    post_with(
        &base,
        "/v1/chat/completions",
        two_user_turns.clone(),
        serde_json::json!({}),
    )
    .await;
    post_with(
        &base,
        "/api/chat",
        two_user_turns.clone(),
        serde_json::json!({ "stream": false }),
    )
    .await;
    assert_eq!(
        lenient.requests(),
        [
            turns(&[("user", "one"), ("user", "two")]),
            turns(&[("user", "one"), ("user", "two")]),
        ]
    );

    let other = RoleStandin::new(Some("the request exceeds the available context size"));
    let base = serve_over("qwen3.5:0.8b", other.router.clone()).await;
    for route in ["/v1/chat/completions", "/api/chat"] {
        let resp = Client::new()
            .post(format!("{base}{route}"))
            .json(&two_user_turns)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
        let text = resp.text().await.unwrap();
        assert!(
            text.contains("exceeds the available context size"),
            "{route}: {text}"
        );
    }
    assert_eq!(
        other.requests().len(),
        2,
        "no second attempt for another 400"
    );

    // Nothing to merge: a refusal for another reason is the client's.
    let refusing = RoleStandin::new(Some(ALTERNATION_REFUSAL));
    let base = serve_over("gemma3:1b", refusing.router.clone()).await;
    let with_tool_calls = serde_json::json!({
        "model": "gemma3:1b",
        "messages": [
            { "role": "assistant", "content": null,
              "tool_calls": [{ "id": "c", "type": "function",
                               "function": { "name": "f", "arguments": "{}" } }] },
            { "role": "assistant", "content": "again" },
        ],
    });
    let resp = Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&with_tool_calls)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(resp.text().await.unwrap().contains("must alternate"));
    assert_eq!(refusing.requests().len(), 1);
}

/// llama-server ignores `dimensions`; the vectors are cut on the way back.
#[tokio::test(flavor = "multi_thread")]
async fn openai_embeddings_honour_dimensions() {
    let base = serve_over("embeddinggemma", llama_server_standin()).await;
    let ask = |extra: serde_json::Value| {
        let body = serde_json::json!({ "model": "embeddinggemma", "input": "hello" });
        let base = base.clone();
        async move {
            let resp = post_with(&base, "/v1/embeddings", body, extra).await;
            resp.json::<serde_json::Value>().await.unwrap()
        }
    };

    let cut = ask(serde_json::json!({ "dimensions": 2 })).await;
    assert_eq!(cut["data"][0]["embedding"], serde_json::json!([0.6, 0.8]));
    assert_eq!(cut["usage"]["prompt_tokens"], 2);
    assert_eq!(cut["data"][0]["index"], 0);

    // Not asked for, or not fewer values than it has: as llama-server sent it.
    for extra in [
        serde_json::json!({}),
        serde_json::json!({ "dimensions": 3 }),
        serde_json::json!({ "dimensions": 768 }),
        serde_json::json!({ "dimensions": 0 }),
    ] {
        let whole = ask(extra.clone()).await;
        let want = serde_json::json!([3.0, 4.0, 12.0]);
        assert_eq!(whole["data"][0]["embedding"], want, "{extra}");
    }

    let cut = ask(serde_json::json!({ "dimensions": 2, "encoding_format": "base64" })).await;
    let encoded = cut["data"][0]["embedding"].as_str().unwrap();
    assert_eq!(decode_f32s(encoded).unwrap(), [0.6, 0.8]);
}

async fn systemone(base: &str, body: serde_json::Value) -> reqwest::Response {
    stand_in_client()
        .post(format!("{base}/v1/systemone"))
        .json(&body)
        .send()
        .await
        .unwrap()
}

/// The request as the stand-in received it.
fn received(reply: &str) -> String {
    let reply: serde_json::Value = serde_json::from_str(reply).unwrap();
    reply["received"].as_str().unwrap().to_string()
}

/// Questions reach the backend, and answers return, in the order written.
#[tokio::test(flavor = "multi_thread")]
async fn systemone_keeps_the_order_of_questions_and_answers() {
    let (base, _) = serve_over_state("clef-flash", decision_server_standin(), true).await;
    let text = r#"{"model":"clef-flash","state":"Win a cruise","questions":{"zebra?":{"type":"noul","instructions":"zebra?"},"apple?":{"type":"noul","instructions":"apple?"}}}"#;
    let resp = stand_in_client()
        .post(format!("{base}/v1/systemone"))
        .header("content-type", "application/json")
        .body(text)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let reply = resp.text().await.unwrap();

    let got = received(&reply);
    assert!(
        got.find("zebra?").unwrap() < got.find("apple?").unwrap(),
        "{got}"
    );
    assert!(reply.find("\"zebra?\":{\"type").unwrap() < reply.find("\"apple?\":{\"type").unwrap());
    let v: serde_json::Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(v["usage"]["input_tokens"], 3);
}

/// Bare base64 `images` become data URLs; the reply names the client's model.
#[tokio::test(flavor = "multi_thread")]
async fn systemone_speaks_ollamas_images_and_names_the_clients_model() {
    let (base, _) = serve_over_state("clef-flash", decision_server_standin(), true).await;
    let resp = systemone(
        &base,
        serde_json::json!({
            "model": "clef-flash",
            "state": "Win a cruise",
            "images": ["AAAA", "data:image/jpeg;base64,BBBB"],
            "keep_alive": "30m",
            "questions": { "q": { "type": "noul", "instructions": "q" } },
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let reply = resp.text().await.unwrap();

    let v: serde_json::Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(v["model"], "clef-flash");
    assert!(!reply.contains(BACKEND_MODEL_PATH), "{reply}");
    let got: serde_json::Value = serde_json::from_str(&received(&reply)).unwrap();
    assert_eq!(
        got["images"],
        serde_json::json!(["data:image/png;base64,AAAA", "data:image/jpeg;base64,BBBB"])
    );
    assert!(got.get("keep_alive").is_none(), "{got}");
    assert_eq!(got["model"], "docker.io/ai/clef-flash:latest");
}

/// `keep_alive` sets the model's, and is not sent to llama-server.
#[tokio::test(flavor = "multi_thread")]
async fn systemone_applies_keep_alive_to_the_model() {
    let (base, state) = serve_over_state("clef-flash", decision_server_standin(), true).await;
    let kept = |state: &AppState| {
        let state = state.clone();
        async move {
            let mgr = state.0.manager.lock().await;
            mgr.running.values().next().unwrap().keep_alive
        }
    };
    for (keep_alive, want) in [
        (serde_json::json!("30m"), Some(Duration::from_secs(1800))),
        (serde_json::json!(-1), None),
        (serde_json::json!(90), Some(Duration::from_secs(90))),
    ] {
        let resp = systemone(
            &base,
            serde_json::json!({
                "model": "clef-flash", "state": "x", "keep_alive": keep_alive,
                "questions": { "q": { "type": "noul", "instructions": "q" } },
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(kept(&state).await, want, "{keep_alive}");
    }
}

/// A peer gets `keep_alive`: only it can apply it.
#[tokio::test]
async fn systemone_leaves_keep_alive_for_a_peer() {
    let (origin, seen) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let state = state_with_peers(vec![origin], 0);
    let body = serde_json::json!({
        "model": "docker.io/ai/m", "state": "x", "keep_alive": "1h",
        "questions": { "q": { "type": "noul", "instructions": "q" } },
    });
    let resp = handle_openai_systemone(
        State(state),
        HeaderMap::new(),
        Checked(Bytes::from(serde_json::to_vec(&body).unwrap())),
    )
    .await
    .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let calls = seen.lock().await;
    let (path, headers, body) = &calls[0];
    assert_eq!(path, "/v1/systemone");
    assert_eq!(headers[aggregation::HOP], "1");
    let body: serde_json::Value = serde_json::from_slice(body).unwrap();
    assert_eq!(body["keep_alive"], "1h");
    assert_eq!(body["model"], "docker.io/ai/m:latest");
}

/// Bodies past axum's 2 MiB default are accepted (base64 images).
#[tokio::test(flavor = "multi_thread")]
async fn systemone_takes_a_body_larger_than_axums_default_limit() {
    let (base, _) = serve_over_state("clef-flash", decision_server_standin(), true).await;
    let resp = systemone(
        &base,
        serde_json::json!({
            "model": "clef-flash",
            "state": "x".repeat(3 * 1024 * 1024),
            "questions": { "q": { "type": "noul", "instructions": "q" } },
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(received(&resp.text().await.unwrap()).len() > 3 * 1024 * 1024);
}

/// A text past one batch is a 400 naming the limit; other failures pass through.
#[tokio::test(flavor = "multi_thread")]
async fn systemone_explains_a_text_that_does_not_fit_one_batch() {
    let body = serde_json::json!({
        "model": "clef-flash", "state": "x",
        "questions": { "q": { "type": "noul", "instructions": "q" } },
    });
    let failing = |message: &'static str| {
        Router::new().route(
            "/v1/systemone",
            post(move || async move {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "error": { "code": 500, "message": message, "type": "server_error" }
                    })),
                )
            }),
        )
    };

    let (base, _) = serve_over_state(
        "clef-flash",
        failing(
            "input (9143 tokens) is too large to process. increase the physical batch size \
             (current batch size: 8192)",
        ),
        true,
    )
    .await;
    let resp = systemone(&base, body.clone()).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let error = resp.json::<serde_json::Value>().await.unwrap()["error"]["message"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(error.contains("longer than the 8192 tokens"), "{error}");
    assert!(error.contains("LLMMAN_CONTEXT_LENGTH"), "{error}");

    let (base, _) = serve_over_state("clef-flash", failing("something else"), true).await;
    let resp = systemone(&base, body).await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let v = resp.json::<serde_json::Value>().await.unwrap();
    assert_eq!(v["error"]["message"], "something else");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_embedding_model_is_refused_before_it_loads() {
    let dir = fresh_store_dir("embedding-cold");
    let store = OciStore::open(&dir).unwrap();
    store_one_model(
        &store,
        "embedcold",
        GGUF_V3,
        "model.gguf",
        &gguf_bytes(&[("llama.pooling_type", 1)]),
    );
    let mut inner = test_inner(dir.clone());
    inner.max_loaded_models = 1;
    let state = AppState(Arc::new(inner));
    let key = running_key(&state, "docker.io/ai/bystander");
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.clone(), running_model_fixture(None, Duration::ZERO, 0));
    let Err(err) = ensure_model_for(
        &state,
        "docker.io/ai/embedcold",
        None,
        LoadOptions::default(),
        Task::Generate,
    )
    .await
    else {
        panic!("an embedding model cannot generate text");
    };
    assert_eq!(err.1, StatusCode::BAD_REQUEST, "{:#}", err.0);
    assert!(format!("{:#}", err.0).contains("is an embedding model"));
    let mgr = state.0.manager.lock().await;
    assert!(mgr.running.contains_key(&key), "bystander was evicted");
    assert_eq!(mgr.running.len(), 1, "unexpected model loaded");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_embedding_model_refuses_only_generation() {
    use serde_json::json;

    let model = "embeddinggemma";
    let (base, state) = serve_over_state(model, llama_server_standin(), false).await;
    for m in state.0.manager.lock().await.running.values_mut() {
        m.pooling = Some(Pooling::Embed);
    }
    let chat = json!({
        "model": model, "messages": [{ "role": "user", "content": "Hello" }], "max_tokens": 8
    });
    let prompt = json!({ "model": model, "prompt": "Hello" });
    let input = json!({ "model": model, "input": "Hello" });
    let client = stand_in_client();
    for (route, body) in [
        ("/api/chat", &chat),
        ("/api/generate", &prompt),
        ("/v1/chat/completions", &chat),
        ("/v1/completions", &prompt),
        ("/v1/responses", &input),
        ("/v1/messages", &chat),
        ("/infill", &infill_request(model, false)),
    ] {
        let resp = client
            .post(format!("{base}{route}"))
            .json(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
        let text = resp.text().await.unwrap();
        assert!(
            text.contains("is an embedding model") && text.contains("/v1/embeddings"),
            "{route}: {text}"
        );
    }
    // A replica may preload the model, but it cannot generate with it.
    for (body, expected) in [
        (json!({ "model": model }), StatusCode::OK),
        (prompt.clone(), StatusCode::BAD_REQUEST),
    ] {
        let resp = client
            .post(format!("{base}/api/generate"))
            .header(aggregation::HOP, "1")
            .header(aggregation::REPLICA, "1")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), expected, "{body}");
    }
    for (route, body) in [
        ("/api/chat", json!({ "messages": [] })),
        ("/api/generate", json!({})),
        ("/api/embed", input.clone()),
        ("/api/embeddings", prompt),
        ("/v1/embeddings", input),
    ] {
        post_with(&base, route, body, json!({ "model": model })).await;
    }

    for m in state.0.manager.lock().await.running.values_mut() {
        m.pooling = Some(Pooling::Rerank);
    }
    let resp = post_infill(&base, &infill_request(model, false)).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(resp.text().await.unwrap().contains("/v1/rerank"));
}

/// A decision model refuses generating and embedding with a 400, as ollama does.
#[tokio::test(flavor = "multi_thread")]
async fn a_decision_model_refuses_to_generate_or_embed() {
    let (base, state) = serve_over_state("clef-flash", decision_server_standin(), true).await;
    let long_ago = Instant::now() - Duration::from_secs(3600);
    for m in state.0.manager.lock().await.running.values_mut() {
        m.last_active = long_ago;
    }
    let chat = serde_json::json!({
        "model": "clef-flash", "messages": [{ "role": "user", "content": "Hello" }],
    });
    let generate = serde_json::json!({ "model": "clef-flash", "prompt": "Hello" });
    let embed = serde_json::json!({ "model": "clef-flash", "input": "Hello" });
    let responses = serde_json::json!({ "model": "clef-flash", "input": "Hello" });
    let messages = serde_json::json!({
        "model": "clef-flash", "max_tokens": 8,
        "messages": [{ "role": "user", "content": "Hello" }],
    });
    for (route, body, says) in [
        ("/api/chat", &chat, "does not generate text"),
        ("/api/generate", &generate, "does not generate text"),
        ("/v1/chat/completions", &chat, "does not generate text"),
        ("/v1/completions", &generate, "does not generate text"),
        ("/v1/responses", &responses, "does not generate text"),
        ("/v1/messages", &messages, "does not generate text"),
        ("/api/embed", &embed, "does not support embeddings"),
        (
            "/api/embeddings",
            &serde_json::json!({ "model": "clef-flash", "prompt": "Hello" }),
            "does not support embeddings",
        ),
        ("/v1/embeddings", &embed, "does not support embeddings"),
    ] {
        let resp = stand_in_client()
            .post(format!("{base}{route}"))
            .json(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
        let text = resp.text().await.unwrap();
        assert!(
            text.contains("decision model") && text.contains(says),
            "{route}: {text}"
        );
    }

    // Refusals are not activity: retrying one must not defer the idle unload.
    for _ in 0..50 {
        if state
            .0
            .manager
            .lock()
            .await
            .running
            .values()
            .all(|m| m.in_flight == 0)
        {
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    let mgr = state.0.manager.lock().await;
    let m = mgr.running.values().next().unwrap();
    assert_eq!(m.in_flight, 0);
    assert_eq!(m.last_active, long_ago, "a refusal is not activity");
    drop(mgr);

    // Another node's further copy only loads it.
    let resp = stand_in_client()
        .post(format!("{base}/api/generate"))
        .header(aggregation::HOP, "1")
        .header("x-llmman-replica", "1")
        .json(&serde_json::json!({ "model": "clef-flash" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Its own route works, and other models are unaffected.
    let ok = systemone(
        &base,
        serde_json::json!({
            "model": "clef-flash", "state": "x",
            "questions": { "q": { "type": "noul", "instructions": "q" } },
        }),
    )
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    let base = serve_over("qwen3.5:0.8b", llama_server_standin()).await;
    let resp = post_with(
        &base,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "qwen3.5:0.8b", "messages": [{ "role": "user", "content": "Hi" }],
        }),
        serde_json::json!({}),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
}

/// An embeddings request for a chat GGUF must not displace a loaded model.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_chat_gguf_refuses_embeddings_before_loading() {
    let fake = FakeLlamaServer::new("embed-cold");
    let state = fake.state_with("chat", &[], &[], |inner| inner.max_loaded_models = 1);
    let idle = running_model_fixture(None, Duration::ZERO, 0);
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert("idle".into(), idle);

    let model = "docker.io/ai/chat:latest";
    let base = serve_router(state.clone()).await;
    let client = stand_in_client();
    for (route, field) in [
        ("/v1/embeddings", "input"),
        ("/api/embed", "input"),
        ("/api/embeddings", "prompt"),
    ] {
        let resp = client
            .post(format!("{base}{route}"))
            .json(&serde_json::json!({"model": model, (field): "hello"}))
            .send()
            .await
            .unwrap();
        assert!(!fake.log.exists(), "{route} started llama-server");
        assert!(state.0.manager.lock().await.running.contains_key("idle"));
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
        let body: serde_json::Value = resp.json().await.unwrap();
        let error = &body["error"];
        assert_eq!(
            error.get("message").unwrap_or(error),
            &ollama::not_embedding_model(model)
        );
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn empty_ollama_embedding_requests_load_a_chat_gguf() {
    let client = stand_in_client();
    let model = "docker.io/ai/chat:latest";
    for (route, field, output) in [
        ("/api/embed", "input", "embeddings"),
        ("/api/embeddings", "prompt", "embedding"),
    ] {
        let fake = FakeLlamaServer::new("embed-load-only");
        let state = fake.state_with("chat", &[], &[], |_| {});
        let base = serve_router(state.clone()).await;
        // Load the model, then refresh its keep-alive while it is running.
        for minutes in [30, 10] {
            let resp = client
                .post(format!("{base}{route}"))
                .json(&serde_json::json!({
                    "model": model, (field): "", "keep_alive": format!("{minutes}m")
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{route}");
            let body: serde_json::Value = resp.json().await.unwrap();
            assert_eq!(body[output], serde_json::json!([]), "{route}");
            let mgr = state.0.manager.lock().await;
            assert_eq!(
                mgr.running[model].keep_alive,
                Some(Duration::from_secs(minutes * 60))
            );
        }
        assert_eq!(fake.ctx_sizes().len(), 1, "{route}");
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_embedding_request_loads_a_gguf_with_a_pooling_type() {
    let fake = FakeLlamaServer::new("embed-pooling");
    let state = fake.state_with("embed", &[("llama.pooling_type", 1)], &[], |_| {});
    let (_, target, _guard) = ensure_model_for(
        &state,
        "docker.io/ai/embed",
        None,
        LoadOptions::default(),
        Task::Embed,
    )
    .await
    .expect("an embedding model should load");
    assert!(matches!(target, Target::Local(_)));
    let args = std::fs::read_to_string(&fake.log).unwrap();
    assert!(args.split_whitespace().any(|arg| arg == "--embeddings"));
}

/// A cold decision model is refused before anything is evicted or spawned.
#[tokio::test(flavor = "multi_thread")]
async fn a_decision_model_is_refused_before_it_loads() {
    let dir = fresh_store_dir("decision-cold");
    let state = test_state_at(dir.clone());
    let path = crate::gguf::write_test_gguf_with_strings(&[], &[("llama.decision.type", "clef")]);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    store_one_model(
        &OciStore::open(&dir).unwrap(),
        "decisioncold",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    );
    // A running model that a load would evict.
    let key = running_key(&state, "docker.io/ai/bystander");
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.clone(), running_model_fixture(None, Duration::ZERO, 0));

    for task in [Task::Generate, Task::Embed] {
        let Err(err) = ensure_model_for(
            &state,
            "docker.io/ai/decisioncold",
            None,
            LoadOptions::default(),
            task,
        )
        .await
        else {
            panic!("a decision model cannot do {task:?}");
        };
        assert_eq!(err.1, StatusCode::BAD_REQUEST);
        assert!(
            format!("{:#}", err.0).contains("is a decision model"),
            "{:#}",
            err.0
        );
    }
    let running = state.0.manager.lock().await;
    assert_eq!(running.running.len(), 1, "nothing was loaded");
    assert!(running.running.contains_key(&key), "nothing was evicted");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_speech_lm_decoder_runs_its_worker_where_a_diffusion_model_does_and_canary_on_the_cpu() {
    assert_eq!(speech_workload(true), Workload::General);
    assert_eq!(speech_workload(false), Workload::CpuOnly);
}

/// `general.architecture = canary` marks a speech model. The test writer's
/// later key replaces its default `llama` (`Info::metadata` is a map).
#[test]
fn is_speech_model_keys_off_the_canary_architecture() {
    let info = |strings: &[(&str, &str)]| {
        let path = crate::gguf::write_test_gguf_with_strings(&[], strings);
        let info = crate::gguf::read_info(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        info
    };
    let canary = info(&[("general.architecture", "canary")]);
    assert!(is_speech_model(&canary));
    assert!(!is_speech_model(&info(&[])));
    // a CTC file of the same architecture is not streaming ASR
    let mut asr = info(&[("general.architecture", "asr")]);
    assert!(!is_speech_model(&asr));
    let s = |v: &str| crate::gguf::Value::String(v.to_owned());
    asr.metadata.insert("asr.head_type".into(), s("rnnt"));
    asr.metadata.insert(
        "asr.encoder.cache_supported".into(),
        crate::gguf::Value::Bool(true),
    );
    assert!(is_speech_model(&asr));
    asr.metadata.insert("asr.head_type".into(), s("ctc"));
    assert!(!is_speech_model(&asr));
}

/// The community `nemotron` + `nemotron.n_mels` ASR GGUF is refused with a 400 naming NVIDIA's own GGUF.
#[tokio::test(flavor = "multi_thread")]
async fn another_runtimes_nemotron_asr_gguf_is_refused_with_the_way_out() {
    let dir = fresh_store_dir("asr-foreign");
    let state = test_state_at(dir.clone());
    let path = crate::gguf::write_test_gguf_with_strings(
        &[("nemotron.n_mels", 128)],
        &[("general.architecture", "nemotron")],
    );
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    store_one_model(
        &OciStore::open(&dir).unwrap(),
        "asrforeign",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    );
    for task in [Task::Generate, Task::Embed, Task::Other] {
        let Err(err) = ensure_model_for(
            &state,
            "docker.io/ai/asrforeign",
            None,
            LoadOptions::default(),
            task,
        )
        .await
        else {
            panic!("{task:?} must be refused");
        };
        assert_eq!(err.1, StatusCode::BAD_REQUEST);
        let message = format!("{:#}", err.0);
        assert!(message.contains("another runtime's layout"), "{message}");
        assert!(
            message.contains("nvidia/nemotron-3.5-asr-streaming-0.6b"),
            "{message}"
        );
    }
    assert!(state.0.manager.lock().await.running.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Canary GGUF generates no text and no embeddings and serves no
/// forwarded route: all three are refused with a 400 naming the
/// transcription route before anything is spawned, and again once its
/// worker is loaded, so the worker never sees them.
#[tokio::test(flavor = "multi_thread")]
async fn a_speech_model_is_refused_text_and_embeddings_cold_and_loaded() {
    let dir = fresh_store_dir("speech-cold");
    let state = test_state_at(dir.clone());
    let path =
        crate::gguf::write_test_gguf_with_strings(&[], &[("general.architecture", "canary")]);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    store_one_model(
        &OciStore::open(&dir).unwrap(),
        "speechcold",
        "application/vnd.docker.ai.gguf.v3",
        "model.gguf",
        &bytes,
    );
    let refused = |task: Task| {
        let state = state.clone();
        async move {
            let Err(err) = ensure_model_for(
                &state,
                "docker.io/ai/speechcold",
                None,
                LoadOptions::default(),
                task,
            )
            .await
            else {
                panic!("a speech model cannot do {task:?}");
            };
            assert_eq!(err.1, StatusCode::BAD_REQUEST);
            let message = format!("{:#}", err.0);
            assert!(message.contains("is a speech model"), "{message}");
            assert!(message.contains("/v1/audio/transcriptions"), "{message}");
        }
    };
    for task in [Task::Generate, Task::Embed, Task::Forward] {
        refused(task).await;
    }
    assert!(
        state.0.manager.lock().await.running.is_empty(),
        "nothing was loaded"
    );

    // Loaded by a transcription request: the admitted task is the only one.
    mark_loaded(&state, "docker.io/ai/speechcold", Engine::Speech, 1).await;
    for task in [Task::Generate, Task::Embed, Task::Forward] {
        refused(task).await;
    }
    let (_, target, guard) = ensure_model_for(
        &state,
        "docker.io/ai/speechcold",
        None,
        LoadOptions::default(),
        Task::Other,
    )
    .await
    .expect("a transcription reaches the loaded worker");
    assert!(matches!(target, Target::Local(1)), "{target:?}");
    guard.release_idle();
    let _ = std::fs::remove_dir_all(&dir);
}

// -- failures a client took for an outage, and what the model lists carry --

#[test]
fn a_pull_the_source_says_found_nothing_is_a_404_and_any_other_failure_a_500() {
    let missing =
        || crate::storage::oci::source_not_found(anyhow!("resolve: docker.io/ai/nope: not found"));
    let err = pull_failure("nope:1b", missing());
    assert_eq!(err.1, StatusCode::NOT_FOUND);
    assert_eq!(
        format!("{:#}", err.0),
        "model 'nope:1b' not found: resolve: docker.io/ai/nope: not found"
    );
    // However much context it picked up on the way.
    assert_eq!(
        pull_failure("nope:1b", missing().context("a")).1,
        StatusCode::NOT_FOUND
    );

    let err = pull_failure("nope:1b", anyhow!("dial tcp: no such host"));
    assert_eq!(err.1, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        format!("{:#}", err.0),
        "pull failed: dial tcp: no such host"
    );
}

#[test]
fn a_missing_ai_namespace_model_is_a_404_that_says_where_it_looked() {
    let denied = "resolve: pull access denied, repository does not exist or may require \
                  authorization: server message: insufficient_scope: authorization failed";
    let explained = crate::shortnames::explain_missing(
        "docker.io/ai/qwen4",
        crate::storage::oci::source_not_found(anyhow!(denied)),
    );
    let err = pull_failure("qwen4", explained);
    assert_eq!(err.1, StatusCode::NOT_FOUND);
    assert_eq!(
        format!("{:#}", err.0),
        "model not found: docker.io/ai/qwen4 (a bare name is looked up in docker.io/ai; \
         use owner/repo for Hugging Face)"
    );
}

fn chat_upstream(status: StatusCode, body: &'static str) -> ChatUpstream {
    ChatUpstream {
        status,
        headers: HeaderMap::new(),
        body: futures::stream::once(futures::future::ready(Ok(Bytes::from(body)))).boxed(),
    }
}

const OVERFLOW: &str = r#"{"error":{"code":400,"message":"request (72031 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":72031,"n_ctx":8192}}"#;

/// A prompt past the context is a 400 (the hybrid fallback still sees its
/// marker), and so is any other 400 llama-server answers with, which a
/// client would retry as a 5xx (llmmanorg/llmman#687). Other failures stay 500.
#[tokio::test]
async fn a_local_400_is_a_400_and_other_failures_stay_500() {
    let Err(err) = chat_body(
        &Target::Local(1),
        chat_upstream(StatusCode::BAD_REQUEST, OVERFLOW),
    )
    .await
    else {
        panic!("an overflowing prompt is a failure");
    };
    assert_eq!(err.1, StatusCode::BAD_REQUEST);
    assert!(err.0.downcast_ref::<ContextOverflow>().is_some());
    assert!(format!("{:#}", err.0).contains("exceeds the available context size (8192 tokens)"));

    // Not the hybrid fallback's to retry, but the backend's words reach the client.
    let template = r#"{"error":{"code":400,"message":"Conversation roles must alternate user/assistant/user/assistant/...","type":"invalid_request_error"}}"#;
    let Err(err) = chat_body(
        &Target::Local(1),
        chat_upstream(StatusCode::BAD_REQUEST, template),
    )
    .await
    else {
        panic!("a refused request is a failure");
    };
    assert_eq!(err.1, StatusCode::BAD_REQUEST);
    assert!(err.0.downcast_ref::<ContextOverflow>().is_none());
    assert!(format!("{:#}", err.0).contains("Conversation roles must alternate"));

    // About llmman's own connection to the backend, not the caller's request.
    for (status, body) in [
        (StatusCode::UNAUTHORIZED, "{}"),
        (StatusCode::NOT_FOUND, "{}"),
        (StatusCode::INTERNAL_SERVER_ERROR, OVERFLOW),
    ] {
        let Err(err) = chat_body(&Target::Local(1), chat_upstream(status, body)).await else {
            panic!("{status} is a failure");
        };
        assert_eq!(err.1, StatusCode::INTERNAL_SERVER_ERROR, "{status} {body}");
    }

    // A provider's own status still stands.
    let Err(err) = chat_body(
        &remote_target("http://provider.invalid"),
        chat_upstream(StatusCode::UNAUTHORIZED, "bad key"),
    )
    .await
    else {
        panic!("a refusal is a failure");
    };
    assert_eq!(err.1, StatusCode::UNAUTHORIZED);
}

const EMBEDDING_OVERFLOW: &str = r#"{"error":{"code":500,"message":"input (2603 tokens) is too large to process. increase the physical batch size (current batch size: 2048)","type":"server_error"}}"#;

fn json_response(status: StatusCode, body: &str) -> Response {
    (
        status,
        [(reqwest::header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn body_bytes(resp: Response) -> Bytes {
    axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
}

/// Both embedding routes pass the requested window to the model loader.
#[tokio::test]
async fn ollama_embedding_routes_respect_requested_context() {
    let dir = tempfile::tempdir().unwrap();
    let name = "embed-test";
    let state = with_mounted(test_inner(dir.path().to_path_buf()), name, dir.path());
    let mut model = running_model_fixture(None, Duration::ZERO, 0);
    model.context_window = Some(4096);
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(name.into(), model);
    let app = build_router(state, false);

    // This is a load-only request, so reusing the running fixture needs no
    // backend connection. A request for a different window takes the cold-load
    // path, which cannot resolve a model in the empty fixture directory.
    for (options, expected) in [
        (None, StatusCode::OK),
        (Some(serde_json::json!({"num_ctx": 0})), StatusCode::OK),
        (
            Some(serde_json::json!({"num_ctx": 4096, "num_thread": 4})),
            StatusCode::OK,
        ),
        (
            Some(serde_json::json!({"num_ctx": 2048, "num_thread": 4})),
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
    ] {
        let mut statuses = Vec::new();
        for (route, input_key) in [("/api/embed", "input"), ("/api/embeddings", "prompt")] {
            let mut request = serde_json::json!({"model": name, (input_key): ""});
            if let Some(options) = &options {
                request["options"] = options.clone();
            }
            statuses.push(post_in_memory(&app, route, Body::from(request.to_string())).await);
        }
        assert_eq!(statuses, [expected; 2], "options: {options:?}");
    }
}

/// A local 501 is about the model, not the length of the input.
#[tokio::test(flavor = "multi_thread")]
async fn only_a_local_embeddings_501_names_the_model_without_retrying() {
    use axum::http::{Method, Uri};
    use serde_json::json;

    let model = "docker.io/ai/qwen3.5:2b";
    let calls = Arc::new(StdMutex::new(Vec::new()));
    let recorded = calls.clone();
    let backend = Router::new().fallback(move |method: Method, uri: Uri| {
        recorded.lock().unwrap().push(format!("{method} {uri}"));
        async { (StatusCode::NOT_IMPLEMENTED, "start with --embeddings") }
    });
    let (base, state) = serve_over_state(model, backend, false).await;
    let client = stand_in_client();
    let message = format!(
        "{model} is not an embedding model; use one such as embeddinggemma or nomic-embed-text"
    );
    let embed = json!({"model": model, "input": "hello"});
    for (route, body) in [
        ("/v1/embeddings", embed.clone()),
        ("/api/embed", embed.clone()),
        (
            "/api/embed",
            json!({"model": model, "input": "hello", "truncate": false}),
        ),
        (
            "/api/embeddings",
            json!({"model": model, "prompt": "hello"}),
        ),
    ] {
        let resp = client
            .post(format!("{base}{route}"))
            .json(&body)
            .send()
            .await
            .unwrap();
        let asked = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(asked, ["POST /v1/embeddings"], "{route}");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{route}");
        let reply: serde_json::Value = resp.json().await.unwrap();
        if route == "/v1/embeddings" {
            assert_eq!(reply["error"]["code"], 400);
            assert_eq!(reply["error"]["type"], "invalid_request_error");
            assert_eq!(reply["error"]["message"], message);
        } else {
            assert_eq!(reply["error"], message, "{route}");
        }
    }

    // A peer is not a provider, but its 501 must pass through too.
    let port = state.0.manager.lock().await.running[&running_key(&state, model)].port;
    let origin = format!("http://127.0.0.1:{port}");
    let provider = remote_target(&format!("{origin}/v1"));
    let peer = Target::Peer(Arc::new(PeerTarget {
        origin,
        api_key: None,
    }));
    for target in [peer, provider] {
        let resp = forward_openai_request(
            &state,
            &HeaderMap::new(),
            embed.clone(),
            target,
            ActivityGuard::new(&state, model),
            None,
            "/v1/embeddings",
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(body_bytes(resp).await, "start with --embeddings");
    }
}

/// `/v1/rerank` reaches the engine, and its answer the client. A local 501 is
/// about the model: every reranker is started with `--reranking`.
#[tokio::test(flavor = "multi_thread")]
async fn rerank_reaches_the_engine_and_only_a_local_501_names_the_model() {
    use serde_json::{json, Value};

    let model = "docker.io/ai/qwen3-reranker:0.6b";
    let ranked = json!({
        "model": model,
        "object": "list",
        "usage": { "prompt_tokens": 20, "total_tokens": 20 },
        "results": [
            { "index": 1, "relevance_score": 0.98 },
            { "index": 0, "relevance_score": 0.01 },
        ],
    });
    let asked = Arc::new(StdMutex::new(Vec::new()));
    let (recorded, reply) = (asked.clone(), ranked.clone());
    let reranker = Router::new().route(
        "/v1/rerank",
        post(move |Json(body): Json<Value>| {
            recorded.lock().unwrap().push(body);
            async move { Json(reply) }
        }),
    );
    let base = serve_over(model, reranker).await;
    let client = stand_in_client();
    let ask = |model: &str| {
        json!({
            "model": model,
            "query": "What is the capital of France?",
            "documents": ["Berlin is in Germany.", "Paris is the capital of France."],
            "top_n": 2,
        })
    };
    let resp = client
        .post(format!("{base}/v1/rerank"))
        .json(&ask(model))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.json::<Value>().await.unwrap(), ranked);
    assert_eq!(*asked.lock().unwrap(), [ask(model)]);

    // What llama-server says without `--reranking`.
    let chat = "docker.io/ai/qwen3.5:2b";
    let refusal = "This server does not support reranking. Start it with `--reranking`";
    let not_reranker =
        Router::new().fallback(move || async move { (StatusCode::NOT_IMPLEMENTED, refusal) });
    let (base, state) = serve_over_state(chat, not_reranker, false).await;
    let resp = client
        .post(format!("{base}/v1/rerank"))
        .json(&ask(chat))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let reply: Value = resp.json().await.unwrap();
    assert_eq!(reply["error"]["type"], "invalid_request_error");
    let message = reply["error"]["message"].as_str().unwrap();
    assert!(
        message.starts_with(&format!("{chat} is not a reranker")),
        "{message}"
    );

    // A peer or a provider answers for itself.
    let port = state.0.manager.lock().await.running[&running_key(&state, chat)].port;
    let origin = format!("http://127.0.0.1:{port}");
    let provider = remote_target(&format!("{origin}/v1"));
    let peer = Target::Peer(Arc::new(PeerTarget {
        origin,
        api_key: None,
    }));
    for target in [peer, provider] {
        let resp = forward_openai_request(
            &state,
            &HeaderMap::new(),
            ask(chat),
            target,
            ActivityGuard::new(&state, chat),
            None,
            "/v1/rerank",
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(body_bytes(resp).await, refusal);
    }
}

/// An embeddings input past the context is a 400 with the right `code` and
/// `type`; anything else, a 200 included, goes back as it came.
#[tokio::test]
async fn an_embeddings_input_past_the_context_is_a_400_and_nothing_else_changes() {
    let resp = openai::explain_embedding_overflow(json_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        EMBEDDING_OVERFLOW,
    ))
    .await
    .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v: serde_json::Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    assert_eq!(v["error"]["code"], 400);
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(
        v["error"]["message"],
        "the input is longer than the 2048 tokens this model reads at once; shorten it"
    );

    for (status, body) in [
        (StatusCode::OK, r#"{"data":[{"embedding":[0.5]}]}"#),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            r#"{"error":{"message":"out of memory"}}"#,
        ),
        (StatusCode::BAD_REQUEST, EMBEDDING_OVERFLOW),
    ] {
        let resp = openai::explain_embedding_overflow(json_response(status, body))
            .await
            .unwrap();
        assert_eq!(resp.status(), status, "{body}");
        assert_eq!(body_bytes(resp).await, body.as_bytes());
    }
}

/// A stand-in llama-server that answers each path with its JSON; its port.
async fn mock_llama_server(routes: &[(&str, serde_json::Value)]) -> u16 {
    let mut app = Router::new();
    for (path, body) in routes {
        let body = body.clone();
        app = app.route(
            path,
            get(move || {
                let body = body.clone();
                async move { Json(body) }
            }),
        );
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

/// Marks `model` loaded under `engine`, whose server is on `port`.
async fn mark_loaded(state: &AppState, model: &str, engine: Engine, port: u16) {
    let mut loaded = running_model_fixture_with_engine(engine, None);
    loaded.port = port;
    let key = running_key(state, model);
    state.0.manager.lock().await.running.insert(key, loaded);
}

/// A stand-in speech worker; its port. `/v1/audio/transcriptions` answers
/// `reply`, or echoes the request body under its own content type without
/// one. `/props` is empty, for a comparison against a llama-server, whose
/// default prompt the daemon reads it for.
async fn fake_speech_server(reply: Option<(StatusCode, serde_json::Value)>) -> u16 {
    let app = Router::new()
        .route("/props", get(|| async { Json(serde_json::json!({})) }))
        .route(
            "/v1/audio/transcriptions",
            post(move |headers: HeaderMap, body: Bytes| async move {
                match reply {
                    Some((status, body)) => (status, Json(body)).into_response(),
                    None => {
                        let content_type = headers["content-type"].clone();
                        ([("content-type", content_type)], body).into_response()
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

/// Binary, and holding a CRLF and boundary-like text.
const TRANSCRIPTION_AUDIO: &[u8] = b"RIFF\x00\xff\r\n--not-the-boundary\r\n\x00\x01WAVE";

/// POSTs a transcription of [`TRANSCRIPTION_AUDIO`] for `model` to the
/// daemon at `base`.
async fn post_transcription(base: &str, model: &str) -> reqwest::Response {
    let (body, headers) = multipart_upload(&[
        ("model", None, model.as_bytes()),
        ("file", Some(("a.wav", "audio/wav")), TRANSCRIPTION_AUDIO),
        ("language", None, b"en"),
    ]);
    stand_in_client()
        .post(format!("{base}/v1/audio/transcriptions"))
        .header("content-type", headers["content-type"].clone())
        .body(body)
        .send()
        .await
        .unwrap()
}

/// A speech worker gets the transcription request as the client sent it:
/// the default prompt is a llama-server's (llmmanorg/llmman#688), and its
/// reply passes through unchanged.
#[tokio::test(flavor = "multi_thread")]
async fn a_speech_worker_gets_the_transcription_as_sent() {
    for (engine, prompt) in [
        (Engine::Speech, None),
        (Engine::LlamaServer, Some(DEFAULT_TRANSCRIPTION_PROMPT)),
    ] {
        let port = fake_speech_server(None).await;
        let state = test_state();
        mark_loaded(&state, "canary", engine, port).await;
        let base = serve_router(state).await;
        let resp = post_transcription(&base, "canary").await;
        assert_eq!(resp.status(), StatusCode::OK, "{engine:?}");
        let headers = headers_with(&[(
            "content-type",
            resp.headers()["content-type"].to_str().unwrap(),
        )]);
        let forwarded = multipart_parts(&resp.bytes().await.unwrap(), &headers).await;
        let owned = |s: &str| Some(s.to_string());
        let mut expected = vec![
            ("model".to_string(), None, None, b"canary".to_vec()),
            (
                "file".to_string(),
                owned("a.wav"),
                owned("audio/wav"),
                TRANSCRIPTION_AUDIO.to_vec(),
            ),
            ("language".to_string(), None, None, b"en".to_vec()),
        ];
        if let Some(prompt) = prompt {
            expected.push(("prompt".to_string(), None, None, prompt.as_bytes().to_vec()));
        }
        assert_eq!(forwarded, expected, "{engine:?}");
    }
}

async fn post_translation(base: &str, model: &str) -> reqwest::Response {
    let (body, headers) = multipart_upload(&[
        ("model", None, model.as_bytes()),
        ("file", Some(("a.wav", "audio/wav")), TRANSCRIPTION_AUDIO),
    ]);
    stand_in_client()
        .post(format!("{base}/v1/audio/translations"))
        .header("content-type", headers["content-type"].clone())
        .body(body)
        .send()
        .await
        .unwrap()
}

/// A peer with the model answers a translation; a local non-speech model gets a 404.
#[tokio::test(flavor = "multi_thread")]
async fn a_translation_reaches_a_peer_and_a_local_text_model_gets_a_404() {
    let (origin, seen) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let base = serve_router(state_with_peers(vec![origin], 0)).await;
    let resp = post_translation(&base, "docker.io/ai/m").await;
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = seen.lock().await;
    assert_eq!(
        seen.iter().map(|(p, _, _)| p.as_str()).collect::<Vec<_>>(),
        ["/v1/audio/translations"]
    );

    let state = test_state();
    mark_loaded(&state, "text", Engine::LlamaServer, 1).await;
    let base = serve_router(state).await;
    let resp = post_translation(&base, "text").await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "not_found_error", "{body}");
}

/// A stand-in llama-server's `/infill`; its port and the last body it got.
/// It answers `reply`, or a streamed or whole completion as asked.
async fn fake_infill_server(
    reply: Option<(StatusCode, &'static str)>,
) -> (u16, Arc<std::sync::Mutex<Option<serde_json::Value>>>) {
    let seen = Arc::new(std::sync::Mutex::new(None));
    let seen_by_engine = seen.clone();
    let app = Router::new().route(
        "/infill",
        post(move |Json(body): Json<serde_json::Value>| {
            let stream = body["stream"] == true;
            *seen_by_engine.lock().unwrap() = Some(body);
            async move {
                match (reply, stream) {
                    (Some((status, body)), _) => {
                        (status, [("content-type", "application/json")], body).into_response()
                    }
                    (None, true) => {
                        ([("content-type", "text/event-stream")], INFILL_STREAM).into_response()
                    }
                    (None, false) => {
                        ([("content-type", "application/json")], INFILL_REPLY).into_response()
                    }
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, seen)
}

const INFILL_REPLY: &str = r#"{"content":"a + b","stop":true,"tokens_predicted":3}"#;
const INFILL_STREAM: &str = "data: {\"content\":\"a + \",\"stop\":false}\n\n\
                             data: {\"content\":\"b\",\"stop\":true}\n\n";

/// What llama.vim sends: the text around the cursor, and its other files.
fn infill_request(model: &str, stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "input_prefix": "def add(a, b):\n    return ",
        "input_suffix": "\n\nprint(add(1, 2))\n",
        "input_extra": [{"filename": "util.py", "text": "import os\n"}],
        "prompt": "",
        "n_predict": 16,
        "t_max_predict_ms": 250,
        "cache_prompt": true,
        "stream": stream,
    })
}

async fn post_infill(base: &str, body: &serde_json::Value) -> reqwest::Response {
    stand_in_client()
        .post(format!("{base}/infill"))
        .json(body)
        .send()
        .await
        .unwrap()
}

/// `/infill` reaches llama-server with the body as sent, but for the model
/// name, and its reply comes back as it gave it, streamed or not.
#[tokio::test(flavor = "multi_thread")]
async fn an_infill_request_reaches_llama_server_and_its_reply_comes_back() {
    for (stream, content_type, expected) in [
        (false, "application/json", INFILL_REPLY),
        (true, "text/event-stream", INFILL_STREAM),
    ] {
        let (port, seen) = fake_infill_server(None).await;
        let state = test_state();
        mark_loaded(&state, "coder", Engine::LlamaServer, port).await;
        let key = running_key(&state, "coder");
        let base = serve_router(state).await;
        let sent = infill_request("coder", stream);
        let resp = post_infill(&base, &sent).await;
        assert_eq!(resp.status(), StatusCode::OK, "stream: {stream}");
        assert_eq!(resp.headers()["content-type"], content_type);
        assert_eq!(resp.text().await.unwrap(), expected);

        let mut expected_body = sent.clone();
        expected_body["model"] = serde_json::Value::String(key);
        let got = seen.lock().unwrap().clone().expect("the engine was asked");
        assert_eq!(got, expected_body);
    }
}

/// llama-server's refusal for a model without fill-in-the-middle tokens is
/// passed on as it came.
#[tokio::test(flavor = "multi_thread")]
async fn llama_servers_infill_refusal_is_passed_on() {
    const REFUSAL: &str = r#"{"error":{"code":501,"message":"Infill is not supported by this model: prefix token is missing.","type":"not_supported_error"}}"#;
    let (port, _) = fake_infill_server(Some((StatusCode::NOT_IMPLEMENTED, REFUSAL))).await;
    let state = test_state();
    mark_loaded(&state, "chat", Engine::LlamaServer, port).await;
    let base = serve_router(state).await;
    let resp = post_infill(&base, &infill_request("chat", false)).await;
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(resp.text().await.unwrap(), REFUSAL);
}

/// A provider's model, a hybrid pair pinned to it, or one another engine
/// serves (loaded, a speech worker, or cold and never loaded) is a 501 that
/// says what `/infill` needs, a replica header or not; the engine is never
/// asked.
#[tokio::test(flavor = "multi_thread")]
async fn infill_for_a_model_llama_server_does_not_serve_is_a_501() {
    let (port, seen) = fake_infill_server(None).await;
    let (state, _dir) = mounted_state("cold-coder");
    mark_loaded(&state, "mlx-coder", Engine::Mlx, port).await;
    mark_loaded(&state, "speech", Engine::Speech, port).await;
    let store = state.0.store_path.clone();
    let probe = state.clone();
    let base = serve_router(state).await;
    let cloud = [("x-llmman-route", "cloud")];
    let replica = [("x-llmman-replica", "1")];
    for (model, pin) in [
        (HOSTED, &[][..]),
        (PAIR, &cloud[..]),
        ("mlx-coder", &[]),
        ("speech", &[]),
        ("cold-coder", &[]),
        ("mlx-coder", &replica[..]),
        ("speech", &replica[..]),
        ("cold-coder", &replica[..]),
    ] {
        let mut request = stand_in_client()
            .post(format!("{base}/infill"))
            .json(&infill_request(model, false));
        for (name, value) in pin {
            request = request.header(*name, *value);
        }
        let resp = request.send().await.unwrap();
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{model}: {body}");
        let message = body["error"].as_str().unwrap_or_default();
        assert!(
            message.contains("/infill needs a GGUF model served by llama-server"),
            "{body}"
        );
    }
    assert!(seen.lock().unwrap().is_none(), "the engine was asked");
    let running = probe.0.manager.lock().await.running.len();
    assert_eq!(running, 2, "the cold model was not loaded");
    let _ = std::fs::remove_dir_all(store);
}

/// A stored OpenVINO model and a loaded image model's mediagen
/// worker get `/infill`'s 501 too, not the 500 or the worker's 404, and the
/// refusal is not a load failure.
#[tokio::test(flavor = "multi_thread")]
async fn infill_for_an_openvino_or_media_model_is_a_501() {
    let (port, seen) = fake_infill_server(None).await;
    let ov = tempfile::tempdir().unwrap();
    std::fs::write(ov.path().join("openvino_model.xml"), b"<net/>").unwrap();
    std::fs::write(ov.path().join("openvino_model.bin"), b"ov-weights").unwrap();
    let store = fresh_store_dir("infill-ov");
    OciStore::open(&store)
        .unwrap()
        .build(ov.path(), "docker.io/test/ov:v1", &Default::default(), true)
        .unwrap();
    let state = AppState(Arc::new(test_inner(store.clone())));
    mark_loaded(&state, "image", Engine::LlamaServer, port).await;
    let image = running_key(&state, "image");
    state
        .0
        .manager
        .lock()
        .await
        .running
        .get_mut(&image)
        .unwrap()
        .media = true;
    let probe = state.clone();
    let base = serve_router(state).await;
    for model in ["docker.io/test/ov:v1", "image"] {
        let resp = post_infill(&base, &infill_request(model, false)).await;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{model}: {body}");
        let message = body["error"].as_str().unwrap_or_default();
        assert!(
            message.contains("/infill needs a GGUF model served by llama-server"),
            "{body}"
        );
    }
    assert!(seen.lock().unwrap().is_none(), "the engine was asked");
    let running = probe.0.manager.lock().await.running.len();
    assert_eq!(running, 1, "no OpenVINO model was loaded");
    // A refusal, not a load that failed.
    let scraped = scrape(&probe).await;
    assert!(
        !scraped.contains("llmman_model_load_failures_total{model=\"docker.io/test/ov:v1\"} 1"),
        "{scraped}"
    );
    let _ = std::fs::remove_dir_all(store);
}

/// A page `cors_layer` wouldn't allow cannot reach `/infill`, or any other
/// route that loads a model to generate, by skipping preflight.
#[tokio::test(flavor = "multi_thread")]
async fn generation_routes_refuse_a_forged_cross_site_request() {
    let base = serve_router(test_state()).await;
    for path in [
        "/infill",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
        "/api/chat",
    ] {
        let resp = stand_in_client()
            .post(format!("{base}{path}"))
            .header("origin", "https://evil.example")
            .header("content-type", "text/plain")
            .body(infill_request("coder", false).to_string())
            .send()
            .await
            .unwrap();
        let status = resp.status();
        let body = resp.text().await.unwrap();
        assert_eq!(status, StatusCode::FORBIDDEN, "{path}: {body}");
    }
}

/// A peer that has the model is sent the request, to judge for itself.
#[tokio::test(flavor = "multi_thread")]
async fn an_infill_request_reaches_a_peer() {
    let (origin, seen) = mock_peer(node(8 << 30, &["docker.io/ai/m:latest"], &[])).await;
    let base = serve_router(state_with_peers(vec![origin], 0)).await;
    let resp = post_infill(&base, &infill_request("docker.io/ai/m", false)).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = seen.lock().await;
    assert_eq!(
        seen.iter().map(|(p, _, _)| p.as_str()).collect::<Vec<_>>(),
        ["/infill"]
    );
}

/// A loaded Canary model's realtime target is its worker: the relay dials
/// the worker's port and the `session.created` frame the worker sends
/// reaches the client with the model as the client named it.
#[tokio::test(flavor = "multi_thread")]
async fn a_speech_workers_realtime_session_is_relayed_from_its_port() {
    use axum::extract::ws::{Message as AxumMessage, WebSocketUpgrade};
    use tokio_tungstenite::tungstenite::client::IntoClientRequest as _;
    use tokio_tungstenite::tungstenite::Message as WsMessage;

    let app = Router::new()
        .route("/props", get(|| async { Json(serde_json::json!({})) }))
        .route(
            "/v1/realtime",
            get(|ws: WebSocketUpgrade| async move {
                ws.on_upgrade(|mut socket| async move {
                    let created = serde_json::json!({
                        "type": "session.created",
                        "session": { "model": "/models/canary.gguf" },
                    });
                    socket
                        .send(AxumMessage::Text(created.to_string()))
                        .await
                        .unwrap();
                })
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let state = test_state();
    mark_loaded(&state, "canary", Engine::Speech, port).await;
    let base = serve_router(state).await;
    // The daemon's own loopback socket; TLS does not apply.
    let authority = base.trim_start_matches("http://").to_string();
    let request = axum::http::Uri::builder()
        .scheme("ws")
        .authority(authority)
        .path_and_query("/v1/realtime?model=canary")
        .build()
        .unwrap()
        .into_client_request()
        .unwrap();
    let (mut ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();

    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    let created = loop {
        tokio::select! {
            _ = &mut deadline => panic!("no session.created from the worker"),
            frame = ws.next() => match frame {
                Some(Ok(WsMessage::Text(text))) => {
                    break serde_json::from_str::<serde_json::Value>(&text).unwrap();
                }
                Some(Ok(WsMessage::Close(frame))) => panic!("closed before session.created: {frame:?}"),
                Some(Ok(_)) => {}
                Some(Err(e)) => panic!("socket error: {e}"),
                None => panic!("socket ended before session.created"),
            }
        }
    };
    assert_eq!(created["type"], "session.created");
    assert_eq!(created["session"]["model"], "canary");
}

/// The worker's reply is the client's, status and body alike: a 415 for
/// audio it cannot read is not turned into a 500 (llmmanorg/llmman#687).
#[tokio::test(flavor = "multi_thread")]
async fn a_speech_workers_reply_passes_through_unchanged() {
    let error = serde_json::json!({
        "error": {
            "code": "unsupported_media_type",
            "message": "the file is not a PCM16 mono 16 kHz WAV",
            "type": "invalid_request_error"
        }
    });
    let transcript =
        serde_json::json!({ "text": "However, due to the slow communication channels" });
    for (status, body) in [
        (StatusCode::UNSUPPORTED_MEDIA_TYPE, error),
        (StatusCode::OK, transcript),
    ] {
        let port = fake_speech_server(Some((status, body.clone()))).await;
        let state = test_state();
        mark_loaded(&state, "canary", Engine::Speech, port).await;
        let base = serve_router(state).await;
        let resp = post_transcription(&base, "canary").await;
        assert_eq!(resp.status(), status);
        assert_eq!(resp.json::<serde_json::Value>().await.unwrap(), body);
    }
}

async fn get_json(base: &str, path_and_query: &str) -> (StatusCode, serde_json::Value) {
    let resp = reqwest::get(format!("{base}{path_and_query}"))
        .await
        .unwrap();
    (resp.status(), resp.json().await.unwrap())
}

#[tokio::test]
async fn props_without_a_model_are_the_routers_own() {
    let base = serve_router(test_state()).await;
    for query in ["/props", "/props?model=", "/props?model=%20"] {
        let (status, v) = get_json(&base, query).await;
        assert_eq!(status, StatusCode::OK, "{query}");
        assert_eq!(
            (&v["role"], &v["total_slots"]),
            (&"router".into(), &0.into()),
            "{query}"
        );
    }
}

/// `?model=` gives the real props of a loaded llama-server under any
/// spelling of the name, and asking leaves its claim and idle clock alone.
#[tokio::test]
async fn props_of_a_loaded_model_are_its_llama_servers() {
    let props = serde_json::json!({
        "total_slots": 4,
        "default_generation_settings": { "n_ctx": 262144 },
        "modalities": { "vision": true },
    });
    let port = mock_llama_server(&[("/props", props.clone())]).await;
    let state = test_state();
    mark_loaded(&state, "qwen3.5:2b", Engine::LlamaServer, port).await;
    let key = running_key(&state, "qwen3.5:2b");
    let idle_clock = state.0.manager.lock().await.running[&key].last_active;
    let base = serve_router(state.clone()).await;

    for spelling in ["qwen3.5:2b", "docker.io/ai/qwen3.5:2b"] {
        let (status, v) = get_json(&base, &format!("/props?model={spelling}")).await;
        assert_eq!(status, StatusCode::OK, "{spelling}");
        assert_eq!(v, props, "{spelling}");
    }
    // The claim is released by a task of its own.
    for _ in 0..100 {
        if state.0.manager.lock().await.running[&key].in_flight == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let mgr = state.0.manager.lock().await;
    assert_eq!(mgr.running[&key].in_flight, 0);
    assert_eq!(mgr.running[&key].last_active, idle_clock);
}

/// Not loaded, or not a llama-server, is a 404, and a GET never loads one,
/// `autoload` or not.
#[tokio::test]
async fn props_of_a_model_that_is_not_a_loaded_llama_server_are_a_404() {
    let port = mock_llama_server(&[("/props", serde_json::json!({"total_slots": 4}))]).await;
    let state = test_state();
    mark_loaded(&state, "vllm-model", Engine::Vllm, port).await;
    let base = serve_router(state.clone()).await;

    for model in ["not-loaded", "vllm-model", "llmman.provider/openai/gpt-5"] {
        for autoload in ["", "&autoload=true"] {
            let (status, v) = get_json(&base, &format!("/props?model={model}{autoload}")).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{model}{autoload}");
            assert!(v["error"].as_str().unwrap().contains(model), "{v}");
        }
    }
    assert_eq!(
        state.0.manager.lock().await.running.len(),
        1,
        "nothing was loaded"
    );
}

const GGUF_V3: &str = "application/vnd.docker.ai.gguf.v3";

fn gguf_bytes(u32s: &[(&str, u32)]) -> Vec<u8> {
    let path = crate::gguf::write_test_gguf_with(u32s);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    bytes
}

/// A store holding `models` (name, media type, filepath, bytes), the state
/// over it and the daemon serving that.
async fn serve_store(
    name: &str,
    models: &[(&str, &str, &str, Vec<u8>)],
) -> (AppState, String, PathBuf) {
    let dir = fresh_store_dir(name);
    let store = OciStore::open(&dir).unwrap();
    for (model, media_type, filepath, bytes) in models {
        store_one_model(&store, model, media_type, filepath, bytes);
    }
    let state = test_state_at(dir.clone());
    let base = serve_router(state.clone()).await;
    (state, base, dir)
}

fn listed<'a>(v: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    v["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == format!("docker.io/ai/{name}:latest"))
        .unwrap_or_else(|| panic!("{name} not listed: {v}"))
}

/// `/api/ps` splits a model's memory as its engine logged it, and claims no
/// GPU memory for one that logged nothing or runs on the CPU.
#[tokio::test]
async fn ps_reports_the_memory_the_engine_logged() {
    const FULL: &str = "\
0.06.239.259 I load_tensors: offloaded 25/25 layers to GPU
0.06.239.267 I load_tensors:        CUDA0 model buffer size =   497.50 MiB
0.06.239.268 I load_tensors:    CUDA_Host model buffer size =   198.00 MiB
0.07.192.982 I llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
0.07.321.749 I sched_reserve:      CUDA0 compute buffer size =    48.50 MiB
0.07.324.919 I sched_reserve:  CUDA_Host compute buffer size =    12.00 MiB";
    const PARTIAL: &str = "\
load_tensors: offloaded 10/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   300.00 MiB
load_tensors:        CUDA0 model buffer size =   200.00 MiB";
    const CPU: &str = "\
load_tensors: offloaded 0/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   500.00 MiB
llama_kv_cache:        CPU KV buffer size =    48.00 MiB
sched_reserve:        CPU compute buffer size =    52.00 MiB";
    const TWO_GPUS: &str = "\
load_tensors:        CUDA0 model buffer size =   300.00 MiB
load_tensors:        CUDA1 model buffer size =   200.00 MiB";
    const METAL: &str = "\
load_tensors:  MTL0_Mapped model buffer size =   400.00 MiB
load_tensors:   CPU_Mapped model buffer size =   100.00 MiB";
    const MIB: u64 = 1 << 20;
    const STORED: u64 = 7;
    let engine = "llama-server (local)";
    // log -> (size, size_vram, processor)
    let cases = [
        ("full", FULL, 804 * MIB, 594 * MIB, ", 74% GPU"),
        ("partial", PARTIAL, 500 * MIB, 200 * MIB, ", 40% GPU"),
        ("cpu", CPU, 600 * MIB, 0, ", 0% GPU"),
        ("gpus", TWO_GPUS, 500 * MIB, 500 * MIB, ", 100% GPU"),
        ("metal", METAL, 500 * MIB, 400 * MIB, ", 80% GPU"),
        ("silent", "server is listening", STORED, 0, ""),
    ];

    let model = ("stored", GGUF_V3, "model.gguf", gguf_bytes(&[]));
    let (state, base, dir) = serve_store("psmemory", &[model]).await;
    let (_, tags) = get_json(&base, "/api/tags").await;
    let stored = &tags["models"][0];
    let load = |log: &str, digest: &str| {
        let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
        let output = OutputTail::default();
        log.lines().for_each(|line| output.push(line.to_string()));
        loaded.output = Some(output);
        loaded.size = STORED;
        loaded.digest = digest.to_string();
        loaded
    };
    {
        let mut manager = state.0.manager.lock().await;
        for (name, log, ..) in cases {
            let loaded = load(log, stored["digest"].as_str().unwrap());
            manager.running.insert(name.into(), loaded);
        }
        let gone = load("", "sha256:gone");
        manager.running.insert("gone".into(), gone);
    }
    let (status, ps) = get_json(&base, "/api/ps").await;
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status, StatusCode::OK);
    let row = |name: &str| {
        let mut rows = ps["models"].as_array().unwrap().iter();
        rows.find(|m| m["name"] == name).unwrap()
    };
    for (name, _, size, size_vram, share) in cases {
        let row = row(name);
        assert_eq!(row["size"], size, "{name}");
        assert_eq!(row["size_vram"], size_vram, "{name}");
        assert_eq!(row["processor"], format!("{engine}{share}"), "{name}");
        assert_eq!(row["details"]["format"], "gguf", "{name}");
        assert_eq!(row["details"], stored["details"], "{name}");
    }
    assert_eq!(row("gone").get("details"), None);
}

/// `/api/ps` reports each loaded model's `in_flight` count, and `slots` only
/// when the engine reports them.
#[tokio::test]
async fn ps_reports_in_flight_and_optional_slots() {
    let (state, base, dir) = serve_store("psrequests", &[]).await;
    {
        let mut manager = state.0.manager.lock().await;
        let mut idle = running_model_fixture(None, Duration::ZERO, 0);
        idle.parallel_slots = Some(4);
        manager.running.insert("idle".into(), idle);
        let mut busy = running_model_fixture(None, Duration::ZERO, 7);
        busy.parallel_slots = Some(4);
        manager.running.insert("busy".into(), busy);
        let unknown_slots = running_model_fixture(None, Duration::ZERO, 2);
        manager
            .running
            .insert("unknown-slots".into(), unknown_slots);
    }
    let (status, ps) = get_json(&base, "/api/ps").await;
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status, StatusCode::OK);
    let row = |name: &str| {
        ps["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == name)
            .unwrap()
    };
    let idle = row("idle");
    assert_eq!(idle["in_flight"], 0);
    assert_eq!(idle["slots"], 4);
    let busy = row("busy");
    assert_eq!(busy["in_flight"], 7);
    assert_eq!(busy["slots"], 4);
    let unknown_slots = row("unknown-slots");
    assert_eq!(unknown_slots["in_flight"], 2);
    assert_eq!(unknown_slots.get("slots"), None);
}

/// Before anything is loaded, which is when a client discovers models, the
/// trained context comes from the GGUF header and a text model says what it
/// reads. No header means no context; a model that does not generate text
/// has no modalities.
#[tokio::test]
async fn v1_models_carries_the_trained_context_of_models_that_are_not_loaded() {
    let (_, base, dir) = serve_store(
        "v1models",
        &[
            ("modelstext", GGUF_V3, "model.gguf", gguf_bytes(&[])),
            (
                "modelsembed",
                GGUF_V3,
                "model.gguf",
                gguf_bytes(&[("llama.pooling_type", 1)]),
            ),
            (
                "modelsst",
                "application/vnd.cncf.model.weight.v1.tar",
                "model.safetensors",
                b"weights".to_vec(),
            ),
        ],
    )
    .await;
    let (status, v) = get_json(&base, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let _ = std::fs::remove_dir_all(&dir);

    let text = listed(&v, "modelstext");
    assert_eq!(
        text["meta"],
        serde_json::json!({ "n_ctx": 4096, "n_ctx_train": 4096 })
    );
    assert_eq!(
        text["architecture"],
        serde_json::json!({ "input_modalities": ["text"], "output_modalities": ["text"] })
    );
    assert_eq!(text["status"]["value"], "unloaded");
    assert_eq!(text["context_length"], 4096);

    let embed = listed(&v, "modelsembed");
    assert_eq!(
        embed["meta"],
        serde_json::json!({ "n_ctx": 4096, "n_ctx_train": 4096 })
    );
    assert_eq!(embed.get("architecture"), None);
    assert_eq!(embed["context_length"], 4096);

    let st = listed(&v, "modelsst");
    assert_eq!(st.get("meta"), None);
    assert_eq!(st.get("context_length"), None);
    assert_eq!(
        st["architecture"]["input_modalities"],
        serde_json::json!(["text"])
    );
}

/// An unloaded model's `meta.n_ctx` is the per-slot context a llama-server
/// load would report (llmmanorg/llmman#733); a media model has none.
#[tokio::test]
async fn v1_models_reports_the_context_an_unloaded_model_would_start_with() {
    let dir = fresh_store_dir("v1startctx");
    let store = OciStore::open(&dir).unwrap();
    store_one_model(&store, "text", GGUF_V3, "model.gguf", &gguf_bytes(&[]));
    let embed = gguf_bytes(&[("llama.pooling_type", 1)]);
    store_one_model(&store, "embed", GGUF_V3, "model.gguf", &embed);
    let image = br#"{"config":{"capabilities":{"outputTypes":["image"]}}}"#;
    store_one_model_with_config(
        &store,
        "image",
        GGUF_V3,
        "model.gguf",
        &gguf_bytes(&[]),
        image,
    );

    // (LLMMAN_CONTEXT_LENGTH, explicitly set, LLMMAN_NUM_PARALLEL,
    // LLMMAN_EMBEDDING_CONTEXT_LENGTH) -> (text, embedding), for the
    // fixture's trained context of 4096.
    let cases = [
        ((Some(DEFAULT_CTX_SIZE), false, None, None), (4096, 4096)),
        ((Some(DEFAULT_CTX_SIZE), false, Some(4), None), (4096, 4096)),
        ((Some(2048), true, None, None), (2048, 2048)),
        ((Some(65536), true, None, None), (4096, 4096)),
        ((Some(0), true, None, None), (4096, 4096)),
        // 0 is the trained context split across the slots; an embedding
        // model's 0 becomes the trained context before the slots scale it.
        ((Some(0), true, Some(2), None), (2048, 4096)),
        ((Some(2048), true, Some(4), None), (2048, 2048)),
        // The embedding variable moves only embedding models.
        (
            (Some(DEFAULT_CTX_SIZE), false, None, Some(512)),
            (4096, 512),
        ),
        ((Some(2048), true, None, Some(512)), (2048, 512)),
        ((Some(2048), true, None, Some(65536)), (2048, 4096)),
        ((Some(2048), true, None, Some(0)), (2048, 4096)),
    ];
    for ((ctx_size, explicit, num_parallel, embedding_ctx), (text, embedding)) in cases {
        let mut inner = test_inner(dir.clone());
        inner.ctx_size = ctx_size;
        inner.ctx_size_explicit = explicit;
        inner.num_parallel = num_parallel;
        inner.embedding_ctx_size = embedding_ctx;
        let base = serve_router(AppState(Arc::new(inner))).await;
        let (_, v) = get_json(&base, "/v1/models").await;
        let case = format!(
            "ctx_size {ctx_size:?} ({explicit}), num_parallel {num_parallel:?}, \
             embedding {embedding_ctx:?}"
        );
        assert_eq!(listed(&v, "text")["meta"]["n_ctx"], text, "{case}");
        assert_eq!(listed(&v, "text")["context_length"], text, "{case}");
        assert_eq!(listed(&v, "embed")["meta"]["n_ctx"], embedding, "{case}");
        assert_eq!(listed(&v, "embed")["context_length"], embedding, "{case}");
        assert_eq!(listed(&v, "image")["meta"].get("n_ctx"), None, "{case}");
        assert_eq!(listed(&v, "image").get("context_length"), None, "{case}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Take the same snapshot as a real load, with a known fallback window.
async fn loaded_with_facts(
    state: &AppState,
    engine: Engine,
    port: u16,
    media: bool,
) -> RunningModel {
    let (context_window, facts) =
        resolve_model_facts(&state.0.client, engine, media, port, Some(2_048)).await;
    RunningModel {
        port,
        media,
        context_window,
        model_facts: Arc::new(facts),
        ..running_model_fixture_with_engine(engine, None)
    }
}

/// A new load replaces the snapshot. Listing never asks the backend, even
/// when it gave no window at load time.
#[tokio::test]
async fn v1_models_probes_once_per_load_and_never_while_listing() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let app = Router::new().route(
        "/v1/models",
        get(move || {
            let window = [4096, 0, 8192]
                .get(seen.fetch_add(1, Ordering::SeqCst))
                .copied();
            async move { Json(serde_json::json!({"data": [{"context_length": window}]})) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let (state, base, dir) = serve_store(
        "snapshot",
        &[("snapshot", GGUF_V3, "model.gguf", gguf_bytes(&[]))],
    )
    .await;
    let key = running_key(&state, "docker.io/ai/snapshot:latest");
    for (count, reported) in [(1, Some(4096)), (2, None), (3, Some(8192))] {
        let loaded = loaded_with_facts(&state, Engine::Ds4, port, false).await;
        assert_eq!(loaded.context_window, reported.or(Some(2048)));
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert(key.clone(), loaded);
        assert_eq!(calls.load(Ordering::SeqCst), count);
        for _ in 0..2 {
            let (_, v) = get_json(&base, "/v1/models").await;
            let row = listed(&v, "snapshot");
            assert_eq!(row["status"]["value"], "loaded");
            assert_eq!(
                row.get("context_length"),
                reported.map(serde_json::Value::from).as_ref()
            );
            assert_eq!(calls.load(Ordering::SeqCst), count);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A loaded backend's own facts win. One that does not answer, or a diffusion
/// worker, reports no window, whatever its load recorded.
#[tokio::test]
async fn v1_models_prefers_what_a_loaded_backend_reports() {
    let live = serde_json::json!({
        "data": [{
            "id": "/blobs/sha256/abc",
            "meta": { "n_ctx": 32768, "n_ctx_train": 262144 },
            "architecture": { "input_modalities": ["text", "image"], "output_modalities": ["text"] },
        }]
    });
    let older = serde_json::json!({ "data": [{ "meta": { "n_ctx": 8192 } }] });
    // Only llama-server's `meta` is read.
    let vllm = serde_json::json!({ "data": [{ "max_model_len": 16384, "meta": { "n_ctx": 1 } }] });
    let sglang = serde_json::json!({ "data": [{ "max_model_len": 12288 }] });
    let ds4 = serde_json::json!({ "data": [{ "context_length": 6144 }] });
    // Even a plausible reply from a diffusion worker is ignored.
    let media = live.clone();
    // Bound but never served, so the port cannot be taken by another test:
    // the probe times out.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_port = silent.local_addr().unwrap().port();

    let models: Vec<_> = ["full", "older", "vllm", "sglang", "ds4", "dead", "media"]
        .into_iter()
        .map(|name| (name, GGUF_V3, "model.gguf", gguf_bytes(&[])))
        .collect();
    let (state, base, dir) = serve_store("v1live", &models).await;
    for (name, engine, port) in [
        (
            "full",
            Engine::LlamaServer,
            mock_llama_server(&[("/v1/models", live.clone())]).await,
        ),
        (
            "older",
            Engine::LlamaServer,
            mock_llama_server(&[("/v1/models", older)]).await,
        ),
        (
            "vllm",
            Engine::Vllm,
            mock_llama_server(&[("/v1/models", vllm)]).await,
        ),
        (
            "sglang",
            Engine::Sglang,
            mock_llama_server(&[("/v1/models", sglang)]).await,
        ),
        (
            "ds4",
            Engine::Ds4,
            mock_llama_server(&[("/v1/models", ds4)]).await,
        ),
        ("dead", Engine::Vllm, dead_port),
        (
            "media",
            Engine::LlamaServer,
            mock_llama_server(&[("/v1/models", media)]).await,
        ),
    ] {
        let loaded = loaded_with_facts(&state, engine, port, name == "media").await;
        let key = running_key(&state, &format!("docker.io/ai/{name}:latest"));
        state.0.manager.lock().await.running.insert(key, loaded);
    }
    let (_, v) = get_json(&base, "/v1/models").await;
    drop(silent);
    let _ = std::fs::remove_dir_all(&dir);

    let full = listed(&v, "full");
    assert_eq!(full["status"]["value"], "loaded");
    assert_eq!(full["meta"], live["data"][0]["meta"]);
    assert_eq!(full["architecture"], live["data"][0]["architecture"]);
    assert_eq!(full["id"], "docker.io/ai/full:latest");
    assert_eq!(full["context_length"], 32768);

    let older = listed(&v, "older");
    assert_eq!(older["meta"], serde_json::json!({ "n_ctx": 8192 }));
    assert_eq!(older["context_length"], 8192);
    assert_eq!(
        older["architecture"]["input_modalities"],
        serde_json::json!(["text"])
    );

    for (name, window) in [("vllm", 16_384), ("sglang", 12_288), ("ds4", 6_144)] {
        let entry = listed(&v, name);
        assert_eq!(entry["status"]["value"], "loaded", "{name}");
        assert_eq!(
            entry["meta"],
            serde_json::json!({ "n_ctx_train": 4096 }),
            "{name}"
        );
        assert_eq!(entry["context_length"], window, "{name}");
    }
    for name in ["dead", "media"] {
        assert_eq!(listed(&v, name)["status"]["value"], "loaded", "{name}");
        assert_eq!(listed(&v, name).get("context_length"), None, "{name}");
    }
}

/// A model loaded by digest is registered under the digest-named reference;
/// its tag reaches it, as in `ensure_model`, for `/props` and the list.
#[tokio::test]
async fn a_model_loaded_by_digest_is_found_through_its_tag() {
    let props = serde_json::json!({ "total_slots": 4 });
    let live = serde_json::json!({ "data": [{ "meta": { "n_ctx": 65536 } }] });
    let port = mock_llama_server(&[("/props", props.clone()), ("/v1/models", live)]).await;
    let (state, base, dir) = serve_store(
        "bydigest",
        &[("bydigest", GGUF_V3, "model.gguf", gguf_bytes(&[]))],
    )
    .await;
    let digest = OciStore::open(&dir)
        .unwrap()
        .find("docker.io/ai/bydigest:latest")
        .unwrap()
        .digest;
    let mut loaded = loaded_with_facts(&state, Engine::LlamaServer, port, false).await;
    loaded.digest = digest.clone();
    let key = format!("docker.io/ai/bydigest@{digest}");
    state.0.manager.lock().await.running.insert(key, loaded);

    let (status, v) = get_json(&base, "/props?model=bydigest").await;
    assert_eq!((status, &v), (StatusCode::OK, &props));
    let (_, v) = get_json(&base, "/v1/models").await;
    let entry = listed(&v, "bydigest");
    assert_eq!(entry["status"]["value"], "loaded");
    assert_eq!(entry["meta"], serde_json::json!({ "n_ctx": 65536 }));
    assert_eq!(entry["context_length"], 65536);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A model loaded only on a peer is listed with the peer's live facts, and
/// without this daemon's predicted `n_ctx` when the peer reports no `meta`;
/// one also loaded here keeps its own.
#[tokio::test]
async fn v1_models_takes_a_peers_live_facts_for_a_model_loaded_only_there() {
    let peer_row = |name: &str, n_ctx: u64| {
        serde_json::json!({
            "id": format!("docker.io/ai/{name}:latest"), "object": "model",
            "status": { "value": "loaded" },
            "meta": { "n_ctx": n_ctx },
            "architecture": { "input_modalities": ["text", "image"] },
        })
    };
    let metaless = serde_json::json!({
        "id": "docker.io/ai/metaless:latest", "object": "model",
        "status": { "value": "loaded" },
    });
    let windowed = serde_json::json!({
        "id": "docker.io/ai/windowed:latest", "object": "model",
        "status": { "value": "loaded" },
        "context_length": 444,
    });
    let peer = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({
            "data": [peer_row("remote", 111), peer_row("local", 222), metaless, windowed],
        }),
    )])
    .await;
    let own = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{ "meta": { "n_ctx": 333 } }] }),
    )])
    .await;
    let dir = fresh_store_dir("peerfacts");
    let store = OciStore::open(&dir).unwrap();
    for name in ["remote", "local", "metaless", "windowed"] {
        store_one_model(&store, name, GGUF_V3, "model.gguf", &gguf_bytes(&[]));
    }
    let mut inner = test_inner(dir.clone());
    inner.peers = vec![format!("http://127.0.0.1:{peer}")];
    let state = AppState(Arc::new(inner));
    let local = loaded_with_facts(&state, Engine::LlamaServer, own, false).await;
    let key = running_key(&state, "docker.io/ai/local:latest");
    state.0.manager.lock().await.running.insert(key, local);
    let base = serve_router(state).await;
    let (_, v) = get_json(&base, "/v1/models").await;
    let _ = std::fs::remove_dir_all(&dir);

    let remote = listed(&v, "remote");
    assert_eq!(remote["status"]["value"], "loaded");
    assert_eq!(remote["meta"], serde_json::json!({ "n_ctx": 111 }));
    assert_eq!(remote["context_length"], 111);
    assert_eq!(
        remote["architecture"]["input_modalities"],
        serde_json::json!(["text", "image"])
    );
    assert_eq!(
        listed(&v, "local")["meta"],
        serde_json::json!({ "n_ctx": 333 })
    );
    assert_eq!(listed(&v, "local")["context_length"], 333);
    let metaless = listed(&v, "metaless");
    assert_eq!(metaless["status"]["value"], "loaded");
    assert_eq!(metaless["meta"], serde_json::json!({ "n_ctx_train": 4096 }));
    assert_eq!(metaless.get("context_length"), None);
    let windowed = listed(&v, "windowed");
    assert_eq!(windowed["meta"], serde_json::json!({ "n_ctx_train": 4096 }));
    assert_eq!(windowed["context_length"], 444);
}

/// One peer's predicted window gives way to another's load, which an older
/// daemon sends without `context_length`.
#[tokio::test]
async fn v1_models_drops_a_peers_predicted_window_for_anothers_load() {
    let id = "docker.io/ai/elsewhere:latest";
    let predicting = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{
            "id": id, "status": { "value": "unloaded" },
            "meta": { "n_ctx": 999 }, "context_length": 999,
        }] }),
    )])
    .await;
    let loading = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{
            "id": id, "status": { "value": "loaded" }, "meta": { "n_ctx": 555 },
        }] }),
    )])
    .await;
    let dir = fresh_store_dir("peerwindow");
    let mut inner = test_inner(dir.clone());
    inner.peers = [predicting, loading]
        .map(|port| format!("http://127.0.0.1:{port}"))
        .to_vec();
    let base = serve_router(AppState(Arc::new(inner))).await;
    let (_, v) = get_json(&base, "/v1/models").await;
    let _ = std::fs::remove_dir_all(&dir);

    let elsewhere = listed(&v, "elsewhere");
    assert_eq!(elsewhere["status"]["value"], "loaded");
    assert_eq!(elsewhere["context_length"], 555);
}

/// A server answering every request with `body`: its port, and the paths it
/// was asked for.
async fn recording_server(body: serde_json::Value) -> (u16, Arc<StdMutex<Vec<String>>>) {
    let asked = Arc::new(StdMutex::new(Vec::new()));
    let recorded = asked.clone();
    let app = Router::new().fallback(move |uri: axum::http::Uri| {
        recorded.lock().unwrap().push(uri.path().to_string());
        let body = body.clone();
        async move { Json(body) }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, asked)
}

/// One model's row, under its reference or a short name, asking no backend and
/// leaving the other models' cached facts; a model the list does not hold is a
/// 404.
#[tokio::test]
async fn v1_models_retrieves_one_models_row() {
    // Distinct headers, so each has its own cached facts.
    let models = [
        ("one", GGUF_V3, "model.gguf", gguf_bytes(&[])),
        (
            "two",
            GGUF_V3,
            "model.gguf",
            gguf_bytes(&[("general.file_type", 15)]),
        ),
    ];
    let (state, base, dir) = serve_store("v1one", &models).await;
    let one = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{ "meta": { "n_ctx": 32768 } }] }),
    )])
    .await;
    let (two, two_asked) = recording_server(serde_json::json!({ "data": [] })).await;
    for (name, port) in [("one", one), ("two", two)] {
        let loaded = loaded_with_facts(&state, Engine::LlamaServer, port, false).await;
        let key = running_key(&state, &format!("docker.io/ai/{name}:latest"));
        state.0.manager.lock().await.running.insert(key, loaded);
    }
    get_json(&base, "/v1/models").await;
    assert_eq!(ollama::cached_model_facts(&dir), 2);
    two_asked.lock().unwrap().clear();

    for path in ["/v1/models/docker.io/ai/one:latest", "/v1/models/one"] {
        let (status, row) = get_json(&base, path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(row["id"], "docker.io/ai/one:latest", "{path}");
        assert_eq!(row["object"], "model", "{path}");
        assert_eq!(row["context_length"], 32768, "{path}");
    }
    assert!(two_asked.lock().unwrap().is_empty());
    assert_eq!(ollama::cached_model_facts(&dir), 2);

    for model in [
        "docker.io/ai/missing:latest",
        "llmman.provider/openai/gpt-5",
        "llmman.hybrid/docker.io/ai/one,anthropic/claude-sonnet-4-5",
    ] {
        let (status, body) = get_json(&base, &format!("/v1/models/{model}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{model}");
        assert_eq!(
            body["error"]["message"],
            format!("model '{model}' not found"),
            "{model}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn v1_models_hides_a_shadowed_tag_even_when_asked_by_digest() {
    let (state, _mount) = mounted_state("stored");
    let store = OciStore::open(&state.0.store_path).unwrap();
    store_one_model(&store, "stored", GGUF_V3, "model.gguf", &gguf_bytes(&[]));
    let digest = store.find("docker.io/ai/stored:latest").unwrap().digest;
    let path = format!("/v1/models/docker.io/ai/stored@{digest}");

    let unmounted = serve_router(test_state_at(state.0.store_path.clone())).await;
    assert_eq!(get_json(&unmounted, &path).await.0, StatusCode::OK);

    let base = serve_router(state.clone()).await;
    assert_eq!(get_json(&base, &path).await.0, StatusCode::NOT_FOUND);
    let (status, row) = get_json(&base, "/v1/models/stored").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(row["id"], "stored");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn v1_models_reports_a_corrupt_pointer_unless_a_mount_shadows_it() {
    let (state, _mount) = mounted_state("broken");
    store_safetensors(&state, "broken");
    let path =
        crate::storage::oci::manifest_ref_path(&state.0.store_path, "docker.io/ai/broken:latest");
    std::fs::write(path, b"not json").unwrap();

    let (peer, asked) =
        recording_server(serde_json::json!({"id": "docker.io/ai/broken:latest"})).await;
    let mut inner = test_inner(state.0.store_path.clone());
    inner.peers = vec![format!("http://127.0.0.1:{peer}")];
    let base = serve_router(AppState(Arc::new(inner))).await;
    let route = "/v1/models/docker.io/ai/broken:latest";
    assert_eq!(
        get_json(&base, route).await.0,
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert!(asked.lock().unwrap().is_empty());

    let mounted = serve_router(state.clone()).await;
    let (status, row) = get_json(&mounted, route).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(row["id"], "broken");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

/// Peers are asked for one model only when it is not loaded here, the one
/// case their rows can change.
#[tokio::test]
async fn v1_models_asks_peers_for_one_model_only_when_it_is_not_loaded_here() {
    let (peer, peer_asked) = recording_server(serde_json::json!({
        "id": "docker.io/ai/elsewhere:latest", "object": "model",
        "status": { "value": "loaded" }, "meta": { "n_ctx": 555 },
    }))
    .await;
    let own = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{ "meta": { "n_ctx": 333 } }] }),
    )])
    .await;
    let dir = fresh_store_dir("v1onepeer");
    let store = OciStore::open(&dir).unwrap();
    store_one_model(&store, "here", GGUF_V3, "model.gguf", &gguf_bytes(&[]));
    let mut inner = test_inner(dir.clone());
    inner.peers = vec![format!("http://127.0.0.1:{peer}")];
    let state = AppState(Arc::new(inner));
    let loaded = loaded_with_facts(&state, Engine::LlamaServer, own, false).await;
    let key = running_key(&state, "docker.io/ai/here:latest");
    state.0.manager.lock().await.running.insert(key, loaded);
    let base = serve_router(state).await;

    let (_, here) = get_json(&base, "/v1/models/docker.io/ai/here:latest").await;
    assert_eq!(here["context_length"], 333);
    assert!(peer_asked.lock().unwrap().is_empty());

    // Not held here, and never forwarded: paths, object-store and ModelScope
    // references, `..` traversals and a provider model.
    for model in [
        "%2F..%2F..%2F..%2Fllmman%2Fdevices",
        "%2Fmodels%2Fone.gguf",
        "s3%3A%2F%2Fbucket%2F..%2F..%2Fone",
        "gs://bucket/one",
        "ngc://org/one",
        "ms://org/one",
        "..%2F..%2Fapi%2Fps",
        "example.com%2F..%2F..%2Fapi%2Fps",
        "llmman.provider/openai/gpt-5",
    ] {
        let (status, _) = get_json(&base, &format!("/v1/models/{model}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{model}");
    }
    assert!(peer_asked.lock().unwrap().is_empty());

    let (status, elsewhere) = get_json(&base, "/v1/models/docker.io/ai/elsewhere:latest").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(elsewhere["status"]["value"], "loaded");
    assert_eq!(elsewhere["context_length"], 555);
    assert_eq!(
        *peer_asked.lock().unwrap(),
        ["/v1/models/docker.io%2Fai%2Felsewhere%3Alatest"]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A peer's row is returned for any spelling of the name asked for, a mount's
/// short ID included, and never for a digest the peer answers with a tag.
#[tokio::test]
async fn v1_models_takes_a_peers_row_only_under_the_name_asked_for() {
    let (other, other_asked) = recording_server(serde_json::json!({
        "id": "docker.io/ai/other:latest", "object": "model",
        "status": { "value": "loaded" }, "context_length": 555,
    }))
    .await;
    let (mounted, _) = recording_server(serde_json::json!({
        "id": "stored", "object": "model",
        "status": { "value": "loaded" }, "context_length": 777,
    }))
    .await;
    let dir = fresh_store_dir("v1peerid");
    let mut inner = test_inner(dir.clone());
    inner.peers = [other, mounted]
        .map(|port| format!("http://127.0.0.1:{port}"))
        .to_vec();
    let base = serve_router(AppState(Arc::new(inner))).await;

    for (model, window) in [
        ("docker.io/ai/other:latest", 555),
        ("other", 555),
        ("stored", 777),
        ("docker.io/ai/stored:latest", 777),
    ] {
        let (status, row) = get_json(&base, &format!("/v1/models/{model}")).await;
        assert_eq!(status, StatusCode::OK, "{model}");
        assert_eq!(row["context_length"], window, "{model}");
    }
    let digest = format!("docker.io/ai/other@sha256:{}", "a".repeat(64));
    for model in ["docker.io/ai/elsewhere:latest", digest.as_str()] {
        let (status, _) = get_json(&base, &format!("/v1/models/{model}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{model}");
    }
    assert_eq!(other_asked.lock().unwrap().len(), 6);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A peer's row answers a digest the peer holds under that digest's name, but
/// not one it holds under a tag.
#[tokio::test]
async fn v1_models_takes_a_peers_digest_named_row_for_that_digest() {
    let (_, peer, peer_dir) = serve_store(
        "v1peerdigest",
        &[("bydigest", GGUF_V3, "model.gguf", gguf_bytes(&[]))],
    )
    .await;
    let store = OciStore::open(&peer_dir).unwrap();
    let tag = "docker.io/ai/bydigest:latest";
    let desc = store.find(tag).unwrap();
    let digest_ref = format!("docker.io/ai/bydigest@{}", desc.digest);
    // As a pull by digest stores it.
    store.tag(desc.clone(), &digest_ref).unwrap();
    assert!(store.remove_exact(tag).unwrap());

    let dir = fresh_store_dir("v1peerdigestfront");
    let mut inner = test_inner(dir.clone());
    inner.peers = vec![peer.clone()];
    let base = serve_router(AppState(Arc::new(inner))).await;
    let path = format!("/v1/models/{digest_ref}");

    let (status, row) = get_json(&base, &path).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(row["id"], digest_ref.as_str());

    store.tag(desc, tag).unwrap();
    assert!(store.remove_exact(&digest_ref).unwrap());
    let (status, row) = get_json(&peer, &path).await;
    assert_eq!((status, &row["id"]), (StatusCode::OK, &tag.into()));
    let (status, _) = get_json(&base, &path).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&peer_dir);
}

/// A listed path, object-store or ModelScope ID is retrievable, and no peer is
/// asked about it.
#[tokio::test]
async fn v1_models_retrieves_a_locally_held_model_under_any_listed_id() {
    let (peer, asked) = recording_server(serde_json::json!({ "data": [] })).await;
    let dir = fresh_store_dir("v1opaque");
    let store = OciStore::open(&dir).unwrap();
    store_one_model(&store, "one", GGUF_V3, "model.gguf", &gguf_bytes(&[]));
    let desc = store.find("docker.io/ai/one:latest").unwrap();
    let opaque = ["/models/one.gguf", "s3://bucket/a/../one", "ms://org/one"];
    for reference in opaque {
        store.tag(desc.clone(), reference).unwrap();
    }
    let mut inner = test_inner(dir.clone());
    inner.peers = vec![format!("http://127.0.0.1:{peer}")];
    let base = serve_router(AppState(Arc::new(inner))).await;

    let (_, list) = get_json(&base, "/v1/models").await;
    let rows = list["data"].as_array().unwrap().clone();
    asked.lock().unwrap().clear();
    for reference in opaque {
        let row = rows
            .iter()
            .find(|row| row["id"] == reference)
            .unwrap_or_else(|| panic!("{reference} not listed: {list}"));
        let path = crate::daemon::model_path(reference);
        let (status, got) = get_json(&base, &path).await;
        assert_eq!(status, StatusCode::OK, "{reference}");
        assert_eq!(&got, row, "{reference}");
    }
    assert!(asked.lock().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Hugging Face revision stays one segment from the client through the peer.
#[tokio::test]
async fn v1_models_forwards_a_hugging_face_revision_as_one_segment() {
    let (peer, asked) = recording_server(serde_json::json!({
        "id": "hf.co/org/model@main", "object": "model", "context_length": 8192,
    }))
    .await;
    let dir = fresh_store_dir("v1hfpeer");
    let mut inner = test_inner(dir.clone());
    inner.peers = vec![format!("http://127.0.0.1:{peer}")];
    let base = serve_router(AppState(Arc::new(inner))).await;
    let windows = tokio::task::spawn_blocking(move || {
        ["hf.co/org/model@main", "hf://org/model@main"]
            .map(|model| crate::daemon::listed_context_length_at(&base, model))
    })
    .await
    .unwrap();
    // Pool would look `hf://` up under that ID, not the row's `hf.co/` one.
    assert_eq!(windows, [Some(8192), None]);
    assert_eq!(
        *asked.lock().unwrap(),
        ["/v1/models/hf.co%2Forg%2Fmodel%40main"; 2]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn launch_uses_a_listed_digest_window_only_for_the_same_digest() {
    let pinned = format!("docker.io/ai/one@sha256:{}", "a".repeat(64));
    let other = format!("docker.io/ai/one@sha256:{}", "b".repeat(64));
    let (port, _) = recording_server(serde_json::json!({
        "id": pinned, "object": "model", "context_length": 8192,
    }))
    .await;
    tokio::task::spawn_blocking(move || {
        let origin = format!("http://127.0.0.1:{port}");
        let window = |model| crate::daemon::listed_context_length_at(&origin, model);
        assert_eq!(window(&pinned), Some(8192));
        assert_eq!(window(&other), None);
    })
    .await
    .unwrap();
}

/// What `llmman launch` reads through the daemon client: a loaded model's
/// window, and none for a row without one or a model not listed.
#[tokio::test]
async fn launch_reads_one_models_window_from_its_row() {
    let models = [
        ("windowed", GGUF_V3, "model.gguf", gguf_bytes(&[])),
        (
            "unwindowed",
            "application/vnd.cncf.model.weight.v1.tar",
            "model.safetensors",
            b"weights".to_vec(),
        ),
    ];
    let (state, base, dir) = serve_store("v1launch", &models).await;
    let port = mock_llama_server(&[(
        "/v1/models",
        serde_json::json!({ "data": [{ "meta": { "n_ctx": 32768 } }] }),
    )])
    .await;
    let loaded = loaded_with_facts(&state, Engine::LlamaServer, port, false).await;
    let key = running_key(&state, "docker.io/ai/windowed:latest");
    state.0.manager.lock().await.running.insert(key, loaded);
    let window = |model: &str| {
        let base = base.clone();
        let model = model.to_owned();
        tokio::task::spawn_blocking(move || crate::daemon::listed_context_length_at(&base, &model))
    };

    for model in ["docker.io/ai/windowed:latest", "docker.io/ai/windowed"] {
        assert_eq!(window(model).await.unwrap(), Some(32_768), "{model}");
    }

    // Retrieval resolves the digest to a tag, but Pool keeps the digest as
    // its model ID and needs the launcher's fallback window.
    let digest = OciStore::open(&dir)
        .unwrap()
        .find("docker.io/ai/windowed:latest")
        .unwrap()
        .digest;
    let pinned = format!("docker.io/ai/windowed@{digest}");
    let (status, row) = get_json(&base, &format!("/v1/models/{pinned}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(row["id"], "docker.io/ai/windowed:latest");
    assert_eq!(row["context_length"], 32_768);
    assert_eq!(window(&pinned).await.unwrap(), None);

    for model in [
        "docker.io/ai/unwindowed:latest",
        "docker.io/ai/missing:latest",
        "llmman.provider/openai/gpt-5",
    ] {
        assert_eq!(window(model).await.unwrap(), None, "{model}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `/api/tags` reports what `/api/show` does for the same model. The GGUF is
/// read once and kept by digest, and forgotten when the store drops it.
#[tokio::test]
async fn handle_tags_reports_the_family_size_and_quantization_of_each_gguf() {
    // file_type 15 is Q4_K_M while the fixture's lone tensor is Q4_K, so the
    // assertion says which of the two sources won.
    let (state, _, dir) = serve_store(
        "tagsdetails",
        &[
            (
                "tagsmeta",
                GGUF_V3,
                "model.gguf",
                gguf_bytes(&[("general.file_type", 15)]),
            ),
            (
                "tagsnoheader",
                "application/vnd.cncf.model.weight.v1.tar",
                "model.safetensors",
                b"weights".to_vec(),
            ),
        ],
    )
    .await;
    let tags = |state: AppState| async move {
        let resp = handle_tags(State(state), HeaderMap::new())
            .await
            .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        serde_json::from_slice::<serde_json::Value>(&body_bytes(resp).await).unwrap()
    };
    let details = |v: &serde_json::Value, name: &str| {
        v["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == format!("docker.io/ai/{name}:latest"))
            .unwrap_or_else(|| panic!("{name} not listed: {v}"))["details"]
            .clone()
    };

    let first = tags(state.clone()).await;
    let gguf = details(&first, "tagsmeta");
    assert_eq!(
        gguf,
        serde_json::json!({
            "parent_model": "",
            "format": "gguf",
            "family": "llama",
            "families": ["llama"],
            "parameter_size": "32",
            "quantization_level": "Q4_K_M",
        })
    );
    // No header to read: empty, not a guess, and not kept.
    let st = details(&first, "tagsnoheader");
    assert_eq!(
        (
            &st["format"],
            &st["family"],
            &st["families"],
            &st["parameter_size"]
        ),
        (
            &"safetensors".into(),
            &"".into(),
            &serde_json::json!([]),
            &"".into()
        )
    );
    assert_eq!(ollama::cached_model_facts(&dir), 1);

    // With the GGUF gone from disk the answer is the same: it was kept.
    for entry in std::fs::read_dir(dir.join("blobs").join("sha256")).unwrap() {
        let path = entry.unwrap().path();
        if std::fs::read(&path).unwrap().starts_with(b"GGUF") {
            std::fs::remove_file(&path).unwrap();
        }
    }
    assert_eq!(details(&tags(state.clone()).await, "tagsmeta"), gguf);

    OciStore::open(&dir)
        .unwrap()
        .remove("docker.io/ai/tagsmeta:latest")
        .unwrap();
    tags(state).await;
    assert_eq!(ollama::cached_model_facts(&dir), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--pull-only` after the runtime resolved, over the matrix the review
/// rounds hit: a local llama.cpp does nothing more and never classifies
/// the model, so an unstored model is fine under `bin`, `path`, and
/// `auto` landing local; a container engine classifies, and only there a
/// classification error surfaces.
#[test]
fn pull_only_step_classifies_only_after_a_container_engine_was_picked() {
    use crate::container::{ContainerEngine, ContainerManager};
    use runtime::{Resolved, Runtime};

    let local = Resolved::Local {
        source: Runtime::Bin,
        bin: std::path::PathBuf::from("/tmp/llama-server"),
    };
    let container = Resolved::Container(ContainerManager::Docker);
    let unstored = || anyhow::bail!("--pull-only: pull first");

    assert_eq!(
        pull_only_step(&local, unstored).unwrap(),
        PullOnlyStep::Done
    );
    assert_eq!(
        pull_only_step(&local, || panic!("a local answer never classifies")).unwrap(),
        PullOnlyStep::Done
    );
    assert!(pull_only_step(&container, unstored)
        .unwrap_err()
        .to_string()
        .contains("pull first"));
    assert_eq!(
        pull_only_step(&container, || Ok(ContainerEngine::Speech)).unwrap(),
        PullOnlyStep::ResolveCpuOnly
    );
    assert_eq!(
        pull_only_step(&container, || Ok(ContainerEngine::LlamaServer)).unwrap(),
        PullOnlyStep::Done
    );
    assert_eq!(
        pull_only_step(&container, || Ok(ContainerEngine::Vllm)).unwrap(),
        PullOnlyStep::PullEngine(ContainerEngine::Vllm)
    );
    assert_eq!(
        pull_only_step(&container, || Ok(ContainerEngine::Sglang)).unwrap(),
        PullOnlyStep::PullEngine(ContainerEngine::Sglang)
    );
}

#[test]
fn pull_only_rejects_stored_openvino_while_leaving_unstored_and_servable_alone() {
    let dir = tempfile::tempdir().unwrap();
    let missing_store = dir.path().join("missing-store");
    reject_stored_openvino_for_pull_only(&missing_store, Some("docker.io/test/missing:v1"))
        .unwrap();
    assert!(!missing_store.exists());

    let store_path = dir.path().join("store");
    let store = OciStore::open(&store_path).unwrap();

    // Unstored reference is left alone (native runtime warms llama.cpp;
    // container runtime reports "pull first" in pull_only_engine).
    reject_stored_openvino_for_pull_only(&store_path, Some("docker.io/test/not-pulled:v1"))
        .unwrap();
    reject_stored_openvino_for_pull_only(&store_path, None).unwrap();
    reject_stored_openvino_for_pull_only(
        &store_path,
        Some("llmman.provider/anthropic/claude-sonnet-4"),
    )
    .unwrap();

    // Stored safetensors model passes.
    let st_src = tempfile::tempdir().unwrap();
    std::fs::write(st_src.path().join("config.json"), b"{}").unwrap();
    std::fs::write(st_src.path().join("model.safetensors"), b"weights").unwrap();
    store
        .build(
            st_src.path(),
            "docker.io/test/st:v1",
            &Default::default(),
            true,
        )
        .unwrap();
    reject_stored_openvino_for_pull_only(&store_path, Some("docker.io/test/st:v1")).unwrap();

    // Stored OpenVINO IR model (direct or local half of a hybrid pair) is rejected.
    let ov_src = tempfile::tempdir().unwrap();
    std::fs::write(ov_src.path().join("openvino_model.xml"), b"<net/>").unwrap();
    std::fs::write(ov_src.path().join("openvino_model.bin"), b"ov-weights").unwrap();
    store
        .build(
            ov_src.path(),
            "docker.io/test/ov:v1",
            &Default::default(),
            true,
        )
        .unwrap();
    let err = reject_stored_openvino_for_pull_only(&store_path, Some("docker.io/test/ov:v1"))
        .unwrap_err();
    assert!(err.to_string().contains("OpenVINO IR"), "{err:#}");
    assert!(
        err.to_string()
            .contains("llmman resolve docker.io/test/ov:v1"),
        "{err:#}"
    );
    let hybrid_err = reject_stored_openvino_for_pull_only(
        &store_path,
        Some("llmman.hybrid/docker.io/test/ov:v1,anthropic/claude-sonnet-4"),
    )
    .unwrap_err();
    assert!(
        hybrid_err.to_string().contains("OpenVINO IR"),
        "{hybrid_err:#}"
    );
}

// -- LLMMAN_MODEL_DIRS: a model directory served in place ---------------------

/// `inner` with `name` mapped to `dir`.
fn with_mounted(mut inner: Inner, name: &str, dir: &Path) -> AppState {
    inner.mounted =
        mounted::MountedModels::parse(Some(&format!("{name}={}", dir.display()))).unwrap();
    AppState(Arc::new(inner))
}

/// A state mapping `name` to a safetensors directory of a config and weights.
fn mounted_state(name: &str) -> (AppState, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    std::fs::write(dir.path().join("model.safetensors"), b"weights").unwrap();
    let state = with_mounted(test_inner(fresh_store_dir("mounted")), name, dir.path());
    (state, dir)
}

async fn json_body(resp: Response) -> (StatusCode, serde_json::Value) {
    let status = resp.status();
    let body = body_bytes(resp).await;
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

/// `/api/tags` and `/v1/models` of `state`: the model rows of each.
async fn both_lists(state: &AppState) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    let rows = |v: &serde_json::Value, key: &str| v[key].as_array().unwrap().clone();
    let (status, tags) = json_body(
        handle_tags(State(state.clone()), HeaderMap::new())
            .await
            .into_response(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, models) = json_body(
        handle_openai_models(State(state.clone()), HeaderMap::new())
            .await
            .into_response(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    (rows(&tags, "models"), rows(&models, "data"))
}

fn store_safetensors(state: &AppState, name: &str) {
    store_one_model(
        &OciStore::open(&state.0.store_path).unwrap(),
        name,
        "application/vnd.cncf.model.weight.v1.tar",
        "model.safetensors",
        b"weights",
    );
}

async fn show_mounted(state: &AppState, name: &str) -> (StatusCode, serde_json::Value) {
    let resp = handle_show(
        State(state.clone()),
        Json(OllamaShowRequest {
            model: name.to_string(),
            name: None,
        }),
    )
    .await
    .into_response();
    json_body(resp).await
}

#[tokio::test]
async fn a_cached_document_does_not_turn_a_stored_model_into_an_embedder() {
    use crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW;

    let dir = tempfile::tempdir().unwrap();
    let mut state = test_state_at(dir.path().join("store"));
    Arc::get_mut(&mut state.0).unwrap().cache_path = dir.path().join("cache");
    let store = OciStore::open(&state.0.store_path).unwrap();
    let name = "docker.io/ai/generator:latest";
    store_one_model(
        &store,
        "generator",
        MEDIA_TYPE_MODEL_WEIGHT_RAW,
        "model.safetensors",
        b"w",
    );
    let mut manifest = store
        .read_manifest(&store.find(name).unwrap().digest)
        .unwrap();
    let mut doc = store
        .write_blob(
            "application/vnd.cncf.model.doc.v1.raw",
            br#"[{"type":"sentence_transformers.models.Pooling"}]"#,
        )
        .unwrap();
    doc.annotations = Some(HashMap::from([(
        "org.cncf.model.filepath".into(),
        "modules.json".into(),
    )]));
    manifest.layers.push(doc);
    store
        .tag(store.write_manifest(&manifest).unwrap(), name)
        .unwrap();
    assert_eq!(
        crate::modelpack::capabilities(&store, &manifest),
        ["completion"]
    );

    // `resolve --dir` also places docs in the cache used for serving.
    let tree =
        crate::modelpack::resolve_model_tree(store.root(), &state.0.cache_path, name).unwrap();
    assert!(tree.root.join("modules.json").is_file());
    let Err(err) = ensure_model_for(&state, name, None, LoadOptions::default(), Task::Infill).await
    else {
        panic!("infill needs llama-server");
    };
    assert_eq!(err.1, StatusCode::NOT_IMPLEMENTED, "{:#}", err.0);
    assert!(tree.root.join("modules.json").is_file());
}

#[tokio::test]
async fn a_mounted_safetensors_embedding_model_refuses_generation_before_loading() {
    let model = "mounted";
    let (mut state, dir) = mounted_state(model);
    std::fs::write(
        dir.path().join("modules.json"),
        br#"[{"type":"sentence_transformers.base.modules.transformer.Transformer"},
             {"type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"}]"#,
    )
    .unwrap();
    // Occupy the only slot. The model's own 400 must come before a capacity error.
    Arc::get_mut(&mut state.0).unwrap().max_loaded_models = 1;
    let key = running_key(&state, "docker.io/ai/busy");
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key, running_model_fixture(None, Duration::ZERO, 1));
    for task in [Task::Generate, Task::Infill] {
        let Err(err) = ensure_model_for(&state, model, None, LoadOptions::default(), task).await
        else {
            panic!("unexpected load");
        };
        assert_eq!(err.1, StatusCode::BAD_REQUEST, "{:#}", err.0);
        let message = err.0.to_string();
        assert!(
            message.contains("/v1/embeddings") && message.contains("/api/embed"),
            "{message}"
        );
    }
    let (status, shown) = show_mounted(&state, model).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(shown["capabilities"], serde_json::json!(["embedding"]));
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn a_mounted_decision_model_is_shown_as_one() {
    let (state, dir) = mounted_state("decider");
    let config = br#"{"architectures": ["NemotronForDecision"]}"#;
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    let (status, shown) = show_mounted(&state, "decider").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(shown["capabilities"], serde_json::json!(["decision"]));
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn a_mounted_model_is_listed_beside_the_stored_ones_on_both_lists() {
    let (state, _dir) = mounted_state("qwen3.8:27b-nvfp4");
    store_safetensors(&state, "stored");

    let (tags, models) = both_lists(&state).await;
    use std::collections::HashSet;
    let names: HashSet<&str> = tags.iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        HashSet::from(["qwen3.8:27b-nvfp4", "docker.io/ai/stored:latest"])
    );
    let row = tags.iter().find(|m| m["name"] == "qwen3.8:27b-nvfp4");
    let row = row.unwrap();
    assert_eq!(row["details"]["format"], "safetensors");
    assert_eq!(row["size"], 9);

    let ids: HashSet<&str> = models.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, names);
    let entry = models.iter().find(|m| m["id"] == "qwen3.8:27b-nvfp4");
    assert_eq!(entry.unwrap()["status"]["value"], "unloaded");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn a_mounted_model_shadows_the_stored_one_of_its_name_on_both_lists() {
    let (state, _dir) = mounted_state("stored");
    store_safetensors(&state, "stored");

    let (tags, models) = both_lists(&state).await;
    assert_eq!(tags.len(), 1, "{tags:?}");
    assert_eq!(tags[0]["name"], "stored");
    assert_eq!(tags[0]["size"], 9);
    assert_eq!(models.len(), 1, "{models:?}");
    assert_eq!(models[0]["id"], "stored");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn nothing_extra_is_listed_without_the_variable() {
    let state = test_state_at(fresh_store_dir("none"));
    let (tags, models) = both_lists(&state).await;
    assert!(tags.is_empty() && models.is_empty());
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn show_answers_for_a_mounted_model_under_any_spelling() {
    let (state, _dir) = mounted_state("qwen3.8:27b-nvfp4");
    for spelling in ["qwen3.8:27b-nvfp4", "docker.io/ai/qwen3.8:27b-nvfp4"] {
        let (status, body) = show_mounted(&state, spelling).await;
        assert_eq!(status, StatusCode::OK, "{spelling}");
        assert_eq!(body["details"]["format"], "safetensors");
        assert_eq!(body["capabilities"], serde_json::json!(["completion"]));
    }
}

/// A mounted GGUF reports what a stored one does: header details, the
/// projector's capabilities and the chat template's.
#[tokio::test]
async fn a_mounted_gguf_reports_its_header_projector_and_template() {
    let template = "{%- if tools %}{{- tools | tojson }}{%- endif %}\
                    {%- if enable_thinking %}<think>{%- endif %}";
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, path: PathBuf| {
        std::fs::copy(&path, dir.path().join(name)).unwrap();
        let _ = std::fs::remove_file(path);
    };
    write(
        "m.gguf",
        crate::gguf::write_test_gguf_with_strings(
            &[("general.file_type", 15)],
            &[("tokenizer.chat_template", template)],
        ),
    );
    // A projector that reads no images takes `vision` away.
    write("mmproj-F16.gguf", crate::gguf::write_test_gguf_with(&[]));
    let state = with_mounted(test_inner(fresh_store_dir("mounted-gguf")), "g", dir.path());

    let (tags, models) = both_lists(&state).await;
    assert_eq!(
        tags[0]["details"],
        serde_json::json!({
            "parent_model": "",
            "format": "gguf",
            "family": "llama",
            "families": ["llama"],
            "parameter_size": "32",
            "quantization_level": "Q4_K_M",
        })
    );
    assert_eq!(models[0]["meta"]["n_ctx_train"], 4096);

    let (status, body) = show_mounted(&state, "g").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["capabilities"],
        serde_json::json!(["completion", "tools", "thinking"])
    );
    assert_eq!(body["template"], template);
    assert_eq!(body["model_info"]["llama.context_length"], 4096);
    assert_eq!(body["details"]["quantization_level"], "Q4_K_M");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

/// Store operations are refused with a 400 that says why; the directory is untouched.
#[tokio::test]
async fn a_mounted_model_cannot_be_pulled_pushed_removed_copied_or_created_over() {
    let (state, dir) = mounted_state("qwen");
    let refused = |(status, body): (StatusCode, serde_json::Value), action: &str| {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {body}");
        let msg = body["error"].as_str().unwrap();
        assert!(
            msg.contains("qwen") && msg.contains("LLMMAN_MODEL_DIRS") && msg.contains(action),
            "{msg}"
        );
    };

    let resp = handle_pull(
        State(state.clone()),
        Json(ollama::OllamaPullRequest {
            model: "qwen".into(),
            name: String::new(),
            stream: None,
            hf_token: None,
        }),
    )
    .await
    .into_response();
    refused(json_body(resp).await, "pulled");

    let resp = handle_push(
        State(state.clone()),
        Json(ollama::OllamaPushRequest {
            model: "docker.io/ai/qwen:latest".into(),
            name: String::new(),
            stream: None,
        }),
    )
    .await
    .into_response();
    refused(json_body(resp).await, "pushed");

    let resp = handle_delete(
        State(state.clone()),
        Json(OllamaDeleteRequest {
            model: "qwen".into(),
            name: None,
        }),
    )
    .await
    .into_response();
    refused(json_body(resp).await, "removed");

    for (source, destination, action) in [
        ("qwen", "other", "copied"),
        ("other", "qwen:latest", "replaced by a copy"),
    ] {
        let resp = handle_copy(
            State(state.clone()),
            Json(OllamaCopyRequest {
                source: source.into(),
                destination: destination.into(),
            }),
        )
        .await
        .into_response();
        refused(json_body(resp).await, action);
    }

    let mut names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["config.json", "model.safetensors"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_mounted_model_unloads_like_a_stored_one_and_is_never_a_404() {
    let (state, _dir) = mounted_state("qwen");
    unload_model(&state, "docker.io/ai/qwen:latest")
        .await
        .expect("not loaded is a success, as for a stored model");
    state.0.manager.lock().await.running.insert(
        "qwen".into(),
        running_model_fixture(Some(DEFAULT_KEEP_ALIVE), Duration::ZERO, 0),
    );
    assert_eq!(running_key(&state, "qwen:latest"), "qwen");
    unload_model(&state, "qwen:latest").await.unwrap();
    assert!(state.0.manager.lock().await.running.is_empty());
}

/// The spawn fails, not a pull a stored model would start with. Only where the
/// engine is vLLM and absent: mlx and sglang are set up differently.
#[tokio::test(flavor = "multi_thread")]
async fn loading_a_mounted_model_goes_straight_to_the_engine() {
    let engine = safetensors_engine_from_env();
    if use_mlx_for_safetensors()
        || engine == SafetensorsEngine::Sglang
        || crate::find_on_path("vllm").is_some()
    {
        return;
    }
    let (state, _dir) = mounted_state("qwen");
    let err = ensure_model(&state, "qwen", None, None)
        .await
        .err()
        .expect("no vllm to start");
    let msg = format!("{:#}", err.0);
    assert!(msg.contains("vllm not found on PATH"), "{msg}");
    assert!(!msg.contains("pull"), "{msg}");
    assert!(OciStore::open(&state.0.store_path)
        .unwrap()
        .list()
        .unwrap()
        .is_empty());
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

/// A directory that is not a model is reported as such, not as a missing store entry.
#[tokio::test]
async fn a_directory_that_holds_no_model_fails_the_load_with_what_it_lacks() {
    let dir = tempfile::tempdir().unwrap();
    let state = with_mounted(test_inner(fresh_store_dir("empty-mount")), "m", dir.path());
    let err = ensure_model(&state, "m", None, None)
        .await
        .err()
        .expect("nothing to serve");
    let msg = format!("{:#}", err.0);
    assert!(
        msg.contains("resolve model m") && msg.contains("holds no model"),
        "{msg}"
    );
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

/// A peer that has the name loaded is not asked for a mounted model.
#[tokio::test]
async fn a_mounted_model_is_never_routed_to_a_peer() {
    let (origin, seen) = mock_peer(node(8 << 30, &["qwen"], &[])).await;
    let dir = tempfile::tempdir().unwrap();
    let state = with_mounted(inner_with_peers(vec![origin], 0), "qwen", dir.path());
    let err = ensure_model(&state, "qwen", Some(&HeaderMap::new()), None)
        .await
        .err()
        .expect("loaded here, from an empty directory");
    assert!(format!("{:#}", err.0).contains("holds no model"));
    assert!(seen.lock().await.is_empty());
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[tokio::test]
async fn split_gguf_reports_summed_parameter_size_in_tags_and_show_for_stored_and_mounted() {
    let shard0 = crate::gguf::test_split_primary_gguf_bytes(
        2,
        "llama",
        &[("llama.context_length", 4096), ("general.file_type", 15)],
        &[],
        &["blk.0.weight"],
    );
    let shard1 =
        crate::gguf::test_split_sibling_with_tensors(1, 2, &["blk.1.weight", "blk.2.weight"]);

    // 1. Stored 2-shard raw GGUF model.
    let store_dir = fresh_store_dir("split-param-size");
    let store = OciStore::open(&store_dir).unwrap();
    let mut d0 = store
        .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, &shard0)
        .unwrap();
    d0.annotations.get_or_insert_with(Default::default).insert(
        "org.cncf.model.filepath".to_string(),
        "model-00001-of-00002.gguf".to_string(),
    );
    let mut d1 = store
        .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, &shard1)
        .unwrap();
    d1.annotations.get_or_insert_with(Default::default).insert(
        "org.cncf.model.filepath".to_string(),
        "model-00002-of-00002.gguf".to_string(),
    );
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".to_string(),
        artifact_type: None,
        config,
        layers: vec![d1, d0],
        annotations: None,
    };
    let mdesc = store.write_manifest(&manifest).unwrap();
    store
        .tag(mdesc, "docker.io/ai/split-stored:latest")
        .unwrap();

    // 2. Mounted 2-shard GGUF directory.
    let mount_dir = tempfile::tempdir().unwrap();
    std::fs::write(mount_dir.path().join("model-00001-of-00002.gguf"), &shard0).unwrap();
    std::fs::write(mount_dir.path().join("model-00002-of-00002.gguf"), &shard1).unwrap();

    let state = with_mounted(
        test_inner(store_dir.clone()),
        "split-mounted",
        mount_dir.path(),
    );

    let (tags, _) = both_lists(&state).await;
    for name in ["docker.io/ai/split-stored:latest", "split-mounted"] {
        let entry = tags
            .iter()
            .find(|m| m["name"] == name)
            .unwrap_or_else(|| panic!("{name} not in tags: {tags:?}"));
        assert_eq!(entry["details"]["family"], "llama", "{name}");
        assert_eq!(entry["details"]["parameter_size"], "96", "{name}");
        assert_eq!(entry["details"]["quantization_level"], "Q4_K_M", "{name}");
    }

    for name in ["docker.io/ai/split-stored:latest", "split-mounted"] {
        let (status, body) = show_mounted(&state, name).await;
        assert_eq!(status, StatusCode::OK, "{name}");
        assert_eq!(body["details"]["family"], "llama", "{name}");
        assert_eq!(body["details"]["parameter_size"], "96", "{name}");
        assert_eq!(body["details"]["quantization_level"], "Q4_K_M", "{name}");
    }

    let _ = std::fs::remove_dir_all(&store_dir);
}

#[tokio::test]
async fn split_gguf_defers_facts_cache_until_gzip_weight_shard_extracted_and_keeps_mounted_sets_apart(
) {
    let shard0 = crate::gguf::test_split_primary_gguf_bytes(
        2,
        "llama",
        &[("llama.context_length", 4096), ("general.file_type", 15)],
        &[("tokenizer.chat_template", "{{ prompt }}")],
        &["blk.0.weight"],
    );
    let shard1 =
        crate::gguf::test_split_sibling_with_tensors(1, 2, &["blk.1.weight", "blk.2.weight"]);

    // Stored 2-shard model with shard 0 in an unextracted gzip layer and shard 1
    // as a raw GGUF blob: /api/tags must not cache partial facts from shard 1
    // alone, and once shard 0 is extracted it must report & cache full metadata.
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    {
        let mut builder = tar::Builder::new(&mut gzip);
        let mut header = tar::Header::new_gnu();
        header.set_size(shard0.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder
            .append_data(&mut header, "model-00001-of-00002.gguf", shard0.as_slice())
            .unwrap();
        builder.finish().unwrap();
    }
    let store_dir = fresh_store_dir("split-pending-cache");
    let store = OciStore::open(&store_dir).unwrap();
    let mut d0 = store
        .write_blob(
            "application/vnd.cncf.model.weight.v1.tar+gzip",
            &gzip.finish().unwrap(),
        )
        .unwrap();
    d0.annotations.get_or_insert_with(Default::default).insert(
        "org.cncf.model.filepath".to_string(),
        "model-00001-of-00002.gguf".to_string(),
    );
    let mut d1 = store
        .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, &shard1)
        .unwrap();
    d1.annotations.get_or_insert_with(Default::default).insert(
        "org.cncf.model.filepath".to_string(),
        "model-00002-of-00002.gguf".to_string(),
    );
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".to_string(),
        artifact_type: None,
        config,
        layers: vec![d0, d1],
        annotations: None,
    };
    let mdesc = store.write_manifest(&manifest).unwrap();
    store
        .tag(mdesc, "docker.io/ai/split-pending:latest")
        .unwrap();

    // Mounted directory holding two complete split sets (`alpha`: 32+32=64,
    // `beta`: 64+96=160): must report `alpha`'s 64 rather than mixing sets.
    let alpha1 = crate::gguf::test_split_sibling_gguf_bytes(1, 2);
    let beta0 = crate::gguf::test_split_primary_gguf_bytes(
        2,
        "qwen2",
        &[],
        &[],
        &["blk.0.weight", "blk.1.weight"],
    );
    let beta1 = crate::gguf::test_split_sibling_with_tensors(
        1,
        2,
        &["blk.2.weight", "blk.3.weight", "blk.4.weight"],
    );
    let mount_dir = tempfile::tempdir().unwrap();
    std::fs::write(mount_dir.path().join("alpha-00001-of-00002.gguf"), &shard0).unwrap();
    std::fs::write(mount_dir.path().join("alpha-00002-of-00002.gguf"), &alpha1).unwrap();
    std::fs::write(mount_dir.path().join("beta-00001-of-00002.gguf"), &beta0).unwrap();
    std::fs::write(mount_dir.path().join("beta-00002-of-00002.gguf"), &beta1).unwrap();

    let state = with_mounted(
        test_inner(store_dir.clone()),
        "two-split-sets",
        mount_dir.path(),
    );

    // Before shard 0 is extracted, facts must not be cached yet and /api/show
    // must not surface shard 1's keys as model_info.
    let (before_tags, _) = both_lists(&state).await;
    let pending = before_tags
        .iter()
        .find(|m| m["name"] == "docker.io/ai/split-pending:latest")
        .expect("pending model listed");
    assert_eq!(pending["details"]["family"], "");
    assert_eq!(pending["details"]["parameter_size"], "");
    assert_eq!(ollama::cached_model_facts(&store_dir), 0);
    let (status, show_pending) = show_mounted(&state, "docker.io/ai/split-pending:latest").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(show_pending["model_info"], serde_json::json!({}));
    assert_eq!(show_pending["details"]["family"], "");
    assert_eq!(show_pending["details"]["parameter_size"], "");

    // Mounted directory with two distinct split sets reports `alpha`'s 64.
    let mounted = before_tags
        .iter()
        .find(|m| m["name"] == "two-split-sets")
        .expect("mounted model listed");
    assert_eq!(mounted["details"]["family"], "llama");
    assert_eq!(mounted["details"]["parameter_size"], "64");
    let (status, show_body) = show_mounted(&state, "two-split-sets").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(show_body["details"]["family"], "llama");
    assert_eq!(show_body["details"]["parameter_size"], "64");

    // Extract shard 0 via resolve_model; subsequent /api/tags sees full facts and caches them.
    crate::modelpack::resolve_model(
        &state.0.store_path,
        &state.0.cache_path,
        "docker.io/ai/split-pending:latest",
    )
    .unwrap();
    let (after_tags, _) = both_lists(&state).await;
    let ready = after_tags
        .iter()
        .find(|m| m["name"] == "docker.io/ai/split-pending:latest")
        .expect("ready model listed");
    assert_eq!(ready["details"]["family"], "llama");
    assert_eq!(ready["details"]["parameter_size"], "96");
    assert_eq!(ready["details"]["quantization_level"], "Q4_K_M");
    assert_eq!(ollama::cached_model_facts(&store_dir), 1);

    let (status, show_ready) = show_mounted(&state, "docker.io/ai/split-pending:latest").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(show_ready["details"]["family"], "llama");
    assert_eq!(show_ready["details"]["parameter_size"], "96");
    assert_eq!(show_ready["template"], "{{ prompt }}");

    let _ = std::fs::remove_dir_all(&store_dir);
}

// -- BitTorrent pulls through /api/pull -------------------------------------------------

/// No public DHT lookups from a test. Never removed again: the tests share one
/// process, and a removal could land in another test's pull.
fn torrent_dht_off() {
    std::env::set_var("LLMMAN_TORRENT_DHT", "off");
}

/// POSTs `model` to `/api/pull` and returns the streamed JSON lines.
async fn api_pull(base: &str, model: &str) -> Vec<serde_json::Value> {
    let body = reqwest::Client::new()
        .post(format!("{base}/api/pull"))
        .json(&serde_json::json!({ "model": model }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    body.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// A magnet link's `&`, `?`, `=` and `%` survive JSON, the route and
/// `shortnames::resolve`; the pull ends as an ordinary stored model.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_pull_accepts_a_magnet_link_and_a_second_pull_is_a_cache_hit() {
    use crate::sources::torrent::tests::{magnet, make_torrent, model_dir, standard_files, Seeder};

    torrent_dht_off();
    let (_keep, root) = model_dir("api-pull", &standard_files());
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let store = tempfile::tempdir().unwrap();
    let base = serve_router(test_state_at(store.path().to_path_buf())).await;
    let link = format!(
        "{}&tr=udp%3A%2F%2Ftracker.invalid%3A1%2Fannounce%3Fa%3D1%26b%3D2",
        magnet(&hash, "API+Pull", seeder.addr)
    );
    let canonical = format!("torrent://{}/API-Pull", hash.hex());

    let lines = tokio::time::timeout(Duration::from_secs(90), api_pull(&base, &link))
        .await
        .expect("the pull ends");
    assert_eq!(lines.last().unwrap()["status"], "success", "{lines:#?}");
    assert!(
        lines.iter().any(|l| l["total"].as_i64().unwrap_or(0) > 0),
        "byte progress reached the client: {lines:#?}"
    );
    let store_handle = OciStore::open(store.path()).unwrap();
    let names: Vec<String> = store_handle
        .list()
        .unwrap()
        .into_iter()
        .map(|i| i.reference)
        .collect();
    assert_eq!(names, std::slice::from_ref(&canonical));

    // Again, as the web UI or `run` would: the same link, then its stored name.
    drop(seeder);
    for model in [link, canonical.clone()] {
        let lines = tokio::time::timeout(Duration::from_secs(20), api_pull(&base, &model))
            .await
            .expect("a cached pull ends at once");
        assert_eq!(
            lines.last().unwrap()["status"],
            "success",
            "{model}: {lines:#?}"
        );
    }
}

// -- Mistral's native checkpoint layout, whatever the source -------------------------------

/// A pack in the layout, pulled through `/api/pull` from a torrent and imported
/// from a directory, is the same pack to vLLM: one detection, one argument list.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_torrent_pulled_and_an_imported_native_layout_pack_get_the_same_vllm_arguments() {
    use crate::modelpack::mistral::testing::{self, Imported};
    use crate::sources::torrent::tests::{magnet, make_torrent, model_dir, Seeder};

    torrent_dht_off();
    let files = testing::files();
    let (_keep, root) = model_dir("example-model", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let store = tempfile::tempdir().unwrap();
    let base = serve_router(test_state_at(store.path().to_path_buf())).await;
    let canonical = format!("torrent://{}/example-model", hash.hex());
    let link = magnet(&hash, "example-model", seeder.addr);
    let lines = tokio::time::timeout(Duration::from_secs(90), api_pull(&base, &link))
        .await
        .expect("the pull ends");
    assert_eq!(lines.last().unwrap()["status"], "success", "{lines:#?}");

    let cache = tempfile::tempdir().unwrap();
    let pulled = resolve_model(store.path(), cache.path(), &canonical).unwrap();
    let imported = Imported::new(&files);
    assert!(pulled.is_mistral_native());
    assert!(imported.resolve().is_mistral_native());
    let from_torrent = vllm_family_args(pulled.path());
    assert_eq!(from_torrent, vllm_family_args(&imported.dir()));
    assert_eq!(
        &from_torrent[..6],
        [
            "--tokenizer-mode",
            "mistral",
            "--config-format",
            "mistral",
            "--load-format",
            "mistral"
        ]
    );
    assert!(from_torrent.contains(&"--speculative-config".to_string()));
    assert!(!from_torrent.contains(&"--tool-call-parser".to_string()));
}

/// A mounted directory in the layout (no `config.json`) is accepted as a
/// safetensors model and reaches the engine, not the "holds no model" error.
#[tokio::test(flavor = "multi_thread")]
async fn a_mounted_native_layout_directory_goes_to_vllm() {
    use crate::modelpack::mistral::testing;

    let engine = safetensors_engine_from_env();
    if engine == SafetensorsEngine::Sglang || crate::find_on_path("vllm").is_some() {
        return;
    }
    let dir = testing::dir(&testing::files());
    let state = with_mounted(
        test_inner(fresh_store_dir("native-mount")),
        "native",
        dir.path(),
    );
    let err = ensure_model(&state, "native", None, None)
        .await
        .err()
        .expect("no vllm to start");
    let msg = format!("{:#}", err.0);
    assert!(msg.contains("vllm not found on PATH"), "{msg}");
    assert!(!msg.contains("holds no model"), "{msg}");
    let _ = std::fs::remove_dir_all(&state.0.store_path);
}

#[test]
fn port_in_use_message_names_running_llmman_other_program_or_unclear_listener() {
    let holder = |body: &str, is_llmman: bool| -> (crate::daemon::DaemonIdentity, bool) {
        let identity = serde_json::from_str(body).expect("valid DaemonIdentity JSON");
        (identity, is_llmman)
    };

    let running = holder(
        r#"{"version":"0.1.571","exe":"/bin/llmman","pid":12345}"#,
        true,
    );
    assert_eq!(
        port_in_use_message("127.0.0.1:17434", false, Some(&running)),
        "llmman is already running at http://127.0.0.1:17434 (version 0.1.571, pid 12345)"
    );
    assert_eq!(
        port_in_use_message("127.0.0.1:17434", true, Some(&running)),
        "llmman is already running at https://127.0.0.1:17434 (version 0.1.571, pid 12345)"
    );

    // Older llmman daemons may send no pid, or only a version.
    let no_pid = holder(r#"{"version":"0.1.350"}"#, true);
    assert_eq!(
        port_in_use_message("127.0.0.1:17434", false, Some(&no_pid)),
        "llmman is already running at http://127.0.0.1:17434 (version 0.1.350)"
    );

    // Another server answering /api/version without llmman's identity (e.g. Ollama).
    let ollama = holder(r#"{"version":"0.40.13"}"#, false);
    assert_eq!(
        port_in_use_message("127.0.0.1:17434", false, Some(&ollama)),
        "127.0.0.1:17434 is used by another program; stop it, or choose another port with \
         LLMMAN_HOST=127.0.0.1:<port>"
    );
    assert_eq!(
        port_in_use_message("[::1]:17434", false, Some(&ollama)),
        "[::1]:17434 is used by another program; stop it, or choose another port with \
         LLMMAN_HOST=[::1]:<port>"
    );

    // Unclear answer (e.g. an authenticated llmman refusing /api/version, or a non-HTTP server):
    // neutral wording without claiming it is another program.
    let unclear = port_in_use_message("127.0.0.1:17434", false, None);
    assert_eq!(
        unclear,
        "127.0.0.1:17434 is already in use; stop whatever is listening there, or choose another \
         port with LLMMAN_HOST=127.0.0.1:<port>"
    );
    assert!(!unclear.contains("another program"), "{unclear}");
    assert!(!unclear.contains("llmman is already running"), "{unclear}");

    let unclear_tls = port_in_use_message("127.0.0.1:17434", true, None);
    assert!(
        unclear_tls.contains("LLMMAN_HOST=https://127.0.0.1:<port>"),
        "{unclear_tls}"
    );
}

#[test]
fn the_oom_fallback_order_is_evict_then_split_then_shrink() {
    use super::{next_oom_step, OomStep};
    // First: free the other models, whatever else is set.
    assert_eq!(
        next_oom_step(false, true, false, None, Some(4096)),
        OomStep::EvictOthers
    );
    // Engines without the llama-server fallbacks stop after evicting.
    assert_eq!(
        next_oom_step(true, false, false, Some("none"), Some(4096)),
        OomStep::GiveUp
    );
    // A hard --split-mode none is lifted before shrinking.
    assert_eq!(
        next_oom_step(true, true, false, Some("none"), Some(4096)),
        OomStep::RelaxSplitMode
    );
    // Once split mode is relaxed (or was never "none"), shrink.
    assert_eq!(
        next_oom_step(true, true, true, Some("layer"), Some(4096)),
        OomStep::ShrinkCtx(4096)
    );
    // Nothing left to change: surface the error.
    assert_eq!(
        next_oom_step(true, true, true, Some("layer"), None),
        OomStep::GiveUp
    );
}
