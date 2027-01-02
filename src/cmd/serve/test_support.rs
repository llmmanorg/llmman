//! Fixtures the `serve` test modules share.
//!
//! `serve/tests.rs` built these for itself and the inline test modules
//! reached back into it (`super::super::tests::…`) to borrow them.
//! Holding them here instead makes the borrowing one-directional:
//! `tests.rs` is now a peer of the modules it used to lend to.

use super::*;

pub(super) fn remote_target(base_url: &str) -> Target {
    remote_target_on(base_url, Wire::OpenAi)
}

pub(super) fn remote_target_on(base_url: &str, wire: Wire) -> Target {
    Target::Remote(Arc::new(RemoteTarget {
        provider: "mockprov".into(),
        counts_as: "mockprov".into(),
        base_url: base_url.into(),
        wire,
        model: "mock-model".into(),
        max_output: None,
        cost: None,
        credential: Some(crate::credentials::Resolved::from_key(
            "sk-test".into(),
            "test",
        )),
        auth: Default::default(),
        session: None,
    }))
}

pub(super) fn headers_with(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        headers.insert(
            reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
    }
    headers
}

pub(super) const PAIR: &str = "llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5";
pub(super) const HOSTED: &str = "llmman.provider/anthropic/claude-sonnet-4-5";
pub(super) const SHELL_TOKEN: &str = "test-shell-token";

pub(super) fn shell_token_protocol() -> String {
    format!("{}{SHELL_TOKEN}", shell::TOKEN_PROTOCOL_PREFIX)
}

pub(super) fn test_state() -> AppState {
    test_state_at(std::env::temp_dir())
}

/// `test_state` with a real store directory, for the few tests that
/// need `canonical_ref` to actually resolve something.
pub(super) fn test_state_at(store_path: PathBuf) -> AppState {
    AppState(Arc::new(test_inner(store_path)))
}

/// `test_state` with a hybrid byte budget (every other test has none).
pub(super) fn test_state_with_budget(hybrid_local_bytes: u64) -> AppState {
    let mut inner = test_inner(std::env::temp_dir());
    inner.hybrid_local_bytes = Some(hybrid_local_bytes);
    AppState(Arc::new(inner))
}

/// `test_state_at`'s `Inner`, for tests that set one field differently.
pub(super) fn test_inner(store_path: PathBuf) -> Inner {
    // The test harness skips `main()`; windows-msvc needs this before any
    // Go call or the call hangs.
    crate::ffi::ensure_runtime_init();
    Inner {
        manager: Mutex::new(ModelManager {
            running: HashMap::new(),
            pending_loads: 0,
        }),
        exe: None,
        // `path`, so a resolve could never download.
        runtime: runtime::Lazy::new(
            Runtime::Path,
            crate::llama_release::LlamaPin::Latest,
            true,
            None,
        ),
        llama_cpp_version: crate::llama_release::LlamaPin::Latest,
        vllm_version: None,
        vllm_image: None,
        sglang_version: None,
        ctx_size: None,
        ctx_size_explicit: false,
        embedding_ctx_size: None,
        hybrid_local_bytes: None,
        hybrid_local_bytes_explicit: false,
        hybrid: Default::default(),
        flash_attention: None,
        kv_cache_type: None,
        split_mode: None,
        num_parallel: None,
        threads: None,
        cpu_limit: None,
        hardened: true,
        // usize::MAX, not 0 — 0 now means "admit almost nothing"
        // (see try_admit_against's doc comment), and no test here
        // calls ensure_model (the only caller of try_admit) directly
        // anyway.
        max_queue: usize::MAX,
        max_loaded_models: 0,
        peers: Vec::new(),
        pool: Default::default(),
        memory: 0,
        profiles: crate::tune::Profiles::at(store_path.join("profiles")),
        store_path,
        mounted: Default::default(),
        cache_path: {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            std::env::temp_dir().join(format!("llmman-test-cache-{}-{n}", std::process::id()))
        },
        prompt_log: None,
        usage_log: None,
        shell: shell::Policy {
            disabled: None,
            origins: default_allowed_origins(),
            command: Vec::new(),
            token_digest: auth::digest(SHELL_TOKEN),
            token_unsaved: Default::default(),
        },
        auth: auth::Policy::default(),
        devices: pair::Devices::in_memory(),
        peer_key: None,
        client: Client::new(),
        media_loads: Default::default(),
        video_handover: Default::default(),
        stashed_videos: Default::default(),
        web_search: Arc::new(crate::websearch::Search::new(&Default::default()).unwrap()),
        logins: crate::logins::flows::Hub::live(),
    }
}

/// `/llmman/node` answers `node`; every other route records its call.
pub(super) async fn mock_peer(
    node: aggregation::Node,
) -> (
    String,
    Arc<tokio::sync::Mutex<Vec<(String, HeaderMap, Bytes)>>>,
) {
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let captured = seen.clone();
    let app = Router::new()
        .route("/llmman/node", get(move || async move { Json(node) }))
        .fallback(move |req: Request| async move {
            let (parts, body) = req.into_parts();
            let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
            captured
                .lock()
                .await
                .push((parts.uri.path().to_string(), parts.headers, body));
            ([("content-type", "application/json")], "{}")
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (origin, seen)
}

pub(super) fn node(memory: u64, loaded: &[&str], stored: &[&str]) -> aggregation::Node {
    let map = |names: &[&str]| names.iter().map(|n| (n.to_string(), 1 << 30)).collect();
    aggregation::Node {
        memory,
        loaded: map(loaded),
        stored: map(stored),
        load: Some(HashMap::new()),
    }
}

/// A long-lived, harmless real child process to back a test
/// `RunningModel` — `ModelProcess::is_alive`/`Drop` both need a real
/// `tokio::process::Child`, not a mock. `sleep` isn't on `PATH` on
/// Windows (which this project does target — see the `#[cfg(windows)]`
/// branches elsewhere in this module), so it's spawned differently per
/// platform rather than assuming a Unix-only test environment.
///
/// Its own process group (matching `spawn_vllm_server`'s own real
/// spawn — see its doc comment), not just the bare default: a
/// fixture backing an `Engine::Vllm` `RunningModel` hits
/// `ModelProcess::Drop`'s process-group-SIGKILL arm, which needs
/// this to actually *be* one, or that kill fails and prints a
/// spurious "SIGKILL to vllm process group ... failed" warning on
/// every test run that uses one — confirmed live via CodeRabbit
/// review on this repo's own git history.
#[cfg(unix)]
fn spawn_placeholder_process() -> tokio::process::Child {
    tokio::process::Command::new("sleep")
        .arg("60")
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .expect("spawn placeholder `sleep` process")
}

/// `ping`, not `timeout`: `timeout.exe` refuses redirected input and exited
/// with code 1 within 190-320 ms in 40 of 40 spawns on GitHub's Windows
/// runners, where `ping -n 61` (60 s) on null stdio outlived 2.5 s. A dead
/// fixture makes `check_running` drop the model, and the request pulls the
/// real one over the network.
#[cfg(windows)]
fn spawn_placeholder_process() -> tokio::process::Child {
    tokio::process::Command::new("ping")
        .args(["-n", "61", "127.0.0.1"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn placeholder `ping` process")
}

pub(super) fn running_model_fixture(
    keep_alive: Option<Duration>,
    idle_for: Duration,
    in_flight: u32,
) -> RunningModel {
    RunningModel {
        output: None,
        runner_id: super::sched::next_runner_id(),
        process: ModelProcess::Local(Engine::LlamaServer, spawn_placeholder_process(), None),
        port: 0,
        digest: String::new(),
        size: 0,
        started_at: now_rfc3339(),
        last_active: Instant::now() - idle_for,
        last_active_wall: chrono::Utc::now(),
        backend_model_path: None,
        model_facts: Default::default(),
        context_window: None,
        keep_alive,
        in_flight,
        parallel_slots: None,
        decision: false,
        pooling: None,
        effort_budget: false,
        effort_budget_message: true,
        thinking: None,
        trained_ctx: None,
        retiring: Default::default(),
        media: false,
    }
}

/// A model backed by a container the fake runtime started, as a
/// container-run backend is: its `docker run` client dies with
/// `kill`, and the container goes on until it is stopped by name.
#[cfg(unix)]
pub(super) fn running_container_fixture(
    runtime: &crate::container::fake_runtime::FakeRuntime,
    idle_for: Duration,
) -> (RunningModel, u32) {
    let container = runtime.run();
    let pid = runtime.started(&container);
    let mut model = running_model_fixture(None, idle_for, 0);
    model.process = ModelProcess::Container(
        crate::container::ContainerManager::Docker,
        Engine::LlamaServer,
        container,
    );
    (model, pid)
}

/// Registers `model` under `key` and returns the claim on it that
/// `ensure_model` would have handed back.
pub(super) async fn claim_running(
    state: &AppState,
    key: &str,
    model: RunningModel,
) -> ActivityGuard {
    let runner_id = model.runner_id;
    state
        .0
        .manager
        .lock()
        .await
        .running
        .insert(key.into(), model);
    ActivityGuard::for_runner(state, key, runner_id)
}

/// Like `running_model_fixture`, but with a caller-chosen `Engine`
/// and `backend_model_path` — used by `backend_wire_model`'s own
/// tests below, which need to distinguish an `Engine::Mlx` backend
/// from every other one, and by the `engine_label` test.
pub(super) fn running_model_fixture_with_engine(
    engine: Engine,
    backend_model_path: Option<&str>,
) -> RunningModel {
    RunningModel {
        output: None,
        runner_id: super::sched::next_runner_id(),
        process: ModelProcess::Local(engine, spawn_placeholder_process(), None),
        port: 0,
        digest: String::new(),
        size: 0,
        started_at: now_rfc3339(),
        last_active: Instant::now(),
        last_active_wall: chrono::Utc::now(),
        backend_model_path: backend_model_path.map(|s| s.to_string()),
        model_facts: Default::default(),
        context_window: None,
        keep_alive: None,
        in_flight: 0,
        parallel_slots: None,
        decision: false,
        pooling: None,
        effort_budget: false,
        effort_budget_message: true,
        thinking: None,
        trained_ctx: None,
        retiring: Default::default(),
        media: false,
    }
}

/// The process-wide registry against placeholder gauges.
pub(super) fn rendered_registry() -> String {
    metrics::render(&metrics::Snapshot {
        version: "test".into(),
        start_time_seconds: 0,
        scheduling_requests_in_flight: 0,
        scheduling_capacity: 1,
        models_loaded: 0,
        models_loading: 0,
        models: Vec::new(),
    })
}

pub(super) const BOUNDARY: &str = "llmman-test-boundary";

/// `(name, file as (filename, content-type), bytes)`.
pub(super) type Part<'a> = (&'a str, Option<(&'a str, &'a str)>, &'a [u8]);

/// Builds a `multipart/form-data` body + matching `content-type`
/// header out of `parts` — a hand-rolled encoder rather than a
/// dependency, just enough to exercise the parsers against real (if
/// minimal) multipart wire format.
pub(super) fn multipart_upload(parts: &[Part]) -> (Bytes, HeaderMap) {
    let mut body = Vec::new();
    for (name, file, data) in parts {
        body.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes(),
        );
        if let Some((filename, content_type)) = file {
            body.extend_from_slice(
                format!("; filename=\"{filename}\"\r\nContent-Type: {content_type}").as_bytes(),
            );
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());

    let mut headers = HeaderMap::new();
    headers.insert(
        "content-type",
        format!("multipart/form-data; boundary={BOUNDARY}")
            .parse()
            .unwrap(),
    );
    (Bytes::from(body), headers)
}

/// Every part of `body`: `(name, filename, content-type, bytes)`.
pub(super) async fn multipart_parts(
    body: &Bytes,
    headers: &HeaderMap,
) -> Vec<(String, Option<String>, Option<String>, Vec<u8>)> {
    let (_, mut multipart) = super::openai::multipart_parser(body, headers).unwrap();
    let mut parts = Vec::new();
    while let Some(field) = multipart.next_field().await.unwrap() {
        let name = field.name().unwrap().to_string();
        let file_name = field.file_name().map(str::to_string);
        let content_type = field.content_type().map(|m| m.to_string());
        let data = field.bytes().await.unwrap().to_vec();
        parts.push((name, file_name, content_type, data));
    }
    parts
}

/// The ledger once it holds `n` entries: a stream's is written when hyper
/// drops the body, which can be after the client read the last byte.
pub(super) async fn ledger_of(path: &std::path::Path, n: usize) -> Vec<crate::usage::Entry> {
    for _ in 0..1000 {
        let entries = crate::usage::read(path).unwrap();
        if entries.len() >= n {
            return entries;
        }
        sleep(Duration::from_millis(10)).await;
    }
    crate::usage::read(path).unwrap()
}

/// Binds `build_router(state, false)` on a free loopback port.
pub(super) async fn serve_router(state: AppState) -> String {
    serve_router_with(state, false).await
}

/// [`serve_router`] with the peer address handlers see, as the daemon
/// serves: every client here is 127.0.0.1.
pub(super) async fn serve_router_connected(state: AppState) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(state, false);
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap()
    });
    format!("http://127.0.0.1:{}", addr.port())
}

pub(super) async fn serve_router_with(state: AppState, metrics: bool) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(state, metrics);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://127.0.0.1:{}", addr.port())
}

pub(super) fn ws_upgrade(
    client: &Client,
    url: &str,
    origin: Option<&str>,
) -> reqwest::RequestBuilder {
    let mut req = client
        .get(url)
        .header("connection", "upgrade")
        .header("upgrade", "websocket")
        .header("sec-websocket-version", "13")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==");
    if let Some(origin) = origin {
        req = req.header("origin", origin);
    }
    req
}
