//! The queue rule and the daily cap of hybrid pairs, against a mock local
//! backend and a mock provider.

use super::hybrid::{resolve_hybrid_side, Chosen, Waiting};
use super::spend::Spend;
use super::test_support::{
    headers_with, ledger_of, running_model_fixture, serve_router, test_inner,
};
use super::*;
use crate::usage::LedgerLine;
use tokio::sync::mpsc;

const LOCAL: &str = "gemma4";
const PAIR: &str = "llmman.hybrid/gemma4,mockprov/priced";
const UNPRICED: &str = "llmman.hybrid/gemma4,mockprov/unpriced";
/// Like [`PAIR`], and twice the price in peak hours.
const PEAKED: &str = "llmman.hybrid/gemma4,mockprov/peaked";

const DOLLAR: u64 = 1_000_000_000;

async fn choose(state: &AppState, headers: &HeaderMap, task: Task) -> Chosen {
    choose_with(state, headers, LoadOptions::default(), task).await
}

async fn choose_with(
    state: &AppState,
    headers: &HeaderMap,
    opts: LoadOptions,
    task: Task,
) -> Chosen {
    let pair = crate::hybrid::split_ref(PAIR).unwrap();
    resolve_hybrid_side(state, &pair, Some(headers), opts, task)
        .await
        .unwrap()
}

/// Whether the next generation request stays, which it then no longer waits.
async fn stays(state: &AppState) -> bool {
    choose(state, &HeaderMap::new(), Task::Generate).await.model == LOCAL
}

fn queue_state(queue: Option<u32>, peers: &[&str]) -> AppState {
    let mut inner = test_inner(std::env::temp_dir());
    inner.hybrid.queue = queue;
    inner.peers = peers.iter().map(|p| p.to_string()).collect();
    AppState(Arc::new(inner))
}

/// Loads the local half: `in_flight` requests on `slots` slots.
async fn load(state: &AppState, port: u16, in_flight: u32, slots: Option<u32>) {
    let mut model = running_model_fixture(None, Duration::ZERO, in_flight);
    model.port = port;
    model.parallel_slots = slots;
    let key = running_key(state, LOCAL);
    state.0.manager.lock().await.running.insert(key, model);
}

/// A burst cannot slip past the count: one slot and one place to wait.
#[tokio::test]
async fn a_burst_fills_the_slots_and_the_queue_and_the_rest_goes_out() {
    let state = queue_state(Some(1), &[]);
    load(&state, 0, 0, Some(1)).await;
    let none = HeaderMap::new();
    let burst = futures::future::join_all((0..5).map(|_| choose(&state, &none, Task::Generate)));
    let burst = burst.await;
    assert_eq!(burst.iter().filter(|c| c.model == LOCAL).count(), 2);
    drop(burst);
    assert!(stays(&state).await, "nobody waits any more");
}

#[tokio::test]
async fn a_full_queue_moves_only_unpinned_generation_and_only_when_asked_to() {
    let state = queue_state(Some(0), &[]);
    load(&state, 0, 1, Some(1)).await;
    let none = HeaderMap::new();
    assert!(!stays(&state).await);
    let pinned = headers_with(&[("x-llmman-route", "local")]);
    assert_eq!(choose(&state, &pinned, Task::Generate).await.model, LOCAL);
    assert_eq!(choose(&state, &none, Task::Embed).await.model, LOCAL);

    let off = queue_state(None, &[]);
    load(&off, 0, 100, Some(1)).await;
    assert!(stays(&off).await, "off by default");
}

/// A preload is for the local model, and the Messages API has no legacy
/// completions.
#[tokio::test]
async fn a_full_queue_keeps_what_the_hosted_half_cannot_do() {
    let _catalog = CatalogLock::take();
    let state = queue_state(Some(0), &[]);
    load(&state, 0, 1, Some(1)).await;
    let none = HeaderMap::new();
    let preload = LoadOptions {
        stays: true,
        ..LoadOptions::default()
    };
    let completion = LoadOptions {
        completion: true,
        ..LoadOptions::default()
    };
    for (wire, stays) in [(Wire::Anthropic, true), (Wire::OpenAi, false)] {
        let provider = crate::providers::Provider::new("mockprov", "http://127.0.0.1:9/v1", wire);
        crate::providers::hold_providers_for_tests(vec![provider]);
        let chosen = choose_with(&state, &none, completion, Task::Generate).await;
        assert_eq!(chosen.model == LOCAL, stays, "{}", wire.as_str());
        let chosen = choose_with(&state, &none, preload, Task::Generate).await;
        assert_eq!(chosen.model, LOCAL);
    }
}

#[tokio::test]
async fn an_unknown_slot_count_is_not_guessed_at() {
    let state = queue_state(Some(0), &[]);
    load(&state, 0, 100, None).await;
    assert!(stays(&state).await);
}

/// Every request for a model that is loading waits, whatever asked for it.
#[tokio::test]
async fn a_loading_model_counts_everyone_waiting_for_it() {
    let state = queue_state(Some(2), &[]);
    let load_id = load_identity(&state.0.store_path, LOCAL).unwrap();
    let none = HeaderMap::new();
    let first = choose(&state, &none, Task::Generate).await;
    assert_eq!(first.model, LOCAL, "the first starts the load");
    let plain = Waiting::enter(&state, &load_id);
    assert!(plain.is_some());
    assert!(!stays(&state).await);
    drop(plain);
    assert!(stays(&state).await);

    // A peer may have it loaded, so nothing is known of its queue.
    let pooled = queue_state(Some(0), &["http://peer.invalid"]);
    let _waiting = Waiting::enter(&pooled, &load_id);
    assert!(stays(&pooled).await);
}

/// A plain request holds its claim while it asks a peer for a free slot.
#[tokio::test]
async fn a_request_that_asks_a_peer_for_a_slot_is_counted_once() {
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer = format!("http://{}", silent.local_addr().unwrap());
    let state = queue_state(Some(2), &[&peer]);
    load(&state, 0, 1, Some(1)).await;
    let none = HeaderMap::new();
    let opts = LoadOptions::default();
    let plain = ensure_model_for(&state, LOCAL, Some(&none), opts, Task::Generate);
    let pair = async {
        silent.accept().await.unwrap();
        stays(&state).await
    };
    let (plain, stayed) = tokio::join!(plain, pair);
    assert!(plain.is_ok());
    assert!(stayed, "one waits, two may");
}

/// A daemon under a cap with the local model's one slot taken and no queue
/// allowed, so an unpinned request is one for the hosted half.
struct Fixture {
    url: String,
    state: AppState,
    log: PathBuf,
    /// Each request as it reaches the provider.
    arrived: mpsc::UnboundedReceiver<serde_json::Value>,
    /// Lets a request with the content `wait` finish.
    release: Arc<tokio::sync::Notify>,
    _dir: tempfile::TempDir,
    _catalog: CatalogLock,
}

/// Held for as long as a test holds the process's one provider catalog.
struct CatalogLock(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl CatalogLock {
    fn take() -> Self {
        let lock = &crate::config::PROVIDER_KEYS_TEST_LOCK;
        Self(lock.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Binds `app` and returns its port.
async fn listen(app: Router) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

fn answer(text: &str, usage: bool) -> Response {
    let mut body = serde_json::json!({ "choices": [{ "message": { "content": text } }] });
    if usage {
        body["usage"] = serde_json::json!({ "prompt_tokens": 1000, "completion_tokens": 1000 });
    }
    Json(body).into_response()
}

/// As xAI answers, streamed or not: 900 tokens of thinking beside the output.
fn thought(stream: bool) -> Response {
    let text = serde_json::json!({ "role": "assistant", "content": "hosted" });
    let part = if stream { "delta" } else { "message" };
    let reply = serde_json::json!({
        "id": "x", "object": "chat.completion", "created": 0, "model": "priced",
        "choices": [{ "index": 0, "finish_reason": "stop", part: text }],
        "usage": { "prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 2000,
                   "completion_tokens_details": { "reasoning_tokens": 900 } },
    });
    if !stream {
        return Json(reply).into_response();
    }
    let body = format!("data: {reply}\n\ndata: [DONE]\n\n");
    ([("content-type", "text/event-stream")], body).into_response()
}

const EVENT: &str = "data: {\"choices\":[]}\n\n";
const FAILURE: &str = "data: {\"error\":{\"message\":\"overloaded\"}}\n\n";

/// A stream of [`EVENT`] and then `rest`.
fn events(
    rest: impl futures::Stream<Item = std::io::Result<&'static str>> + Send + 'static,
) -> Response {
    let start = futures::stream::once(async { Ok(EVENT) });
    let body = Body::from_stream(start.chain(rest));
    ([("content-type", "text/event-stream")], body).into_response()
}

/// The body of a request for `content`; some of them ask for a stream.
fn request_body(model: &str, content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "stream": matches!(content, "endless" | "broken" | "failing"),
        "messages": [{ "role": "user", "content": content }],
    })
}

/// What a request for `content` cut short after `reply` counts as: a
/// thousandth of a dollar for every four bytes, each way.
fn cut_short(content: &str, reply: &[&str]) -> u64 {
    let request = request_body(PAIR, content).to_string().len();
    let reply: usize = reply.iter().map(|event| event.len()).sum();
    (request.div_ceil(4) + reply.div_ceil(4)) as u64 * DOLLAR / 1000
}

fn content(req: &serde_json::Value) -> String {
    let content = &req["messages"][0]["content"];
    let text = [content, &content[0]["text"], &req["prompt"]];
    text.iter().find_map(|t| t.as_str()).unwrap().to_string()
}

impl Fixture {
    async fn new(cap: u64) -> Self {
        let catalog = CatalogLock::take();
        let (tx, arrived) = mpsc::unbounded_channel();
        let release = Arc::new(tokio::sync::Notify::new());
        let gate = release.clone();
        let provider = move |Json(req): Json<serde_json::Value>| {
            let (tx, gate) = (tx.clone(), gate.clone());
            async move {
                tx.send(req.clone()).unwrap();
                match content(&req).as_str() {
                    "wait" => gate.notified().await,
                    "fail" => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
                    "thinking" => return thought(req["stream"] == true),
                    "silent" => return answer("hosted", false),
                    "endless" => return events(futures::stream::pending()),
                    "broken" => {
                        let end = Err(std::io::Error::other("gone"));
                        return events(futures::stream::iter([end]));
                    }
                    "failing" => return events(futures::stream::iter([Ok(FAILURE)])),
                    _ => {}
                }
                answer("hosted", true)
            }
        };
        let provider = Router::new()
            .route("/v1/completions", post(provider.clone()))
            .route("/v1/chat/completions", post(provider));
        let port = listen(provider).await;
        let mut mockprov = crate::providers::Provider::new(
            "mockprov",
            &format!("http://127.0.0.1:{port}/v1"),
            Wire::OpenAi,
        );
        // $1,000 a million tokens, so 1,000 of them are a dollar.
        let mut priced = crate::providers::Model::new("priced");
        priced.cost = Some(crate::providers::Cost::flat(1000.0, 1000.0));
        priced.max_output = Some(1000);
        let mut peaked = crate::providers::Model {
            id: "peaked".into(),
            ..priced.clone()
        };
        peaked.cost.as_mut().unwrap().modes = vec![("peak".into(), 2.0)];
        let unpriced = crate::providers::Model::new("unpriced");
        mockprov.models = vec![priced, peaked, unpriced];
        crate::providers::hold_providers_for_tests(vec![mockprov]);

        let local = |Json(req): Json<serde_json::Value>| async move {
            if content(&req) == "large" {
                let refusal = r#"{"error":{"code":400,"message":"request (9 tokens) exceeds the available context size (8 tokens), try increasing it","type":"exceed_context_size_error"}}"#;
                return (StatusCode::BAD_REQUEST, refusal).into_response();
            }
            answer("local", true)
        };
        let port = listen(Router::new().route("/v1/chat/completions", post(local))).await;
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        let mut inner = test_inner(dir.path().to_path_buf());
        inner.usage_log = Some(log.clone());
        inner.hybrid.queue = Some(0);
        // One fixed day, so no test can straddle midnight.
        let today = || chrono::NaiveDate::from_ymd_opt(2026, 3, 10).unwrap();
        inner.hybrid.spend = Some(Spend::load_with(cap, &log, today).unwrap());
        let state = AppState(Arc::new(inner));
        load(&state, port, 1, Some(1)).await;
        Self {
            url: serve_router(state.clone()).await,
            state,
            log,
            arrived,
            release,
            _dir: dir,
            _catalog: catalog,
        }
    }

    fn spend(&self) -> &Arc<Spend> {
        self.state.0.hybrid.spend.as_ref().unwrap()
    }

    fn send(
        &self,
        model: &str,
        content: &str,
        pin: &str,
    ) -> impl std::future::Future<Output = reqwest::Response> {
        self.post("/v1/chat/completions", &request_body(model, content), pin)
    }

    fn post(
        &self,
        route: &str,
        body: &serde_json::Value,
        pin: &str,
    ) -> impl std::future::Future<Output = reqwest::Response> {
        let request = Client::new()
            .post(format!("{}{route}", self.url))
            .header("authorization", "Bearer sk-test")
            .header("x-llmman-route", pin)
            .json(body);
        async move { request.send().await.unwrap() }
    }

    /// Who answered: `hosted` or `local`.
    async fn answered_by(&self, model: &str, content: &str, pin: &str) -> String {
        let reply = self.send(model, content, pin).await;
        let body: serde_json::Value = reply.json().await.unwrap();
        body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("no answer in {body}"))
            .to_string()
    }

    /// Waits for the day's total, reservations included, to be `total`: a
    /// reply is settled as its body is dropped, after the client has it.
    async fn total(&self, total: u64) {
        for _ in 0..500 {
            if self.spend().total() == total {
                return;
            }
            sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(self.spend().total(), total);
    }

    /// Waits for something to be spent, which is when a request that owes
    /// anything ends, and returns it.
    async fn spent(&self) -> u64 {
        for _ in 0..500 {
            if self.spend().spent() > 0 {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        self.spend().spent()
    }

    fn reasons(&self) -> Vec<Option<String>> {
        let lines: Vec<LedgerLine> = crate::promptlog::read_lines(&self.log).unwrap();
        lines.into_iter().map(|l| l.hybrid).collect()
    }
}

/// Each reply costs $2. The cap of $3 is passed by the second, and the third
/// stays; a pin still goes, and counts.
#[tokio::test]
async fn a_full_queue_goes_out_until_the_cap_and_a_pin_after_it() {
    let fx = Fixture::new(3 * DOLLAR).await;
    for spent in [2, 4] {
        assert_eq!(fx.answered_by(PAIR, "hi", "").await, "hosted");
        fx.total(spent * DOLLAR).await;
    }
    assert_eq!(fx.answered_by(PAIR, "hi", "").await, "local");
    assert_eq!(fx.answered_by(PAIR, "hi", "local").await, "local");
    fx.total(4 * DOLLAR).await;
    assert_eq!(fx.answered_by(PAIR, "hi", "cloud").await, "hosted");
    fx.total(6 * DOLLAR).await;

    let reasons = fx.reasons();
    let count = |reason: &str| {
        reasons
            .iter()
            .filter(|r| r.as_deref() == Some(reason))
            .count()
    };
    assert_eq!((count("queue"), count("pinned")), (2, 1), "{reasons:?}");
}

/// A request in flight holds its estimate, over a dollar for the longest
/// reply alone, so one more does not fit under a cap of one.
#[tokio::test]
async fn a_request_in_flight_counts_against_the_cap() {
    let mut fx = Fixture::new(DOLLAR).await;
    let first = tokio::spawn(fx.send(PAIR, "wait", ""));
    fx.arrived.recv().await.unwrap();
    assert!(fx.spend().total() > DOLLAR);
    assert_eq!(fx.spend().spent(), 0);
    assert_eq!(fx.answered_by(PAIR, "hi", "").await, "local");
    fx.release.notify_one();
    let reply = first.await.unwrap();
    assert!(reply.text().await.unwrap().contains("hosted"));
    fx.total(2 * DOLLAR).await;
}

/// By whichever name the route gives it; the provider still gets it as sent.
#[tokio::test]
async fn every_route_reserves_no_more_than_the_request_allows() {
    use base64::Engine as _;
    let model = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(PAIR);
    let gemini = format!("/gemini/{model}/v1beta/models/m:generateContent");
    let chat = serde_json::json!([{ "role": "user", "content": "wait" }]);
    let options = serde_json::json!({ "num_predict": 10 });
    for (route, body, limit, output) in [
        (
            "/v1/chat/completions",
            serde_json::json!({ "model": PAIR, "messages": chat, "max_tokens": 10, "n": 2 }),
            "max_tokens",
            20,
        ),
        (
            "/v1/chat/completions",
            serde_json::json!({ "model": PAIR, "messages": chat, "max_completion_tokens": 10 }),
            "max_completion_tokens",
            10,
        ),
        (
            "/v1/completions",
            serde_json::json!({ "model": PAIR, "prompt": "wait", "max_tokens": 10, "n": 2 }),
            "max_tokens",
            20,
        ),
        (
            "/v1/messages",
            serde_json::json!({ "model": PAIR, "messages": chat, "max_tokens": 10 }),
            "max_tokens",
            10,
        ),
        (
            "/v1/responses",
            serde_json::json!({ "model": PAIR, "input": "wait", "max_output_tokens": 10 }),
            "max_tokens",
            10,
        ),
        (
            gemini.as_str(),
            serde_json::json!({
                "contents": [{ "role": "user", "parts": [{ "text": "wait" }] }],
                "generationConfig": { "maxOutputTokens": 10 },
            }),
            "max_tokens",
            10,
        ),
        (
            "/api/chat",
            serde_json::json!({ "model": PAIR, "messages": chat, "options": options }),
            "max_tokens",
            10,
        ),
        (
            "/api/generate",
            serde_json::json!({ "model": PAIR, "prompt": "wait", "options": options }),
            "max_tokens",
            10,
        ),
    ] {
        let mut fx = Fixture::new(DOLLAR).await;
        let waiting = tokio::spawn(fx.post(route, &body, ""));
        let sent = fx.arrived.recv().await.unwrap();
        let prompt = body.to_string().len().div_ceil(4) as u64;
        let held = fx.spend().total();
        assert_eq!(held, (prompt + output) * DOLLAR / 1000, "{route}");
        assert_eq!(sent[limit], 10, "{route}");
        assert_eq!(sent["n"], body["n"], "{route}");
        waiting.abort();
    }
}

/// Whatever the hour is: what is held has the rate the ledger then records.
#[tokio::test]
async fn an_estimate_knows_the_peak_hours_the_ledger_does() {
    let mut fx = Fixture::new(DOLLAR).await;
    let waiting = tokio::spawn(fx.send(PEAKED, "wait", ""));
    fx.arrived.recv().await.unwrap();
    let held = fx.spend().total();
    fx.release.notify_one();
    waiting.await.unwrap();
    let entry = ledger_of(&fx.log, 1).await.remove(0);
    let peak = usage::is_peak(&entry.time);
    assert_eq!(entry.cost, Some(if peak { 4.0 } else { 2.0 }));
    let prompt = request_body(PEAKED, "wait").to_string().len().div_ceil(4) as u64;
    let ordinary = (prompt + 1000) * DOLLAR / 1000;
    assert_eq!(held, if peak { 2 * ordinary } else { ordinary });
}

/// Relayed or translated, and the same in the ledger as against the cap.
#[tokio::test]
async fn thinking_outside_the_output_count_counts_in_full() {
    for route in ["/v1/chat/completions", "/v1/messages"] {
        let fx = Fixture::new(DOLLAR).await;
        let mut body = request_body(PAIR, "thinking");
        body["max_tokens"] = 1000.into();
        let reply = fx.post(route, &body, "").await.text().await.unwrap();
        assert!(reply.contains("hosted"), "{route}: {reply}");
        fx.total(2 * DOLLAR).await;
        let entry = ledger_of(&fx.log, 1).await.remove(0);
        assert_eq!((entry.tokens.output, entry.cost), (1000, Some(2.0)));
    }
}

#[tokio::test]
async fn a_refusal_gives_the_estimate_back() {
    let mut fx = Fixture::new(DOLLAR).await;
    let failed = fx.send(PAIR, "fail", "").await;
    assert!(failed.status().is_server_error());
    fx.arrived.recv().await.unwrap();
    fx.total(0).await;
}

/// The provider has the prompt, and may bill it.
#[tokio::test]
async fn a_disconnect_before_the_answer_counts_the_prompt() {
    let mut fx = Fixture::new(DOLLAR).await;
    let waiting = tokio::spawn(fx.send(PAIR, "wait", ""));
    fx.arrived.recv().await.unwrap();
    waiting.abort();
    fx.total(cut_short("wait", &[])).await;
}

#[tokio::test]
async fn a_disconnect_counts_the_prompt_and_the_output_so_far() {
    let fx = Fixture::new(DOLLAR).await;
    let mut endless = fx.send(PAIR, "endless", "").await;
    let mut read = Vec::new();
    while !read.ends_with(b"\n\n") {
        read.extend_from_slice(&endless.chunk().await.unwrap().unwrap());
    }
    assert!(fx.spend().total() > DOLLAR, "all of it is held until then");
    drop(endless);
    fx.total(cut_short("endless", &[EVENT])).await;
    assert!(fx.reasons().is_empty(), "no usage, no ledger line");
}

#[tokio::test]
async fn a_stream_that_fails_counts_like_a_disconnect() {
    let fx = Fixture::new(DOLLAR).await;
    let failing = fx.send(PAIR, "failing", "").await;
    assert!(failing.text().await.unwrap().contains("overloaded"));
    fx.total(cut_short("failing", &[EVENT, FAILURE])).await;
}

/// The break can overtake the event before it.
#[tokio::test]
async fn a_stream_that_breaks_counts_at_least_the_prompt() {
    let fx = Fixture::new(DOLLAR).await;
    let _ = fx.send(PAIR, "broken", "").await.text().await;
    let range = cut_short("broken", &[])..=cut_short("broken", &[EVENT]);
    let spent = fx.spent().await;
    assert!(range.contains(&spent), "{spent} not in {range:?}");
}

/// Otherwise a provider that reports no usage would never reach the cap.
#[tokio::test]
async fn a_whole_reply_without_usage_counts_as_estimated() {
    let fx = Fixture::new(DOLLAR).await;
    assert_eq!(fx.answered_by(PAIR, "silent", "").await, "hosted");
    assert!(fx.spent().await > DOLLAR);
}

#[tokio::test]
async fn without_a_price_only_a_pin_goes_out_under_a_cap() {
    let fx = Fixture::new(DOLLAR).await;
    assert_eq!(fx.answered_by(UNPRICED, "hi", "").await, "local");
    assert!(
        !fx.spend().warn_once("llmman.provider/mockprov/unpriced"),
        "already warned about"
    );
    assert_eq!(fx.answered_by(UNPRICED, "hi", "cloud").await, "hosted");
    fx.total(0).await;
}

/// Past the cap, a request the local model refuses for its size gets that
/// refusal rather than the hosted half.
#[tokio::test]
async fn at_the_cap_a_request_too_large_gets_the_local_error() {
    let fx = Fixture::new(DOLLAR).await;
    load_free_slot(&fx.state).await;
    assert_eq!(fx.answered_by(PAIR, "large", "").await, "hosted");
    fx.total(2 * DOLLAR).await;
    let refused = fx.send(PAIR, "large", "").await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let body = refused.text().await.unwrap();
    assert!(
        body.contains("exceeds the available context size"),
        "{body}"
    );
    assert!(fx.reasons().contains(&Some("refused".to_string())));
}

/// Gives the local model slots to spare, so nothing leaves for the queue.
async fn load_free_slot(state: &AppState) {
    let key = running_key(state, LOCAL);
    let mut mgr = state.0.manager.lock().await;
    mgr.running.get_mut(&key).unwrap().parallel_slots = Some(100);
}
