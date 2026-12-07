//! The login routes against the scripted provider server of `logins::tests`; device-flow
//! polling is stepped by hand (`flows::gate`).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::ConnectInfo;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt as _;

use super::super::test_support::{serve_router_connected, test_inner};
use super::super::{auth, build_router, AppState};
use crate::credentials::Credential;
use crate::logins::flows::{gate, Config, Hub};
use crate::logins::tests::{server, Server};
use crate::logins::Endpoints;

const KEY: &str = "operator-key";

const CATALOG: &str = r#"{
    "anthropic": {"id": "anthropic", "name": "Anthropic",
        "npm": "@ai-sdk/anthropic", "env": ["LLMMAN_TEST_LOGIN_UNSET_A"],
        "models": {"claude-sonnet-5": {}}},
    "openai": {"id": "openai", "name": "OpenAI",
        "npm": "@ai-sdk/openai", "env": ["LLMMAN_TEST_LOGIN_UNSET_B"],
        "models": {"gpt-5": {}}},
    "openai-chatgpt": {"id": "openai-chatgpt", "name": "ChatGPT",
        "api": "https://chatgpt.com/backend-api/codex",
        "npm": "@ai-sdk/openai", "env": ["LLMMAN_TEST_LOGIN_UNSET_C"],
        "models": {"gpt-5": {}}},
    "openrouter": {"id": "openrouter", "name": "OpenRouter",
        "api": "https://openrouter.ai/api/v1",
        "npm": "@openrouter/ai-sdk-provider", "env": ["LLMMAN_TEST_LOGIN_UNSET_D"],
        "models": {"m": {}}},
    "xai-supergrok": {"id": "xai-supergrok", "name": "xAI SuperGrok",
        "api": "https://cli-chat-proxy.grok.com/v1",
        "npm": "@ai-sdk/openai-compatible", "env": ["LLMMAN_TEST_LOGIN_UNSET_E"],
        "models": {"grok-4": {}}}
}"#;

/// A daemon with a catalog and a credential store of its own, whose logins
/// talk to a scripted server.
struct Rig {
    server: Server,
    permits: Arc<gate::Permits>,
    store: crate::credentials::Store,
    url: String,
    state: AppState,
    client: Client,
    _creds: crate::config::CredentialsFixture,
    _keys: std::sync::MutexGuard<'static, ()>,
    _dir: tempfile::TempDir,
}

impl Rig {
    /// `keyed`: the daemon requires `KEY`.
    async fn new(keyed: bool) -> Self {
        let mut rig = Self::build(keyed);
        rig.url = serve_router_connected(rig.state.clone()).await;
        rig
    }

    /// Everything but the listener; sync, so the locks it takes are held by
    /// the rig and not by an `async` frame.
    fn build(keyed: bool) -> Self {
        let keys = crate::config::PROVIDER_KEYS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        *crate::config::TEST_PROVIDER_FILES.lock().unwrap() = vec![dir.path().join("llmman.conf")];
        crate::providers::hold_catalog_for_tests(CATALOG);
        let creds = crate::config::CredentialsFixture::new();
        let server = server();
        let permits = Arc::new(gate::Permits::default());
        let mut inner = test_inner(std::env::temp_dir());
        if keyed {
            inner.auth = auth::Policy::with_keys([KEY]);
        }
        inner.logins = Hub::new(Config::against(
            Endpoints::all_at(&server.origin),
            creds.store.clone(),
            gate::factory(permits.clone()),
        ));
        Self {
            server,
            permits,
            store: creds.store.clone(),
            url: String::new(),
            state: AppState(Arc::new(inner)),
            client: Client::new(),
            _creds: creds,
            _keys: keys,
            _dir: dir,
        }
    }

    fn route(&self, path: &str) -> String {
        format!("{}{path}", self.url)
    }

    async fn post(&self, provider: &str, body: Value) -> (StatusCode, Value, String) {
        let r = self
            .client
            .post(self.route(&format!("/llmman/providers/{provider}/login")))
            .bearer_auth(KEY)
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = r.status();
        let text = r.text().await.unwrap();
        (
            status,
            serde_json::from_str(&text).unwrap_or(Value::Null),
            text,
        )
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        let r = self
            .client
            .get(self.route(path))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap();
        (r.status(), r.json().await.unwrap_or(Value::Null))
    }

    async fn delete(&self, path: &str) -> (StatusCode, Value) {
        let r = self
            .client
            .delete(self.route(path))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap();
        (r.status(), r.json().await.unwrap_or(Value::Null))
    }

    /// The flow's status once it says `want`.
    async fn until(&self, flow: &str, want: &str) -> Value {
        let mut last = Value::Null;
        for _ in 0..400 {
            let (_, v) = self.get(&format!("/llmman/logins/{flow}")).await;
            if v["state"] == want {
                return v;
            }
            last = v;
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the flow never became {want}: {last}");
    }

    fn script_chatgpt(&self, token_replies: Vec<(u16, Value)>) {
        let fake = &self.server.fake;
        fake.on(
            "/api/accounts/deviceauth/usercode",
            vec![(
                200,
                json!({"device_auth_id": "dev-1", "usercode": "ABCD-1234", "interval": 2}),
            )],
        );
        fake.on("/api/accounts/deviceauth/token", token_replies);
        fake.on(
            "/oauth/token",
            vec![(
                200,
                json!({"access_token": "access-secret-1", "refresh_token": "refresh-secret-1",
                       "expires_in": 3600}),
            )],
        );
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        crate::config::TEST_PROVIDER_FILES.lock().unwrap().clear();
        let _ = crate::config::reload_provider_keys();
    }
}

fn approved() -> (u16, Value) {
    (
        200,
        json!({"authorization_code": "auth-code", "code_verifier": "the-verifier"}),
    )
}

fn pending() -> (u16, Value) {
    (403, json!({"error": "deviceauth_authorization_unknown"}))
}

fn setup_token() -> String {
    format!("sk-ant-oat01-{}", "x".repeat(80))
}

/// The browser returning to a loopback callback with a code.
fn browser_returns(url: &str, code: &str) -> u16 {
    let url = reqwest::Url::parse(url).unwrap();
    let callback = url
        .query_pairs()
        .find(|(k, _)| k == "callback_url")
        .map(|(_, v)| reqwest::Url::parse(&v).unwrap())
        .unwrap();
    let port = callback.port().unwrap();
    let target = format!(
        "{}?{}&code={code}",
        callback.path(),
        callback.query().unwrap()
    );
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(s, "GET {target} HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n").unwrap();
        let _ = s.read_to_string(&mut String::new());
    });
    port
}

fn callback_port(url: &str) -> u16 {
    let url = reqwest::Url::parse(url).unwrap();
    let callback = url
        .query_pairs()
        .find(|(k, _)| k == "callback_url")
        .map(|(_, v)| reqwest::Url::parse(&v).unwrap())
        .unwrap();
    callback.port().unwrap()
}

#[tokio::test]
async fn the_login_routes_need_the_key_like_the_key_routes() {
    let rig = Rig::new(true).await;
    let client = &rig.client;
    let methods = rig.route("/llmman/providers/anthropic/login");
    let flow = rig.route("/llmman/logins/anything");
    let none = [
        client.get(&methods),
        client.post(&methods).json(&json!({"token": "sk-x"})),
        client.delete(&methods),
        client.get(&flow),
        client.delete(&flow),
    ];
    for req in none {
        assert_eq!(req.send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    }
    let wrong = client
        .post(&methods)
        .bearer_auth("not-the-key")
        .json(&json!({"token": "sk-x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
    assert!(rig.store.get("anthropic").is_none());
}

#[tokio::test]
async fn an_open_daemon_refuses_another_sites_page_and_unknown_providers_404() {
    let rig = Rig::new(false).await;
    let r = rig
        .client
        .post(rig.route("/llmman/providers/anthropic/login"))
        .header("sec-fetch-site", "cross-site")
        .json(&json!({"method": "key", "token": "sk-secret-cross"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    assert!(!r.text().await.unwrap().contains("sk-secret-cross"));
    assert!(rig.store.get("anthropic").is_none());

    let r = rig
        .client
        .post(rig.route("/llmman/providers/no-such-provider/login"))
        .json(&json!({"method": "key", "token": "sk-x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_methods_come_default_first_with_their_kind_and_inputs() {
    let rig = Rig::new(true).await;
    let (status, v) = rig.get("/llmman/providers/anthropic/login").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["id"], "anthropic");
    assert_eq!(v["loopback"], true);
    let names: Vec<_> = v["methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "setup-token",
            "import-claude",
            "key",
            "command",
            "token-file",
            "client-credentials",
            "jwt-bearer"
        ]
    );
    let by = |n: &str| {
        v["methods"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == n)
            .unwrap()
            .clone()
    };
    assert_eq!(by("setup-token")["default"], true);
    assert_eq!(by("key")["default"], false);
    assert_eq!(by("setup-token")["kind"], "secret");
    assert_eq!(by("import-claude")["kind"], "local");
    assert_eq!(by("command")["kind"], "local");
    assert_eq!(by("client-credentials")["advanced"], true);
    assert_eq!(by("key")["inputs"][0]["field"], "token");
    assert_eq!(by("key")["inputs"][0]["required"], true);
    assert_eq!(by("command")["inputs"][0]["field"], "command");
    assert!(by("key").get("unavailable").is_none());
    // A keyed daemon runs a command for its own operator on this computer.
    assert!(by("command").get("unavailable").is_none());

    let (_, v) = rig.get("/llmman/providers/openai-chatgpt/login").await;
    assert_eq!(v["methods"][0]["name"], "device");
    assert_eq!(v["methods"][0]["kind"], "device");
    let (_, v) = rig.get("/llmman/providers/openrouter/login").await;
    assert_eq!(v["methods"][0]["kind"], "browser");
    let (_, v) = rig.get("/llmman/providers/openai/login").await;
    assert_eq!(v["methods"][0]["name"], "key");
    assert_eq!(v["methods"][0]["default"], true);
}

#[tokio::test]
async fn pasting_a_key_finishes_within_the_request_and_never_comes_back() {
    let rig = Rig::new(true).await;
    let secret = "sk-test-paste-0123456789";
    let (status, v, text) = rig
        .post("openai", json!({"method": "key", "token": secret}))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["state"], "done");
    assert_eq!(v["credential"]["kind"], "api_key");
    assert_eq!(v["key_usable"], true);
    assert!(!text.contains(secret), "{text}");
    assert_eq!(
        rig.store.get("openai"),
        Some(Credential::ApiKey {
            key: secret.into(),
            flow: None
        })
    );

    let (_, listed) = rig.get("/llmman/providers").await;
    let (_, one) = rig.get("/llmman/providers/openai").await;
    for v in [listed.to_string(), one.to_string()] {
        assert!(!v.contains(secret), "{v}");
    }
    let openai = listed["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "openai")
        .unwrap();
    assert_eq!(openai["key_set"], true);
    assert_eq!(openai["credential"]["kind"], "api_key");
    let (_, methods) = rig.get("/llmman/providers/openai/login").await;
    assert!(!methods.to_string().contains(secret));

    let (status, v, _) = rig.post("anthropic", json!({"token": setup_token()})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["method"], "setup-token");
}

#[tokio::test]
async fn a_setup_token_is_checked_and_a_refusal_does_not_repeat_it() {
    let rig = Rig::new(true).await;
    let (status, v, text) = rig
        .post(
            "anthropic",
            json!({"method": "setup-token", "token": setup_token()}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["credential"]["kind"], "token");
    assert!(!text.contains(&setup_token()));
    assert!(matches!(
        rig.store.get("anthropic"),
        Some(Credential::Token { flow: Some(f), .. }) if f == "anthropic-setup-token"
    ));

    let wrong = "sk-ant-api03-this-is-not-a-setup-token";
    let (status, v, text) = rig
        .post(
            "anthropic",
            json!({"method": "setup-token", "token": wrong}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("sk-ant-oat01-"));
    assert!(!text.contains(wrong), "{text}");
    assert!(rig.store.get("anthropic").is_some());

    for body in [
        json!({"method": "key"}),
        json!({"method": "key", "token": "  "}),
    ] {
        let (status, _, _) = rig.post("openai", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let (status, v, _) = rig
        .post("openai", json!({"method": "no-such-method", "token": "k"}))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("key"));
    assert!(rig.store.get("openai").is_none());
}

#[tokio::test]
async fn a_device_login_is_pending_until_approved_then_done() {
    let rig = Rig::new(true).await;
    rig.script_chatgpt(vec![pending()]);

    let (status, v, text) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["state"], "pending");
    assert_eq!(v["step"]["kind"], "device");
    assert_eq!(v["step"]["user_code"], "ABCD-1234");
    assert_eq!(
        v["step"]["url"],
        format!("{}/codex/device", rig.server.origin)
    );
    assert_eq!(v["step"]["expires_in"], 900);
    let flow = v["flow"].as_str().unwrap().to_string();

    rig.permits.allow(2);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let (status, v) = rig.get(&format!("/llmman/logins/{flow}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["state"], "pending");
    assert_eq!(v["step"]["user_code"], "ABCD-1234");
    assert!(v["step"]["expires_in"].as_u64().unwrap() <= 900);
    assert!(!rig
        .server
        .fake
        .hits("/api/accounts/deviceauth/token")
        .is_empty());
    assert!(rig.store.get("openai-chatgpt").is_none());

    rig.server
        .fake
        .on("/api/accounts/deviceauth/token", vec![approved()]);
    rig.permits.allow(1);
    let done = rig.until(&flow, "done").await;
    assert!(done.get("step").is_none());
    assert!(!done.to_string().contains("secret"));
    assert!(matches!(
        rig.store.get("openai-chatgpt"),
        Some(Credential::OAuth(o)) if o.access == "access-secret-1"
    ));
    let (_, provider) = rig.get("/llmman/providers/openai-chatgpt").await;
    assert_eq!(provider["credential"]["kind"], "oauth");
    assert_eq!(provider["key_set"], true);
    assert!(!provider.to_string().contains("secret"));
}

#[tokio::test]
async fn a_device_login_that_is_denied_or_broken_ends_failed_with_a_reason() {
    let rig = Rig::new(true).await;
    rig.script_chatgpt(vec![(500, json!({}))]);
    let (_, v, _) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    let flow = v["flow"].as_str().unwrap().to_string();
    rig.permits.allow(1);
    let failed = rig.until(&flow, "failed").await;
    assert!(
        failed["error"].as_str().unwrap().contains("HTTP 500"),
        "{failed}"
    );
    assert!(failed.get("step").is_none());
    assert!(rig.store.get("openai-chatgpt").is_none());

    // A server without device codes fails the start itself.
    rig.server
        .fake
        .on("/api/accounts/deviceauth/usercode", vec![(404, json!({}))]);
    let (status, v, _) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(v["error"].as_str().unwrap().contains("not enabled"));
}

#[tokio::test]
async fn cancelling_a_device_flow_stops_the_polling_and_stores_nothing() {
    let rig = Rig::new(true).await;
    rig.script_chatgpt(vec![approved()]);
    let (_, v, _) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    let flow = v["flow"].as_str().unwrap().to_string();

    let (status, v) = rig.delete(&format!("/llmman/logins/{flow}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["state"], "cancelled");
    // Even an approval that arrives now is not taken.
    rig.permits.allow(5);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let (_, v) = rig.get(&format!("/llmman/logins/{flow}")).await;
    assert_eq!(v["state"], "cancelled");
    assert!(rig
        .server
        .fake
        .hits("/api/accounts/deviceauth/token")
        .is_empty());
    assert!(rig.store.get("openai-chatgpt").is_none());

    let (status, _) = rig.delete("/llmman/logins/no-such-flow").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = rig.get("/llmman/logins/no-such-flow").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_new_login_for_a_provider_cancels_the_one_waiting() {
    let rig = Rig::new(true).await;
    rig.script_chatgpt(vec![pending()]);
    let (_, first, _) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    let first = first["flow"].as_str().unwrap().to_string();
    let (_, second, _) = rig
        .post("openai-chatgpt", json!({"method": "device"}))
        .await;
    let second = second["flow"].as_str().unwrap().to_string();
    assert_ne!(first, second);

    let (_, v) = rig.get(&format!("/llmman/logins/{first}")).await;
    assert_eq!(v["state"], "cancelled");
    let (_, v) = rig.get(&format!("/llmman/logins/{second}")).await;
    assert_eq!(v["state"], "pending");

    rig.server.fake.on(
        "/oauth2/device/code",
        vec![(
            200,
            json!({"device_code": "dc", "user_code": "WXYZ-1", "interval": 5, "expires_in": 600,
                   "verification_uri": format!("{}/device", rig.server.origin)}),
        )],
    );
    rig.server.fake.on(
        "/oauth2/token",
        vec![(400, json!({"error": "authorization_pending"}))],
    );
    let (status, other, text) = rig.post("xai-supergrok", json!({"method": "device"})).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(other["step"]["user_code"], "WXYZ-1");
    assert_eq!(other["step"]["expires_in"], 600);
    let (_, v) = rig.get(&format!("/llmman/logins/{second}")).await;
    assert_eq!(v["state"], "pending");

    // Pasting a key replaces a flow too: it cannot finish over the key.
    let (status, _, _) = rig
        .post(
            "openai-chatgpt",
            json!({"method": "key", "token": "sk-pasted-1234"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (_, v) = rig.get(&format!("/llmman/logins/{second}")).await;
    assert_eq!(v["state"], "cancelled");

    let xai = other["flow"].as_str().unwrap().to_string();
    let (status, _) = rig.delete("/llmman/providers/xai-supergrok/login").await;
    assert_eq!(status, StatusCode::OK);
    let (_, v) = rig.get(&format!("/llmman/logins/{xai}")).await;
    assert_eq!(v["state"], "cancelled");
}

#[tokio::test]
async fn a_browser_login_returns_through_the_daemons_listener() {
    let rig = Rig::new(true).await;
    rig.server.fake.on(
        "/api/v1/auth/keys",
        vec![(200, json!({"key": "sk-or-v1-minted-secret"}))],
    );
    let (status, v, text) = rig.post("openrouter", json!({"method": "oauth"})).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["state"], "pending");
    assert_eq!(v["step"]["kind"], "browser");
    let url = v["step"]["url"].as_str().unwrap().to_string();
    assert!(
        url.starts_with(&format!("{}/auth?", rig.server.origin)),
        "{url}"
    );
    let flow = v["flow"].as_str().unwrap().to_string();

    let (_, v) = rig.get(&format!("/llmman/logins/{flow}")).await;
    assert_eq!(v["state"], "pending");
    assert_eq!(v["step"]["url"], url);

    browser_returns(&url, "the-code");
    let done = rig.until(&flow, "done").await;
    assert!(!done.to_string().contains("minted"));
    assert_eq!(
        rig.store.get("openrouter"),
        Some(Credential::ApiKey {
            key: "sk-or-v1-minted-secret".into(),
            flow: Some("openrouter-oauth".into())
        })
    );
}

#[tokio::test]
async fn cancelling_a_browser_flow_closes_its_listener() {
    let rig = Rig::new(true).await;
    let (_, v, _) = rig.post("openrouter", json!({"method": "oauth"})).await;
    let url = v["step"]["url"].as_str().unwrap().to_string();
    let flow = v["flow"].as_str().unwrap().to_string();
    let port = callback_port(&url);
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_ok());

    let (status, v) = rig.delete(&format!("/llmman/logins/{flow}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["state"], "cancelled");
    assert!(
        std::net::TcpStream::connect(("127.0.0.1", port)).is_err(),
        "the listener is still open"
    );
    assert!(rig.store.get("openrouter").is_none());
}

/// A request as another computer's client: the peer address is not
/// loopback, which only the connection can say.
async fn as_remote(
    state: &AppState,
    method: &str,
    path: &str,
    peer: [u8; 4],
    forwarded: bool,
    body: Value,
) -> (StatusCode, Value, String) {
    let mut request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header("authorization", format!("Bearer {KEY}"))
        .header("content-type", "application/json");
    if forwarded {
        request = request.header("x-forwarded-for", "203.0.113.9");
    }
    let mut request = request
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from((peer, 5000))));
    let response = build_router(state.clone(), false)
        .oneshot(request)
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::Null),
        text,
    )
}

#[tokio::test]
async fn a_browser_login_is_refused_for_a_client_on_another_computer() {
    let rig = Rig::new(true).await;
    for (peer, forwarded) in [([10, 0, 0, 9], false), ([127, 0, 0, 1], true)] {
        let (status, v, _) = as_remote(
            &rig.state,
            "POST",
            "/llmman/providers/openrouter/login",
            peer,
            forwarded,
            json!({"method": "oauth"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{peer:?} {forwarded}");
        let message = v["error"].as_str().unwrap();
        assert!(message.contains("computer running llmman"), "{message}");
        assert!(message.contains("device-code"), "{message}");
    }
    assert!(rig.server.fake.hits("/api/v1/auth/keys").is_empty());

    let (status, v, _) = as_remote(
        &rig.state,
        "GET",
        "/llmman/providers/openrouter/login",
        [10, 0, 0, 9],
        false,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["loopback"], false);
    assert!(v["methods"][0]["unavailable"]
        .as_str()
        .unwrap()
        .contains("computer running llmman"));

    // Local methods read this computer's files: not for a remote client.
    let (status, v, _) = as_remote(
        &rig.state,
        "POST",
        "/llmman/providers/anthropic/login",
        [10, 0, 0, 9],
        false,
        json!({"method": "token-file", "file": "/etc/hostname"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(v["error"].as_str().unwrap().contains("paste"));

    let (status, v, text) = as_remote(
        &rig.state,
        "POST",
        "/llmman/providers/openai/login",
        [10, 0, 0, 9],
        false,
        json!({"method": "key", "token": "sk-remote-paste-1234"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["state"], "done");
    assert!(!text.contains("sk-remote-paste-1234"));
    rig.script_chatgpt(vec![pending()]);
    let (status, v, text) = as_remote(
        &rig.state,
        "POST",
        "/llmman/providers/openai-chatgpt/login",
        [10, 0, 0, 9],
        false,
        json!({"method": "device"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(v["step"]["user_code"], "ABCD-1234");
    rig.delete(&format!("/llmman/logins/{}", v["flow"].as_str().unwrap()))
        .await;
}

#[tokio::test]
async fn a_command_needs_a_keyed_daemon() {
    let keyless = Rig::new(false).await;
    let r = keyless
        .client
        .post(keyless.route("/llmman/providers/openai/login"))
        .json(&json!({"method": "command", "command": "echo sk-from-command-1234"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    let v: Value = r.json().await.unwrap();
    assert!(v["error"].as_str().unwrap().contains("API key"));
    assert!(keyless.store.get("openai").is_none());
    let listed: Value = keyless
        .client
        .get(keyless.route("/llmman/providers/openai/login"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let command = listed["methods"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "command")
        .unwrap();
    assert!(command["unavailable"].as_str().unwrap().contains("API key"));
    drop(keyless);

    #[cfg(unix)]
    {
        let rig = Rig::new(true).await;
        let (status, v, text) = rig
            .post(
                "openai",
                json!({"method": "command", "command": "echo sk-from-command-1234"}),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(v["credential"]["kind"], "command");
        assert!(!text.contains("sk-from-command-1234"));
        let (status, v, text) = rig
            .post(
                "openai",
                json!({"method": "command", "command": "exit 3 # sk-leaky-1234"}),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert!(!text.contains("sk-leaky-1234"), "{text}");
        assert!(v["error"].as_str().unwrap().contains("did not yield"));
    }
}

#[tokio::test]
async fn a_method_that_wants_a_prompt_fails_clearly_instead_of_reading_stdin() {
    let rig = Rig::new(true).await;
    // Entra asks for a tenant and an application when none is sent.
    let (status, v, _) = rig
        .post(
            "openai",
            json!({"method": "client-credentials", "token": "s3cr3t-value"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = v["error"].as_str().unwrap();
    assert!(
        message.contains("cannot answer") || message.contains("required"),
        "{message}"
    );
    assert!(!message.contains("s3cr3t-value"));
    assert!(rig.store.get("openai").is_none());
}

#[tokio::test]
async fn signing_out_removes_the_login_and_says_what_remains() {
    let rig = Rig::new(true).await;
    rig.post(
        "openai",
        json!({"method": "key", "token": "sk-out-1234567"}),
    )
    .await;
    assert!(rig.store.get("openai").is_some());
    let (status, v) = rig.delete("/llmman/providers/openai/login").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["removed"], true);
    assert_eq!(v["config_key"], false);
    assert!(v.get("credential").is_none() || v["credential"].is_null());
    assert!(rig.store.get("openai").is_none());
    let (_, v) = rig.delete("/llmman/providers/openai/login").await;
    assert_eq!(v["removed"], false);
    let (status, _) = rig.delete("/llmman/providers/no-such-provider/login").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_old_key_route_still_works_beside_the_login() {
    let rig = Rig::new(true).await;
    let r = rig
        .client
        .put(rig.route("/llmman/providers/anthropic/key"))
        .bearer_auth(KEY)
        .json(&json!({"api_key": "sk-old-route-1234"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let (_, v) = rig.get("/llmman/providers/anthropic").await;
    assert_eq!(v["credential"]["kind"], "config");
    // A login outranks the file's key, and signing out reports the file's.
    rig.post(
        "anthropic",
        json!({"method": "key", "token": "sk-new-route-1234"}),
    )
    .await;
    let (_, v) = rig.get("/llmman/providers/anthropic").await;
    assert_eq!(v["credential"]["kind"], "api_key");
    let (_, v) = rig.delete("/llmman/providers/anthropic/login").await;
    assert_eq!(v["config_key"], true);
    assert_eq!(v["credential"]["kind"], "config");
}
