use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use serde_json::json;

use super::*;
use crate::storage::OciStore;

const GOOD: &str = "nvapi-good";
const LEGACY: &str = "bGVnYWN5";

/// The paths and contents of a version's files.
type Files = Vec<(&'static str, &'static [u8])>;

/// A made-up NGC with one model, `org/team/m` and `org/m`, on both routes.
struct Mock {
    /// Newest first.
    versions: Vec<(&'static str, Files)>,
    latest: Option<&'static str>,
    gated: bool,
    /// What the org route answers a valid key.
    with_key: u16,
    /// Listed instead of the real sha256 of every file.
    sha256: Option<&'static str>,
    page_size: usize,
    token_lasts: i64,
    /// What the host downloads redirect to answers.
    cdn: u16,
}

impl Default for Mock {
    fn default() -> Self {
        Self {
            versions: vec![("v2", WEIGHTS.to_vec())],
            latest: Some("v2"),
            gated: false,
            with_key: 200,
            sha256: None,
            page_size: 100,
            token_lasts: 0,
            cdn: 200,
        }
    }
}

const WEIGHTS: &[(&str, &[u8])] = &[
    ("README.md", b""),
    ("config.json", b"{}"),
    ("sub/dir/model.safetensors", b"weights"),
];

#[derive(Default)]
struct Seen {
    /// `path?query` and the `Authorization` of every request to the API.
    api: Vec<(String, Option<String>)>,
    /// The same of the host downloads redirect to.
    cdn: Vec<(String, Option<String>)>,
    tokens: usize,
}

struct Running {
    base: String,
    seen: Arc<Mutex<Seen>>,
}

fn answer(status: u16, body: impl Into<Body>) -> Response<Body> {
    Response::builder()
        .status(StatusCode::from_u16(status).unwrap())
        .body(body.into())
        .unwrap()
}

fn auth_of(request: &Request<Body>) -> Option<String> {
    let value = request.headers().get("authorization")?;
    Some(value.to_str().unwrap().to_string())
}

impl Mock {
    async fn start(self) -> Running {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let files: BTreeMap<String, &'static [u8]> = self
            .versions
            .iter()
            .flat_map(|(v, files)| files.iter().map(move |(p, b)| (format!("/{v}/{p}"), *b)))
            .collect();
        let log = seen.clone();
        let status = self.cdn;
        let cdn = serve(move |request| {
            let path = request.uri().path().to_string();
            log.lock()
                .unwrap()
                .cdn
                .push((path.clone(), auth_of(&request)));
            answer(status, files[&path])
        })
        .await;
        let log = seen.clone();
        let mock = Arc::new(self);
        let base = serve(move |request| mock.handle(&cdn, &log, &request)).await;
        Running { base, seen }
    }

    fn handle(&self, cdn: &str, log: &Mutex<Seen>, request: &Request<Body>) -> Response<Body> {
        let (path, auth) = (request.uri().path(), auth_of(request));
        let mut log = log.lock().unwrap();
        log.api.push((request.uri().to_string(), auth.clone()));
        if path == "/token" {
            let basic =
                base64::engine::general_purpose::STANDARD.encode(format!("$oauthtoken:{LEGACY}"));
            if auth != Some(format!("Basic {basic}")) {
                return answer(401, "");
            }
            log.tokens += 1;
            let token = format!("token{}", log.tokens);
            let body = json!({"token": token, "expires_in": self.token_lasts});
            return answer(200, body.to_string());
        }
        let valid = auth.is_some_and(|a| {
            a == format!("Bearer {GOOD}") || a == format!("Bearer token{}", log.tokens)
        });
        if path == "/users/me" {
            return answer(if valid { 200 } else { 401 }, "{}");
        }
        let guest = ["/models/org/team/m", "/models/org/m"];
        let org = ["/org/org/team/team/models/m", "/org/org/models/m"];
        let under = |roots: [&str; 2]| roots.iter().find_map(|r| path.strip_prefix(r));
        let rest = match (under(guest), under(org)) {
            (Some(rest), _) if self.gated && !rest.is_empty() => {
                return answer(403, "Artifact is not Guest accessible!")
            }
            (Some(rest), _) => rest,
            (_, Some(_)) if !valid => return answer(401, "Authentication Failed"),
            (_, Some(_)) if self.with_key != 200 => return answer(self.with_key, ""),
            (_, Some(rest)) => rest,
            _ if path.starts_with("/org/") => return answer(403, "Access Denied"),
            _ => return answer(404, ""),
        };
        let page = request
            .uri()
            .query()
            .and_then(|q| q.strip_prefix("page-number="))
            .map_or(0, |n| n.parse::<usize>().unwrap());
        self.model(cdn, rest, page)
    }

    /// What is under a model's URL, `rest` being the path from there.
    fn model(&self, cdn: &str, rest: &str, page: usize) -> Response<Body> {
        let paged = |name: &str, items: Vec<serde_json::Value>| {
            let pages = items.len().div_ceil(self.page_size);
            let start = (page * self.page_size).min(items.len());
            let end = (start + self.page_size).min(items.len());
            let body = json!({
                name: items[start..end],
                "paginationInfo": {"index": page, "totalPages": pages},
            });
            answer(200, body.to_string())
        };
        if rest.is_empty() {
            let body = json!({"model": {"latestVersionIdStr": self.latest}});
            return answer(200, body.to_string());
        }
        if rest == "/versions" {
            let listed = self.versions.iter().enumerate().map(|(i, (v, files))| {
                let weights = files.iter().any(|(p, _)| p.ends_with(".safetensors"));
                json!({
                    "versionId": v,
                    "createdDate": format!("2026-12-{:02}T00:00:00.000Z", 28 - i),
                    "totalSizeInBytes": if weights { 7_000_000_000_u64 } else { 900 },
                })
            });
            return paged("modelVersions", listed.collect());
        }
        let rest = rest.strip_prefix("/versions/").unwrap();
        let (version, rest) = rest.split_once('/').unwrap_or((rest, ""));
        let Some((_, files)) = self.versions.iter().find(|(v, _)| *v == version) else {
            return answer(404, "Model version not found");
        };
        match rest.strip_prefix("files") {
            None => answer(200, "{}"),
            Some("") => {
                let listed = files.iter().map(|(path, bytes)| {
                    use sha2::Digest as _;
                    let sum = base64::engine::general_purpose::STANDARD
                        .encode(sha2::Sha256::digest(bytes));
                    json!({
                        "path": path,
                        "sizeInBytes": bytes.len(),
                        "sha256_base64": self.sha256.unwrap_or(&sum),
                    })
                });
                paged("modelFiles", listed.collect())
            }
            Some(path) => Response::builder()
                .status(302)
                .header("location", format!("{cdn}/{version}{path}"))
                .body(Body::empty())
                .unwrap(),
        }
    }
}

async fn serve(
    handle: impl Fn(Request<Body>) -> Response<Body> + Clone + Send + Sync + 'static,
) -> String {
    let app = axum::Router::new().fallback(move |request: Request<Body>| {
        let reply = handle(request);
        async move { reply }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    base
}

impl Running {
    fn api(&self, key: Option<&str>) -> Api {
        let key = find_key(|_| None, || key.map(str::to_string));
        Api::new(&self.base, &self.base, key).unwrap()
    }

    async fn pull(&self, dir: &Path, reference: &str, key: Option<&str>) -> Result<()> {
        self.pull_over(dir, reference, key, None).await
    }

    async fn pull_over(
        &self,
        dir: &Path,
        reference: &str,
        key: Option<&str>,
        replaces: Option<&str>,
    ) -> Result<()> {
        let target = Target {
            layout_dir: dir,
            progress_key: "",
            store_as: None,
            replaces,
        };
        let rest = reference.strip_prefix("ngc://").unwrap();
        pull_with(|| Ok(self.api(key)), reference, rest, &target).await
    }

    /// The error of a pull into an empty store.
    async fn refusal(&self, reference: &str, key: Option<&str>) -> anyhow::Error {
        let dir = tempfile::tempdir().unwrap();
        let err = self.pull(dir.path(), reference, key).await.unwrap_err();
        assert!(OciStore::open(dir.path()).unwrap().find(reference).is_err());
        for secret in [GOOD, LEGACY, "nvapi-bad"] {
            assert!(!format!("{err:?}").contains(secret), "{err:?}");
        }
        err
    }

    fn downloads(&self) -> Vec<String> {
        let seen = self.seen.lock().unwrap();
        seen.cdn.iter().map(|(path, _)| path.clone()).collect()
    }

    fn requests(&self) -> Vec<String> {
        let seen = self.seen.lock().unwrap();
        seen.api.iter().map(|(path, _)| path.clone()).collect()
    }
}

fn manifest(dir: &Path, reference: &str) -> (String, oci::Manifest) {
    let digest = OciStore::open(dir).unwrap().find(reference).unwrap().digest;
    let bytes = oci::read_blob(dir, &digest).unwrap();
    (digest, serde_json::from_slice(&bytes).unwrap())
}

fn revision(dir: &Path, reference: &str) -> String {
    let (_, manifest) = manifest(dir, reference);
    manifest.annotations.unwrap()[oci::ANNOTATION_REVISION].clone()
}

fn paths(manifest: &oci::Manifest) -> Vec<&str> {
    let path = |l: &'_ oci::Descriptor| l.annotation(oci::ANNOTATION_FILEPATH).is_some();
    assert!(manifest.layers.iter().all(path));
    let layers = manifest.layers.iter();
    layers
        .filter_map(|l| l.annotation(oci::ANNOTATION_FILEPATH))
        .collect()
}

fn holds(dir: &Path, needle: &str) -> bool {
    std::fs::read_dir(dir).unwrap().any(|entry| {
        let path = entry.unwrap().path();
        match path.is_dir() {
            true => holds(&path, needle),
            false => String::from_utf8_lossy(&std::fs::read(path).unwrap()).contains(needle),
        }
    })
}

#[test]
fn a_reference_is_a_model_and_perhaps_a_version() {
    let read = |rest| {
        let (model, version) = parse(rest).unwrap();
        (model.to_string(), version.map(str::to_string), model.page())
    };
    let v = Some("hf-1_a.b".to_string());
    let page = format!("{CATALOG}/orgs/org/teams/team/models/m");
    assert_eq!(read("org/team/m:hf-1_a.b"), ("org/team/m".into(), v, page));
    let page = format!("{CATALOG}/orgs/org/models/m");
    assert_eq!(read("org/m"), ("org/m".into(), None, page));
    for bad in [
        "m", "", "a/b/c/d", "a//b", "a/b:", "a/../b", "a/b:c:d", "a/b#c", "a/b:c/d",
    ] {
        let err = parse(bad).err().expect(bad).to_string();
        assert!(err.contains("ngc://org[/team]/model[:version]"), "{err}");
    }
    let err = parse("org/m:v?file=a.bin").err().unwrap().to_string();
    assert!(
        err.contains("use ngc://org/m:v") && !err.contains('\n'),
        "{err}"
    );
}

#[test]
fn the_environment_comes_before_the_stored_login_in_nvidias_order() {
    let found = |cli: &str, api: &str, stored: Option<&str>| {
        let env = |var: &str| match var {
            "NGC_CLI_API_KEY" => Some(cli.to_string()),
            "NGC_API_KEY" => Some(api.to_string()),
            _ => panic!("{var}"),
        };
        find_key(env, || stored.map(str::to_string)).map(|k| k.secret.expose().to_string())
    };
    assert_eq!(found("a", "b", Some("c")).as_deref(), Some("a"));
    assert_eq!(found(" ", " b\n", Some("c")).as_deref(), Some("b"));
    assert_eq!(found("", "", Some("c")).as_deref(), Some("c"));
    assert_eq!(found("", "", None), None);
}

#[tokio::test]
async fn without_a_key_every_page_of_the_guest_route_is_pulled() {
    let mock = Mock {
        page_size: 1,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let dir = tempfile::tempdir().unwrap();
    let reference = "ngc://org/team/m:v2";
    ngc.pull(dir.path(), reference, None).await.unwrap();

    let (_, manifest) = manifest(dir.path(), reference);
    assert_eq!(
        paths(&manifest),
        ["README.md", "config.json", "sub/dir/model.safetensors"]
    );
    let weights = oci::read_blob(dir.path(), &manifest.layers[2].digest).unwrap();
    assert_eq!(weights, b"weights");
    assert_eq!(revision(dir.path(), reference), "v2");
    let seen = ngc.seen.lock().unwrap();
    for (path, auth) in &seen.api {
        assert!(path.starts_with("/models/org/team/m/"), "{path}");
        assert_eq!(*auth, None);
    }
}

#[tokio::test]
async fn a_key_takes_the_org_route_and_is_not_sent_to_the_redirect_target() {
    let mock = Mock {
        gated: true,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    for (reference, route) in [
        ("ngc://org/team/m:v2", "/org/org/team/team/models/m/"),
        ("ngc://org/m:v2", "/org/org/models/m/"),
    ] {
        ngc.seen.lock().unwrap().api.clear();
        let dir = tempfile::tempdir().unwrap();
        ngc.pull(dir.path(), reference, Some(GOOD)).await.unwrap();
        assert!(!holds(dir.path(), GOOD));
        for (path, auth) in &ngc.seen.lock().unwrap().api {
            assert!(path.starts_with(route), "{path}");
            assert_eq!(auth.as_deref(), Some("Bearer nvapi-good"));
        }
    }
    let seen = ngc.seen.lock().unwrap();
    assert_eq!(seen.cdn.len(), 2 * WEIGHTS.len());
    assert!(seen.cdn.iter().all(|(_, auth)| auth.is_none()));
}

#[tokio::test]
async fn an_older_key_is_exchanged_for_a_token() {
    let mock = Mock {
        gated: true,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let dir = tempfile::tempdir().unwrap();
    let reference = "ngc://org/team/m:v2";
    ngc.pull(dir.path(), reference, Some(LEGACY)).await.unwrap();
    let seen = ngc.seen.lock().unwrap();
    assert_eq!(
        seen.api[0].0,
        "/token?service=ngc&scope=group/ngc:org&scope=group/ngc:org/team"
    );
    for (_, auth) in &seen.api[1..] {
        assert_eq!(auth.as_deref(), Some("Bearer token1"));
    }
}

#[tokio::test]
async fn a_token_is_renewed_before_it_ends() {
    let mock = Mock {
        token_lasts: 1,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let api = ngc.api(Some(LEGACY));
    let (model, _) = parse("org/m").unwrap();
    let lasts = api.sign_in(&model).await.unwrap();
    assert_eq!(lasts, Some(Duration::from_secs(1)));
    let renewed = async {
        while ngc.seen.lock().unwrap().tokens < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::select! {
        () = renewed => {}
        never = api.keep_signed_in(&model, lasts) => match never {},
        () = tokio::time::sleep(Duration::from_secs(30)) => panic!("not renewed"),
    }
}

#[tokio::test]
async fn no_version_and_latest_are_the_newest_one() {
    let ngc = Mock::default().start().await;
    for reference in ["ngc://org/m", "ngc://org/m:latest"] {
        let dir = tempfile::tempdir().unwrap();
        ngc.pull(dir.path(), reference, None).await.unwrap();
        assert_eq!(revision(dir.path(), reference), "v2");
    }
}

#[tokio::test]
async fn a_version_really_named_latest_is_used() {
    let mock = Mock {
        versions: vec![("v2", WEIGHTS.to_vec()), ("latest", WEIGHTS.to_vec())],
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let dir = tempfile::tempdir().unwrap();
    let reference = "ngc://org/m:latest";
    ngc.pull(dir.path(), reference, None).await.unwrap();
    assert_eq!(revision(dir.path(), reference), "latest");
}

#[tokio::test]
async fn a_newest_version_without_weights_downloads_nothing_and_names_others() {
    let config = vec![("config.json", &b"{}"[..])];
    let mock = Mock {
        versions: vec![
            ("config-v3", config),
            ("v2", WEIGHTS.to_vec()),
            ("v1", WEIGHTS.to_vec()),
        ],
        latest: Some("config-v3"),
        page_size: 1,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let err = ngc.refusal("ngc://org/team/m", None).await.to_string();
    assert_eq!(ngc.downloads(), [""; 0]);
    let mut lines = err.lines();
    assert!(lines
        .next()
        .unwrap()
        .contains("the newest version of ngc://org/team/m, config-v3, has no model weights"));
    assert!(lines.next().unwrap().trim_start().starts_with("v2  "));
    assert!(lines.next().unwrap().trim_start().starts_with("v1  "));
    let example = "Name one, for example: llmman pull ngc://org/team/m:v2";
    assert_eq!(lines.next(), Some(example));
}

#[tokio::test]
async fn a_file_that_does_not_match_its_listed_sha256_is_refused() {
    let mock = Mock {
        sha256: Some("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="),
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let err = format!("{:#}", ngc.refusal("ngc://org/m:v2", None).await);
    assert!(err.contains("NGC lists 0000"), "{err}");
}

#[tokio::test]
async fn a_listed_sha256_that_is_not_one_is_refused() {
    for sha256 in ["YWJj", "not base64"] {
        let mock = Mock {
            sha256: Some(sha256),
            ..Mock::default()
        };
        let ngc = mock.start().await;
        let err = format!("{:#}", ngc.refusal("ngc://org/m:v2", None).await);
        assert!(err.contains(&format!("NGC lists {sha256:?}")), "{err}");
        assert_eq!(ngc.downloads(), [""; 0]);
    }
    // One that is not given is no error.
    let mock = Mock {
        sha256: Some(""),
        ..Mock::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let ngc = mock.start().await;
    ngc.pull(dir.path(), "ngc://org/m:v2", None).await.unwrap();
}

#[tokio::test]
async fn a_refusal_of_the_download_host_is_not_blamed_on_the_key_or_the_model() {
    for cdn in [401, 403, 404] {
        let ngc = Mock {
            cdn,
            ..Mock::default()
        };
        let ngc = ngc.start().await;
        for key in [None, Some(GOOD)] {
            let err = format!("{:#}", ngc.refusal("ngc://org/m:v2", key).await);
            assert!(err.contains("NGC download "), "{err}");
            assert!(err.contains(&format!("HTTP {cdn}")), "{err}");
        }
    }
}

#[tokio::test]
async fn a_stored_file_is_not_fetched_again() {
    let ngc = Mock::default().start().await;
    let dir = tempfile::tempdir().unwrap();
    oci::ensure_layout(dir.path()).unwrap();
    oci::write_blob(dir.path(), "x", b"weights").unwrap();
    ngc.pull(dir.path(), "ngc://org/m:v2", None).await.unwrap();
    let mut fetched = ngc.downloads();
    fetched.sort();
    assert_eq!(fetched, ["/v2/README.md", "/v2/config.json"]);
    // The whole model is stored now: NGC is not even asked.
    let asked = ngc.requests().len();
    ngc.pull(dir.path(), "ngc://org/m:v2", None).await.unwrap();
    assert_eq!(ngc.requests().len(), asked);
}

#[tokio::test]
async fn a_newer_version_moves_a_reference_without_one() {
    let dir = tempfile::tempdir().unwrap();
    let reference = "ngc://org/m";
    let old = Mock {
        versions: vec![("v1", WEIGHTS.to_vec())],
        latest: Some("v1"),
        ..Mock::default()
    };
    let old = old.start().await;
    old.pull(dir.path(), reference, None).await.unwrap();
    let (stored, _) = manifest(dir.path(), reference);
    let moved = |ngc: &Running| {
        let (api, stored) = (ngc.api(None), stored.clone());
        let dir = dir.path();
        async move { moved_with(api, "org/m", dir, &stored).await }
    };
    assert!(!moved(&old).await.unwrap());

    let new = Mock::default().start().await;
    assert!(moved(&new).await.unwrap());
    new.pull_over(dir.path(), reference, None, Some(&stored))
        .await
        .unwrap();
    assert_eq!(revision(dir.path(), reference), "v2");
    assert_eq!(
        new.downloads(),
        [""; 0],
        "both versions have the same files"
    );

    let changed = vec![("model.safetensors", &b"other"[..])];
    let republished = Mock {
        versions: vec![("v1", changed)],
        latest: Some("v1"),
        ..Mock::default()
    };
    assert!(moved(&republished.start().await).await.unwrap());
}

#[tokio::test]
async fn a_refused_model_names_the_next_step() {
    let gated = Mock {
        gated: true,
        ..Mock::default()
    };
    let ngc = gated.start().await;
    let page = format!("{CATALOG}/orgs/org/teams/team/models/m");
    let err = ngc.refusal("ngc://org/team/m:v2", None).await.to_string();
    for part in [
        "ngc://org/team/m:v2 needs",
        &page,
        "llmman login ngc.nvidia.com",
        KEYS_PAGE,
    ] {
        assert!(err.contains(part), "{part}: {err}");
    }
    let err = ngc.refusal("ngc://org/team/m:v2", Some("nvapi-bad")).await;
    assert!(err.to_string().contains("did not accept the key"), "{err}");
    assert!(
        !ngc.requests().last().unwrap().starts_with("/models"),
        "a wrong key is not retried as a guest"
    );
    let err = ngc.refusal("ngc://org/team/m:v2", Some("wrong")).await;
    assert!(err.to_string().contains("did not accept the key"), "{err}");
    for with_key in [402, 403] {
        let mock = Mock {
            with_key,
            ..Mock::default()
        };
        let ngc = mock.start().await;
        let err = ngc.refusal("ngc://org/team/m:v2", Some(GOOD)).await;
        let text = err.to_string();
        assert!(
            text.contains("has no access to ngc://org/team/m:v2"),
            "{text}"
        );
        assert!(text.contains(&page), "{text}");
    }
}

#[tokio::test]
async fn an_unknown_model_or_version_is_not_found() {
    let ngc = Mock::default().start().await;
    let err = ngc.refusal("ngc://org/other", None).await;
    assert!(crate::storage::oci::is_source_not_found(&err));
    assert!(err.to_string().contains("no model org/other"), "{err}");
    let err = ngc.refusal("ngc://org/other:v2", None).await;
    assert!(err.to_string().contains("no model org/other"), "{err}");
    let err = ngc.refusal("ngc://org/other:v2", Some(GOOD)).await;
    assert!(crate::storage::oci::is_source_not_found(&err));
    assert!(err.to_string().contains("no model org/other"), "{err}");
    let err = ngc.refusal("ngc://org/m:v9", None).await;
    assert!(crate::storage::oci::is_source_not_found(&err));
    let err = err.to_string();
    assert!(err.contains("no version v9 of org/m"), "{err}");
    assert!(err.contains("llmman pull ngc://org/m:v2"), "{err}");
}

#[tokio::test]
async fn a_login_is_checked_then_stored_for_pulls_until_logout() {
    let mock = Mock {
        gated: true,
        ..Mock::default()
    };
    let ngc = mock.start().await;
    let home = tempfile::tempdir().unwrap();
    let store = Store::at(home.path().join("credentials.json"));
    for wrong in ["nvapi-bad", "wrong", " "] {
        let err = login_at(&ngc.base, &ngc.base, wrong, &store).await;
        assert!(!format!("{:?}", err.unwrap_err()).contains("nvapi-bad"));
        assert!(store.get(HOST).is_none());
    }
    for key in [LEGACY, GOOD] {
        login_at(&ngc.base, &ngc.base, &format!("{key}\n"), &store)
            .await
            .unwrap();
        let read = stored_key(Some(store.clone()));
        assert_eq!(read.as_deref(), Some(key));
        let dir = tempfile::tempdir().unwrap();
        ngc.pull(dir.path(), "ngc://org/m:v2", read.as_deref())
            .await
            .unwrap();
    }
    assert!(store.remove(HOST).unwrap());
    assert_eq!(stored_key(Some(store)), None);
}
