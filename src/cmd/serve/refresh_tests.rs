//! An explicit pull of a stored model, against a registry on loopback.

use std::collections::{HashMap, HashSet};

use super::error_tests::call;
use super::refresh::{is_pinned, pull_explicit, PullOutcome, PullResult};
use super::test_support::*;
use super::*;
use crate::storage::oci::{Descriptor, Manifest};
use serde_json::{json, Value};

/// What the registry holds and does.
#[derive(Default)]
struct Shelf {
    /// Tag to manifest digest.
    tags: HashMap<String, String>,
    blobs: HashMap<String, Vec<u8>>,
    /// Blobs it refuses to send.
    withheld: HashSet<String>,
    /// `METHOD path` of every request but the `/v2/` ping.
    seen: Vec<String>,
}

struct Registry {
    host: String,
    shelf: Arc<StdMutex<Shelf>>,
    serving: tokio::task::JoinHandle<()>,
    /// Where its models are made.
    scratch: tempfile::TempDir,
}

impl Registry {
    async fn start() -> Self {
        let shelf = Arc::new(StdMutex::new(Shelf::default()));
        let held = shelf.clone();
        let app = Router::new().fallback(move |req: Request| {
            let shelf = held.clone();
            async move { answer(&mut shelf.lock().unwrap(), &req) }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap().to_string();
        let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            host,
            shelf,
            serving,
            scratch: tempfile::tempdir().unwrap(),
        }
    }

    fn model(&self) -> String {
        format!("{}/ai/m:latest", self.host)
    }

    /// Points `latest` at a model of `layers`.
    fn publish(&self, layers: &[&[u8]]) -> (Descriptor, Manifest) {
        let store = OciStore::open(self.scratch.path()).unwrap();
        let (desc, manifest) = make_model(&store, layers);
        let mut shelf = self.shelf.lock().unwrap();
        let digests = manifest.layers.iter().map(|l| &l.digest);
        for digest in digests.chain([&desc.digest, &manifest.config.digest]) {
            shelf
                .blobs
                .insert(digest.clone(), store.read_blob(digest).unwrap());
        }
        shelf.tags.insert("latest".into(), desc.digest.clone());
        (desc, manifest)
    }

    fn forget(&self, digest: &str) {
        self.shelf.lock().unwrap().blobs.remove(digest);
    }

    fn withhold(&self, digest: &str, withhold: bool) {
        let mut shelf = self.shelf.lock().unwrap();
        if withhold {
            shelf.withheld.insert(digest.into());
        } else {
            shelf.withheld.remove(digest);
        }
    }

    /// The requests since the last call.
    fn seen(&self) -> Vec<String> {
        std::mem::take(&mut self.shelf.lock().unwrap().seen)
    }

    /// The digests of the blobs fetched since the last call. A digest that is
    /// only looked up has a HEAD there, if it is no manifest.
    fn blobs_sent(&self) -> HashSet<String> {
        let get = |r: &&String| r.starts_with("GET ");
        let blob = |r: &String| Some(r.split_once("/blobs/")?.1.to_owned());
        self.seen().iter().filter(get).filter_map(blob).collect()
    }
}

fn answer(shelf: &mut Shelf, req: &Request) -> Response {
    let version = ("docker-distribution-api-version", "registry/2.0");
    let path = req.uri().path().to_owned();
    if path == "/v2/" {
        return ([version], "{}").into_response();
    }
    shelf.seen.push(format!("{} {path}", req.method()));
    let name = path.rsplit('/').next().unwrap();
    let digest = shelf.tags.get(name).map_or(name, String::as_str);
    match shelf.blobs.get(digest) {
        Some(bytes) if !shelf.withheld.contains(digest) => {
            let kind = if path.contains("/manifests/") {
                "application/vnd.oci.image.manifest.v1+json"
            } else {
                "application/octet-stream"
            };
            let headers = [
                version,
                ("docker-content-digest", digest),
                ("content-type", kind),
            ];
            (headers, bytes.clone()).into_response()
        }
        _ => {
            let error = json!({ "errors": [{ "code": "MANIFEST_UNKNOWN", "message": "none" }] });
            (StatusCode::NOT_FOUND, [version], axum::Json(error)).into_response()
        }
    }
}

fn make_model(store: &OciStore, layers: &[&[u8]]) -> (Descriptor, Manifest) {
    let layers = layers.iter().enumerate().map(|(i, bytes)| {
        let mut layer = store
            .write_blob(crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, bytes)
            .unwrap();
        // The split check reads what is named like a shard.
        let name = if bytes.starts_with(b"GGUF") {
            format!("m-{:05}-of-{:05}.gguf", i + 1, layers.len())
        } else {
            format!("file-{i}")
        };
        let title = (crate::hf::oci::ANNOTATION_FILEPATH.to_owned(), name);
        layer.annotations = Some([title].into_iter().collect());
        layer
    });
    let manifest = Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        layers: layers.collect(),
        config: store
            .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
            .unwrap(),
        annotations: None,
    };
    (store.write_manifest(&manifest).unwrap(), manifest)
}

async fn pull(state: &AppState, model: &str) -> anyhow::Result<PullOutcome> {
    let (store, model) = (state.0.store_path.clone(), model.to_owned());
    tokio::task::spawn_blocking(move || pull_explicit(&store, &model, None, None))
        .await
        .unwrap()
}

/// What `llmman run`, a chat or a load does.
async fn pull_implicitly(state: &AppState, model: &str) -> anyhow::Result<Vec<String>> {
    let (store, model) = (state.0.store_path.clone(), model.to_owned());
    tokio::task::spawn_blocking(move || pull_serialized(&store, &model, None, None))
        .await
        .unwrap()
}

fn stored_digest(state: &AppState, model: &str) -> String {
    let store = OciStore::open(&state.0.store_path).unwrap();
    store.find(model).unwrap().digest
}

/// Whether every blob of `manifest` is stored.
fn is_whole(state: &AppState, manifest: &Manifest) -> bool {
    let store = OciStore::open(&state.0.store_path).unwrap();
    let mut blobs = manifest.layers.iter().chain([&manifest.config]);
    blobs.all(|b| store.read_blob(&b.digest).is_ok())
}

fn has_blob(state: &AppState, digest: &str) -> bool {
    let store = OciStore::open(&state.0.store_path).unwrap();
    store.read_blob(digest).is_ok()
}

/// The lines of a streamed `/api/pull`, without the polled progress.
async fn pull_lines(state: &AppState, model: &str) -> Vec<Value> {
    let body = json!({ "model": model }).to_string();
    let (status, _, reply) = call(state, "POST", "/api/pull", body).await;
    assert_eq!(status, 200);
    let text = String::from_utf8(reply.to_vec()).unwrap();
    let lines = text.lines().map(|l| serde_json::from_str(l).unwrap());
    let progress = |l: &Value| l["status"].as_str().is_some_and(|s| s.contains("pulling"));
    lines.filter(|l| !progress(l)).collect()
}

/// `llmman run`'s pull and a load refuse before the first blob what no engine
/// here can start; `llmman pull` does not ask.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_no_engine_can_run_is_refused_before_its_download() {
    let engines = ["llama-server", "ds4-server"];
    if engines.iter().any(|e| crate::find_on_path(e).is_some()) {
        return; // The test state's `--runtime path` would run it.
    }
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    registry.publish(&[b"GGUF weights"]);

    // An HTTP error, not a line of the stream: the client shows it as it is.
    let body = json!({ "model": model, "for_run": true }).to_string();
    let (status, _, reply) = call(&state, "POST", "/api/pull", body).await;
    assert_eq!(status, 500);
    let pulled = String::from_utf8(reply.to_vec()).unwrap();
    let loaded = super::ensure_model(&state, &model, None, None).await;
    let loaded = format!("{:#}", loaded.err().unwrap().0);
    for err in [pulled, loaded] {
        assert!(err.contains("no llama-server on PATH"), "{err}");
    }
    let seen = registry.seen();
    assert!(!seen.iter().any(|r| r.contains("/blobs/")), "{seen:?}");

    let lines = pull_lines(&state, &model).await;
    assert!(
        !lines.iter().any(|l| l.to_string().contains("llama-server")),
        "{lines:?}"
    );
    let seen = registry.seen();
    assert!(seen.iter().any(|r| r.contains("/blobs/")), "{seen:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_moved_tag_is_updated_with_only_the_missing_blobs() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let success = json!({ "status": "success" });

    let (old, old_manifest) = registry.publish(&[b"weights", b"template 1"]);
    assert_eq!(pull_lines(&state, &model).await, vec![success.clone()]);
    assert_eq!(stored_digest(&state, &model), old.digest);

    // Unchanged: a question, and no blob.
    registry.seen();
    assert_eq!(
        pull_lines(&state, &model).await,
        [
            json!({ "status": "already up to date", "result": "up_to_date" }),
            success.clone()
        ]
    );
    let seen = registry.seen();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(seen[0].ends_with("/manifests/latest"), "{seen:?}");

    let (new, new_manifest) = registry.publish(&[b"weights", b"template 2", b"draft"]);
    assert_eq!(
        pull_lines(&state, &model).await,
        [
            json!({ "status": "updated", "result": "updated" }),
            success.clone()
        ]
    );
    // A pull always fetches the config, which is small.
    let [_, template, draft] = &new_manifest.layers[..] else {
        unreachable!()
    };
    let missing = [&new_manifest.config, template, draft].map(|b| b.digest.clone());
    assert_eq!(registry.blobs_sent(), missing.into());
    assert_eq!(stored_digest(&state, &model), new.digest);
    assert!(is_whole(&state, &new_manifest));
    // What only the old version held is gone, as after `rm`.
    assert!(!has_blob(&state, &old.digest));
    assert!(!has_blob(&state, &old_manifest.layers[1].digest));

    let whole = json!({ "model": model, "stream": false }).to_string();
    let (_, _, reply) = call(&state, "POST", "/api/pull", whole).await;
    let reply: Value = serde_json::from_slice(&reply).unwrap();
    assert_eq!(
        reply,
        json!({ "status": "success", "result": "up_to_date" })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_the_registry_does_not_know_or_does_not_answer_for_is_kept() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let kept = async |why: &str| {
        let before = stored_digest(&state, &model);
        let outcome = pull(&state, &model).await.unwrap();
        assert_eq!(outcome.result, PullResult::Kept, "{why}");
        assert_eq!(outcome.notices.len(), 1);
        assert!(
            outcome.notices[0].contains("kept the stored copy") && outcome.notices[0].contains(why),
            "{why}: {}",
            outcome.notices[0]
        );
        assert_eq!(stored_digest(&state, &model), before);
        assert!(registry.blobs_sent().is_empty(), "{why}");
    };

    // Made here, under a name the registry does not have.
    let store = OciStore::open(dir.path()).unwrap();
    let (local, _) = make_model(&store, &[b"mine"]);
    store.tag(local, &model).unwrap();
    kept("no such model").await;
    // Then under one it does: its model is another, not a newer one.
    let (first, _) = registry.publish(&[b"theirs"]);
    kept("does not know the stored one").await;

    // Pulled, moved, and the old version deleted at the registry.
    store.remove(&model).unwrap();
    pull(&state, &model).await.unwrap();
    registry.publish(&[b"theirs, newer"]);
    registry.forget(&first.digest);
    registry.seen();
    kept("does not know the stored one").await;

    registry.serving.abort();
    let _ = tokio::net::TcpStream::connect(&registry.host).await;
    kept("").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_update_that_fails_leaves_the_stored_version() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let (old, old_manifest) = registry.publish(&[b"weights 1"]);
    pull(&state, &model).await.unwrap();
    let fails = async || {
        let err = format!("{:#}", pull(&state, &model).await.unwrap_err());
        assert!(err.contains("the stored one was kept"), "{err}");
        assert_eq!(stored_digest(&state, &model), old.digest);
        assert!(is_whole(&state, &old_manifest));
        pull_implicitly(&state, &model).await.unwrap();
        err
    };

    // Broken off with one of two layers fetched.
    let (new, new_manifest) = registry.publish(&[b"weights 2", b"draft"]);
    registry.withhold(&new_manifest.layers[1].digest, true);
    fails().await;
    registry.withhold(&new_manifest.layers[1].digest, false);
    let outcome = pull(&state, &model).await.unwrap();
    assert_eq!(outcome.result, PullResult::Updated);
    assert_eq!(stored_digest(&state, &model), new.digest);
}

/// Complete, but not a model that loads: shards of two different splits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_update_that_fails_the_checks_leaves_the_stored_version() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let (old, _) = registry.publish(&[b"weights 1"]);
    pull(&state, &model).await.unwrap();

    let shard = |n, of| crate::gguf::test_split_gguf_bytes(n, of);
    registry.publish(&[&shard(0, 2), &shard(1, 3)]);
    let err = format!("{:#}", pull(&state, &model).await.unwrap_err());
    assert!(err.contains("the stored one was kept"), "{err}");
    assert_eq!(stored_digest(&state, &model), old.digest);
}

/// A tag written here during the download is not the version it replaces.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_update_does_not_replace_a_model_changed_meanwhile() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let (old, _) = registry.publish(&[b"weights 1"]);
    pull(&state, &model).await.unwrap();
    registry.publish(&[b"weights 2"]);

    let store = OciStore::open(dir.path()).unwrap();
    let (mine, _) = make_model(&store, &[b"mine"]);
    store.tag(mine.clone(), &model).unwrap();
    let (path, name) = (dir.path().to_path_buf(), model.clone());
    let err = tokio::task::spawn_blocking(move || {
        pull_registry(&path, &name, &name, Some(&old.digest)).unwrap_err()
    })
    .await
    .unwrap();
    assert!(err.to_string().contains("changed or removed here"), "{err}");
    assert_eq!(stored_digest(&state, &model), mine.digest);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn neither_a_load_nor_a_pinned_reference_asks_the_registry() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let (old, _) = registry.publish(&[b"weights 1"]);
    pull(&state, &model).await.unwrap();
    let pinned = format!("{}/ai/m@{}", registry.host, old.digest);
    pull(&state, &pinned).await.unwrap();
    registry.publish(&[b"weights 2"]);
    registry.seen();

    {
        // As while an update downloads, which must not hold up a load.
        let lock = model_lock(&model);
        let _updating = lock.lock().await;
        let load = tokio::time::timeout(Duration::from_secs(20), pull_implicitly(&state, &model));
        assert!(load
            .await
            .expect("waits for the update")
            .unwrap()
            .is_empty());
    }
    pull_checked(dir.path(), &model, None).await.unwrap();
    assert_eq!(stored_digest(&state, &model), old.digest);

    let outcome = pull(&state, &pinned).await.unwrap();
    assert_eq!(outcome.result, PullResult::UpToDate);
    assert_eq!(registry.seen(), Vec::<String>::new());
}

/// An idle runner of the old version is gone when the pull reports success,
/// one that is serving finishes first, keeps its files until then and takes no
/// new requests: they wait behind the load lock for the new version.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_runner_of_the_old_version_finishes_its_requests() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    let run = async |digest: &str, in_flight| {
        let mut runner = running_model_fixture(None, Duration::ZERO, in_flight);
        runner.digest = digest.to_owned();
        claim_running(&state, &model, runner).await
    };
    let running = async || state.0.manager.lock().await.running.contains_key(&model);

    let (first, _) = registry.publish(&[b"weights 1"]);
    pull_lines(&state, &model).await;
    // Nothing moved, nothing is unloaded.
    let idle = run(&first.digest, 1).await;
    drop(idle);
    pull_lines(&state, &model).await;
    assert!(running().await);
    let (second, second_manifest) = registry.publish(&[b"weights 2"]);
    pull_lines(&state, &model).await;
    assert!(!running().await);
    assert!(!has_blob(&state, &first.digest));

    let serving = run(&second.digest, 1).await;
    let (third, _) = registry.publish(&[b"weights 2", b"draft"]);
    let lines = pull_lines(&state, &model).await;
    assert_eq!(lines[0]["result"], "updated");
    assert_eq!(stored_digest(&state, &model), third.digest);
    assert!(running().await);
    assert!(is_whole(&state, &second_manifest));
    let joined = check_running_for(&state, &model, None, &mut None).await;
    assert!(joined.is_none());
    let load_id = load_identity(&state.0.store_path, &model).unwrap();
    assert!(load_lock(&load_id).try_lock().is_err());
    // Nor do those for another tag of the old version, which load it anew.
    let by_digest = tokio::spawn({
        let (state, digest) = (state.clone(), second.digest.clone());
        let other = model.replace(":latest", ":stable");
        async move { check_running_by_digest(&state, &other, &digest, None, &mut None).await }
    });
    sleep(Duration::from_millis(300)).await;
    assert!(!by_digest.is_finished());
    drop(serving);
    let gone = async {
        while running().await || has_blob(&state, &second.digest) {
            sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), gone)
        .await
        .expect("the old version is unloaded and freed once idle");
    assert!(by_digest.await.unwrap().is_none());
    tokio::time::timeout(Duration::from_secs(30), acquire_load_lock(&load_id))
        .await
        .expect("the next load goes ahead");
}

/// A version that lost its tag but still runs under another name keeps its
/// files, also those it shares with a version replaced later.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_update_keeps_the_files_of_every_runner() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());

    let (first, manifest) = registry.publish(&[b"weights 1"]);
    pull_lines(&state, &model).await;
    let mut runner = running_model_fixture(None, Duration::ZERO, 0);
    runner.digest = first.digest;
    let _other = claim_running(&state, "docker.io/ai/other:latest", runner).await;
    let (second, _) = registry.publish(&[b"weights 1", b"draft"]);
    pull_lines(&state, &model).await;
    assert!(is_whole(&state, &manifest));
    registry.publish(&[b"weights 3"]);
    pull_lines(&state, &model).await;
    assert!(!has_blob(&state, &second.digest));
    assert!(is_whole(&state, &manifest));
}

/// Runs the test below under a policy, which is read from the environment
/// once per process.
#[test]
fn an_update_the_signature_policy_refuses_leaves_the_stored_version() {
    let child = "cmd::serve::refresh_tests::an_unsigned_update_under_enforce";
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", child, "--nocapture"])
        .env("LLMMAN_VERIFY", "enforce")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "run by the test above, with LLMMAN_VERIFY=enforce"]
async fn an_unsigned_update_under_enforce() {
    let registry = Registry::start().await;
    let model = registry.model();
    let dir = tempfile::tempdir().unwrap();
    let state = test_state_at(dir.path().to_path_buf());
    // Stored before the policy, so not pulled under it.
    let (old, _) = registry.publish(&[b"weights 1"]);
    let store = OciStore::open(dir.path()).unwrap();
    let (stored, manifest) = make_model(&store, &[b"weights 1"]);
    assert_eq!(stored.digest, old.digest);
    store.tag(stored, &model).unwrap();
    registry.publish(&[b"weights 2"]);

    let err = format!("{:#}", pull(&state, &model).await.unwrap_err());
    assert!(err.contains("the stored one was kept"), "{err}");
    assert!(err.contains("sign") || err.contains("key"), "{err}");
    assert_eq!(stored_digest(&state, &model), old.digest);
    assert!(is_whole(&state, &manifest));
    assert!(registry.blobs_sent().is_empty());
}

#[test]
fn a_reference_that_names_its_content_is_pinned() {
    let (commit, digest) = ("ab".repeat(20), "cd".repeat(32));
    for pinned in [
        format!("docker.io/ai/m@sha256:{digest}"),
        format!("hf.co/o/r@{commit}"),
        format!("magnet:?xt=urn:btih:{commit}"),
    ] {
        assert!(is_pinned(&pinned), "{pinned}");
    }
    for moving in [
        "ai/m",
        "docker.io/ai/m:latest",
        "hf.co/o/r:Q4_K_M",
        "hf.co/o/r@main",
        "s3://bucket/m.gguf",
        "ms://o/r",
    ] {
        assert!(!is_pinned(moving), "{moving}");
    }
}
