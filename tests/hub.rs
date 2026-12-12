//! llmman-hub end to end, in process: the server listens on 127.0.0.1:0 over a
//! temp directory and the tests speak plain HTTP to it. No network, no docker.
//! Checks that need cosign, python or docker are in packaging/hub-conformance.sh.

use std::path::Path;
use std::sync::Arc;

mod common;

use common::{prng, safetensors, sha};
use llmman::hub::registry::{Hub, HubOptions};
use llmman::hub::scan::{ScanMode, ScanPolicy};
use llmman::hub::server::{Limits, ServeConfig};
use llmman::scan::Severity;
use serde_json::{json, Value};

struct Srv {
    base: String,
    hub: Arc<Hub>,
    dir: tempfile::TempDir,
    c: reqwest::Client,
    _stop: tokio::sync::oneshot::Sender<()>,
}

fn quiet_opts(root: &Path) -> HubOptions {
    let mut o = HubOptions::new(root);
    o.scan = ScanPolicy {
        enabled: true,
        block_on: None,
        mode: ScanMode::Inline,
    };
    o.store.params = llmman::hub::chunker::Params {
        min: 256,
        avg: 1024,
        max: 4096,
    };
    o.store.hash_threads = 2;
    o
}

async fn start() -> Srv {
    start_with(|_| {}).await
}

async fn start_with(configure: impl FnOnce(&mut HubOptions)) -> Srv {
    start_full(configure, Limits::default(), None).await
}

async fn start_full(
    configure: impl FnOnce(&mut HubOptions),
    limits: Limits,
    tls: Option<(std::path::PathBuf, std::path::PathBuf)>,
) -> Srv {
    start_in(tempfile::tempdir().unwrap(), configure, limits, tls).await
}

/// A server over the store in `dir`.
async fn start_in(
    dir: tempfile::TempDir,
    configure: impl FnOnce(&mut HubOptions),
    limits: Limits,
    tls: Option<(std::path::PathBuf, std::path::PathBuf)>,
) -> Srv {
    let mut opts = quiet_opts(dir.path());
    configure(&mut opts);
    let scheme = if tls.is_some() { "https" } else { "http" };
    let hub = tokio::task::spawn_blocking(move || Hub::open(opts).unwrap())
        .await
        .unwrap();
    let (btx, brx) = tokio::sync::oneshot::channel();
    let (stx, srx) = tokio::sync::oneshot::channel::<()>();
    let h = hub.clone();
    tokio::spawn(async move {
        llmman::hub::serve(
            h,
            ServeConfig {
                listen: "127.0.0.1:0".parse().unwrap(),
                tls,
                limits,
            },
            Some(btx),
            async move {
                let _ = srx.await;
            },
        )
        .await
        .unwrap();
    });
    let addr = brx.await.unwrap();
    Srv {
        base: format!("{scheme}://{addr}"),
        hub,
        dir,
        c: reqwest::Client::builder()
            .danger_accept_invalid_certs(true)
            .build()
            .unwrap(),
        _stop: stx,
    }
}

impl Srv {
    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.base)
    }

    async fn push_blob(&self, repo: &str, data: &[u8]) -> String {
        let d = format!("sha256:{}", sha(data));
        let r = self
            .c
            .post(self.url(&format!("/v2/{repo}/blobs/uploads/?digest={d}")))
            .body(data.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
        d
    }

    async fn push_manifest(&self, repo: &str, reference: &str, body: &Value) -> reqwest::Response {
        self.c
            .put(self.url(&format!("/v2/{repo}/manifests/{reference}")))
            .header("content-type", "application/vnd.oci.image.manifest.v1+json")
            .body(serde_json::to_vec(body).unwrap())
            .send()
            .await
            .unwrap()
    }

    /// A model-shaped manifest over `files` (name, bytes), blobs pushed to `repo`.
    async fn push_model(
        &self,
        repo: &str,
        tag: &str,
        files: &[(&str, Vec<u8>)],
    ) -> (String, Value) {
        let cfg = self.push_blob(repo, b"{}").await;
        let mut layers = Vec::new();
        for (name, data) in files {
            let d = self.push_blob(repo, data).await;
            layers.push(json!({
                "mediaType": "application/vnd.cncf.model.weight.v1.raw", "digest": d, "size": data.len(),
                "annotations": { "org.cncf.model.filepath": name, "org.opencontainers.image.title": name },
            }));
        }
        let m = json!({
            "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "artifactType": "application/vnd.cncf.model.manifest.v1+json",
            "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
            "layers": layers,
        });
        let r = self.push_manifest(repo, tag, &m).await;
        assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
        (
            format!("sha256:{}", sha(&serde_json::to_vec(&m).unwrap())),
            m,
        )
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn blob_uploads_monolithic_chunked_and_ranges() {
    let s = start().await;
    let data = prng(1, 300_000);
    let d = format!("sha256:{}", sha(&data));

    // chunked: POST, PATCH, PATCH, PUT
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    let loc = r.headers()["location"].to_str().unwrap().to_string();
    assert!(loc.starts_with("/v2/o/m/blobs/uploads/"));
    assert_eq!(r.headers()["range"], "0-0");
    assert!(r.headers().contains_key("docker-upload-uuid"));
    let r =
        s.c.patch(s.url(&loc))
            .body(data[..100_000].to_vec())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    assert_eq!(r.headers()["range"], "0-99999");
    // a wrong Content-Range offset is 416 with the current Range
    let r =
        s.c.patch(s.url(&loc))
            .header("content-range", "5-9")
            .body(vec![0u8; 5])
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 416);
    assert_eq!(r.headers()["range"], "0-99999");
    // status query, then resume where the server says
    let r = s.c.get(s.url(&loc)).send().await.unwrap();
    assert_eq!(r.status(), 204);
    assert_eq!(r.headers()["range"], "0-99999");
    let r =
        s.c.patch(s.url(&loc))
            .header("content-range", "100000-199999")
            .body(data[100_000..200_000].to_vec())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    let r =
        s.c.put(s.url(&format!("{loc}?digest={d}")))
            .body(data[200_000..].to_vec())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 201);
    assert_eq!(r.headers()["docker-content-digest"], d.as_str());
    assert_eq!(
        r.headers()["location"],
        format!("/v2/o/m/blobs/{d}").as_str()
    );

    // the stored file is the exact bytes
    let on_disk = std::fs::read(s.dir.path().join("blobs/sha256").join(&d[7..])).unwrap();
    assert_eq!(on_disk, data);

    let r =
        s.c.head(s.url(&format!("/v2/o/m/blobs/{d}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-length"], "300000");
    assert_eq!(r.headers()["etag"], format!("\"{d}\"").as_str());
    assert_eq!(r.headers()["accept-ranges"], "bytes");
    // ranges at every edge
    for (range, status, want) in [
        ("bytes=0-0", 206, &data[0..1]),
        ("bytes=299999-299999", 206, &data[299_999..]),
        ("bytes=299990-", 206, &data[299_990..]),
        ("bytes=-10", 206, &data[299_990..]),
        ("bytes=100-199", 206, &data[100..200]),
        ("bytes=0-99999999", 206, &data[..]),
    ] {
        let r =
            s.c.get(s.url(&format!("/v2/o/m/blobs/{d}")))
                .header("range", range)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), status, "{range}");
        assert_eq!(r.bytes().await.unwrap().as_ref(), want, "{range}");
    }
    let r =
        s.c.get(s.url(&format!("/v2/o/m/blobs/{d}")))
            .header("range", "bytes=300000-")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 416);
    assert_eq!(r.headers()["content-range"], "bytes */300000");

    // a blob of another repository is not visible here
    assert_eq!(
        s.c.head(s.url(&format!("/v2/o/other/blobs/{d}")))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let r =
        s.c.get(s.url(&format!("/v2/o/other/blobs/{d}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["errors"][0]["code"], "BLOB_UNKNOWN");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_digest_mismatch_is_rejected_and_stores_nothing() {
    let s = start().await;
    let wrong = format!("sha256:{}", "0".repeat(64));
    let r =
        s.c.post(s.url(&format!("/v2/o/m/blobs/uploads/?digest={wrong}")))
            .body("hello")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["errors"][0]["code"], "DIGEST_INVALID");
    assert!(std::fs::read_dir(s.dir.path().join("blobs/sha256"))
        .unwrap()
        .next()
        .is_none());
    // the same through a session
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/"))
            .send()
            .await
            .unwrap();
    let loc = r.headers()["location"].to_str().unwrap().to_string();
    let r =
        s.c.put(s.url(&format!("{loc}?digest={wrong}")))
            .body("hello")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
    assert!(std::fs::read_dir(s.dir.path().join("blobs/sha256"))
        .unwrap()
        .next()
        .is_none());
    // a malformed digest is DIGEST_INVALID too
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/?digest=sha256:xyz"))
            .body("x")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
    // and the session is gone
    let r = s.c.get(s.url(&loc)).send().await.unwrap();
    assert_eq!(r.status(), 404);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "BLOB_UPLOAD_UNKNOWN"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_pushes_of_overlapping_content_are_safe() {
    let s = Arc::new(start().await);
    let shared: Vec<Vec<u8>> = (0..6)
        .map(|i| prng(100 + i, 200_000 + i as usize * 1000))
        .collect();
    let mut tasks = Vec::new();
    for t in 0..12u64 {
        let s = s.clone();
        let shared = shared.clone();
        tasks.push(tokio::spawn(async move {
            let repo = format!("race/r{}", t % 3);
            for (i, b) in shared.iter().enumerate() {
                if (i as u64 + t).is_multiple_of(2) {
                    s.push_blob(&repo, b).await;
                }
            }
            s.push_blob(&repo, &prng(1000 + t, 50_000)).await;
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    for b in &shared {
        let p = s.dir.path().join("blobs/sha256").join(sha(b));
        assert_eq!(
            std::fs::read(&p).unwrap(),
            *b,
            "blob corrupted by concurrent pushes"
        );
    }
    let n = std::fs::read_dir(s.dir.path().join("blobs/sha256"))
        .unwrap()
        .count();
    assert_eq!(n, 6 + 12, "every distinct content is stored once");
    assert_eq!(
        std::fs::read_dir(s.dir.path().join("hub/tmp"))
            .unwrap()
            .count(),
        0,
        "no staging file left behind"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn cross_repository_mount() {
    let s = start().await;
    let d = s.push_blob("src/a", b"mounted bytes").await;
    let r =
        s.c.post(s.url(&format!("/v2/dst/b/blobs/uploads/?mount={d}&from=src/a")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 201);
    assert_eq!(r.headers()["docker-content-digest"], d.as_str());
    assert_eq!(
        s.c.head(s.url(&format!("/v2/dst/b/blobs/{d}")))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    // a mount of an unknown blob falls back to an upload session
    let other = format!("sha256:{}", sha(b"unknown"));
    let r =
        s.c.post(s.url(&format!(
            "/v2/dst/b/blobs/uploads/?mount={other}&from=src/a"
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 202);
}

#[tokio::test(flavor = "multi_thread")]
async fn manifest_lifecycle_tags_catalog_referrers_and_error_shapes() {
    let s = start().await;
    let (digest, m) = s
        .push_model("acme/model", "v1", &[("a.txt", b"alpha".to_vec())])
        .await;
    for t in ["v2", "v3", "latest"] {
        let r = s.push_manifest("acme/model", t, &m).await;
        assert_eq!(r.status(), 201);
        assert_eq!(r.headers()["docker-content-digest"], digest.as_str());
    }
    // by tag and by digest
    for reference in ["v1", digest.as_str()] {
        let r =
            s.c.get(s.url(&format!("/v2/acme/model/manifests/{reference}")))
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 200);
        assert_eq!(r.headers()["docker-content-digest"], digest.as_str());
        assert_eq!(
            r.headers()["content-type"],
            "application/vnd.oci.image.manifest.v1+json"
        );
        assert_eq!(r.json::<Value>().await.unwrap()["layers"][0]["size"], 5);
    }
    // tags/list with pagination
    let r =
        s.c.get(s.url("/v2/acme/model/tags/list?n=2"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let link = r.headers()["link"].to_str().unwrap().to_string();
    assert!(
        link.contains("rel=\"next\"") && link.contains("last="),
        "{link}"
    );
    let first: Value = r.json().await.unwrap();
    assert_eq!(first["name"], "acme/model");
    assert_eq!(first["tags"].as_array().unwrap().len(), 2);
    let r =
        s.c.get(s.url("/v2/acme/model/tags/list?n=100&last=v1"))
            .send()
            .await
            .unwrap();
    let rest: Value = r.json().await.unwrap();
    assert!(!rest["tags"].as_array().unwrap().iter().any(|t| t == "v1"));
    // catalog
    let r = s.c.get(s.url("/v2/_catalog")).send().await.unwrap();
    assert!(r.json::<Value>().await.unwrap()["repositories"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r == "acme/model"));
    // referrers: a manifest naming the first as subject
    let sig_blob = s.push_blob("acme/model", b"{\"sbom\":1}").await;
    let referrer = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "artifactType": "application/vnd.example.sbom",
        "config": { "mediaType": "application/vnd.oci.empty.v1+json", "digest": s.push_blob("acme/model", b"{}").await, "size": 2 },
        "layers": [{ "mediaType": "application/json", "digest": sig_blob, "size": 10 }],
        "subject": { "mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": digest, "size": 1 },
    });
    let rd = format!("sha256:{}", sha(&serde_json::to_vec(&referrer).unwrap()));
    let r = s.push_manifest("acme/model", &rd, &referrer).await;
    assert_eq!(r.status(), 201);
    assert_eq!(r.headers()["oci-subject"], digest.as_str());
    let r =
        s.c.get(s.url(&format!("/v2/acme/model/referrers/{digest}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        r.headers()["content-type"],
        "application/vnd.oci.image.index.v1+json"
    );
    let idx: Value = r.json().await.unwrap();
    let found: Vec<&Value> = idx["manifests"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["artifactType"] == "application/vnd.example.sbom")
        .collect();
    assert_eq!(found.len(), 1);
    let r =
        s.c.get(s.url(&format!(
            "/v2/acme/model/referrers/{digest}?artifactType=application/vnd.example.sbom"
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(r.headers()["oci-filters-applied"], "artifactType");
    assert_eq!(
        r.json::<Value>().await.unwrap()["manifests"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let r =
        s.c.get(s.url(&format!(
            "/v2/acme/model/referrers/{digest}?artifactType=application/none"
        )))
        .send()
        .await
        .unwrap();
    assert!(r.json::<Value>().await.unwrap()["manifests"]
        .as_array()
        .unwrap()
        .is_empty());
    // error shapes
    let r =
        s.c.get(s.url("/v2/acme/model/manifests/nope"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "MANIFEST_UNKNOWN"
    );
    let r =
        s.c.get(s.url("/v2/acme/never/manifests/v1"))
            .send()
            .await
            .unwrap();
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "NAME_UNKNOWN"
    );
    let bad = json!({ "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "x", "digest": format!("sha256:{}", "1".repeat(64)), "size": 2 }, "layers": [] });
    let r = s.push_manifest("acme/model", "broken", &bad).await;
    assert_eq!(r.status(), 404);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "MANIFEST_BLOB_UNKNOWN"
    );
    let r = s
        .push_manifest("acme/model", &format!("sha256:{}", "2".repeat(64)), &m)
        .await;
    assert_eq!(r.status(), 400);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "DIGEST_INVALID"
    );
    // delete a tag, then the digest
    let r =
        s.c.delete(s.url("/v2/acme/model/manifests/v2"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    assert_eq!(
        s.c.get(s.url("/v2/acme/model/manifests/v2"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    assert_eq!(
        s.c.get(s.url("/v2/acme/model/manifests/v1"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let r =
        s.c.delete(s.url(&format!("/v2/acme/model/manifests/{digest}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    assert_eq!(
        s.c.get(s.url("/v2/acme/model/manifests/v1"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn names_and_paths_from_clients_never_escape_their_root() {
    let s = start().await;
    for bad in [
        "A/B", "a//b", "a%2Fb", "a%00b", "a%5Cb", "a%20b", "-a", "a-",
    ] {
        let r =
            s.c.post(s.url(&format!("/v2/{bad}/blobs/uploads/")))
                .send()
                .await
                .unwrap();
        assert!(
            matches!(r.status().as_u16(), 400 | 404),
            "{bad}: {}",
            r.status()
        );
    }
    // upload ids are 32 hex digits and nothing else
    for id in [
        "../../etc/passwd",
        "..%2f..%2fx",
        "0000",
        "g".repeat(32).as_str(),
    ] {
        let r =
            s.c.get(s.url(&format!("/v2/o/m/blobs/uploads/{id}")))
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 404, "{id}");
    }
    // an upload belongs to its repository
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/"))
            .send()
            .await
            .unwrap();
    let id = r.headers()["docker-upload-uuid"]
        .to_str()
        .unwrap()
        .to_string();
    let r =
        s.c.get(s.url(&format!("/v2/o/other/blobs/uploads/{id}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    // Hugging Face file paths in a commit
    s.c.post(s.url("/api/repos/create"))
        .json(&json!({ "name": "m", "organization": "o" }))
        .send()
        .await
        .unwrap();
    for path in ["../evil.txt", "/etc/passwd", "a/../../b", "a\\b", "C:/x"] {
        let ndjson = format!(
            "{}\n{}\n",
            json!({ "key": "header", "value": { "summary": "x", "description": "" } }),
            json!({ "key": "file", "value": { "content": "eA==", "path": path, "encoding": "base64" } })
        );
        let r =
            s.c.post(s.url("/api/models/o/m/commit/main"))
                .header("content-type", "application/x-ndjson")
                .body(ndjson)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 400, "{path}");
    }
    let r =
        s.c.get(s.url("/o/m/resolve/main/..%2F..%2Fetc%2Fpasswd"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    assert!(!s.dir.path().parent().unwrap().join("evil.txt").exists());
    // nothing was written outside the data directory
    let r =
        s.c.get(s.url("/hub/v1/scans/..%2f..%2fx?repo=acme/m"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
}

const TOKENS: &str = r#"
[[tokens]]
name = "writer"
token = "hf_writer_secret"
grants = [ { repo = "acme/*", access = "write" } ]
[[tokens]]
name = "reader"
token = "reader-secret"
grants = [ { repo = "**", access = "read" } ]
"#;

#[tokio::test(flavor = "multi_thread")]
async fn tokens_scopes_the_docker_token_flow_and_anonymous_pull() {
    let s = start_with(|o| o.auth_toml = Some(TOKENS.into())).await;
    // challenge
    let r = s.c.get(s.url("/v2/")).send().await.unwrap();
    assert_eq!(r.status(), 401);
    let ch = r.headers()["www-authenticate"]
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        ch.starts_with("Bearer realm=\"http://127.0.0.1:")
            && ch.contains("/v2/token\"")
            && ch.contains("service=\"llmman-hub\""),
        "{ch}"
    );
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "UNAUTHORIZED"
    );
    // push needs a write grant on that repository
    let put = |tok: &str, repo: &str| {
        s.c.post(s.url(&format!(
            "/v2/{repo}/blobs/uploads/?digest=sha256:{}",
            sha(b"x")
        )))
        .bearer_auth(tok)
        .body("x")
        .send()
    };
    assert_eq!(
        put("hf_writer_secret", "acme/m").await.unwrap().status(),
        201
    );
    assert_eq!(
        put("hf_writer_secret", "other/m").await.unwrap().status(),
        403
    );
    assert_eq!(put("reader-secret", "acme/m").await.unwrap().status(), 403);
    assert_eq!(put("wrong", "acme/m").await.unwrap().status(), 401);
    // pull with read; an anonymous pull is refused
    let d = format!("sha256:{}", sha(b"x"));
    let pull = |tok: Option<&str>| {
        let mut r = s.c.get(s.url(&format!("/v2/acme/m/blobs/{d}")));
        if let Some(t) = tok {
            r = r.bearer_auth(t);
        }
        r.send()
    };
    assert_eq!(pull(Some("reader-secret")).await.unwrap().status(), 200);
    assert_eq!(pull(None).await.unwrap().status(), 401);
    // the token flow: Basic credentials in, a scoped bearer token out
    let r = s
        .c
        .get(s.url("/v2/token?service=llmman-hub&scope=repository:acme/m:pull,push&scope=repository:other/m:pull,push"))
        .basic_auth("anyone", Some("hf_writer_secret"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let tok = r.json::<Value>().await.unwrap()["token"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(put(&tok, "acme/m").await.unwrap().status(), 201);
    assert_eq!(
        put(&tok, "other/m").await.unwrap().status(),
        403,
        "the issued token only carries what the credentials allowed"
    );
    assert_eq!(
        s.c.get(s.url("/v2/token")).send().await.unwrap().status(),
        401
    );
    // an issued token does not renew itself
    let renewed =
        s.c.get(s.url("/v2/token?scope=repository:acme/m:pull"))
            .bearer_auth(&tok)
            .send()
            .await
            .unwrap();
    assert_eq!(renewed.status(), 401);
    // a token file with anonymous pull on
    let open = start_with(|o| {
        o.auth_toml = Some(TOKENS.into());
        o.anonymous_pull = true;
    })
    .await;
    assert_eq!(
        open.c.get(open.url("/v2/")).send().await.unwrap().status(),
        200
    );
    assert_eq!(
        open.c
            .post(open.url("/v2/acme/m/blobs/uploads/"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    // Hugging Face style tokens on the HF API
    let r =
        s.c.get(s.url("/api/whoami-v2"))
            .bearer_auth("hf_writer_secret")
            .send()
            .await
            .unwrap();
    assert_eq!(r.json::<Value>().await.unwrap()["name"], "writer");
    let r =
        s.c.get(s.url("/api/whoami-v2"))
            .bearer_auth("bad")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 401);
}

const POISONED: &str = r#"{"chat_template": "{{ ''.__class__.__mro__[1].__subclasses__() }}"}"#;

fn scanning(o: &mut HubOptions) {
    o.scan = ScanPolicy {
        enabled: true,
        block_on: Some(Severity::High),
        mode: ScanMode::Inline,
    };
}

#[tokio::test(flavor = "multi_thread")]
async fn a_blocked_file_denies_the_manifest_and_the_commit_and_results_are_exposed() {
    let s = start_with(scanning).await;
    let bad = s.push_blob("acme/m", POISONED.as_bytes()).await;
    let cfg = s.push_blob("acme/m", b"{}").await;
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/vnd.cncf.model.weight.config.v1.raw", "digest": bad, "size": POISONED.len(),
                     "annotations": { "org.cncf.model.filepath": "tokenizer_config.json" } }],
    });
    let r = s.push_manifest("acme/m", "v1", &m).await;
    assert_eq!(r.status(), 403);
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["errors"][0]["code"], "DENIED");
    assert!(body["errors"][0]["message"]
        .as_str()
        .unwrap()
        .contains("tokenizer_config.json"));
    assert_eq!(
        s.c.get(s.url("/v2/acme/m/manifests/v1"))
            .send()
            .await
            .unwrap()
            .status(),
        404,
        "a denied manifest is never visible"
    );
    // the result is cached by digest and served
    let r =
        s.c.get(s.url(&format!("/hub/v1/scans/{}?repo=acme/m", &bad[7..])))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let v: Value = r.json().await.unwrap();
    assert_eq!(
        v["results"][0]["scanner"]["rules_version"],
        llmman::scan::RULES_VERSION
    );
    assert!(!v["results"][0]["findings"].as_array().unwrap().is_empty());

    // Hugging Face: a commit that references the file is refused with a message the client prints
    s.c.post(s.url("/api/repos/create"))
        .json(&json!({ "name": "m2", "organization": "acme" }))
        .send()
        .await
        .unwrap();
    let ndjson = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "x", "description": "" } }),
        json!({ "key": "file", "value": { "content": base64_of(POISONED.as_bytes()), "path": "tokenizer_config.json", "encoding": "base64" } })
    );
    let r =
        s.c.post(s.url("/api/models/acme/m2/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(ndjson)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 403);
    assert!(r.headers()["x-error-message"]
        .to_str()
        .unwrap()
        .contains("blocked by the scan"));
    let v: Value = r.json().await.unwrap();
    assert!(v["error"].as_str().unwrap().contains("LLMMAN-"), "{v}");
}

fn base64_of(b: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(b)
}

#[tokio::test(flavor = "multi_thread")]
async fn clean_models_publish_with_a_scan_referrer_and_security_status() {
    let s = start_with(scanning).await;
    let (digest, _) = s
        .push_model(
            "acme/ok",
            "v1",
            &[
                ("config.json", br#"{"a": 1}"#.to_vec()),
                ("model.safetensors", safetensors(3, 5000)),
            ],
        )
        .await;
    let r =
        s.c.get(s.url(&format!(
            "/v2/acme/ok/referrers/{digest}?artifactType=application/vnd.llmman.scan.v1%2Bjson"
        )))
        .send()
        .await
        .unwrap();
    let idx: Value = r.json().await.unwrap();
    assert_eq!(idx["manifests"].as_array().unwrap().len(), 1, "{idx}");
    let st: Value =
        s.c.get(s.url("/api/models/acme/ok?securityStatus=true"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(st["securityRepoStatus"]["scansDone"], true);
    assert!(st["securityRepoStatus"]["filesWithIssues"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn async_scan_mode_hides_a_manifest_until_it_passes_and_never_serves_a_blocked_one() {
    let s = start_with(|o| {
        o.scan = ScanPolicy {
            enabled: true,
            block_on: Some(Severity::High),
            mode: ScanMode::Async,
        };
    })
    .await;
    let (_, _) = s
        .push_model(
            "acme/a",
            "good",
            &[("config.json", br#"{"a": 1}"#.to_vec())],
        )
        .await;
    let bad = s.push_blob("acme/a", POISONED.as_bytes()).await;
    let cfg = s.push_blob("acme/a", b"{}").await;
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/vnd.cncf.model.weight.config.v1.raw", "digest": bad, "size": POISONED.len(),
                     "annotations": { "org.cncf.model.filepath": "tokenizer_config.json" } }],
    });
    let r = s.push_manifest("acme/a", "evil", &m).await;
    assert_eq!(r.status(), 201, "async mode accepts, then decides");
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        if !s.hub.quarantined("acme/a", "evil") {
            break;
        }
    }
    assert_eq!(
        s.c.get(s.url("/v2/acme/a/manifests/evil"))
            .send()
            .await
            .unwrap()
            .status(),
        404,
        "a blocked file is never served"
    );
    for _ in 0..100 {
        if s.c
            .get(s.url("/v2/acme/a/manifests/good"))
            .send()
            .await
            .unwrap()
            .status()
            == 200
        {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("the clean manifest was never published");
}

#[tokio::test(flavor = "multi_thread")]
async fn every_manifest_is_signed_in_cosign_layout_and_the_key_is_published() {
    let s = start_with(|o| o.sign_auto = true).await;
    let (digest, _) = s
        .push_model("acme/s", "v1", &[("a.txt", b"x".to_vec())])
        .await;
    let keys: Value =
        s.c.get(s.url("/hub/v1/keys"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let pem = keys["keys"][0]["public_key_pem"].as_str().unwrap();
    let mut trust = llmman::hub::sign::TrustSet::default();
    trust.add_pem("hub", pem).unwrap();
    let tag = llmman::hub::sign::signature_tag(&digest);
    let sm: Value =
        s.c.get(s.url(&format!("/v2/acme/s/manifests/{tag}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(
        sm["config"]["mediaType"],
        "application/vnd.oci.image.config.v1+json"
    );
    let layer = &sm["layers"][0];
    assert_eq!(
        layer["mediaType"],
        "application/vnd.dev.cosign.simplesigning.v1+json"
    );
    let payload =
        s.c.get(s.url(&format!(
            "/v2/acme/s/blobs/{}",
            layer["digest"].as_str().unwrap()
        )))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let sig = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        layer["annotations"]["dev.cosignproject.cosign/signature"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert!(
        trust.verify(&payload, &sig).is_some(),
        "the published key verifies the signature"
    );
    let p: Value = serde_json::from_slice(&payload).unwrap();
    assert_eq!(
        p["critical"]["image"]["docker-manifest-digest"],
        digest.as_str()
    );
    assert_eq!(p["critical"]["type"], "cosign container image signature");
    assert!(p["critical"]["identity"]["docker-reference"]
        .as_str()
        .unwrap()
        .ends_with("/acme/s"));
    // the signature is a referrer of what it signs
    let idx: Value =
        s.c.get(s.url(&format!("/v2/acme/s/referrers/{digest}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert!(idx["manifests"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["artifactType"] == "application/vnd.dev.cosign.simplesigning.v1+json"));
    // and the HF side reports it
    let sg: Value =
        s.c.get(s.url("/api/models/acme/s/signatures/main"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(sg["signed"], true);
    assert_eq!(sg["verified"], true);
}

#[tokio::test(flavor = "multi_thread")]
async fn require_signature_refuses_unsigned_manifests_and_accepts_a_trusted_client_signature() {
    let client_key = tempfile::tempdir().unwrap();
    let signer =
        llmman::hub::sign::Signer::load_or_generate(&client_key.path().join("k.pem")).unwrap();
    let pubkey = client_key.path().join("k.pub");
    std::fs::write(&pubkey, signer.public_pem()).unwrap();
    let s = start_with(|o| {
        o.trust_keys = vec![pubkey.clone()];
        o.require_signature = true;
    })
    .await;
    let cfg = s.push_blob("acme/r", b"{}").await;
    let layer = s.push_blob("acme/r", b"layer").await;
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": layer, "size": 5 }],
    });
    let r = s.push_manifest("acme/r", "v1", &m).await;
    assert_eq!(r.status(), 403);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "DENIED"
    );
    // sign the digest the way `cosign` or `llmman push --sign-key` does, push the .sig, then the manifest
    let digest = format!("sha256:{}", sha(&serde_json::to_vec(&m).unwrap()));
    let host = s.base.trim_start_matches("http://").to_string();
    let payload = llmman::hub::sign::payload(&format!("{host}/acme/r"), &digest);
    let sig = base64_of(&signer.sign(&payload).unwrap());
    let pl = s.push_blob("acme/r", &payload).await;
    let sm = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/vnd.dev.cosign.simplesigning.v1+json", "digest": pl, "size": payload.len(),
                     "annotations": { "dev.cosignproject.cosign/signature": sig } }],
    });
    let r = s
        .push_manifest("acme/r", &llmman::hub::sign::signature_tag(&digest), &sm)
        .await;
    assert_eq!(
        r.status(),
        201,
        "signature artifacts are accepted before their manifest"
    );
    let r = s.push_manifest("acme/r", "v1", &m).await;
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
    // a signature by an untrusted key does not count
    let other =
        llmman::hub::sign::Signer::load_or_generate(&client_key.path().join("o.pem")).unwrap();
    let m2 = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": layer, "size": 5 }],
        "annotations": { "x": "y" },
    });
    let d2 = format!("sha256:{}", sha(&serde_json::to_vec(&m2).unwrap()));
    let p2 = llmman::hub::sign::payload(&format!("{host}/acme/r"), &d2);
    let pl2 = s.push_blob("acme/r", &p2).await;
    let sm2 = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/vnd.dev.cosign.simplesigning.v1+json", "digest": pl2, "size": p2.len(),
                     "annotations": { "dev.cosignproject.cosign/signature": base64_of(&other.sign(&p2).unwrap()) } }],
    });
    assert_eq!(
        s.push_manifest("acme/r", &llmman::hub::sign::signature_tag(&d2), &sm2)
            .await
            .status(),
        201
    );
    assert_eq!(s.push_manifest("acme/r", "v2", &m2).await.status(), 403);
    // a model under a signature tag would skip the scan: only cosign layers may use one
    assert_eq!(
        s.push_manifest("acme/r", &llmman::hub::sign::signature_tag(&d2), &m)
            .await
            .status(),
        400
    );
}

/// The real cosign binary verifies a signature the hub wrote.
#[tokio::test(flavor = "multi_thread")]
async fn cosign_verifies_what_the_hub_signs() {
    if std::env::var_os("LLMMAN_HUB_E2E").is_none_or(|v| v != "1") {
        eprintln!("SKIPPED cosign_verifies_what_the_hub_signs: opt-in, set LLMMAN_HUB_E2E=1 (and COSIGN=/path/to/cosign if it is not on PATH)");
        return;
    }
    let cosign = std::env::var_os("COSIGN")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("PATH").and_then(|p| {
                std::env::split_paths(&p)
                    .map(|d| d.join("cosign"))
                    .find(|c| c.is_file())
            })
        });
    let Some(cosign) = cosign else {
        eprintln!("SKIPPED cosign_verifies_what_the_hub_signs: no cosign binary on PATH (set COSIGN=/path/to/cosign); this is the one check that proves interoperability with the real tool");
        return;
    };
    let s = start_with(|o| o.sign_auto = true).await;
    s.push_model("acme/c", "v1", &[("a.txt", b"x".to_vec())])
        .await;
    let keys: Value =
        s.c.get(s.url("/hub/v1/keys"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let pub_path = s.dir.path().join("hub.pub");
    std::fs::write(
        &pub_path,
        keys["keys"][0]["public_key_pem"].as_str().unwrap(),
    )
    .unwrap();
    let host = s.base.trim_start_matches("http://").to_string();
    let out = tokio::task::spawn_blocking(move || {
        std::process::Command::new(cosign)
            .args([
                "verify",
                "--insecure-ignore-tlog=true",
                "--allow-http-registry",
                "--key",
            ])
            .arg(&pub_path)
            .arg(format!("{host}/acme/c:v1"))
            .env("COSIGN_EXPERIMENTAL", "0")
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn recorded_client_requests_replay_with_the_statuses_the_client_saw() {
    let s = start().await;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hub_hf");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    assert!(files.len() >= 10);
    for f in files {
        let fx: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
        let method =
            reqwest::Method::from_bytes(fx["method"].as_str().unwrap().as_bytes()).unwrap();
        let mut url = s.url(fx["path"].as_str().unwrap());
        if let Some(q) = fx["query"].as_object().filter(|q| !q.is_empty()) {
            let qs: Vec<String> = q
                .iter()
                .flat_map(|(k, v)| {
                    // A recorded value is a string or a list of them.
                    let vals = v.as_array().cloned().unwrap_or_else(|| vec![v.clone()]);
                    vals.into_iter()
                        .map(|v| format!("{k}={}", v.as_str().unwrap_or("")))
                        .collect::<Vec<_>>()
                })
                .collect();
            url = format!("{url}?{}", qs.join("&"));
        }
        let mut req = s.c.request(method, &url);
        let mut text_override: Option<String> = None;
        for (k, v) in fx["headers"].as_object().unwrap() {
            if matches!(
                k.as_str(),
                "content-type" | "authorization" | "accept" | "user-agent"
            ) {
                req = req.header(k.as_str(), v.as_str().unwrap());
            }
        }
        let body = &fx["body"];
        if body["length"].as_u64().unwrap_or(0) > 0 && body["truncated"] == false {
            let mut text = body["text_prefix"].as_str().unwrap().to_string();
            // The recorded server's commit ids are not ours: name our head as the parent.
            if let Some(at) = text.find("\"parentCommit\": \"") {
                let head: Value =
                    s.c.get(s.url("/api/models/tester/up/revision/main"))
                        .send()
                        .await
                        .unwrap()
                        .json()
                        .await
                        .unwrap();
                let from = at + "\"parentCommit\": \"".len();
                text.replace_range(from..from + 40, head["sha"].as_str().unwrap());
            }
            text_override = Some(text);
        }
        if let Some(t) = text_override {
            req = req.body(t);
        }
        let r = req.send().await.unwrap();
        // The recorded server opened a pull request; this hub refuses them on purpose.
        let want = if fx["query"]["create_pr"].is_null()
            || !fx["path"].as_str().unwrap().contains("/commit/")
        {
            fx["response"]["status"].as_u64().unwrap()
        } else {
            400
        };
        let got = r.status().as_u16();
        let text = r.text().await.unwrap_or_default();
        assert_eq!(
            got as u64,
            want,
            "{}: {text}",
            f.file_name().unwrap().to_string_lossy()
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn hf_lfs_commit_resolve_tree_refs_branches_and_error_codes() {
    let s = start().await;
    let r =
        s.c.post(s.url("/api/repos/create"))
            .json(&json!({ "name": "m", "organization": "tester" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.json::<Value>().await.unwrap()["url"]
        .as_str()
        .unwrap()
        .ends_with("/tester/m"));
    let r =
        s.c.post(s.url("/api/repos/create"))
            .json(&json!({ "name": "m", "organization": "tester" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 409);
    assert!(
        r.json::<Value>().await.unwrap()["url"].is_string(),
        "the client reads url from a 409"
    );
    // preupload decides regular vs lfs
    let big = safetensors(7, 40_000);
    let r = s
        .c
        .post(s.url("/api/models/tester/m/preupload/main"))
        .json(&json!({ "files": [ { "path": "w.safetensors", "size": big.len(), "sample": "" }, { "path": "README.md", "size": 12, "sample": "" } ] }))
        .send()
        .await
        .unwrap();
    let pre: Value = r.json().await.unwrap();
    assert_eq!(pre["files"][0]["uploadMode"], "lfs");
    assert_eq!(pre["files"][1]["uploadMode"], "regular");
    assert_eq!(pre["files"][1]["shouldIgnore"], false);
    // LFS batch, PUT, verify
    let oid = sha(&big);
    let r = s
        .c
        .post(s.url("/tester/m.git/info/lfs/objects/batch"))
        .header("accept", "application/vnd.git-lfs+json")
        .json(&json!({ "operation": "upload", "transfers": ["basic", "multipart"], "objects": [ { "oid": oid, "size": big.len() } ], "hash_algo": "sha256", "ref": { "name": "main" } }))
        .send()
        .await
        .unwrap();
    let batch: Value = r.json().await.unwrap();
    let up = &batch["objects"][0]["actions"]["upload"];
    let href = up["href"].as_str().unwrap();
    assert!(
        up["header"]["chunk_size"].is_null(),
        "a small file is a single PUT"
    );
    // a PUT with the wrong content is refused and stores nothing
    let r = s.c.put(href).body(vec![1u8; 10]).send().await.unwrap();
    assert_eq!(r.status(), 400);
    let r = s.c.put(href).body(big.clone()).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r =
        s.c.post(
            batch["objects"][0]["actions"]["verify"]["href"]
                .as_str()
                .unwrap(),
        )
        .json(&json!({ "oid": oid, "size": big.len() }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    // a tampered URL is refused
    let r =
        s.c.put(href.replace("sig=", "sig=x"))
            .body(big.clone())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 403);
    // the already-stored object has no actions the second time
    let r = s
        .c
        .post(s.url("/tester/m.git/info/lfs/objects/batch"))
        .json(&json!({ "operation": "upload", "objects": [ { "oid": oid, "size": big.len() } ] }))
        .send()
        .await
        .unwrap();
    assert!(r.json::<Value>().await.unwrap()["objects"][0]["actions"].is_null());
    // commit: lfsFile, an inline file and a nested path
    let ndjson = format!(
        "{}\n{}\n{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "add weights", "description": "" } }),
        json!({ "key": "lfsFile", "value": { "path": "w.safetensors", "algo": "sha256", "oid": oid, "size": big.len() } }),
        json!({ "key": "file", "value": { "content": base64_of(b"# readme\n"), "path": "README.md", "encoding": "base64" } }),
        json!({ "key": "file", "value": { "content": base64_of(b"{}"), "path": "sub/dir/cfg.json", "encoding": "base64" } }),
    );
    let r =
        s.c.post(s.url("/api/models/tester/m/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(ndjson)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let commit: Value = r.json().await.unwrap();
    let sha1 = commit["commitOid"].as_str().unwrap().to_string();
    assert_eq!(sha1.len(), 40);
    assert!(commit["commitUrl"].as_str().unwrap().contains("/commit/"));
    // an lfsFile whose object was never uploaded is refused
    let ghost = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "x" } }),
        json!({ "key": "lfsFile", "value": { "path": "g.bin", "algo": "sha256", "oid": sha(b"ghost"), "size": 5 } })
    );
    let r =
        s.c.post(s.url("/api/models/tester/m/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(ghost)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
    // resolve: headers the client requires, Range, HEAD
    let r =
        s.c.head(s.url("/tester/m/resolve/main/w.safetensors"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x-repo-commit"], sha1.as_str());
    assert_eq!(r.headers()["etag"], format!("\"{oid}\"").as_str());
    assert_eq!(r.headers()["x-linked-etag"], format!("\"{oid}\"").as_str());
    assert_eq!(r.headers()["x-linked-size"], big.len().to_string().as_str());
    assert_eq!(
        r.headers()["content-length"],
        big.len().to_string().as_str()
    );
    let r =
        s.c.get(s.url(&format!("/tester/m/resolve/{sha1}/w.safetensors")))
            .header("range", "bytes=100-199")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 206);
    assert_eq!(
        r.headers()["content-range"],
        format!("bytes 100-199/{}", big.len()).as_str()
    );
    assert_eq!(r.bytes().await.unwrap().as_ref(), &big[100..200]);
    let r =
        s.c.get(s.url("/tester/m/resolve/main/README.md"))
            .send()
            .await
            .unwrap();
    assert_eq!(
        r.headers()["etag"],
        "\"1a4c2c5b0e8f6a8b3cc4a7d6c9ab1bb6c7a8c1f5\""
            .replace(
                "1a4c2c5b0e8f6a8b3cc4a7d6c9ab1bb6c7a8c1f5",
                &git_oid(b"# readme\n")
            )
            .as_str()
    );
    assert_eq!(r.text().await.unwrap(), "# readme\n");
    // error codes the client keys off
    for (url, code) in [
        ("/tester/m/resolve/main/nope.txt", "EntryNotFound"),
        ("/tester/m/resolve/nobranch/README.md", "RevisionNotFound"),
        ("/nobody/none/resolve/main/README.md", "RepoNotFound"),
        ("/api/models/nobody/none", "RepoNotFound"),
        ("/api/models/tester/m/revision/zzz", "RevisionNotFound"),
    ] {
        let r = s.c.get(s.url(url)).send().await.unwrap();
        assert_eq!(r.status(), 404, "{url}");
        assert_eq!(r.headers()["x-error-code"], code, "{url}");
        assert!(r.json::<Value>().await.unwrap()["error"].is_string());
    }
    // tree: recursive, pagination by Link, nested paths
    let r =
        s.c.get(s.url("/api/models/tester/m/tree/main?recursive=true&expand=false&limit=2"))
            .send()
            .await
            .unwrap();
    let link = r.headers()["link"].to_str().unwrap().to_string();
    assert!(
        link.starts_with("<http://127.0.0.1:") && link.ends_with("rel=\"next\""),
        "{link}"
    );
    let page1: Value = r.json().await.unwrap();
    assert_eq!(page1.as_array().unwrap().len(), 2);
    let next = link
        .trim_start_matches('<')
        .split(">;")
        .next()
        .unwrap()
        .to_string();
    let page2: Value = s.c.get(&next).send().await.unwrap().json().await.unwrap();
    assert!(!page2.as_array().unwrap().is_empty());
    let all: Value =
        s.c.get(s.url("/api/models/tester/m/tree/main?recursive=true&expand=false"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let entries = all.as_array().unwrap();
    let w = entries
        .iter()
        .find(|e| e["path"] == "w.safetensors")
        .unwrap();
    assert_eq!(w["type"], "file");
    assert_eq!(w["lfs"]["oid"], oid.as_str());
    assert!(w["lfs"]["pointerSize"].as_u64().unwrap() > 100);
    assert_eq!(w["oid"].as_str().unwrap().len(), 40);
    assert!(entries
        .iter()
        .any(|e| e["path"] == "sub/dir" && e["type"] == "directory"));
    let sub: Value =
        s.c.get(s.url("/api/models/tester/m/tree/main/sub%2Fdir"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(sub[0]["path"], "sub/dir/cfg.json");
    let r =
        s.c.get(s.url("/api/models/tester/m/tree/main/nodir"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.headers()["x-error-code"], "EntryNotFound");
    // model info with blobs and securityStatus, refs, branches and tags
    let info: Value =
        s.c.get(s.url("/api/models/tester/m?blobs=true&securityStatus=true"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(info["sha"], sha1.as_str());
    let sib = info["siblings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["rfilename"] == "w.safetensors")
        .unwrap();
    assert_eq!(sib["lfs"]["sha256"], oid.as_str());
    assert!(info["securityRepoStatus"]["scansDone"].is_boolean());
    assert_eq!(info["safetensors"]["total"], 40_000);
    assert_eq!(
        s.c.post(s.url("/api/models/tester/m/branch/dev"))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        s.c.post(s.url("/api/models/tester/m/branch/dev"))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        409
    );
    assert_eq!(
        s.c.post(s.url("/api/models/tester/m/tag/main"))
            .json(&json!({ "tag": "v1" }))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let refs: Value =
        s.c.get(s.url("/api/models/tester/m/refs"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let names = |k: &str| -> Vec<String> {
        refs[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["name"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(names("branches"), ["dev", "main"]);
    assert_eq!(names("tags"), ["v1"]);
    assert!(refs["converts"].is_array());
    assert_eq!(
        s.c.get(s.url("/api/models/tester/m/revision/v1"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        s.c.delete(s.url("/api/models/tester/m/branch/dev"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        s.c.delete(s.url("/api/models/tester/m/tag/v1"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    // delete a file; move the repo; delete it
    let del = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "rm" } }),
        json!({ "key": "deletedFile", "value": { "path": "README.md" } })
    );
    assert_eq!(
        s.c.post(s.url("/api/models/tester/m/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(del)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        s.c.get(s.url("/tester/m/resolve/main/README.md"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let r =
        s.c.post(s.url("/api/repos/move"))
            .json(&json!({ "fromRepo": "tester/m", "toRepo": "tester/m2", "type": "model" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        s.c.get(s.url("/tester/m2/resolve/main/w.safetensors"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        s.c.get(s.url("/api/models/tester/m"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let r =
        s.c.delete(s.url("/api/repos/delete"))
            .json(&json!({ "name": "m2", "organization": "tester", "type": "model" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        s.c.get(s.url("/api/models/tester/m2"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    // validate-yaml answers JSON; datasets are refused clearly
    assert!(s
        .c
        .post(s.url("/api/validate-yaml"))
        .json(&json!({ "content": "x", "repoType": "model" }))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .is_ok());
    let r =
        s.c.post(s.url("/api/repos/create"))
            .json(&json!({ "name": "d", "organization": "tester", "type": "dataset" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
}

/// Parts may arrive in any order, concurrently with the one that unblocks them.
#[tokio::test(flavor = "multi_thread")]
async fn hf_multipart_lfs_upload_accepts_parts_in_any_order_and_rejects_a_wrong_length() {
    let s = start().await;
    let r =
        s.c.post(s.url("/api/repos/create"))
            .json(&json!({ "name": "m", "organization": "tester" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let big = prng(7, (100 << 20) + 1);
    let oid = sha(&big);
    let batch: Value = s
        .c
        .post(s.url("/tester/m.git/info/lfs/objects/batch"))
        .json(&json!({ "operation": "upload", "transfers": ["multipart"], "objects": [ { "oid": oid, "size": big.len() } ] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let up = &batch["objects"][0]["actions"]["upload"];
    let chunk: usize = up["header"]["chunk_size"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let part = |n: usize| &big[(n - 1) * chunk..(n * chunk).min(big.len())];
    let put = |n: usize, body: Vec<u8>| {
        let url = up["header"][format!("{n:05}")]
            .as_str()
            .unwrap()
            .to_string();
        let c = s.c.clone();
        async move { c.put(url).body(body).send().await.unwrap() }
    };
    // a part of the wrong length is refused and can be sent again
    assert_eq!(put(2, part(2)[..10].to_vec()).await.status(), 400);
    let parts = big.len().div_ceil(chunk);
    // later parts first: they wait until the parts before them have landed
    for n in [3, 2, 1].into_iter().chain(4..=parts) {
        let r = put(n, part(n).to_vec()).await;
        assert_eq!(r.status(), 200, "part {n}");
    }
    let r = s.c.post(up["href"].as_str().unwrap()).send().await.unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let r =
        s.c.get(s.url(&format!("/v2/tester/m/blobs/sha256:{oid}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(sha(&r.bytes().await.unwrap()), oid);
}

fn git_oid(data: &[u8]) -> String {
    llmman::hub::hf_store::git_oid_of_bytes(data)
}

#[tokio::test(flavor = "multi_thread")]
async fn the_same_bytes_are_stored_once_whichever_protocol_wrote_them() {
    let s = start().await;
    let weights = safetensors(11, 30_000);
    // OCI first
    s.push_model(
        "owner/shared",
        "oci",
        &[
            ("model.safetensors", weights.clone()),
            ("config.json", b"{\"n\":1}".to_vec()),
        ],
    )
    .await;
    // browsable as a Hugging Face repo, byte-equal
    let tree: Value =
        s.c.get(s.url("/api/models/owner/shared/tree/oci?recursive=true"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let paths: Vec<&str> = tree
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths, ["config.json", "model.safetensors"]);
    let got =
        s.c.get(s.url("/owner/shared/resolve/oci/model.safetensors"))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    assert_eq!(got.as_ref(), weights.as_slice());
    // HF upload of the same file: LFS batch says it is already there
    let oid = sha(&weights);
    s.c.post(s.url("/api/repos/create"))
        .json(&json!({ "name": "other", "organization": "owner" }))
        .send()
        .await
        .unwrap();
    let r = s
        .c
        .post(s.url("/owner/other.git/info/lfs/objects/batch"))
        .json(
            &json!({ "operation": "upload", "objects": [ { "oid": oid, "size": weights.len() } ] }),
        )
        .send()
        .await
        .unwrap();
    assert!(
        r.json::<Value>().await.unwrap()["objects"][0]["actions"].is_null(),
        "already stored: no upload offered"
    );
    let ndjson = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "reuse" } }),
        json!({ "key": "lfsFile", "value": { "path": "model.safetensors", "algo": "sha256", "oid": oid, "size": weights.len() } })
    );
    let r =
        s.c.post(s.url("/api/models/owner/other/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(ndjson)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let blobs = std::fs::read_dir(s.dir.path().join("blobs/sha256"))
        .unwrap()
        .count();
    assert!(std::fs::metadata(s.dir.path().join("blobs/sha256").join(&oid)).is_ok());
    // HF upload, then OCI pull: a valid ModelPack manifest with the same layer digest
    let m =
        s.c.get(s.url("/v2/owner/other/manifests/main"))
            .send()
            .await
            .unwrap();
    assert_eq!(m.status(), 200);
    let manifest: llmman::storage::oci::Manifest =
        serde_json::from_slice(&m.bytes().await.unwrap()).unwrap();
    assert_eq!(
        manifest.artifact_type.as_deref(),
        Some("application/vnd.cncf.model.manifest.v1+json")
    );
    assert_eq!(
        manifest.config.media_type,
        "application/vnd.cncf.model.config.v1+json"
    );
    let layer = manifest
        .layers
        .iter()
        .find(|l| l.digest == format!("sha256:{oid}"))
        .unwrap();
    assert_eq!(layer.media_type, "application/vnd.cncf.model.weight.v1.raw");
    let ann = layer.annotations.as_ref().unwrap();
    assert_eq!(ann["org.cncf.model.filepath"], "model.safetensors");
    assert_eq!(ann["org.opencontainers.image.title"], "model.safetensors");
    let blob =
        s.c.get(s.url(&format!("/v2/owner/other/blobs/sha256:{oid}")))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    assert_eq!(blob.as_ref(), weights.as_slice());
    // llmman's own store code reads the directory the hub wrote, with no conversion
    let store = llmman::storage::OciStore::open(s.dir.path()).unwrap();
    let found = store.find("hub.local/owner/other:main").unwrap();
    let mf = store.read_manifest(&found.digest).unwrap();
    assert_eq!(mf.layers.len(), manifest.layers.len());
    assert!(blobs >= 4);
    let listed: Vec<String> = store
        .list()
        .unwrap()
        .into_iter()
        .map(|i| i.reference)
        .collect();
    assert!(
        listed.iter().any(|r| r == "hub.local/owner/shared:oci"),
        "{listed:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_llmman_wrote_is_served_without_conversion() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = safetensors(5, 8000);
    {
        let store = llmman::storage::OciStore::open(dir.path()).unwrap();
        let src = tempfile::tempdir().unwrap();
        std::fs::write(src.path().join("model.safetensors"), &bytes).unwrap();
        std::fs::write(src.path().join("config.json"), b"{\"a\":1}").unwrap();
        store
            .build(
                src.path(),
                "docker.io/ai/demo:v1",
                &Default::default(),
                true,
            )
            .unwrap();
    }
    let s = start_in(dir, |_| {}, Limits::default(), None).await;
    let r =
        s.c.get(s.url("/v2/docker.io/ai/demo/tags/list"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let m =
        s.c.get(s.url("/v2/docker.io/ai/demo/manifests/v1"))
            .send()
            .await
            .unwrap();
    assert_eq!(m.status(), 200);
    let manifest: Value = m.json().await.unwrap();
    assert!(manifest["layers"].as_array().unwrap().len() >= 2);
    // the hub's sidecar sits beside the store; llmman still lists it
    assert!(s.dir.path().join("hub/VERSION").exists());
    let store = llmman::storage::OciStore::open(s.dir.path()).unwrap();
    assert!(store.find("docker.io/ai/demo:v1").is_ok());
}

fn build_image(store_dir: &Path, reference: &str, files: &[(&str, &[u8])]) {
    let store = llmman::storage::OciStore::open(store_dir).unwrap();
    let src = tempfile::tempdir().unwrap();
    for (n, d) in files {
        std::fs::write(src.path().join(n), d).unwrap();
    }
    store
        .build(src.path(), reference, &Default::default(), true)
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_chunk_protocol_sends_and_fetches_only_what_the_other_side_lacks() {
    let s = start().await;
    let authority = s.base.trim_start_matches("http://").to_string();
    let reference = |tag: &str| format!("{authority}/team/model:{tag}");
    let base = safetensors(21, 3_000_000);
    let local = tempfile::tempdir().unwrap();
    let opts = llmman::hub::client::ClientOpts {
        concurrency: 4,
        ..Default::default()
    };
    build_image(
        local.path(),
        &reference("v1"),
        &[("model.safetensors", &base), ("config.json", b"{\"v\":1}")],
    );
    let first = llmman::hub::client::push(local.path(), &reference("v1"), &opts)
        .await
        .unwrap();
    assert!(first.used_hub_protocol);
    assert!(
        first.bytes_transferred > 3_000_000,
        "{}",
        first.bytes_transferred
    );
    // an edited copy: a few bytes changed in the middle
    let mut edited = base.clone();
    for b in &mut edited[1_500_000..1_500_064] {
        *b ^= 0xA5;
    }
    build_image(
        local.path(),
        &reference("v2"),
        &[
            ("model.safetensors", &edited),
            ("config.json", b"{\"v\":2}"),
        ],
    );
    let second = llmman::hub::client::push(local.path(), &reference("v2"), &opts)
        .await
        .unwrap();
    assert!(second.used_hub_protocol);
    assert!(
        second.bytes_transferred < 200_000,
        "the second push sent {} bytes of a {} byte model",
        second.bytes_transferred,
        edited.len()
    );
    assert!(
        second.chunks_skipped * 10 > second.chunks_total * 9,
        "{second:?}"
    );
    let blob =
        s.c.get(s.url(&format!("/v2/team/model/blobs/sha256:{}", sha(&edited))))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    assert_eq!(
        blob.as_ref(),
        edited.as_slice(),
        "the assembled blob is byte-exact"
    );
    // a stock OCI client sees both tags
    assert_eq!(
        s.c.get(s.url("/v2/team/model/manifests/v2"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    // pull v1 into an empty store, then v2 into the same store: the second moves only the difference
    let dest = tempfile::tempdir().unwrap();
    let p1 = llmman::hub::client::pull(dest.path(), &reference("v1"), &opts)
        .await
        .unwrap();
    assert!(p1.bytes_transferred > 3_000_000);
    let p2 = llmman::hub::client::pull(dest.path(), &reference("v2"), &opts)
        .await
        .unwrap();
    assert!(p2.bytes_transferred < 200_000, "{p2:?}");
    assert_eq!(
        std::fs::read(dest.path().join("blobs/sha256").join(sha(&edited))).unwrap(),
        edited
    );
    let st = llmman::storage::OciStore::open(dest.path()).unwrap();
    assert!(st.find(&reference("v2")).is_ok());
    // raw protocol checks: a recipe naming a missing chunk is a 409 listing it; a lying chunk is refused
    let c = llmman::hub::chunker::ChunkId::of(b"nobody has this");
    let r =
        s.c.post(s.url("/hub/v1/chunks/missing?repo=team/model"))
            .json(&json!({ "ids": [c.to_hex()] }))
            .send()
            .await
            .unwrap();
    assert_eq!(
        r.json::<Value>().await.unwrap()["missing"][0],
        c.to_hex().as_str()
    );
    let r =
        s.c.put(s.url(&format!("/hub/v1/chunks/{}?repo=team/model", c.to_hex())))
            .body("different bytes")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400);
    let caps: Value =
        s.c.get(s.url("/hub/v1"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(caps["protocol"], "llmman-hub");
    assert_eq!(caps["chunker"]["id"], llmman::hub::chunker::CHUNKER_ID);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_the_protocol_gets_plain_oci() {
    // The client asks GET /hub/v1 first; an answer that is not the protocol's means plain OCI.
    let app = axum::Router::new().route(
        "/hub/v1",
        axum::routing::get(|| async { axum::http::StatusCode::NOT_FOUND }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let local = tempfile::tempdir().unwrap();
    let r = format!("{addr}/o/m:v1");
    build_image(local.path(), &r, &[("a.txt", b"x")]);
    let opts = llmman::hub::client::ClientOpts::default();
    // plain OCI is the Go shim's push, which fails here against a server with no /v2/,
    // proving the fallback was taken rather than the chunk path.
    let res = llmman::hub::client::push(local.path(), &r, &opts).await;
    assert!(res.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn gc_keeps_everything_a_manifest_reaches_and_survives_a_crash_at_any_step() {
    let s = start().await;
    s.push_model("o/live", "v1", &[("a.txt", b"live bytes".to_vec())])
        .await;
    let orphan = s.push_blob("o/live", b"nobody references me").await;
    // a manifest written, its tag never (a crash between the two steps)
    let cfg = s.push_blob("o/live", b"{}").await;
    let layer = s
        .push_blob("o/live", b"layer of a manifest that never got a tag")
        .await;
    s.hub.store.faults.arm("manifest.before_tag");
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": layer, "size": 40 }],
    });
    let r = s.push_manifest("o/live", "crashy", &m).await;
    assert_eq!(r.status(), 500);
    assert_eq!(
        s.c.get(s.url("/v2/o/live/manifests/crashy"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let hub = s.hub.clone();
    // the sweep itself dies after marking: nothing may be deleted
    hub.store.faults.arm("gc.after_mark");
    let h = hub.clone();
    let err = tokio::task::spawn_blocking(move || {
        llmman::hub::maint::gc(&h, std::time::Duration::ZERO, false, false)
    })
    .await
    .unwrap();
    assert!(err.is_err());
    assert!(
        hub.store.has_blob(&orphan[7..]),
        "a failed sweep deleted nothing"
    );
    // a real sweep with no grace period removes only unreferenced objects
    let h = hub.clone();
    let rep = tokio::task::spawn_blocking(move || {
        llmman::hub::maint::gc(&h, std::time::Duration::ZERO, false, false)
    })
    .await
    .unwrap()
    .unwrap();
    assert!(rep.blobs_removed >= 2, "{rep:?}");
    assert!(!hub.store.has_blob(&orphan[7..]));
    assert!(!hub.store.has_blob(&layer[7..]));
    let r =
        s.c.get(s.url("/v2/o/live/manifests/v1"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let m: Value = r.json().await.unwrap();
    for l in m["layers"].as_array().unwrap() {
        let d = l["digest"].as_str().unwrap();
        assert!(hub.store.has_blob(&d[7..]), "a live layer survived");
        assert_eq!(
            s.c.get(s.url(&format!("/v2/o/live/blobs/{d}")))
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
    }
    // a grace period protects what an upload in flight just wrote
    let fresh = s
        .push_blob("o/live", b"just uploaded, tag comes next")
        .await;
    let h = hub.clone();
    tokio::task::spawn_blocking(move || {
        llmman::hub::maint::gc(&h, std::time::Duration::from_secs(3600), false, false)
    })
    .await
    .unwrap()
    .unwrap();
    assert!(hub.store.has_blob(&fresh[7..]));
    // the dry run lists and deletes nothing
    let h = hub.clone();
    let dry = tokio::task::spawn_blocking(move || {
        llmman::hub::maint::gc(&h, std::time::Duration::ZERO, false, true)
    })
    .await
    .unwrap()
    .unwrap();
    assert!(dry.would_remove.iter().any(|x| *x == fresh[7..]));
    assert!(hub.store.has_blob(&fresh[7..]));
}

#[tokio::test(flavor = "multi_thread")]
async fn fsck_finds_corruption_and_reindex_rebuilds_a_deleted_sidecar() {
    let s = start().await;
    let (_, m) = s
        .push_model(
            "o/f",
            "v1",
            &[("model.safetensors", safetensors(9, 60_000))],
        )
        .await;
    let layer = m["layers"][0]["digest"].as_str().unwrap().to_string();
    let hub = s.hub.clone();
    let h = hub.clone();
    let rep = tokio::task::spawn_blocking(move || llmman::hub::maint::fsck(&h, Default::default()))
        .await
        .unwrap()
        .unwrap();
    assert!(rep.is_clean(), "{rep:?}");
    assert!(rep.blobs_checked >= 3);
    // flip one byte of a blob on disk
    let p = s.dir.path().join("blobs/sha256").join(&layer[7..]);
    let mut bytes = std::fs::read(&p).unwrap();
    bytes[100] ^= 1;
    std::fs::write(&p, &bytes).unwrap();
    let h = hub.clone();
    let rep = tokio::task::spawn_blocking(move || llmman::hub::maint::fsck(&h, Default::default()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(rep.corrupt_blobs, vec![layer[7..].to_string()]);
    assert!(p.exists(), "fsck never deletes without a flag");
    bytes[100] ^= 1;
    std::fs::write(&p, &bytes).unwrap();
    // delete the whole sidecar: nothing is lost, reindex rebuilds it
    let root = s.dir.keep();
    std::fs::remove_dir_all(root.join("hub")).unwrap();
    let h = tokio::task::spawn_blocking(move || Hub::open(quiet_opts(&root)).unwrap())
        .await
        .unwrap();
    let h2 = h.clone();
    let rep = tokio::task::spawn_blocking(move || llmman::hub::maint::reindex(&h2, false))
        .await
        .unwrap()
        .unwrap();
    assert!(rep.recipes_after >= 2 && rep.chunks > 0, "{rep:?}");
    assert_eq!(rep.repositories, 1);
    assert!(h.store.read_recipe(&layer[7..]).is_some());
    let stats = llmman::hub::maint::stats(&h);
    assert!(stats["logical_bytes"].as_u64().unwrap() > 60_000);
    assert!(stats["reflink"]["supported"].is_boolean());
    assert!(stats["physical_bytes"].is_u64() || stats["physical_bytes"].is_null());
}

#[tokio::test(flavor = "multi_thread")]
async fn limits_metrics_and_tls() {
    let s = start_full(
        |_| {},
        Limits {
            max_blob_bytes: 1000,
            ..Limits::default()
        },
        None,
    )
    .await;
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/?digest=sha256:aa"))
            .body(vec![0u8; 5000])
            .send()
            .await
            .unwrap();
    assert!(r.status().is_client_error() || r.status().is_server_error());
    let d = format!("sha256:{}", sha(&[7u8; 5000]));
    let r =
        s.c.post(s.url(&format!("/v2/o/m/blobs/uploads/?digest={d}")))
            .body(vec![7u8; 5000])
            .send()
            .await
            .unwrap();
    assert!(!r.status().is_success(), "over the blob size limit");
    // an oversized manifest
    let r =
        s.c.put(s.url("/v2/o/m/manifests/big"))
            .header("content-type", "application/vnd.oci.image.manifest.v1+json")
            .body(vec![b' '; 5 << 20])
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 413);
    let m =
        s.c.get(s.url("/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
    assert!(
        m.contains("llmman_hub_requests_total{protocol=\"oci\""),
        "{m}"
    );
    assert_eq!(
        s.c.get(s.url("/healthz")).send().await.unwrap().status(),
        200
    );

    let dir = tempfile::tempdir().unwrap();
    let cert =
        rcgen::generate_simple_self_signed(vec!["localhost".to_string(), "127.0.0.1".to_string()])
            .unwrap();
    std::fs::write(dir.path().join("c.pem"), cert.cert.pem()).unwrap();
    std::fs::write(dir.path().join("k.pem"), cert.signing_key.serialize_pem()).unwrap();
    let t = start_full(
        |_| {},
        Limits::default(),
        Some((dir.path().join("c.pem"), dir.path().join("k.pem"))),
    )
    .await;
    let r = t.c.get(t.url("/v2/")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(t.base.starts_with("https://"));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_http2_request_names_its_host_in_the_token_realm() {
    let s = start_with(|o| {
        o.auth_toml = Some(
            "[[tokens]]\nname = \"ci\"\ntoken = \"secret\"\ngrants = [ { repo = \"**\", access = \"write\" } ]\n"
                .into(),
        );
    })
    .await;
    let h2 = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let r = h2.get(s.url("/v2/")).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.version(), reqwest::Version::HTTP_2);
    let challenge = r.headers()["www-authenticate"].to_str().unwrap();
    let host = s.base.trim_start_matches("http://");
    assert!(
        challenge.contains(&format!("http://{host}/v2/token")),
        "{challenge}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn malformed_paging_and_chunk_requests_are_refused_not_fatal() {
    let s = start().await;
    s.push_model("o/m", "main", &[("a.txt", b"a".to_vec())])
        .await;
    let r =
        s.c.get(s.url(&format!(
            "/api/models/o/m/tree/main?offset={}&limit=50",
            usize::MAX
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert!(r
        .json::<Value>()
        .await
        .unwrap()
        .as_array()
        .unwrap()
        .is_empty());

    for body in [r#"{"ids":[7]}"#, r#"{"ids":"x"}"#, r#"{}"#] {
        let r =
            s.c.post(s.url("/hub/v1/chunks/missing?repo=o/m"))
                .body(body)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 400, "{body}");
    }
    let r =
        s.c.post(s.url("/hub/v1/chunks/missing?repo=o/m"))
            .body(r#"{"ids":[]}"#)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);

    // A batch is a run of (id, length, bytes) frames, checked as they arrive.
    let frame = |data: &[u8]| {
        let mut f = llmman::hub::chunker::ChunkId::of(data).0.to_vec();
        f.extend((data.len() as u32).to_le_bytes());
        f.extend(data);
        f
    };
    let post = |body: Vec<u8>| s.c.post(s.url("/hub/v1/chunks?repo=o/m")).body(body).send();
    let mut two = frame(b"first chunk");
    two.extend(frame(&prng(5, 5000)));
    let r = post(two.clone()).await.unwrap();
    assert_eq!(r.status(), 201);
    assert_eq!(r.json::<Value>().await.unwrap()["stored"], 2);
    assert_eq!(
        post(two[..two.len() - 1].to_vec()).await.unwrap().status(),
        400
    );
    let mut huge = frame(b"x");
    huge[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(post(huge).await.unwrap().status(), 400);
    let mut lying = frame(b"some bytes");
    lying[0] ^= 1;
    assert_eq!(post(lying).await.unwrap().status(), 400);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commit_may_not_keep_unbounded_paths() {
    let s = start().await;
    s.c.post(s.url("/api/repos/create"))
        .json(&json!({ "name": "c", "organization": "t" }))
        .send()
        .await
        .unwrap();
    let long = "d".repeat(5000);
    let body = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "x" } }),
        json!({ "key": "deletedFile", "value": { "path": long } })
    );
    let r =
        s.c.post(s.url("/api/models/t/c/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(body)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 400, "{}", r.text().await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn blob_heads_ignore_range_and_an_oversized_upload_is_a_413() {
    let s = start_full(
        |_| {},
        Limits {
            max_blob_bytes: 1000,
            ..Limits::default()
        },
        None,
    )
    .await;
    let small = prng(1, 600);
    let d = s.push_blob("o/m", &small).await;
    let r =
        s.c.head(s.url(&format!("/v2/o/m/blobs/{d}")))
            .header("range", "bytes=0-0")
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-length"], "600");
    let r =
        s.c.post(s.url("/v2/o/m/blobs/uploads/"))
            .body(prng(2, 5000))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 413);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dotted_single_name_repository_keeps_its_tags_across_a_reload() {
    let s = start().await;
    s.push_model("a.b", "v1", &[("c.json", b"{}".to_vec())])
        .await;
    let tags = |s: &Srv| {
        let c = s.c.clone();
        let url = s.url("/v2/a.b/tags/list");
        async move {
            c.get(url)
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }
    };
    assert_eq!(tags(&s).await["tags"], json!(["v1"]));
    let hub = s.hub.clone();
    tokio::task::spawn_blocking(move || hub.reload_all().unwrap())
        .await
        .unwrap();
    assert_eq!(tags(&s).await["tags"], json!(["v1"]));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_index_naming_a_child_of_the_wrong_size_is_refused() {
    let s = start().await;
    let (digest, manifest) = s
        .push_model("o/idx", "child", &[("a.txt", b"a".to_vec())])
        .await;
    let size = serde_json::to_vec(&manifest).unwrap().len();
    let index = |size: usize| {
        json!({
            "schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [{ "mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": digest, "size": size }],
        })
    };
    let put = |size: usize| {
        s.c.put(s.url("/v2/o/idx/manifests/multi"))
            .header("content-type", "application/vnd.oci.image.index.v1+json")
            .body(serde_json::to_vec(&index(size)).unwrap())
            .send()
    };
    assert_eq!(put(size + 1).await.unwrap().status(), 400);
    assert_eq!(put(size).await.unwrap().status(), 201);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signature_tag_takes_only_a_small_plain_config() {
    let s = start().await;
    let layer = s.push_blob("o/s", b"payload").await;
    let big = s.push_blob("o/s", &prng(4, 70_000)).await;
    let manifest = |config: Value| {
        json!({
            "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": config,
            "layers": [{ "mediaType": "application/vnd.dev.cosign.simplesigning.v1+json", "digest": layer, "size": 7 }],
        })
    };
    let tag = llmman::hub::sign::signature_tag(&format!("sha256:{}", sha(b"x")));
    let cfg = s.push_blob("o/s", b"{}").await;
    for bad in [
        json!({ "mediaType": "application/vnd.cncf.model.config.v1+json", "digest": cfg, "size": 2 }),
        json!({ "mediaType": "application/vnd.oci.image.config.v1+json", "digest": big, "size": 70_000 }),
    ] {
        assert_eq!(
            s.push_manifest("o/s", &tag, &manifest(bad)).await.status(),
            400
        );
    }
    let ok = json!({ "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 });
    assert_eq!(
        s.push_manifest("o/s", &tag, &manifest(ok)).await.status(),
        201
    );
}

/// A sweep that marked before a manifest was pushed must find its blobs too young to take.
#[tokio::test(flavor = "multi_thread")]
async fn publishing_a_manifest_refreshes_the_age_of_the_blobs_it_names() {
    let s = start().await;
    let layer = s.push_blob("o/age", b"an old unreferenced layer").await;
    let cfg = s.push_blob("o/age", b"{}").await;
    let old = |d: &str| {
        let p = s
            .dir
            .path()
            .join("blobs/sha256")
            .join(d.trim_start_matches("sha256:"));
        let t = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
        llmman::fsutil::set_mtime(&p, t).unwrap();
        p
    };
    let (lp, cp) = (old(&layer), old(&cfg));
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": layer, "size": 25 }],
    });
    assert_eq!(s.push_manifest("o/age", "v1", &m).await.status(), 201);
    for p in [lp, cp] {
        let age = p.metadata().unwrap().modified().unwrap().elapsed().unwrap();
        assert!(
            age < std::time::Duration::from_secs(600),
            "{p:?} is {age:?} old"
        );
    }
}

/// Parts of a multipart upload that has not seen every part cannot be completed, and a part the
/// client abandoned mid-body can be sent again.
#[tokio::test(flavor = "multi_thread")]
async fn hf_multipart_complete_waits_for_every_part_and_an_abandoned_part_is_sent_again() {
    use futures::StreamExt as _;
    let s = start().await;
    s.c.post(s.url("/api/repos/create"))
        .json(&json!({ "name": "m", "organization": "tester" }))
        .send()
        .await
        .unwrap();
    let big = prng(9, (100 << 20) + 1);
    let oid = sha(&big);
    let batch: Value = s
        .c
        .post(s.url("/tester/m.git/info/lfs/objects/batch"))
        .json(&json!({ "operation": "upload", "transfers": ["multipart"], "objects": [ { "oid": oid, "size": big.len() } ] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let up = &batch["objects"][0]["actions"]["upload"];
    let chunk: usize = up["header"]["chunk_size"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let part = |n: usize| &big[(n - 1) * chunk..(n * chunk).min(big.len())];
    let url = |n: usize| {
        up["header"][format!("{n:05}")]
            .as_str()
            .unwrap()
            .to_string()
    };
    let parts = big.len().div_ceil(chunk);
    let complete = || async { s.c.post(up["href"].as_str().unwrap()).send().await.unwrap() };

    assert_eq!(
        s.c.put(url(1))
            .body(part(1).to_vec())
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(complete().await.status(), 400, "one part of {parts}");

    // Part 2 starts, delivers a megabyte and is abandoned.
    let stalled = futures::stream::once(async {
        Ok::<_, std::io::Error>(bytes::Bytes::from(vec![7u8; 1 << 20]))
    })
    .chain(futures::stream::pending());
    let first = tokio::time::timeout(
        std::time::Duration::from_millis(500),
        s.c.put(url(2))
            .body(reqwest::Body::wrap_stream(stalled))
            .send(),
    )
    .await;
    assert!(first.is_err(), "the stalled part should not have finished");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let r = s.c.put(url(2)).body(part(2).to_vec()).send().await.unwrap();
        if r.status() == 200 {
            break;
        }
        assert_eq!(r.status(), 409, "{}", r.text().await.unwrap());
        assert!(
            std::time::Instant::now() < deadline,
            "the abandoned part stays reserved"
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    for n in 3..=parts {
        assert_eq!(
            s.c.put(url(n))
                .body(part(n).to_vec())
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
    }
    let r = complete().await;
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let got =
        s.c.get(s.url(&format!("/v2/tester/m/blobs/sha256:{oid}")))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    assert_eq!(sha(&got), oid);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_manifest_llmmans_gc_could_not_read_is_refused() {
    let s = start().await;
    let layer = s.push_blob("o/strict", b"x").await;
    let cfg = s.push_blob("o/strict", b"{}").await;
    // a descriptor with no mediaType
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": layer, "size": 1 }],
    });
    assert_eq!(s.push_manifest("o/strict", "v1", &m).await.status(), 400);
}
