//! `llmman hub serve` on llmman's own store: what `llmman pull` wrote is served
//! with no `--data-dir`, nothing llmman owns is lost or changed, and a server
//! nobody configured does not accept writes. The real binary, plain HTTP on
//! loopback, no network.

mod common;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use common::{gguf, prng, safetensors, sha, text};
use llmman::hf::oci;
use llmman::storage::OciStore;
use serde_json::{json, Value};

const GGUF_REF: &str = "hf.co/Acme/Tiny-GGUF:Q4_K_M";
const ST_REF: &str = "hf.co/Acme/Tiny-ST:latest";
const PACK_REF: &str = "docker.io/ai/pack:v1";

/// What `llmman pull` leaves in a store: a GGUF model and a safetensors
/// directory model written by the pull path's own writers, and a ModelPack
/// artifact written by the build path, all under their source's spelling.
struct Rig {
    dir: tempfile::TempDir,
    store: PathBuf,
    gguf: Vec<u8>,
    weights: Vec<u8>,
    config: Vec<u8>,
}

fn write_layer(store: &Path, rel: &str, bytes: &[u8]) -> oci::Descriptor {
    let scratch = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(scratch.path(), bytes).unwrap();
    let mut d = oci::write_blob_from_file(
        store,
        llmman::sources::classify_file(rel),
        scratch.path(),
        false,
    )
    .unwrap();
    d.annotations = Some(BTreeMap::from([(
        oci::ANNOTATION_FILEPATH.to_string(),
        rel.to_string(),
    )]));
    d
}

fn pull_like(store: &Path, reference: &str, model: &str, gguf_name: &str, files: &[(&str, &[u8])]) {
    let layers = files
        .iter()
        .map(|(n, b)| write_layer(store, n, b))
        .collect();
    let meta = oci::ModelMeta {
        format: if gguf_name.is_empty() {
            "safetensors"
        } else {
            "gguf"
        }
        .into(),
        ..Default::default()
    };
    let manifest =
        oci::build_cncf_manifest(store, &meta, model, gguf_name, "abc123", layers).unwrap();
    oci::write_manifest_ref(store, reference, manifest).unwrap();
}

impl Rig {
    fn new() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        std::fs::create_dir_all(dir.path().join("home")).unwrap();
        oci::ensure_layout(&store).unwrap();
        let gguf = gguf(&[("general.name", "tiny")], &prng(1, 1_500_000));
        let weights = safetensors(2, 1_200_000);
        let config = br#"{"architectures":["LlamaForCausalLM"]}"#.to_vec();
        pull_like(
            &store,
            GGUF_REF,
            "Acme/Tiny-GGUF",
            "tiny-Q4_K_M.gguf",
            &[("tiny-Q4_K_M.gguf", &gguf)],
        );
        pull_like(
            &store,
            ST_REF,
            "Acme/Tiny-ST",
            "",
            &[("model.safetensors", &weights), ("config.json", &config)],
        );
        let src = dir.path().join("pack-src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.safetensors"), safetensors(3, 300_000)).unwrap();
        std::fs::write(src.join("config.json"), b"{\"a\":1}").unwrap();
        OciStore::open(&store)
            .unwrap()
            .build(&src, PACK_REF, &Default::default(), false)
            .unwrap();
        Rig {
            dir,
            store,
            gguf,
            weights,
            config,
        }
    }

    fn llmman(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_llmman"));
        c.args(args)
            .env("LLMMAN_MODELS", &self.store)
            .env("HOME", self.dir.path().join("home"))
            .env("USERPROFILE", self.dir.path().join("home"))
            .env("LLMMAN_NO_AUTOSTART", "1")
            .env_remove("LLMMAN_HUB_DATA")
            .env_remove("LLMMAN_VERIFY")
            .env_remove("LLMMAN_VERIFY_SOURCES");
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.llmman(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(out.status.success(), "{args:?}: {}", text(&out));
        text(&out)
    }

    /// `llmman hub serve --listen 127.0.0.1:0 <args>` with no data directory.
    fn serve(&self, args: &[&str]) -> Served {
        self.serve_on("127.0.0.1:0", args)
    }

    fn serve_on(&self, listen: &str, args: &[&str]) -> Served {
        let mut child = self
            .llmman(&["hub", "serve", "--listen", listen])
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel();
        let (seen, stderr) = (lines.clone(), child.stderr.take().unwrap());
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                seen.lock().unwrap().push(line.clone());
                let _ = tx.send(line);
            }
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        let banner = loop {
            match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(l) if l.starts_with("llmman hub: serving ") => break l,
                Ok(_) => {}
                Err(_) => panic!("no startup line: {:?}", lines.lock().unwrap()),
            }
        };
        let base = banner
            .split(" on ")
            .nth(1)
            .and_then(|r| r.split(',').next())
            .unwrap()
            .to_string();
        Served {
            child,
            base,
            banner,
        }
    }

    fn blob(&self, digest: &str) -> Vec<u8> {
        std::fs::read(
            self.store
                .join("blobs/sha256")
                .join(digest.trim_start_matches("sha256:")),
        )
        .unwrap()
    }

    /// Names, sizes and modification times of everything llmman owns in the store.
    fn llmman_files(&self) -> BTreeMap<String, (u64, std::time::SystemTime)> {
        let mut out = BTreeMap::new();
        for sub in ["blobs", "manifests-v2", "oci-layout"] {
            for e in walkdir::WalkDir::new(self.store.join(sub))
                .into_iter()
                .flatten()
            {
                if e.file_type().is_file() {
                    let m = e.metadata().unwrap();
                    let rel = e.path().strip_prefix(&self.store).unwrap();
                    out.insert(rel.display().to_string(), (m.len(), m.modified().unwrap()));
                }
            }
        }
        out
    }
}

struct Served {
    child: Child,
    base: String,
    banner: String,
}

impl Served {
    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.base)
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn manifest_of(store: &Path, reference: &str) -> Value {
    let store = OciStore::open(store).unwrap();
    let desc = store.find(reference).unwrap();
    serde_json::from_slice(&store.read_blob(&desc.digest).unwrap()).unwrap()
}

fn layer(manifest: &Value, path: &str) -> Value {
    manifest["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["annotations"]["org.cncf.model.filepath"] == path)
        .unwrap_or_else(|| panic!("no layer {path} in {manifest}"))
        .clone()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hub_with_no_arguments_serves_what_llmman_pulled() {
    let rig = Rig::new();
    let before = rig.llmman_files();
    let listed_before = rig.ok(&["list"]);
    let hub = rig.serve(&[]);

    let banner = &hub.banner;
    assert!(
        banner.contains(&rig.store.display().to_string()),
        "{banner}"
    );
    assert!(banner.contains("3 models in 3 repositories"), "{banner}");
    assert!(banner.contains("http://127.0.0.1:"), "{banner}");
    assert!(banner.contains("read-only"), "{banner}");

    let http = client();
    let ggu = manifest_of(&rig.store, GGUF_REF);
    let gl = layer(&ggu, "tiny-Q4_K_M.gguf");
    let gdigest = gl["digest"].as_str().unwrap();
    assert_eq!(gdigest, format!("sha256:{}", sha(&rig.gguf)));

    // Plain OCI: the manifest by tag, the blob whole and by range.
    let m = http
        .get(hub.url("/v2/hf.co/acme/tiny-gguf/manifests/Q4_K_M"))
        .header("accept", "application/vnd.oci.image.manifest.v1+json")
        .send()
        .await
        .unwrap();
    assert_eq!(m.status(), 200);
    let served: Value = m.json().await.unwrap();
    assert_eq!(served["layers"], ggu["layers"]);
    let blob_url = hub.url(&format!("/v2/hf.co/acme/tiny-gguf/blobs/{gdigest}"));
    assert_eq!(
        http.get(&blob_url)
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        rig.gguf
    );
    let r = http
        .get(&blob_url)
        .header("range", "bytes=1000-70999")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 206);
    assert_eq!(r.bytes().await.unwrap().as_ref(), &rig.gguf[1000..71000]);

    // Hugging Face: `acme/tiny-gguf` finds the pulled `hf.co/Acme/Tiny-GGUF`.
    let hf = hub.url("/acme/tiny-gguf/resolve/main/tiny-Q4_K_M.gguf");
    let head = http.head(&hf).send().await.unwrap();
    assert_eq!(head.status(), 200);
    assert_eq!(head.headers()["content-length"], rig.gguf.len().to_string());
    let r = http
        .get(&hf)
        .header("range", format!("bytes={}-", rig.gguf.len() - 5000))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 206);
    assert_eq!(
        r.bytes().await.unwrap().as_ref(),
        &rig.gguf[rig.gguf.len() - 5000..]
    );
    let r = http
        .get(hub.url("/Acme/Tiny-ST/resolve/main/model.safetensors"))
        .header("range", "bytes=17-4112")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 206);
    assert_eq!(r.bytes().await.unwrap().as_ref(), &rig.weights[17..4113]);
    let tree: Value = http
        .get(hub.url("/api/models/acme/tiny-st/tree/main"))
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
    assert!(
        paths.contains(&"model.safetensors") && paths.contains(&"config.json"),
        "{tree}"
    );
    assert_eq!(
        http.get(hub.url("/acme/tiny-st/resolve/main/config.json"))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        rig.config
    );

    // The ModelPack artifact, over OCI.
    let pack = manifest_of(&rig.store, PACK_REF);
    let layer0 = pack["layers"][0]["digest"].as_str().unwrap();
    let got = http
        .get(hub.url(&format!("/v2/docker.io/ai/pack/blobs/{layer0}")))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(got, rig.blob(layer0));

    // The in-tree client pulls all three back and the bytes are the same.
    let dest = rig.dir.path().join("dest");
    let host = hub.base.trim_start_matches("http://").to_string();
    let opts = llmman::hub::client::ClientOpts {
        token: None,
        plain_http: true,
        concurrency: 4,
        force_plain: false,
    };
    for (stored, remote) in [
        (GGUF_REF, format!("{host}/hf.co/acme/tiny-gguf:Q4_K_M")),
        (ST_REF, format!("{host}/hf.co/acme/tiny-st:latest")),
        (PACK_REF, format!("{host}/docker.io/ai/pack:v1")),
    ] {
        let report = llmman::hub::client::pull(&dest, &remote, &opts)
            .await
            .unwrap();
        assert!(report.blobs_total >= 2, "{remote}");
        let want = manifest_of(&rig.store, stored);
        let got = manifest_of(&dest, &remote);
        assert_eq!(want["layers"], got["layers"], "{remote}");
        for l in want["layers"].as_array().unwrap() {
            let d = l["digest"].as_str().unwrap();
            let copy = std::fs::read(
                dest.join("blobs/sha256")
                    .join(d.trim_start_matches("sha256:")),
            )
            .unwrap();
            assert_eq!(copy, rig.blob(d), "{remote} {d}");
        }
    }

    // llmman keeps working on the same store while the hub runs, and after it stops.
    let during = rig.ok(&["list"]);
    for name in ["Tiny-GGUF", "Tiny-ST", "pack"] {
        assert!(during.contains(name), "{during}");
    }
    assert!(rig.ok(&["show", GGUF_REF]).contains("llama"));
    let scanned = rig.run(&["scan", GGUF_REF]);
    assert!(scanned.status.success(), "{}", text(&scanned));
    drop(hub);
    assert_eq!(rig.ok(&["list"]), listed_before);
    assert!(rig.ok(&["show", ST_REF]).contains("safetensors"));

    // Serving read-only changed nothing llmman owns.
    assert_eq!(rig.llmman_files(), before);
    assert!(rig.store.join("hub/VERSION").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_nobody_configured_accepts_no_anonymous_writes() {
    let rig = Rig::new();
    let hub = rig.serve(&[]);
    let http = client();
    let before = rig.llmman_files();

    let up = http
        .post(hub.url("/v2/acme/new/blobs/uploads/"))
        .send()
        .await
        .unwrap();
    assert!(matches!(up.status().as_u16(), 401 | 403), "{}", up.status());
    let digest = format!("sha256:{}", sha(b"x"));
    let put = http
        .post(hub.url(&format!("/v2/acme/new/blobs/uploads/?digest={digest}")))
        .body("x")
        .send()
        .await
        .unwrap();
    assert!(
        matches!(put.status().as_u16(), 401 | 403),
        "{}",
        put.status()
    );
    let del = http
        .delete(hub.url("/v2/hf.co/acme/tiny-gguf/manifests/Q4_K_M"))
        .send()
        .await
        .unwrap();
    assert!(
        matches!(del.status().as_u16(), 401 | 403),
        "{}",
        del.status()
    );
    let create = http
        .post(hub.url("/api/repos/create"))
        .json(&json!({ "name": "new", "organization": "acme" }))
        .send()
        .await
        .unwrap();
    assert!(
        matches!(create.status().as_u16(), 401 | 403),
        "{}",
        create.status()
    );
    let commit = http
        .post(hub.url("/api/models/acme/tiny-st/commit/main"))
        .header("content-type", "application/x-ndjson")
        .body("{\"key\":\"header\",\"value\":{\"summary\":\"x\"}}\n")
        .send()
        .await
        .unwrap();
    assert!(
        matches!(commit.status().as_u16(), 401 | 403),
        "{}",
        commit.status()
    );
    let chunks = http
        .post(hub.url("/hub/v1/chunks?repo=acme/new"))
        .body("x")
        .send()
        .await
        .unwrap();
    assert!(
        matches!(chunks.status().as_u16(), 401 | 403),
        "{}",
        chunks.status()
    );

    // Reads still work, and nothing changed.
    assert_eq!(
        http.get(hub.url("/v2/hf.co/acme/tiny-gguf/tags/list"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(rig.llmman_files(), before);
    drop(hub);

    // `--open` is the explicit way to let anyone write.
    let hub = rig.serve(&["--open"]);
    assert!(hub.banner.contains("open: anyone"), "{}", hub.banner);
    let put = http
        .post(hub.url(&format!("/v2/acme/new/blobs/uploads/?digest={digest}")))
        .body("x")
        .send()
        .await
        .unwrap();
    assert_eq!(put.status(), 201);

    // A tag pushed to a pulled repository lands under the spelling llmman gave it.
    let manifest = manifest_of(&rig.store, GGUF_REF);
    let r = http
        .put(hub.url("/v2/hf.co/acme/tiny-gguf/manifests/Q8_0"))
        .header("content-type", "application/vnd.oci.image.manifest.v1+json")
        .body(serde_json::to_vec(&manifest).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 201, "{}", r.text().await.unwrap());

    // A Hugging Face commit to `acme/tiny-st` lands in the pulled repository, not a new one.
    use base64::Engine as _;
    let ndjson = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "add a file" } }),
        json!({ "key": "file", "value": { "path": "README.md", "encoding": "base64",
            "content": base64::engine::general_purpose::STANDARD.encode(b"hello") } })
    );
    let r = http
        .post(hub.url("/api/models/acme/tiny-st/commit/main"))
        .header("content-type", "application/x-ndjson")
        .body(ndjson)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let got = http
        .get(hub.url("/acme/tiny-st/resolve/main/README.md"))
        .send()
        .await
        .unwrap();
    assert_eq!(got.bytes().await.unwrap().as_ref(), b"hello");
    assert!(!rig.store.join("hub/repos/acme%2Ftiny-st").exists());
    drop(hub);
    assert!(rig.ok(&["list"]).contains("Tiny-GGUF"));
    assert!(OciStore::open(&rig.store)
        .unwrap()
        .find("hf.co/Acme/Tiny-GGUF:Q8_0")
        .is_ok());
}

#[test]
fn a_listen_address_beyond_loopback_needs_a_say_in_who_gets_in() {
    let rig = Rig::new();
    let out = rig
        .llmman(&["hub", "serve", "--listen", "0.0.0.0:0"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = text(&out);
    assert!(
        err.contains("not a loopback address") && err.contains("--auth-file"),
        "{err}"
    );

    let tokens = rig.dir.path().join("tokens.toml");
    std::fs::write(
        &tokens,
        "[[tokens]]\nname = \"ci\"\ntoken = \"secret\"\ngrants = [ { repo = \"**\", access = \"write\" } ]\n",
    )
    .unwrap();
    let both = rig
        .llmman(&[
            "hub",
            "serve",
            "--listen",
            "127.0.0.1:0",
            "--open",
            "--auth-file",
        ])
        .arg(&tokens)
        .output()
        .unwrap();
    assert!(!both.status.success(), "{}", text(&both));

    let read_only = rig.serve_on("0.0.0.0:0", &["--anonymous-pull"]);
    assert!(
        read_only.banner.contains("read-only"),
        "{}",
        read_only.banner
    );
    drop(read_only);
    let tokened = rig.serve_on("0.0.0.0:0", &["--auth-file", tokens.to_str().unwrap()]);
    assert!(tokened.banner.contains("token auth"), "{}", tokened.banner);
}

#[test]
fn hub_gc_keeps_everything_llmman_owns() {
    let rig = Rig::new();
    let blobs = rig.store.join("blobs/sha256");
    let orphan = blobs.join(sha(b"nobody refers to me"));
    std::fs::write(&orphan, b"nobody refers to me").unwrap();
    let partial = blobs.join(format!("{}.tmp", sha(b"half a download")));
    std::fs::write(&partial, b"half").unwrap();
    let scratch_file = blobs.join("tmp-4242");
    std::fs::write(&scratch_file, b"half").unwrap();
    let stray = blobs.join("README");
    std::fs::write(&stray, b"not a blob").unwrap();

    // An untagged manifest the hub holds: pushed by digest into a repository.
    let hub = rig.serve(&["--open"]);
    let http = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let layer = b"layer of an untagged manifest";
    let (cfg, ld) = (
        format!("sha256:{}", sha(b"{}")),
        format!("sha256:{}", sha(layer)),
    );
    for (data, d) in [(&b"{}"[..], &cfg), (&layer[..], &ld)] {
        let r = http
            .post(hub.url(&format!("/v2/acme/held/blobs/uploads/?digest={d}")))
            .body(data.to_vec())
            .send()
            .unwrap();
        assert_eq!(r.status(), 201);
    }
    let manifest = serde_json::to_vec(&json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg, "size": 2 },
        "layers": [{ "mediaType": "application/octet-stream", "digest": ld, "size": layer.len() }],
    }))
    .unwrap();
    let md = format!("sha256:{}", sha(&manifest));
    let r = http
        .put(hub.url(&format!("/v2/acme/held/manifests/{md}")))
        .header("content-type", "application/vnd.oci.image.manifest.v1+json")
        .body(manifest)
        .send()
        .unwrap();
    assert_eq!(r.status(), 201, "{}", r.text().unwrap());
    drop(hub);

    let tagged: Vec<String> = [GGUF_REF, ST_REF, PACK_REF]
        .iter()
        .flat_map(|r| {
            let m = manifest_of(&rig.store, r);
            let mut d: Vec<String> = m["layers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l["digest"].as_str().unwrap().to_string())
                .collect();
            d.push(m["config"]["digest"].as_str().unwrap().to_string());
            d
        })
        .collect();
    let before = rig.llmman_files();

    // llmman's own sweep, with every age gate off in the hub's case below, agrees on what is live.
    let store = OciStore::open(&rig.store).unwrap();
    let live = llmman::storage::gc::referenced_digests(&store).unwrap();
    for d in tagged.iter().chain([&md, &ld, &cfg]) {
        assert!(live.contains(d), "{d} is not live");
    }

    let kept = |args: &[&str], also: &[&String]| {
        for d in tagged.iter().chain(also.iter().copied()) {
            assert!(
                blobs.join(d.trim_start_matches("sha256:")).is_file(),
                "{args:?} removed {d}"
            );
        }
        assert!(
            partial.exists() && scratch_file.exists() && stray.exists(),
            "{args:?}"
        );
        assert!(!orphan.exists(), "{args:?} left the orphan");
    };
    let plain = ["hub", "gc", "--grace-secs", "0"];
    rig.ok(&plain);
    kept(&plain, &[&md, &ld, &cfg]);
    // Forgetting untagged manifests is the hub's own, and only its own.
    let prune = ["hub", "gc", "--grace-secs", "0", "--prune-untagged"];
    rig.ok(&prune);
    kept(&prune, &[]);
    assert!(!blobs.join(md.trim_start_matches("sha256:")).exists());
    let after = rig.llmman_files();
    for (path, was) in &before {
        let held = [&md, &ld, &cfg]
            .iter()
            .any(|d| path.ends_with(d.trim_start_matches("sha256:")));
        if !held && !path.ends_with(&orphan.file_name().unwrap().to_string_lossy().to_string()) {
            assert_eq!(after.get(path), Some(was), "{path}");
        }
    }
    let listed = rig.ok(&["list"]);
    for name in ["Tiny-GGUF", "Tiny-ST", "pack"] {
        assert!(listed.contains(name), "{listed}");
    }
    assert!(rig.run(&["hub", "fsck"]).status.success());

    // A pull or push in flight holds every sweep off.
    let orphan2 = blobs.join(sha(b"another orphan"));
    std::fs::write(&orphan2, b"another orphan").unwrap();
    let scratch = rig.store.join(".llmman-pull-123");
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::write(scratch.join("model.gguf.part"), b"partial download").unwrap();
    let out = rig.ok(&["hub", "gc", "--grace-secs", "0"]);
    assert!(out.contains("pull or push is running"), "{out}");
    assert!(orphan2.exists() && scratch.join("model.gguf.part").exists());
}

#[test]
fn llmman_gc_keeps_what_the_hub_holds_without_a_tag() {
    let dir = tempfile::tempdir().unwrap();
    let store = OciStore::open(dir.path()).unwrap();
    let layer = store
        .write_blob("application/octet-stream", b"held")
        .unwrap();
    let cfg = store
        .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
        .unwrap();
    let manifest = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": cfg.media_type, "digest": cfg.digest, "size": cfg.size },
        "layers": [{ "mediaType": layer.media_type, "digest": layer.digest, "size": layer.size }],
    });
    let m = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    assert!(!llmman::storage::gc::referenced_digests(&store)
        .unwrap()
        .contains(&layer.digest));
    let marker = dir.path().join("hub/repos/acme%2Fheld/manifests");
    std::fs::create_dir_all(&marker).unwrap();
    std::fs::write(marker.join(m.digest.trim_start_matches("sha256:")), b"").unwrap();
    let live = llmman::storage::gc::referenced_digests(&store).unwrap();
    for d in [&m.digest, &layer.digest, &cfg.digest] {
        assert!(live.contains(d), "{d}");
    }
}

#[test]
fn starting_on_a_big_store_reads_no_blob() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    oci::ensure_layout(&root).unwrap();
    for i in 0..300u64 {
        let body = prng(i, 4096);
        pull_like(
            &root,
            &format!("hf.co/Owner{}/Model-{i}:latest", i % 7),
            "Owner/Model",
            "",
            &[
                ("model.safetensors", &safetensors(i, 4096)),
                ("config.json", &body[..64]),
            ],
        );
    }
    let blobs = std::fs::read_dir(root.join("blobs/sha256"))
        .unwrap()
        .count();
    assert!(blobs >= 600, "{blobs}");
    let hub = llmman::hub::Hub::open(llmman::hub::HubOptions::new(&root)).unwrap();
    let census = hub.census();
    assert_eq!((census.tags, census.repos, census.unserved), (300, 300, 0));
    assert_eq!(
        std::fs::read_dir(root.join("hub/recipes"))
            .unwrap()
            .flatten()
            .flat_map(|s| std::fs::read_dir(s.path()).unwrap())
            .count(),
        0,
        "start-up chunked a blob"
    );
}
