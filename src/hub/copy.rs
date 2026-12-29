//! `llmman hub copy SRC DST`: copies an image from any registry to a hub, every platform of an
//! index. By default each layer is stored as an uncompressed tar (the media type
//! `application/vnd.oci.image.layer.v1.tar`) so the hub's chunk exchange and block cloning can
//! de-duplicate it, and the manifests are rewritten as OCI; `preserve_digests` copies blobs and
//! manifests byte for byte instead.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context};
use futures::{StreamExt, TryStreamExt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::client::{self, Api, Caps, ClientOpts, Remote, TransferReport};
use super::image::{is_foreign_layer, is_image_layer, MT_DOCKER_CONFIG, MT_OCI_CONFIG};
use super::registry::{MT_DOCKER_LIST, MT_DOCKER_MANIFEST, MT_OCI_INDEX, MT_OCI_MANIFEST};
use crate::storage::oci::{sorted_json, split_digest};

const MT_OCI_TAR: &str = "application/vnd.oci.image.layer.v1.tar";
/// Layers at least this large are fetched as parallel ranges when asked for.
const RANGED_MIN: u64 = 32 << 20;
/// A blob this small is uploaded in one request whatever the destination offers.
const SMALL_BLOB: u64 = 1 << 20;
const ACCEPT: &str = "application/vnd.oci.image.index.v1+json, \
    application/vnd.docker.distribution.manifest.list.v2+json, \
    application/vnd.oci.image.manifest.v1+json, \
    application/vnd.docker.distribution.manifest.v2+json";

#[derive(Debug, Clone, Default)]
pub struct CopyOpts {
    /// The destination: token, scheme, concurrency, whether to use the hub protocol.
    pub client: ClientOpts,
    /// Use http:// for the source even if it is not loopback.
    pub source_plain_http: bool,
    /// Keep the source's digests: layers keep their compression and manifests their bytes.
    pub preserve_digests: bool,
    /// Credentials for the source; without them the Docker config file is read.
    pub source_credentials: Option<(String, String)>,
    /// Where partial downloads and uncompressed layers wait (default: a cache directory).
    pub scratch: Option<PathBuf>,
    /// A layer of at least 32 MiB is fetched as this many parallel `Range` requests (0 or 1: one stream).
    pub parallel_ranges: usize,
}

#[derive(Debug, Clone, Default)]
pub struct CopyReport {
    /// Manifests written to the destination, indexes included.
    pub manifests: usize,
    pub layers_copied: usize,
    pub layers_present: usize,
    /// Bytes read from the source registry.
    pub downloaded: u64,
    /// `(source digest, destination digest)` of every manifest.
    pub digests: Vec<(String, String)>,
    /// What went to the destination.
    pub transfer: TransferReport,
}

/// A registry reference as `docker pull` reads it.
#[derive(Debug, PartialEq, Eq)]
struct SourceRef {
    /// Where to connect.
    host: String,
    repo: String,
    reference: String,
    /// The name Docker config files use for this registry.
    config_key: String,
}

impl SourceRef {
    fn parse(r: &str) -> anyhow::Result<SourceRef> {
        let (name, reference) = crate::storage::oci::split_name_and_reference(r)?;
        if name.is_empty() {
            bail!("{r} is not an image reference");
        }
        let (host, repo) = match name.split_once('/') {
            Some((h, rest))
                if h.contains('.') || h.contains(':') || h.eq_ignore_ascii_case("localhost") =>
            {
                (h.to_string(), rest.to_string())
            }
            _ => ("docker.io".to_string(), name.to_string()),
        };
        if repo.is_empty() || client::parse_authority(&host).is_none() {
            bail!("{r} is not an image reference");
        }
        let docker_hub = matches!(
            host.to_ascii_lowercase().as_str(),
            "docker.io" | "index.docker.io" | "registry-1.docker.io"
        );
        let repo = if docker_hub && !repo.contains('/') {
            format!("library/{repo}")
        } else {
            repo
        };
        Ok(if docker_hub {
            SourceRef {
                host: "registry-1.docker.io".into(),
                repo,
                reference,
                config_key: "https://index.docker.io/v1/".into(),
            }
        } else {
            SourceRef {
                config_key: host.clone(),
                host,
                repo,
                reference,
            }
        })
    }

    fn base(&self, plain_http: bool) -> String {
        let scheme = if plain_http || client::is_loopback_authority(&self.host) {
            "http"
        } else {
            "https"
        };
        format!("{scheme}://{}", self.host)
    }
}

/// Whether a destination reference names a tag or a digest.
fn has_reference(r: &str) -> bool {
    let slash = r.rfind('/').map_or(0, |i| i + 1);
    r.contains('@') || r[slash..].contains(':')
}

/// `key="value"` pairs of a `WWW-Authenticate` challenge.
fn challenge_params(h: &str) -> HashMap<String, String> {
    let rest = h.split_once(' ').map_or("", |(_, r)| r);
    let mut out = HashMap::new();
    let mut s = rest.trim();
    while let Some((k, after)) = s.split_once('=') {
        let k = k.trim().trim_start_matches(',').trim().to_ascii_lowercase();
        let after = after.trim_start();
        let (v, tail) = if let Some(q) = after.strip_prefix('"') {
            match q.split_once('"') {
                Some((v, t)) => (v.to_string(), t),
                None => (q.to_string(), ""),
            }
        } else {
            match after.split_once(',') {
                Some((v, t)) => (v.trim().to_string(), t),
                None => (after.trim().to_string(), ""),
            }
        };
        out.insert(k, v);
        s = tail.trim_start().trim_start_matches(',').trim_start();
    }
    out
}

/// A user and secret from the Docker config file for `key` (a registry name), if it has one.
fn docker_credentials(key: &str) -> Option<(String, String)> {
    use base64::Engine as _;
    let dir = std::env::var_os("DOCKER_CONFIG")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".docker")))?;
    let cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let bare = key
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let matches = |k: &str| {
        let k = k
            .trim_start_matches("https://")
            .trim_start_matches("http://");
        k.trim_end_matches('/') == bare.trim_end_matches('/')
            || (bare.starts_with("index.docker.io") && k.starts_with("index.docker.io"))
    };
    if let Some(auths) = cfg["auths"].as_object() {
        for (k, v) in auths {
            if !matches(k) {
                continue;
            }
            if let Some(t) = v["identitytoken"].as_str().filter(|t| !t.is_empty()) {
                return Some(("<token>".into(), t.to_string()));
            }
            if let Some(a) = v["auth"].as_str().filter(|a| !a.is_empty()) {
                let raw = base64::engine::general_purpose::STANDARD.decode(a).ok()?;
                let (u, p) = String::from_utf8(raw)
                    .ok()?
                    .split_once(':')
                    .map(|(u, p)| (u.to_string(), p.to_string()))?;
                return Some((u, p));
            }
            if let (Some(u), Some(p)) = (v["username"].as_str(), v["password"].as_str()) {
                return Some((u.to_string(), p.to_string()));
            }
        }
    }
    let helper = cfg["credHelpers"]
        .as_object()
        .and_then(|m| {
            m.iter()
                .find(|(k, _)| matches(k))
                .and_then(|(_, v)| v.as_str())
        })
        .or_else(|| cfg["credsStore"].as_str())?;
    let mut child = std::process::Command::new(format!("docker-credential-{helper}"))
        .arg("get")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(key.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    Some((
        v["Username"].as_str()?.to_string(),
        v["Secret"].as_str()?.to_string(),
    ))
}

/// The registry the image is read from.
struct Source {
    http: reqwest::Client,
    base: String,
    repo: String,
    creds: Option<(String, String)>,
    token: Mutex<Option<String>>,
    downloaded: AtomicU64,
    parallel: usize,
}

impl Source {
    fn new(r: &SourceRef, opts: &CopyOpts) -> anyhow::Result<Source> {
        let creds = opts
            .source_credentials
            .clone()
            .or_else(|| docker_credentials(&r.config_key));
        Ok(Source {
            http: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(15))
                .build()?,
            base: r.base(opts.source_plain_http),
            repo: r.repo.clone(),
            creds,
            token: Mutex::new(None),
            downloaded: AtomicU64::new(0),
            parallel: opts.parallel_ranges,
        })
    }

    fn request_without_auth(
        &self,
        path: &str,
        accept: Option<&str>,
        range: Option<(u64, Option<u64>)>,
    ) -> reqwest::RequestBuilder {
        let mut rq = self.http.get(format!("{}{path}", self.base));
        if let Some(a) = accept {
            rq = rq.header("accept", a);
        }
        if let Some((from, to)) = range.filter(|(f, t)| *f > 0 || t.is_some()) {
            let to = to.map_or(String::new(), |t| t.to_string());
            rq = rq.header("range", format!("bytes={from}-{to}"));
        }
        rq
    }

    fn apply_creds(&self, rq: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.creds {
            Some((u, pw)) if u == "<token>" => rq.bearer_auth(pw),
            Some((u, pw)) => rq.basic_auth(u, Some(pw)),
            None => rq,
        }
    }

    fn request(
        &self,
        path: &str,
        accept: Option<&str>,
        range: Option<(u64, Option<u64>)>,
    ) -> reqwest::RequestBuilder {
        let mut rq = self.request_without_auth(path, accept, range);
        if let Some(t) = self.token.lock().unwrap().clone() {
            rq = rq.bearer_auth(t);
        }
        rq
    }

    /// A `GET` that answers the registry's token challenge once. Only success is returned.
    async fn send(
        &self,
        path: &str,
        accept: Option<&str>,
        range: Option<(u64, Option<u64>)>,
    ) -> anyhow::Result<reqwest::Response> {
        let mut res = self.request(path, accept, range).send().await?;
        if res.status() == reqwest::StatusCode::UNAUTHORIZED {
            let challenge = res
                .headers()
                .get("www-authenticate")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            if challenge
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("bearer")
            {
                let p = challenge_params(&challenge);
                let realm = p
                    .get("realm")
                    .ok_or_else(|| anyhow!("the token challenge names no realm"))?;
                let mut rq = self.http.get(realm).query(&[(
                    "scope",
                    p.get("scope")
                        .cloned()
                        .unwrap_or_else(|| format!("repository:{}:pull", self.repo)),
                )]);
                if let Some(s) = p.get("service") {
                    rq = rq.query(&[("service", s)]);
                }
                let rq = self.apply_creds(rq);
                let v: Value = rq
                    .send()
                    .await?
                    .error_for_status()
                    .context("fetch a registry token")?
                    .json()
                    .await?;
                let tok = v["token"]
                    .as_str()
                    .or_else(|| v["access_token"].as_str())
                    .ok_or_else(|| anyhow!("the token service sent no token"))?
                    .to_string();
                *self.token.lock().unwrap() = Some(tok);
                res = self.request(path, accept, range).send().await?;
            } else if self.creds.is_some() {
                let rq = self.apply_creds(self.request_without_auth(path, accept, range));
                res = rq.send().await?;
            }
        }
        if !res.status().is_success() {
            let st = res.status();
            let body = res.text().await.unwrap_or_default();
            bail!(
                "{path}: {st}: {}",
                body.chars().take(300).collect::<String>()
            );
        }
        Ok(res)
    }

    async fn manifest(&self, reference: &str) -> anyhow::Result<(Vec<u8>, String)> {
        let res = self
            .send(
                &format!("/v2/{}/manifests/{reference}", self.repo),
                Some(ACCEPT),
                None,
            )
            .await
            .with_context(|| format!("read the manifest {reference} of the source"))?;
        let ct = res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let bytes = res.bytes().await?.to_vec();
        self.downloaded
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        // A tag cannot hold a ':', so a reference with one is a digest.
        if reference.contains(':') {
            split_digest(reference).context("the source's digest")?;
            let got = sha256_of(&bytes);
            if got != reference {
                bail!("the source's manifest {reference} hashes to {got}");
            }
        }
        let mt = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v["mediaType"].as_str().map(str::to_string))
            .unwrap_or(ct);
        Ok((bytes, mt))
    }

    /// Fetches `size` bytes as `self.parallel` ranged requests, each written where it belongs as it
    /// arrives. `Ok(false)` when the registry does not answer a range with `206`.
    async fn blob_ranged(&self, digest: &str, size: u64, part: &Path) -> anyhow::Result<bool> {
        use tokio::io::{AsyncSeekExt, AsyncWriteExt};
        let res: anyhow::Result<bool> = async {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(part)?;
            f.set_len(size)?;
            drop(f);
            let step = size.div_ceil(self.parallel as u64).max(8 << 20);
            let starts: Vec<u64> = (0..size).step_by(step as usize).collect();
            let results: Vec<anyhow::Result<bool>> = futures::stream::iter(starts)
                .map(|from| async move {
                    let to = (from + step).min(size) - 1;
                    let res = self
                        .send(
                            &format!("/v2/{}/blobs/{digest}", self.repo),
                            None,
                            Some((from, Some(to))),
                        )
                        .await?;
                    if res.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                        return Ok(false);
                    }
                    let mut f = tokio::fs::OpenOptions::new().write(true).open(part).await?;
                    f.seek(std::io::SeekFrom::Start(from)).await?;
                    let mut stream = res.bytes_stream();
                    while let Some(b) = stream.try_next().await? {
                        self.downloaded.fetch_add(b.len() as u64, Ordering::Relaxed);
                        f.write_all(&b).await?;
                    }
                    f.flush().await?;
                    Ok(true)
                })
                .buffer_unordered(self.parallel)
                .collect()
                .await;
            let mut all = true;
            for r in results {
                all &= r?;
            }
            Ok(all)
        }
        .await;
        if !matches!(res, Ok(true)) {
            let _ = std::fs::remove_file(part);
        }
        res
    }

    /// Downloads blob `digest` (of `size` bytes) to `dest`, continuing a partial file, and checks its digest.
    async fn blob_to(&self, digest: &str, size: u64, dest: &Path) -> anyhow::Result<()> {
        use tokio::io::AsyncWriteExt;
        let part = dest.with_extension("part");
        if self.parallel > 1
            && size >= RANGED_MIN
            && !part.exists()
            && self.blob_ranged(digest, size, &part).await?
        {
            let p = part.clone();
            if tokio::task::spawn_blocking(move || hash_file(&p)).await?? == digest {
                std::fs::rename(&part, dest)?;
                return Ok(());
            }
            let _ = std::fs::remove_file(&part);
        }
        for _ in 0..2 {
            let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
            if have > size {
                let _ = std::fs::remove_file(&part);
                have = 0;
            }
            if have < size || size == 0 {
                let res = self
                    .send(
                        &format!("/v2/{}/blobs/{digest}", self.repo),
                        None,
                        Some((have, None)),
                    )
                    .await?;
                if have > 0 && res.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                    have = 0;
                }
                let mut f = if have > 0 {
                    tokio::fs::OpenOptions::new()
                        .append(true)
                        .open(&part)
                        .await?
                } else {
                    tokio::fs::File::create(&part).await?
                };
                let mut stream = res.bytes_stream();
                while let Some(b) = stream.try_next().await? {
                    self.downloaded.fetch_add(b.len() as u64, Ordering::Relaxed);
                    f.write_all(&b).await?;
                }
                f.flush().await?;
            }
            let p = part.clone();
            if tokio::task::spawn_blocking(move || hash_file(&p)).await?? == digest {
                std::fs::rename(&part, dest)?;
                return Ok(());
            }
            let _ = std::fs::remove_file(&part);
        }
        bail!("{digest} did not match its digest after two downloads")
    }
}

fn hash_file(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hex::encode(h.finalize())))
}

/// Writes the uncompressed form of the layer at `src` to `dst`; returns its digest and size.
fn decompress_layer(src: &Path, dst: &Path) -> anyhow::Result<(String, u64)> {
    let mut f = std::fs::File::open(src)?;
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic)?;
    std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(0))?;
    let mut reader: Box<dyn Read> = if n >= 2 && magic[..2] == [0x1f, 0x8b] {
        Box::new(flate2::read::MultiGzDecoder::new(std::io::BufReader::new(
            f,
        )))
    } else if n == 4 && magic == [0x28, 0xb5, 0x2f, 0xfd] {
        Box::new(zstd::stream::read::Decoder::new(f)?)
    } else {
        Box::new(f)
    };
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(dst)?);
    let mut h = Sha256::new();
    let mut size = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        size += n as u64;
    }
    out.flush()?;
    Ok((format!("sha256:{}", hex::encode(h.finalize())), size))
}

fn is_compressed(media_type: &str) -> bool {
    media_type.ends_with("gzip") || media_type.ends_with("zstd")
}

fn sha256_of(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

fn default_scratch() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("llmman")
        .join("hub-copy")
}

struct Ctx {
    source: Source,
    api: Api,
    caps: Option<Caps>,
    opts: CopyOpts,
    scratch: PathBuf,
    threads: usize,
}

/// What one blob or layer cost.
#[derive(Default)]
struct BlobOutcome {
    copied: bool,
    present: bool,
    transfer: TransferReport,
}

impl Ctx {
    /// The size of `digest` at the destination, if it holds it.
    async fn dest_blob_size(&self, digest: &str) -> anyhow::Result<Option<u64>> {
        let r = self
            .api
            .req(
                reqwest::Method::HEAD,
                &format!("/v2/{}/blobs/{digest}", self.api.repo),
            )
            .send()
            .await?;
        if r.status().is_success() {
            // `Response::content_length` is the body's, which a HEAD answer does not have.
            return Ok(r
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok()));
        }
        Ok(None)
    }

    async fn upload(
        &self,
        path: &Path,
        digest: &str,
        media_type: &str,
        size: u64,
        out: &mut BlobOutcome,
    ) -> anyhow::Result<()> {
        out.copied = true;
        match &self.caps {
            Some(caps) if size > SMALL_BLOB && !is_compressed(media_type) => {
                client::upload_blob_chunked(
                    &self.api,
                    caps,
                    path,
                    digest,
                    &self.opts.client,
                    self.threads,
                    &mut out.transfer,
                )
                .await
            }
            _ => client::upload_blob_plain(&self.api, path, digest, &mut out.transfer).await,
        }
    }

    /// Copies the blob `digest` as it is: to the destination, unless it is there.
    async fn blob_as_is(
        &self,
        digest: &str,
        size: u64,
        media_type: &str,
    ) -> anyhow::Result<BlobOutcome> {
        let mut out = BlobOutcome::default();
        if self.dest_blob_size(digest).await?.is_some() {
            out.present = true;
            return Ok(out);
        }
        let hex = digest.trim_start_matches("sha256:");
        let file = self.scratch.join(format!("{hex}.blob"));
        self.source.blob_to(digest, size, &file).await?;
        let r = self.upload(&file, digest, media_type, size, &mut out).await;
        let _ = std::fs::remove_file(&file);
        r?;
        Ok(out)
    }

    /// Copies a layer as an uncompressed tar. Returns the new descriptor.
    async fn layer_uncompressed(
        &self,
        layer: &Value,
        diff_id: Option<&str>,
    ) -> anyhow::Result<(Value, BlobOutcome)> {
        let digest = layer["digest"].as_str().unwrap_or("");
        let size = layer["size"].as_u64().unwrap_or(0);
        let media_type = layer["mediaType"].as_str().unwrap_or("");
        let mut out = BlobOutcome::default();
        let annotations = layer_annotations(layer);
        let describe = |digest: &str, size: u64| {
            let mut d = json!({ "mediaType": MT_OCI_TAR, "digest": digest, "size": size });
            if let Some(a) = &annotations {
                d["annotations"] = a.clone();
            }
            d
        };
        if !is_compressed(media_type) {
            let o = self.blob_as_is(digest, size, media_type).await?;
            return Ok((describe(digest, size), o));
        }
        if let Some(id) = diff_id {
            if let Some(have) = self.dest_blob_size(id).await? {
                out.present = true;
                return Ok((describe(id, have), out));
            }
        }
        let hex = digest.trim_start_matches("sha256:");
        let packed = self.scratch.join(format!("{hex}.blob"));
        self.source.blob_to(digest, size, &packed).await?;
        let tar = self.scratch.join(format!("{hex}.tar"));
        let (p, t) = (packed.clone(), tar.clone());
        let decoded = tokio::task::spawn_blocking(move || decompress_layer(&p, &t)).await?;
        let _ = std::fs::remove_file(&packed);
        let (new_digest, new_size) = match decoded {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_file(&tar);
                return Err(e.context(format!("unpack the layer {digest}")));
            }
        };
        if self.dest_blob_size(&new_digest).await?.is_some() {
            out.present = true;
        } else {
            let r = self
                .upload(&tar, &new_digest, MT_OCI_TAR, new_size, &mut out)
                .await;
            let _ = std::fs::remove_file(&tar);
            r?;
            return Ok((describe(&new_digest, new_size), out));
        }
        let _ = std::fs::remove_file(&tar);
        Ok((describe(&new_digest, new_size), out))
    }
}

/// A layer's annotations without the ones that describe its compression.
fn layer_annotations(layer: &Value) -> Option<Value> {
    let m = layer["annotations"].as_object()?;
    let kept: serde_json::Map<String, Value> = m
        .iter()
        .filter(|(k, _)| {
            !k.starts_with("containerd.io/snapshot/") && !k.starts_with("io.containers.estargz")
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    (!kept.is_empty()).then_some(Value::Object(kept))
}

fn merge(into: &mut TransferReport, from: &TransferReport) {
    into.bytes_transferred += from.bytes_transferred;
    into.chunks_total += from.chunks_total;
    into.chunks_skipped += from.chunks_skipped;
}

fn is_index(v: &Value, media_type: &str) -> bool {
    matches!(media_type, MT_OCI_INDEX | MT_DOCKER_LIST) || v["manifests"].is_array()
}

/// A manifest at the destination: its digest, size and media type.
type Written = (String, u64, String);
type WrittenFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<Written>> + Send + 'a>>;

/// Copies one manifest (and what it names); returns where it went.
fn copy_manifest<'a>(
    ctx: &'a Ctx,
    bytes: Vec<u8>,
    media_type: String,
    tag: Option<&'a str>,
    report: &'a mut CopyReport,
) -> WrittenFuture<'a> {
    Box::pin(async move {
        let source_digest = sha256_of(&bytes);
        let doc: Value =
            serde_json::from_slice(&bytes).context("the source manifest is not JSON")?;
        let preserve = ctx.opts.preserve_digests;
        let (new_bytes, new_type) = if is_index(&doc, &media_type) {
            let mut idx = doc.clone();
            for child in idx["manifests"].as_array().into_iter().flatten() {
                split_digest(child["digest"].as_str().unwrap_or(""))
                    .context("a manifest in the source's index")?;
            }
            for child in idx["manifests"].as_array_mut().into_iter().flatten() {
                let digest = child["digest"].as_str().unwrap_or("").to_string();
                let (cb, cmt) = ctx.source.manifest(&digest).await?;
                let (nd, ns, nmt) = copy_manifest(ctx, cb, cmt, None, report).await?;
                if !preserve {
                    child["digest"] = json!(nd);
                    child["size"] = json!(ns);
                    child["mediaType"] = json!(nmt);
                }
            }
            if preserve {
                (bytes.clone(), media_type.clone())
            } else {
                idx["mediaType"] = json!(MT_OCI_INDEX);
                (sorted_json(idx)?, MT_OCI_INDEX.to_string())
            }
        } else {
            match copy_image_blobs(ctx, &doc, preserve, report).await? {
                None => (bytes.clone(), media_type.clone()),
                Some(v) => (sorted_json(v)?, MT_OCI_MANIFEST.to_string()),
            }
        };
        let new_digest = sha256_of(&new_bytes);
        let reference = tag.map_or_else(|| new_digest.clone(), str::to_string);
        let put = ctx
            .api
            .req(
                reqwest::Method::PUT,
                &format!("/v2/{}/manifests/{reference}", ctx.api.repo),
            )
            .header("content-type", &new_type)
            .body(new_bytes.clone());
        let res = ctx.api.ok(put, "push a manifest").await?;
        report.transfer.scan_pending |= res
            .headers()
            .get("x-llmman-hub-scan")
            .is_some_and(|v| v == "pending");
        report.transfer.bytes_transferred += new_bytes.len() as u64;
        report.manifests += 1;
        report.digests.push((source_digest, new_digest.clone()));
        Ok((new_digest, new_bytes.len() as u64, new_type))
    })
}

/// Copies the config and layers of an image manifest. `None` when the manifest is kept as it is,
/// the rewritten manifest otherwise.
async fn copy_image_blobs(
    ctx: &Ctx,
    doc: &Value,
    preserve: bool,
    report: &mut CopyReport,
) -> anyhow::Result<Option<Value>> {
    let config = doc["config"].clone();
    let cfg_digest = config["digest"].as_str().unwrap_or("").to_string();
    let cfg_size = config["size"].as_u64().unwrap_or(0);
    let cfg_type = config["mediaType"].as_str().unwrap_or("").to_string();
    let layers: Vec<Value> = doc["layers"].as_array().cloned().unwrap_or_default();
    // Digests name scratch files and URLs, so they are all checked before anything is copied.
    for layer in &layers {
        if !is_foreign_layer(layer["mediaType"].as_str().unwrap_or("")) {
            split_digest(layer["digest"].as_str().unwrap_or(""))
                .context("a layer of the source")?;
        }
    }
    // The config is read first: its `diff_ids` are the digests of the uncompressed layers, which
    // tells the copy what the destination already holds without downloading anything.
    let mut diff_ids: Vec<String> = Vec::new();
    if !cfg_digest.is_empty() {
        split_digest(&cfg_digest).context("the source's config")?;
        let present = ctx.dest_blob_size(&cfg_digest).await?.is_some();
        if !(present && preserve) {
            let file = ctx
                .scratch
                .join(format!("{}.cfg", cfg_digest.trim_start_matches("sha256:")));
            ctx.source.blob_to(&cfg_digest, cfg_size, &file).await?;
            if !preserve && cfg_size < (4 << 20) {
                if let Ok(c) = std::fs::read(&file)
                    .map_err(anyhow::Error::from)
                    .and_then(|b| Ok(serde_json::from_slice::<Value>(&b)?))
                {
                    // One bad entry would shift the rest onto the wrong layers, so then none is used.
                    diff_ids = c["rootfs"]["diff_ids"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|d| {
                            d.as_str()
                                .filter(|d| split_digest(d).is_ok())
                                .map(str::to_string)
                        })
                        .collect::<Option<Vec<_>>>()
                        .unwrap_or_default();
                }
            }
            if !present {
                let mut o = BlobOutcome::default();
                let r = ctx
                    .upload(&file, &cfg_digest, &cfg_type, cfg_size, &mut o)
                    .await;
                merge(&mut report.transfer, &o.transfer);
                let _ = std::fs::remove_file(&file);
                r?;
            } else {
                let _ = std::fs::remove_file(&file);
            }
        }
    }
    let ids_match = diff_ids.len() == layers.len();
    // A layer listed twice is copied once: two copies at once would share its scratch files.
    // A foreign layer is never copied, so it doesn't stand in for an ordinary one.
    fn key(l: &Value) -> Option<(&str, &str)> {
        let mt = l["mediaType"].as_str().unwrap_or("");
        (!is_foreign_layer(mt)).then(|| (l["digest"].as_str().unwrap_or(""), mt))
    }
    let mut first: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, layer) in layers.iter().enumerate() {
        if let Some(k) = key(layer) {
            first.entry(k).or_insert(i);
        }
    }
    let jobs: Vec<(usize, Value)> = layers
        .iter()
        .enumerate()
        .filter(|(i, l)| key(l).is_none_or(|k| first[&k] == *i))
        .map(|(i, l)| (i, l.clone()))
        .collect();
    // One digest under two media types is two jobs with the same scratch files, so they take turns.
    let turns: HashMap<&str, tokio::sync::Mutex<()>> = first
        .keys()
        .map(|(digest, _)| (*digest, Default::default()))
        .collect();
    let turns = &turns;
    let results: Vec<anyhow::Result<(usize, Value, BlobOutcome, bool)>> =
        futures::stream::iter(jobs)
            .map(|(i, layer)| {
                let diff = ids_match.then(|| diff_ids[i].clone());
                async move {
                    let mt = layer["mediaType"].as_str().unwrap_or("").to_string();
                    let digest = layer["digest"].as_str().unwrap_or("").to_string();
                    let size = layer["size"].as_u64().unwrap_or(0);
                    if is_foreign_layer(&mt) {
                        // a foreign layer is named in the manifest, never stored
                        return Ok((i, layer, BlobOutcome::default(), false));
                    }
                    let _turn = turns[digest.as_str()].lock().await;
                    if preserve || !is_image_layer(&mt) {
                        let o = ctx.blob_as_is(&digest, size, &mt).await?;
                        return Ok((i, layer, o, true));
                    }
                    let (d, o) = ctx.layer_uncompressed(&layer, diff.as_deref()).await?;
                    Ok((i, d, o, true))
                }
            })
            .buffer_unordered(ctx.opts.client.concurrency.clamp(1, 16))
            .collect()
            .await;
    let mut done: HashMap<usize, Value> = HashMap::new();
    for r in results {
        let (i, d, o, counted) = r?;
        if counted {
            if o.copied {
                report.layers_copied += 1;
            } else if o.present {
                report.layers_present += 1;
            }
        }
        merge(&mut report.transfer, &o.transfer);
        done.insert(i, d);
    }
    if preserve {
        return Ok(None);
    }
    let mut out = doc.clone();
    out["mediaType"] = json!(MT_OCI_MANIFEST);
    if cfg_type == MT_DOCKER_CONFIG {
        out["config"]["mediaType"] = json!(MT_OCI_CONFIG);
    }
    // A repeat takes the copy's digest and size, and keeps its own annotations.
    out["layers"] = Value::Array(
        layers
            .iter()
            .enumerate()
            .map(|(i, l)| match key(l).map(|k| first[&k]) {
                Some(f) if f != i && is_image_layer(l["mediaType"].as_str().unwrap_or("")) => {
                    let d = &done[&f];
                    let mut e = json!({
                        "mediaType": d["mediaType"],
                        "digest": d["digest"],
                        "size": d["size"],
                    });
                    if let Some(a) = layer_annotations(l) {
                        e["annotations"] = a;
                    }
                    e
                }
                Some(f) if f != i => l.clone(),
                _ => done[&i].clone(),
            })
            .collect(),
    );
    // A Docker schema 2 manifest has no `artifactType`; an OCI manifest of an image does not need one.
    if doc["mediaType"].as_str() == Some(MT_DOCKER_MANIFEST) {
        out.as_object_mut().map(|m| m.shift_remove("artifactType"));
    }
    Ok(Some(out))
}

/// Copies `source` to `destination` (HOST[:PORT]/OWNER/NAME[:TAG] on a hub).
pub async fn copy(source: &str, destination: &str, opts: &CopyOpts) -> anyhow::Result<CopyReport> {
    let started = std::time::Instant::now();
    let src = SourceRef::parse(source)?;
    let mut dst = Remote::parse(destination)?;
    if !has_reference(destination) {
        dst.reference = src.reference.clone();
    }
    let scratch = opts.scratch.clone().unwrap_or_else(default_scratch);
    std::fs::create_dir_all(&scratch).with_context(|| format!("create {}", scratch.display()))?;
    let api = Api {
        http: client::http_client(&opts.client)?,
        base: dst.base(&opts.client),
        token: opts.client.token.clone(),
        repo: dst.repo.clone(),
        counted: Arc::new(AtomicU64::new(0)),
    };
    let caps = if opts.client.force_plain {
        None
    } else {
        client::capabilities(&api).await
    };
    let ctx = Ctx {
        source: Source::new(&src, opts)?,
        api,
        threads: std::thread::available_parallelism().map_or(2, |n| n.get().min(8)),
        caps,
        opts: opts.clone(),
        scratch,
    };
    let mut report = CopyReport::default();
    report.transfer.used_hub_protocol = ctx.caps.is_some();
    let (bytes, media_type) = ctx.source.manifest(&src.reference).await?;
    let tag = if dst.reference.starts_with("sha256:") {
        None
    } else {
        Some(dst.reference.as_str())
    };
    copy_manifest(&ctx, bytes, media_type, tag, &mut report).await?;
    report.downloaded = ctx.source.downloaded.load(Ordering::Relaxed);
    report.transfer.blobs_present = report.layers_present;
    report.transfer.blobs_total = report.layers_present + report.layers_copied;
    report.transfer.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_are_read_as_docker_pull_reads_them() {
        let r = SourceRef::parse("alpine:3.21").unwrap();
        assert_eq!(
            (r.host.as_str(), r.repo.as_str(), r.reference.as_str()),
            ("registry-1.docker.io", "library/alpine", "3.21")
        );
        let r = SourceRef::parse("bitnami/redis").unwrap();
        assert_eq!(
            (r.repo.as_str(), r.reference.as_str()),
            ("bitnami/redis", "latest")
        );
        let r = SourceRef::parse("ghcr.io/org/app:v1").unwrap();
        assert_eq!(
            (r.host.as_str(), r.repo.as_str(), r.reference.as_str()),
            ("ghcr.io", "org/app", "v1")
        );
        assert_eq!(r.base(false), "https://ghcr.io");
        let r = SourceRef::parse("127.0.0.1:5000/lib/app@sha256:abc").unwrap();
        assert_eq!(
            (r.host.as_str(), r.repo.as_str(), r.reference.as_str()),
            ("127.0.0.1:5000", "lib/app", "sha256:abc")
        );
        assert_eq!(r.base(false), "http://127.0.0.1:5000");
        assert!(SourceRef::parse("").is_err());
    }

    #[test]
    fn a_destination_names_a_tag_only_when_it_has_one() {
        assert!(has_reference("h:5000/o/n:v1"));
        assert!(has_reference("h/o/n@sha256:ab"));
        assert!(!has_reference("h:5000/o/n"));
    }

    #[test]
    fn a_token_challenge_is_split_into_its_parameters() {
        let p = challenge_params(
            r#"Bearer realm="https://auth.docker.io/token",service="registry.docker.io",scope="repository:library/alpine:pull""#,
        );
        assert_eq!(p["realm"], "https://auth.docker.io/token");
        assert_eq!(p["service"], "registry.docker.io");
        assert_eq!(p["scope"], "repository:library/alpine:pull");
    }

    #[test]
    fn layers_unpack_whatever_their_compression() {
        let dir = tempfile::tempdir().unwrap();
        let tar = vec![7u8; 100_000];
        let want = sha256_of(&tar);
        let gz = {
            let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            e.write_all(&tar).unwrap();
            e.finish().unwrap()
        };
        for (name, packed) in [
            ("gz", gz),
            ("zst", zstd::stream::encode_all(&tar[..], 1).unwrap()),
            ("plain", tar.clone()),
        ] {
            let (src, dst) = (
                dir.path().join(name),
                dir.path().join(format!("{name}.tar")),
            );
            std::fs::write(&src, packed).unwrap();
            assert_eq!(
                decompress_layer(&src, &dst).unwrap(),
                (want.clone(), tar.len() as u64),
                "{name}"
            );
            assert_eq!(std::fs::read(dst).unwrap(), tar);
        }
    }

    #[test]
    fn compression_annotations_do_not_survive_an_uncompressed_copy() {
        let l = json!({ "annotations": { "containerd.io/snapshot/stargz/toc.digest": "x", "io.containers.estargz.uncompressed-size": "1", "keep": "me" } });
        assert_eq!(layer_annotations(&l).unwrap(), json!({ "keep": "me" }));
        assert!(
            layer_annotations(&json!({ "annotations": { "io.containers.estargz.x": "1" } }))
                .is_none()
        );
    }

    #[test]
    fn source_ref_handles_tag_with_digest_ipv6_loopback_and_empty_repo() {
        for (input, host, repo, reference, base) in [
            (
                "alpine:3.21@sha256:abc",
                "registry-1.docker.io",
                "library/alpine",
                "sha256:abc",
                "https://registry-1.docker.io",
            ),
            (
                "ghcr.io/org/app:v1@sha256:abc",
                "ghcr.io",
                "org/app",
                "sha256:abc",
                "https://ghcr.io",
            ),
            (
                "[::1]:5000/lib/app:v1@sha256:abc",
                "[::1]:5000",
                "lib/app",
                "sha256:abc",
                "http://[::1]:5000",
            ),
            (
                "[::1]/lib/app",
                "[::1]",
                "lib/app",
                "latest",
                "http://[::1]",
            ),
            (
                "alpine",
                "registry-1.docker.io",
                "library/alpine",
                "latest",
                "https://registry-1.docker.io",
            ),
            (
                "LOCALHOST:5000/lib/app:v1",
                "LOCALHOST:5000",
                "lib/app",
                "v1",
                "http://LOCALHOST:5000",
            ),
            (
                "hub.LOCALHOST:5000/lib/app:v1",
                "hub.LOCALHOST:5000",
                "lib/app",
                "v1",
                "https://hub.LOCALHOST:5000",
            ),
            (
                "k3d-reg.localhost:5000/lib/app:v1",
                "k3d-reg.localhost:5000",
                "lib/app",
                "v1",
                "https://k3d-reg.localhost:5000",
            ),
        ] {
            let r = SourceRef::parse(input).unwrap();
            assert_eq!(
                (
                    r.host.as_str(),
                    r.repo.as_str(),
                    r.reference.as_str(),
                    r.base(false).as_str()
                ),
                (host, repo, reference, base),
                "{input}"
            );
        }
        // Explicit source_plain_http opts a non-loopback source into http:// without widening
        // default loopback detection or coupling it to destination client.plain_http.
        let k3d = SourceRef::parse("k3d-reg.localhost:5000/lib/app:v1").unwrap();
        assert_eq!(k3d.base(false), "https://k3d-reg.localhost:5000");
        assert_eq!(k3d.base(true), "http://k3d-reg.localhost:5000");
        let dummy_creds = Some(("test-user".to_string(), "test-pass".to_string()));
        let dst_only = CopyOpts {
            client: ClientOpts {
                plain_http: true,
                ..Default::default()
            },
            source_plain_http: false,
            source_credentials: dummy_creds.clone(),
            ..Default::default()
        };
        assert_eq!(
            Source::new(&k3d, &dst_only).unwrap().base,
            "https://k3d-reg.localhost:5000"
        );
        let src_plain = CopyOpts {
            source_plain_http: true,
            source_credentials: dummy_creds,
            ..Default::default()
        };
        assert_eq!(
            Source::new(&k3d, &src_plain).unwrap().base,
            "http://k3d-reg.localhost:5000"
        );
        for bad in [
            "ghcr.io/",
            "ghcr.io/:v1",
            "ghcr.io/org/app:",
            ":v1@sha256:abc",
            "alpine@",
            "ghcr.io/org/app@",
            "ghcr.io/org/app:v1@",
            "app:@sha256:abc",
            "ghcr.io/org/app:@sha256:abc",
            "[::1]:5000/lib/app:@sha256:abc",
            r"registry.example\.LOCALHOST/org/app:v1",
            r"registry.example\.LOCALHOST:5000/org/app:v1",
            r"registry.example\/org/app:v1",
            "[::1]:80@registry.example/org/app:v1",
            "localhost:5000@registry.example/org/app:v1",
            "user@ghcr.io/org/app:v1",
            "user@localhost/org/app:v1",
            "@localhost/org/app:v1",
            "localhost:5000?x=1/org/app:v1",
            "localhost:5000#frag/org/app:v1",
            "[::1]example.com/org/app:v1",
            "[::1]:/org/app:v1",
            "[::1]:abc/org/app:v1",
            "[::1]:0/org/app:v1",
            "[::1]:65536/org/app:v1",
            "localhost:/org/app:v1",
            "localhost:abc/org/app:v1",
            "[not-ipv6]:5000/org/app:v1",
        ] {
            assert!(SourceRef::parse(bad).is_err(), "{bad:?}");
        }
    }

    fn test_source(base: String, creds: Option<(String, String)>, parallel: usize) -> Source {
        Source {
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            base,
            repo: "lib/app".into(),
            creds,
            token: Mutex::new(None),
            downloaded: AtomicU64::new(0),
            parallel,
        }
    }

    async fn spawn_mock(app: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn basic_auth_retry_preserves_range_header_and_token_credentials() {
        use axum::http::{HeaderMap, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use base64::Engine as _;

        let payload = b"0123456789abcdef".to_vec();
        let digest = sha256_of(&payload);
        let expected_basic = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("alice:secret")
        );

        let seen_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_auths = Arc::new(Mutex::new(Vec::<String>::new()));

        let app = {
            let payload = payload.clone();
            let expected_basic = expected_basic.clone();
            let seen_ranges = seen_ranges.clone();
            let seen_auths = seen_auths.clone();
            axum::Router::new().route(
                "/v2/lib/app/blobs/:digest",
                get(move |headers: HeaderMap| {
                    let payload = payload.clone();
                    let expected_basic = expected_basic.clone();
                    let seen_ranges = seen_ranges.clone();
                    let seen_auths = seen_auths.clone();
                    async move {
                        let auth = headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        let Some(auth) = auth else {
                            return (
                                StatusCode::UNAUTHORIZED,
                                [("www-authenticate", r#"Basic realm="test""#)],
                                Vec::<u8>::new(),
                            )
                                .into_response();
                        };
                        seen_auths.lock().unwrap().push(auth.clone());
                        if auth != expected_basic && auth != "Bearer tok123" {
                            return StatusCode::UNAUTHORIZED.into_response();
                        }
                        let range = headers
                            .get("range")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        seen_ranges.lock().unwrap().push(range.clone());
                        if let Some(r) =
                            range.and_then(|v| v.strip_prefix("bytes=").map(str::to_string))
                        {
                            let start: usize = r.split('-').next().unwrap().parse().unwrap();
                            return (StatusCode::PARTIAL_CONTENT, payload[start..].to_vec())
                                .into_response();
                        }
                        (StatusCode::OK, payload).into_response()
                    }
                }),
            )
        };
        let (base, handle) = spawn_mock(app).await;

        // 1. Basic auth resume preserves Range: bytes=4- and downloads only the remaining 12 bytes.
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("basic.blob");
        std::fs::write(dest.with_extension("part"), &payload[..4]).unwrap();
        let src = test_source(base.clone(), Some(("alice".into(), "secret".into())), 1);
        src.blob_to(&digest, payload.len() as u64, &dest)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        assert_eq!(src.downloaded.load(Ordering::Relaxed), 12);
        assert_eq!(
            seen_ranges.lock().unwrap().as_slice(),
            &[Some("bytes=4-".to_string())]
        );

        // 2. Docker identitytoken ("<token>") sends Bearer auth and still preserves Range.
        let dest2 = dir.path().join("token.blob");
        std::fs::write(dest2.with_extension("part"), &payload[..6]).unwrap();
        let src2 = test_source(base, Some(("<token>".into(), "tok123".into())), 1);
        src2.blob_to(&digest, payload.len() as u64, &dest2)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&dest2).unwrap(), payload);
        assert_eq!(src2.downloaded.load(Ordering::Relaxed), 10);
        assert_eq!(
            seen_auths.lock().unwrap().as_slice(),
            &[expected_basic, "Bearer tok123".to_string()]
        );
        assert_eq!(
            seen_ranges.lock().unwrap().as_slice(),
            &[Some("bytes=4-".to_string()), Some("bytes=6-".to_string())]
        );

        handle.abort();
    }

    #[tokio::test]
    async fn bearer_token_exchange_uses_shared_creds_for_basic_and_token_identities() {
        use axum::http::{HeaderMap, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use base64::Engine as _;

        let expected_basic = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("alice:secret")
        );
        let seen_realm_auths = Arc::new(Mutex::new(Vec::<String>::new()));

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let realm = format!("{base}/token");

        let app = {
            let seen_realm_auths = seen_realm_auths.clone();
            let realm = realm.clone();
            axum::Router::new()
                .route(
                    "/token",
                    get(move |headers: HeaderMap| {
                        let seen_realm_auths = seen_realm_auths.clone();
                        async move {
                            let auth = headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("")
                                .to_string();
                            seen_realm_auths.lock().unwrap().push(auth);
                            (StatusCode::OK, axum::Json(json!({ "token": "issued-jwt" })))
                        }
                    }),
                )
                .route(
                    "/v2/lib/app/blobs/:digest",
                    get(move |headers: HeaderMap| {
                        let realm = realm.clone();
                        async move {
                            let auth = headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("");
                            if auth != "Bearer issued-jwt" {
                                return (
                                    StatusCode::UNAUTHORIZED,
                                    [(
                                        "www-authenticate",
                                        format!(
                                            r#"Bearer realm="{realm}",service="reg",scope="repository:lib/app:pull""#
                                        ),
                                    )],
                                    Vec::<u8>::new(),
                                )
                                    .into_response();
                            }
                            (StatusCode::OK, b"ok".to_vec()).into_response()
                        }
                    }),
                )
        };
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        for creds in [
            ("alice".to_string(), "secret".to_string()),
            ("<token>".to_string(), "id-tok-42".to_string()),
        ] {
            let src = test_source(base.clone(), Some(creds), 1);
            let res = src
                .send("/v2/lib/app/blobs/sha256:deadbeef", None, None)
                .await
                .unwrap();
            assert_eq!(res.bytes().await.unwrap().as_ref(), b"ok");
        }
        assert_eq!(
            seen_realm_auths.lock().unwrap().as_slice(),
            &[expected_basic, "Bearer id-tok-42".to_string()]
        );

        handle.abort();
    }

    #[tokio::test]
    async fn blob_ranged_removes_preallocated_part_on_non_partial_response_and_error() {
        use axum::http::StatusCode;
        use axum::routing::get;

        let payload = vec![0x42u8; 4096];
        let digest = sha256_of(&payload);

        let app_200 = {
            let payload = payload.clone();
            axum::Router::new().route(
                "/v2/lib/app/blobs/:digest",
                get(move || {
                    let payload = payload.clone();
                    async move { (StatusCode::OK, payload) }
                }),
            )
        };
        let (base_200, h1) = spawn_mock(app_200).await;
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("nonpartial.part");
        let src = test_source(base_200, None, 2);
        assert!(!src
            .blob_ranged(&digest, payload.len() as u64, &part)
            .await
            .unwrap());
        assert!(
            !part.exists(),
            "fallback to sequential download must not leave a full-size zero-filled .part file"
        );
        h1.abort();

        let app_err = axum::Router::new().route(
            "/v2/lib/app/blobs/:digest",
            get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        );
        let (base_err, h2) = spawn_mock(app_err).await;
        let part_err = dir.path().join("err.part");
        let src_err = test_source(base_err, None, 2);
        assert!(src_err
            .blob_ranged(&digest, payload.len() as u64, &part_err)
            .await
            .is_err());
        assert!(
            !part_err.exists(),
            "a failed ranged fetch must not leave a pre-allocated .part file behind"
        );
        h2.abort();
    }

    #[tokio::test]
    async fn blob_to_discards_oversized_part_file_including_zero_byte_blobs() {
        use axum::http::{HeaderMap, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::get;

        let digest = sha256_of(&[]);
        let app = axum::Router::new().route(
            "/v2/lib/app/blobs/:digest",
            get(|headers: HeaderMap| async move {
                if headers.contains_key("range") {
                    return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
                }
                (StatusCode::OK, Vec::<u8>::new()).into_response()
            }),
        );
        let (base, handle) = spawn_mock(app).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("empty.blob");
        std::fs::write(dest.with_extension("part"), b"stale bytes").unwrap();
        let src = test_source(base, None, 1);
        src.blob_to(&digest, 0, &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), Vec::<u8>::new());
        handle.abort();
    }

    fn mock_ctx(base: &str, scratch: PathBuf, concurrency: usize) -> Ctx {
        Ctx {
            source: test_source(base.to_string(), None, 1),
            api: Api {
                http: reqwest::Client::builder().no_proxy().build().unwrap(),
                base: base.to_string(),
                token: None,
                repo: "team/app".into(),
                counted: Arc::new(AtomicU64::new(0)),
            },
            caps: None,
            opts: CopyOpts {
                client: ClientOpts {
                    plain_http: true,
                    concurrency,
                    force_plain: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            scratch,
            threads: 2,
        }
    }

    /// A registry that serves `payload` for every manifest and blob, and a destination that
    /// holds no blob and accepts every upload.
    fn serving(payload: Vec<u8>) -> axum::Router {
        use axum::http::{Method, StatusCode, Uri};
        use axum::response::IntoResponse;
        // The body is read, or closing on it can reset the connection under the client.
        axum::Router::new().fallback(move |m: Method, uri: Uri, _: axum::body::Bytes| {
            let payload = payload.clone();
            async move {
                let p = uri.path();
                if p.starts_with("/v2/team/app/blobs/uploads/") {
                    if m == Method::POST {
                        let at = [("location", "/v2/team/app/blobs/uploads/u1")];
                        return (StatusCode::ACCEPTED, at).into_response();
                    }
                    return StatusCode::CREATED.into_response();
                }
                if p.starts_with("/v2/team/app/blobs/") {
                    return StatusCode::NOT_FOUND.into_response();
                }
                (StatusCode::OK, payload).into_response()
            }
        })
    }

    /// Digests earlier versions gave these rewritten manifests: a second copy
    /// must not push the model again under another one.
    #[tokio::test]
    async fn a_rewritten_manifest_keeps_its_digest() {
        let image = format!(
            r#"{{"schemaVersion":2,"mediaType":"{MT_DOCKER_MANIFEST}","layers":[],"config":{{}},"artifactType":"x","annotations":{{"z":"1","a":"2"}}}}"#
        );
        let digest = sha256_of(image.as_bytes());
        let index = format!(
            r#"{{"schemaVersion":2,"mediaType":"{MT_DOCKER_LIST}","manifests":[{{"size":{},"platform":{{"os":"linux","architecture":"arm64"}},"mediaType":"{MT_DOCKER_MANIFEST}","digest":"{digest}"}}]}}"#,
            image.len()
        );
        let (base, handle) = spawn_mock(serving(image.clone().into_bytes())).await;
        let dir = tempfile::tempdir().unwrap();
        let ctx = mock_ctx(&base, dir.path().to_path_buf(), 1);
        let mut report = CopyReport::default();
        copy_manifest(&ctx, index.into(), MT_DOCKER_LIST.into(), None, &mut report)
            .await
            .unwrap();
        let written: Vec<&str> = report.digests.iter().map(|(_, new)| new.as_str()).collect();
        assert_eq!(
            written,
            [
                "sha256:ca6bd40269921269e1561afe3986d7f312466c1bd6ebed19822090d39169a79f",
                "sha256:3c03b72c4f6c4da67d613eda8f98394e4cf11b85575149e6ec206b7d05d2d4f5"
            ]
        );
        handle.abort();
    }

    #[tokio::test]
    async fn a_layer_listed_twice_is_copied_once() {
        let payload = vec![7u8; 4096];
        let digest = sha256_of(&payload);
        let (base, handle) = spawn_mock(serving(payload.clone())).await;
        let layer = json!({ "mediaType": MT_OCI_TAR, "digest": digest, "size": payload.len() });
        let doc = json!({ "config": {}, "layers": [layer, layer] });
        for _ in 0..10 {
            let dir = tempfile::tempdir().unwrap();
            let ctx = mock_ctx(&base, dir.path().to_path_buf(), 8);
            let mut report = CopyReport::default();
            let out = copy_image_blobs(&ctx, &doc, false, &mut report)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(report.layers_copied, 1);
            assert_eq!(out["layers"], json!([layer, layer]));
        }
        handle.abort();
    }

    #[tokio::test]
    async fn a_repeated_layer_keeps_each_entry_s_file_path() {
        let payload = vec![7u8; 4096];
        let digest = sha256_of(&payload);
        let (base, handle) = spawn_mock(serving(payload.clone())).await;
        for mt in [MT_OCI_TAR, "application/vnd.cncf.model.weight.v1.raw"] {
            let named = |path: &str| {
                json!({
                    "mediaType": mt,
                    "digest": digest,
                    "size": payload.len(),
                    "annotations": { "org.cncf.model.filepath": path },
                })
            };
            let doc = json!({ "config": {}, "layers": [named("a.json"), named("b.json")] });
            let dir = tempfile::tempdir().unwrap();
            let ctx = mock_ctx(&base, dir.path().to_path_buf(), 8);
            let mut report = CopyReport::default();
            let out = copy_image_blobs(&ctx, &doc, false, &mut report)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(report.layers_copied, 1, "{mt}");
            assert_eq!(out["layers"], doc["layers"], "{mt}");
        }
        handle.abort();
    }

    #[tokio::test]
    async fn one_digest_under_two_media_types_is_copied_without_a_clash() {
        let payload = vec![7u8; 4096];
        let digest = sha256_of(&payload);
        let (base, handle) = spawn_mock(serving(payload.clone())).await;
        let typed = |mt: &str| json!({ "mediaType": mt, "digest": digest, "size": payload.len() });
        let doc = json!({
            "config": {},
            "layers": [
                typed("application/vnd.cncf.model.doc.v1.raw"),
                typed("application/vnd.cncf.model.code.v1.raw"),
            ],
        });
        for _ in 0..10 {
            let dir = tempfile::tempdir().unwrap();
            let ctx = mock_ctx(&base, dir.path().to_path_buf(), 8);
            let mut report = CopyReport::default();
            let out = copy_image_blobs(&ctx, &doc, false, &mut report)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(out["layers"], doc["layers"]);
        }
        handle.abort();
    }

    #[tokio::test]
    async fn a_foreign_entry_does_not_stand_in_for_a_layer_with_its_digest() {
        let payload = vec![7u8; 4096];
        let digest = sha256_of(&payload);
        let (base, handle) = spawn_mock(serving(payload.clone())).await;
        let foreign = json!({
            "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
            "digest": digest,
            "size": payload.len(),
        });
        let layer = json!({ "mediaType": MT_OCI_TAR, "digest": digest, "size": payload.len() });
        let doc = json!({ "config": {}, "layers": [foreign, layer] });
        for preserve in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let ctx = mock_ctx(&base, dir.path().to_path_buf(), 8);
            let mut report = CopyReport::default();
            copy_image_blobs(&ctx, &doc, preserve, &mut report)
                .await
                .unwrap();
            assert_eq!(report.layers_copied, 1, "preserve {preserve}");
        }
        handle.abort();
    }

    #[tokio::test]
    async fn a_source_digest_that_is_not_one_is_refused_before_any_file_is_touched() {
        let (base, handle) = spawn_mock(serving(b"registry bytes".to_vec())).await;
        let dir = tempfile::tempdir().unwrap();
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        let victim = dir.path().join("victim.part");
        std::fs::write(&victim, b"someone else's download").unwrap();
        let ctx = mock_ctx(&base, scratch, 1);
        for digest in ["sha256:../victim", "sha256:/tmp/victim", "victim"] {
            let layer = json!({ "mediaType": MT_OCI_TAR, "digest": digest, "size": 1 });
            let config = json!({ "mediaType": MT_OCI_CONFIG, "digest": digest, "size": 1 });
            for doc in [
                json!({ "config": {}, "layers": [layer] }),
                json!({ "config": config, "layers": [] }),
            ] {
                let mut report = CopyReport::default();
                let r = copy_image_blobs(&ctx, &doc, true, &mut report).await;
                assert!(r.is_err(), "{doc}");
            }
        }
        assert_eq!(
            std::fs::read(&victim).unwrap(),
            b"someone else's download".to_vec()
        );
        handle.abort();
    }

    #[tokio::test]
    async fn a_manifest_that_does_not_hash_to_its_pinned_digest_is_refused() {
        let manifest = serde_json::to_vec(&json!({ "config": {}, "layers": [] })).unwrap();
        let (base, handle) = spawn_mock(serving(manifest.clone())).await;
        let src = test_source(base, None, 1);
        let pin = format!("sha256:{}", "0".repeat(64));
        assert!(src.manifest(&pin).await.is_err());
        let (bytes, _) = src.manifest(&sha256_of(&manifest)).await.unwrap();
        assert_eq!(bytes, manifest);
        handle.abort();
    }
}
