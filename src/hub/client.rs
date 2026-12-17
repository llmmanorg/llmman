//! The client behind `llmman hub push` and `pull`: it sends or reads only the chunks the other
//! side lacks, and uses plain OCI against a server without `GET /hub/v1`.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use futures::{StreamExt, TryStreamExt};
use sha2::{Digest as _, Sha256};

use super::chunker::{self, ChunkId, ChunkRef, Params, Segment};
use super::recipe::Recipe;
use super::store::sha256_digest;
use crate::storage::oci::{split_digest, Descriptor, Manifest};
use crate::storage::OciStore;

#[derive(Debug, Clone, Default)]
pub struct ClientOpts {
    pub token: Option<String>,
    /// Use http:// even for a non-loopback host.
    pub plain_http: bool,
    pub concurrency: usize,
    /// Never use the hub protocol, even if the server offers it.
    pub force_plain: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TransferReport {
    pub used_hub_protocol: bool,
    pub blobs_total: usize,
    pub blobs_present: usize,
    /// Body bytes sent to the server (push) or received from it (pull).
    pub bytes_transferred: u64,
    pub chunks_total: u64,
    pub chunks_skipped: u64,
    /// The hub accepted the manifest but is still scanning it.
    pub scan_pending: bool,
    /// What the `[verify]` policy said about a pulled model.
    pub notices: Vec<String>,
    pub seconds: f64,
}

#[derive(Debug, Clone)]
pub struct Remote {
    pub authority: String,
    pub repo: String,
    pub reference: String,
}

impl Remote {
    pub fn parse(r: &str) -> anyhow::Result<Remote> {
        let (name, reference) = crate::storage::oci::split_name_and_reference(r)?;
        let (authority, repo) = name
            .split_once('/')
            .filter(|(a, rp)| !a.is_empty() && !rp.is_empty())
            .ok_or_else(|| anyhow!("{r} names no host: write HOST[:PORT]/OWNER/NAME[:TAG]"))?;
        if parse_authority(authority).is_none() {
            bail!("{r} has an invalid registry host {authority:?}");
        }
        Ok(Remote {
            authority: authority.to_string(),
            repo: repo.to_string(),
            reference,
        })
    }

    /// The name a pull stores: `HOST/REPO:TAG`, or `HOST/REPO@sha256:...` for a digest pin.
    pub fn local_ref(&self) -> String {
        let sep = if self.reference.starts_with("sha256:") {
            '@'
        } else {
            ':'
        };
        format!("{}/{}{sep}{}", self.authority, self.repo, self.reference)
    }

    pub fn base(&self, opts: &ClientOpts) -> String {
        let scheme = if opts.plain_http || is_loopback_authority(&self.authority) {
            "http"
        } else {
            "https"
        };
        format!("{scheme}://{}", self.authority)
    }
}

/// Validates `authority` (`HOST[:PORT]`) with `url::Url`, rejecting userinfo,
/// path/query/fragment delimiters, whitespace/controls, empty or zero ports,
/// and malformed hosts. Returns the parsed URL so callers can inspect `host_str()`.
pub(super) fn parse_authority(authority: &str) -> Option<url::Url> {
    if authority.is_empty()
        || authority.ends_with(':')
        || authority.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, '@' | '/' | '\\' | '?' | '#')
        })
    {
        return None;
    }
    let url = url::Url::parse(&format!("https://{authority}")).ok()?;
    if url.host_str().is_none() || url.port() == Some(0) {
        return None;
    }
    Some(url)
}

pub(super) fn is_loopback_authority(authority: &str) -> bool {
    parse_authority(authority)
        .and_then(|url| url.host_str().map(crate::is_loopback_host))
        .unwrap_or(false)
}

pub(super) struct Api {
    pub(super) http: reqwest::Client,
    pub(super) base: String,
    pub(super) token: Option<String>,
    pub(super) repo: String,
    pub(super) counted: Arc<AtomicU64>,
}

impl Api {
    pub(super) fn req(&self, m: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let mut r = self.http.request(m, format!("{}{path}", self.base));
        if let Some(t) = &self.token {
            r = r.bearer_auth(t);
        }
        r
    }

    pub(super) async fn ok(
        &self,
        r: reqwest::RequestBuilder,
        what: &str,
    ) -> anyhow::Result<reqwest::Response> {
        let res = r.send().await.with_context(|| what.to_string())?;
        if !res.status().is_success() {
            let status = res.status();
            let body = res.text().await.unwrap_or_default();
            bail!(
                "{what}: {status}: {}",
                body.chars().take(300).collect::<String>()
            );
        }
        Ok(res)
    }
}

pub(super) fn http_client(opts: &ClientOpts) -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .pool_max_idle_per_host(opts.concurrency.max(4) * 2)
        .connect_timeout(std::time::Duration::from_secs(15))
        .build()?)
}

#[derive(Debug, Clone)]
pub(super) struct Caps {
    params: Params,
    format_aware: bool,
}

pub(super) async fn capabilities(api: &Api) -> Option<Caps> {
    let res = api.req(reqwest::Method::GET, "/hub/v1").send().await.ok()?;
    if !res.status().is_success() {
        return None;
    }
    let v: serde_json::Value = res.json().await.ok()?;
    if v["protocol"] != "llmman-hub"
        || v["version"].as_u64()? < 1
        || v["chunker"]["id"] != chunker::CHUNKER_ID
    {
        return None;
    }
    let c = &v["chunker"];
    let params = Params {
        min: c["min"].as_u64()? as u32,
        avg: c["avg"].as_u64()? as u32,
        max: c["max"].as_u64()? as u32,
    };
    params.validate().ok()?;
    Some(Caps {
        params,
        format_aware: c["format_aware"].as_bool().unwrap_or(false),
    })
}

fn chunk(
    path: &Path,
    caps: &Caps,
    threads: usize,
) -> anyhow::Result<(u64, chunker::Format, Vec<ChunkRef>)> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let size = file.metadata()?.len();
    if caps.format_aware {
        let (f, c) = chunker::chunk_whole_file(&file, size, caps.params, threads)?;
        Ok((size, f, c))
    } else {
        let seg = [Segment {
            start: 0,
            end: size,
        }];
        Ok((
            size,
            chunker::Format::Plain,
            chunker::chunk_file(&file, &seg, caps.params, threads)?,
        ))
    }
}

fn layers_of(m: &Manifest) -> Vec<Descriptor> {
    let mut v = vec![m.config.clone()];
    v.extend(m.layers.iter().cloned());
    v
}

fn blob_path(store: &Path, digest: &str) -> anyhow::Result<PathBuf> {
    let (_, hex) = split_digest(digest)?;
    Ok(store.join("blobs").join("sha256").join(hex))
}

/// Pushes the local image `reference` to the hub it names.
pub async fn push(
    store_root: &Path,
    reference: &str,
    opts: &ClientOpts,
) -> anyhow::Result<TransferReport> {
    let started = std::time::Instant::now();
    let remote = Remote::parse(reference)?;
    let store = OciStore::open(store_root)?;
    let desc = store
        .find(reference)
        .with_context(|| format!("{reference} is not in the local store"))?;
    let manifest_raw = store.read_blob(&desc.digest)?;
    // An index has no layers to chunk: it goes the plain way.
    let manifest = serde_json::from_slice::<Manifest>(&manifest_raw);
    let api = Api {
        http: http_client(opts)?,
        base: remote.base(opts),
        token: opts.token.clone(),
        repo: remote.repo.clone(),
        counted: Arc::new(AtomicU64::new(0)),
    };
    let caps = if opts.force_plain || manifest.is_err() {
        None
    } else {
        capabilities(&api).await
    };
    let mut report = TransferReport {
        used_hub_protocol: caps.is_some(),
        ..Default::default()
    };
    let (Some(caps), Ok(manifest)) = (caps, manifest) else {
        plain_fallback_ok(opts)?;
        let (store_s, reference_s) = (
            store_root.to_string_lossy().into_owned(),
            reference.to_string(),
        );
        tokio::task::spawn_blocking(move || crate::ffi::push(&store_s, &reference_s)).await??;
        report.seconds = started.elapsed().as_secs_f64();
        return Ok(report);
    };
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(8));
    for layer in layers_of(&manifest) {
        report.blobs_total += 1;
        let head = api
            .req(
                reqwest::Method::HEAD,
                &format!("/v2/{}/blobs/{}", api.repo, layer.digest),
            )
            .send()
            .await?;
        if head.status().is_success() {
            report.blobs_present += 1;
            continue;
        }
        let path = blob_path(store_root, &layer.digest)?;
        upload_blob_chunked(
            &api,
            &caps,
            &path,
            &layer.digest,
            opts,
            threads,
            &mut report,
        )
        .await?;
    }
    let ct = manifest.media_type.clone();
    let ct = if ct.is_empty() {
        super::registry::MT_OCI_MANIFEST.to_string()
    } else {
        ct
    };
    let put = api
        .ok(
            api.req(
                reqwest::Method::PUT,
                &format!("/v2/{}/manifests/{}", api.repo, remote.reference),
            )
            .header("content-type", ct)
            .body(manifest_raw.clone()),
            "push the manifest",
        )
        .await?;
    report.scan_pending = put
        .headers()
        .get("x-llmman-hub-scan")
        .is_some_and(|v| v == "pending");
    report.bytes_transferred += manifest_raw.len() as u64;
    let _ = api.counted.load(Ordering::Relaxed);
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// Sends the blob `digest` stored at `path` as the chunks the hub lacks, then its recipe.
pub(super) async fn upload_blob_chunked(
    api: &Api,
    caps: &Caps,
    path: &Path,
    digest: &str,
    opts: &ClientOpts,
    threads: usize,
    report: &mut TransferReport,
) -> anyhow::Result<()> {
    let path = path.to_path_buf();
    let caps2 = caps.clone();
    let (size, format, chunks) = tokio::task::spawn_blocking({
        let p = path.clone();
        move || chunk(&p, &caps2, threads)
    })
    .await??;
    let recipe = Recipe::from_chunks(size, caps.params, format, &chunks);
    report.chunks_total += chunks.len() as u64;
    let mut missing: std::collections::HashSet<ChunkId> = Default::default();
    let ids: Vec<ChunkId> = {
        let mut seen = std::collections::HashSet::new();
        chunks
            .iter()
            .map(|c| c.id)
            .filter(|id| seen.insert(*id))
            .collect()
    };
    for batch in ids.chunks(8192) {
        let body =
            serde_json::json!({ "ids": batch.iter().map(|i| i.to_hex()).collect::<Vec<_>>() });
        let res = api
            .ok(
                api.req(
                    reqwest::Method::POST,
                    &format!("/hub/v1/chunks/missing?repo={}", api.repo),
                )
                .json(&body),
                "ask the hub which chunks it lacks",
            )
            .await?;
        let v: serde_json::Value = res.json().await?;
        for m in v["missing"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str())
            .filter_map(ChunkId::from_hex)
        {
            missing.insert(m);
        }
    }
    let by_id: HashMap<ChunkId, ChunkRef> = chunks.iter().map(|c| (c.id, *c)).collect();
    let wanted: Vec<ChunkRef> = missing
        .iter()
        .filter_map(|id| by_id.get(id).copied())
        .collect();
    report.chunks_skipped +=
        ids.len() as u64 - wanted.len() as u64 + (chunks.len() - ids.len()) as u64;
    if wanted.len() == ids.len() {
        // The hub holds none of it: exchanging chunks would only make it assemble the blob again.
        report.chunks_skipped -= (chunks.len() - ids.len()) as u64;
        return upload_blob_plain(api, &path, digest, report).await;
    }
    send_chunks(api, &path, wanted, opts.concurrency.max(1), report).await?;
    let mut tries = 0;
    loop {
        let res = api
            .req(
                reqwest::Method::PUT,
                &format!(
                    "/hub/v1/recipes/{}?repo={}",
                    digest.trim_start_matches("sha256:"),
                    api.repo
                ),
            )
            .body(recipe.encode())
            .send()
            .await?;
        if res.status().is_success() {
            break;
        }
        if res.status() == reqwest::StatusCode::CONFLICT && tries == 0 {
            tries += 1;
            let v: serde_json::Value = res.json().await.unwrap_or_default();
            let ids: Vec<ChunkRef> = v["missing"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|x| x.as_str())
                .filter_map(ChunkId::from_hex)
                .filter_map(|id| by_id.get(&id).copied())
                .collect();
            send_chunks(api, &path, ids, opts.concurrency.max(1), report).await?;
            continue;
        }
        let status = res.status();
        bail!(
            "commit the recipe of {}: {status}: {}",
            digest,
            res.text().await.unwrap_or_default()
        );
    }
    report.bytes_transferred += recipe.encode().len() as u64;
    Ok(())
}

/// Uploads the blob `digest` at `path` the way docker does: one session, one `PUT` with the digest.
pub(super) async fn upload_blob_plain(
    api: &Api,
    path: &Path,
    digest: &str,
    report: &mut TransferReport,
) -> anyhow::Result<()> {
    let start = api
        .ok(
            api.req(
                reqwest::Method::POST,
                &format!("/v2/{}/blobs/uploads/", api.repo),
            ),
            "start an upload",
        )
        .await?;
    let loc = start
        .headers()
        .get("location")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| anyhow!("the destination gave no upload location"))?
        .to_string();
    let url = if loc.starts_with("http") {
        loc
    } else {
        format!("{}{loc}", api.base)
    };
    let url = format!(
        "{url}{}digest={digest}",
        if url.contains('?') { "&" } else { "?" }
    );
    let file = tokio::fs::File::open(path).await?;
    let len = file.metadata().await?.len();
    let body =
        reqwest::Body::wrap_stream(tokio_util::io::ReaderStream::with_capacity(file, 1 << 20));
    let mut rq = api
        .http
        .put(&url)
        .header("content-type", "application/octet-stream")
        .header("content-length", len)
        .body(body);
    if let Some(t) = &api.token {
        rq = rq.bearer_auth(t);
    }
    let res = rq.send().await?;
    if !res.status().is_success() {
        let st = res.status();
        bail!(
            "upload {digest}: {st}: {}",
            res.text().await.unwrap_or_default()
        );
    }
    report.bytes_transferred += len;
    Ok(())
}

/// Uploads `chunks` of the file at `path` in batched requests, `concurrency` at a time.
async fn send_chunks(
    api: &Api,
    path: &Path,
    mut chunks: Vec<ChunkRef>,
    concurrency: usize,
    report: &mut TransferReport,
) -> anyhow::Result<()> {
    chunks.sort_by_key(|c| c.offset);
    let mut batches: Vec<Vec<ChunkRef>> = Vec::new();
    let mut cur = Vec::new();
    let mut size = 0u64;
    for c in chunks {
        size += u64::from(c.len);
        cur.push(c);
        if size >= 4 << 20 {
            batches.push(std::mem::take(&mut cur));
            size = 0;
        }
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    let sent = Arc::new(AtomicU64::new(0));
    let path = path.to_path_buf();
    let results: Vec<anyhow::Result<()>> = futures::stream::iter(batches)
        .map(|batch| {
            let path = path.clone();
            let sent = sent.clone();
            async move {
                let body = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
                    let file = File::open(&path)?;
                    let mut out = Vec::new();
                    for c in &batch {
                        let mut buf = vec![0u8; c.len as usize];
                        if chunker::read_full_at(&file, &mut buf, c.offset)? != buf.len() {
                            bail!("{} changed while it was being pushed", path.display());
                        }
                        out.extend_from_slice(&c.id.0);
                        out.extend_from_slice(&c.len.to_le_bytes());
                        out.extend_from_slice(&buf);
                    }
                    Ok(out)
                })
                .await??;
                sent.fetch_add(body.len() as u64, Ordering::Relaxed);
                api.ok(
                    api.req(
                        reqwest::Method::POST,
                        &format!("/hub/v1/chunks?repo={}", api.repo),
                    )
                    .body(body),
                    "upload chunks",
                )
                .await?;
                Ok(())
            }
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;
    for r in results {
        r?;
    }
    report.bytes_transferred += sent.load(Ordering::Relaxed);
    Ok(())
}

/// A piece of the blob being assembled.
enum Piece {
    Local {
        src: PathBuf,
        src_off: u64,
        len: u64,
    },
    Remote {
        off: u64,
        len: u64,
    },
}

/// Pulls `reference` from the hub into the local store at `store_root`.
pub async fn pull(
    store_root: &Path,
    reference: &str,
    opts: &ClientOpts,
) -> anyhow::Result<TransferReport> {
    let started = std::time::Instant::now();
    let remote = Remote::parse(reference)?;
    let api = Api {
        http: http_client(opts)?,
        base: remote.base(opts),
        token: opts.token.clone(),
        repo: remote.repo.clone(),
        counted: Arc::new(AtomicU64::new(0)),
    };
    let caps = if opts.force_plain {
        None
    } else {
        capabilities(&api).await
    };
    let mut report = TransferReport {
        used_hub_protocol: caps.is_some(),
        ..Default::default()
    };
    let Some(caps) = caps else {
        return pull_plain(store_root, reference, opts, report, started).await;
    };
    let res = api
        .ok(
            api.req(
                reqwest::Method::GET,
                &format!("/v2/{}/manifests/{}", api.repo, remote.reference),
            )
            .header(
                "accept",
                format!(
                    "{}, {}, {}, {}",
                    super::registry::MT_OCI_MANIFEST,
                    super::registry::MT_DOCKER_MANIFEST,
                    super::registry::MT_OCI_INDEX,
                    super::registry::MT_DOCKER_LIST
                ),
            ),
            "fetch the manifest",
        )
        .await?;
    let manifest_raw = res.bytes().await?.to_vec();
    report.bytes_transferred += manifest_raw.len() as u64;
    let manifest_digest = sha256_digest(&manifest_raw);
    if remote.reference.starts_with("sha256:") && manifest_digest != remote.reference {
        bail!(
            "the manifest hashes to {manifest_digest}, not {}",
            remote.reference
        );
    }
    // An index names manifests, not layers: the plain OCI path pulls it with its children.
    if is_index(&manifest_raw) {
        report.used_hub_protocol = false;
        return pull_plain(store_root, reference, opts, report, started).await;
    }
    let guard = pull_guard(reference).await?;
    report.notices = guard.confirm(&manifest_digest)?;
    let manifest: Manifest = serde_json::from_slice(&manifest_raw).context("parse the manifest")?;
    let store = OciStore::open(store_root)?;
    let local_index = local_chunk_index(&store, &remote, &caps)?;
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(8));
    let _ = threads;
    for layer in layers_of(&manifest) {
        report.blobs_total += 1;
        let (_, hex) = split_digest(&layer.digest)?;
        let dest = store_root.join("blobs").join("sha256").join(hex);
        if crate::hf::oci::is_reusable_blob(&dest, layer.size) {
            report.blobs_present += 1;
            continue;
        }
        let recipe_res = api
            .req(
                reqwest::Method::GET,
                &format!("/hub/v1/recipes/{hex}?repo={}", api.repo),
            )
            .send()
            .await?;
        let recipe = if recipe_res.status().is_success() {
            let bytes = recipe_res.bytes().await?;
            report.bytes_transferred += bytes.len() as u64;
            Recipe::decode(&bytes).map_err(|e| anyhow!("bad recipe from the hub: {e}"))?
        } else {
            bail!(
                "fetch the recipe of {}: {}",
                layer.digest,
                recipe_res.status()
            );
        };
        if recipe.size != layer.size {
            bail!(
                "the hub's recipe of {} is {} bytes, the manifest says {}",
                layer.digest,
                recipe.size,
                layer.size
            );
        }
        let mut pieces: Vec<Piece> = Vec::new();
        for c in recipe.refs() {
            report.chunks_total += 1;
            match local_index.get(&c.id) {
                Some((src, off)) => {
                    report.chunks_skipped += 1;
                    if let Some(Piece::Local {
                        src: s,
                        src_off,
                        len,
                    }) = pieces.last_mut()
                    {
                        if s == src && *src_off + *len == *off {
                            *len += u64::from(c.len);
                            continue;
                        }
                    }
                    pieces.push(Piece::Local {
                        src: src.clone(),
                        src_off: *off,
                        len: u64::from(c.len),
                    });
                }
                None => {
                    if let Some(Piece::Remote { off, len }) = pieces.last_mut() {
                        if *off + *len == c.offset {
                            *len += u64::from(c.len);
                            continue;
                        }
                    }
                    pieces.push(Piece::Remote {
                        off: c.offset,
                        len: u64::from(c.len),
                    });
                }
            }
        }
        let tmp = store_root.join("blobs").join("sha256").join(format!(
            "{}-{}-pull-{hex}.tmp",
            std::process::id(),
            PULL_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let got = assemble(
            &api,
            &layer.digest,
            pieces,
            &tmp,
            recipe.size,
            opts.concurrency.max(1),
        )
        .await;
        match got {
            Ok(remote_bytes) => report.bytes_transferred += remote_bytes,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::rename(&tmp, &dest)?;
    }
    let desc = store.write_blob(
        if manifest.media_type.is_empty() {
            super::registry::MT_OCI_MANIFEST
        } else {
            &manifest.media_type
        },
        &manifest_raw,
    )?;
    store.tag(desc, &remote.local_ref())?;
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// A pull through the registry client, for a hub without the chunk protocol and for an index.
async fn pull_plain(
    store_root: &Path,
    reference: &str,
    opts: &ClientOpts,
    mut report: TransferReport,
    started: std::time::Instant,
) -> anyhow::Result<TransferReport> {
    plain_fallback_ok(opts)?;
    let (store_s, reference_s) = (
        store_root.to_string_lossy().into_owned(),
        reference.to_string(),
    );
    let guard = pull_guard(reference).await?;
    tokio::task::spawn_blocking(move || crate::ffi::pull(&reference_s, &store_s)).await??;
    let stored = OciStore::open(store_root)?.find(reference)?;
    report.notices = match guard.confirm(&stored.digest) {
        Ok(notices) => notices,
        Err(e) => {
            let _ = OciStore::open(store_root)
                .and_then(|s| s.remove_if_digest(reference, &stored.digest));
            return Err(e);
        }
    };
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// Whether `raw` is an image index or manifest list.
fn is_index(raw: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(raw)
        .is_ok_and(|v| v["manifests"].is_array() && v.get("layers").is_none())
}

/// The plain OCI path takes no options: it uses the registry credentials already configured.
fn plain_fallback_ok(opts: &ClientOpts) -> anyhow::Result<()> {
    anyhow::ensure!(
        opts.token.is_none(),
        "the plain OCI path ignores --token and uses the configured registry credentials"
    );
    Ok(())
}

/// The `[verify]` policy, checked before any blob moves.
async fn pull_guard(reference: &str) -> anyhow::Result<crate::verify::PullGuard> {
    let reference = reference.to_string();
    tokio::task::spawn_blocking(move || crate::verify::PullGuard::check(&reference)).await?
}

static PULL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Local chunks, from the blobs of the other tags of the same repository
/// already in the local store, as `id -> (blob path, offset)`.
fn local_chunk_index(
    store: &OciStore,
    remote: &Remote,
    caps: &Caps,
) -> anyhow::Result<HashMap<ChunkId, (PathBuf, u64)>> {
    let mut index = HashMap::new();
    let prefix = format!("{}/{}", remote.authority, remote.repo);
    let mut seen = std::collections::HashSet::new();
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(8));
    for item in store.list()? {
        if crate::storage::oci::repo_name(&item.reference) != prefix {
            continue;
        }
        let Ok(m) = store.read_manifest(&item.digest) else {
            continue;
        };
        for layer in layers_of(&m) {
            if !seen.insert(layer.digest.clone()) {
                continue;
            }
            let path = blob_path(store.root(), &layer.digest)?;
            if !path.is_file() {
                continue;
            }
            let (_, _, chunks) = chunk(&path, caps, threads)?;
            for c in chunks {
                index.entry(c.id).or_insert((path.clone(), c.offset));
            }
        }
    }
    Ok(index)
}

/// Writes the blob to `tmp` piece by piece in order, hashing as it goes, and
/// checks the digest. Returns the bytes read from the hub.
async fn assemble(
    api: &Api,
    digest: &str,
    pieces: Vec<Piece>,
    tmp: &Path,
    size: u64,
    concurrency: usize,
) -> anyhow::Result<u64> {
    const PART: u64 = 8 << 20;
    enum Job {
        Local(PathBuf, u64, u64),
        Remote(u64, u64),
    }
    let mut jobs = Vec::new();
    for p in pieces {
        match p {
            Piece::Local { src, src_off, len } => {
                let mut done = 0;
                while done < len {
                    let n = (len - done).min(PART);
                    jobs.push(Job::Local(src.clone(), src_off + done, n));
                    done += n;
                }
            }
            Piece::Remote { off, len } => {
                let mut done = 0;
                while done < len {
                    let n = (len - done).min(PART);
                    jobs.push(Job::Remote(off + done, n));
                    done += n;
                }
            }
        }
    }
    let fetched = Arc::new(AtomicU64::new(0));
    let mut stream = futures::stream::iter(jobs)
        .map(|job| {
            let fetched = fetched.clone();
            async move {
                match job {
                    Job::Local(src, off, len) => {
                        tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
                            let f = File::open(&src)?;
                            let mut buf = vec![0u8; len as usize];
                            if chunker::read_full_at(&f, &mut buf, off)? != buf.len() {
                                bail!("{} is shorter than its recipe says", src.display());
                            }
                            Ok(buf)
                        })
                        .await?
                    }
                    Job::Remote(off, len) => {
                        let res = api
                            .ok(
                                api.req(
                                    reqwest::Method::GET,
                                    &format!("/v2/{}/blobs/{digest}", api.repo),
                                )
                                .header("range", format!("bytes={}-{}", off, off + len - 1)),
                                "read a blob range",
                            )
                            .await?;
                        if res.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                            bail!("the hub ignored a Range request ({})", res.status());
                        }
                        let b = res.bytes().await?;
                        if b.len() as u64 != len {
                            bail!("the hub sent {} bytes for a {len} byte range", b.len());
                        }
                        fetched.fetch_add(len, Ordering::Relaxed);
                        Ok(b.to_vec())
                    }
                }
            }
        })
        .buffered(concurrency.max(2));
    let mut out = File::create(tmp)?;
    let mut hasher = Sha256::new();
    let mut written = 0u64;
    while let Some(part) = stream.try_next().await? {
        hasher.update(&part);
        tokio::task::block_in_place(|| out.write_all(&part))?;
        written += part.len() as u64;
    }
    if written != size {
        bail!("assembled {written} bytes for a blob of {size}");
    }
    out.sync_data()?;
    let actual = format!("sha256:{}", hex::encode(hasher.finalize()));
    if actual != digest {
        bail!("the assembled blob hashes to {actual}, not {digest}");
    }
    Ok(fetched.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ValidRemote {
        input: &'static str,
        authority: &'static str,
        repo: &'static str,
        reference: &'static str,
        base: &'static str,
    }

    const VALID_REMOTES: &[ValidRemote] = &[
        ValidRemote {
            input: "[::1]:5000/owner/model:v1",
            authority: "[::1]:5000",
            repo: "owner/model",
            reference: "v1",
            base: "http://[::1]:5000",
        },
        ValidRemote {
            input: "[::1]/owner/model",
            authority: "[::1]",
            repo: "owner/model",
            reference: "latest",
            base: "http://[::1]",
        },
        ValidRemote {
            input: "localhost:5000/owner/model:v1",
            authority: "localhost:5000",
            repo: "owner/model",
            reference: "v1",
            base: "http://localhost:5000",
        },
        ValidRemote {
            input: "LOCALHOST:5000/owner/model:v1",
            authority: "LOCALHOST:5000",
            repo: "owner/model",
            reference: "v1",
            base: "http://LOCALHOST:5000",
        },
        ValidRemote {
            input: "hub.LOCALHOST:5000/owner/model:v1",
            authority: "hub.LOCALHOST:5000",
            repo: "owner/model",
            reference: "v1",
            base: "https://hub.LOCALHOST:5000",
        },
        ValidRemote {
            input: "127.0.0.1:5000/owner/model:v1",
            authority: "127.0.0.1:5000",
            repo: "owner/model",
            reference: "v1",
            base: "http://127.0.0.1:5000",
        },
        ValidRemote {
            input: "127.0.0.2:5000/owner/model:v1",
            authority: "127.0.0.2:5000",
            repo: "owner/model",
            reference: "v1",
            base: "http://127.0.0.2:5000",
        },
        ValidRemote {
            input: "[2001:db8::1]:5000/owner/model:v1",
            authority: "[2001:db8::1]:5000",
            repo: "owner/model",
            reference: "v1",
            base: "https://[2001:db8::1]:5000",
        },
        ValidRemote {
            input: "[2001:db8::1]:443/owner/model:v1",
            authority: "[2001:db8::1]:443",
            repo: "owner/model",
            reference: "v1",
            base: "https://[2001:db8::1]:443",
        },
        ValidRemote {
            input: "[2001:db8::1]/owner/model",
            authority: "[2001:db8::1]",
            repo: "owner/model",
            reference: "latest",
            base: "https://[2001:db8::1]",
        },
        ValidRemote {
            input: ".localhost:5000/owner/model:v1",
            authority: ".localhost:5000",
            repo: "owner/model",
            reference: "v1",
            base: "https://.localhost:5000",
        },
        ValidRemote {
            input: "ghcr.io/owner/model",
            authority: "ghcr.io",
            repo: "owner/model",
            reference: "latest",
            base: "https://ghcr.io",
        },
        ValidRemote {
            input: "ghcr.io:443/owner/model:v1",
            authority: "ghcr.io:443",
            repo: "owner/model",
            reference: "v1",
            base: "https://ghcr.io:443",
        },
        ValidRemote {
            input: "ghcr.io/owner/model:v1@sha256:abc",
            authority: "ghcr.io",
            repo: "owner/model",
            reference: "sha256:abc",
            base: "https://ghcr.io",
        },
        ValidRemote {
            input: "127.0.0.1:5000/owner/model@sha256:abc",
            authority: "127.0.0.1:5000",
            repo: "owner/model",
            reference: "sha256:abc",
            base: "http://127.0.0.1:5000",
        },
    ];

    #[test]
    fn remote_parse_and_base_handle_ipv6_loopback_and_case() {
        let opts = ClientOpts::default();
        for case in VALID_REMOTES {
            let r = Remote::parse(case.input).unwrap();
            assert_eq!(
                (
                    r.authority.as_str(),
                    r.repo.as_str(),
                    r.reference.as_str(),
                    r.base(&opts).as_str()
                ),
                (case.authority, case.repo, case.reference, case.base),
                "{}",
                case.input
            );
        }
        let plain_opts = ClientOpts {
            plain_http: true,
            ..Default::default()
        };
        assert_eq!(
            Remote::parse("hub.LOCALHOST:5000/owner/model:v1")
                .unwrap()
                .base(&plain_opts),
            "http://hub.LOCALHOST:5000"
        );
        assert_eq!(
            Remote {
                authority: r"registry.example\.LOCALHOST".into(),
                repo: "owner/model".into(),
                reference: "v1".into(),
            }
            .base(&opts),
            r"https://registry.example\.LOCALHOST"
        );
        for bad_authority in [
            "",
            r"registry.example\.LOCALHOST",
            r"registry.example\.LOCALHOST:5000",
            r"registry.example\",
            r"example.com\path",
            "example.com/path",
            "[::1]:5000@registry.example",
            "localhost:5000@registry.example",
            "127.0.0.1:5000@registry.example",
            "@localhost",
            ":pass@localhost",
            "user@example.com",
            "user:pass@example.com",
            "[::1]example.com",
            "[::1]:",
            "[::1]:abc",
            "[::1]:0",
            "[::1]:65536",
            "[::1]:5000:6000",
            "localhost:",
            "localhost:abc",
            "localhost:0",
            "localhost:65536",
            "localhost:5000:6000",
            "example.com:",
            "example.com:0",
            "localhost?x=1",
            "example.com?q=1",
            "localhost#frag",
            "example.com#frag",
            "local\thost",
            "example.com\r\n",
            "localhost%2fexample.com",
            "example.com%2fpath",
            "user%40example.com",
            "example.com%3fq=1",
            "example.com%23frag",
            "user\u{ff20}example.com",
            "example.com\u{ff0f}path",
            "example.com\u{ff1f}q=1",
            "example.com\u{ff03}frag",
            "[::1",
            "[not-ipv6]:5000",
            "[]:5000",
            ":5000",
        ] {
            assert!(
                parse_authority(bad_authority).is_none(),
                "invalid authority {bad_authority:?} must be rejected by parse_authority"
            );
            assert!(
                !is_loopback_authority(bad_authority),
                "invalid authority {bad_authority:?} must not match loopback"
            );
            if !bad_authority.contains('/') {
                assert!(
                    Remote::parse(&format!("{bad_authority}/owner/model:v1")).is_err(),
                    "invalid authority {bad_authority:?} must be rejected by Remote::parse"
                );
            }
        }
        for bad in [
            "",
            "localhost:5000/",
            "localhost:5000/owner/model:",
            "ghcr.io/org/app@",
            "localhost:5000/owner/app@",
            "ghcr.io/org/app:v1@",
            "ghcr.io/org/app:@sha256:abc",
            "localhost:5000/owner/app:@sha256:abc",
            "user@ghcr.io/owner/model:v1",
        ] {
            assert!(Remote::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn parse_authority_invariants_hold_for_valid_authorities() {
        for case in VALID_REMOTES {
            let valid = case.authority;
            let url = parse_authority(valid).unwrap_or_else(|| panic!("expected valid: {valid:?}"));
            assert!(url.username().is_empty(), "{valid:?}");
            assert!(url.password().is_none(), "{valid:?}");
            assert!(url.host_str().is_some(), "{valid:?}");
            assert_ne!(url.port(), Some(0), "{valid:?}");
            assert_eq!(url.path(), "/", "{valid:?}");
            assert!(url.query().is_none(), "{valid:?}");
            assert!(url.fragment().is_none(), "{valid:?}");
        }
    }
}
