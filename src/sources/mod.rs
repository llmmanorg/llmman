//! Model sources that are neither an OCI registry nor the HuggingFace
//! Hub. Ported from the Go shim's `uri_sources.go`, whose deletion also
//! removed the last caller of `hf.go`.
//!
//! Supported references (the scheme table mirrors NVIDIA NIM's
//! "Model-Free NIM"):
//!
//! | Reference | Source | Auth |
//! |---|---|---|
//! | `ms://owner/repo[:revision]` | ModelScope Hub | `MODELSCOPE_API_TOKEN` |
//! | `modelscope://…` | alias for `ms://` | |
//! | `ngc://org[/team]/model[:version]` | NVIDIA NGC | none, `llmman login ngc.nvidia.com` or `NGC_CLI_API_KEY` |
//! | `s3://bucket/prefix` | AWS S3 / S3-compatible | the AWS credential chain |
//! | `gs://bucket/prefix` | Google Cloud Storage | `GOOGLE_ACCESS_TOKEN` / ADC |
//! | `/absolute/path` | a local directory | none |
//! | `magnet:?xt=urn:btih:…`, `torrent://<hash>` | BitTorrent swarm | none |
//! | `https://host/x.torrent`, `/absolute/x.torrent` | BitTorrent metainfo file | none |
//!
//! `hf://` is deliberately absent: [`crate::hf::classify`] routes it to
//! [`crate::hf`] before this module is reached.
//!
//! A magnet link is stored and listed as `torrent://<hash>/<name>`, rewritten
//! by [`crate::shortnames::resolve`] (see [`torrent`]). Peers and trackers see
//! this machine's IP address.
//!
//! Every source writes what the rest of llmman already reads: a CNCF
//! ModelPack manifest in the local OCI layout, one raw blob per file
//! (see [`crate::hf::oci`]). Only [`transfer`] talks to the Go shim, to
//! reuse its registry push.

pub mod gcs;
pub mod local;
pub mod modelscope;
pub mod ngc;
pub mod s3;
pub mod torrent;

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use bytes::Bytes;
use futures::stream::{BoxStream, Stream, StreamExt as _, TryStreamExt as _};

use crate::hf::oci::{self, ModelMeta};
use crate::hf::{client, download, progress};

/// Every scheme this module claims. `modelscope://` is normally already
/// rewritten to `ms://` by [`crate::shortnames::resolve`]; both are
/// accepted so a caller that skipped that step still routes correctly.
const SCHEMES: &[&str] = &["ms://", "modelscope://", "ngc://", "s3://", "gs://"];

/// Whether `reference` names one of this module's sources.
///
/// A leading `/` is a local directory to import. Deliberately not
/// widened to Windows drive-letter directories: the Go dispatcher this
/// replaces only matched `/`, and widening it would newly capture
/// references that used to reach the registry client. Only a Windows
/// drive-letter `.torrent` path is taken, as it is new.
pub fn handles(reference: &str) -> bool {
    reference.starts_with('/')
        || SCHEMES.iter().any(|s| reference.starts_with(s))
        || torrent::is_ref(reference)
        || torrent::is_metainfo_path(reference)
}

/// Pulls `reference` into `layout_dir`. `progress_key` is the exact,
/// original ref the daemon's `/api/pull` handler was given, so
/// [`crate::hf::progress::poll`] can report byte counts against it —
/// pass `""` when nothing is polling (see that module's doc comment).
///
/// With `replaces`, the digest `reference` is stored with, what the source has
/// now is pulled and takes its place. Only a source [`moved`] can ask gets one.
pub async fn pull(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    replaces: Option<&str>,
) -> Result<()> {
    let _guard = progress::DoneGuard(progress_key);
    pull_into(
        reference,
        &Target {
            layout_dir,
            progress_key,
            store_as: None,
            replaces,
        },
    )
    .await
}

/// Whether `reference`'s source has something other than its stored manifest,
/// `stored`. An error says why that cannot be told.
pub async fn moved(reference: &str, layout_dir: &Path, stored: &str) -> Result<bool> {
    match reference.strip_prefix("ngc://") {
        Some(rest) => ngc::moved(rest, layout_dir, stored).await,
        None => anyhow::bail!(
            "llmman cannot tell whether a model from this source changed; \
             to fetch it again, remove it with `llmman rm` first"
        ),
    }
}

/// Transfers `reference` straight to an OCI registry `destination`:
/// pull into a throwaway local layout, then hand it to the Go shim's
/// registry push. Streaming into the push instead would need each
/// file's content digest up front, which no generic file store offers —
/// so this stages through disk, as `transferViaStaging` did.
///
/// `changed` is always true on success, like `crate::hf::transfer`'s
/// podman fallback: `ffi::push` doesn't report whether anything changed.
pub async fn transfer(
    reference: &str,
    destination: &str,
    licenses: &[oci::LicenseFile],
) -> Result<crate::ffi::TransferOutcome> {
    let tmp = std::env::temp_dir().join(format!(
        "llmman-source-transfer-{}-{}",
        std::process::id(),
        unique()
    ));
    // store_as: `llmman_push` resolves what to push by an *exact* ref
    // lookup, so a manifest filed under "s3://bucket/x" would not be
    // found when pushing to "docker.io/me/x:v1".
    let result = pull_into(
        reference,
        &Target {
            layout_dir: &tmp,
            progress_key: "",
            store_as: Some(destination),
            replaces: None,
        },
    )
    .await
    .and_then(|()| oci::add_license_files(&tmp, destination, licenses))
    .and_then(|()| {
        crate::ffi::push(
            tmp.to_str()
                .context("temp layout path is not valid UTF-8")?,
            destination,
        )
    })
    // Read the digest back out of the staging layout rather than
    // re-resolving the destination tag afterwards: this is the manifest
    // that was just pushed, so it is what `--sign-key` must sign.
    .and_then(|()| crate::hf::oci::read_manifest_ref(&tmp, destination))
    .map(|desc| crate::ffi::TransferOutcome::new(true, desc.digest));
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

/// Where one source pull writes, and under what name.
pub(crate) struct Target<'a> {
    pub layout_dir: &'a Path,
    pub progress_key: &'a str,
    /// Overrides the manifest ref the pulled model is recorded under.
    /// Set only by [`transfer`] — see its own doc comment.
    pub store_as: Option<&'a str>,
    /// The digest of the stored version this pull updates: see [`pull`].
    pub replaces: Option<&'a str>,
}

impl Target<'_> {
    /// The reference to record this pull under: the destination for a
    /// transfer, otherwise the source's own canonical form.
    fn store_ref<'a>(&'a self, canonical: &'a str) -> &'a str {
        self.store_as.unwrap_or(canonical)
    }

    /// True once `canonical` is fully present in this layout and passes split
    /// GGUF validation, meaning the caller must skip all network I/O. Always
    /// false for an update, and for a transfer's staging directory, which starts
    /// empty.
    fn report_cached(&self, canonical: &str, label: &str) -> Result<bool> {
        if self.store_as.is_some() || self.replaces.is_some() {
            return Ok(false);
        }
        oci::check_cached(self.layout_dir, canonical, Some(label))
    }
}

async fn pull_into(reference: &str, target: &Target<'_>) -> Result<()> {
    oci::ensure_layout(target.layout_dir)?;
    progress::set_status(target.progress_key, "pulling");

    if let Some(rest) = strip_any_prefix(reference, &["ms://", "modelscope://"]) {
        return modelscope::pull(reference, rest, target).await;
    }
    if let Some(rest) = reference.strip_prefix("ngc://") {
        return ngc::pull(reference, rest, target).await;
    }
    if let Some(rest) = reference.strip_prefix("s3://") {
        return s3::pull(reference, rest, target).await;
    }
    if let Some(rest) = reference.strip_prefix("gs://") {
        return gcs::pull(reference, rest, target).await;
    }
    if torrent::is_ref(reference)
        || (torrent::is_metainfo_path(reference)
            && (!reference.starts_with('/') || Path::new(reference).is_file()))
    {
        return torrent::pull(reference, target).await;
    }
    if reference.starts_with('/') {
        return local::pull(reference, target);
    }
    anyhow::bail!("{reference}: not a source reference this module handles")
}

/// Fails before anything is fetched when files of `sizes` won't fit on
/// the disk `target` writes to. Without content digests up front every file
/// counts, even one already stored.
fn ensure_room(
    reference: &str,
    target: &Target<'_>,
    sizes: impl IntoIterator<Item = i64>,
) -> Result<()> {
    let needed = sizes
        .into_iter()
        .fold(0u64, |total, size| total.saturating_add(size.max(0) as u64));
    crate::fsutil::ensure_room(
        reference,
        target.layout_dir,
        needed,
        crate::fsutil::available_space(target.layout_dir),
    )
}

fn strip_any_prefix<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|p| s.strip_prefix(p))
}

/// Splits a `bucket/prefix` remainder (an `s3://`/`gs://` reference with
/// its scheme already removed) into its two halves.
pub(crate) fn split_bucket_prefix<'a>(
    rest: &'a str,
    reference: &str,
) -> Result<(&'a str, &'a str)> {
    rest.split_once('/').with_context(|| {
        let scheme = reference.split_once("://").map(|(s, _)| s).unwrap_or("");
        format!("invalid {scheme} reference {reference:?}: expected {scheme}://bucket/prefix")
    })
}

/// A listing entry's path within the pull: `key` with the requested
/// `prefix` removed. `None` for the prefix entry itself, and for a key
/// that only shares a *textual* prefix — S3 and GCS both return every
/// key starting with the string, so `models/llama` also matches
/// `models/llama-2/config.json`, which belongs to another model.
pub(crate) fn relative_to_prefix<'a>(key: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = key.strip_prefix(prefix)?;
    if !(rest.starts_with('/') || prefix.ends_with('/') || prefix.is_empty()) {
        return None;
    }
    let rel = rest.trim_start_matches('/');
    (!rel.is_empty()).then_some(rel)
}

// ---------------------------------------------------------------------------
// Media-type classification (CNCF ModelPack)
// ---------------------------------------------------------------------------

/// True for a file that must travel with a model, by its name: a licence, a
/// notice or a use policy, in any case, without extension or as `.txt`/`.md`.
pub(crate) fn is_license_file(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    let stem = base
        .strip_suffix(".txt")
        .or_else(|| base.strip_suffix(".md"))
        .unwrap_or(&base);
    matches!(
        stem,
        "license" | "licence" | "notice" | "use_policy" | "usage_policy"
    )
}

/// Maps a file extension to the CNCF model layer media type to store it
/// under. The raw (non-tar) variants, since each file becomes its own
/// uncompressed blob.
///
/// Used across HuggingFace non-GGUF pulls and generic file stores, so it
/// covers both HuggingFace weights/configs and arbitrary store artifacts like
/// TensorRT/ONNX engines and inference code.
pub fn classify_file(name: &str) -> &'static str {
    let lower = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    let ext = lower.rsplit_once('.').map(|(_, e)| e).unwrap_or("");

    match ext {
        // "xml": OpenVINO IR network topology paired with its ".bin" weights.
        "safetensors" | "bin" | "pt" | "pth" | "gguf" | "ggml" | "gguf_v2" | "ot" | "engine"
        | "trt" | "onnx" | "xml" => oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
        // "jinja": a standalone chat_template.jinja file.
        "json" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "model" | "tiktoken"
        | "vocab" | "merges" | "spm" | "jinja" => oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW,
        // Keep `.txt` configs (vocab, merges, prompts, labels, etc.) as
        // weight-config so serving extracts them; only README and licence
        // `.txt` files are docs.
        "txt"
            if !lower.starts_with("readme")
                && !lower.starts_with("licen")
                && !is_license_file(&lower) =>
        {
            oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW
        }
        "py" | "sh" | "js" | "ts" => oci::MEDIA_TYPE_MODEL_CODE_RAW,
        _ => oci::MEDIA_TYPE_MODEL_DOC_RAW,
    }
}

/// True if `rel_path` is safe to record in a layer's
/// `org.cncf.model.filepath` and later join onto a cache directory.
///
/// A listing comes from the remote, so it decides these strings:
/// `modelpack::extract_safetensors_dir` joins them straight onto the
/// cache dir, and `../../id_rsa` would escape it and overwrite whatever
/// it landed on. Absolute paths, any `..`, drive letters and backslashes
/// (a `\` is a legal filename byte on POSIX but a separator on Windows,
/// so a layout written on one is unsafe to extract on the other) are all
/// rejected outright rather than sanitized — silently renaming a file
/// would be its own surprise.
pub fn is_safe_relative_path(rel_path: &str) -> bool {
    !rel_path.is_empty()
        && !rel_path.starts_with('/')
        && !rel_path.contains('\\')
        && !rel_path.contains(':')
        && rel_path
            .split('/')
            .all(|c| !matches!(c, ".." | ".") && !c.is_empty())
}

/// True for a file worth packing out of a generic file store: anything
/// [`classify_file`] has a real media type for, plus the docs a model
/// directory conventionally carries. Dotfiles never are.
///
/// Derived from `classify_file` so the two can't drift. `crate::hf`'s
/// filter is narrower (safetensors only — it selects GGUF in a separate
/// pass), which here would make a `.gguf`-only bucket pull nothing.
pub(crate) fn should_pack(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    is_safe_relative_path(path)
        && !base.starts_with('.')
        && (classify_file(path) != oci::MEDIA_TYPE_MODEL_DOC_RAW
            || base.starts_with("readme")
            || base.starts_with("licen")
            || is_license_file(&base)
            || base.ends_with(".txt")
            || base.ends_with(".md"))
}

/// Filters `paths` down to the ones [`should_pack`] accepts while dropping any
/// `.xml` file that lacks a sibling `.bin` in the same directory so stray `.xml`
/// files are neither downloaded nor stored as weight layers.
pub(crate) fn packable_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> std::collections::HashSet<&'a str> {
    crate::modelpack::keep_paired_xml_paths(paths.into_iter().filter(|p| should_pack(p)))
}

// ---------------------------------------------------------------------------
// Generic CNCF ModelPack packager
// ---------------------------------------------------------------------------

/// One file staged on local disk, ready to become a ModelPack layer.
pub(crate) struct PackFile {
    /// Where the bytes are right now.
    pub(crate) local_path: PathBuf,
    /// The path recorded in the layer's `org.cncf.model.filepath`
    /// annotation, and what its media type is classified from.
    pub(crate) relative_path: String,
    /// True for a file this process staged and therefore owns: moved
    /// into the blob store rather than copied, and removed either way.
    /// False for a user's own file, which must be left as it was.
    pub(crate) owned: bool,
    /// Digest and size of a file the blob store already holds; nothing was fetched.
    pub(crate) stored: Option<(String, i64)>,
    /// sha256 (lowercase hex) computed while the file arrived, so storing skips a re-read.
    pub(crate) hashed: Option<String>,
}

impl PackFile {
    /// A file already in the blob store as `sha256:<hex>`.
    pub(crate) fn already_stored(relative_path: &str, hex: &str, size: i64) -> Self {
        Self {
            local_path: PathBuf::new(),
            relative_path: relative_path.to_string(),
            owned: false,
            stored: Some((format!("sha256:{hex}"), size)),
            hashed: None,
        }
    }
}

impl Drop for PackFile {
    fn drop(&mut self) {
        // A no-op once moved into the blob store; on every early return
        // it is what keeps a failed pull from littering blobs/tmp.
        if self.owned {
            let _ = std::fs::remove_file(&self.local_path);
        }
    }
}

/// A source's response to a read from some offset: where its body begins, and the body.
pub(crate) struct Body {
    start: u64,
    end: Option<u64>,
    total: Option<u64>,
    stream: BoxStream<'static, std::io::Result<Bytes>>,
}

impl Body {
    pub(crate) fn new<E>(
        start: u64,
        stream: impl Stream<Item = std::result::Result<Bytes, E>> + Send + 'static,
    ) -> Self
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        Self {
            start,
            end: None,
            total: None,
            stream: stream
                .map(|chunk| chunk.map_err(std::io::Error::other))
                .boxed(),
        }
    }

    /// The offset just past the last byte this response promises.
    pub(crate) fn with_end(mut self, end: Option<u64>) -> Self {
        self.end = end;
        self
    }

    pub(crate) fn with_total(mut self, total: Option<u64>) -> Self {
        self.total = total;
        self
    }
}

/// Why one attempt at a file ended: the disk (not worth retrying) or the
/// source (worth retrying unless it said no for good).
enum Failure {
    Local(anyhow::Error),
    Remote(anyhow::Error),
}

/// The file's length: the listed one until a response reports its own.
#[derive(Default)]
struct Expected {
    size: Option<u64>,
    reported: bool,
}

/// Bytes this file has added to its pull's progress, so a response can correct them.
struct Counted<'a> {
    key: &'a str,
    total: i64,
    completed: i64,
}

impl Counted<'_> {
    fn set_total(&mut self, total: u64) {
        let total = total as i64;
        progress::add_total(self.key, total - self.total);
        self.total = total;
    }

    fn set_completed(&mut self, completed: u64) {
        let completed = completed as i64;
        progress::add_completed(self.key, completed - self.completed);
        self.completed = completed;
    }
}

/// Streams one file into the layout's temp area, reporting progress as bytes arrive.
/// `tmp_prefix` namespaces the staging file per source; `kind` labels errors.
///
/// `open(offset)` requests the file from `offset`. A broken or idle body is retried from where
/// it stopped (from 0 if the source cannot resume), with the HuggingFace backoff and give-up rules.
pub(crate) async fn download_to_pack_file<F, Fut>(
    target: &Target<'_>,
    tmp_prefix: &str,
    kind: &str,
    rel_path: &str,
    size: i64,
    mut open: F,
) -> Result<PackFile>
where
    F: FnMut(u64) -> Fut,
    Fut: std::future::Future<Output = Result<Body>>,
{
    let base = rel_path.rsplit('/').next().unwrap_or(rel_path);
    eprintln!("Pulling  {base}");
    // The length of the response that supplies the file wins; a listed 0
    // is a size the source did not give.
    let mut expected = Expected {
        size: u64::try_from(size).ok().filter(|n| *n > 0),
        reported: false,
    };
    let mut counted = Counted {
        key: target.progress_key,
        total: 0,
        completed: 0,
    };
    counted.set_total(expected.size.unwrap_or(0));

    let tmp_dir = target.layout_dir.join("blobs").join("tmp");
    std::fs::create_dir_all(&tmp_dir)?;
    let tmp_path = tmp_dir.join(format!(
        "{tmp_prefix}-{}-{}-{}.part",
        std::process::id(),
        unique(),
        sanitize(rel_path)
    ));
    // Created before any write so Drop removes the partial file on every return path.
    let pack = PackFile {
        local_path: tmp_path.clone(),
        relative_path: rel_path.to_string(),
        owned: true,
        stored: None,
        hashed: None,
    };

    let mut file = std::fs::File::create(&tmp_path)
        .with_context(|| format!("{kind}: create staging file for {rel_path}"))?;
    let label = format!("{kind} download {rel_path}");
    let mut have = 0u64;
    let mut next_delay = None;
    for attempt in 1..=client::MAX_ATTEMPTS {
        if let Some(delay) = next_delay.take() {
            eprintln!(
                "\n[llmman] retrying {label} (attempt {attempt}/{}, wait {delay:?})",
                client::MAX_ATTEMPTS
            );
            tokio::time::sleep(delay).await;
        }
        let body = open(have).await;
        let attempted = stream_attempt(body, &mut file, &mut have, &mut expected, &mut counted)
            .await
            .and_then(|()| match expected.size {
                Some(want) if want != have => Err(Failure::Remote(anyhow::anyhow!(
                    "received {have} of {want} bytes"
                ))),
                _ => Ok(()),
            });
        match attempted {
            Ok(()) => {
                counted.set_total(have);
                file.flush()
                    .with_context(|| format!("{kind} write {rel_path}"))?;
                drop(file);
                eprintln!("Pulled   {base}");
                return Ok(pack);
            }
            Err(Failure::Local(e)) => {
                return Err(e).with_context(|| format!("{kind} write {rel_path}"));
            }
            Err(Failure::Remote(e)) => {
                let e = e.context(label.clone());
                eprintln!("[llmman] {e:#}");
                match download::should_retry(&e, attempt) {
                    Some(delay) if attempt < client::MAX_ATTEMPTS => next_delay = Some(delay),
                    _ => {
                        return Err(e)
                            .with_context(|| format!("{label} failed after {attempt} attempt(s)"));
                    }
                }
            }
        }
    }
    unreachable!("the last attempt returns")
}

/// Reads one file over several ranged connections, hashing it as it arrives.
/// `None` means use [`download_to_pack_file`]: small file, ranges off or unserved, no listed
/// sha256, or the result did not match it (the file changed between the ranges).
pub(crate) async fn download_ranged_to_pack_file(
    target: &Target<'_>,
    tmp_prefix: &str,
    kind: &str,
    rel_path: &str,
    size: i64,
    sha256: Option<&str>,
    request: impl Fn() -> reqwest::RequestBuilder + Sync,
) -> Option<PackFile> {
    use crate::hf::ranged::{self, Outcome};

    let want = sha256?.to_ascii_lowercase();
    let size = u64::try_from(size).ok()?;
    let segments = ranged::segments_for(size, ranged::range_streams());
    if segments < 2 || !oci::is_sha256_hex(&want) {
        return None;
    }
    let base = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let label = format!("{kind} download {rel_path}");
    let tmp_dir = target.layout_dir.join("blobs").join("tmp");
    std::fs::create_dir_all(&tmp_dir).ok()?;
    let tmp_path = tmp_dir.join(format!(
        "{tmp_prefix}-{}-{}-{}.part",
        std::process::id(),
        unique(),
        sanitize(rel_path)
    ));
    // Created before any write so Drop removes the partial file on every return path.
    let pack = PackFile {
        local_path: tmp_path.clone(),
        relative_path: rel_path.to_string(),
        owned: true,
        stored: None,
        hashed: None,
    };
    eprintln!("Pulling  {base}");
    progress::add_total(target.progress_key, size as i64);
    let outcome = ranged::download(request, &tmp_path, size, segments, &label, |n| {
        progress::add_completed(target.progress_key, n)
    })
    .await;
    match outcome {
        Ok(Outcome::Done(hex)) if hex == want => {
            eprintln!("Pulled   {base}");
            let mut pack = pack;
            pack.hashed = Some(hex);
            Some(pack)
        }
        other => {
            match other {
                Ok(Outcome::Done(_)) => {
                    eprintln!(
                        "[llmman] {label}: the ranges did not add up to the listed sha256; reading the file in one piece"
                    );
                    progress::add_completed(target.progress_key, -(size as i64));
                }
                Ok(Outcome::Unsupported) => {}
                Err(e) => eprintln!("[llmman] {e:#}; reading the file in one piece"),
            }
            progress::add_total(target.progress_key, -(size as i64));
            None
        }
    }
}

/// One attempt: copies `body` into `file`, keeping `have` and `counted` current per chunk.
/// `expected` is updated even if the attempt fails, so a resume without a total is still checked.
/// A response that replaces the partial file drops the listed length.
async fn stream_attempt(
    body: Result<Body>,
    file: &mut std::fs::File,
    have: &mut u64,
    expected: &mut Expected,
    counted: &mut Counted<'_>,
) -> std::result::Result<(), Failure> {
    let body = body.map_err(Failure::Remote)?;
    if body.start != *have {
        rewind(file, body.start, have, expected, counted)?;
    }
    if body.total.is_some() {
        *expected = Expected {
            size: body.total,
            reported: true,
        };
    }
    if let Some(total) = expected.size {
        counted.set_total(total);
    }
    if body.start > 0 && !expected.reported {
        // Nothing says where the file ends, and a listing can be stale:
        // the tail proves nothing, so the file is fetched again whole.
        rewind(file, 0, have, expected, counted)?;
        return Err(Failure::Remote(anyhow::anyhow!(
            "partial content of unknown total"
        )));
    }
    let mut disk_error = None;
    let copied = client::copy_with_idle_timeout(body.stream, |chunk| {
        if let Err(e) = file.write_all(chunk) {
            disk_error = Some(e);
            return Err(std::io::Error::other("write failed"));
        }
        *have += chunk.len() as u64;
        counted.set_completed(*have);
        Ok(())
    })
    .await;
    if let Some(e) = disk_error {
        return Err(Failure::Local(e.into()));
    }
    copied.map_err(Failure::Remote)?;
    match body.end {
        Some(end) if end != *have => Err(Failure::Remote(anyhow::anyhow!(
            "received {have} bytes, the range ends at {end}"
        ))),
        _ => Ok(()),
    }
}

/// Cuts `file` back to `to` bytes and forgets the length learned so far.
fn rewind(
    file: &mut std::fs::File,
    to: u64,
    have: &mut u64,
    expected: &mut Expected,
    counted: &mut Counted<'_>,
) -> std::result::Result<(), Failure> {
    use std::io::{Seek, SeekFrom};

    file.set_len(to)
        .and_then(|()| file.seek(SeekFrom::Start(to)).map(drop))
        .map_err(|e| Failure::Local(e.into()))?;
    *have = to;
    *expected = Expected::default();
    counted.set_completed(to);
    Ok(())
}

/// A file read with `GET`s; a broken download resumes with `Range` and `If-Range`.
///
/// Resuming needs a strong `ETag` from the first answer (`Last-Modified` is too coarse). If the
/// file changed, the source sends the whole new file, which replaces the partial one. Without
/// an `ETag` the file starts over.
pub(crate) struct HttpDownload<'a> {
    label: String,
    request: Box<dyn Fn() -> reqwest::RequestBuilder + Send + Sync + 'a>,
    validator: std::sync::Mutex<Option<String>>,
}

impl<'a> HttpDownload<'a> {
    pub(crate) fn new(
        label: impl Into<String>,
        request: impl Fn() -> reqwest::RequestBuilder + Send + Sync + 'a,
    ) -> Self {
        Self {
            label: label.into(),
            request: Box::new(request),
            validator: std::sync::Mutex::new(None),
        }
    }

    pub(crate) async fn open(&self, offset: u64) -> Result<Body> {
        let validator = self.validator.lock().unwrap().clone();
        let range = validator.filter(|_| offset > 0).map(|v| (offset, v));
        let resp = self.send(range.as_ref()).await?;
        let resp = if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            self.send(None).await?
        } else {
            resp
        };
        let status = resp.status();
        if !status.is_success() {
            return Err(client::HttpStatusError::answered(self.label.clone(), &resp).into());
        }
        let (start, end, total) = if status == reqwest::StatusCode::PARTIAL_CONTENT {
            let content_range = resp
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(crate::hf::ranged::parse_content_range);
            match (&range, content_range) {
                (Some((offset, _)), Some((from, to, total)))
                    if from == *offset && to >= from && total.is_none_or(|t| to < t) =>
                {
                    (from, Some(to + 1), total)
                }
                _ => anyhow::bail!("{}: unexpected partial content", self.label),
            }
        } else {
            (0, None, resp.content_length())
        };
        if start == 0 {
            *self.validator.lock().unwrap() = validator_of(resp.headers());
        }
        Ok(Body::new(start, resp.bytes_stream())
            .with_end(end)
            .with_total(total))
    }

    async fn send(&self, range: Option<&(u64, String)>) -> Result<reqwest::Response> {
        // Never compressed: a Range counts bytes of the file itself.
        let mut req = (self.request)().header(reqwest::header::ACCEPT_ENCODING, "identity");
        if let Some((offset, validator)) = range {
            req = req
                .header(reqwest::header::RANGE, format!("bytes={offset}-"))
                .header(reqwest::header::IF_RANGE, validator);
        }
        req.send().await.with_context(|| self.label.clone())
    }
}

/// A strong `ETag` for `If-Range`; none for an encoded body, whose bytes a `Range` does not count.
fn validator_of(headers: &reqwest::header::HeaderMap) -> Option<String> {
    if headers
        .get(reqwest::header::CONTENT_ENCODING)
        .is_some_and(|v| v != "identity")
    {
        return None;
    }
    headers
        .get(reqwest::header::ETAG)
        .and_then(|v| v.to_str().ok())
        .filter(|etag| !etag.starts_with("W/"))
        .map(str::to_string)
}

/// A file as a source lists it.
pub(crate) struct Listed {
    pub(crate) path: String,
    pub(crate) size: i64,
    /// Lowercase hex, if the source gives one.
    pub(crate) sha256: Option<String>,
}

impl Listed {
    /// A `sha256` that is not one is dropped.
    pub(crate) fn new(path: String, size: i64, sha256: Option<&str>) -> Self {
        Self {
            path,
            size,
            sha256: sha256
                .map(str::to_ascii_lowercase)
                .filter(|hex| oci::is_sha256_hex(hex)),
        }
    }

    /// The sha256 under which the blob store already holds this file.
    fn stored(&self, target: &Target<'_>) -> Option<&str> {
        self.sha256
            .as_deref()
            .filter(|hex| oci::touch_stored_blob(target.layout_dir, hex, self.size))
    }
}

/// Keeps the files worth packing (see [`packable_paths`]).
pub(crate) fn packable(files: Vec<Listed>) -> Vec<Listed> {
    let keep: Vec<bool> = {
        let paths = packable_paths(files.iter().map(|f| f.path.as_str()));
        files
            .iter()
            .map(|f| paths.contains(f.path.as_str()))
            .collect()
    };
    let mut keep = keep.into_iter();
    files
        .into_iter()
        .filter(|_| keep.next().unwrap_or(false))
        .collect()
}

/// Fetches `files`, in their order, `request` making the `GET` of one. A file whose
/// listed sha256 is stored is not fetched; every other one is checked against it and
/// stored at once, so that a pull that broke off goes on from there.
pub(crate) async fn fetch_listed(
    reference: &str,
    target: &Target<'_>,
    tmp_prefix: &str,
    kind: &str,
    files: &[Listed],
    request: impl Fn(&Listed) -> reqwest::RequestBuilder + Send + Sync,
) -> Result<Vec<PackFile>> {
    let missing = files.iter().filter(|f| f.stored(target).is_none());
    ensure_room(reference, target, missing.map(|f| f.size))?;
    let request = &request;
    // Bounded by LLMMAN_MAX_TRANSFER_STREAMS.
    download_all(files, |f| fetch_one(target, tmp_prefix, kind, f, request)).await
}

async fn fetch_one(
    target: &Target<'_>,
    tmp_prefix: &str,
    kind: &str,
    file: &Listed,
    request: &(impl Fn(&Listed) -> reqwest::RequestBuilder + Send + Sync),
) -> Result<PackFile> {
    let (path, size) = (file.path.as_str(), file.size);
    if let Some(hex) = file.stored(target) {
        eprintln!("Cached   {}", path.rsplit('/').next().unwrap_or(path));
        progress::add_total(target.progress_key, size);
        progress::add_completed(target.progress_key, size);
        progress::add_skipped(target.progress_key, size);
        return Ok(PackFile::already_stored(path, hex, size));
    }
    let request = || request(file);
    let sha256 = file.sha256.as_deref();
    // A large file with a listed sha256 is read over several connections.
    let ranged =
        download_ranged_to_pack_file(target, tmp_prefix, kind, path, size, sha256, request).await;
    let mut pack = match ranged {
        Some(pack) => pack,
        None => {
            let download = HttpDownload::new(format!("{kind} download {path}"), request);
            let open = |offset| download.open(offset);
            download_to_pack_file(target, tmp_prefix, kind, path, size, open).await?
        }
    };
    let Some(want) = sha256 else {
        return Ok(pack);
    };
    if pack.hashed.is_none() {
        let staged = pack.local_path.clone();
        let got = tokio::task::spawn_blocking(move || crate::fsutil::sha256_of_file(&staged));
        pack.hashed = Some(got.await??);
    }
    let got = pack.hashed.as_deref().unwrap_or_default();
    anyhow::ensure!(
        got == want,
        "{kind} download {path}: its sha256 is {got}, but {kind} lists {want}; pull it again"
    );
    let stored = oci::adopt_hashed_file(
        target.layout_dir,
        classify_file(path),
        &pack.local_path,
        want,
    )
    .with_context(|| format!("store {path}"))?;
    Ok(PackFile::already_stored(path, want, stored.size))
}

/// Runs `fetch` for every item, at most [`crate::hf::max_transfer_streams`] at a time, and
/// returns the staged files in the order of `items`. The first failure drops the rest.
pub(crate) async fn download_all<I, F, Fut>(items: I, fetch: F) -> Result<Vec<PackFile>>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = Result<PackFile>>,
{
    download_all_bounded(crate::hf::max_transfer_streams(), items, fetch).await
}

async fn download_all_bounded<I, F, Fut>(limit: usize, items: I, fetch: F) -> Result<Vec<PackFile>>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = Result<PackFile>>,
{
    let mut fetch = fetch;
    let mut staged: Vec<(usize, PackFile)> = futures::stream::iter(items.into_iter().enumerate())
        .map(|(i, item)| {
            let file = fetch(item);
            async move { file.await.map(|file| (i, file)) }
        })
        .buffer_unordered(limit.max(1))
        .try_collect()
        .await?;
    staged.sort_by_key(|(i, _)| *i);
    Ok(staged.into_iter().map(|(_, file)| file).collect())
}

/// Writes every file as a raw blob and records a CNCF ModelPack
/// manifest referencing them all. `no_files_err` is returned verbatim
/// when `files` is empty; each source phrases that differently.
pub(crate) fn pack_as_model_pack(
    target: &Target<'_>,
    canonical_ref: &str,
    model_repo: &str,
    files: Vec<PackFile>,
    no_files_err: String,
) -> Result<()> {
    pack_revision(target, canonical_ref, model_repo, "", files, no_files_err)
}

/// [`pack_as_model_pack`] recording `revision`, the source's name for what was pulled.
pub(crate) fn pack_revision(
    target: &Target<'_>,
    canonical_ref: &str,
    model_repo: &str,
    revision: &str,
    files: Vec<PackFile>,
    no_files_err: String,
) -> Result<()> {
    if files.is_empty() {
        anyhow::bail!(no_files_err);
    }

    let mut layers = Vec::with_capacity(files.len());
    for f in &files {
        let mut desc = match &f.stored {
            Some((digest, size)) => {
                // No manifest names it yet, so a sweep during a long pull can
                // have deleted it.
                let hex = digest.trim_start_matches("sha256:");
                anyhow::ensure!(
                    oci::touch_stored_blob(target.layout_dir, hex, *size),
                    "{} was removed from the store during the pull; pull it again",
                    f.relative_path
                );
                oci::Descriptor {
                    media_type: classify_file(&f.relative_path).to_string(),
                    digest: digest.clone(),
                    size: *size,
                    ..Default::default()
                }
            }
            None => match (&f.hashed, f.owned) {
                (Some(hex), true) => oci::adopt_hashed_file(
                    target.layout_dir,
                    classify_file(&f.relative_path),
                    &f.local_path,
                    hex,
                )
                .with_context(|| format!("store {}", f.relative_path))?,
                _ => oci::write_blob_from_file(
                    target.layout_dir,
                    classify_file(&f.relative_path),
                    &f.local_path,
                    f.owned,
                )
                .with_context(|| format!("store {}", f.relative_path))?,
            },
        };
        desc.annotations = Some(std::collections::BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            f.relative_path.clone(),
        )]));
        layers.push(desc);
    }

    // No HuggingFace-style model card to read a license off, so the
    // format label is all that is known — and only when the weights
    // agree on one, or a GGUF bucket would advertise itself as
    // safetensors.
    let meta = ModelMeta {
        format: weight_format(&files).unwrap_or_default().to_string(),
        ..Default::default()
    };
    let manifest_desc =
        oci::build_cncf_manifest(target.layout_dir, &meta, model_repo, "", revision, layers)?;
    let store_ref = target.store_ref(canonical_ref);
    match target.replaces {
        Some(replaces) => crate::storage::OciStore::open(target.layout_dir)?.tag_update(
            manifest_desc.try_into()?,
            store_ref,
            replaces,
        ),
        None => oci::write_manifest_ref(target.layout_dir, store_ref, manifest_desc),
    }
}

/// The CNCF `config.format` for a packed set of files, or `None` when no
/// weight file names one. Delegates to [`crate::modelpack::weight_format`] so
/// all packing and build paths share one precedence rule.
fn weight_format(files: &[PackFile]) -> Option<&'static str> {
    crate::modelpack::weight_format(files.iter().map(|f| f.relative_path.as_str()))
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// A process-wide counter, so two concurrent pulls that happen to share
/// a filename never collide on a staging path.
fn unique() -> u64 {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_matches_every_documented_scheme_and_local_paths() {
        for r in [
            "ms://owner/repo",
            "modelscope://owner/repo",
            "ngc://org/team/model",
            "s3://bucket/prefix",
            "gs://bucket/prefix",
            "/abs/path/to/model",
        ] {
            assert!(handles(r), "{r} should be handled by crate::sources");
        }
    }

    #[test]
    fn handles_leaves_hf_and_registry_references_alone() {
        for r in [
            "hf://owner/repo",
            "huggingface://owner/repo",
            "hf.co/owner/repo",
            "docker.io/library/alpine:latest",
            "registry.example.com:5000/owner/repo:v1",
        ] {
            assert!(!handles(r), "{r} must not be claimed by crate::sources");
        }
    }

    #[test]
    fn classify_file_maps_weights_config_code_and_docs() {
        assert_eq!(
            classify_file("model-00001-of-00002.safetensors"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );
        assert_eq!(
            classify_file("model.onnx"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );
        assert_eq!(
            classify_file("openvino_model.xml"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );
        let pack = |rel: &str| PackFile {
            local_path: PathBuf::from(rel),
            relative_path: rel.to_string(),
            owned: false,
            stored: None,
            hashed: None,
        };
        assert_eq!(
            weight_format(&[pack("openvino_model.xml"), pack("openvino_model.bin")]),
            Some("openvino")
        );
        assert_eq!(weight_format(&[pack("pytorch_model.bin")]), None);
        assert_eq!(
            classify_file("config.json"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW
        );
        assert_eq!(
            classify_file("chat_template.jinja"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW
        );
        assert_eq!(classify_file("handler.py"), oci::MEDIA_TYPE_MODEL_CODE_RAW);
        assert_eq!(classify_file("README.md"), oci::MEDIA_TYPE_MODEL_DOC_RAW);
    }

    /// `.txt` configs (vocab, merges, prompts, labels, etc.) must stay
    /// weight-config because doc-type layers are dropped before serving; only
    /// explicit README/LICENSE `.txt` files are docs.
    #[test]
    fn classify_file_keeps_non_doc_text_files_as_config() {
        for config_txt in [
            "vocab.txt",
            "tokenizer/merges.txt",
            "prompt_template.txt",
            "added_tokens.txt",
            "labels.txt",
        ] {
            assert_eq!(
                classify_file(config_txt),
                oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW,
                "{config_txt} should stay weight-config"
            );
        }
        for doc_txt in [
            "README.txt",
            "LICENSE.txt",
            "LICENCE.txt",
            "docs/license-apache.txt",
            "NOTICE.txt",
            "USE_POLICY.txt",
        ] {
            assert_eq!(
                classify_file(doc_txt),
                oci::MEDIA_TYPE_MODEL_DOC_RAW,
                "{doc_txt} should be doc"
            );
        }
    }

    /// The formats `classify_file` claims to support must actually be
    /// packable: filtering with the HuggingFace path's safetensors-only
    /// predicate made a GGUF/ONNX/TensorRT bucket fail with "no model
    /// files found".
    #[test]
    fn should_pack_accepts_every_weight_format_classify_file_knows() {
        for f in [
            "model.gguf",
            "model.gguf_v2",
            "model.ggml",
            "model.onnx",
            "openvino_model.xml",
            "openvino_model.bin",
            "model.engine",
            "model.trt",
            "model.safetensors",
            "config.json",
            "tokenizer.model",
            "chat_template.jinja",
            "handler.py",
            "README.md",
            "LICENSE",
            "NOTICE",
            "vocab.txt",
        ] {
            assert!(should_pack(f), "{f} should be packed");
        }
    }

    #[test]
    fn should_pack_skips_dotfiles_and_unknown_binaries() {
        for f in [".gitattributes", ".DS_Store", "weights.tflite", "cache.db"] {
            assert!(!should_pack(f), "{f} should not be packed");
        }
    }

    #[test]
    fn packable_paths_skips_unpaired_xml_and_keeps_openvino_pairs() {
        let kept = packable_paths([
            "openvino_model.xml",
            "openvino_model.bin",
            "fp16/Model.XML",
            "fp16/Model.BIN",
            "stray.xml",
            "a/split.xml",
            "b/split.bin",
            "config.json",
            ".gitattributes",
        ]);
        for expected in [
            "openvino_model.xml",
            "openvino_model.bin",
            "fp16/Model.XML",
            "fp16/Model.BIN",
            "b/split.bin",
            "config.json",
        ] {
            assert!(kept.contains(expected), "{expected} should be packed");
        }
        for dropped in ["stray.xml", "a/split.xml", ".gitattributes"] {
            assert!(!kept.contains(dropped), "{dropped} should be skipped");
        }
    }

    /// A listing comes from the remote, so a hostile or broken one must
    /// not be able to write outside the cache directory these paths are
    /// later joined onto.
    #[test]
    fn is_safe_relative_path_rejects_traversal_and_absolute_paths() {
        for p in [
            "../../id_rsa",
            "a/../../b",
            "/etc/passwd",
            "..",
            "a//b",
            "..\\windows",
            "C:/weights.safetensors",
            "",
        ] {
            assert!(!is_safe_relative_path(p), "{p:?} must be rejected");
            assert!(!should_pack(p), "{p:?} must not be packed");
        }
        for p in ["config.json", "sub/dir/model.safetensors"] {
            assert!(is_safe_relative_path(p), "{p:?} must be accepted");
        }
    }

    #[test]
    fn weight_format_prefers_gguf_and_is_none_without_weights() {
        let f = |p: &str| PackFile {
            local_path: PathBuf::from(p),
            relative_path: p.to_string(),
            owned: false,
            stored: None,
            hashed: None,
        };
        assert_eq!(
            weight_format(&[f("model.safetensors"), f("model.gguf")]),
            Some("gguf")
        );
        assert_eq!(
            weight_format(&[
                f("openvino_model.xml"),
                f("openvino_model.bin"),
                f("model.safetensors"),
            ]),
            Some("safetensors")
        );
        assert_eq!(
            weight_format(&[
                f("openvino_model.xml"),
                f("openvino_model.bin"),
                f("weights.pt"),
            ]),
            Some("openvino")
        );
        assert_eq!(weight_format(&[f("weights.pt"), f("weights.pth")]), None);
        assert_eq!(weight_format(&[f("model.onnx")]), None);
    }

    #[test]
    fn split_bucket_prefix_requires_a_prefix() {
        assert_eq!(
            split_bucket_prefix("bucket/some/prefix", "s3://bucket/some/prefix").unwrap(),
            ("bucket", "some/prefix")
        );
        assert!(split_bucket_prefix("bucket", "s3://bucket").is_err());
    }

    #[test]
    fn relative_to_prefix_strips_the_prefix_and_skips_the_prefix_entry_itself() {
        assert_eq!(
            relative_to_prefix("models/llama/config.json", "models/llama"),
            Some("config.json")
        );
        assert_eq!(
            relative_to_prefix("models/llama/config.json", "models/llama/"),
            Some("config.json")
        );
        assert_eq!(
            relative_to_prefix("models/llama/", "models/llama"),
            None,
            "the prefix \"directory\" entry has nothing left over"
        );
    }

    /// Both object stores match the prefix as a plain string, so a
    /// sibling model's files come back in the same listing. Packing them
    /// would silently mix two models into one manifest.
    #[test]
    fn relative_to_prefix_rejects_a_key_that_only_shares_a_textual_prefix() {
        assert_eq!(
            relative_to_prefix("models/llama-2/config.json", "models/llama"),
            None
        );
        assert_eq!(relative_to_prefix("other/config.json", "models"), None);
    }

    // Downloading: resume, retry, bound

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use axum::body::Body as AxumBody;
    use axum::extract::{Request, State};
    use axum::http::{header, HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::Router;

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    fn target<'a>(dir: &'a Path, key: &'a str) -> Target<'a> {
        Target {
            layout_dir: dir,
            progress_key: key,
            store_as: None,
            replaces: None,
        }
    }

    fn content(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_add(seed)).collect()
    }

    /// The `Range` and `If-Range` of each request seen.
    type RangeRequests = Vec<(Option<String>, Option<String>)>;

    /// Its first answer breaks off after `cut` bytes. Honours `Range` guarded by `If-Range`
    /// against its current ETag, which `change` bumps after that first answer.
    #[derive(Clone)]
    struct Flaky {
        versions: Arc<Vec<Vec<u8>>>,
        cut: usize,
        clean_cut: bool,
        honour_range: bool,
        change: bool,
        requests: Arc<Mutex<RangeRequests>>,
    }

    async fn flaky(State(f): State<Flaky>, headers: HeaderMap) -> Response {
        let get = |name: header::HeaderName| {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        };
        let (range, if_range) = (get(header::RANGE), get(header::IF_RANGE));
        let n = {
            let mut seen = f.requests.lock().unwrap();
            seen.push((range.clone(), if_range.clone()));
            seen.len()
        };
        let version = if f.change && n > 1 { 1 } else { 0 };
        let data = &f.versions[version];
        let etag = format!("\"v{version}\"");
        if n == 1 {
            let head = data[..f.cut].to_vec();
            if f.clean_cut {
                return Response::builder()
                    .header(header::ETAG, etag)
                    .body(AxumBody::from_stream(futures::stream::iter([Ok::<
                        _,
                        std::io::Error,
                    >(
                        Bytes::from(head),
                    )])))
                    .unwrap();
            }
            let body = futures::stream::iter([Ok(Bytes::from(head))]).chain(futures::stream::once(
                async {
                    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                    Err(std::io::Error::other("connection reset"))
                },
            ));
            return Response::builder()
                .header(header::ETAG, etag)
                .header(header::CONTENT_LENGTH, data.len())
                .body(AxumBody::from_stream(body))
                .unwrap();
        }
        let start = range
            .as_deref()
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.strip_suffix('-'))
            .and_then(|r| r.parse::<usize>().ok());
        match start {
            Some(start) if f.honour_range && if_range.as_deref() == Some(etag.as_str()) => {
                Response::builder()
                    .status(StatusCode::PARTIAL_CONTENT)
                    .header(header::ETAG, etag)
                    .header(
                        header::CONTENT_RANGE,
                        format!("bytes {start}-{}/{}", data.len() - 1, data.len()),
                    )
                    .body(AxumBody::from(data[start..].to_vec()))
                    .unwrap()
            }
            _ => Response::builder()
                .header(header::ETAG, etag)
                .body(AxumBody::from(data.clone()))
                .unwrap(),
        }
    }

    async fn flaky_server(f: Flaky) -> String {
        serve(
            Router::new()
                .route("/f", axum::routing::get(flaky))
                .with_state(f),
        )
        .await
    }

    async fn fetch(url: &str, size: i64, key: &'static str, dir: &Path) -> Result<Vec<u8>> {
        let client = reqwest::Client::new();
        let download = HttpDownload::new("test download", || client.get(url));
        let pack = download_to_pack_file(&target(dir, key), "t", "Test", "f.bin", size, |offset| {
            download.open(offset)
        })
        .await?;
        Ok(std::fs::read(&pack.local_path)?)
    }

    fn flaky_of(versions: Vec<Vec<u8>>, honour_range: bool, change: bool) -> Flaky {
        Flaky {
            versions: Arc::new(versions),
            cut: 4000,
            clean_cut: false,
            honour_range,
            change,
            requests: Arc::default(),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_download_that_breaks_off_resumes_where_it_stopped() {
        let data = content(10_000, 1);
        let f = flaky_of(vec![data.clone()], true, false);
        let url = format!("{}/f", flaky_server(f.clone()).await);
        let dir = tempfile::tempdir().unwrap();

        progress::reset("resume-test", "pulling");
        let got = fetch(&url, 10_000, "resume-test", dir.path())
            .await
            .unwrap();

        assert_eq!(got, data);
        let seen = f.requests.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "one request to resume, not a restart");
        assert_eq!(seen[0], (None, None));
        let (range, if_range) = &seen[1];
        assert!(
            range
                .as_deref()
                .is_some_and(|r| r.starts_with("bytes=") && r != "bytes=0-"),
            "the resume asks for the rest: {range:?}"
        );
        assert_eq!(
            if_range.as_deref(),
            Some("\"v0\""),
            "guarded by the validator"
        );
        let snap = progress::poll("resume-test");
        assert_eq!((snap.total, snap.completed), (10_000, 10_000));
        progress::done("resume-test");
    }

    // Several connections for one large file

    /// Serves `data` at `/r`, answering `Range` with 206 only when `ranges`; counts requests.
    async fn range_server(data: Vec<u8>, ranges: bool) -> (String, Arc<AtomicUsize>) {
        let seen = Arc::new(AtomicUsize::new(0));
        let data = Arc::new(data);
        let counter = seen.clone();
        let app = Router::new().route(
            "/r",
            axum::routing::get(move |headers: HeaderMap| {
                let (data, counter) = (data.clone(), counter.clone());
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let range = headers
                        .get(header::RANGE)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.strip_prefix("bytes="))
                        .and_then(|v| v.split_once('-'))
                        .and_then(|(a, b)| {
                            Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
                        })
                        .filter(|_| ranges);
                    match range {
                        Some((a, b)) => Response::builder()
                            .status(StatusCode::PARTIAL_CONTENT)
                            .header(
                                header::CONTENT_RANGE,
                                format!("bytes {a}-{b}/{}", data.len()),
                            )
                            .body(AxumBody::from(data[a..=b].to_vec()))
                            .unwrap(),
                        None => Response::new(AxumBody::from(data.to_vec())),
                    }
                }
            }),
        );
        (format!("{}/r", serve(app).await), seen)
    }

    fn hex_of(data: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(data))
    }

    async fn ranged(
        url: &str,
        size: i64,
        sha256: Option<&str>,
        dir: &Path,
        key: &'static str,
    ) -> Option<PackFile> {
        let client = reqwest::Client::new();
        download_ranged_to_pack_file(
            &target(dir, key),
            "t",
            "Test",
            "big.bin",
            size,
            sha256,
            || client.get(url),
        )
        .await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_large_file_with_a_listed_sha256_is_read_over_ranges_and_arrives_hashed() {
        let data = content(66 << 20, 3);
        let sha = hex_of(&data);
        let (url, seen) = range_server(data.clone(), true).await;
        let dir = tempfile::tempdir().unwrap();

        progress::reset("ranged-test", "pulling");
        let pack = ranged(
            &url,
            data.len() as i64,
            Some(&sha),
            dir.path(),
            "ranged-test",
        )
        .await
        .expect("the ranges were served");

        assert_eq!(pack.hashed.as_deref(), Some(sha.as_str()));
        assert!(pack.owned);
        assert!(std::fs::read(&pack.local_path).unwrap() == data);
        assert!(seen.load(Ordering::SeqCst) >= 2, "one request per range");
        let snap = progress::poll("ranged-test");
        assert_eq!(
            (snap.total, snap.completed),
            (data.len() as i64, data.len() as i64)
        );
        progress::done("ranged-test");

        let desc = oci::adopt_hashed_file(
            dir.path(),
            "application/octet-stream",
            &pack.local_path,
            &sha,
        )
        .unwrap();
        assert_eq!(desc.digest, format!("sha256:{sha}"));
        let blob = dir.path().join("blobs/sha256").join(&sha);
        assert_eq!(std::fs::metadata(&blob).unwrap().len(), data.len() as u64);
        assert!(
            !pack.local_path.exists(),
            "the staged file moved, it was not copied"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_host_that_ignores_ranges_leaves_the_file_to_the_plain_download() {
        let data = content(66 << 20, 4);
        let (url, _) = range_server(data.clone(), false).await;
        let dir = tempfile::tempdir().unwrap();
        progress::reset("ranged-ignored", "pulling");
        let pack = ranged(
            &url,
            data.len() as i64,
            Some(&hex_of(&data)),
            dir.path(),
            "ranged-ignored",
        )
        .await;
        assert!(pack.is_none());
        let snap = progress::poll("ranged-ignored");
        assert_eq!(
            snap.total, 0,
            "the size added for the attempt was taken back"
        );
        progress::done("ranged-ignored");
        let staged = dir.path().join("blobs").join("tmp");
        assert_eq!(
            std::fs::read_dir(&staged).map(|d| d.count()).unwrap_or(0),
            0,
            "no staged file is left behind"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bytes_that_do_not_match_the_listed_sha256_are_not_trusted() {
        let data = content(66 << 20, 5);
        let (url, _) = range_server(data.clone(), true).await;
        let dir = tempfile::tempdir().unwrap();
        progress::reset("ranged-wrong-sha", "pulling");
        let wrong = hex_of(b"some other file");
        let pack = ranged(
            &url,
            data.len() as i64,
            Some(&wrong),
            dir.path(),
            "ranged-wrong-sha",
        )
        .await;
        assert!(
            pack.is_none(),
            "a file that does not hash to its listing is read again"
        );
        progress::done("ranged-wrong-sha");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn small_files_and_files_without_a_sha256_are_not_split() {
        let (url, seen) = range_server(content(1 << 20, 6), true).await;
        let dir = tempfile::tempdir().unwrap();
        let small = hex_of(&content(1 << 20, 6));
        assert!(
            ranged(&url, 1 << 20, Some(&small), dir.path(), "ranged-small")
                .await
                .is_none()
        );
        assert!(ranged(&url, 66 << 20, None, dir.path(), "ranged-no-sha")
            .await
            .is_none());
        assert!(ranged(
            &url,
            66 << 20,
            Some("not hex"),
            dir.path(),
            "ranged-bad-sha"
        )
        .await
        .is_none());
        assert_eq!(seen.load(Ordering::SeqCst), 0, "nothing was requested");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_body_that_ends_short_of_the_listed_size_is_resumed() {
        let data = content(10_000, 5);
        let f = Flaky {
            clean_cut: true,
            ..flaky_of(vec![data.clone()], true, false)
        };
        let url = format!("{}/f", flaky_server(f.clone()).await);
        let dir = tempfile::tempdir().unwrap();

        let got = fetch(&url, 10_000, "", dir.path()).await.unwrap();

        assert_eq!(got, data, "the missing tail was fetched, not dropped");
        assert_eq!(f.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_source_that_ignores_range_is_read_again_from_the_start() {
        let data = content(10_000, 2);
        let f = flaky_of(vec![data.clone()], false, false);
        let url = format!("{}/f", flaky_server(f).await);
        let dir = tempfile::tempdir().unwrap();

        progress::reset("restart-test", "pulling");
        let got = fetch(&url, 10_000, "restart-test", dir.path())
            .await
            .unwrap();

        assert_eq!(got, data, "the partial file was replaced, not extended");
        let snap = progress::poll("restart-test");
        assert_eq!(
            snap.completed, 10_000,
            "bytes counted before the restart are not counted again"
        );
        progress::done("restart-test");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_replaced_between_attempts_is_never_spliced_together() {
        let old = content(10_000, 3);
        let new = content(12_000, 9);
        let f = flaky_of(vec![old, new.clone()], true, true);
        let url = format!("{}/f", flaky_server(f.clone()).await);
        let dir = tempfile::tempdir().unwrap();

        let got = fetch(&url, 12_000, "", dir.path()).await.unwrap();

        assert_eq!(got, new, "the whole new file, none of the old bytes");
        assert_eq!(f.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_grew_during_an_interrupted_pull_is_taken_whole() {
        let new = content(12_000, 9);
        let f = flaky_of(vec![content(10_000, 3), new.clone()], false, true);
        let url = format!("{}/f", flaky_server(f).await);
        let dir = tempfile::tempdir().unwrap();

        let got = fetch(&url, 10_000, "", dir.path()).await.unwrap();

        assert_eq!(got, new);
    }

    #[tokio::test(start_paused = true)]
    async fn a_replacement_without_a_length_is_taken_whole_and_progress_follows_it() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = |bytes: &'static [u8]| Ok::<_, std::io::Error>(Bytes::from_static(bytes));
        let opened = Arc::new(Mutex::new(0));
        progress::reset("replace-test", "pulling");
        // Listed at 10 bytes; 8 arrive, then a 5-byte file with no length replaces it.
        let pack = download_to_pack_file(
            &target(dir.path(), "replace-test"),
            "t",
            "Test",
            "f.bin",
            10,
            |_| {
                let opened = opened.clone();
                async move {
                    let attempt = {
                        let mut opened = opened.lock().unwrap();
                        *opened += 1;
                        *opened
                    };
                    Ok(if attempt == 1 {
                        Body::new(
                            0,
                            futures::stream::iter([
                                chunk(b"01234567"),
                                Err(std::io::Error::other("reset")),
                            ]),
                        )
                    } else {
                        Body::new(0, futures::stream::iter([chunk(b"abcde")]))
                    })
                }
            },
        )
        .await
        .unwrap();

        assert_eq!(std::fs::read(&pack.local_path).unwrap(), b"abcde");
        let snap = progress::poll("replace-test");
        assert_eq!((snap.total, snap.completed), (5, 5));
        progress::done("replace-test");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unknown_size_takes_the_file_as_sent() {
        let app = Router::new().fallback(|| async {
            Response::new(AxumBody::from_stream(futures::stream::iter([Ok::<
                _,
                std::io::Error,
            >(
                Bytes::from_static(b"hello"),
            )])))
        });
        let url = format!("{}/f", serve(app).await);
        let dir = tempfile::tempdir().unwrap();

        assert_eq!(fetch(&url, 0, "", dir.path()).await.unwrap(), b"hello");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_refusal_that_will_not_change_is_not_retried() {
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = hits.clone();
        let app = Router::new().fallback(move |_: Request| {
            let counted = counted.clone();
            async move {
                counted.fetch_add(1, Ordering::SeqCst);
                StatusCode::NOT_FOUND.into_response()
            }
        });
        let url = format!("{}/f", serve(app).await);
        let dir = tempfile::tempdir().unwrap();

        let err = fetch(&url, 10, "", dir.path()).await.unwrap_err();

        assert!(format!("{err:#}").contains("HTTP 404"), "{err:#}");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        let leftovers = std::fs::read_dir(dir.path().join("blobs/tmp"))
            .unwrap()
            .count();
        assert_eq!(leftovers, 0, "a failed download leaves no staging file");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_throttled_download_waits_out_retry_after_and_continues() {
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = hits.clone();
        let app = Router::new().fallback(move |_: Request| {
            let counted = counted.clone();
            async move {
                if counted.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header(header::RETRY_AFTER, "0")
                        .body(AxumBody::empty())
                        .unwrap();
                }
                Response::new(AxumBody::from("hello"))
            }
        });
        let url = format!("{}/f", serve(app).await);
        let dir = tempfile::tempdir().unwrap();

        assert_eq!(fetch(&url, 5, "", dir.path()).await.unwrap(), b"hello");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    /// A source's credential goes to its own host, not to a redirect target.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_download_does_not_send_its_credentials_to_a_redirect_target() {
        let seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let log = seen.clone();
        let storage = serve(Router::new().fallback(move |headers: HeaderMap| {
            let log = log.clone();
            async move {
                log.lock().unwrap().push(
                    headers
                        .get(header::AUTHORIZATION)
                        .map(|v| v.to_str().unwrap().to_string()),
                );
                "stored bytes"
            }
        }))
        .await;
        let target_url = format!("{storage}/blob");
        let registry = serve(Router::new().fallback(move || {
            let location = target_url.clone();
            async move {
                Response::builder()
                    .status(StatusCode::FOUND)
                    .header(header::LOCATION, location)
                    .body(AxumBody::empty())
                    .unwrap()
            }
        }))
        .await;
        let dir = tempfile::tempdir().unwrap();
        let client = crate::hf::download_client().unwrap();
        let url = format!("{registry}/f");
        let download = HttpDownload::new("redirected", || {
            client
                .get(&url)
                .header(header::AUTHORIZATION, "Token secret")
        });

        let pack = download_to_pack_file(&target(dir.path(), ""), "t", "Test", "f.bin", 12, |o| {
            download.open(o)
        })
        .await
        .unwrap();

        assert_eq!(std::fs::read(&pack.local_path).unwrap(), b"stored bytes");
        assert_eq!(*seen.lock().unwrap(), vec![None]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_resume_that_omits_the_total_keeps_the_one_already_reported() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = |bytes: &'static [u8]| Ok::<_, std::io::Error>(Bytes::from_static(bytes));
        let opened = Arc::new(Mutex::new(Vec::new()));
        // No listed size: the first response says 10 and breaks after 4; the resume says `bytes 4-6/*`.
        let pack = download_to_pack_file(&target(dir.path(), ""), "t", "Test", "f.bin", 0, |o| {
            let opened = opened.clone();
            async move {
                let attempt = {
                    let mut opened = opened.lock().unwrap();
                    opened.push(o);
                    opened.len()
                };
                Ok(match attempt {
                    1 => Body::new(
                        0,
                        futures::stream::iter([
                            chunk(b"0123"),
                            Err(std::io::Error::other("reset")),
                        ]),
                    )
                    .with_total(Some(10)),
                    2 => Body::new(4, futures::stream::iter([chunk(b"456")])),
                    _ => Body::new(7, futures::stream::iter([chunk(b"789")])),
                })
            }
        })
        .await
        .unwrap();

        assert_eq!(std::fs::read(&pack.local_path).unwrap(), b"0123456789");
        assert_eq!(*opened.lock().unwrap(), vec![0, 4, 7]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_resume_of_unknown_total_does_not_trust_a_stale_listing() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = |bytes: &'static [u8]| Ok::<_, std::io::Error>(Bytes::from_static(bytes));
        let opened = Arc::new(Mutex::new(Vec::new()));
        // Listed at 7 but the file has 10: the resume's `bytes 4-6/*` must not finish it.
        let pack = download_to_pack_file(&target(dir.path(), ""), "t", "Test", "f.bin", 7, |o| {
            let opened = opened.clone();
            async move {
                let attempt = {
                    let mut opened = opened.lock().unwrap();
                    opened.push(o);
                    opened.len()
                };
                Ok(match attempt {
                    1 => Body::new(
                        0,
                        futures::stream::iter([
                            chunk(b"0123"),
                            Err(std::io::Error::other("reset")),
                        ]),
                    ),
                    2 => Body::new(4, futures::stream::iter([chunk(b"456")])).with_end(Some(7)),
                    _ => Body::new(0, futures::stream::iter([chunk(b"0123456789")]))
                        .with_total(Some(10)),
                })
            }
        })
        .await
        .unwrap();

        assert_eq!(std::fs::read(&pack.local_path).unwrap(), b"0123456789");
        assert_eq!(*opened.lock().unwrap(), vec![0, 4, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_body_longer_than_its_range_is_not_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = |bytes: &'static [u8]| Ok::<_, std::io::Error>(Bytes::from_static(bytes));
        let opened = Arc::new(Mutex::new(Vec::new()));
        // The range ends at 7 but 6 bytes follow offset 4: the total matches, the range does not.
        let pack = download_to_pack_file(&target(dir.path(), ""), "t", "Test", "f.bin", 10, |o| {
            let opened = opened.clone();
            async move {
                let attempt = {
                    let mut opened = opened.lock().unwrap();
                    opened.push(o);
                    opened.len()
                };
                Ok(match attempt {
                    1 => Body::new(
                        0,
                        futures::stream::iter([
                            chunk(b"0123"),
                            Err(std::io::Error::other("reset")),
                        ]),
                    ),
                    2 => Body::new(4, futures::stream::iter([chunk(b"456789")]))
                        .with_total(Some(10))
                        .with_end(Some(7)),
                    _ => Body::new(0, futures::stream::iter([chunk(b"0123456789")]))
                        .with_total(Some(10)),
                })
            }
        })
        .await
        .unwrap();

        assert_eq!(std::fs::read(&pack.local_path).unwrap(), b"0123456789");
        assert_eq!(*opened.lock().unwrap(), vec![0, 4, 10]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn downloads_run_together_up_to_the_bound_and_keep_their_order() {
        let (now, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let together = crate::testserver::Rendezvous::new(3);
        let dir = tempfile::tempdir().unwrap();
        let layout = dir.path();
        let packed = download_all_bounded(3, 0..9usize, |i| {
            let (now, peak, together) = (now.clone(), peak.clone(), together.clone());
            async move {
                let running = now.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(running, Ordering::SeqCst);
                // None goes on until the bound's worth are running at once.
                together.meet().await;
                // The first finishes last: order is the input's, not completion's.
                tokio::time::sleep(std::time::Duration::from_millis(if i == 0 {
                    120
                } else {
                    40
                }))
                .await;
                now.fetch_sub(1, Ordering::SeqCst);
                Ok(PackFile::already_stored(
                    &format!("f{i}"),
                    &format!("{i:064x}"),
                    i as i64,
                ))
            }
        })
        .await
        .unwrap();
        let _ = layout;
        assert_eq!(peak.load(Ordering::SeqCst), 3);
        let names: Vec<&str> = packed.iter().map(|p| p.relative_path.as_str()).collect();
        assert_eq!(
            names,
            ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"]
        );
    }

    #[test]
    fn a_stored_file_that_is_gone_when_the_pull_ends_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let blob = oci::write_blob(dir.path(), "x", b"weights").unwrap();
        let hex = blob.digest.trim_start_matches("sha256:");
        let pack = || {
            let files = vec![PackFile::already_stored("model.safetensors", hex, 7)];
            pack_as_model_pack(
                &target(dir.path(), ""),
                "ngc://o/m",
                "o/m",
                files,
                "".into(),
            )
        };
        std::fs::remove_file(dir.path().join("blobs/sha256").join(hex)).unwrap();
        let err = pack().unwrap_err().to_string();
        assert!(err.contains("model.safetensors was removed"), "{err}");
        assert!(oci::read_manifest_ref(dir.path(), "ngc://o/m").is_err());
        oci::write_blob(dir.path(), "x", b"weights").unwrap();
        pack().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failure_is_returned_without_waiting_for_earlier_files() {
        let started = std::time::Instant::now();
        let result = download_all_bounded(2, 0..2usize, |i| async move {
            if i == 0 {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                return Ok(PackFile::already_stored("f0", &format!("{i:064x}"), 0));
            }
            anyhow::bail!("file {i} is gone")
        })
        .await;
        let err = result.err().expect("the second file fails");
        assert!(err.to_string().contains("file 1 is gone"), "{err:#}");
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }

    #[test]
    fn only_a_strong_etag_of_an_unencoded_body_is_a_resume_validator() {
        let headers = |pairs: &[(&str, &str)]| {
            let mut h = reqwest::header::HeaderMap::new();
            for (k, v) in pairs {
                h.insert(
                    reqwest::header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                    v.parse().unwrap(),
                );
            }
            h
        };
        assert_eq!(
            validator_of(&headers(&[("etag", "\"a\"")])).as_deref(),
            Some("\"a\"")
        );
        assert_eq!(
            validator_of(&headers(&[
                ("etag", "W/\"a\""),
                ("last-modified", "Tue, 01 Jan 2030 00:00:00 GMT")
            ])),
            None
        );
        assert_eq!(
            validator_of(&headers(&[("etag", "\"a\""), ("content-encoding", "gzip")])),
            None
        );
        assert_eq!(validator_of(&headers(&[])), None);
    }
}
