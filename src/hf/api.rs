//! HuggingFace Hub API calls and file-selection logic. Originally
//! ported from the Go shim's `hfFetchModelInfo`/`hfFetchFiles`/
//! `selectGGUF`/`selectMMProj`/`selectLicenseFile`/
//! `safetensorsMediaType`, since deleted — this is the only
//! implementation now.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result};
use serde::Deserialize;

use super::client::HttpStatusError;
use super::oci;
pub use crate::config::PicklePolicy;

/// One entry from the HuggingFace tree API — mirrors `hfFile`.
#[derive(Debug, Clone, Deserialize)]
pub struct HfFile {
    pub path: String,
    #[serde(default)]
    pub size: i64,
    #[serde(default, rename = "type")]
    pub kind: String, // "file" or "directory"
    /// Set for an LFS file, whose `oid` is its sha256: the name of the
    /// blob it is stored as.
    #[serde(default)]
    pub lfs: Option<HfLfs>,
    /// Xet hash of a Xet-stored file (the `X-Xet-Hash` a `HEAD` would return).
    #[serde(default, rename = "xetHash")]
    pub xet_hash: Option<String>,
}

/// The `lfs` object of an [`HfFile`].
#[derive(Debug, Clone, Deserialize)]
pub struct HfLfs {
    pub oid: String,
}

/// Issues an authenticated GET and decodes JSON; see `client::probe` for
/// the (lack of) retries.
pub(crate) async fn get_json<T: serde::de::DeserializeOwned>(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
) -> Result<T> {
    let body = super::client::probe(&format!("GET {url}"), || async {
        send_ok(client, url, token)
            .await?
            .bytes()
            .await
            .with_context(|| format!("read body of GET {url}"))
    })
    .await?;
    serde_json::from_slice(&body).with_context(|| format!("decode JSON from {url}"))
}

/// [`get_json`] for a lookup that may fail (no such tag, a gated repo):
/// one try, no log line, `None` on any error.
pub(crate) async fn get_json_quiet<T: serde::de::DeserializeOwned>(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
) -> Option<T> {
    let body = send_ok(client, url, token).await.ok()?.bytes().await.ok()?;
    serde_json::from_slice(&body).ok()
}

/// [`get_json`]'s authenticated GET for a body that isn't JSON, reading at
/// most `max` bytes of it: for a caller that keeps only the start of what
/// could be a large file.
pub(crate) async fn get_prefix(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    max: usize,
) -> Result<Vec<u8>> {
    super::client::probe(&format!("GET {url}"), || async {
        let mut resp = send_ok(client, url, token).await?;
        let mut body = Vec::new();
        while body.len() < max {
            let chunk = resp
                .chunk()
                .await
                .with_context(|| format!("read body of GET {url}"))?;
            let Some(chunk) = chunk else { break };
            body.extend_from_slice(&chunk);
        }
        body.truncate(max);
        Ok(body)
    })
    .await
}

/// Sends the GET, with the token when there is one; anything but 200 is an
/// [`HttpStatusError`].
async fn send_ok(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
) -> Result<reqwest::Response> {
    let mut req = client.get(url);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let resp = req.send().await.with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        let headers = resp.headers().clone();
        return Err(HttpStatusError::new(format!("GET {url}"), status.as_u16(), &headers).into());
    }
    Ok(resp)
}

/// The subset of `GET /api/models/{owner}/{repo}` this needs — mirrors
/// `hfModelInfo`, plus what `llmman serve`'s `/llmman/search/model` shows.
#[derive(Debug, Deserialize, Default)]
pub struct ModelInfo {
    #[serde(default)]
    sha: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, rename = "cardData")]
    card_data: CardData,
    #[serde(default)]
    pub downloads: Option<u64>,
    #[serde(default)]
    pub likes: Option<u64>,
    #[serde(default, rename = "lastModified")]
    pub last_modified: Option<String>,
    /// The Hub's task tag (`text-generation`, ...).
    #[serde(default)]
    pub pipeline_tag: Option<String>,
    /// `false`, or the gating mode (`"auto"`, `"manual"`).
    #[serde(default)]
    gated: serde_json::Value,
}

#[derive(Debug, Deserialize, Default)]
struct CardData {
    #[serde(default)]
    license: String,
}

impl ModelInfo {
    /// Whether downloading needs an accepted license and a token.
    pub fn gated(&self) -> bool {
        !matches!(
            self.gated,
            serde_json::Value::Null | serde_json::Value::Bool(false)
        )
    }

    /// The commit sha the Hub reported, or `""` when it reported none.
    /// This is what gets recorded as the source revision; URLs use
    /// [`Self::commit`], which falls back to the "main" branch.
    pub fn sha(&self) -> &str {
        &self.sha
    }

    /// The commit SHA to pin resolve URLs to, falling back to "main".
    pub fn commit(&self) -> &str {
        if self.sha.is_empty() {
            "main"
        } else {
            &self.sha
        }
    }

    /// Best-effort SPDX license expression, or `None` if the repo
    /// doesn't declare one usable at all.
    pub fn license(&self) -> Option<String> {
        if !self.card_data.license.is_empty() {
            if let Some(id) = normalize_spdx_license(&self.card_data.license) {
                return Some(id);
            }
        }
        for tag in &self.tags {
            if let Some(slug) = tag.strip_prefix("license:") {
                if !slug.is_empty() {
                    if let Some(id) = normalize_spdx_license(slug) {
                        return Some(id);
                    }
                }
            }
        }
        None
    }
}

/// Maps a HuggingFace license slug to its SPDX expression — mirrors
/// `spdxLicenseIDs`/`normalizeSPDXLicense`. "other"/"unknown" are HF's
/// catch-alls for "not a real license identifier" and report as unusable
/// (`None`) rather than fabricating a bogus SPDX id. Anything else not
/// listed falls through unchanged.
fn normalize_spdx_license(slug: &str) -> Option<String> {
    let slug = slug.trim().to_lowercase();
    match slug.as_str() {
        "apache-2.0" => Some("Apache-2.0".to_string()),
        "mit" => Some("MIT".to_string()),
        "bsd-2-clause" => Some("BSD-2-Clause".to_string()),
        "bsd-3-clause" => Some("BSD-3-Clause".to_string()),
        "gpl-2.0" => Some("GPL-2.0-only".to_string()),
        "gpl-3.0" => Some("GPL-3.0-only".to_string()),
        "lgpl-2.1" => Some("LGPL-2.1-only".to_string()),
        "lgpl-3.0" => Some("LGPL-3.0-only".to_string()),
        "mpl-2.0" => Some("MPL-2.0".to_string()),
        "cc-by-4.0" => Some("CC-BY-4.0".to_string()),
        "cc-by-sa-4.0" => Some("CC-BY-SA-4.0".to_string()),
        "cc0-1.0" => Some("CC0-1.0".to_string()),
        "other" | "unknown" => None,
        other => Some(other.to_string()),
    }
}

pub async fn fetch_model_info(
    client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    token: Option<&str>,
) -> Result<ModelInfo> {
    fetch_model_info_at(client, endpoint, owner, repo, None, token).await
}

/// [`fetch_model_info`] for a pinned `revision` (branch, tag or commit): the
/// Hub's `revision` endpoint names the commit. A pinned lookup must come
/// back with a full commit sha, never `main`, and a full sha must come back
/// as itself.
pub async fn fetch_model_info_at(
    client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    revision: Option<&str>,
    token: Option<&str>,
) -> Result<ModelInfo> {
    let Some(revision) = revision else {
        let url = format!("{endpoint}api/models/{owner}/{repo}");
        return model_info_from(client, &url, owner, repo, None, token).await;
    };
    // `push` percent-encodes, so the revision cannot change the endpoint.
    let mut url = reqwest::Url::parse(&format!("{endpoint}api/models/{owner}/{repo}/revision"))
        .with_context(|| format!("build the revision URL for {owner}/{repo}"))?;
    url.path_segments_mut()
        .map_err(|()| anyhow::anyhow!("HF endpoint {endpoint:?} cannot carry a path"))?
        .push(revision);
    let info = model_info_from(client, url.as_str(), owner, repo, Some(revision), token).await?;
    if !is_full_commit(info.sha()) {
        anyhow::bail!(
            "the Hub did not say which commit revision {revision:?} of {owner}/{repo} is \
             (it answered {:?}), so the pull cannot be pinned to it",
            info.sha()
        );
    }
    if is_full_commit(revision) && !info.sha().eq_ignore_ascii_case(revision) {
        anyhow::bail!(
            "asked the Hub for commit {revision} of {owner}/{repo} and it answered with {}",
            info.sha()
        );
    }
    Ok(info)
}

async fn model_info_from(
    client: &reqwest::Client,
    url: &str,
    owner: &str,
    repo: &str,
    revision: Option<&str>,
    token: Option<&str>,
) -> Result<ModelInfo> {
    get_json(client, url, token)
        .await
        .context("HF model info")
        .map_err(|e| {
            if !repo_is_missing(&e, token.is_some()) {
                return e;
            }
            let e = match revision {
                Some(revision) => e.context(format!("revision {revision:?} of {owner}/{repo}")),
                None => e,
            };
            crate::storage::oci::source_not_found(e)
        })
}

/// A full commit sha: 40 hex digits (SHA-1) or 64 (SHA-256).
pub(crate) fn is_full_commit(revision: &str) -> bool {
    matches!(revision.len(), 40 | 64) && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Whether `err`, from asking the Hub about a repository, says it is not
/// there: a 404, or a 401 when no token was sent (the Hub answers an
/// anonymous request for a missing repository as for a private one). With a
/// token a 401 is the token being refused.
fn repo_is_missing(err: &anyhow::Error, had_token: bool) -> bool {
    err.chain()
        .filter_map(|e| e.downcast_ref::<HttpStatusError>())
        .any(|e| e.status == 404 || (e.status == 401 && !had_token))
}

pub async fn fetch_files(
    client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    commit: &str,
    token: Option<&str>,
) -> Result<Vec<HfFile>> {
    let url = files_url(endpoint, owner, repo, commit);
    get_json(client, &url, token).await.context("HF file list")
}

/// Where [`fetch_files`] lists a repo's files at `commit`.
pub(crate) fn files_url(endpoint: &str, owner: &str, repo: &str, commit: &str) -> String {
    format!("{endpoint}api/models/{owner}/{repo}/tree/{commit}?recursive=true")
}

/// One row of `GET /api/models?search=...`, only what `llmman search`
/// prints. `lastModified` is present because [`search_models`] asks for
/// it via `expand[]`.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchHit {
    pub id: String,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default, rename = "lastModified")]
    pub last_modified: Option<String>,
}

/// Full-text search of the Hub's models, most downloaded first (the
/// query is a substring match over ids, so relevance order would rank
/// forks above the model people mean).
pub async fn search_models(
    client: &reqwest::Client,
    endpoint: &str,
    query: &str,
    limit: u32,
    token: Option<&str>,
) -> Result<Vec<SearchHit>> {
    let limit = limit.to_string();
    let url = reqwest::Url::parse_with_params(
        &format!("{endpoint}api/models"),
        [
            ("search", query),
            ("limit", limit.as_str()),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("expand[]", "lastModified"),
            ("expand[]", "downloads"),
            ("expand[]", "likes"),
        ],
    )
    .context("build HF search URL")?;
    get_json(client, url.as_str(), token)
        .await
        .context("HF model search")
}

// ---------------------------------------------------------------------------
// GGUF file selection (mirrors llama.cpp find_best_model)
// ---------------------------------------------------------------------------

const QUANT_PREFERENCE: &[&str] = &[
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q8_0", "Q4_0", "Q6_K", "Q2_K", "IQ4_NL", "IQ4_XS",
];

/// True for GGUF files that are primary model weights (not mmproj
/// projectors, imatrix importance files or DFlash drafts).
fn is_model_gguf(path: &str) -> bool {
    is_weights_gguf(path) && !path.to_lowercase().contains("dflash")
}

/// True for the GGUF files of a model or of its DFlash draft.
pub(crate) fn is_weights_gguf(path: &str) -> bool {
    let lower = path.to_lowercase();
    crate::modelpack::is_gguf_filename(&lower)
        && !lower.contains("mmproj")
        && !lower.contains("imatrix")
}

/// True for a GGUF name that [`select_gguf`] never takes as the model (mmproj, imatrix, DFlash).
pub fn is_skipped_gguf(name: &str) -> bool {
    crate::modelpack::is_gguf_filename(name) && !is_model_gguf(name)
}

/// NVIDIA publishes Nemotron Transcribe as `<stem>-<quant>.gguf` decoders sharing one
/// `<stem>-Encoder-F16.gguf`.
const AUDIO_ENCODER_STEM_SUFFIX: &str = "-encoder-f16";

pub fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Lowercased `<stem>` of `<stem>-<quant>.gguf` or `<stem>-<quant>-NNNNN-of-MMMMM.gguf`
/// (and `.gguf_v2` equivalents).
fn gguf_stem(path: &str) -> Option<String> {
    let unsplit = match parse_gguf_shard(path) {
        // Even an unusable decoder identifies its matching encoder as a sidecar.
        GgufName::Shard(prefix, _, _) | GgufName::Malformed(prefix) => {
            // An extra separator before the shard index is not a quant.
            prefix.trim_end_matches('-').to_lowercase()
        }
        GgufName::Standalone => crate::modelpack::strip_gguf_ext(basename(path))?.to_lowercase(),
    };
    unsplit.rsplit_once('-').map(|(stem, _)| stem.to_owned())
}

/// Whether `decoder` is a `<stem>-<quant>.gguf` of `<stem>-Encoder-F16.gguf` in the same
/// directory. The whole stem must match (`m-v2-<quant>` is not a decoder of `m-Encoder-F16`),
/// and encoders are excluded so encoder-only repos (T5) never pair their own files.
fn is_decoder_of_encoder(encoder: &HfFile, decoder: &HfFile) -> bool {
    let base = basename(&encoder.path).to_lowercase();
    let Some(stem) = crate::modelpack::strip_gguf_ext(&base)
        .and_then(|s| s.strip_suffix(AUDIO_ENCODER_STEM_SUFFIX))
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return false;
    };
    is_model_gguf(&decoder.path)
        && dirname(&decoder.path) == dirname(&encoder.path)
        && gguf_stem(&decoder.path).is_some_and(|s| s == stem)
        && !basename(&decoder.path).to_lowercase().contains("encoder")
}

/// The `<stem>-Encoder-F16.gguf` paired with `primary` (see [`is_decoder_of_encoder`]);
/// `None` for every other repo.
pub fn select_audio_encoder(files: &[HfFile], primary: &HfFile) -> Option<HfFile> {
    files
        .iter()
        .find(|f| f.kind == "file" && is_decoder_of_encoder(f, primary))
        .cloned()
}

/// The optional `<stem>-DFlash2-<precision>.gguf` draft beside `primary` and its `encoder`;
/// `None` when absent or when `encoder` does not belong to `primary`.
pub fn select_speculative_draft(
    files: &[HfFile],
    primary: &HfFile,
    encoder: &HfFile,
) -> Option<HfFile> {
    let base = basename(&encoder.path).to_lowercase();
    let stem = crate::modelpack::strip_gguf_ext(&base)?
        .strip_suffix(AUDIO_ENCODER_STEM_SUFFIX)?
        .to_owned();
    if !is_decoder_of_encoder(encoder, primary) {
        return None;
    }
    let prefix = format!("{stem}-dflash");
    files
        .iter()
        .filter(|f| {
            let name = basename(&f.path).to_lowercase();
            f.kind == "file"
                && dirname(&f.path) == dirname(&encoder.path)
                && name.starts_with(&prefix)
                && crate::modelpack::is_gguf_filename(&name)
        })
        .min_by_key(|f| f.path.clone())
        .cloned()
}

enum GgufName<'a> {
    Standalone,
    /// Prefix, index and total from `<prefix>-NNNNN-of-MMMMM.gguf` or `.gguf_v2`.
    Shard(&'a str, u64, u64),
    Malformed(&'a str),
}

/// A malformed shard must never be selected as a standalone model.
fn parse_gguf_shard(path: &str) -> GgufName<'_> {
    let Some(stem) = crate::modelpack::strip_gguf_ext(basename(path)) else {
        return GgufName::Standalone;
    };
    if let Some((prefix, index, total)) = crate::modelpack::split_gguf_stem(stem) {
        return match crate::modelpack::parse_gguf_shard_numbers(index, total) {
            Ok((i, n)) => GgufName::Shard(prefix, i, n),
            Err(_) => GgufName::Malformed(prefix),
        };
    }
    // Mask a sign before digits only to recognize malformed splits. Keep the
    // byte offsets so a sign in the model name survives encoder matching.
    if stem.contains("-+") || stem.contains("--") {
        let mut masked = stem.to_owned();
        for (i, bytes) in stem.as_bytes().windows(3).enumerate() {
            if matches!(bytes, [b'-', b'+' | b'-', b'0'..=b'9']) {
                masked.replace_range(i + 1..i + 2, "0");
            }
        }
        if let Some((prefix, _, _)) = crate::modelpack::split_gguf_stem(&masked) {
            return GgufName::Malformed(&stem[..prefix.len()]);
        }
    }
    GgufName::Standalone
}

fn dirname(path: &str) -> &str {
    path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

/// Returns every shard of the same multi-part split as `chosen`, in
/// shard order — a manifest built from only some of a split's shards
/// silently produces a model no GGUF-reading runtime can actually load,
/// so this errors rather than return an incomplete set. Returns
/// `[chosen]` unchanged for a file that isn't part of a split.
///
/// Groups by directory as well as name/total: some repos put the same
/// split basenames under multiple per-quantization subdirectories, and
/// grouping by basename alone could merge or miscount across them.
fn gguf_shards(models: &[&HfFile], chosen: &HfFile) -> Result<Vec<HfFile>> {
    let (prefix, total) = match parse_gguf_shard(&chosen.path) {
        GgufName::Standalone => return Ok(vec![chosen.clone()]),
        GgufName::Shard(prefix, _, total) => (prefix.to_lowercase(), total),
        GgufName::Malformed(_) => {
            anyhow::bail!("incomplete GGUF split: invalid shard {:?}", chosen.path)
        }
    };
    let chosen_dir = dirname(&chosen.path);
    let mut shards: Vec<(u64, HfFile)> = models
        .iter()
        .copied()
        .filter_map(|f| {
            let GgufName::Shard(p, idx, t) = parse_gguf_shard(&f.path) else {
                return None;
            };
            (t == total && dirname(&f.path) == chosen_dir && p.to_lowercase() == prefix)
                .then(|| (idx, f.clone()))
        })
        .collect();
    shards.sort_by_key(|(idx, _)| *idx);
    shards.dedup_by_key(|(idx, _)| *idx);
    // An out-of-range index can mask a missing shard even after deduplication.
    if let Some((index, file)) = shards.iter().find(|(i, _)| !(1..=total).contains(i)) {
        anyhow::bail!(
            "incomplete GGUF split {prefix:?}: shard index {index} in {:?} is outside 1..={total}",
            file.path
        );
    }
    if shards.len() as u64 != total {
        anyhow::bail!(
            "incomplete GGUF split {prefix:?}: found {} of {total} shards",
            shards.len()
        );
    }
    Ok(shards.into_iter().map(|(_, f)| f).collect())
}

#[derive(Debug)]
struct NoGgufFiles;

impl std::fmt::Display for NoGgufFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no GGUF model files found in repository")
    }
}

impl std::error::Error for NoGgufFiles {}

/// A default pull can use other weights only when no GGUF model was found.
/// An incomplete split or an explicitly requested quant must surface its error.
pub(crate) fn can_fall_back_to_weights(tag: &str, err: &anyhow::Error) -> bool {
    (tag.is_empty() || tag == "latest") && err.is::<NoGgufFiles>()
}

/// The TinyASR pack (`models/<tag>.tzf.gz`) that `tag` names, `None` in a
/// repository without packs. Each pack is another language, so there is no
/// default.
pub(crate) fn select_pack(files: &[HfFile], tag: &str) -> Option<Result<HfFile>> {
    let packs = || {
        files
            .iter()
            .filter(|f| f.kind == "file")
            .filter_map(|f| Some((pack_name(&f.path)?, f)))
    };
    packs().next()?;
    Some(
        match packs().find(|(name, _)| name.eq_ignore_ascii_case(tag)) {
            Some((_, file)) => Ok(file.clone()),
            None => {
                let list: String = packs().map(|(name, _)| format!("  {name}\n")).collect();
                let what = match tag {
                    "" | "latest" => "name a TinyASR pack as the tag".to_owned(),
                    _ => format!("no TinyASR pack {tag:?}"),
                };
                Err(anyhow::anyhow!("{what}; available:\n{list}"))
            }
        },
    )
}

/// The name of the TinyASR pack at `path`.
pub(crate) fn pack_name(path: &str) -> Option<&str> {
    basename(path).strip_suffix(".tzf.gz")
}

// Check for paired audio encoders before discarding shards. Even a split
// decoder that cannot be selected still identifies its encoder as a sidecar.
fn primary_ggufs(files: &[HfFile]) -> Vec<&HfFile> {
    let mut models: Vec<_> = files
        .iter()
        .filter(|f| f.kind == "file" && is_model_gguf(&f.path))
        .collect();
    let all = models.clone();
    models.retain(|f| !all.iter().any(|d| is_decoder_of_encoder(f, d)));
    models
}

/// How `path` names `quant`, ignoring case and taking `-` as `_`: 0 as a whole token, 1 as the
/// start of a longer quant (`Q4_K` of `Q4_K_M`), `None` if not at all or only inside a token
/// (`Q2_0` of `PQ2_0`).
fn quant_rank(path: &str, quant: &str) -> Option<u8> {
    let (path, quant) = (path.to_uppercase(), quant.to_uppercase().replace('-', "_"));
    path.replace('-', "_")
        .match_indices(&quant)
        .filter(|&(at, _)| !path[..at].ends_with(char::is_alphanumeric))
        .filter_map(|(at, m)| match path[at + m.len()..].chars().next() {
            Some('_') => Some(1),
            // `Q4-K-M` goes on after `Q4-K`, `Q8_0-mtp` does not after `Q8_0`.
            Some('-') if path[at..][..m.len()].rsplit('_').next()?.contains('-') => Some(1),
            Some(c) if c.is_alphanumeric() => None,
            _ => Some(0),
        })
        .min()
}

/// The first of `files` whose path names `quant` best, see [`quant_rank`].
pub(crate) fn find_quant<T>(
    files: impl IntoIterator<Item = T>,
    path: impl Fn(&T) -> &str,
    quant: &str,
) -> Option<T> {
    files
        .into_iter()
        .filter_map(|f| Some((quant_rank(path(&f), quant)?, f)))
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, f)| f)
}

/// The quant in a tag that asks for the repository's DFlash draft model and
/// not its model: `dflash` (the quant is empty then) or `dflash-Q8_0`.
pub fn draft_quant(tag: &str) -> Option<&str> {
    let (kind, quant) = tag.split_once('-').unwrap_or((tag, ""));
    kind.eq_ignore_ascii_case("dflash").then_some(quant)
}

/// The draft model to store with the model `tag` selects: the repository's
/// DFlash GGUF, by the same preference of quants as a model's. `None` where
/// there is none, or the tag asks for the draft itself.
pub fn select_bundled_draft(files: &[HfFile], tag: &str) -> Option<HfFile> {
    if draft_quant(tag).is_some() {
        return None;
    }
    let mut shards = select_gguf(files, "dflash").ok()?;
    if shards.len() != 1 {
        return None;
    }
    shards.pop()
}

/// Picks the best GGUF quant from the file listing, returning every
/// shard of a multi-part split together. `tag` is the user-supplied
/// quantization hint (e.g. "Q4_K_M") or empty for auto; see also
/// [`draft_quant`].
pub fn select_gguf(files: &[HfFile], tag: &str) -> Result<Vec<HfFile>> {
    let (mut models, tag) = match draft_quant(tag) {
        Some(quant) => {
            let is_draft = |f: &&HfFile| {
                f.kind == "file"
                    && is_weights_gguf(&f.path)
                    && f.path.to_lowercase().contains("dflash")
            };
            (files.iter().filter(is_draft).collect(), quant)
        }
        None => (primary_ggufs(files), tag),
    };
    if models.is_empty() {
        anyhow::bail!(NoGgufFiles);
    }
    models.retain(|f| !matches!(parse_gguf_shard(&f.path), GgufName::Malformed(_)));
    if models.is_empty() {
        anyhow::bail!("incomplete GGUF split: invalid shard index or total");
    }

    if !tag.is_empty() && tag != "latest" {
        if let Some(f) = find_quant(&models, |f| &f.path, tag) {
            return gguf_shards(&models, f);
        }
        let list: String = models.iter().map(|f| format!("  {}\n", f.path)).collect();
        anyhow::bail!("no GGUF file matching {tag:?} found; available:\n{list}");
    }

    for pref in QUANT_PREFERENCE {
        if let Some(f) = find_quant(&models, |f| &f.path, pref) {
            return gguf_shards(&models, f);
        }
    }

    // Fallback: smallest file (most compressed).
    let smallest = models
        .iter()
        .min_by_key(|f| f.size)
        .expect("models is non-empty");
    gguf_shards(&models, smallest)
}

// ---------------------------------------------------------------------------
// Latent diffusion repositories (mirrors llama.cpp common/download.cpp)
// ---------------------------------------------------------------------------

fn is_weights_file(lower: &str) -> bool {
    crate::modelpack::is_gguf_filename(lower) || lower.ends_with(".safetensors")
}

/// True when the repo ships a diffusion model: a transformer GGUF next to
/// VAE / text projection sidecars (e.g. `unsloth/LTX-2.3-GGUF`).
pub fn is_diffusion_repo(files: &[HfFile]) -> bool {
    // Z-Image, FLUX.2 [klein] and Qwen-Image 2.1 GGUFs ship without sidecars;
    // their family is in the file name
    let zimage = files.iter().any(|f| {
        f.kind == "file"
            && is_model_gguf(&f.path)
            && (is_zimage_file(&f.path)
                || is_flux2_klein_file(&f.path)
                || is_qwen_image21_file(&f.path))
    });
    zimage
        || files.iter().any(|f| {
            let name = basename_lower(&f.path);
            f.kind == "file"
                && is_weights_file(&name)
                && (name.contains("video_vae")
                    || name.contains("_vae.")
                    || name.contains("embeddings_connectors"))
        })
}

/// A Z-Image (Tongyi-MAI, `lumina2` architecture) transformer file.
fn is_zimage_file(path: &str) -> bool {
    let name = basename_lower(path);
    name.contains("z-image") || name.contains("z_image")
}

/// A FLUX.2 [klein] transformer file (4B or 9B, distilled or base).
fn is_flux2_klein_file(path: &str) -> bool {
    let name = basename_lower(path);
    ["flux-2-klein", "flux.2-klein", "flux2-klein", "flux2_klein"]
        .iter()
        .any(|k| name.contains(k))
}

/// A Qwen-Image 2.1 transformer file (base or Turbo).
fn is_qwen_image21_file(path: &str) -> bool {
    let name = basename_lower(path);
    [
        "qwen-image-2.1",
        "qwen_image_2.1",
        "qwen-image-2-1",
        "qwen_image_2_1",
    ]
    .iter()
    .any(|k| name.contains(k))
}

fn basename_lower(path: &str) -> String {
    path.rsplit('/').next().unwrap_or(path).to_lowercase()
}

/// A Diffusers pipeline in safetensors (a root `model_index.json`, e.g.
/// `nvidia/Cosmos3-Edge`): pulled as safetensors, served by vLLM-Omni.
pub fn is_diffusers_repo(files: &[HfFile]) -> bool {
    files
        .iter()
        .any(|f| f.kind == "file" && f.path == crate::modelpack::DIFFUSERS_MODEL_INDEX)
        && files
            .iter()
            .any(|f| f.kind == "file" && basename_lower(&f.path).ends_with(".safetensors"))
}

/// Substrings of the `_class_name`s vLLM-Omni registers with
/// `final_output_type="video"` (its `diffusion/registry.py`), lowercased.
const VIDEO_PIPELINE_HINTS: &[&str] = &[
    "video",
    "omni",
    "cosmos",
    "wan",
    "ltx",
    "magi",
    "helios",
    "lingbot",
    "longcat",
    "minimaxh3",
];

/// A Diffusers pipeline's `outputTypes` from its `_class_name`: the video
/// families vLLM-Omni serves also make video, anything else only images.
pub fn diffusers_outputs(class_name: Option<&str>) -> Vec<&'static str> {
    let lower = class_name.unwrap_or("").to_lowercase();
    if VIDEO_PIPELINE_HINTS.iter().any(|h| lower.contains(h)) {
        vec!["image", "video"]
    } else {
        vec!["image"]
    }
}

/// [`diffusers_pipeline_class`] for a transfer, which keeps no layers:
/// fetches the index from the Hub. `None` on failure.
pub async fn fetch_diffusers_pipeline_class(
    client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    commit: &str,
    token: Option<&str>,
) -> Option<String> {
    let url = format!(
        "{endpoint}{owner}/{repo}/resolve/{commit}/{}",
        crate::modelpack::DIFFUSERS_MODEL_INDEX
    );
    pipeline_class(&get_json(client, &url, token).await.ok()?)
}

fn pipeline_class(index: &serde_json::Value) -> Option<String> {
    index.get("_class_name")?.as_str().map(str::to_string)
}

/// The `_class_name` of the pipeline index among `layers`, already
/// downloaded into the OCI layout at `layout_dir`.
pub fn diffusers_pipeline_class(
    layout_dir: &std::path::Path,
    layers: &[oci::Descriptor],
) -> Option<String> {
    let index = layers.iter().find(|d| {
        d.annotations
            .as_ref()
            .and_then(|a| a.get(oci::ANNOTATION_FILEPATH))
            .is_some_and(|p| p == crate::modelpack::DIFFUSERS_MODEL_INDEX)
    })?;
    let hex = index.digest.strip_prefix("sha256:")?;
    let bytes = std::fs::read(layout_dir.join("blobs").join("sha256").join(hex)).ok()?;
    pipeline_class(&serde_json::from_slice(&bytes).ok()?)
}

/// `model_type` of NVIDIA's streaming ASR checkpoints (Nemotron Speech Streaming, Nemotron 3.5 ASR).
const NEMO_ASR_MODEL_TYPES: [&str; 2] = ["nemotron_asr_streaming", "nemotron3_5_asr"];

/// Whether `files` could be a NeMo ASR checkpoint (`.nemo` next to `config.json` and
/// `processor_config.json`); only such a repo pays the [`fetch_nemo_asr_model_type`] request.
pub fn may_be_nemo_asr_checkpoint(files: &[HfFile]) -> bool {
    let has = |name: &str| files.iter().any(|f| f.kind == "file" && f.path == name);
    has("config.json")
        && has("processor_config.json")
        && files
            .iter()
            .any(|f| f.kind == "file" && f.path.ends_with(".nemo"))
}

/// The repo's `model_type` if in [`NEMO_ASR_MODEL_TYPES`]; `None` otherwise or on failure.
pub async fn fetch_nemo_asr_model_type(
    client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    commit: &str,
    token: Option<&str>,
) -> Option<String> {
    let url = format!("{endpoint}{owner}/{repo}/resolve/{commit}/config.json");
    let config: serde_json::Value = get_json_quiet(client, &url, token).await?;
    nemo_asr_model_type(&config)
}

fn nemo_asr_model_type(config: &serde_json::Value) -> Option<String> {
    let t = config.get("model_type")?.as_str()?;
    NEMO_ASR_MODEL_TYPES.contains(&t).then(|| t.to_owned())
}

/// Refusal to pull a NeMo ASR checkpoint without a GGUF: llmman runs only the GGUF that
/// NeMo-Speech.cpp's `convert_model.py` writes.
pub fn nemo_asr_without_gguf(owner: &str, repo: &str, model_type: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{owner}/{repo} is an NVIDIA streaming ASR checkpoint (model_type {model_type}) with no \
         GGUF, and llmman serves only the GGUF of NeMo-Speech.cpp's layout (`general.architecture` \
         asr). Pull NVIDIA's own GGUF (nvidia/nemotron-speech-streaming-en-0.6b and \
         nvidia/nemotron-3.5-asr-streaming-0.6b ship a q8_0.gguf), or convert this checkpoint \
         with NeMo-Speech.cpp's `python3 convert_model.py {owner}/{repo} --outfile model.gguf \
         --outtype q8_0` and `llmman build` the GGUF (see docs/backends.md). Community GGUFs in \
         another layout, such as cstr/nemotron-3.5-asr-streaming-0.6b-GGUF (architecture \
         `nemotron`), are not read."
    )
}

/// Like [`select_gguf`], but when no quant is requested prefers the fast
/// `distilled` variant that diffusion repos ship next to the `dev` one.
pub fn select_diffusion_gguf(files: &[HfFile], tag: &str) -> Result<Vec<HfFile>> {
    // sidecars may be GGUFs too
    let files: Vec<HfFile> = files
        .iter()
        .filter(|f| !is_diffusion_sidecar(&basename_lower(&f.path)))
        .cloned()
        .collect();
    if tag.is_empty() || tag == "latest" {
        // one file per transformer: a split cannot be served
        let mut models = primary_ggufs(&files);
        models.retain(|f| matches!(parse_gguf_shard(&f.path), GgufName::Standalone));
        for pref in QUANT_PREFERENCE {
            let distilled = models
                .iter()
                .filter(|f| f.path.to_lowercase().contains("distilled"));
            if let Some(f) = find_quant(distilled, |f| &f.path, pref)
                .or_else(|| find_quant(&models, |f| &f.path, pref))
            {
                return Ok(vec![(*f).clone()]);
            }
        }
        // An unrecognized quant may still have a usable single-file transformer.
        if let Some(f) = models.into_iter().min_by_key(|f| f.size) {
            return Ok(vec![f.clone()]);
        }
    }
    select_gguf(&files, tag)
}

fn is_diffusion_sidecar(name: &str) -> bool {
    ["vae", "connector", "text_encoder", "embeddings"]
        .iter()
        .any(|k| name.contains(k))
}

/// Everything a diffusion transformer needs next to it.
pub struct DiffusionPlan {
    /// `(role, file)` from the same repo: `vae`, `audio_vae`, `text_proj`.
    pub sidecars: Vec<(&'static str, HfFile)>,
    /// The `image` / `video` / `audio` capabilities the sidecars enable.
    pub outputs: Vec<&'static str>,
    /// `owner/repo:quant` of the text encoder the family was trained with.
    pub text_encoder: Option<&'static str>,
    /// Sidecars the repo lacks, from the family's own repository:
    /// `(role, owner/repo, path)`.
    pub external: Vec<(&'static str, &'static str, &'static str)>,
}

/// The FLUX.2 VAE of the Apache-2.0 [klein] 4B repository (not gated; the 9B shares it).
const FLUX2_VAE: (&str, &str) = (
    "black-forest-labs/FLUX.2-klein-4B",
    "vae/diffusion_pytorch_model.safetensors",
);

/// The official Qwen-Image 2.1 repository's VAE (Diffusers layout, not gated).
const QWEN_IMAGE21_VAE: (&str, &str) = (
    "Qwen/Qwen-Image-2.1",
    "vae/diffusion_pytorch_model.safetensors",
);

/// The Qwen3-VL-8B vision tower Qwen-Image 2.1 reads reference images with.
const QWEN3_VL_VISION: (&str, &str) = ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf");

/// The official Z-Image-Turbo repository's FLUX.1 VAE (Diffusers layout, not gated).
const ZIMAGE_VAE: (&str, &str) = (
    "Tongyi-MAI/Z-Image-Turbo",
    "vae/diffusion_pytorch_model.safetensors",
);

/// An image family's official VAE (`(owner/repo, path)`) and a test for its
/// own VAE files.
struct FamilyVae {
    official: (&'static str, &'static str),
    same_family: fn(&str) -> bool,
}

/// See llama.cpp's `common_download_get_hf_plan` for the same resolution.
pub fn diffusion_plan(files: &[HfFile], model_path: &str) -> DiffusionPlan {
    let pick = |k| select_diffusion_sidecar(files, model_path, k);
    let candidates = [
        (
            "vae",
            pick("video_vae")
                .or_else(|| pick("_vae.").filter(|f| !f.path.to_lowercase().contains("audio_vae"))),
        ),
        ("audio_vae", pick("audio_vae")),
        ("text_proj", pick("embeddings_connectors")),
    ];
    let mut plan = DiffusionPlan {
        sidecars: Vec::new(),
        outputs: Vec::new(),
        text_encoder: diffusion_default_text_encoder(model_path),
        external: Vec::new(),
    };
    // the official VAE of an image family, and whether a file is that family's
    let family_vae = if is_zimage_file(model_path) {
        Some(FamilyVae {
            official: ZIMAGE_VAE,
            same_family: is_zimage_file,
        })
    } else if is_flux2_klein_file(model_path) {
        Some(FamilyVae {
            official: FLUX2_VAE,
            same_family: |p| {
                let name = basename_lower(p);
                ["flux2", "flux.2", "flux-2"]
                    .iter()
                    .any(|k| name.contains(k))
            },
        })
    } else if is_qwen_image21_file(model_path) {
        plan.external
            .push(("vision_encoder", QWEN3_VL_VISION.0, QWEN3_VL_VISION.1));
        Some(FamilyVae {
            official: QWEN_IMAGE21_VAE,
            same_family: is_qwen_image21_file,
        })
    } else {
        None
    };
    if let Some(FamilyVae {
        official: (repo, path),
        same_family,
    }) = family_vae
    {
        // images only; the VAE comes from the official repository unless the repo
        // has it, or a VAE of the same family (not another family's video VAE)
        let local = files
            .iter()
            .find(|f| f.kind == "file" && f.path == path)
            .cloned()
            .or_else(|| {
                // only this family's files compete for the VAE
                let own: Vec<HfFile> = files
                    .iter()
                    .filter(|f| same_family(&f.path))
                    .cloned()
                    .collect();
                select_diffusion_sidecar(&own, model_path, "vae")
            });
        match local {
            Some(file) => plan.sidecars.push(("vae", file)),
            None => plan.external.push(("vae", repo, path)),
        }
        plan.outputs.push("image");
        return plan;
    }
    for (role, file) in candidates {
        let Some(file) = file else { continue };
        match role {
            "vae" => plan.outputs.extend(["image", "video"]),
            "audio_vae" => plan.outputs.push("audio"),
            _ => {}
        }
        plan.sidecars.push((role, file));
    }
    plan
}

/// Media type and annotations of a sidecar layer.
pub fn sidecar_layer(mut d: oci::Descriptor, file: &HfFile, role: &str) -> oci::Descriptor {
    d.media_type = crate::sources::classify_file(&file.path).to_string();
    let name = file
        .path
        .rsplit('/')
        .next()
        .unwrap_or(&file.path)
        .to_string();
    d.annotations = Some(BTreeMap::from([
        (oci::ANNOTATION_FILEPATH.to_string(), name),
        (oci::ANNOTATION_ROLE.to_string(), role.to_string()),
    ]));
    d
}

/// The layer of a file taken from another repository: a GGUF (text encoder,
/// vision tower) keeps its GGUF media type, anything else is a [`sidecar_layer`].
pub fn borrowed_layer(mut d: oci::Descriptor, file: &HfFile, role: &str) -> oci::Descriptor {
    if !crate::modelpack::is_gguf_filename(&file.path) {
        return sidecar_layer(d, file, role);
    }
    let name = file.path.rsplit('/').next().unwrap_or(&file.path);
    d.annotations = Some(BTreeMap::from([
        (oci::ANNOTATION_FILEPATH.to_string(), name.to_string()),
        (oci::ANNOTATION_ROLE.to_string(), role.to_string()),
    ]));
    d
}

/// The layer of `path`, a file of the draft model stored with a model.
pub fn draft_layer(mut d: oci::Descriptor, path: &str) -> oci::Descriptor {
    d.media_type = crate::sources::classify_file(path).to_string();
    d.annotations = Some(BTreeMap::from([(
        oci::ANNOTATION_DRAFT.to_string(),
        path.to_string(),
    )]));
    d
}

/// The sidecar whose file name contains `keyword` and shares the longest
/// prefix with the chosen transformer's file name — so the `distilled`
/// VAE goes with the `distilled` transformer.
pub fn select_diffusion_sidecar(
    files: &[HfFile],
    model_path: &str,
    keyword: &str,
) -> Option<HfFile> {
    let model_name = basename_lower(model_path);
    let mut best: Option<(usize, &HfFile)> = None;
    for f in files.iter().filter(|f| f.kind == "file") {
        let name = basename_lower(&f.path);
        if !is_weights_file(&name) || !name.contains(keyword) {
            continue;
        }
        let common = name
            .bytes()
            .zip(model_name.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        if best.is_none_or(|(c, _)| common > c) {
            best = Some((common, f));
        }
    }
    best.map(|(_, f)| f.clone())
}

/// The text encoder repository a diffusion model family is trained with.
/// LTX-2.x uses Gemma 3 12B; LTX-2.5 needs a fine-tuned Gemma 4 that
/// ships with the model, so there is no generic default for it.
pub fn diffusion_default_text_encoder(model_path: &str) -> Option<&'static str> {
    let name = basename_lower(model_path);
    if is_zimage_file(model_path) {
        // Z-Image's text encoder is Qwen3-4B (its second-to-last hidden state)
        return Some("unsloth/Qwen3-4B-GGUF:Q8_0");
    }
    if is_flux2_klein_file(model_path) {
        // [klein] 4B reads Qwen3-4B, 9B Qwen3-8B
        return Some(if name.contains("9b") {
            "unsloth/Qwen3-8B-GGUF:Q8_0"
        } else {
            "unsloth/Qwen3-4B-GGUF:Q8_0"
        });
    }
    if is_qwen_image21_file(model_path) {
        // Qwen3-VL-8B's language model (its last hidden state)
        return Some("unsloth/Qwen3-VL-8B-Instruct-GGUF:Q8_0");
    }
    if name.contains("ltx-2.5") || name.contains("ltx-2-5") {
        return None;
    }
    if name.contains("ltx-2") || name.contains("ltx2") {
        return Some("ggml-org/gemma-3-12b-it-GGUF:Q4_K_M");
    }
    None
}

const MMPROJ_PREFERENCE: &[&str] = &["F16", "BF16", "F32"];

/// Returns the repo's multimodal projector file, if it has one.
pub fn select_mmproj(files: &[HfFile]) -> Option<HfFile> {
    let candidates: Vec<&HfFile> = files
        .iter()
        .filter(|f| {
            f.kind == "file"
                && f.path.to_lowercase().contains("mmproj")
                && crate::modelpack::is_gguf_filename(&f.path)
        })
        .collect();
    for pref in MMPROJ_PREFERENCE {
        for f in &candidates {
            let base = f.path.rsplit('/').next().unwrap_or(&f.path).to_uppercase();
            if let Some(stem) = crate::modelpack::strip_gguf_ext(&base) {
                if stem == *pref || stem.ends_with(&format!("-{pref}")) {
                    return Some((*f).clone());
                }
            }
        }
    }
    candidates.first().map(|f| (*f).clone())
}

/// The repo's root-level licence files ([`crate::sources::is_license_file`]).
pub fn select_license_files(files: &[HfFile]) -> Vec<HfFile> {
    files
        .iter()
        .filter(|f| {
            f.kind == "file" && !f.path.contains('/') && crate::sources::is_license_file(&f.path)
        })
        .cloned()
        .collect()
}

/// True for files that belong in a local non-GGUF model directory
/// (safetensors, PyTorch, or OpenVINO IR `.xml`/`.bin` files plus configs and
/// docs). A GGUF repo is selected by `select_gguf` in a separate pass, so GGUF
/// weights are not swept up here. `crate::sources::should_pack` is the wider
/// equivalent for sources that have no such second pass.
fn should_download_safetensors(path: &str) -> bool {
    let base = basename_lower(path);
    if base.starts_with('.') {
        return false;
    }
    if matches!(
        ext_of(&base),
        "safetensors"
            | "bin"
            | "pt"
            | "pth"
            | "xml"
            | "json"
            | "model"
            | "txt"
            | "tiktoken"
            | "jinja"
    ) {
        return true;
    }
    base == "readme.md" || crate::sources::is_license_file(&base)
}

/// The extension of a lowercase file name, or "".
fn ext_of(name: &str) -> &str {
    name.rsplit_once('.').map_or("", |(_, e)| e)
}

fn extension(path: &str) -> String {
    ext_of(&basename_lower(path)).to_string()
}

/// A `.bin`, `.pt` or `.pth` file (PyTorch pickle), by extension alone: the
/// Hub's listing says nothing else. `Deny` exempts an OpenVINO IR `.bin`.
fn is_pickle_weight(path: &str) -> bool {
    matches!(extension(path).as_str(), "bin" | "pt" | "pth")
}

/// `(index, count)` from a `-00001-of-00003` name suffix; `None` if unsharded.
type Shard = Option<(u32, u32)>;

/// A weight file's directory, format-neutral name (`pytorch_model` matches
/// `model`) and shard position.
fn weight_family(path: &str) -> (&str, String, Shard) {
    let name = basename_lower(path);
    let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
    let sharded = stem.rsplit_once("-of-").and_then(|(head, total)| {
        let (base, idx) = head.rsplit_once('-')?;
        Some((base, (idx.parse().ok()?, total.parse().ok()?)))
    });
    let (stem, shard) = match sharded {
        Some((base, shard)) => (base, Some(shard)),
        None => (stem, None),
    };
    let stem = stem.strip_prefix("pytorch_").unwrap_or(stem);
    (dirname(path), stem.to_string(), shard)
}

/// Filters `files` down to the plain files `should_download_safetensors`
/// accepts, ignoring directories. Pickle weights are dropped when a complete
/// safetensors set beside them replaces them, and any `.xml` file lacking a
/// sibling `.bin` in the same directory is dropped so stray `.xml` files are
/// not downloaded or stored as weights. Empty unless one is a weight file
/// (safetensors, bin, pt, pth): a README, configs or lone `.xml` is not a model.
pub fn select_downloadable_hf_files(files: &[HfFile]) -> Vec<HfFile> {
    select_downloadable_hf_files_with(files, PicklePolicy::Allow).unwrap_or_default()
}

/// [`select_downloadable_hf_files`] under a pickle policy. `Deny` also drops
/// every pickle weight and fails when that leaves no weights.
pub fn select_downloadable_hf_files_with(
    files: &[HfFile],
    pickle: PicklePolicy,
) -> Result<Vec<HfFile>> {
    let mut safetensors: HashMap<(&str, String), HashSet<Shard>> = HashMap::new();
    let candidates: Vec<&HfFile> = files
        .iter()
        .filter(|f| f.kind == "file" && should_download_safetensors(&f.path))
        .collect();
    for f in candidates
        .iter()
        .filter(|f| extension(&f.path) == "safetensors")
    {
        let (dir, stem, shard) = weight_family(&f.path);
        safetensors.entry((dir, stem)).or_default().insert(shard);
    }
    let replaced = |path: &str| {
        let (dir, stem, _) = weight_family(path);
        safetensors.get(&(dir, stem)).is_some_and(|set| {
            set.contains(&None)
                || set
                    .iter()
                    .flatten()
                    .any(|&(_, n)| n > 0 && (1..=n).all(|i| set.contains(&Some((i, n)))))
        })
    };
    let remaining: Vec<&HfFile> = candidates
        .into_iter()
        .filter(|f| !(is_pickle_weight(&f.path) && replaced(&f.path)))
        .collect();
    let keep = crate::modelpack::keep_paired_xml_paths(remaining.iter().map(|f| f.path.as_str()));
    let mut picked: Vec<HfFile> = remaining
        .into_iter()
        .filter(|f| keep.contains(f.path.as_str()))
        .cloned()
        .collect();
    let has_weights = |picked: &[HfFile]| {
        picked.iter().any(|f| {
            crate::sources::classify_file(&f.path) == oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
                && extension(&f.path) != "xml"
        })
    };
    if !has_weights(&picked) {
        return Ok(Vec::new());
    }
    if pickle == PicklePolicy::Deny {
        let ir_weights: HashSet<String> =
            crate::modelpack::openvino_paired_bin_paths(picked.iter().map(|f| f.path.as_str()))
                .into_iter()
                .map(str::to_owned)
                .collect();
        let is_pickle = |path: &str| is_pickle_weight(path) && !ir_weights.contains(path);
        let (pickled, safe): (Vec<HfFile>, Vec<HfFile>) =
            picked.into_iter().partition(|f| is_pickle(&f.path));
        picked = safe;
        if !pickled.is_empty() && !has_weights(&picked) {
            let names: Vec<&str> = pickled.iter().map(|f| f.path.as_str()).collect();
            anyhow::bail!(
                "its only weights are PyTorch pickle files ({}), which can run code when they \
                 are loaded, and [pull] pickle is \"deny\" (or LLMMAN_PULL_PICKLE=deny); \
                 pull a repository that has safetensors or GGUF weights, or set pickle = \
                 \"allow\"",
                names.join(", ")
            );
        }
    }
    Ok(picked)
}

/// ModelPack `config.format` for a non-GGUF HuggingFace repository's
/// downloadable files. Delegates to [`crate::modelpack::weight_format`] and
/// falls back to `"safetensors"` when no recognized weight format matches
/// (for example `.pt`/`.pth` or unpaired `.bin` repositories).
pub fn non_gguf_format(files: &[HfFile]) -> &'static str {
    crate::modelpack::weight_format(
        files
            .iter()
            .filter(|f| f.kind == "file")
            .map(|f| f.path.as_str()),
    )
    .unwrap_or("safetensors")
}

/// A Hugging Face reference `host/owner/repo[:tag][@revision]` taken apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRef {
    pub host: String,
    pub owner: String,
    pub repo: String,
    /// The quant (`Q4_K_M`) or `latest`; empty when the reference has none.
    pub tag: String,
    /// The branch, tag or commit after `@`.
    pub revision: Option<String>,
}

impl HfRef {
    /// The repository's model info at this reference's revision.
    pub async fn model_info(
        &self,
        client: &reqwest::Client,
        endpoint: &str,
        token: Option<&str>,
    ) -> Result<ModelInfo> {
        let revision = self.revision.as_deref();
        fetch_model_info_at(client, endpoint, &self.owner, &self.repo, revision, token).await
    }

    /// [`select_downloadable_hf_files_with`], naming the repository in an error.
    pub fn select_files(&self, files: &[HfFile], pickle: PicklePolicy) -> Result<Vec<HfFile>> {
        select_downloadable_hf_files_with(files, pickle)
            .with_context(|| format!("{}/{}", self.owner, self.repo))
    }
}

/// Splits a (possibly `:latest`-normalized) HF reference
/// "host/owner/repo[:tag][@revision]". An `@` suffix with a ':' is a digest,
/// which the Hub is not addressed by, and is refused.
pub fn parse_hf_ref(reference: &str) -> Result<HfRef> {
    let (reference_tag, revision) = match reference.split_once('@') {
        Some((_, suffix)) if suffix.contains(':') => anyhow::bail!(
            "invalid HuggingFace reference {reference:?}: {suffix:?} is a digest, and the Hub \
             is addressed by a revision (a branch, a tag or a commit sha)"
        ),
        Some((_, "")) => {
            anyhow::bail!("invalid HuggingFace reference {reference:?}: empty revision after '@'")
        }
        Some((name, suffix)) => (name, Some(suffix.to_string())),
        None => (reference, None),
    };
    let last_colon = reference_tag.rfind(':').map(|i| i as isize).unwrap_or(-1);
    let last_slash = reference_tag.rfind('/').map(|i| i as isize).unwrap_or(-1);
    let (rest, tag) = if last_colon > last_slash {
        (
            &reference_tag[..last_colon as usize],
            reference_tag[last_colon as usize + 1..].to_string(),
        )
    } else {
        (reference_tag, String::new())
    };
    let parts: Vec<&str> = rest.splitn(3, '/').collect();
    let [host, owner, repo] = parts[..] else {
        anyhow::bail!("invalid HuggingFace reference {reference:?}: expected host/owner/repo");
    };
    Ok(HfRef {
        host: host.to_string(),
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag,
        revision,
    })
}

#[allow(dead_code)]
pub type Annotations = BTreeMap<String, String>;

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: i64) -> HfFile {
        HfFile {
            path: path.to_string(),
            size,
            kind: "file".to_string(),
            lfs: None,
            xet_hash: None,
        }
    }

    #[test]
    fn a_tinyasr_pack_is_chosen_by_its_tag() {
        let files = [
            file("README.md", 1),
            file("models/en-ru-uk.tzf.gz", 30),
            file("models/silero_vad.onnx.gz", 1),
            file("models/ja.tzf.gz", 20),
        ];
        let pick = |tag| select_pack(&files, tag).unwrap().map(|f| f.path);
        assert_eq!(pick("ja").unwrap(), "models/ja.tzf.gz");
        assert_eq!(pick("EN-ru-UK").unwrap(), "models/en-ru-uk.tzf.gz");
        for (tag, says) in [
            ("", "as the tag"),
            ("latest", "as the tag"),
            ("en", "no TinyASR pack \"en\""),
        ] {
            let error = pick(tag).unwrap_err().to_string();
            assert!(
                error.contains(says) && error.contains("  en-ru-uk\n  ja\n"),
                "{error}"
            );
        }
        assert!(select_pack(&[file("model.Q4_K_M.gguf", 1)], "latest").is_none());
    }

    /// A Hub that answers every request with `status`; its endpoint.
    async fn hub_answering(status: u16) -> String {
        let status = axum::http::StatusCode::from_u16(status).unwrap();
        let app = axum::Router::new().fallback(move || async move { (status, "{}") });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://127.0.0.1:{port}/")
    }

    /// A 404, and an anonymous 401, mean "no such repository"; with a token
    /// a 401 is the token refused, and a 403 is a gated repository that does
    /// exist.
    #[tokio::test]
    async fn a_repo_the_hub_says_is_missing_is_marked_as_such() {
        let client = reqwest::Client::new();
        for (status, token, missing) in [
            (404, None, true),
            (404, Some("hf_token"), true),
            (401, None, true),
            (401, Some("hf_token"), false),
            (403, None, false),
            (500, None, false),
        ] {
            let endpoint = hub_answering(status).await;
            let err = fetch_model_info(&client, &endpoint, "owner", "repo", token)
                .await
                .unwrap_err();
            assert_eq!(
                crate::storage::oci::is_source_not_found(&err),
                missing,
                "HTTP {status}, token {token:?}"
            );
            // Marked or not, the message and the typed status are as before.
            let message = format!("{err:#}");
            assert!(
                message.starts_with("HF model info: GET http://127.0.0.1:")
                    && message.ends_with(&format!("/api/models/owner/repo: HTTP {status}")),
                "{message}"
            );
            assert_eq!(
                crate::hf::client::is_permanent(&err),
                matches!(status, 401 | 403 | 404),
                "HTTP {status}"
            );
        }
    }

    #[test]
    fn a_nemo_asr_repo_is_recognised_by_its_files_and_config() {
        let repo = vec![
            file("config.json", 1),
            file("processor_config.json", 1),
            file("model.safetensors", 2_500_000_000),
            file("nemotron-3.5-asr-streaming-0.6b.nemo", 2_300_000_000),
        ];
        assert!(may_be_nemo_asr_checkpoint(&repo));
        assert!(!may_be_nemo_asr_checkpoint(&[
            file("config.json", 1),
            file("model.safetensors", 5)
        ]));
        assert!(!may_be_nemo_asr_checkpoint(&repo[..3]));
        let cfg = |t: &str| serde_json::json!({"model_type": t});
        assert_eq!(
            nemo_asr_model_type(&cfg("nemotron3_5_asr")).as_deref(),
            Some("nemotron3_5_asr")
        );
        assert!(nemo_asr_model_type(&cfg("nemotron_asr_streaming")).is_some());
        assert!(nemo_asr_model_type(&cfg("llama")).is_none());
        assert!(nemo_asr_model_type(&serde_json::json!({})).is_none());
        let msg = nemo_asr_without_gguf("o", "r", "nemotron3_5_asr").to_string();
        assert!(
            msg.contains("convert_model.py o/r") && msg.contains("q8_0.gguf"),
            "{msg}"
        );
    }

    #[test]
    fn select_gguf_prefers_q4_k_m() {
        let files = vec![file("model-Q8_0.gguf", 100), file("model-Q4_K_M.gguf", 50)];
        let got = select_gguf(&files, "").unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].path, "model-Q4_K_M.gguf");
    }

    #[test]
    fn select_gguf_falls_back_to_smallest() {
        let files = vec![
            file("model-weird1.gguf", 100),
            file("model-weird2.gguf", 50),
        ];
        let got = select_gguf(&files, "").unwrap();
        assert_eq!(got[0].path, "model-weird2.gguf");
    }

    #[test]
    fn select_gguf_excludes_mmproj_and_imatrix() {
        let files = vec![
            file("mmproj-F16.gguf", 10),
            file("model.imatrix.gguf", 10),
            file("model-Q4_K_M.gguf", 50),
        ];
        let got = select_gguf(&files, "").unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].path, "model-Q4_K_M.gguf");
    }

    #[test]
    fn select_gguf_by_explicit_tag() {
        let files = vec![file("model-Q4_K_M.gguf", 50), file("model-Q8_0.gguf", 100)];
        let got = select_gguf(&files, "Q8_0").unwrap();
        assert_eq!(got[0].path, "model-Q8_0.gguf");
    }

    #[test]
    fn a_quant_is_not_matched_inside_a_longer_one() {
        let files = [
            file("m-BF16.gguf", 40),
            file("m-F16.gguf", 40),
            file("m-PQ2_0.gguf", 10),
            file("m-Q2_0.gguf", 20),
        ];
        for (tag, want) in [("Q2_0", 3), ("q2_0", 3), ("PQ2_0", 2), ("F16", 1)] {
            let got = select_gguf(&files, tag).unwrap();
            assert_eq!(got[0].path, files[want].path, "{tag}");
        }
        let err = select_gguf(&files[2..3], "Q2_0").unwrap_err().to_string();
        assert!(err.contains("m-PQ2_0.gguf"), "{err}");
        // Nor by the default order, which has Q8_0 but no PQ8_0.
        let files = [file("m-PQ8_0.gguf", 20), file("m-Q2_0.gguf", 10)];
        for select in [select_gguf, select_diffusion_gguf] {
            assert_eq!(select(&files, "").unwrap()[0].path, "m-Q2_0.gguf");
        }
        let files = [file("m-Q4_K_M_L.gguf", 20), file("m-Q4_K_M.gguf", 10)];
        for select in [select_gguf, select_diffusion_gguf] {
            assert_eq!(select(&files, "").unwrap()[0].path, "m-Q4_K_M.gguf");
        }
    }

    #[test]
    fn a_quant_is_a_whole_token_before_the_start_of_a_longer_one() {
        for (tag, paths, want) in [
            ("Q4_K", &["m-Q4_K_M.gguf", "m-Q4_K.gguf"][..], 1),
            (
                "Q4_K",
                &["m-IQ4_K.gguf", "m-Q4_K_M.gguf", "m-Q4_K_S.gguf"],
                1,
            ),
            ("Q4_K_XL", &["m-Q4_K_M.gguf", "m-UD-Q4_K_XL.gguf"], 1),
            ("UD-Q4_K_XL", &["m-Q4_K_XL.gguf", "m-UD-Q4_K_XL.gguf"], 1),
            ("Q8_0", &["m-Q8_0-mtp.gguf", "m-Q8_0.gguf"], 0),
            ("q4-k-m", &["m-Q4_K_S.gguf", "m-Q4_K_M.gguf"], 1),
            ("Q4_K", &["m-Q4-K-M.gguf", "m-Q4_K.gguf"], 1),
            ("Q8_0", &["m.pq8_0.gguf", "m.q8_0.gguf"], 1),
            ("Q8_0", &["m_PQ8_0.gguf", "m_Q8_0.gguf"], 1),
            ("F16", &["BF16/m-1-of-1.gguf", "F16/m-1-of-1.gguf"], 1),
            ("F16", &["m-BF16-1-of-1.gguf", "m-F16-1-of-1.gguf"], 1),
            ("m-Q8_0.gguf", &["m-PQ8_0.gguf", "m-Q8_0.gguf"], 1),
        ] {
            let files: Vec<HfFile> = paths.iter().map(|p| file(p, 10)).collect();
            let got = select_gguf(&files, tag).unwrap();
            assert_eq!(got[0].path, paths[want], "{tag}");
        }
    }

    #[test]
    fn malformed_shards_are_neither_split_members_nor_standalone_models() {
        let first = file("model-Q4_K_M-1-of-2.gguf", 10);
        for bad in [
            "model-Q4_K_M-+2-of-2.gguf",
            "model-Q4_K_M-2-OF-+2.GGUF",
            "model-Q4_K_M-1-of--2.gguf",
            "model-Q4_K_M-00001-of-4294967296.gguf",
            "model-Q4_K_M-4294967296-OF-2.GGUF_V2",
        ] {
            let bad = file(bad, 10);
            for files in [
                vec![first.clone(), bad.clone()],
                vec![bad.clone(), first.clone()],
                vec![bad.clone()],
            ] {
                for tag in ["Q4_K_M", ""] {
                    let err = select_gguf(&files, tag).unwrap_err();
                    assert!(err.to_string().contains("incomplete GGUF split"), "{err}");
                    if files.len() == 2 {
                        assert!(err.to_string().contains("found 1 of 2 shards"), "{err}");
                    }
                    assert!(!can_fall_back_to_weights(tag, &err));
                }
            }
        }
    }

    #[test]
    fn over_limit_shard_numbers_do_not_hide_a_usable_gguf() {
        let good = file("m-Q4_K_M.gguf", 20);
        for path in ["m-Q4_K_M-1-of-100000.gguf", "m-Q4_K_M-100000-OF-2.GGUF_V2"] {
            let bad = file(path, 10);
            for tag in ["", "Q4_K_M"] {
                let picked = select_gguf(&[bad.clone(), good.clone()], tag).unwrap();
                assert_eq!(picked[0].path, good.path);
                let err = select_gguf(std::slice::from_ref(&bad), tag).unwrap_err();
                assert!(!can_fall_back_to_weights(tag, &err));
            }
        }
    }

    #[test]
    fn diffusion_does_not_pick_a_malformed_shard_as_a_single_model() {
        let good = file("model-Q4_K_M.gguf", 20);
        for path in [
            "model-Q4_K_M-+1-of-2.gguf",
            "model-distilled-Q4_K_M-00001-of-4294967296.gguf",
        ] {
            let bad = file(path, 10);
            assert!(select_diffusion_gguf(std::slice::from_ref(&bad), "").is_err());
            let picked = select_diffusion_gguf(&[bad, good.clone()], "").unwrap();
            assert_eq!(picked[0].path, good.path);
        }
    }

    #[test]
    fn a_malformed_decoder_still_marks_its_audio_encoder_as_a_sidecar() {
        let encoder = file("audio/m-+v2-Encoder-F16.gguf", 5);
        for suffix in ["+1-of-2", "1-of-+2", "1-OF--2", "1-of-4294967296"] {
            let decoder = file(&format!("audio/M-+v2-Q4_K_M-{suffix}.gguf"), 10);
            let pair = [encoder.clone(), decoder];
            for tag in ["", "F16", "Q4_K_M"] {
                let err = select_gguf(&pair, tag).unwrap_err();
                assert!(err.to_string().contains("incomplete GGUF split"), "{err}");
            }
        }
        let other = file("elsewhere/m-+v2-Q4_K_M-+1-of-2.gguf", 10);
        let picked = select_gguf(&[encoder.clone(), other], "").unwrap();
        assert_eq!(picked[0].path, encoder.path);
    }

    #[test]
    fn diffusion_fallback_skips_a_smaller_paired_audio_encoder() {
        let model = file("ltx-2-BF16.gguf", 20);
        let encoder = file("ltx-2-Encoder-F16.gguf", 5);
        let files = [encoder.clone(), model.clone()];
        for tag in ["", "latest"] {
            let picked = select_diffusion_gguf(&files, tag).unwrap();
            assert_eq!(picked[0].path, model.path);
        }
        // An encoder in a different directory can be a standalone model.
        let other = file("other/ltx-2-BF16.gguf", 20);
        let picked = select_diffusion_gguf(&[encoder.clone(), other], "").unwrap();
        assert_eq!(picked[0].path, encoder.path);
    }

    #[test]
    fn diffusion_checks_for_a_decoder_before_excluding_shards() {
        let files = [
            file("ltx-2-Encoder-F16.gguf", 5),
            file("ltx-2-BF16-1-of-2.gguf", 10),
            file("ltx-2-BF16-2-of-2.gguf", 10),
        ];
        for tag in ["", "latest"] {
            let err = select_diffusion_gguf(&files[..2], tag).unwrap_err();
            assert!(err.to_string().contains("incomplete GGUF split"), "{err}");
            assert_eq!(select_diffusion_gguf(&files, tag).unwrap().len(), 2);
        }
    }

    #[test]
    fn paired_encoder_with_a_trailing_separator_on_the_split_prefix() {
        let files = [
            file("m-Q4_K_M--1-of-2.gguf", 10),
            file("m-Q4_K_M--2-of-2.gguf", 10),
            file("m-Encoder-F16.gguf", 5),
        ];
        for tag in ["", "latest"] {
            let picked = select_diffusion_gguf(&files, tag).unwrap();
            assert_eq!(picked[0].path, files[0].path);
            assert_eq!(picked.len(), 2);
            assert_eq!(
                select_audio_encoder(&files, &picked[0]).unwrap().path,
                files[2].path
            );
        }
    }

    #[test]
    fn default_diffusion_fallback_prefers_a_standalone_transformer() {
        let files = [
            file("model-BF16-1-of-2.gguf", 1),
            file("model-BF16-2-of-2.gguf", 2),
            file("model-custom.gguf", 10),
        ];
        for tag in ["", "latest"] {
            let picked = select_diffusion_gguf(&files, tag).unwrap();
            assert_eq!(picked.len(), 1);
            assert_eq!(picked[0].path, files[2].path);
            assert_eq!(select_diffusion_gguf(&files[..2], tag).unwrap().len(), 2);
        }
        assert_eq!(select_diffusion_gguf(&files, "BF16").unwrap().len(), 2);
    }

    #[test]
    fn a_plus_in_the_model_name_does_not_disqualify_a_split() {
        let files = [
            file("model-+v2-Q4_K_M-2-of-2.gguf", 10),
            file("model-+v2-Q4_K_M-1-of-2.gguf", 10),
        ];
        assert_eq!(select_gguf(&files, "").unwrap().len(), 2);
    }

    #[test]
    fn select_gguf_returns_every_shard_of_a_split_in_order() {
        let files = vec![
            file("model-Q4_K_M-00002-of-00003.gguf", 10),
            file("model-Q4_K_M-00001-of-00003.gguf", 10),
            file("model-Q4_K_M-00003-of-00003.gguf", 10),
            file("model-Q8_0-00001-of-00002.gguf", 10),
        ];
        let got = select_gguf(&files, "Q4_K_M").unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].path, "model-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(got[1].path, "model-Q4_K_M-00002-of-00003.gguf");
        assert_eq!(got[2].path, "model-Q4_K_M-00003-of-00003.gguf");
    }

    #[test]
    fn select_gguf_names_the_out_of_range_shard_even_when_the_count_matches() {
        for bad in [
            "m-Q4_K_M-00000-of-00002.gguf",
            "m-Q4_K_M-00003-of-00002.gguf",
        ] {
            let mut files = vec![file("m-Q4_K_M-00001-of-00002.gguf", 10), file(bad, 10)];
            let err = select_gguf(&files, "Q4_K_M").unwrap_err();
            assert!(err.to_string().contains(bad), "{err}");

            files.push(file("m-Q4_K_M-00002-of-00002.gguf", 10));
            let err = select_gguf(&files, "").unwrap_err();
            assert!(err.to_string().contains(bad), "{err}");
        }
    }

    #[test]
    fn select_gguf_errors_on_no_gguf_files() {
        let files = vec![file("config.json", 10)];
        assert!(select_gguf(&files, "").is_err());
    }

    fn transcribe_repo() -> Vec<HfFile> {
        vec![
            file(
                "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf",
                1_149_498_560,
            ),
            file(
                "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf",
                1_670_410_080,
            ),
            file(
                "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf",
                19_678_656_672,
            ),
            file(
                "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4.gguf",
                19_678_656_416,
            ),
        ]
    }

    #[test]
    fn select_gguf_skips_dflash_draft_and_prefers_iq4_nl() {
        let got = select_gguf(&transcribe_repo(), "").unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(
            got[0].path,
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf"
        );
    }

    #[test]
    fn select_gguf_explicit_tag_still_picks_nvfp4() {
        let got = select_gguf(&transcribe_repo(), "NVFP4").unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(
            got[0].path,
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4.gguf"
        );
    }

    #[test]
    fn select_gguf_errors_when_only_a_dflash_draft() {
        let files = vec![file(
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf",
            1_149_498_560,
        )];
        let err = select_gguf(&files, "").unwrap_err();
        assert!(err.to_string().contains("no GGUF model files"), "{err:#}");
    }

    #[test]
    fn select_gguf_takes_a_draft_only_for_a_tag_that_says_so() {
        let files = vec![
            file("M-30B-Q4_K_M.gguf", 100),
            file("dflash-M-30B-BF16.gguf", 20),
            file("dflash-M-30B-Q8_0.gguf", 10),
        ];
        let got = |tag| select_gguf(&files, tag).unwrap()[0].path.clone();
        assert_eq!(got(""), "M-30B-Q4_K_M.gguf");
        assert_eq!(got("dflash"), "dflash-M-30B-Q8_0.gguf");
        assert_eq!(got("DFlash-BF16"), "dflash-M-30B-BF16.gguf");
        assert!(select_gguf(&files, "dflash-Q4_K_M").is_err());
        assert!(select_gguf(&files[..1], "dflash").is_err());

        let files = vec![
            file("dflash-M-30B-BF16.gguf", 20),
            file("dflash-M-30B-imatrix.gguf", 5),
            file("dflash-M-30B-mmproj.gguf", 5),
        ];
        let picked = select_gguf(&files, "dflash").unwrap();
        assert_eq!(picked[0].path, "dflash-M-30B-BF16.gguf");
    }

    #[test]
    fn a_draft_beside_the_model_is_bundled_with_it() {
        let files = vec![
            file("M-30B-Q4_K_M-00001-of-00002.gguf", 60),
            file("M-30B-Q4_K_M-00002-of-00002.gguf", 40),
            file("M-30B-Q8_0.gguf", 200),
            file("dflash-M-30B-BF16.gguf", 20),
            file("dflash-M-30B-Q4_K_M.gguf", 5),
            file("mmproj-dflash-M-30B-F16.gguf", 1),
        ];
        let got = |tag| select_bundled_draft(&files, tag).map(|f| f.path);
        for tag in ["", "Q8_0"] {
            assert_eq!(got(tag).as_deref(), Some("dflash-M-30B-Q4_K_M.gguf"));
        }
        // The draft is asked for as the model.
        assert_eq!(got("dflash"), None);
        assert!(select_bundled_draft(&files[..3], "").is_none());
        // What the tag selects is the same with a draft as without.
        let paths = |files: &[HfFile]| -> Vec<String> {
            let selected = select_gguf(files, "Q4_K_M").unwrap();
            selected.into_iter().map(|f| f.path).collect()
        };
        assert_eq!(paths(&files), paths(&files[..3]));
    }

    #[test]
    fn select_gguf_prefers_iq4_nl_then_iq4_xs_over_smallest() {
        let files = vec![
            file("model-IQ2_XS.gguf", 10),
            file("model-IQ4_XS.gguf", 40),
            file("model-IQ4_NL.gguf", 45),
        ];
        assert_eq!(
            select_gguf(&files, "").unwrap()[0].path,
            "model-IQ4_NL.gguf"
        );
        assert_eq!(
            select_gguf(&files[..2], "").unwrap()[0].path,
            "model-IQ4_XS.gguf"
        );
    }

    #[test]
    fn select_audio_encoder_pairs_each_decoder_with_the_shared_encoder() {
        let files = transcribe_repo();
        let encoder = "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf";
        for decoder in [
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf",
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4.gguf",
        ] {
            let primary = files.iter().find(|f| f.path == decoder).unwrap();
            assert_eq!(select_audio_encoder(&files, primary).unwrap().path, encoder);
        }
    }

    #[test]
    fn select_gguf_never_picks_a_paired_audio_encoder() {
        let files = transcribe_repo();
        let err = select_gguf(&files, "F16").unwrap_err();
        assert!(!err.to_string().contains("Encoder-F16"), "{err:#}");
    }

    #[test]
    fn select_speculative_draft_finds_the_dflash_file_beside_a_paired_decoder() {
        let stem = "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B";
        let files = vec![
            file(&format!("{stem}-IQ4_NL.gguf"), 1),
            file(&format!("{stem}-NVFP4.gguf"), 1),
            file(&format!("{stem}-Encoder-F16.gguf"), 1),
            file(&format!("{stem}-DFlash2-BF16.gguf"), 1),
        ];
        let enc = select_audio_encoder(&files, &files[0]).unwrap();
        for primary in &files[..2] {
            let draft = select_speculative_draft(&files, primary, &enc).unwrap();
            assert_eq!(draft.path, format!("{stem}-DFlash2-BF16.gguf"));
        }
        let without: Vec<_> = files[..3].to_vec();
        assert!(select_speculative_draft(&without, &files[0], &enc).is_none());
        let elsewhere = vec![
            files[0].clone(),
            files[2].clone(),
            file(&format!("sub/{stem}-DFlash2-BF16.gguf"), 1),
        ];
        assert!(select_speculative_draft(&elsewhere, &files[0], &enc).is_none());
        let other = file("Other-Q4_K_M.gguf", 1);
        assert!(select_speculative_draft(&files, &other, &enc).is_none());
    }

    #[test]
    fn select_audio_encoder_leaves_every_other_repo_alone() {
        let t5 = vec![
            file("t5-xxl-encoder-F16.gguf", 40),
            file("t5-xxl-encoder-Q8_0.gguf", 20),
        ];
        let got = select_gguf(&t5, "").unwrap();
        assert_eq!(got[0].path, "t5-xxl-encoder-Q8_0.gguf");
        assert!(select_audio_encoder(&t5, &got[0]).is_none());
        assert_eq!(
            select_gguf(&t5, "F16").unwrap()[0].path,
            "t5-xxl-encoder-F16.gguf"
        );
        let other = vec![
            file("model-Q4_K_M.gguf", 10),
            file("other-Encoder-F16.gguf", 5),
            file("sub/model-Encoder-F16.gguf", 5),
        ];
        assert!(select_audio_encoder(&other, &other[0]).is_none());
        assert_eq!(
            select_gguf(&other, "").unwrap()[0].path,
            "model-Q4_K_M.gguf"
        );
        assert!(
            select_audio_encoder(&[file("m-Q4_K_M.gguf", 1)], &file("m-Q4_K_M.gguf", 1)).is_none()
        );
    }

    #[test]
    fn select_audio_encoder_needs_the_decoders_full_stem() {
        let files = vec![
            file("m-Encoder-F16.gguf", 5),
            file("m-v2-Encoder-F16.gguf", 5),
            file("m-v2-IQ4_NL.gguf", 20),
            file("m-Q4_K_M.gguf", 20),
        ];
        let pair = |decoder: &str| {
            let primary = files.iter().find(|f| f.path == decoder).unwrap();
            select_audio_encoder(&files, primary).map(|f| f.path)
        };
        assert_eq!(
            pair("m-v2-IQ4_NL.gguf").as_deref(),
            Some("m-v2-Encoder-F16.gguf")
        );
        assert_eq!(pair("m-Q4_K_M.gguf").as_deref(), Some("m-Encoder-F16.gguf"));
        let lone = [file("m-Encoder-F16.gguf", 5), file("m-v2-IQ4_NL.gguf", 20)];
        assert!(select_audio_encoder(&lone, &lone[1]).is_none());
        let reversed: Vec<HfFile> = files.iter().rev().cloned().collect();
        assert_eq!(
            select_audio_encoder(&reversed, &files[2]).unwrap().path,
            "m-v2-Encoder-F16.gguf"
        );
    }

    #[test]
    fn select_audio_encoder_pairs_a_split_decoder_and_an_explicit_tag() {
        let files = vec![
            file("m-Encoder-F16.gguf", 5),
            file("m-v2-Encoder-F16.gguf", 5),
            file("m-v2-IQ4_NL-00001-of-00002.gguf", 10),
            file("m-v2-IQ4_NL-00002-of-00002.gguf", 10),
            file("m-v2-NVFP4.gguf", 20),
        ];
        let split = select_gguf(&files, "").unwrap();
        assert_eq!(split.len(), 2);
        assert_eq!(
            select_audio_encoder(&files, &split[0]).unwrap().path,
            "m-v2-Encoder-F16.gguf"
        );
        let tagged = select_gguf(&files, "NVFP4").unwrap();
        assert_eq!(tagged[0].path, "m-v2-NVFP4.gguf");
        assert_eq!(
            select_audio_encoder(&files, &tagged[0]).unwrap().path,
            "m-v2-Encoder-F16.gguf"
        );
        let repo = transcribe_repo();
        let nvfp4 = select_gguf(&repo, "nvfp4").unwrap();
        assert_eq!(
            select_audio_encoder(&repo, &nvfp4[0]).unwrap().path,
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf"
        );
    }

    #[test]
    fn select_mmproj_prefers_f16() {
        let files = vec![file("mmproj-BF16.gguf", 10), file("mmproj-F16.gguf", 10)];
        assert_eq!(select_mmproj(&files).unwrap().path, "mmproj-F16.gguf");
    }

    #[test]
    fn select_mmproj_absent_returns_none() {
        assert!(select_mmproj(&[file("model.gguf", 10)]).is_none());
    }

    #[test]
    fn both_paths_take_the_same_root_license_files() {
        let names = [
            "license",
            "LICENSE.md",
            "Licence.txt",
            "NOTICE",
            "USE_POLICY.md",
            "USAGE_POLICY",
        ];
        let mut files: Vec<HfFile> = names.iter().map(|n| file(n, 10)).collect();
        files.push(file("LICENSE.png", 10));
        files.push(file("NOTICES.md", 10));
        files.push(file("model.safetensors", 10));
        let paths =
            |picked: Vec<HfFile>| -> Vec<String> { picked.into_iter().map(|f| f.path).collect() };
        assert_eq!(paths(select_license_files(&files)), names);
        let mut picked = paths(select_downloadable_hf_files(&files));
        assert_eq!(picked.pop().as_deref(), Some("model.safetensors"));
        assert_eq!(picked, names);
        assert!(select_license_files(&[file("vision/LICENSE", 10)]).is_empty());
    }

    #[test]
    fn normalize_spdx_license_maps_known_slugs() {
        assert_eq!(
            normalize_spdx_license("apache-2.0"),
            Some("Apache-2.0".to_string())
        );
        assert_eq!(normalize_spdx_license("other"), None);
        assert_eq!(normalize_spdx_license("unknown"), None);
        assert_eq!(
            normalize_spdx_license("some-custom-license"),
            Some("some-custom-license".to_string())
        );
    }

    fn hf_ref(host: &str, tag: &str, revision: Option<&str>) -> HfRef {
        HfRef {
            host: host.to_string(),
            owner: "o".to_string(),
            repo: "r".to_string(),
            tag: tag.to_string(),
            revision: revision.map(str::to_string),
        }
    }

    #[test]
    fn parse_hf_ref_splits_host_owner_repo_tag() {
        assert_eq!(
            parse_hf_ref("huggingface.co/o/r:Q4_K_M").unwrap(),
            hf_ref("huggingface.co", "Q4_K_M", None)
        );
        assert_eq!(
            parse_hf_ref("huggingface.co/o/r").unwrap(),
            hf_ref("huggingface.co", "", None)
        );
    }

    #[test]
    fn parse_hf_ref_reads_the_revision_after_the_tag() {
        for (reference, tag, revision) in [
            ("hf.co/o/r@main", "", "main"),
            ("hf.co/o/r:Q4_K_M@main", "Q4_K_M", "main"),
            ("huggingface.co/o/r:latest@v1.0", "latest", "v1.0"),
        ] {
            let host = reference.split('/').next().unwrap();
            assert_eq!(
                parse_hf_ref(reference).unwrap(),
                hf_ref(host, tag, Some(revision))
            );
        }
        for reference in ["hf.co/o/r:latest@sha256:abc", "hf.co/o/r:latest@"] {
            assert!(parse_hf_ref(reference).is_err(), "{reference}");
        }
    }

    #[test]
    fn parse_hf_ref_rejects_malformed_ref() {
        assert!(parse_hf_ref("not-enough-parts").is_err());
    }

    fn picked_under(files: &[&str], pickle: PicklePolicy) -> Result<Vec<String>> {
        let files: Vec<HfFile> = files.iter().map(|p| file(p, 1)).collect();
        select_downloadable_hf_files_with(&files, pickle)
            .map(|picked| picked.into_iter().map(|f| f.path).collect())
    }

    #[test]
    fn pickle_deny_drops_every_pickle_file_beside_safe_weights() {
        let repo = [
            "config.json",
            "model-00001-of-00002.safetensors",
            "pytorch_model-00001-of-00002.bin",
            "training_args.bin",
            "optimizer.pt",
        ];
        assert_eq!(
            picked_under(&repo, PicklePolicy::Allow).unwrap().len(),
            repo.len()
        );
        assert_eq!(
            picked_under(&repo, PicklePolicy::Deny).unwrap(),
            ["config.json", "model-00001-of-00002.safetensors"]
        );
    }

    #[test]
    fn pickle_deny_refuses_a_repository_whose_only_weights_are_pickle() {
        for repo in [&["config.json", "pytorch_model.bin"][..], &["model.pth"]] {
            let err = picked_under(repo, PicklePolicy::Deny)
                .unwrap_err()
                .to_string();
            assert!(err.contains("[pull] pickle") && err.contains(repo[repo.len() - 1]));
            assert!(!picked_under(repo, PicklePolicy::Allow).unwrap().is_empty());
        }
    }

    #[test]
    fn pickle_deny_keeps_openvino_pairs_and_empty_selections() {
        let ir = ["config.json", "openvino_model.xml", "openvino_model.bin"];
        assert_eq!(picked_under(&ir, PicklePolicy::Deny).unwrap(), ir);
        assert_eq!(
            picked_under(&["m.xml", "m.bin", "training_args.bin"], PicklePolicy::Deny).unwrap(),
            ["m.xml", "m.bin"]
        );
        // A `.bin` with no `.xml` of its own name is not IR.
        assert!(picked_under(&["a/m.xml", "b/m.bin"], PicklePolicy::Deny).is_err());
        // No weights at all stays the old empty answer.
        assert!(picked_under(&["README.md"], PicklePolicy::Deny)
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_pinned_model_info_asks_for_the_revision_and_needs_a_full_commit() {
        const SHA: &str = "7ae557604adf67be50417f59c2c2f167def9a775";
        let json = |sha: &str| format!("{{\"sha\":\"{sha}\"}}").into_bytes();
        let (endpoint, seen) = super::super::mock_routes(vec![
            // The revision is encoded into one path segment.
            ("/api/models/o/r/revision/feat%2Fx".to_string(), json(SHA)),
            ("/api/models/o/r/revision/v1".to_string(), json("main")),
            ("/api/models/o/r/revision/v2".to_string(), b"{}".to_vec()),
        ])
        .await;
        let client = reqwest::Client::new();
        let at = |revision: &'static str| {
            fetch_model_info_at(&client, &endpoint, "o", "r", Some(revision), None)
        };

        assert_eq!(at("feat/x").await.unwrap().sha(), SHA);
        // Anything but a full commit sha is no pin, even if the Hub says 200.
        for revision in ["v1", "v2"] {
            let err = at(revision).await.unwrap_err().to_string();
            assert!(err.contains("which commit"), "{err}");
        }
        let err = at("a?b#c").await.unwrap_err();
        assert!(crate::storage::oci::is_source_not_found(&err), "{err:#}");
        assert_eq!(
            seen.lock().unwrap().last().unwrap(),
            "/api/models/o/r/revision/a%3Fb%23c"
        );
    }

    #[test]
    fn pickle_weights_are_skipped_only_beside_safetensors() {
        let picked = |files: &[&str]| -> Vec<String> {
            let files: Vec<HfFile> = files.iter().map(|p| file(p, 1)).collect();
            select_downloadable_hf_files(&files)
                .into_iter()
                .map(|f| f.path)
                .collect()
        };
        assert_eq!(
            picked(&["config.json", "model.safetensors", "pytorch_model.bin"]),
            ["config.json", "model.safetensors"]
        );
        assert_eq!(
            picked(&[
                "model_index.json",
                "transformer/diffusion_pytorch_model.safetensors",
                "transformer/diffusion_pytorch_model.bin",
                "text_encoder/pytorch_model.bin",
            ]),
            [
                "model_index.json",
                "transformer/diffusion_pytorch_model.safetensors",
                "text_encoder/pytorch_model.bin",
            ]
        );
        assert_eq!(
            picked(&["config.json", "pytorch_model.bin"]),
            ["config.json", "pytorch_model.bin"]
        );
        let adapter = [
            "adapter_model.safetensors",
            "pytorch_model.bin.index.json",
            "pytorch_model-00001-of-00002.bin",
            "pytorch_model-00002-of-00002.bin",
        ];
        assert_eq!(picked(&adapter), adapter);
        assert_eq!(
            picked(&[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "pytorch_model-00001-of-00002.bin",
                "pytorch_model-00002-of-00002.bin",
            ]),
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ]
        );
        let partial = [
            "model-00001-of-00002.safetensors",
            "pytorch_model-00001-of-00002.bin",
            "pytorch_model-00002-of-00002.bin",
        ];
        assert_eq!(picked(&partial), partial);
        let duplicate_index = [
            "model-00001-of-00002.safetensors",
            "pytorch_model-00001-of-00002.safetensors",
            "pytorch_model-00001-of-00002.bin",
            "pytorch_model-00002-of-00002.bin",
        ];
        assert_eq!(picked(&duplicate_index), duplicate_index);
        assert_eq!(
            picked(&["config.json", "model.safetensors", "model.bin", "model.xml"]),
            ["config.json", "model.safetensors"]
        );
    }

    #[test]
    fn openvino_ir_xml_is_selected_classified_as_weight_and_typed_openvino() {
        assert_eq!(
            crate::sources::classify_file("openvino_model.xml"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );
        assert_eq!(
            crate::sources::classify_file("fp16/OPENVINO_MODEL.XML"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );

        let ov_files = vec![
            file("openvino_model.xml", 128),
            file("openvino_model.bin", 4096),
            file("fp16/openvino_tokenizer.XML", 64),
            file("fp16/openvino_tokenizer.BIN", 512),
            file("stray.xml", 32),
            file("a/split.xml", 32),
            file("b/split.bin", 64),
            file("Case.xml", 32),
            file("case.bin", 64),
            file("../escape.xml", 32),
            file("../escape.bin", 64),
            file("dir_only.xml", 32),
            HfFile {
                path: "dir_only.bin".to_string(),
                size: 0,
                kind: "directory".to_string(),
                lfs: None,
                xet_hash: None,
            },
            file("config.json", 32),
            file("README.md", 16),
            file(".hidden.xml", 8),
            file("xml", 8),
            HfFile {
                path: "openvino.xml".to_string(),
                size: 0,
                kind: "directory".to_string(),
                lfs: None,
                xet_hash: None,
            },
        ];
        let picked = select_downloadable_hf_files(&ov_files);
        let paths: Vec<&str> = picked.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "openvino_model.xml",
                "openvino_model.bin",
                "fp16/openvino_tokenizer.XML",
                "fp16/openvino_tokenizer.BIN",
                "b/split.bin",
                "case.bin",
                "../escape.bin",
                "config.json",
                "README.md",
            ]
        );
        assert_eq!(non_gguf_format(&picked), "openvino");

        // Safetensors takes precedence over OpenVINO IR; .pt/.pth do not shadow
        // an OpenVINO IR pair, and non-recognized repos fall back to safetensors.
        let mut mixed = picked.clone();
        mixed.push(file("model.safetensors", 8192));
        assert_eq!(non_gguf_format(&mixed), "safetensors");

        let mut ov_with_pt = picked.clone();
        ov_with_pt.push(file("weights.pt", 64));
        assert_eq!(non_gguf_format(&ov_with_pt), "openvino");

        assert_eq!(
            non_gguf_format(&[file("weights.pt", 1), file("config.json", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file("openvino_model.xml", 1), file("config.json", 1)]),
            "safetensors"
        );
        // An unpaired `.xml` without weight bytes (`.bin`/`.safetensors`/`.pt`/`.pth`)
        // does not satisfy the weight-presence guard in select_downloadable_hf_files.
        assert!(select_downloadable_hf_files(&[
            file("README.md", 1),
            file("config.json", 1),
            file("openvino_model.xml", 1),
        ])
        .is_empty());

        // Non-file entries are excluded before delegating to modelpack::weight_format.
        let mut dir_entry = file("FP16/Model.bin", 1);
        dir_entry.kind = "directory".to_string();
        assert_eq!(
            non_gguf_format(&[file("FP16/Model.xml", 1), dir_entry]),
            "safetensors"
        );
    }

    fn ltx_repo() -> Vec<HfFile> {
        vec![
            file("README.md", 10),
            file("ltx-2.3-22b-dev-Q4_K_M.gguf", 14),
            file("ltx-2.3-22b-dev-Q8_0.gguf", 22),
            file("distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", 14),
            file("distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf", 14),
            file("vae/ltx-2.3-22b-dev_video_vae.safetensors", 1),
            file("vae/ltx-2.3-22b-distilled_video_vae.safetensors", 1),
            file("vae/ltx-2.3-22b-dev_audio_vae.safetensors", 1),
            file("vae/ltx-2.3-22b-distilled_audio_vae.safetensors", 1),
            file(
                "text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
                2,
            ),
            file(
                "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
                2,
            ),
        ]
    }

    #[test]
    fn diffusion_repo_is_detected_by_its_sidecars() {
        assert!(is_diffusion_repo(&ltx_repo()));
        assert!(!is_diffusion_repo(&[
            file("model-Q4_K_M.gguf", 1),
            file("mmproj-F16.gguf", 1)
        ]));
    }

    #[test]
    fn diffusion_gguf_prefers_distilled_without_a_tag() {
        let picked = select_diffusion_gguf(&ltx_repo(), "").unwrap();
        assert_eq!(picked.len(), 1);
        assert!(picked[0].path.contains("distilled"), "{}", picked[0].path);
        assert!(picked[0].path.contains("Q4_K_M"));
        // an explicit tag still wins
        let dev = select_diffusion_gguf(&ltx_repo(), "dev-Q8_0").unwrap();
        assert_eq!(dev[0].path, "ltx-2.3-22b-dev-Q8_0.gguf");
    }

    #[test]
    fn diffusion_sidecars_follow_the_transformer_variant() {
        let files = ltx_repo();
        let model = "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf";
        let vae = select_diffusion_sidecar(&files, model, "video_vae").unwrap();
        assert_eq!(vae.path, "vae/ltx-2.3-22b-distilled_video_vae.safetensors");
        let conn = select_diffusion_sidecar(&files, model, "embeddings_connectors").unwrap();
        assert_eq!(
            conn.path,
            "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors"
        );
        let dev_vae =
            select_diffusion_sidecar(&files, "ltx-2.3-22b-dev-Q8_0.gguf", "audio_vae").unwrap();
        assert_eq!(dev_vae.path, "vae/ltx-2.3-22b-dev_audio_vae.safetensors");
        assert!(select_diffusion_sidecar(&files, model, "nothing").is_none());
    }

    fn zimage_repo() -> Vec<HfFile> {
        vec![
            file("README.md", 1),
            file("z-image-turbo-BF16.gguf", 3),
            file("z-image-turbo-Q4_K_M.gguf", 2),
            file("z-image-turbo-Q8_0.gguf", 2),
        ]
    }

    #[test]
    fn zimage_repo_is_a_diffusion_repo_without_sidecars() {
        let files = zimage_repo();
        assert!(is_diffusion_repo(&files));
        let picked = select_diffusion_gguf(&files, "Q8_0").unwrap();
        assert_eq!(picked[0].path, "z-image-turbo-Q8_0.gguf");
        let plan = diffusion_plan(&files, &picked[0].path);
        assert!(plan.sidecars.is_empty());
        assert_eq!(plan.outputs, ["image"]);
        assert_eq!(plan.text_encoder, Some("unsloth/Qwen3-4B-GGUF:Q8_0"));
        assert_eq!(
            plan.external,
            [(
                "vae",
                "Tongyi-MAI/Z-Image-Turbo",
                "vae/diffusion_pytorch_model.safetensors"
            )]
        );
        // a repo that ships its own VAE keeps it
        let mut with_vae = files.clone();
        with_vae.push(file("z-image-turbo_vae.safetensors", 1));
        let plan = diffusion_plan(&with_vae, "z-image-turbo-Q8_0.gguf");
        assert_eq!(plan.sidecars.len(), 1);
        assert!(plan.external.is_empty());
    }

    #[test]
    fn flux2_klein_repo_gets_its_text_encoder_and_vae() {
        let files = vec![
            file("flux-2-klein-9b-Q4_K_M.gguf", 2),
            file("flux-2-klein-9b-Q8_0.gguf", 3),
        ];
        assert!(is_diffusion_repo(&files));
        let plan = diffusion_plan(&files, "flux-2-klein-9b-Q8_0.gguf");
        // another family's VAE in the listing is not FLUX.2's
        let mut with_video_vae = files.clone();
        with_video_vae.push(file("ltx-2.3-video_vae.safetensors", 1));
        assert_eq!(
            diffusion_plan(&with_video_vae, "flux-2-klein-9b-Q8_0.gguf").external,
            plan.external
        );
        // ... even next to FLUX.2's own
        with_video_vae.push(file("flux2_vae.safetensors", 1));
        let both = diffusion_plan(&with_video_vae, "flux-2-klein-9b-Q8_0.gguf");
        assert!(both.external.is_empty());
        assert_eq!(both.sidecars[0].1.path, "flux2_vae.safetensors");
        // the official file in the repo itself is used as is
        let mut with_vae = files.clone();
        with_vae.push(file("vae/diffusion_pytorch_model.safetensors", 1));
        let local = diffusion_plan(&with_vae, "flux-2-klein-9b-Q8_0.gguf");
        assert!(local.external.is_empty() && local.sidecars.len() == 1);
        assert_eq!(plan.outputs, ["image"]);
        assert_eq!(plan.text_encoder, Some("unsloth/Qwen3-8B-GGUF:Q8_0"));
        assert_eq!(
            plan.external,
            [(
                "vae",
                "black-forest-labs/FLUX.2-klein-4B",
                "vae/diffusion_pytorch_model.safetensors"
            )]
        );
        assert_eq!(
            diffusion_default_text_encoder("flux-2-klein-4b-Q4_K_M.gguf"),
            Some("unsloth/Qwen3-4B-GGUF:Q8_0")
        );
    }

    #[test]
    fn qwen_image21_repo_gets_its_text_encoder_vision_tower_and_vae() {
        let files = vec![
            file("qwen-image-2.1-turbo-Q4_K_M.gguf", 2),
            file("qwen-image-2.1-turbo-Q8_0.gguf", 3),
        ];
        assert!(is_diffusion_repo(&files));
        let plan = diffusion_plan(&files, "qwen-image-2.1-turbo-Q8_0.gguf");
        assert_eq!(plan.outputs, ["image"]);
        assert_eq!(
            plan.text_encoder,
            Some("unsloth/Qwen3-VL-8B-Instruct-GGUF:Q8_0")
        );
        assert_eq!(
            plan.external,
            [
                (
                    "vision_encoder",
                    "unsloth/Qwen3-VL-8B-Instruct-GGUF",
                    "mmproj-F16.gguf"
                ),
                (
                    "vae",
                    "Qwen/Qwen-Image-2.1",
                    "vae/diffusion_pytorch_model.safetensors"
                )
            ]
        );
    }

    #[test]
    fn ltx2_defaults_to_gemma3_text_encoder() {
        assert_eq!(
            diffusion_default_text_encoder("distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf"),
            Some("ggml-org/gemma-3-12b-it-GGUF:Q4_K_M")
        );
        assert_eq!(
            diffusion_default_text_encoder("ltx-2.5-22b-dev-Q8_0.gguf"),
            None
        );
        assert_eq!(diffusion_default_text_encoder("flux-dev-Q8_0.gguf"), None);
    }

    /// `nvidia/Cosmos3-Edge`'s listing (weights only; assets elided).
    fn cosmos3_repo() -> Vec<HfFile> {
        vec![
            file("README.md", 10),
            file("config.json", 1),
            file("model_index.json", 1),
            file("model.safetensors.index.json", 1),
            file("scheduler/scheduler_config.json", 1),
            file("transformer/config.json", 1),
            file(
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                5,
            ),
            file(
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                2,
            ),
            file("vae/config.json", 1),
            file("vae/diffusion_pytorch_model.safetensors", 1),
            file("vision_encoder/model.safetensors", 1),
            file("assets/example_i2v_input.jpg", 1),
        ]
    }

    #[test]
    fn diffusers_repo_is_detected_by_its_root_pipeline_index() {
        let files = cosmos3_repo();
        assert!(is_diffusers_repo(&files));
        // Not the GGUF-sidecar kind: nothing in it is named like an LTX VAE,
        // so it must fall through to the safetensors pull, nested paths intact.
        assert!(!is_diffusion_repo(&files));
        assert!(select_gguf(&files, "").is_err());
        let picked = select_downloadable_hf_files(&files);
        let paths: Vec<&str> = picked.iter().map(|f| f.path.as_str()).collect();
        assert!(paths.contains(&"model_index.json"));
        assert!(paths.contains(&"vae/diffusion_pytorch_model.safetensors"));
        assert!(paths.contains(&"transformer/config.json"));
        assert!(!paths.contains(&"assets/example_i2v_input.jpg"));
        // A plain LLM repo, and an index without weights, are not one.
        assert!(!is_diffusers_repo(&[
            file("config.json", 1),
            file("model.safetensors", 1)
        ]));
        assert!(!is_diffusers_repo(&[file("model_index.json", 1)]));
        // A nested index does not make the repo a pipeline.
        assert!(!is_diffusers_repo(&[
            file("model.safetensors", 1),
            file("demo/model_index.json", 1)
        ]));
    }

    /// A README and configs alone must not reach the safetensors fallback.
    #[test]
    fn downloadable_files_need_a_weight_file() {
        let dflash_only = vec![
            file("README.md", 10),
            file("config.json", 1),
            file("LICENSE", 1),
            file(
                "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf",
                100,
            ),
        ];
        assert!(select_gguf(&dflash_only, "").is_err());
        assert!(select_downloadable_hf_files(&dflash_only).is_empty());
        assert!(select_downloadable_hf_files(&[file("README.md", 1)]).is_empty());
        assert!(select_downloadable_hf_files(&[]).is_empty());
        let dir = HfFile {
            kind: "directory".to_string(),
            ..file("model.safetensors", 0)
        };
        assert!(select_downloadable_hf_files(&[file("config.json", 1), dir]).is_empty());
    }

    #[test]
    fn downloadable_files_keep_every_repo_with_real_weights() {
        for weights in [
            "model.safetensors",
            "model-00001-of-00002.safetensors",
            "transformer/diffusion_pytorch_model.safetensors",
            "pytorch_model.bin",
            "consolidated.00.pth",
            "model.pt",
        ] {
            let files = vec![
                file("README.md", 1),
                file("config.json", 1),
                file("model.safetensors.index.json", 1),
                file(
                    "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf",
                    100,
                ),
                file(weights, 50),
            ];
            let picked: Vec<String> = select_downloadable_hf_files(&files)
                .into_iter()
                .map(|f| f.path)
                .collect();
            assert_eq!(
                picked,
                [
                    "README.md",
                    "config.json",
                    "model.safetensors.index.json",
                    weights
                ],
                "{weights}"
            );
        }
    }

    #[test]
    fn diffusers_outputs_follow_the_pipeline_class() {
        assert_eq!(
            diffusers_outputs(Some("Cosmos3OmniPipeline")),
            vec!["image", "video"]
        );
        for video in [
            "WanPipeline",
            "LTX2Pipeline",
            "HunyuanVideo15Pipeline",
            "Magi2Pipeline",
        ] {
            assert_eq!(
                diffusers_outputs(Some(video)),
                vec!["image", "video"],
                "{video}"
            );
        }
        for image in ["QwenImagePipeline", "FluxPipeline", "LancePipeline"] {
            assert_eq!(diffusers_outputs(Some(image)), vec!["image"], "{image}");
        }
        assert_eq!(
            diffusers_outputs(None),
            vec!["image"],
            "unknown: at least an image model"
        );
    }

    #[test]
    fn gguf_v2_files_work_across_selection_shards_mmproj_and_audio_sidecars() {
        let files = vec![
            file("Model-Q8_0-00002-of-00002.gguf_v2", 200),
            file("Model-Q8_0-00001-of-00002.gguf_v2", 200),
            file("Model-Q4_K_M.gguf_v2", 150),
            file("mmproj-BF16.gguf_v2", 50),
            file("mmproj-F16.gguf_v2", 50),
            file("imatrix.gguf_v2", 10),
        ];
        assert!(is_skipped_gguf("mmproj-F16.gguf_v2"));
        assert!(is_skipped_gguf("imatrix.gguf_v2"));
        assert!(!is_skipped_gguf("Model-Q4_K_M.gguf_v2"));

        let auto = select_gguf(&files, "").unwrap();
        assert_eq!(auto.len(), 1);
        assert_eq!(auto[0].path, "Model-Q4_K_M.gguf_v2");

        let shards = select_gguf(&files, "Q8_0").unwrap();
        let shard_paths: Vec<&str> = shards.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            shard_paths,
            [
                "Model-Q8_0-00001-of-00002.gguf_v2",
                "Model-Q8_0-00002-of-00002.gguf_v2",
            ]
        );

        let mmproj = select_mmproj(&files).unwrap();
        assert_eq!(mmproj.path, "mmproj-F16.gguf_v2");

        let audio = vec![
            file("nemotron-Q8_0.gguf_v2", 400),
            file("nemotron-Encoder-F16.gguf_v2", 300),
            file("nemotron-DFlash2-BF16.gguf_v2", 100),
        ];
        let picked = select_gguf(&audio, "").unwrap();
        assert_eq!(picked[0].path, "nemotron-Q8_0.gguf_v2");
        let encoder = select_audio_encoder(&audio, &picked[0]).unwrap();
        assert_eq!(encoder.path, "nemotron-Encoder-F16.gguf_v2");
        let draft = select_speculative_draft(&audio, &picked[0], &encoder).unwrap();
        assert_eq!(draft.path, "nemotron-DFlash2-BF16.gguf_v2");

        let d = oci::Descriptor {
            media_type: "application/vnd.docker.ai.gguf.v3".to_string(),
            ..Default::default()
        };
        let kept = borrowed_layer(d, &file("sub/enc.gguf_v2", 10), "text_encoder");
        assert_eq!(kept.media_type, "application/vnd.docker.ai.gguf.v3");
    }
}
