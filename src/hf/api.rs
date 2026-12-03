//! HuggingFace Hub API calls and file-selection logic. Originally
//! ported from the Go shim's `hfFetchModelInfo`/`hfFetchFiles`/
//! `selectGGUF`/`selectMMProj`/`selectLicenseFile`/
//! `safetensorsMediaType`, since deleted — this is the only
//! implementation now.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Deserialize;

use super::client::HttpStatusError;
use super::oci;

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
    let url = format!("{endpoint}api/models/{owner}/{repo}");
    get_json(client, &url, token)
        .await
        .context("HF model info")
        .map_err(|e| {
            if repo_is_missing(&e, token.is_some()) {
                crate::storage::oci::source_not_found(e)
            } else {
                e
            }
        })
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
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q8_0", "Q4_0", "Q6_K", "Q2_K",
];

/// True for GGUF files that are primary model weights (not mmproj
/// projectors or imatrix importance files).
fn is_model_gguf(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".gguf") && !lower.contains("mmproj") && !lower.contains("imatrix")
}

/// Parses llama.cpp's gguf-split naming convention —
/// "&lt;name&gt;-NNNNN-of-MMMMM.gguf" — without a regex dependency.
/// Returns `(prefix, index, total)`. Case-insensitive (matches
/// `is_model_gguf`'s own lowercasing), so a split isn't silently missed
/// over a `.GGUF`/`-OF-` casing difference.
fn parse_gguf_shard(path: &str) -> Option<(String, u32, u32)> {
    let base = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    let base = base.strip_suffix(".gguf")?;
    let (rest, total_str) = base.rsplit_once("-of-")?;
    let total: u32 = total_str.parse().ok()?;
    let (prefix, index_str) = rest.rsplit_once('-')?;
    let index: u32 = index_str.parse().ok()?;
    Some((prefix.to_string(), index, total))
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
fn gguf_shards(models: &[HfFile], chosen: &HfFile) -> Result<Vec<HfFile>> {
    let Some((prefix, _, total)) = parse_gguf_shard(&chosen.path) else {
        return Ok(vec![chosen.clone()]);
    };
    let chosen_dir = dirname(&chosen.path);
    let mut shards: Vec<(u32, HfFile)> = models
        .iter()
        .filter_map(|f| {
            let (p, idx, t) = parse_gguf_shard(&f.path)?;
            (p == prefix && t == total && dirname(&f.path) == chosen_dir).then(|| (idx, f.clone()))
        })
        .collect();
    shards.sort_by_key(|(idx, _)| *idx);
    shards.dedup_by_key(|(idx, _)| *idx);
    if shards.len() as u32 != total {
        anyhow::bail!(
            "incomplete GGUF split {prefix:?}: found {} of {total} shards",
            shards.len()
        );
    }
    Ok(shards.into_iter().map(|(_, f)| f).collect())
}

/// Picks the best GGUF quant from the file listing, returning every
/// shard of a multi-part split together. `tag` is the user-supplied
/// quantization hint (e.g. "Q4_K_M") or empty for auto.
pub fn select_gguf(files: &[HfFile], tag: &str) -> Result<Vec<HfFile>> {
    let models: Vec<HfFile> = files
        .iter()
        .filter(|f| f.kind == "file" && is_model_gguf(&f.path))
        .cloned()
        .collect();
    if models.is_empty() {
        anyhow::bail!("no GGUF model files found in repository");
    }

    if !tag.is_empty() && tag != "latest" {
        let upper = tag.to_uppercase();
        if let Some(f) = models
            .iter()
            .find(|f| f.path.to_uppercase().contains(&upper))
        {
            return gguf_shards(&models, f);
        }
        let list: String = models.iter().map(|f| format!("  {}\n", f.path)).collect();
        anyhow::bail!("no GGUF file matching {tag:?} found; available:\n{list}");
    }

    for pref in QUANT_PREFERENCE {
        if let Some(f) = models.iter().find(|f| f.path.to_uppercase().contains(pref)) {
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
    lower.ends_with(".gguf") || lower.ends_with(".safetensors")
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
        let models: Vec<&HfFile> = files
            .iter()
            .filter(|f| {
                f.kind == "file" && is_model_gguf(&f.path) && parse_gguf_shard(&f.path).is_none()
            })
            .collect();
        for pref in QUANT_PREFERENCE {
            let matching: Vec<&&HfFile> = models
                .iter()
                .filter(|f| f.path.to_uppercase().contains(pref))
                .collect();
            if let Some(f) = matching
                .iter()
                .find(|f| f.path.to_lowercase().contains("distilled"))
                .or(matching.first())
            {
                return Ok(vec![(**f).clone()]);
            }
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
    d.media_type = safetensors_media_type(&file.path).to_string();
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
    if !file.path.to_lowercase().ends_with(".gguf") {
        return sidecar_layer(d, file, role);
    }
    let name = file.path.rsplit('/').next().unwrap_or(&file.path);
    d.annotations = Some(BTreeMap::from([
        (oci::ANNOTATION_FILEPATH.to_string(), name.to_string()),
        (oci::ANNOTATION_ROLE.to_string(), role.to_string()),
    ]));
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
                && f.path.to_lowercase().ends_with(".gguf")
        })
        .collect();
    for pref in MMPROJ_PREFERENCE {
        for f in &candidates {
            let base = f.path.rsplit('/').next().unwrap_or(&f.path).to_uppercase();
            if base == format!("{pref}.GGUF") || base.ends_with(&format!("-{pref}.GGUF")) {
                return Some((*f).clone());
            }
        }
    }
    candidates.first().map(|f| (*f).clone())
}

const LICENSE_FILENAMES: &[&str] = &["LICENSE", "LICENSE.txt", "LICENSE.md"];

/// Returns the repo's root-level LICENSE file, if it has one.
pub fn select_license_file(files: &[HfFile]) -> Option<HfFile> {
    for want in LICENSE_FILENAMES {
        if let Some(f) = files
            .iter()
            .find(|f| f.kind == "file" && f.path.eq_ignore_ascii_case(want))
        {
            return Some(f.clone());
        }
    }
    None
}

/// Maps a file extension to the appropriate CNCF model layer media type
/// — mirrors `safetensorsMediaType`. ".jinja" is config, not doc: many
/// repos ship a standalone chat_template.jinja, and doc-type layers are
/// dropped before serving, which would silently hide the chat template.
pub fn safetensors_media_type(path: &str) -> &'static str {
    let base = path.rsplit('/').next().unwrap_or(path);
    let ext = base
        .rsplit_once('.')
        .map(|(_, e)| e.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        // "xml": OpenVINO IR network topology paired with its ".bin" weights.
        "safetensors" | "bin" | "pt" | "pth" | "xml" => oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
        "json" | "model" | "txt" | "tiktoken" | "jinja" => oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW,
        _ => oci::MEDIA_TYPE_MODEL_DOC_RAW,
    }
}

/// True for files that belong in a local non-GGUF model directory
/// (safetensors, PyTorch, or OpenVINO IR `.xml`/`.bin` files plus configs and
/// docs). A GGUF repo is selected by `select_gguf` in a separate pass, so GGUF
/// weights are not swept up here. `crate::sources::should_pack` is the wider
/// equivalent for sources that have no such second pass.
fn should_download_safetensors(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    if base.starts_with('.') {
        return false;
    }
    let ext = base.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
    if matches!(
        ext,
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
    matches!(
        base.as_str(),
        "readme.md" | "license" | "licence" | "license.txt" | "licence.txt"
    )
}

/// Filters `files` down to the plain files `should_download_safetensors`
/// accepts, ignoring directories.
pub fn select_downloadable_hf_files(files: &[HfFile]) -> Vec<HfFile> {
    files
        .iter()
        .filter(|f| f.kind == "file" && should_download_safetensors(&f.path))
        .cloned()
        .collect()
}

/// ModelPack `config.format` for a non-GGUF HuggingFace repository's
/// downloadable files: `"openvino"` when the repo contains at least one safe
/// matching `<stem>.xml` / `<stem>.bin` pair in the same directory (via
/// `modelpack::has_openvino_ir_pair`) and no `.safetensors`, `.pt`, or `.pth`
/// weights, else `"safetensors"`.
pub fn non_gguf_format(files: &[HfFile]) -> &'static str {
    let has_other_weights = files.iter().any(|f| {
        if f.kind != "file" {
            return false;
        }
        let filename = f.path.rsplit_once('/').map_or(f.path.as_str(), |(_, b)| b);
        filename.rsplit_once('.').is_some_and(|(_, ext)| {
            ext.eq_ignore_ascii_case("safetensors")
                || ext.eq_ignore_ascii_case("pt")
                || ext.eq_ignore_ascii_case("pth")
        })
    });
    if !has_other_weights
        && crate::modelpack::has_openvino_ir_pair(
            files
                .iter()
                .filter(|f| f.kind == "file")
                .map(|f| f.path.as_str()),
        )
    {
        "openvino"
    } else {
        "safetensors"
    }
}

/// Splits a (possibly `:latest`-normalized) HF reference
/// "host/owner/repo[:tag]" into its four components.
pub fn parse_hf_ref(reference: &str) -> Result<(String, String, String, String)> {
    let last_colon = reference.rfind(':').map(|i| i as isize).unwrap_or(-1);
    let last_slash = reference.rfind('/').map(|i| i as isize).unwrap_or(-1);
    let (rest, tag) = if last_colon > last_slash {
        (
            &reference[..last_colon as usize],
            reference[last_colon as usize + 1..].to_string(),
        )
    } else {
        (reference, String::new())
    };
    let parts: Vec<&str> = rest.splitn(3, '/').collect();
    let [host, owner, repo] = parts[..] else {
        anyhow::bail!("invalid HuggingFace reference {reference:?}: expected host/owner/repo");
    };
    Ok((host.to_string(), owner.to_string(), repo.to_string(), tag))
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
        }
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
    fn select_gguf_errors_on_no_gguf_files() {
        let files = vec![file("config.json", 10)];
        assert!(select_gguf(&files, "").is_err());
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
    fn select_license_file_case_insensitive() {
        let files = vec![file("license", 10)];
        assert!(select_license_file(&files).is_some());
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

    #[test]
    fn parse_hf_ref_splits_host_owner_repo_tag() {
        let (host, owner, repo, tag) = parse_hf_ref("huggingface.co/owner/repo:Q4_K_M").unwrap();
        assert_eq!(
            (host.as_str(), owner.as_str(), repo.as_str(), tag.as_str()),
            ("huggingface.co", "owner", "repo", "Q4_K_M")
        );
    }

    #[test]
    fn parse_hf_ref_without_tag() {
        let (host, owner, repo, tag) = parse_hf_ref("huggingface.co/owner/repo").unwrap();
        assert_eq!(
            (host.as_str(), owner.as_str(), repo.as_str(), tag.as_str()),
            ("huggingface.co", "owner", "repo", "")
        );
    }

    #[test]
    fn parse_hf_ref_rejects_malformed_ref() {
        assert!(parse_hf_ref("not-enough-parts").is_err());
    }

    #[test]
    fn safetensors_media_type_classifies_chat_template_jinja_as_config() {
        assert_eq!(
            safetensors_media_type("chat_template.jinja"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW
        );
    }

    #[test]
    fn openvino_ir_xml_is_selected_classified_as_weight_and_typed_openvino() {
        assert_eq!(
            safetensors_media_type("openvino_model.xml"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );
        assert_eq!(
            safetensors_media_type("fp16/OPENVINO_MODEL.XML"),
            oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
        );

        let ov_files = vec![
            file("openvino_model.xml", 128),
            file("openvino_model.bin", 4096),
            file("fp16/openvino_tokenizer.XML", 64),
            file("fp16/openvino_tokenizer.BIN", 512),
            file("config.json", 32),
            file("README.md", 16),
            file(".hidden.xml", 8),
            file("xml", 8),
            HfFile {
                path: "openvino.xml".to_string(),
                size: 0,
                kind: "directory".to_string(),
                lfs: None,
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
                "config.json",
                "README.md",
            ]
        );
        assert_eq!(non_gguf_format(&picked), "openvino");

        // Safetensors or PyTorch weights take precedence over OpenVINO IR pairs.
        let mut mixed = picked.clone();
        mixed.push(file("model.safetensors", 8192));
        assert_eq!(non_gguf_format(&mixed), "safetensors");

        // Unpaired .xml/.bin or pairs in different directories stay safetensors.
        assert_eq!(
            non_gguf_format(&[file("openvino_model.xml", 1), file("config.json", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file("pytorch_model.bin", 1), file("config.json", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[
                file("a/openvino_model.xml", 1),
                file("b/openvino_model.bin", 1),
            ]),
            "safetensors"
        );

        // Case-sensitive filesystems: directory and stem casing must match;
        // only the extension is compared case-insensitively.
        assert_eq!(
            non_gguf_format(&[file("FP16/model.xml", 1), file("fp16/model.bin", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file("Model.xml", 1), file("model.bin", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file("FP16/model.v2.xml", 1), file("FP16/model.V2.bin", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file(".xml", 1), file(".bin", 1)]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[file("FP16/Model.XML", 1), file("FP16/Model.BIN", 1)]),
            "openvino"
        );
        assert_eq!(
            non_gguf_format(&[file("FP16/Model.Xml", 1), file("FP16/Model.Bin", 1)]),
            "openvino"
        );
        assert_eq!(
            non_gguf_format(&[
                file("FP16/Model.XML", 1),
                file("FP16/Model.BIN", 1),
                file("WEIGHTS.SAFETENSORS", 1),
            ]),
            "safetensors"
        );
        assert_eq!(
            non_gguf_format(&[
                file("FP16/Model.xml", 1),
                file("FP16/Model.bin", 1),
                file("weights.PT", 1),
            ]),
            "safetensors"
        );
        // Delegated to modelpack::has_openvino_ir_pair: unsafe paths and non-file entries do not pair.
        assert_eq!(
            non_gguf_format(&[file("../model.xml", 1), file("../model.bin", 1)]),
            "safetensors"
        );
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
}
