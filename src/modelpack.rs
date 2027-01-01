//! Reusable "resolve a local OCI-store reference to servable model files"
//! logic — the CNCF ModelPack (<https://github.com/modelpack/model-spec>)
//! equivalent of `huggingface_hub.snapshot_download`.
//!
//! Originally private to `cmd::serve` (which uses it to decide whether to
//! spawn `llama-server`, `vllm`, or (Apple Silicon macOS) `mlx_lm.server`
//! as its backend for a given model), this
//! module is `pub` so it also backs `cmd::resolve` (`llmman resolve`) — a
//! standalone, scriptable entry point that other tools (e.g. a vLLM plugin
//! that wants vLLM itself, not `llmman`, to be the one serving the model)
//! can shell out to, without needing `llmman serve`'s HTTP daemon or its
//! opinions about which inference backend to launch.
//!
//! [`resolve_model`] finds the one file or directory a server is started on;
//! [`resolve_model_tree`] lays out *every* layer as the model directory, for
//! `llmman resolve --dir` and the Kubernetes CSI driver. Both unpack every
//! layer encoding the ModelPack spec lists (see [`layers`]).
//!
//! Everything here assumes the reference has already been pulled into the
//! local `OciStore` at `store_path` (see `crate::ffi::pull`) — this module
//! only resolves+extracts, it never talks to a registry itself.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context};

use crate::storage::OciStore;

mod layers;
pub mod mistral;
use layers::{Compression, Encoding};

const HF_GGUF_MEDIA_TYPE: &str = "application/vnd.docker.ai.gguf.v3";

/// What kind of model did we find in the OCI store?
#[derive(Clone)]
pub enum ModelPath {
    /// A GGUF file — serve with llama-server. The second field, when
    /// present, is a companion `--mmproj` projector GGUF (see
    /// [`is_mmproj_layer`]) needed for vision/audio support.
    Gguf(PathBuf, Option<PathBuf>),
    /// A safetensors directory — serve with vllm, or (Apple Silicon
    /// macOS) `mlx_lm.server` — see `cmd::serve::backend::use_mlx_for_safetensors`.
    SafeTensors(PathBuf),
    /// A latent diffusion model (image / video / audio generation) —
    /// served in-process by `crate::mediagen` from the transformer GGUF
    /// plus the sidecars pulled next to it (see
    /// `crate::hf::oci::ANNOTATION_ROLE`), or from a Diffusers pack whose
    /// pipeline it runs (`crate::mediagen::is_native_pipeline`).
    Diffusion(DiffusionPaths),
    /// A Diffusers-layout safetensors directory (a root `model_index.json`,
    /// weights in `transformer/`, `vae/`, ...) such as `nvidia/Cosmos3-Edge`
    /// — served by vLLM-Omni (`vllm serve --omni`); plain vllm cannot.
    Omni(PathBuf),
    /// An OpenVINO IR directory containing matching `.xml` and `.bin` files
    /// (such as `openvino_model.xml` and `openvino_model.bin`) — extracted
    /// for downstream runtimes such as OpenVINO Model Server.
    OpenVino(PathBuf),
}

/// The Diffusers pipeline index that marks a [`ModelPath::Omni`] repo.
pub const DIFFUSERS_MODEL_INDEX: &str = "model_index.json";

/// The files of a resolved [`ModelPath::Diffusion`] model.
#[derive(Debug, Clone, Default)]
pub struct DiffusionPaths {
    /// The diffusion transformer GGUF (`--model`), or a Diffusers pack's
    /// `model_index.json` (its components are in `files`).
    pub model: PathBuf,
    /// Video VAE (`--vae`).
    pub vae: Option<PathBuf>,
    /// Audio VAE + vocoder (`--audio-vae`).
    pub audio_vae: Option<PathBuf>,
    /// Text embedding projection / connectors (`--text-proj`).
    pub text_proj: Option<PathBuf>,
    /// Text encoder GGUF (`--text-encoder`).
    pub text_encoder: Option<PathBuf>,
    /// Vision tower GGUF (an mmproj) of the text encoder.
    pub vision_encoder: Option<PathBuf>,
    /// Every raw layer by its `org.cncf.model.filepath` (tokenizer, configs, ...).
    pub files: std::collections::BTreeMap<String, PathBuf>,
}

impl ModelPath {
    /// The local filesystem path this variant resolved to — either a
    /// single `.gguf` file, or the model directory (parent of
    /// `config.json`) for a safetensors checkout.
    pub fn path(&self) -> &Path {
        match self {
            ModelPath::Gguf(p, _) => p,
            ModelPath::SafeTensors(p) | ModelPath::Omni(p) | ModelPath::OpenVino(p) => p,
            ModelPath::Diffusion(d) => &d.model,
        }
    }

    /// The companion `--mmproj` projector file resolved alongside a
    /// `Gguf` model, if any — always `None` for `SafeTensors` (neither
    /// vllm nor mlx_lm.server has an equivalent separate-projector-file
    /// convention).
    pub fn mmproj(&self) -> Option<&Path> {
        match self {
            ModelPath::Gguf(_, mmproj) => mmproj.as_deref(),
            ModelPath::SafeTensors(_)
            | ModelPath::Diffusion(_)
            | ModelPath::Omni(_)
            | ModelPath::OpenVino(_) => None,
        }
    }

    /// Whether this is a safetensors directory in Mistral's native layout (see
    /// [`mistral`]), which only vLLM loads.
    pub fn is_mistral_native(&self) -> bool {
        matches!(self, ModelPath::SafeTensors(dir) if mistral::dir_is_native_layout(dir))
    }

    /// A short, stable string identifying which variant this is — used by
    /// `cmd::resolve`'s JSON output and any other consumer that wants to
    /// branch on format without matching the enum directly.
    pub fn format(&self) -> &'static str {
        match self {
            ModelPath::Gguf(..) => "gguf",
            ModelPath::SafeTensors(_) => "safetensors",
            ModelPath::Diffusion(_) => "diffusion",
            ModelPath::Omni(_) => "omni",
            ModelPath::OpenVino(_) => "openvino",
        }
    }
}

/// The hex portion of an OCI digest ("sha256:abcd..."), which is what
/// the blob store's on-disk layout uses as the filename. One parser
/// with the store: `split_digest` accepts only what the store writes.
fn digest_hex(digest: &str) -> anyhow::Result<&str> {
    crate::storage::oci::split_digest(digest).map(|(_, hex)| hex)
}

fn layer_filepath(l: &crate::storage::oci::Descriptor) -> Option<&str> {
    l.annotations.as_ref().and_then(|a| {
        a.get("org.cncf.model.filepath")
            .or_else(|| a.get("org.opencontainers.image.title"))
            .map(|s| s.as_str())
    })
}

/// The diffusion sidecar role of a layer — see
/// `crate::hf::oci::ANNOTATION_ROLE`.
fn layer_role(l: &crate::storage::oci::Descriptor) -> Option<&str> {
    l.annotations
        .as_ref()
        .and_then(|a| a.get(crate::hf::oci::ANNOTATION_ROLE))
        .map(|s| s.as_str())
}

/// Whether the layer is a speech-LM decoder's audio encoder (`ROLE_AUDIO_ENCODER`); not a diffusion sidecar.
fn is_audio_encoder_layer(l: &crate::storage::oci::Descriptor) -> bool {
    layer_role(l) == Some(crate::hf::oci::ROLE_AUDIO_ENCODER)
}

/// The path of a layer's file in the model's bundled draft model — see
/// `crate::hf::oci::ANNOTATION_DRAFT`.
fn draft_filepath(l: &crate::storage::oci::Descriptor) -> Option<&str> {
    l.annotations
        .as_ref()?
        .get(crate::hf::oci::ANNOTATION_DRAFT)
        .map(String::as_str)
}

/// Whether a GGUF is a draft model: by its name, as in a pull, or by an
/// architecture that only drafts have.
pub(crate) fn is_draft_gguf(name: &str, info: Option<&crate::gguf::Info>) -> bool {
    crate::hf::api::basename(name)
        .to_lowercase()
        .contains("dflash")
        || matches!(
            info.and_then(crate::gguf::Info::architecture),
            Some("dflash" | "dspark" | "eagle3")
        )
}

/// Whether the layer is the optional DFlash2 draft (`ROLE_SPECULATIVE_DRAFT`); not a diffusion sidecar.
fn is_speculative_draft_layer(l: &crate::storage::oci::Descriptor) -> bool {
    layer_role(l) == Some(crate::hf::oci::ROLE_SPECULATIVE_DRAFT)
}

/// Whether the layer is a multimodal projector (`ROLE_PROJECTOR`); not a diffusion sidecar.
fn is_projector_role_layer(l: &crate::storage::oci::Descriptor) -> bool {
    layer_role(l) == Some(crate::hf::oci::ROLE_PROJECTOR)
}

/// [`layer_role`] of a diffusion sidecar; `None` for the model's own layers, the audio encoder,
/// the speculative draft, and multimodal projectors.
fn diffusion_role(l: &crate::storage::oci::Descriptor) -> Option<&str> {
    layer_role(l).filter(|r| {
        *r != crate::hf::oci::ROLE_AUDIO_ENCODER
            && *r != crate::hf::oci::ROLE_SPECULATIVE_DRAFT
            && *r != crate::hf::oci::ROLE_PROJECTOR
    })
}

/// Whether the layer is a primary weight or companion projector GGUF (excluding
/// diffusion sidecars, audio encoders, and speculative drafts).
fn is_model_or_projector_gguf(l: &crate::storage::oci::Descriptor) -> bool {
    is_gguf_layer(l) && (layer_role(l).is_none() || is_projector_role_layer(l))
}

/// True when `ext` names a GGUF file extension (`.gguf` or `.gguf_v2`,
/// ASCII case-insensitive).
pub(crate) fn is_gguf_ext(ext: &str) -> bool {
    ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("gguf_v2")
}

/// Strips a `.gguf` or `.gguf_v2` extension (ASCII case-insensitive) from
/// `path`, returning the prefix before the extension dot when the filename
/// has a non-empty stem (so dotfiles like `.gguf` / `.gguf_v2` return `None`).
///
/// Only splits on `/` so native Unix basenames containing literal backslashes
/// (e.g. `model\.gguf` from `Path::file_name`) keep their non-empty stem.
pub(crate) fn strip_gguf_ext(path: &str) -> Option<&str> {
    let base = path.rsplit('/').next().unwrap_or(path);
    let (base_stem, ext) = base.rsplit_once('.')?;
    if base_stem.is_empty() || !is_gguf_ext(ext) {
        return None;
    }
    Some(&path[..path.len() - ext.len() - 1])
}

/// Splits a GGUF stem ending in `-<index>-of-<total>` (ASCII
/// case-insensitive on `-of-`) into `(prefix, index, total)` where
/// `index` and `total` are non-empty ASCII digit runs.
pub(crate) fn split_gguf_stem(stem: &str) -> Option<(&str, &str, &str)> {
    let stem_lower = stem.to_ascii_lowercase();
    let (head, total_lower) = stem_lower.rsplit_once("-of-")?;
    if total_lower.is_empty() || !total_lower.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total = &stem[head.len() + "-of-".len()..];
    let (prefix, index) = stem[..head.len()].rsplit_once('-')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((prefix, index, total))
}

/// True when `path` has a non-empty filename stem and a `.gguf` or `.gguf_v2`
/// extension (ASCII case-insensitive).
pub(crate) fn is_gguf_filename(path: &str) -> bool {
    strip_gguf_ext(path).is_some()
}

fn is_gguf_fs_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(is_gguf_ext)
}

fn is_gguf_layer(l: &crate::storage::oci::Descriptor) -> bool {
    if l.media_type == HF_GGUF_MEDIA_TYPE {
        return true;
    }
    layer_filepath(l).map(is_gguf_filename).unwrap_or(false)
}

fn is_safetensors_layer(l: &crate::storage::oci::Descriptor) -> bool {
    layer_filepath(l)
        .map(|p| p.to_lowercase().ends_with(".safetensors"))
        .unwrap_or(false)
}

/// The layer holding the repo's *root* `model_index.json` (a Diffusers
/// pipeline index; a nested one is some vendored pipeline's, not this
/// repo's).
fn is_diffusers_index_layer(l: &crate::storage::oci::Descriptor) -> bool {
    layer_filepath(l) == Some(DIFFUSERS_MODEL_INDEX)
}

/// A Diffusers-layout repo: a root `model_index.json` next to safetensors.
fn is_diffusers_manifest(manifest: &crate::storage::oci::Manifest) -> bool {
    manifest.layers.iter().any(is_diffusers_index_layer)
        && manifest.layers.iter().any(is_safetensors_layer)
}

/// Split a relative path into `(dir, stem, ext)` when its filename has both a
/// non-empty stem and an extension.
fn split_dir_stem_ext(rel_path: &str) -> Option<(&str, &str, &str)> {
    let (dir, filename) = match rel_path.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", rel_path),
    };
    let (stem, ext) = filename.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    Some((dir, stem, ext))
}

/// If `rel_path` names an OpenVINO IR file (`<dir>/<stem>.xml` or `<dir>/<stem>.bin`),
/// return `(dir, stem, is_xml)`.
fn split_openvino_file(rel_path: &str) -> Option<(&str, &str, bool)> {
    let (dir, stem, ext) = split_dir_stem_ext(rel_path)?;
    if ext.eq_ignore_ascii_case("xml") {
        Some((dir, stem, true))
    } else if ext.eq_ignore_ascii_case("bin") {
        Some((dir, stem, false))
    } else {
        None
    }
}

/// True when `path` has an `.xml` extension (ASCII case-insensitive).
fn is_xml_path(path: &str) -> bool {
    path.rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("xml"))
}

/// Safe `.xml` paths from `paths` that have a matching `.bin` sibling
/// (same directory and stem), as OpenVINO IR requires.
fn openvino_paired_xml_paths<'a>(paths: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let mut xmls = Vec::new();
    let mut bins = std::collections::HashSet::new();
    for p in paths {
        if !crate::sources::is_safe_relative_path(p) {
            continue;
        }
        let Some((dir, stem, is_xml)) = split_openvino_file(p) else {
            continue;
        };
        if is_xml {
            xmls.push((dir, stem, p));
        } else {
            bins.insert((dir, stem));
        }
    }
    xmls.into_iter()
        .filter(|(dir, stem, _)| bins.contains(&(*dir, *stem)))
        .map(|(_, _, p)| p)
        .collect()
}

/// Safe `.bin` paths with a matching `.xml` sibling (same directory and
/// stem): the weights half of an OpenVINO IR pair. The mirror of
/// [`openvino_paired_xml_paths`].
pub(crate) fn openvino_paired_bin_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> std::collections::HashSet<&'a str> {
    let mut xmls = std::collections::HashSet::new();
    let mut bins = Vec::new();
    for p in paths {
        if !crate::sources::is_safe_relative_path(p) {
            continue;
        }
        match split_openvino_file(p) {
            Some((dir, stem, true)) => {
                xmls.insert((dir, stem));
            }
            Some((dir, stem, false)) => bins.push((dir, stem, p)),
            None => {}
        }
    }
    bins.into_iter()
        .filter(|(dir, stem, _)| xmls.contains(&(*dir, *stem)))
        .map(|(_, _, p)| p)
        .collect()
}

/// Returns the paths in `paths` with any `.xml` file dropped unless it has a
/// safe sibling `.bin` (same directory and stem), matching [`has_openvino_ir_pair`].
pub(crate) fn keep_paired_xml_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> std::collections::HashSet<&'a str> {
    let paths: Vec<&str> = paths.into_iter().collect();
    let paired_xmls: std::collections::HashSet<&str> =
        openvino_paired_xml_paths(paths.iter().copied())
            .into_iter()
            .collect();
    paths
        .into_iter()
        .filter(|p| !is_xml_path(p) || paired_xmls.contains(p))
        .collect()
}

/// True if `paths` contains at least one safe `<stem>.xml` / `<stem>.bin` pair
/// in the same directory.
fn has_openvino_ir_pair<'a>(paths: impl IntoIterator<Item = &'a str>) -> bool {
    !openvino_paired_xml_paths(paths).is_empty()
}

/// Weight format inferred from a set of relative file paths:
/// `"gguf"` (`.gguf` / `.gguf_v2` / `.ggml`) > `"safetensors"` (`.safetensors`) > `"openvino"`
/// (a matching `<stem>.xml` / `<stem>.bin` pair in the same directory), or
/// `None` when no recognized weight format is present (such as PyTorch
/// `.pt`/`.pth` checkpoints, unpaired `.bin`, `.onnx`, or config-only trees).
///
/// `.pt`/`.pth` files are intentionally not treated as `"safetensors"` and do
/// not shadow a valid OpenVINO IR pair, matching [`manifest_format`].
/// Unsafe relative paths (per `sources::is_safe_relative_path`) and entries
/// without a filename stem (e.g. `.gguf`, `.gguf_v2`, `.xml`) are ignored. Extensions are
/// matched ASCII case-insensitively; OpenVINO directory and stem matching is
/// case-sensitive.
pub(crate) fn weight_format<'a>(paths: impl IntoIterator<Item = &'a str>) -> Option<&'static str> {
    let paths: Vec<&str> = paths.into_iter().collect();
    let mut has_safetensors = false;
    for p in &paths {
        if !crate::sources::is_safe_relative_path(p) {
            continue;
        }
        let Some((_, _, ext)) = split_dir_stem_ext(p) else {
            continue;
        };
        if is_gguf_ext(ext) || ext.eq_ignore_ascii_case("ggml") {
            return Some("gguf");
        }
        has_safetensors |= ext.eq_ignore_ascii_case("safetensors");
    }

    if has_safetensors {
        Some("safetensors")
    } else if has_openvino_ir_pair(paths) {
        Some("openvino")
    } else {
        None
    }
}

/// An OpenVINO IR ModelPack manifest: at least one matching `<stem>.xml` and
/// `<stem>.bin` pair across recognized ModelPack layer filepath annotations.
fn is_openvino_ir_manifest(manifest: &crate::storage::oci::Manifest) -> bool {
    let paths = manifest
        .layers
        .iter()
        .filter(|l| layers::parse_media_type(&l.media_type).is_some())
        .filter_map(layer_filepath);
    has_openvino_ir_pair(paths)
}

/// Indices of recognized ModelPack layers in `manifest` whose filepath
/// annotations participate in a matching `<stem>.xml` / `<stem>.bin` pair.
fn openvino_ir_layer_indices(
    manifest: &crate::storage::oci::Manifest,
) -> std::collections::HashSet<usize> {
    let mut xmls: std::collections::HashMap<(String, String), Vec<usize>> =
        std::collections::HashMap::new();
    let mut bins: std::collections::HashMap<(String, String), Vec<usize>> =
        std::collections::HashMap::new();

    for (idx, layer) in manifest.layers.iter().enumerate() {
        if layers::parse_media_type(&layer.media_type).is_none() {
            continue;
        }
        let Some(fp) = layer_filepath(layer) else {
            continue;
        };
        if !crate::sources::is_safe_relative_path(fp) {
            continue;
        }
        let Some((dir, stem, is_xml)) = split_openvino_file(fp) else {
            continue;
        };
        let key = (dir.to_owned(), stem.to_owned());
        if is_xml {
            xmls.entry(key).or_default().push(idx);
        } else {
            bins.entry(key).or_default().push(idx);
        }
    }

    let mut matched = std::collections::HashSet::new();
    for (key, xml_idxs) in xmls {
        if let Some(bin_idxs) = bins.get(&key) {
            matched.extend(xml_idxs);
            matched.extend(bin_idxs.iter().copied());
        }
    }
    matched
}

/// True if a (already-confirmed-GGUF) layer is a multimodal projector —
/// either classified at store-write time via
/// [`ROLE_PROJECTOR`](crate::hf::oci::ROLE_PROJECTOR) or, for manifests stored
/// before that role existed, by filename containing `"mmproj"`.
fn is_mmproj_layer(l: &crate::storage::oci::Descriptor) -> bool {
    is_projector_role_layer(l) || layer_filepath(l).is_some_and(is_mmproj_name)
}

/// Whether a GGUF file name, in any case, is a companion projector's.
pub(crate) fn is_mmproj_name(name: &str) -> bool {
    name.to_lowercase().contains("mmproj")
}

// gguf_architecture/gguf_context_length_override (a GGUF metadata reader
// + --override-kv builder that let --ctx-size force a context above a
// model's own trained length) were tried and removed: llama-server's own
// capping of --ctx-size back down to a model's trained context — see
// cmd::serve::config::context_length_from_env's doc comment — is deliberate, not
// a bug to work around. Defeating that safety net via --override-kv
// produces a real NaN/incoherent-output risk for out-of-distribution
// RoPE positions that llama-server's own warning exists to prevent, for
// a use case (fitting a real agent's system prompt) that a model
// whose trained context is that tight was never going to serve well
// regardless — see docker/sandboxes' own llmmanCtxSize doc comment for the
// model-selection fix that replaced this instead.

fn is_raw_gguf_media_type(media_type: &str) -> bool {
    media_type == HF_GGUF_MEDIA_TYPE || media_type == crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
}

/// Default filename for a GGUF layer when no unpacked filename is on disk: the
/// `org.cncf.model.filepath` / `org.opencontainers.image.title` basename, else
/// the digest hex for raw GGUF blobs or `"model.gguf"` for tar-typed layers.
fn layer_default_gguf_name(
    layer: &crate::storage::oci::Descriptor,
    layer_hex: Option<&str>,
) -> std::ffi::OsString {
    layer_filepath(layer)
        .and_then(|p| Path::new(p).file_name())
        .map(std::ffi::OsStr::to_owned)
        .unwrap_or_else(|| {
            if is_raw_gguf_media_type(&layer.media_type) {
                std::ffi::OsString::from(layer_hex.unwrap_or(""))
            } else {
                std::ffi::OsString::from("model.gguf")
            }
        })
}

/// Extracts a single GGUF layer into its underlying local file(s). Raw blobs
/// and whole-GGUF blobs return one `(fallback_name, path)` entry; extracted tar
/// archives return every primary GGUF file unpacked from the archive (falling
/// back to mmproj files only when the archive holds nothing else).
fn extract_gguf_layer_files(
    store_path: &Path,
    cache_path: &Path,
    layer: &crate::storage::oci::Descriptor,
) -> anyhow::Result<Vec<(std::ffi::OsString, PathBuf)>> {
    let layer_hex = digest_hex(&layer.digest)?;
    let default_name = || layer_default_gguf_name(layer, Some(layer_hex));

    // HF blobs are stored as raw GGUF — use directly. The same goes for
    // the CNCF raw-weight layers `crate::hf::pull` writes: copying a
    // multi-GiB GGUF into the cache would double its disk footprint for
    // nothing.
    if is_raw_gguf_media_type(&layer.media_type) {
        let blob_path = store_path.join("blobs").join("sha256").join(layer_hex);
        if blob_path.exists() && blob_is_gguf(&blob_path) {
            eprintln!("[llmman] using blob directly: {}", blob_path.display());
            return Ok(vec![(default_name(), blob_path)]);
        }
    }

    // Warm cache: either a whole GGUF copied directly into `<cache>/<layer_hex>/`
    // or a previously unpacked tar tree at `<cache>/<layer_hex>/unpacked/files/`.
    let layer_dir = cache_path.join(layer_hex);
    if let Some(direct) = std::fs::read_dir(&layer_dir).ok().and_then(|rd| {
        rd.flatten()
            .map(|e| e.path())
            .find(|p| p.is_file() && is_gguf_fs_path(p))
    }) {
        let name = direct
            .file_name()
            .map(std::ffi::OsStr::to_owned)
            .unwrap_or_else(default_name);
        return Ok(vec![(name, direct)]);
    }

    let dir = if let Some(extracted) = layers::extracted_files(&layer_dir) {
        extracted
    } else {
        let blob_path = raw_blob_path(store_path, layer)?;
        // a GGUF stored whole under a tar media type
        if blob_is_gguf(&blob_path) {
            let name = default_name();
            let dest = layer_dir.join(&name);
            cache_layer_file(&blob_path, &dest, layer.size)?;
            return Ok(vec![(name, dest)]);
        }
        layers::extract_tar_layer(
            store_path,
            cache_path,
            layer,
            layers::tar_compression(layer),
        )?
    };

    let ggufs = find_ggufs(&dir);
    let weights: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| !is_mmproj_path(p))
        .cloned()
        .collect();
    let chosen = if weights.is_empty() { ggufs } else { weights };
    anyhow::ensure!(!chosen.is_empty(), "no .gguf in tar layer {}", layer.digest);
    Ok(chosen
        .into_iter()
        .filter_map(|p| Some((p.file_name()?.to_owned(), p)))
        .collect())
}

/// Extracts a single GGUF layer to a local path, caching under `cache_path` —
/// shared by [`resolve_gguf`], diffusion models, and role-tagged sidecars.
fn extract_gguf_layer(
    store_path: &Path,
    cache_path: &Path,
    layer: &crate::storage::oci::Descriptor,
) -> anyhow::Result<PathBuf> {
    Ok(extract_gguf_layer_files(store_path, cache_path, layer)?
        .into_iter()
        .next()
        .unwrap()
        .1)
}

/// Maximum `split.count` representable in llama.cpp's five-digit
/// `<prefix>-NNNNN-of-MMMMM.gguf` shard filename format.
pub(crate) const MAX_SPLIT_SHARDS: u64 = 99_999;

fn shard_err(name: &std::ffi::OsStr, detail: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("split GGUF {}: {detail}", name.to_string_lossy())
}

/// Parse the two digit runs from [`split_gguf_stem`], allowing leading zeroes.
/// Callers check the index against the total so they can name the offending
/// file in a split.
pub(crate) fn parse_gguf_shard_numbers(index: &str, total: &str) -> anyhow::Result<(u64, u64)> {
    let number = |digits: &str, field: &str| {
        digits
            .parse::<u64>()
            .ok()
            .filter(|&n| n <= MAX_SPLIT_SHARDS)
            .with_context(|| {
                format!("invalid shard {field} {digits} in filename suffix (maximum {MAX_SPLIT_SHARDS})")
            })
    };
    Ok((number(index, "index")?, number(total, "count")?))
}

fn split_suffix(name: &std::ffi::OsStr) -> anyhow::Result<Option<(u64, u64)>> {
    let name_str = name.to_string_lossy();
    let base = name_str.rsplit(['/', '\\']).next().unwrap_or(&name_str);
    let Some((_, idx, total)) = strip_gguf_ext(base).and_then(split_gguf_stem) else {
        return Ok(None);
    };
    parse_gguf_shard_numbers(idx, total)
        .map(Some)
        .map_err(|err| shard_err(name, err))
}

/// Validates and orders pre-parsed GGUF shard headers, returning each entry
/// with its parsed header (`None` only for unreadable files when no shard
/// declares `split.count > 1`). When any shard declares `split.count` in
/// `2..=MAX_SPLIT_SHARDS`, every shard must parse cleanly, declare an integer
/// `split.no`, agree on `split.count`, match any `-<index>-of-<count>`
/// filename suffix against its header, cover every slot `0..split.count`
/// without gaps or duplicates, agree on any declared `general.architecture`,
/// `general.file_type`, and `split.tensors.count` (with total tensor count
/// matching `split.tensors.count` when declared), and contain no duplicate
/// tensor names. Confirmed non-split extras (such as `imatrix.gguf`) are
/// dropped; unreadable, out-of-range, or mismatched shards fail naming the
/// file.
fn validate_and_order_gguf_shards<T: Ord>(
    shards: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, T)>,
) -> anyhow::Result<Vec<(std::ffi::OsString, Option<crate::gguf::Info>, T)>> {
    let mut split: Vec<(u64, u64, std::ffi::OsString, crate::gguf::Info, T)> = Vec::new();
    let mut plain: Vec<(std::ffi::OsString, crate::gguf::Info, T)> = Vec::new();
    let mut unreadable: Vec<(std::ffi::OsString, T, anyhow::Error)> = Vec::new();

    for (name, info, item) in shards {
        match info {
            Ok(info) => match info.metadata.get("split.count") {
                None => plain.push((name, info, item)),
                Some(val) => match val.as_u64() {
                    Some(count) if (2..=MAX_SPLIT_SHARDS).contains(&count) => {
                        let Some(no) = info.u64("split.no") else {
                            return Err(shard_err(
                                &name,
                                format_args!(
                                    "header declares split.count={count} without a valid split.no"
                                ),
                            ));
                        };
                        split.push((no, count, name, info, item));
                    }
                    Some(1) => plain.push((name, info, item)),
                    Some(count) if count > MAX_SPLIT_SHARDS => {
                        return Err(shard_err(
                            &name,
                            format_args!(
                                "header declares split.count={count} exceeding maximum {MAX_SPLIT_SHARDS}"
                            ),
                        ));
                    }
                    Some(count) => {
                        return Err(shard_err(
                            &name,
                            format_args!("header declares invalid split.count={count}"),
                        ));
                    }
                    None => {
                        return Err(shard_err(
                            &name,
                            "header declares invalid non-integer split.count",
                        ));
                    }
                },
            },
            Err(err) => unreadable.push((name, item, err)),
        }
    }

    for (name, _, _) in &plain {
        if let Some((idx, total)) = split_suffix(name)? {
            if total > 1 {
                return Err(shard_err(
                    name,
                    format_args!(
                        "filename indicates shard {idx} of {total}, \
                         but header has no split.count > 1"
                    ),
                ));
            }
        }
    }

    for (name, _, err) in &unreadable {
        if let Some((_, total)) = split_suffix(name)? {
            if total > 1 {
                return Err(shard_err(
                    name,
                    format_args!("corrupt or unreadable shard: {err:#}"),
                ));
            }
        }
    }

    if split.is_empty() {
        let mut all: Vec<(std::ffi::OsString, Option<crate::gguf::Info>, T)> = plain
            .into_iter()
            .map(|(n, info, item)| (n, Some(info), item))
            .chain(unreadable.into_iter().map(|(n, item, _)| (n, None, item)))
            .collect();
        all.sort_by(|a, b| (&a.0, &a.2).cmp(&(&b.0, &b.2)));
        return Ok(all);
    }

    if let Some((name, _, err)) = unreadable.into_iter().next() {
        return Err(shard_err(
            &name,
            format_args!("corrupt or unreadable shard: {err:#}"),
        ));
    }

    let expected = split[0].1;
    let mut slots: std::collections::BTreeMap<u64, (std::ffi::OsString, crate::gguf::Info, T)> =
        std::collections::BTreeMap::new();
    for (no, count, name, info, item) in split {
        if count != expected {
            return Err(shard_err(
                &name,
                format_args!("header declares split.count={count}, expected {expected}"),
            ));
        }
        if let Some((file_idx, file_count)) = split_suffix(&name)? {
            if no.checked_add(1) != Some(file_idx) || file_count != count {
                return Err(shard_err(
                    &name,
                    format_args!(
                        "filename indicates shard {file_idx} of {file_count}, \
                         but header declares split.no={no} of {count}"
                    ),
                ));
            }
        }
        if no >= expected || slots.contains_key(&no) {
            return Err(shard_err(
                &name,
                format_args!("out-of-range or duplicate split.no={no} for {expected} shards"),
            ));
        }
        slots.insert(no, (name, info, item));
    }

    let found = slots.len() as u64;
    anyhow::ensure!(
        found == expected,
        "split GGUF declares {expected} shards, found {found}"
    );

    // Cross-check shard metadata and tensor inventory in `split.no` order
    // (`0..expected`). Secondary shards generated by `llama-gguf-split`
    // normally omit `general.architecture` and `general.file_type`, so keys
    // are checked whenever present and must agree across declaring shards.
    let mut expected_arch: Option<&str> = None;
    let mut expected_file_type: Option<u64> = None;
    let mut expected_tensors: Option<u64> = None;
    let mut total_tensors: u64 = 0;
    let tensor_cap = slots.values().fold(0usize, |acc, (_, info, _)| {
        acc.saturating_add(info.tensor_names.len())
    });
    let mut seen_tensors: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(tensor_cap);

    let check_u64_key = |expected_val: &mut Option<u64>,
                         name: &std::ffi::OsStr,
                         info: &crate::gguf::Info,
                         key: &str|
     -> anyhow::Result<()> {
        if let Some(val) = info.metadata.get(key) {
            let Some(v) = val.as_u64() else {
                return Err(shard_err(
                    name,
                    format_args!("header declares invalid non-integer {key}"),
                ));
            };
            match *expected_val {
                None => *expected_val = Some(v),
                Some(prev) if prev != v => {
                    return Err(shard_err(
                        name,
                        format_args!("header declares {key}={v}, expected {prev}"),
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    };

    for (name, info, _) in slots.values() {
        if let Some(val) = info.metadata.get("general.architecture") {
            let Some(arch) = val.as_str() else {
                return Err(shard_err(
                    name,
                    "header declares invalid non-string general.architecture",
                ));
            };
            match expected_arch {
                None => expected_arch = Some(arch),
                Some(prev) if prev != arch => {
                    return Err(shard_err(
                        name,
                        format_args!(
                            "header declares general.architecture={arch:?}, expected {prev:?}"
                        ),
                    ));
                }
                Some(_) => {}
            }
        }

        check_u64_key(&mut expected_file_type, name, info, "general.file_type")?;
        check_u64_key(&mut expected_tensors, name, info, "split.tensors.count")?;

        total_tensors = total_tensors
            .checked_add(info.tensor_count)
            .ok_or_else(|| shard_err(name, "split GGUF tensor count overflow across shards"))?;

        for tensor in &info.tensor_names {
            if !seen_tensors.insert(tensor.as_str()) {
                return Err(shard_err(
                    name,
                    format_args!("duplicate tensor name {tensor:?}"),
                ));
            }
        }
    }

    if let Some(expected_total) = expected_tensors {
        anyhow::ensure!(
            total_tensors == expected_total,
            "split GGUF declares split.tensors.count={expected_total}, \
             found {total_tensors} tensors across {expected} shards"
        );
    }

    Ok(slots
        .into_values()
        .map(|(name, info, item)| (name, Some(info), item))
        .collect())
}

/// Validates and orders candidate GGUF shards on disk for staging.
fn order_gguf_shards(
    shards: Vec<(std::ffi::OsString, PathBuf)>,
) -> anyhow::Result<Vec<(std::ffi::OsString, PathBuf)>> {
    let parsed = shards
        .into_iter()
        .map(|(name, src)| {
            let info = crate::gguf::read_info(&src);
            (name, info, src)
        })
        .collect();
    Ok(validate_and_order_gguf_shards(parsed)?
        .into_iter()
        .map(|(name, _, src)| (name, src))
        .collect())
}

/// Validates candidate GGUF layers at import/pull/create/build time using the
/// same split rules as [`order_gguf_shards`], excluding companion
/// projector/`mmproj` files when any non-projector GGUF weight layer is present
/// (falling back to the first GGUF layer otherwise, matching [`resolve_gguf`]).
pub(crate) fn validate_gguf_shards(
    candidates: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, bool)>,
) -> anyhow::Result<()> {
    let has_weight = candidates.iter().any(|(_, _, is_mmproj)| !*is_mmproj);
    let selected: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, ())> = if has_weight {
        candidates
            .into_iter()
            .filter(|(_, _, is_mmproj)| !*is_mmproj)
            .map(|(name, info, _)| (name, info, ()))
            .collect()
    } else {
        candidates
            .into_iter()
            .take(1)
            .map(|(name, info, _)| (name, info, ()))
            .collect()
    };
    validate_and_order_gguf_shards(selected)?;
    Ok(())
}

/// Seekable window into `[start, start + len)` of an underlying reader, used to
/// parse GGUF headers directly inside uncompressed tar blobs without extracting
/// multi-gigabyte layers to disk.
struct ReadSlice<'a, R> {
    reader: &'a mut R,
    start: u64,
    len: u64,
    pos: u64,
}

impl<'a, R: std::io::Seek> ReadSlice<'a, R> {
    fn new(reader: &'a mut R, start: u64, len: u64) -> std::io::Result<Self> {
        use std::io::SeekFrom;
        reader.seek(SeekFrom::Start(start))?;
        Ok(Self {
            reader,
            start,
            len,
            pos: 0,
        })
    }
}

impl<R: std::io::Read> std::io::Read for ReadSlice<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.len.saturating_sub(self.pos);
        if remaining == 0 {
            return Ok(0);
        }
        let max = buf.len().min(remaining as usize);
        let n = self.reader.read(&mut buf[..max])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: std::io::Seek> std::io::Seek for ReadSlice<'_, R> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        let next = match pos {
            std::io::SeekFrom::Start(n) => Some(n),
            std::io::SeekFrom::End(delta) => self.len.checked_add_signed(delta),
            std::io::SeekFrom::Current(delta) => self.pos.checked_add_signed(delta),
        }
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before start or past u64::MAX",
            )
        })?;
        let abs = self.start.checked_add(next).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek offset overflow")
        })?;
        self.reader.seek(std::io::SeekFrom::Start(abs))?;
        self.pos = next;
        Ok(self.pos)
    }
}

fn file_is_gguf(file: &mut std::fs::File) -> anyhow::Result<bool> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut magic = [0u8; 4];
    let is_gguf = match file.read_exact(&mut magic) {
        Ok(()) => &magic == b"GGUF",
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(e) => return Err(e.into()),
    };
    file.seek(SeekFrom::Start(0))?;
    Ok(is_gguf)
}

/// A GGUF inside an uncompressed tar. Ordered by path, as extracted files are.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TarGguf {
    path: PathBuf,
    offset: u64,
    size: u64,
}

impl TarGguf {
    fn file_name(&self) -> std::ffi::OsString {
        self.path.file_name().unwrap_or_default().to_owned()
    }
}

/// The weight GGUFs of an uncompressed tar (its mmproj files when it holds
/// nothing else), sorted.
fn tar_gguf_entries<R: std::io::Read + std::io::Seek>(
    reader: R,
    blob_len: u64,
) -> anyhow::Result<Vec<TarGguf>> {
    let mut archive = tar::Archive::new(reader);
    // Keyed by normalized full path (`layers::entry_target`) so later entries at
    // the same path (e.g. `tar --append` updates) overwrite earlier ones,
    // matching `layers::unpack_tar`.
    let mut entries: std::collections::BTreeMap<String, TarGguf> =
        std::collections::BTreeMap::new();
    for entry in archive.entries_with_seek().context("read tar archive")? {
        let entry = entry.context("read tar entry")?;
        let layers::EntryTarget::File(norm_path) = layers::entry_target(&entry)? else {
            continue;
        };
        let offset = entry.raw_file_position();
        let size = entry.size();
        let end = offset
            .checked_add(size)
            .ok_or_else(|| anyhow!("tar entry {norm_path:?} body offset overflow"))?;
        anyhow::ensure!(
            end <= blob_len,
            "tar entry {norm_path:?} is truncated: declared {size} bytes at offset {offset} exceeds blob size {blob_len}"
        );
        let base = norm_path.rsplit('/').next().unwrap_or(&norm_path);
        if !is_gguf_filename(base) {
            continue;
        }
        let gguf = TarGguf {
            path: PathBuf::from(&norm_path),
            offset,
            size,
        };
        entries.insert(norm_path, gguf);
    }
    let mut all: Vec<TarGguf> = entries.into_values().collect();
    all.sort();
    let weights: Vec<_> = all
        .iter()
        .filter(|gguf| !is_mmproj_path(&gguf.path))
        .cloned()
        .collect();
    Ok(if weights.is_empty() { all } else { weights })
}

/// The header of `gguf` in the uncompressed tar `reader`.
fn read_tar_gguf_info<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    gguf: &TarGguf,
) -> anyhow::Result<crate::gguf::Info> {
    read_gguf_info_at(
        reader,
        gguf.offset,
        gguf.size,
        &gguf.path.display().to_string(),
    )
}

/// The header of the GGUF that is the `size` bytes at `offset` of `reader`.
pub(crate) fn read_gguf_info_at<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    offset: u64,
    size: u64,
    label: &str,
) -> anyhow::Result<crate::gguf::Info> {
    let slice = ReadSlice::new(reader, offset, size)?;
    crate::gguf::read_info_reader(slice, size, label)
}

fn inspect_tar_gguf_shards_reader<R: std::io::Read + std::io::Seek>(
    mut reader: R,
    blob_len: u64,
) -> anyhow::Result<Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>)>> {
    Ok(tar_gguf_entries(&mut reader, blob_len)?
        .into_iter()
        .map(|gguf| (gguf.file_name(), read_tar_gguf_info(&mut reader, &gguf)))
        .collect())
}

/// A GGUF whose header can be read without extracting anything.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GgufSource {
    /// The GGUF, or the uncompressed tar blob holding it.
    path: PathBuf,
    tar_entry: Option<TarGguf>,
}

impl GgufSource {
    fn file(path: PathBuf) -> Self {
        GgufSource {
            path,
            tar_entry: None,
        }
    }

    fn read_info(&self) -> anyhow::Result<crate::gguf::Info> {
        let Some(gguf) = &self.tar_entry else {
            return crate::gguf::read_info(&self.path);
        };
        read_tar_gguf_info(&mut crate::verify::open_regular_blob(&self.path)?, gguf)
    }
}

/// The GGUFs inside a tar layer's blob. Empty for a compressed layer, which
/// has to be extracted first, or a tar that will not parse.
fn stored_tar_ggufs(
    store_path: &Path,
    layer: &crate::storage::oci::Descriptor,
) -> Vec<(std::ffi::OsString, GgufSource)> {
    if layers::is_compressed_layer(layer) {
        return Vec::new();
    }
    let entries = raw_blob_path(store_path, layer).and_then(|path| {
        let blob = crate::verify::open_regular_blob(&path)?;
        let len = blob.metadata()?.len();
        Ok((tar_gguf_entries(blob, len)?, path))
    });
    let Ok((entries, path)) = entries else {
        return Vec::new();
    };
    entries
        .into_iter()
        .map(|gguf| {
            let name = gguf.file_name();
            let source = GgufSource {
                path: path.clone(),
                tar_entry: Some(gguf),
            };
            (name, source)
        })
        .collect()
}

/// Validates split GGUF shards in a manifest stored in `store_path` (for fresh
/// OCI registry pulls and cached pull checks). Raw blobs and uncompressed tar
/// layers are inspected directly in `blobs/sha256` without extracting to cache;
/// if any weight layer is a compressed tar archive, validation is deferred to
/// load time (`resolve_gguf`) to avoid decompressing multi-GB archives twice or
/// validating a partial shard subset.
pub(crate) fn validate_stored_gguf_splits(
    store_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> anyhow::Result<()> {
    let weight_layers = gguf_weight_layers(manifest);
    if weight_layers.is_empty() {
        return Ok(());
    }

    let mut shards: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, ())> = Vec::new();
    for layer in weight_layers {
        let layer_hex = digest_hex(&layer.digest)?;
        let blob_path = store_path.join("blobs").join("sha256").join(layer_hex);
        let mut file = crate::verify::open_regular_blob(&blob_path)?;
        let blob_len = file
            .metadata()
            .with_context(|| format!("stat {}", blob_path.display()))?
            .len();
        let is_raw = is_raw_gguf_media_type(&layer.media_type) || file_is_gguf(&mut file)?;
        if is_raw {
            let name = layer_default_gguf_name(layer, Some(layer_hex));
            let label = blob_path.display().to_string();
            shards.push((
                name,
                crate::gguf::read_info_reader(file, blob_len, &label),
                (),
            ));
        } else if !layers::is_compressed_layer(layer) {
            let found = inspect_tar_gguf_shards_reader(file, blob_len)?;
            anyhow::ensure!(!found.is_empty(), "no .gguf in tar layer {}", layer.digest);
            for (name, info) in found {
                shards.push((name, info, ()));
            }
        } else {
            return Ok(());
        }
    }

    validate_and_order_gguf_shards(shards)?;
    Ok(())
}

/// Cache directory suffix of a split GGUF's flattened layout, kept apart from
/// the full tree at `<manifest hex>` (see [`extract_model_layers`]).
pub(crate) const SPLIT_DIR_SUFFIX: &str = ".split";

/// Resolves a manifest's GGUF layers as `llama.cpp` loads them:
/// - Single-file models return the blob or extracted file directly (no copy).
/// - Multi-shard models (across raw layers, multiple tar layers, or one
///   multi-shard tar layer) hardlink every shard into `<cache>/<manifest hex>.split/`
///   in `split.no` order as `model-00001-of-MMMMM.gguf` ..
///   `model-MMMMM-of-MMMMM.gguf` (ignoring original prefix, case, and digit
///   width), along with any companion mmproj. When shards declare `split.count > 1`,
///   non-split GGUF files (such as `imatrix.gguf`) are left out, while corrupt,
///   incomplete, or filename-mismatched split sets fail. Files are hardlinked or copied,
///   never symlinked: containers mount only this directory.
fn resolve_gguf(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
    manifest: &crate::storage::oci::Manifest,
) -> anyhow::Result<Option<(PathBuf, Option<PathBuf>)>> {
    let Some((_, mmproj)) = gguf_layers(manifest) else {
        return Ok(None);
    };
    let weight_layers = gguf_weight_layers(manifest);

    let mut shards: Vec<(std::ffi::OsString, PathBuf)> = Vec::new();
    for layer in weight_layers {
        shards.extend(extract_gguf_layer_files(store_path, cache_path, layer)?);
    }

    let single = |primary_path: PathBuf| -> anyhow::Result<Option<(PathBuf, Option<PathBuf>)>> {
        let mmproj_path = mmproj
            .map(|l| extract_gguf_layer(store_path, cache_path, l))
            .transpose()
            .context("extracting companion mmproj file")?;
        Ok(Some((primary_path, mmproj_path)))
    };

    let ordered = order_gguf_shards(shards)?;
    if ordered.len() < 2 {
        return single(ordered.into_iter().next().unwrap().1);
    }

    let dir = cache_path.join(format!(
        "{}{SPLIT_DIR_SUFFIX}",
        digest_hex(manifest_digest)?
    ));
    let place_file = |name: &std::ffi::OsStr, src: &Path| -> anyhow::Result<PathBuf> {
        let size = std::fs::metadata(src)
            .with_context(|| format!("stat {}", src.display()))?
            .len();
        let dest = dir.join(name);
        cache_layer_file(src, &dest, size)?;
        Ok(dest)
    };

    let total = ordered.len();
    for (idx, (_, src)) in ordered.iter().enumerate() {
        let name = format!("model-{:05}-of-{total:05}.gguf", idx + 1);
        place_file(std::ffi::OsStr::new(&name), src)?;
    }
    let first = dir.join(format!("model-00001-of-{total:05}.gguf"));
    let mmproj_path = mmproj
        .map(|l| -> anyhow::Result<PathBuf> {
            let src = extract_gguf_layer(store_path, cache_path, l)?;
            let name = layer_filepath(l)
                .and_then(|p| Path::new(p).file_name())
                .filter(|n| is_mmproj_name(&n.to_string_lossy()))
                .unwrap_or_else(|| std::ffi::OsStr::new("mmproj.gguf"));
            place_file(name, &src)
        })
        .transpose()
        .context("extracting companion mmproj file")?;
    Ok(Some((first, mmproj_path)))
}

/// Every `.gguf` (or `.gguf_v2`) file under `dir`, in name order.
fn find_ggufs(dir: &Path) -> Vec<PathBuf> {
    walkdir::WalkDir::new(dir)
        .sort_by_file_name()
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file() && is_gguf_fs_path(e.path()))
        .map(walkdir::DirEntry::into_path)
        .collect()
}

/// True if the file at `path` starts with the GGUF magic.
fn blob_is_gguf(path: &Path) -> bool {
    use std::io::Read as _;
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map(|()| &magic == b"GGUF")
        .unwrap_or(false)
}

/// The content-addressed blob of a layer, as stored.
fn raw_blob_path(
    store_path: &Path,
    layer: &crate::storage::oci::Descriptor,
) -> anyhow::Result<PathBuf> {
    let p = store_path
        .join("blobs")
        .join("sha256")
        .join(digest_hex(&layer.digest)?);
    if !p.exists() {
        anyhow::bail!(
            "missing blob {} for layer {:?}",
            layer.digest,
            layer_filepath(layer)
        );
    }
    Ok(p)
}

/// A raw layer's blob under its original file name as
/// `<cache>/<digest>/<filename>`: the name carries the variant
/// (`distilled` selects the sampling schedule).
fn named_blob_path(
    store_path: &Path,
    cache_path: &Path,
    layer: &crate::storage::oci::Descriptor,
) -> anyhow::Result<PathBuf> {
    let blob = raw_blob_path(store_path, layer)?;
    let Some(name) = layer_filepath(layer).and_then(|p| Path::new(p).file_name()) else {
        return Ok(blob);
    };
    let dir = cache_path.join(digest_hex(&layer.digest)?);
    let link = dir.join(name);
    cache_layer_file(&blob, &link, layer.size)?;
    Ok(link)
}

/// Ollama's `model.Capability` values reported in `/api/show`'s
/// `capabilities` array (`ollama run` reads them to set `opts.MultiModal`).
pub const CAPABILITY_COMPLETION: &str = "completion";
pub const CAPABILITY_VISION: &str = "vision";
/// Produces embeddings instead of text; such a model has no `"completion"`.
pub const CAPABILITY_EMBEDDING: &str = "embedding";
/// Answers typed questions instead of generating text (ollama's
/// `CapabilityDecision`); such a model has no `"completion"`.
pub const CAPABILITY_DECISION: &str = "decision";
/// The chat template renders a request's `tools`.
pub const CAPABILITY_TOOLS: &str = "tools";
/// The chat template handles reasoning.
pub const CAPABILITY_THINKING: &str = "thinking";
/// Generates images (a latent diffusion model) — ollama's
/// `CapabilityImage`. Such a model has no `"completion"`.
pub const CAPABILITY_IMAGE: &str = "image";
pub const CAPABILITY_VIDEO: &str = "video";
pub const CAPABILITY_AUDIO: &str = "audio";

/// The part of ollama's `Model.Capabilities()` (server/images.go) a
/// manifest alone can answer, without extracting or opening a GGUF:
/// `"completion"`, `"decision"` or `"embedding"` for safetensors, plus
/// `"vision"` when a companion mmproj layer is present
/// (`projectorCapabilities`) or the CNCF config's
/// `config.capabilities.inputTypes` lists `"image"` (`configCapabilities`).
pub fn capabilities(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> Vec<String> {
    // Shape written by crate::hf::oci::build_cncf_manifest.
    let config: Option<serde_json::Value> = store
        .read_blob(&manifest.config.digest)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let config_types = |key: &str| -> Vec<String> {
        config
            .as_ref()
            .and_then(|v| {
                v.get("config")?
                    .get("capabilities")?
                    .get(key)?
                    .as_array()
                    .cloned()
            })
            .unwrap_or_default()
            .iter()
            .filter_map(|t| t.as_str().map(str::to_string))
            .collect()
    };

    // A diffusion model generates media instead of text: its capabilities
    // are exactly the output types it was pulled with. A Diffusers-layout
    // repo pulled before those were recorded still generates images.
    let outputs = config_types("outputTypes");
    if outputs.iter().any(|t| t == CAPABILITY_IMAGE)
        || manifest.layers.iter().any(|l| diffusion_role(l).is_some())
        || is_diffusers_manifest(manifest)
    {
        let mut caps: Vec<String> = outputs
            .into_iter()
            .filter(|t| t == CAPABILITY_IMAGE || t == CAPABILITY_VIDEO || t == CAPABILITY_AUDIO)
            .collect();
        if caps.is_empty() {
            caps.push(CAPABILITY_IMAGE.to_string());
        }
        return caps;
    }

    // decoder + audio encoder only transcribes
    if has_audio_encoder_layer(manifest) {
        return vec![CAPABILITY_AUDIO.to_string()];
    }

    let kind = match manifest_format(manifest) {
        Some(ModelFormat::SafeTensors) => {
            listed_safetensors_capability(store, manifest, MAX_COMPRESSED_TEXT)
        }
        _ => CAPABILITY_COMPLETION,
    };
    let mut caps = vec![kind.to_string()];

    let config_says_image = config_types("inputTypes").iter().any(|t| t == "image");

    if has_projector_layer(manifest)
        || config_says_image
        || native_layout_has_vision(store, manifest)
    {
        caps.push(CAPABILITY_VISION.to_string());
    }
    caps
}

/// Whether `manifest` is in Mistral's native layout and its `params.json`
/// declares a vision encoder.
fn native_layout_has_vision(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> bool {
    mistral::manifest_is_native_layout(manifest)
        && manifest
            .layers
            .iter()
            .find(|l| layer_filepath(l) == Some(mistral::PARAMS_FILE))
            .and_then(|l| read_layer_text(store, l).ok())
            .and_then(|text| mistral::parse_params(text.as_bytes()))
            .is_some_and(|params| mistral::has_vision(&params))
}

/// Only inspect metadata beside the served config. A component in a
/// subdirectory can have its own modules.json even on a generation model.
fn listed_safetensors_capability(
    store: &OciStore,
    manifest: &crate::storage::oci::Manifest,
    limit: u64,
) -> &'static str {
    // A later member can change the served directory or replace a file.
    // Never classify a model from only a prefix of its metadata.
    let Ok(mut files) = listing_metadata(store, manifest, limit) else {
        return CAPABILITY_COMPLETION;
    };
    let paths: Vec<_> = files.iter().map(|(path, _)| path.as_str()).collect();
    let dir = safetensors_model_dir(Path::new(""), &paths);
    safetensors_capability(|name| {
        let path = dir.join(name);
        // As when extracting an updated archive, the last entry wins.
        let (_, text) = files.iter_mut().rev().find(|(p, _)| Path::new(p) == path)?;
        Some(std::mem::take(text))
    })
}

fn listing_metadata(
    store: &OciStore,
    manifest: &crate::storage::oci::Manifest,
    limit: u64,
) -> anyhow::Result<Vec<(String, String)>> {
    use std::io::Read;

    let mut files = Vec::new();
    let mut remaining = limit;
    for layer in &manifest.layers {
        let Some((true, encoding)) = layers::parse_media_type(&layer.media_type) else {
            continue;
        };
        let first = files.len();
        let mut inspect = |path: &str, size: u64, reader: &mut dyn Read| -> anyhow::Result<()> {
            if capability_file(path) {
                remaining = remaining
                    .checked_sub(size)
                    .context("metadata exceeds listing budget")?;
                let mut text = String::new();
                anyhow::ensure!(
                    reader.take(size).read_to_string(&mut text)? as u64 == size,
                    "incomplete metadata file"
                );
                files.push((path.to_owned(), text));
            }
            Ok(())
        };
        match encoding {
            Encoding::Raw => {
                let Some(path) = layer_filepath(layer)
                    .filter(|p| capability_file(p) && crate::sources::is_safe_relative_path(p))
                else {
                    continue;
                };
                let mut file = layers::open_layer(store.root(), layer, Compression::None)?;
                inspect(path, layer.size, &mut file)?;
            }
            Encoding::Tar(_) if draft_filepath(layer).is_some() => continue,
            Encoding::Tar(Compression::None) => {
                // Seek past weights even when they precede the config.
                let file = std::fs::File::open(raw_blob_path(store.root(), layer)?)?;
                inspect_tar(tar::Archive::new(file).entries_with_seek()?, &mut inspect)?;
            }
            Encoding::Tar(compression) => {
                anyhow::ensure!(
                    layer.size <= limit,
                    "compressed layer exceeds listing budget"
                );
                let reader = layers::open_layer(store.root(), layer, compression)?;
                let mut archive = tar::Archive::new(reader.take(limit));
                inspect_tar(archive.entries()?, &mut inspect)?;
                // Exhausting Take between members looks like a clean EOF to tar.
                anyhow::ensure!(archive.into_inner().limit() > 0, "incomplete tar listing");
            }
        }
        // place_tar_layer walks each extracted tree in file-name order.
        // Compare components (e.g. a/ before a-alt/), preserving layer order
        // and the last value of a repeated entry.
        files[first..].sort_by(|a, b| Path::new(&a.0).cmp(Path::new(&b.0)));
    }
    Ok(files)
}

fn capability_file(path: &str) -> bool {
    matches!(
        path.rsplit('/').next(),
        Some("config.json" | DIFFUSERS_MODEL_INDEX | "modules.json")
    )
}

fn inspect_tar<R: std::io::Read>(
    entries: tar::Entries<'_, R>,
    mut inspect: impl FnMut(&str, u64, &mut dyn std::io::Read) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for entry in entries {
        let mut entry = entry?;
        if let layers::EntryTarget::File(path) = layers::entry_target(&entry)? {
            inspect(&path, entry.size(), &mut entry)?;
        }
    }
    Ok(())
}

/// A mounted directory has no layer manifest.
pub(crate) fn dir_safetensors_capability(dir: &Path) -> &'static str {
    safetensors_capability(|name| read_safetensors_metadata(dir, name))
}

fn read_safetensors_metadata(dir: &Path, name: &str) -> Option<String> {
    let path = dir.join(name);
    let meta = path.metadata().ok()?;
    if !meta.is_file() || (name == "modules.json" && meta.len() > MAX_COMPRESSED_TEXT) {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

/// A model's architecture can be shared by chat and embedding checkpoints
/// (e.g. Qwen3ForCausalLM). Use the module Sentence Transformers declares.
fn is_embedding_pipeline(text: &str) -> bool {
    serde_json::from_str::<Vec<serde_json::Value>>(text).is_ok_and(|modules| {
        modules.iter().any(|module| {
            matches!(
                module["type"].as_str(),
                Some(
                    "sentence_transformers.models.Pooling"
                        | "sentence_transformers.sentence_transformer.modules.pooling.Pooling"
                )
            )
        })
    })
}

fn safetensors_capability(mut file: impl FnMut(&str) -> Option<String>) -> &'static str {
    if file("config.json").is_some_and(|text| is_decision_config(&text)) {
        CAPABILITY_DECISION
    } else if file("modules.json").is_some_and(|text| is_embedding_pipeline(&text)) {
        CAPABILITY_EMBEDDING
    } else {
        CAPABILITY_COMPLETION
    }
}

/// Whether a `config.json` is a decision model's: its architecture is
/// `<name>ForDecision`, as a chat model's is `<name>ForCausalLM`. The
/// safetensors counterpart of [`crate::gguf::Info::is_decision`].
fn is_decision_config(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config).is_ok_and(|config| {
        config["architectures"][0]
            .as_str()
            .is_some_and(|arch| arch.ends_with("ForDecision"))
    })
}

/// [`is_decision_config`] for the safetensors directory `dir`.
pub fn dir_is_decision(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json")).is_ok_and(|text| is_decision_config(&text))
}

/// `caps` (from [`capabilities`]) plus what only the GGUF header and chat
/// template say, in ollama's order: `"embedding"` for a pooling model,
/// `"decision"` for a decision model or `"audio"` for a speech model, in
/// place of `"completion"`, then `"tools"` and `"thinking"` from the
/// template. A media, embedding, decision or speech model has no chat to
/// equip and keeps what it has.
pub fn model_capabilities(
    mut caps: Vec<String>,
    gguf: Option<&crate::gguf::Info>,
    template: Option<&str>,
) -> Vec<String> {
    let Some(completion) = caps.iter().position(|c| c == CAPABILITY_COMPLETION) else {
        return caps;
    };
    if gguf.is_some_and(|info| info.is_embedding()) {
        caps[completion] = CAPABILITY_EMBEDDING.to_string();
        return caps;
    }
    if gguf.is_some_and(|info| info.is_decision()) {
        caps[completion] = CAPABILITY_DECISION.to_string();
        return caps;
    }
    if gguf.is_some_and(|info| info.is_speech()) {
        caps[completion] = CAPABILITY_AUDIO.to_string();
        return caps;
    }
    let Some(template) = template else {
        return caps;
    };
    if crate::chat_template::handles_tools(template) {
        caps.push(CAPABILITY_TOOLS.to_string());
    }
    if crate::chat_template::thinking_controls(template).thinks {
        caps.push(CAPABILITY_THINKING.to_string());
    }
    caps
}

/// `caps` (from [`capabilities`]) as the projector's own header says: without
/// `"vision"` when it reads no images ([`capabilities`] takes any projector for
/// vision), and with `"audio"` when it reads audio. `None` (no readable header)
/// leaves `caps` as they are.
pub fn with_projector_caps(
    mut caps: Vec<String>,
    projector: Option<&crate::gguf::Info>,
) -> Vec<String> {
    let Some(projector) = projector.map(crate::gguf::Info::projector_caps) else {
        return caps;
    };
    if !projector.vision {
        caps.retain(|c| c != CAPABILITY_VISION);
    }
    if projector.audio && !caps.iter().any(|c| c == CAPABILITY_AUDIO) {
        let at = caps
            .iter()
            .position(|c| c == CAPABILITY_VISION)
            .or_else(|| caps.iter().position(|c| c == CAPABILITY_COMPLETION))
            .map_or(caps.len(), |i| i + 1);
        caps.insert(at, CAPABILITY_AUDIO.to_string());
    }
    caps
}

/// What a stored model can do, as `/api/show` and `llmman show` list it: what
/// its manifest says ([`capabilities`]), corrected by the headers of its
/// projector and weights and by its chat template.
pub fn stored_capabilities(
    store: &OciStore,
    manifest: &crate::storage::oci::Manifest,
    projector: Option<&crate::gguf::Info>,
    gguf: Option<&crate::gguf::Info>,
    template: Option<&str>,
) -> Vec<String> {
    let caps = with_projector_caps(capabilities(store, manifest), projector);
    model_capabilities(caps, gguf, template)
}

/// Whether the manifest holds a companion mmproj layer, extracted or not.
pub fn has_projector_layer(manifest: &crate::storage::oci::Manifest) -> bool {
    gguf_layers(manifest).is_some_and(|(_, mmproj)| mmproj.is_some())
}

/// Whether the manifest holds a speech-LM audio encoder layer, extracted or not.
pub fn has_audio_encoder_layer(manifest: &crate::storage::oci::Manifest) -> bool {
    manifest
        .layers
        .iter()
        .any(|l| is_gguf_layer(l) && is_audio_encoder_layer(l))
}

/// The GGUF layer `is_role` picks, extracted like an mmproj file; `None` if the model has none.
fn resolve_role_gguf(
    store_path: &Path,
    cache_path: &Path,
    model_ref: &str,
    is_role: fn(&crate::storage::oci::Descriptor) -> bool,
    what: &str,
) -> anyhow::Result<Option<PathBuf>> {
    let store = OciStore::open(store_path)?;
    let desc = store
        .find(model_ref)
        .with_context(|| format!("model not found in store: {model_ref}"))?;
    let manifest = store.read_manifest(&desc.digest)?;
    manifest
        .layers
        .iter()
        .find(|l| is_gguf_layer(l) && is_role(l))
        .map(|l| extract_gguf_layer(store_path, cache_path, l))
        .transpose()
        .with_context(|| format!("extracting the {what} file"))
}

/// The audio encoder GGUF stored beside the speech-LM decoder `model_ref`.
pub fn resolve_audio_encoder(
    store_path: &Path,
    cache_path: &Path,
    model_ref: &str,
) -> anyhow::Result<Option<PathBuf>> {
    resolve_role_gguf(
        store_path,
        cache_path,
        model_ref,
        is_audio_encoder_layer,
        "audio encoder",
    )
}

/// The DFlash2 draft GGUF stored beside the speech-LM decoder `model_ref`.
pub fn resolve_speculative_draft(
    store_path: &Path,
    cache_path: &Path,
    model_ref: &str,
) -> anyhow::Result<Option<PathBuf>> {
    resolve_role_gguf(
        store_path,
        cache_path,
        model_ref,
        is_speculative_draft_layer,
        "speculative draft",
    )
}

/// Where [`TreeScope::Full`] puts a model's bundled draft model.
const DRAFT_SUBDIR: &str = "draft";

/// The draft model stored with the model of `manifest_digest`: a GGUF file, or
/// the directory of a safetensors one; `None` if it has none, or the model is
/// a mounted directory and not in the store.
pub fn resolve_bundled_draft(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
) -> anyhow::Result<Option<PathBuf>> {
    let Ok(manifest) = OciStore::open(store_path)?.read_manifest(manifest_digest) else {
        return Ok(None);
    };
    let layers: Vec<_> = manifest
        .layers
        .iter()
        .filter_map(|l| Some((draft_filepath(l)?, l)))
        .collect();
    if let Some((_, layer)) = layers.iter().find(|(path, _)| is_gguf_filename(path)) {
        return extract_gguf_layer(store_path, cache_path, layer)
            .map(Some)
            .context("extracting the draft model");
    }
    let Some((_, config)) = layers.iter().find(|(path, _)| *path == "config.json") else {
        return Ok(None);
    };
    // Not in the model's own directory, which engines search for weights. A
    // layer's directory is what `gc` knows, and another model may share the
    // layer but not the rest of the draft.
    let root = cache_path
        .join(digest_hex(&config.digest)?)
        .join(digest_hex(manifest_digest)?);
    for (path, layer) in layers {
        anyhow::ensure!(
            crate::sources::is_safe_relative_path(path),
            "unsafe draft model path {path:?}"
        );
        cache_layer_file(
            &raw_blob_path(store_path, layer)?,
            &root.join(path),
            layer.size,
        )
        .with_context(|| format!("cache {path} of the draft model"))?;
    }
    Ok(Some(root))
}

/// The bytes of `manifest`'s bundled draft model.
pub fn bundled_draft_size(manifest: &crate::storage::oci::Manifest) -> u64 {
    manifest
        .layers
        .iter()
        .filter(|l| draft_filepath(l).is_some())
        .map(|l| l.size)
        .sum()
}

/// Whether a split shard 0 header still needs sibling shards read to populate
/// `reported_parameter_count` or `quantization`. When shard 0 already declares
/// a non-zero `general.parameter_count` and either carries tensors or a
/// recognised `general.file_type`, sibling shards are not opened.
fn shard_zero_needs_siblings(info: &crate::gguf::Info) -> bool {
    let has_params = info.u64("general.parameter_count").is_some_and(|n| n > 0);
    let has_quant = info.quantization.is_some()
        || info
            .u64("general.file_type")
            .and_then(crate::gguf::file_type_name)
            .is_some();
    !(has_params && has_quant)
}

/// Validates and summarizes candidate GGUF shards in one pass via
/// [`validate_and_order_gguf_shards`].
///
/// - On `Ok`: for a validated split set (`split.count > 1`), returns shard 0
///   with `parameter_count` summed across every ordered shard (and
///   `quantization` falling back to later shards for `--split-no-tensor-first`);
///   for non-split files, returns the first ordered header (zeroing
///   `parameter_count` when more than one file is present).
/// - On `Err`: returns `fallback` (if any) with `parameter_count = 0`.
fn sum_gguf_shards<T: Ord>(
    shards: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, T)>,
    fallback: Option<crate::gguf::Info>,
) -> Option<crate::gguf::Info> {
    match validate_and_order_gguf_shards(shards) {
        Ok(ordered) => {
            let total = ordered.len();
            let mut iter = ordered.into_iter();
            let (_, Some(mut primary), _) = iter.next()? else {
                return None;
            };
            if primary.u64("split.count").is_some_and(|c| c > 1) {
                for (_, info, _) in iter {
                    if let Some(info) = info {
                        primary.parameter_count =
                            primary.parameter_count.saturating_add(info.parameter_count);
                        if primary.quantization.is_none() {
                            primary.quantization = info.quantization;
                        }
                    }
                }
            } else if total > 1 {
                primary.parameter_count = 0;
            }
            Some(primary)
        }
        Err(_) => {
            let mut info = fallback?;
            info.parameter_count = 0;
            Some(info)
        }
    }
}

/// Collects candidate primary GGUF weight files for `manifest` sorted by
/// `(filename, path)` to match `resolve_gguf`, without reading any GGUF
/// headers. Also reports whether any weight layer can only be read once it is
/// extracted into `cache_path`.
fn gguf_weight_sources(
    store_path: &Path,
    cache_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> (Vec<(std::ffi::OsString, Option<GgufSource>)>, bool) {
    let weight_layers = gguf_weight_layers(manifest);
    if weight_layers.is_empty() {
        return (Vec::new(), false);
    }

    let mut sources: Vec<(std::ffi::OsString, Option<GgufSource>)> = Vec::new();
    let mut pending_extraction = false;
    for layer in weight_layers {
        let hex = digest_hex(&layer.digest).ok();
        let default_name = || layer_default_gguf_name(layer, hex);
        if let Some(path) = raw_blob_path(store_path, layer)
            .ok()
            .filter(|p| blob_is_gguf(p))
        {
            sources.push((default_name(), Some(GgufSource::file(path))));
            continue;
        }
        let cached = hex
            .map(|h| cached_weight_ggufs(cache_path, h))
            .unwrap_or_default();
        for path in &cached {
            let name = path
                .file_name()
                .map(std::ffi::OsStr::to_owned)
                .unwrap_or_else(default_name);
            sources.push((name, Some(GgufSource::file(path.clone()))));
        }
        if cached.is_empty() {
            let stored = stored_tar_ggufs(store_path, layer);
            if stored.is_empty() {
                pending_extraction = true;
                sources.push((default_name(), None));
            }
            sources.extend(stored.into_iter().map(|(name, src)| (name, Some(src))));
        }
    }

    // Order candidate sources by `(filename, path)` to match `resolve_gguf`
    // (`validate_and_order_gguf_shards`).
    sources.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    (sources, pending_extraction)
}

type GgufShardEntry<S> = (
    std::ffi::OsString,
    anyhow::Result<crate::gguf::Info>,
    Option<S>,
);

fn read_gguf_source<S>(
    source: Option<&S>,
    read_info: &mut impl FnMut(&S) -> anyhow::Result<crate::gguf::Info>,
) -> anyhow::Result<crate::gguf::Info> {
    match source {
        Some(s) => read_info(s),
        None => Err(anyhow!("GGUF layer not extracted")),
    }
}

/// Shared probe/sum tail for stored ([`read_gguf_info_from_sources`]) and
/// mounted ([`dir_gguf_info_with_reader`]) GGUF readers.
///
/// When `probe_res` (already read from `sources[probe_idx]`) is shard 0 of a
/// matching split set and either `sum_siblings` is `false` or shard 0 already
/// carries a non-zero `general.parameter_count` and quantization metadata,
/// returns shard 0 immediately without opening sibling shards. Otherwise reads
/// each remaining source once, picks the fallback via `select_fallback`, and
/// delegates validation/summing to [`sum_gguf_shards`].
fn probe_and_sum_gguf_sources<S: Ord>(
    sources: Vec<(std::ffi::OsString, Option<S>)>,
    probe_idx: usize,
    probe_res: anyhow::Result<crate::gguf::Info>,
    sum_siblings: bool,
    mut read_info: impl FnMut(&S) -> anyhow::Result<crate::gguf::Info>,
    select_fallback: impl FnOnce(&[GgufShardEntry<S>]) -> Option<crate::gguf::Info>,
) -> Option<crate::gguf::Info> {
    if let Ok(ref info) = probe_res {
        let is_split_zero = info.u64("split.no") == Some(0)
            && info.u64("split.count").is_some_and(|count| {
                count > 1
                    && match split_suffix(&sources[probe_idx].0) {
                        Ok(Some((idx, total))) if total > 1 => idx == 1 && total == count,
                        Ok(_) => true,
                        Err(_) => false,
                    }
            });
        if is_split_zero && (!sum_siblings || !shard_zero_needs_siblings(info)) {
            let mut info = probe_res.ok()?;
            info.parameter_count = 0;
            return Some(info);
        }
    }

    let mut probe_res = Some(probe_res);
    let shards: Vec<GgufShardEntry<S>> = sources
        .into_iter()
        .enumerate()
        .map(|(idx, (name, source))| {
            let info = if idx == probe_idx {
                probe_res.take().unwrap()
            } else {
                read_gguf_source(source.as_ref(), &mut read_info)
            };
            (name, info, source)
        })
        .collect();

    let fallback = select_fallback(&shards);
    sum_gguf_shards(shards, fallback)
}

/// Reads the primary GGUF header from sorted candidate `sources`, opening
/// sibling shards only when needed.
///
/// - Probes shard 0 first (preferring a unique `00001-of-NNNNN` filename suffix
///   so non-split extras sorting earlier do not trigger extra reads).
/// - When shard 0 declares `split.count > 1` and either `sum_siblings` is
///   `false` (e.g. `chat_template`) or shard 0 already has a non-zero
///   `general.parameter_count` and quantization metadata, returns shard 0
///   immediately without reading sibling shards.
/// - When a split set is present but shard 0 is unavailable, returns `None`
///   rather than substituting a later shard's header.
fn read_gguf_info_from_sources<S: Ord>(
    sources: Vec<(std::ffi::OsString, Option<S>)>,
    sum_siblings: bool,
    mut read_info: impl FnMut(&S) -> anyhow::Result<crate::gguf::Info>,
) -> Option<crate::gguf::Info> {
    if sources.is_empty() {
        return None;
    }

    if sources.len() == 1 {
        let mut info = read_gguf_source(sources[0].1.as_ref(), &mut read_info).ok()?;
        if info.u64("split.count").is_some_and(|c| c > 1) {
            if info.u64("split.no") != Some(0) {
                return None;
            }
            info.parameter_count = 0;
        } else if split_suffix(&sources[0].0)
            .map_or(true, |suffix| suffix.is_some_and(|(_, total)| total > 1))
        {
            // A malformed split suffix is not evidence of a complete model.
            info.parameter_count = 0;
        }
        return Some(info);
    }

    // Prefer a unique filename-identified shard 0 (`-00001-of-NNNNN`) so a
    // split model with a leading non-split extra still probes shard 0 first.
    let mut shard0_hint: Option<usize> = None;
    let mut multiple_hints = false;
    for (idx, (name, _)) in sources.iter().enumerate() {
        if let Ok(Some((1, total))) = split_suffix(name) {
            if total > 1 {
                if shard0_hint.is_some() {
                    multiple_hints = true;
                    break;
                }
                shard0_hint = Some(idx);
            }
        }
    }
    let probe_idx = if !multiple_hints {
        shard0_hint.unwrap_or(0)
    } else {
        0
    };

    let probe_res = read_gguf_source(sources[probe_idx].1.as_ref(), &mut read_info);
    probe_and_sum_gguf_sources(
        sources,
        probe_idx,
        probe_res,
        sum_siblings,
        read_info,
        |shards| {
            // Fallback when shard validation fails: keep shard 0 if any split shard is
            // present (returning `None` if shard 0 itself is unavailable rather than
            // exposing a later shard's keys as model_info), or keep `sources[0]` when
            // no split shard was found.
            let mut saw_split = false;
            let mut shard0_fallback = None;
            let mut plain0_fallback = None;
            for (idx, (_, res, _)) in shards.iter().enumerate() {
                let Ok(info) = res else { continue };
                if info.u64("split.count").is_some_and(|c| c > 1) {
                    saw_split = true;
                    if info.u64("split.no") == Some(0) && shard0_fallback.is_none() {
                        shard0_fallback = Some(info.clone());
                    }
                } else if idx == 0 {
                    plain0_fallback = Some(info.clone());
                }
            }
            if saw_split {
                shard0_fallback
            } else {
                plain0_fallback
            }
        },
    )
}

/// Like [`gguf_info`], also reporting whether any primary weight layer can
/// only be read once it is extracted into `cache_path` (so callers that cache
/// `ModelFacts` defer caching until all weight shards are available).
pub fn gguf_info_checked(
    store_path: &Path,
    cache_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> (Option<crate::gguf::Info>, bool) {
    let (sources, pending_extraction) = gguf_weight_sources(store_path, cache_path, manifest);
    let info = read_gguf_info_from_sources(sources, true, GgufSource::read_info);
    (info, pending_extraction)
}

/// The model's parsed GGUF header: the blob as stored, a file inside an
/// uncompressed tar layer, or a tar layer already extracted. For split GGUF
/// sets, metadata comes from shard 0 (or `None` if shard 0 is unavailable) and
/// `parameter_count` is summed across sibling shards only when shard 0 lacks a
/// non-zero `general.parameter_count` (or quantization metadata). Like
/// [`chat_template`] it extracts nothing itself, so a read-only caller never
/// copies a checkout into the cache.
/// `None` for a checkout-layout model, or a header that will not parse.
pub fn gguf_info(
    store_path: &Path,
    cache_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> Option<crate::gguf::Info> {
    gguf_info_checked(store_path, cache_path, manifest).0
}

/// The GGUF header of the companion mmproj layer, read like [`gguf_info`].
/// `None` without a projector, for one in a compressed layer not extracted
/// yet, or for a header that will not parse.
pub fn projector_info(
    store_path: &Path,
    cache_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> Option<crate::gguf::Info> {
    let (_, projector) = gguf_layers(manifest)?;
    let projector = projector?;
    raw_blob_path(store_path, projector)
        .ok()
        .filter(|p| blob_is_gguf(p))
        .or_else(|| cached_gguf(cache_path, digest_hex(&projector.digest).ok()?))
        .map(GgufSource::file)
        .or_else(|| {
            let (_, source) = stored_tar_ggufs(store_path, projector).into_iter().next()?;
            Some(source)
        })?
        .read_info()
        .ok()
}

/// Ollama's `api.ShowResponse.Template`: the model's chat template, read
/// without extracting anything (a read-only `/api/show` must not copy a
/// checkout into the cache). A GGUF's `tokenizer.chat_template`, from
/// shard 0 as [`gguf_info`] finds it; else a checkout's `chat_template.jinja`,
/// or `tokenizer_config.json`'s `chat_template` (the `default` of
/// Transformers' named templates).
pub fn chat_template(
    store: &OciStore,
    store_path: &Path,
    cache_path: &Path,
    manifest: &crate::storage::oci::Manifest,
) -> Option<String> {
    if gguf_layers(manifest).is_some() {
        let (sources, _) = gguf_weight_sources(store_path, cache_path, manifest);
        return read_gguf_info_from_sources(sources, false, GgufSource::read_info)?
            .str("tokenizer.chat_template")
            .map(str::to_string);
    }
    checkout_chat_template(|name| {
        manifest
            .layers
            .iter()
            .find(|l| {
                layer_filepath(l)
                    .and_then(|p| Path::new(p).file_name())
                    .is_some_and(|f| f == name)
            })
            .and_then(|l| read_layer_text(store, l).ok())
    })
}

/// The checkout chat template of a model directory on disk.
pub fn dir_chat_template(dir: &Path) -> Option<String> {
    checkout_chat_template(|name| std::fs::read_to_string(dir.join(name)).ok())
}

/// A checkout's `chat_template.jinja`, else `tokenizer_config.json`'s
/// `chat_template`, from `file` (a file's text by name).
fn checkout_chat_template(file: impl Fn(&str) -> Option<String>) -> Option<String> {
    if let Some(jinja) = file("chat_template.jinja") {
        return Some(jinja);
    }
    let config: serde_json::Value = serde_json::from_str(&file("tokenizer_config.json")?).ok()?;
    let named_default = |entry: &serde_json::Value| {
        entry.get("name").and_then(serde_json::Value::as_str) == Some("default")
    };
    match config.get("chat_template")? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(named) => named.get("default")?.as_str().map(str::to_string),
        serde_json::Value::Array(named) => named
            .iter()
            .find(|e| named_default(e))
            .or_else(|| named.first())?
            .get("template")?
            .as_str()
            .map(str::to_string),
        _ => None,
    }
}

/// A manifest layer's text: the one file of a single-file tar layer (as
/// `llmman build` writes), else the blob itself (as HuggingFace and cloud
/// pulls store docs and configs).
pub fn read_layer_text(
    store: &OciStore,
    layer: &crate::storage::oci::Descriptor,
) -> anyhow::Result<String> {
    use std::io::Read as _;
    let blob = match layers::tar_compression(layer) {
        Compression::None => store.read_blob(&layer.digest)?,
        compression => {
            // bounded: the layer does not decide how far it inflates
            let mut text = Vec::new();
            layers::open_layer(store.root(), layer, compression)?
                .take(MAX_COMPRESSED_TEXT)
                .read_to_end(&mut text)?;
            text
        }
    };
    if blob.len() >= 512 {
        let mut archive = tar::Archive::new(std::io::Cursor::new(&blob));
        if let Ok(entries) = archive.entries() {
            for mut entry in entries.flatten() {
                let mut s = String::new();
                if entry.header().entry_type().is_file() && entry.read_to_string(&mut s).is_ok() {
                    return Ok(s);
                }
            }
        }
    }
    Ok(String::from_utf8_lossy(&blob).into_owned())
}

/// The most [`read_layer_text`] reads out of a compressed layer.
const MAX_COMPRESSED_TEXT: u64 = 64 << 20;

/// Every GGUF a tar layer was already extracted to: the files directly in
/// its cache directory, else those of its extracted tree.
fn cached_ggufs(cache_path: &Path, layer_hex: &str) -> Vec<PathBuf> {
    let layer_dir = cache_path.join(layer_hex);
    let direct: Vec<PathBuf> = std::fs::read_dir(&layer_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_gguf_fs_path(p))
        .collect();
    if !direct.is_empty() {
        return direct;
    }
    layers::extracted_files(&layer_dir)
        .map(|dir| find_ggufs(&dir))
        .unwrap_or_default()
}

/// The GGUF a tar layer was already extracted to, if any: the one
/// [`extract_gguf_layer`] picks.
fn cached_gguf(cache_path: &Path, layer_hex: &str) -> Option<PathBuf> {
    cached_weight_ggufs(cache_path, layer_hex)
        .into_iter()
        .next()
}

/// Every primary weight GGUF a tar layer was already extracted to (falling
/// back to all GGUF files if every one looks like mmproj), if any.
fn cached_weight_ggufs(cache_path: &Path, layer_hex: &str) -> Vec<PathBuf> {
    let ggufs = cached_ggufs(cache_path, layer_hex);
    let weights: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| !is_mmproj_path(p))
        .cloned()
        .collect();
    if weights.is_empty() {
        ggufs
    } else {
        weights
    }
}

/// The manifest's primary GGUF layer and its companion mmproj layer, if
/// any. Prefers a non-mmproj-named layer as primary so an mmproj file
/// that sorts first isn't taken for the model; falls back to the first
/// layer if every one looks like mmproj.
fn gguf_layers(
    manifest: &crate::storage::oci::Manifest,
) -> Option<(
    &crate::storage::oci::Descriptor,
    Option<&crate::storage::oci::Descriptor>,
)> {
    let layers: Vec<&crate::storage::oci::Descriptor> = manifest
        .layers
        .iter()
        .filter(|l| is_model_or_projector_gguf(l))
        .collect();
    let primary = *layers
        .iter()
        .find(|l| !is_mmproj_layer(l))
        .or(layers.first())?;
    let mmproj = layers
        .iter()
        .copied()
        .find(|l| is_mmproj_layer(l) && l.digest != primary.digest);
    Some((primary, mmproj))
}

/// Primary weight GGUF layers of `manifest` (excluding companion projectors
/// and sidecars), falling back to [`gguf_layers`]'s primary layer when every
/// GGUF layer looks like a projector.
fn gguf_weight_layers(
    manifest: &crate::storage::oci::Manifest,
) -> Vec<&crate::storage::oci::Descriptor> {
    let Some((primary, _)) = gguf_layers(manifest) else {
        return Vec::new();
    };
    let weights: Vec<&crate::storage::oci::Descriptor> = manifest
        .layers
        .iter()
        .filter(|l| is_model_or_projector_gguf(l) && !is_mmproj_layer(l))
        .collect();
    if weights.is_empty() {
        vec![primary]
    } else {
        weights
    }
}

/// Which [`ModelPath`] variant a manifest resolves to — see [`stored_format`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Gguf,
    SafeTensors,
    Diffusion,
    /// Diffusers-layout safetensors — see [`ModelPath::Omni`].
    Omni,
    /// OpenVINO IR (`.xml` + `.bin` pair) — see [`ModelPath::OpenVino`].
    OpenVino,
}

impl ModelFormat {
    /// The same vocabulary [`ModelPath::format`] reports.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelFormat::Gguf => "gguf",
            ModelFormat::SafeTensors => "safetensors",
            ModelFormat::Diffusion => "diffusion",
            ModelFormat::Omni => "omni",
            ModelFormat::OpenVino => "openvino",
        }
    }
}

/// [`resolve_model`]'s classification: diffusion > GGUF > Diffusers
/// (omni) > safetensors > OpenVINO IR, `None` for "no servable model layer".
pub fn manifest_format(manifest: &crate::storage::oci::Manifest) -> Option<ModelFormat> {
    if manifest.layers.iter().any(|l| diffusion_role(l).is_some()) {
        Some(ModelFormat::Diffusion)
    } else if gguf_layers(manifest).is_some() {
        Some(ModelFormat::Gguf)
    } else if is_diffusers_manifest(manifest) {
        Some(ModelFormat::Omni)
    } else if manifest.layers.iter().any(is_safetensors_layer) {
        Some(ModelFormat::SafeTensors)
    } else if is_openvino_ir_manifest(manifest) {
        Some(ModelFormat::OpenVino)
    } else {
        None
    }
}

/// A Diffusers pack whose pipeline `crate::mediagen` runs itself.
fn is_native_diffusers(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> bool {
    manifest
        .layers
        .iter()
        .find(|l| is_diffusers_index_layer(l))
        .and_then(|l| read_layer_text(store, l).ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            v.get("_class_name")?
                .as_str()
                .map(crate::mediagen::is_native_pipeline)
        })
        .unwrap_or(false)
}

/// True when `manifest`'s ModelPack config explicitly declares
/// `config.format == "openvino"` and at least one recognized ModelPack layer
/// is present. Lets large annotation-free compressed OpenVINO archives resolve
/// without decompressing their payloads during read-only format probing; actual
/// `.xml`/`.bin` pair presence is still enforced by [`openvino_model_dir`].
fn is_openvino_config(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> bool {
    if !manifest
        .layers
        .iter()
        .any(|l| layers::parse_media_type(&l.media_type).is_some())
    {
        return false;
    }
    store
        .read_blob(&manifest.config.digest)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| {
            v.get("config")?
                .get("format")?
                .as_str()
                .map(|s| s.eq_ignore_ascii_case("openvino"))
        })
        .unwrap_or(false)
}

/// [`manifest_format`], but a Diffusers pack whose pipeline `crate::mediagen`
/// runs is [`ModelFormat::Diffusion`] rather than [`ModelFormat::Omni`].
pub fn stored_manifest_format(
    store: &OciStore,
    manifest: &crate::storage::oci::Manifest,
) -> Option<ModelFormat> {
    match manifest_format(manifest) {
        Some(ModelFormat::Omni) if is_native_diffusers(store, manifest) => {
            Some(ModelFormat::Diffusion)
        }
        None if is_openvino_config(store, manifest) => Some(ModelFormat::OpenVino),
        f => f,
    }
}

/// Whether the stored `model_ref` is in Mistral's native layout (see
/// [`mistral`]); `false` when its manifest cannot be read.
pub fn stored_is_mistral_native(store_path: &Path, model_ref: &str) -> bool {
    OciStore::open(store_path)
        .and_then(|store| {
            let desc = store.find(model_ref)?;
            store.read_manifest(&desc.digest)
        })
        .is_ok_and(|manifest| mistral::manifest_is_native_layout(&manifest))
}

/// The "nothing servable" error, naming the file extensions that were there.
fn no_servable_layer(model_ref: &str, manifest: &crate::storage::oci::Manifest) -> anyhow::Error {
    let exts: std::collections::HashSet<String> = manifest
        .layers
        .iter()
        .filter_map(|l| layer_filepath(l))
        .filter_map(|p| Path::new(p).extension()?.to_str().map(|e| e.to_lowercase()))
        .collect();
    if exts.is_empty() {
        anyhow!("no servable model layer found in {model_ref}")
    } else {
        anyhow!(
            "no servable model layer in {model_ref} — found {exts:?} files; \
             llmman serve supports GGUF (llama-server/ds4) and safetensors (vllm/vllm-omni/sglang/mlx)"
        )
    }
}

/// What [`resolve_model`] would resolve `model_ref` to, read off its
/// manifest without extracting anything (for `serve --pull-only`, which only
/// needs to know which engine's image to pull).
pub fn stored_format(store_path: &Path, model_ref: &str) -> anyhow::Result<ModelFormat> {
    let store = OciStore::open(store_path)?;
    let desc = store
        .find(model_ref)
        .with_context(|| format!("model not found in store: {model_ref}"))?;
    let manifest = store.read_manifest(&desc.digest)?;
    stored_manifest_format(&store, &manifest).ok_or_else(|| no_servable_layer(model_ref, &manifest))
}

/// Resolve `model_ref` (already present in the `OciStore` at `store_path`)
/// to either a `.gguf` file or an extracted safetensors directory, caching
/// any extraction under `cache_path`.
pub fn resolve_model(
    store_path: &Path,
    cache_path: &Path,
    model_ref: &str,
) -> anyhow::Result<ModelPath> {
    let store = OciStore::open(store_path)?;
    let desc = store
        .find(model_ref)
        .with_context(|| format!("model not found in store: {model_ref}"))?;
    let manifest = store.read_manifest(&desc.digest)?;

    let Some(format) = stored_manifest_format(&store, &manifest) else {
        return Err(no_servable_layer(model_ref, &manifest));
    };

    // ── Diffusers pipeline → crate::mediagen ──────────────────────────────
    if format == ModelFormat::Diffusion && manifest_format(&manifest) == Some(ModelFormat::Omni) {
        let (root, placed) = extract_model_tree(
            store_path,
            cache_path,
            &desc.digest,
            &manifest,
            TreeScope::Servable,
        )?;
        let files: std::collections::BTreeMap<String, PathBuf> = placed
            .into_iter()
            .map(|p| {
                let path = root.join(&p);
                (p, path)
            })
            .collect();
        let model = files
            .get(DIFFUSERS_MODEL_INDEX)
            .cloned()
            .ok_or_else(|| anyhow!("{model_ref}: {DIFFUSERS_MODEL_INDEX} was not extracted"))?;
        return Ok(ModelPath::Diffusion(DiffusionPaths {
            model,
            files,
            ..Default::default()
        }));
    }

    // ── diffusion → crate::mediagen ───────────────────────────────────────
    if format == ModelFormat::Diffusion {
        let (primary, _) = gguf_layers(&manifest)
            .ok_or_else(|| anyhow!("{model_ref}: diffusion model has no transformer GGUF layer"))?;
        // Every file keeps its name (see named_blob_path); a GGUF in a tar
        // layer is extracted.
        let named = |l: &crate::storage::oci::Descriptor| -> anyhow::Result<PathBuf> {
            let raw = raw_blob_path(store_path, l);
            if is_gguf_layer(l) && !raw.as_ref().is_ok_and(|p| blob_is_gguf(p)) {
                extract_gguf_layer(store_path, cache_path, l)
            } else if raw.is_ok()
                && (is_gguf_layer(l) || l.media_type == crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW)
            {
                named_blob_path(store_path, cache_path, l)
            } else {
                anyhow::bail!(
                    "{model_ref}: unsupported layer {} ({})",
                    l.digest,
                    l.media_type
                )
            }
        };
        let mut paths = DiffusionPaths {
            model: named(primary)?,
            ..Default::default()
        };
        for l in &manifest.layers {
            // raw layers only: a tar layer's blob is the archive, not the file
            if let (Some(fp), true) = (layer_filepath(l), l.media_type.ends_with(".raw")) {
                paths
                    .files
                    .insert(fp.to_string(), named_blob_path(store_path, cache_path, l)?);
            }
            let Some(role) = diffusion_role(l) else {
                continue;
            };
            let p = named(l)?;
            match role {
                "vae" => paths.vae = Some(p),
                "audio_vae" => paths.audio_vae = Some(p),
                "text_proj" => paths.text_proj = Some(p),
                "text_encoder" => paths.text_encoder = Some(p),
                // Cosmos3's is safetensors its generation path does not use
                "vision_encoder" if is_gguf_layer(l) => paths.vision_encoder = Some(p),
                "vision_encoder" | "sound_tokenizer" => {}
                other => {
                    eprintln!("[llmman] {model_ref}: ignoring layer with unknown role {other:?}")
                }
            }
        }
        return Ok(ModelPath::Diffusion(paths));
    }

    // ── GGUF → llama-server ────────────────────────────────────────────────
    if let Some((primary_path, mmproj_path)) =
        resolve_gguf(store_path, cache_path, &desc.digest, &manifest)
            .with_context(|| format!("{model_ref}: resolving GGUF model"))?
    {
        if mmproj_path.is_some() {
            eprintln!("[llmman] {model_ref}: found companion mmproj file");
        }
        return Ok(ModelPath::Gguf(primary_path, mmproj_path));
    }

    // ── OpenVINO IR → external runtime (e.g. OpenVINO Model Server) ─────
    if format == ModelFormat::OpenVino {
        let model_dir = extract_openvino_dir(store_path, cache_path, &desc.digest, &manifest)?;
        return Ok(ModelPath::OpenVino(model_dir));
    }

    // ── safetensors → vllm / vllm-omni / mlx_lm.server ──────────────────
    let model_dir = extract_safetensors_dir(store_path, cache_path, &desc.digest, &manifest)?.dir;
    Ok(match format {
        ModelFormat::Omni => ModelPath::Omni(model_dir),
        _ => {
            debug_assert_eq!(format, ModelFormat::SafeTensors);
            ModelPath::SafeTensors(model_dir)
        }
    })
}

/// The `.gguf` (or `.gguf_v2`) files at the root of `dir`, by name.
fn root_ggufs(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut ggufs: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read model directory {}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| is_gguf_fs_path(p) && p.is_file())
        .collect();
    ggufs.sort();
    Ok(ggufs)
}

fn is_mmproj_path(p: &Path) -> bool {
    p.file_name()
        .is_some_and(|n| is_mmproj_name(&n.to_string_lossy()))
}

fn split_gguf_prefix(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let (prefix, _, _) = strip_gguf_ext(name).and_then(split_gguf_stem)?;
    Some(prefix.to_string())
}

/// [`gguf_info`] of a mounted model directory on disk: reuses the primary file
/// [`resolve_model_dir`] picks and, when it belongs to a split set, validates
/// and sums `parameter_count` across its sibling shards via
/// [`validate_and_order_gguf_shards`] only when shard 0 lacks a non-zero
/// `general.parameter_count` (or quantization metadata). Returns `None` when
/// the split set's shard 0 is unavailable.
pub fn dir_gguf_info(dir: &Path) -> Option<crate::gguf::Info> {
    dir_gguf_info_with_reader(dir, crate::gguf::read_info)
}

fn dir_gguf_info_with_reader(
    dir: &Path,
    mut read_info: impl FnMut(&Path) -> anyhow::Result<crate::gguf::Info>,
) -> Option<crate::gguf::Info> {
    let ModelPath::Gguf(primary, mmproj) = resolve_model_dir(dir).ok()? else {
        return None;
    };
    let ggufs = root_ggufs(dir).ok()?;
    let files: Vec<PathBuf> = if is_mmproj_path(&primary) {
        ggufs
            .into_iter()
            .filter(|p| mmproj.as_ref() != Some(p))
            .collect()
    } else {
        ggufs.into_iter().filter(|p| !is_mmproj_path(p)).collect()
    };
    let mut first = read_info(&primary).ok()?;
    if first.u64("split.count").is_none_or(|c| c <= 1) {
        if files.len() > 1 {
            first.parameter_count = 0;
        }
        return Some(first);
    }
    let prefix = split_gguf_prefix(&primary);
    let sources: Vec<(std::ffi::OsString, Option<PathBuf>)> = files
        .into_iter()
        .filter(|p| split_gguf_prefix(p) == prefix)
        .map(|p| (p.file_name().unwrap_or_default().to_os_string(), Some(p)))
        .collect();
    let probe_idx = sources
        .iter()
        .position(|(_, p)| p.as_ref() == Some(&primary))?;

    let read_info = |p: &PathBuf| read_info(p);
    probe_and_sum_gguf_sources(sources, probe_idx, Ok(first), true, read_info, |shards| {
        shards[probe_idx]
            .1
            .as_ref()
            .ok()
            .filter(|info| info.u64("split.no") == Some(0))
            .cloned()
    })
}

/// What a model directory on disk is served as, as [`resolve_model`] says of a
/// stored one: a root `.gguf` (first non-`mmproj` is the model, first `mmproj`
/// its projector), else a root `config.json` (or the Mistral native layout,
/// see [`mistral`]) as safetensors. A Diffusers
/// pipeline is refused: the media backend loads it from the store.
pub fn resolve_model_dir(dir: &Path) -> anyhow::Result<ModelPath> {
    let ggufs = root_ggufs(dir)?;
    let is_draft = |p: &PathBuf| {
        p.file_name()
            .is_some_and(|n| is_draft_gguf(&n.to_string_lossy(), None))
    };
    if let Some(primary) = ggufs
        .iter()
        .find(|p| !is_mmproj_path(p) && !is_draft(p))
        .or_else(|| ggufs.iter().find(|p| !is_mmproj_path(p)))
        .or(ggufs.first())
    {
        let mmproj = ggufs.iter().find(|p| is_mmproj_path(p) && *p != primary);
        return Ok(ModelPath::Gguf(primary.clone(), mmproj.cloned()));
    }
    if dir.join(DIFFUSERS_MODEL_INDEX).is_file() {
        anyhow::bail!(
            "{} is a Diffusers pipeline ({DIFFUSERS_MODEL_INDEX}); a mounted directory can serve \
             a safetensors or GGUF model, and a pipeline only from the store",
            dir.display()
        );
    }
    if dir.join("config.json").is_file() || mistral::dir_is_native_layout(dir) {
        return Ok(ModelPath::SafeTensors(dir.to_path_buf()));
    }
    anyhow::bail!(
        "{} holds no model: expected config.json (safetensors) or a .gguf file at its root",
        dir.display()
    )
}

/// The model directory of an extracted checkout: the parent of the
/// shallowest `config.json` or `model_index.json` (a Diffusers repo has a
/// `config.json` per component, so "first in layer order" is wrong), else
/// the checkout root.
fn safetensors_model_dir(cache_dir: &Path, rel_paths: &[&str]) -> PathBuf {
    rel_paths
        .iter()
        .filter(|p| {
            Path::new(p)
                .file_name()
                .is_some_and(|n| n == "config.json" || n == DIFFUSERS_MODEL_INDEX)
        })
        .min_by_key(|p| p.matches('/').count())
        .and_then(|p| Path::new(p).parent())
        // `join("")` would leave a trailing separator on the root case.
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| cache_dir.join(parent))
        .unwrap_or_else(|| cache_dir.to_path_buf())
}

/// Which of a manifest's layers [`extract_model_tree`] places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeScope {
    /// Weights and their config files: what serving needs.
    Servable,
    /// Every layer, docs, code and datasets too.
    Full,
}

/// Places `manifest`'s ModelPack layers under `<cache>/<manifest hex>/` and
/// returns that directory with the paths placed, relative to it. A raw layer
/// goes to its `org.cncf.model.filepath`, a tar layer to the paths its entries
/// name; both as hardlinks. Two layers placing one path is an error.
/// Idempotent, and safe to call concurrently.
pub fn extract_model_tree(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
    manifest: &crate::storage::oci::Manifest,
    scope: TreeScope,
) -> anyhow::Result<(PathBuf, Vec<String>)> {
    extract_model_layers(store_path, cache_path, manifest_digest, manifest, |_, _| {
        scope == TreeScope::Full
    })
}

fn extract_model_layers(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
    manifest: &crate::storage::oci::Manifest,
    include_non_servable: impl Fn(usize, &crate::storage::oci::Descriptor) -> bool,
) -> anyhow::Result<(PathBuf, Vec<String>)> {
    let root = cache_path.join(digest_hex(manifest_digest)?);
    let mut placed = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for (idx, layer) in manifest.layers.iter().enumerate() {
        let Some((servable, encoding)) = layers::parse_media_type(&layer.media_type) else {
            continue;
        };
        if !servable && !include_non_servable(idx, layer) {
            continue;
        }
        let paths = match encoding {
            Encoding::Tar(_) if draft_filepath(layer).is_some() => {
                if !include_non_servable(idx, layer) {
                    continue;
                }
                let draft_root = root.join(DRAFT_SUBDIR);
                layers::place_tar_layer(store_path, cache_path, layer, &draft_root)?
                    .into_iter()
                    .map(|path| format!("{DRAFT_SUBDIR}/{path}"))
                    .collect()
            }
            Encoding::Tar(_) => layers::place_tar_layer(store_path, cache_path, layer, &root)?,
            Encoding::Raw => {
                let draft = draft_filepath(layer)
                    .filter(|_| include_non_servable(idx, layer))
                    .map(|path| format!("{DRAFT_SUBDIR}/{path}"));
                let Some(rel_path) = layer_filepath(layer).or(draft.as_deref()) else {
                    continue;
                };
                // The annotation is untrusted: "../../id_rsa" would escape the root.
                if !crate::sources::is_safe_relative_path(rel_path) {
                    eprintln!("[llmman] skipping layer with unsafe filepath {rel_path:?}");
                    continue;
                }
                let dest = root.join(rel_path);
                if !crate::hf::oci::is_reusable_blob(&dest, layer.size) {
                    let blob = raw_blob_path(store_path, layer)?;
                    cache_layer_file(&blob, &dest, layer.size)
                        .with_context(|| format!("cache {rel_path} from blob store"))?;
                    eprintln!("[llmman] cached {rel_path}");
                }
                vec![rel_path.to_owned()]
            }
        };
        for path in paths {
            // Which layer wins would otherwise depend on the files' sizes.
            anyhow::ensure!(seen.insert(path.clone()), "two layers place {path}");
            placed.push(path);
        }
    }
    Ok((root, placed))
}

/// The directory and metadata placed by the servable layers. A prior
/// full checkout can leave unrelated files in the same directory.
pub(crate) struct ExtractedSafetensors {
    pub(crate) dir: PathBuf,
    metadata: Vec<&'static str>,
}

impl ExtractedSafetensors {
    pub(crate) fn capability(&self) -> &'static str {
        safetensors_capability(|name| {
            if !self.metadata.contains(&name) {
                return None;
            }
            read_safetensors_metadata(&self.dir, name)
        })
    }
}

pub(crate) fn extract_safetensors_dir(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
    manifest: &crate::storage::oci::Manifest,
) -> anyhow::Result<ExtractedSafetensors> {
    let (cache_dir, placed) = extract_model_tree(
        store_path,
        cache_path,
        manifest_digest,
        manifest,
        TreeScope::Servable,
    )?;
    let rel_paths: Vec<&str> = placed.iter().map(String::as_str).collect();
    let dir = safetensors_model_dir(&cache_dir, &rel_paths);
    let relative = dir.strip_prefix(&cache_dir)?;
    let metadata = ["config.json", "modules.json"]
        .into_iter()
        .filter(|name| {
            let path = relative.join(name);
            placed.iter().any(|file| Path::new(file) == path)
        })
        .collect();
    Ok(ExtractedSafetensors { dir, metadata })
}

/// The model directory of an extracted OpenVINO IR checkout: the parent of the
/// shallowest extracted `<stem>.xml` / `<stem>.bin` pair, preferring
/// `openvino_model` when multiple pairs sit at the same depth.
fn openvino_model_dir(cache_dir: &Path, rel_paths: &[&str]) -> anyhow::Result<PathBuf> {
    let pairs = openvino_paired_xml_paths(rel_paths.iter().copied());
    let primary = pairs
        .into_iter()
        .min_by_key(|p| {
            let is_primary = split_openvino_file(p)
                .is_some_and(|(_, stem, _)| stem.eq_ignore_ascii_case("openvino_model"));
            (p.matches('/').count(), !is_primary, *p)
        })
        .ok_or_else(|| anyhow!("no OpenVINO IR (.xml/.bin) pair was extracted"))?;
    Ok(Path::new(primary)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| cache_dir.join(parent))
        .unwrap_or_else(|| cache_dir.to_path_buf()))
}

/// Extract CNCF-format OpenVINO IR layers (including paired `.xml`/`.bin`
/// filepath-annotated layers even if tagged as non-servable) and return the
/// directory holding the validated `.xml` and `.bin` files.
fn extract_openvino_dir(
    store_path: &Path,
    cache_path: &Path,
    manifest_digest: &str,
    manifest: &crate::storage::oci::Manifest,
) -> anyhow::Result<PathBuf> {
    let ir_layers = openvino_ir_layer_indices(manifest);
    let (cache_dir, placed) = extract_model_layers(
        store_path,
        cache_path,
        manifest_digest,
        manifest,
        |idx, _| ir_layers.contains(&idx),
    )?;
    let rel_paths: Vec<&str> = placed.iter().map(String::as_str).collect();
    openvino_model_dir(&cache_dir, &rel_paths)
}

/// A model's complete directory, as [`resolve_model_tree`] returns it.
#[derive(Debug)]
pub struct ModelTree {
    /// `<cache>/<manifest hex>`: every layer at its path in the artifact.
    pub root: PathBuf,
    /// The manifest the tree was built from.
    pub digest: String,
    /// What llmman would serve it as; `None` if it cannot (an ONNX export).
    pub format: Option<ModelFormat>,
}

/// Lays out every layer of `model_ref` (already in the store) as the model
/// directory under `cache_path` and returns it. See [`extract_model_tree`].
pub fn resolve_model_tree(
    store_path: &Path,
    cache_path: &Path,
    model_ref: &str,
) -> anyhow::Result<ModelTree> {
    let store = OciStore::open(store_path)?;
    let desc = store
        .find(model_ref)
        .with_context(|| format!("model not found in store: {model_ref}"))?;
    let manifest = store.read_manifest(&desc.digest)?;
    let (root, placed) = extract_model_tree(
        store_path,
        cache_path,
        &desc.digest,
        &manifest,
        TreeScope::Full,
    )?;
    anyhow::ensure!(
        !placed.is_empty(),
        "{model_ref} has no ModelPack file layers to extract"
    );
    let format = stored_manifest_format(&store, &manifest);
    if format == Some(ModelFormat::OpenVino) {
        let rel_paths: Vec<&str> = placed.iter().map(String::as_str).collect();
        openvino_model_dir(&root, &rel_paths)?;
    }
    Ok(ModelTree {
        root,
        digest: desc.digest,
        format,
    })
}

fn cache_layer_file(src: &Path, dest: &Path, layer_size: u64) -> anyhow::Result<()> {
    if crate::hf::oci::is_reusable_blob(dest, layer_size) {
        return Ok(());
    }
    std::fs::create_dir_all(dest.parent().context("no parent")?)?;
    link_or_copy_file(src, dest, layer_size)
}

/// Puts `src` at `dest`, replacing whatever is there: a hardlink, or a copy
/// where the filesystem cannot link. Renamed into place from a temporary
/// name, so a concurrent caller never finds `dest` missing or half done.
fn link_or_copy_file(src: &Path, dest: &Path, layer_size: u64) -> anyhow::Result<()> {
    let tmp = cache_copy_temp_path(dest);
    match std::fs::hard_link(src, &tmp) {
        Ok(()) => {
            let result = (|| {
                let actual_size = tmp
                    .symlink_metadata()
                    .with_context(|| format!("inspect hardlink {}", tmp.display()))?
                    .len();
                if actual_size != layer_size {
                    anyhow::bail!(
                        "blob {} is {actual_size} bytes, expected {layer_size}",
                        src.display()
                    );
                }
                rename_into_place(&tmp, dest, layer_size)
            })();
            // `rename` between two links of one file leaves `tmp` behind
            let _ = std::fs::remove_file(&tmp);
            result
        }
        Err(hardlink_error) => copy_file_atomic(src, dest, layer_size).with_context(|| {
            format!(
                "hardlink {} to {} failed: {hardlink_error}; copy failed",
                src.display(),
                dest.display()
            )
        }),
    }
}

fn copy_file_atomic(src: &Path, dest: &Path, layer_size: u64) -> anyhow::Result<()> {
    let tmp = cache_copy_temp_path(dest);
    let result = (|| {
        let copied = std::fs::copy(src, &tmp)
            .with_context(|| format!("copy {} to {}", src.display(), tmp.display()))?;
        if copied != layer_size {
            anyhow::bail!("copied {copied} bytes, expected {layer_size}");
        }
        rename_into_place(&tmp, dest, layer_size)
    })();
    if result.is_err() || tmp.exists() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Renames `tmp` to `dest`; a failure is fine if a concurrent caller already
/// placed a valid file there.
fn rename_into_place(tmp: &Path, dest: &Path, layer_size: u64) -> anyhow::Result<()> {
    match std::fs::rename(tmp, dest) {
        Ok(()) => Ok(()),
        Err(_) if crate::hf::oci::is_reusable_blob(dest, layer_size) => Ok(()),
        Err(e) => Err(e).with_context(|| format!("rename {} to {}", tmp.display(), dest.display())),
    }
}

fn cache_copy_temp_path(dest: &Path) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut tmp = dest.to_path_buf().into_os_string();
    tmp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    PathBuf::from(tmp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_matches_variant() {
        assert_eq!(
            ModelPath::Gguf(PathBuf::from("/x/m.gguf"), None).format(),
            "gguf"
        );
        assert_eq!(
            ModelPath::SafeTensors(PathBuf::from("/x")).format(),
            "safetensors"
        );
    }

    #[test]
    fn path_returns_inner_pathbuf() {
        let p = ModelPath::SafeTensors(PathBuf::from("/models/foo"));
        assert_eq!(p.path(), Path::new("/models/foo"));
    }

    #[test]
    fn mmproj_is_none_unless_explicitly_set() {
        let no_mmproj = ModelPath::Gguf(PathBuf::from("/x/m.gguf"), None);
        assert_eq!(no_mmproj.mmproj(), None);

        let with_mmproj = ModelPath::Gguf(
            PathBuf::from("/x/m.gguf"),
            Some(PathBuf::from("/x/mmproj-f16.gguf")),
        );
        assert_eq!(with_mmproj.mmproj(), Some(Path::new("/x/mmproj-f16.gguf")));

        // SafeTensors (vllm/mlx) has no equivalent separate-projector-file
        // convention.
        assert_eq!(ModelPath::SafeTensors(PathBuf::from("/x")).mmproj(), None);
    }

    fn model_dir(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for f in files {
            std::fs::write(dir.path().join(f), b"x").unwrap();
        }
        dir
    }

    #[test]
    fn a_directory_with_a_root_config_json_is_a_safetensors_model() {
        let dir = model_dir(&["config.json", "model-00001-of-00002.safetensors"]);
        match resolve_model_dir(dir.path()).unwrap() {
            ModelPath::SafeTensors(p) => assert_eq!(p, dir.path()),
            other => panic!("served as {}", other.format()),
        }
    }

    #[test]
    fn a_directory_gguf_is_the_first_file_that_is_not_the_projector() {
        let dir = model_dir(&[
            "mmproj-F16.gguf",
            "m-00002-of-00002.gguf",
            "m-00001-of-00002.gguf",
        ]);
        match resolve_model_dir(dir.path()).unwrap() {
            ModelPath::Gguf(p, mmproj) => {
                assert_eq!(p, dir.path().join("m-00001-of-00002.gguf"));
                assert_eq!(mmproj, Some(dir.path().join("mmproj-F16.gguf")));
            }
            other => panic!("served as {}", other.format()),
        }
    }

    #[test]
    fn a_directory_gguf_outranks_config_json_as_a_stored_one_does() {
        let dir = model_dir(&["config.json", "m.Q4_K_M.gguf"]);
        assert_eq!(resolve_model_dir(dir.path()).unwrap().format(), "gguf");
    }

    #[test]
    fn a_directory_chat_template_is_read_as_a_checkouts_is() {
        let dir = model_dir(&[]);
        assert_eq!(dir_chat_template(dir.path()), None);
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            br#"{"chat_template": "from config"}"#,
        )
        .unwrap();
        assert_eq!(
            dir_chat_template(dir.path()).as_deref(),
            Some("from config")
        );
        std::fs::write(dir.path().join("chat_template.jinja"), "from jinja").unwrap();
        assert_eq!(dir_chat_template(dir.path()).as_deref(), Some("from jinja"));
    }

    #[test]
    fn a_directory_without_a_model_or_with_a_pipeline_is_refused() {
        let empty = model_dir(&["README.md"]);
        let err = resolve_model_dir(empty.path()).err().unwrap().to_string();
        assert!(err.contains("holds no model"), "{err}");

        let pipeline = model_dir(&["model_index.json", "config.json"]);
        let err = resolve_model_dir(pipeline.path())
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("Diffusers pipeline"), "{err}");

        let missing = empty.path().join("nope");
        assert!(resolve_model_dir(&missing).is_err());
    }

    fn descriptor(digest: &str, filepath: &str) -> crate::storage::oci::Descriptor {
        let mut ann = std::collections::HashMap::new();
        ann.insert("org.cncf.model.filepath".to_string(), filepath.to_string());
        crate::storage::oci::Descriptor {
            media_type: "application/vnd.cncf.model.weight.v1.tar".into(),
            digest: digest.to_string(),
            size: 123,
            annotations: Some(ann),
        }
    }

    #[test]
    fn is_mmproj_layer_matches_filename_regardless_of_case_or_position() {
        assert!(is_mmproj_layer(&descriptor("sha256:a", "mmproj-F16.gguf")));
        assert!(is_mmproj_layer(&descriptor(
            "sha256:b",
            "Qwen3-VL-mmproj.gguf"
        )));
        assert!(!is_mmproj_layer(&descriptor(
            "sha256:c",
            "model.Q4_K_M.gguf"
        )));
    }

    fn manifest_with(
        layers: Vec<crate::storage::oci::Descriptor>,
    ) -> (OciStore, crate::storage::oci::Manifest) {
        // parallel tests can share a clock tick; the counter keeps their stores apart
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "llmman-modelpack-caps-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let store = OciStore::open(&dir).unwrap();
        let config = store
            .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
            .unwrap();
        let manifest = crate::storage::oci::Manifest {
            schema_version: 2,
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            artifact_type: None,
            config,
            layers,
            annotations: None,
        };
        (store, manifest)
    }

    #[test]
    fn capabilities_is_completion_only_without_a_projector() {
        let (store, m) = manifest_with(vec![descriptor("sha256:a", "model.Q4_K_M.gguf")]);
        assert_eq!(capabilities(&store, &m), vec!["completion"]);
    }

    /// A GGUF header, with `pooling_type` for an embedding model.
    fn gguf_header(pooling: bool) -> crate::gguf::Info {
        use crate::gguf::Value;
        let mut info = crate::gguf::Info::default();
        info.metadata.insert(
            "general.architecture".into(),
            Value::String("gemma3".into()),
        );
        if pooling {
            info.metadata
                .insert("gemma3.pooling_type".into(), Value::U32(1));
        }
        info
    }

    const TOOLS_AND_THINKING: &str =
        "{%- if tools %}{{ tools | tojson }}{%- endif %}{%- if enable_thinking %}<think>{%- endif %}";

    /// `tools` and `thinking` follow `vision`, as in ollama.
    #[test]
    fn model_capabilities_adds_what_the_template_handles() {
        let caps = |template: Option<&str>| {
            model_capabilities(
                vec!["completion".into(), "vision".into()],
                Some(&gguf_header(false)),
                template,
            )
        };
        assert_eq!(
            caps(Some(TOOLS_AND_THINKING)),
            ["completion", "vision", "tools", "thinking"]
        );
        assert_eq!(
            caps(Some("{%- if tools %}{{ tools }}{%- endif %}")),
            ["completion", "vision", "tools"]
        );
        assert_eq!(
            caps(Some("{%- if enable_thinking %}<think>{%- endif %}")),
            ["completion", "vision", "thinking"]
        );
        assert_eq!(
            caps(Some("{{ messages[0].content }}")),
            ["completion", "vision"]
        );
        // No template: what the manifest said.
        assert_eq!(caps(None), ["completion", "vision"]);
        // No GGUF header (a checkout): the template still counts.
        assert_eq!(
            model_capabilities(vec!["completion".into()], None, Some(TOOLS_AND_THINKING)),
            ["completion", "tools", "thinking"]
        );
    }

    /// A pooling model embeds instead of completing, template or not.
    #[test]
    fn model_capabilities_reports_a_pooling_model_as_embedding() {
        assert_eq!(
            model_capabilities(
                vec!["completion".into()],
                Some(&gguf_header(true)),
                Some(TOOLS_AND_THINKING)
            ),
            ["embedding"]
        );
        assert!(gguf_header(true).is_embedding());
        assert!(!gguf_header(false).is_embedding());
    }

    /// A decision model keeps its projector's vision.
    #[test]
    fn model_capabilities_reports_a_decision_model_as_decision() {
        use crate::gguf::Value;
        let mut header = gguf_header(false);
        header
            .metadata
            .insert("gemma3.decision.type".into(), Value::String("clef".into()));
        assert_eq!(
            model_capabilities(
                vec!["completion".into(), "vision".into()],
                Some(&header),
                Some(TOOLS_AND_THINKING)
            ),
            ["decision", "vision"]
        );
        assert!(header.is_decision());
        assert!(!gguf_header(false).is_decision());
    }

    /// A speech model transcribes: `audio` in place of `completion`, so
    /// listings agree with the 400 the daemon gives a chat request.
    #[test]
    fn model_capabilities_reports_a_speech_model_as_audio() {
        use crate::gguf::Value;
        let mut header = crate::gguf::Info::default();
        header.metadata.insert(
            "general.architecture".into(),
            Value::String("canary".into()),
        );
        assert_eq!(
            model_capabilities(
                vec!["completion".into()],
                Some(&header),
                Some(TOOLS_AND_THINKING)
            ),
            ["audio"]
        );
        assert!(header.is_speech());
        assert!(!gguf_header(false).is_speech());
    }

    /// A media model's capabilities are what it generates.
    #[test]
    fn model_capabilities_leaves_a_media_model_alone() {
        let media = vec!["image".to_string(), "video".to_string()];
        assert_eq!(
            model_capabilities(media.clone(), None, Some(TOOLS_AND_THINKING)),
            media
        );
    }

    /// A projector's header with the given `clip.has_<flag>_encoder` flags.
    fn projector_header(flags: &[&str]) -> crate::gguf::Info {
        let mut info = crate::gguf::Info::default();
        for flag in flags {
            info.metadata.insert(
                format!("clip.has_{flag}_encoder"),
                crate::gguf::Value::Bool(true),
            );
        }
        info
    }

    /// A speech-only projector (Soprano) is not vision; LFM3-Omni's is; one that
    /// only hears is audio. An unreadable header changes nothing.
    #[test]
    fn with_projector_caps_follows_the_projectors_own_header() {
        let caps = || vec!["completion".to_string(), "vision".to_string()];
        assert_eq!(
            with_projector_caps(caps(), Some(&projector_header(&["gen_audio"]))),
            ["completion"]
        );
        assert_eq!(
            with_projector_caps(caps(), Some(&projector_header(&["audio"]))),
            ["completion", "audio"]
        );
        assert_eq!(
            with_projector_caps(
                caps(),
                Some(&projector_header(&["vision", "audio", "gen_audio"]))
            ),
            ["completion", "vision", "audio"]
        );
        assert_eq!(with_projector_caps(caps(), None), ["completion", "vision"]);
        // Nothing to take away from a model that never had it.
        assert_eq!(
            with_projector_caps(vec!["completion".into()], Some(&projector_header(&[]))),
            ["completion"]
        );
    }

    #[test]
    fn capabilities_adds_vision_when_a_companion_mmproj_layer_is_present() {
        // Mirrors ollama's projectorCapabilities: any projector ⇒ vision.
        let (store, m) = manifest_with(vec![
            descriptor("sha256:a", "mmproj-F16.gguf"),
            descriptor("sha256:b", "model.Q4_K_M.gguf"),
        ]);
        assert_eq!(capabilities(&store, &m), vec!["completion", "vision"]);
        assert!(has_projector_layer(&m));
    }

    #[test]
    fn capabilities_a_lone_mmproj_named_gguf_is_the_model_not_a_projector() {
        let (store, m) = manifest_with(vec![descriptor("sha256:a", "mmproj-only.gguf")]);
        assert_eq!(capabilities(&store, &m), vec!["completion"]);
        assert!(!has_projector_layer(&m));
    }

    #[test]
    fn capabilities_two_mmproj_named_ggufs_load_with_a_projector_so_report_vision() {
        // resolve_model's fallback: first is primary, second is its mmproj.
        let (store, m) = manifest_with(vec![
            descriptor("sha256:a", "mmproj-model.gguf"),
            descriptor("sha256:b", "mmproj-F16.gguf"),
        ]);
        assert_eq!(capabilities(&store, &m), vec!["completion", "vision"]);
    }

    #[test]
    fn gguf_info_reads_the_header_of_the_stored_primary_layer() {
        let path = crate::gguf::write_test_gguf_with(&[]);
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (store, mut m) = manifest_with(vec![]);
        let mut d = store.write_blob(HF_GGUF_MEDIA_TYPE, &bytes).unwrap();
        d.annotations.get_or_insert_with(Default::default).insert(
            "org.cncf.model.filepath".to_string(),
            "model.gguf".to_string(),
        );
        m.layers = vec![d];
        let info = gguf_info(store.root(), Path::new("/nonexistent"), &m).expect("header");
        assert_eq!(info.architecture(), Some("llama"));
        assert_eq!(info.context_length(), Some(4096));
    }

    /// A checkout-layout model has no GGUF layer to read.
    #[test]
    fn gguf_info_is_none_without_a_gguf_layer() {
        let (store, m) = manifest_with(vec![descriptor("sha256:a", "model.safetensors")]);
        assert!(gguf_info(store.root(), Path::new("/nonexistent"), &m).is_none());
    }

    #[test]
    fn capabilities_honours_cncf_config_input_types_image() {
        // The exact shape hf::oci::build_cncf_manifest writes.
        let (store, mut m) = manifest_with(vec![descriptor("sha256:a", "model.gguf")]);
        m.config = store
            .write_blob(
                "application/vnd.cncf.model.config.v1+json",
                br#"{"descriptor":{},"modelfs":{"type":"layers","diffIds":[]},"config":{"format":"gguf","capabilities":{"inputTypes":["text","image"],"outputTypes":["text"]}}}"#,
            )
            .unwrap();
        assert_eq!(capabilities(&store, &m), vec!["completion", "vision"]);
    }

    #[test]
    fn a_checkpoint_whose_architecture_is_for_decision_is_a_decision_model() {
        let dir = tempfile::tempdir().unwrap();
        for (architecture, decides) in [
            ("NemotronForDecision", true),
            ("NemotronForCausalLM", false),
        ] {
            let config = format!(r#"{{"architectures": ["{architecture}"]}}"#);
            let (store, mut m) = manifest_with(vec![]);
            let raw = |kind: &str, path: &str, body: &[u8]| {
                let media = format!("application/vnd.cncf.model.{kind}.v1.raw");
                raw_layer(&store, &media, path, body)
            };
            let kind = if decides { "decision" } else { "completion" };
            // The checkpoint can be in a subdirectory; the shallowest config counts.
            for (at, weights, expected) in [
                ("", "model.safetensors", kind),
                ("runtime/", "runtime/model.safetensors", kind),
                // The GGUF is what is served, whatever the config beside it says.
                ("", "model.gguf", "completion"),
            ] {
                m.layers = vec![
                    raw("doc", "config.json", b"{}"),
                    raw("unknown", "config.json", b"{}"),
                    raw("weight.config", &format!("{at}part/config.json"), b"{}"),
                    raw(
                        "weight.config",
                        &format!("{at}config.json"),
                        config.as_bytes(),
                    ),
                    raw("weight", weights, b"weights"),
                ];
                let caps = capabilities(&store, &m);
                let caps = model_capabilities(caps, None, Some(TOOLS_AND_THINKING));
                assert_eq!(caps[0], expected, "{architecture} {weights}");
            }
            std::fs::write(dir.path().join("config.json"), config).unwrap();
            assert_eq!(dir_is_decision(dir.path()), decides);
        }
        assert!(!is_decision_config("{}"));
        assert!(!is_decision_config("not json"));
    }

    #[test]
    fn safetensors_embedding_needs_pooling_in_the_served_directory() {
        use crate::hf::oci::{MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW, MEDIA_TYPE_MODEL_WEIGHT_RAW};

        let (store, mut m) = manifest_with(vec![]);
        let config =
            |path, body: &[u8]| raw_layer(&store, MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW, path, body);
        // Qwen3 and Qwen3-Embedding share an architecture.
        let causal = br#"{"architectures":["Qwen3ForCausalLM"]}"#;
        let pool = br#"[{"type":"sentence_transformers.models.Pooling"}]"#;
        let path = "runtime/modules.json";
        m.layers = vec![
            raw_layer(
                &store,
                MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "runtime/model.safetensors",
                b"weights",
            ),
            config("runtime/config.json", causal),
            config("modules.json", pool),
            config("runtime/part/modules.json", pool),
            raw_layer(&store, "application/vnd.cncf.model.doc.v1.raw", path, pool),
        ];
        assert_eq!(capabilities(&store, &m), ["completion"]);
        for modules in [
            "not json",
            r#"{"type":"sentence_transformers.models.Pooling"}"#,
            r#"[{"type":"custom.Pooling","path":"1_Pooling"}]"#,
            r#"[{"type":"sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}]"#,
        ] {
            m.layers.push(config(path, modules.as_bytes()));
            assert_eq!(capabilities(&store, &m), ["completion"], "{modules}");
            m.layers.pop();
        }
        m.layers.push(config(path, pool));
        // A malformed top-level config still selects the top-level model.
        m.layers
            .retain(|l| layer_filepath(l) != Some("modules.json"));
        m.layers.push(config("config.json", &[0xff]));
        assert_eq!(capabilities(&store, &m), ["completion"]);
        m.layers.pop();
        let caps = model_capabilities(capabilities(&store, &m), None, Some(TOOLS_AND_THINKING));
        assert_eq!(caps, ["embedding"]);
    }

    #[test]
    fn safetensors_listing_matches_the_model_extracted_from_a_shared_tar() {
        let pool = br#"[{"type":"sentence_transformers.models.Pooling"}]"#;
        for suffix in ["tar", "tar+gzip", "tar+zstd"] {
            let (store, mut m) = manifest_with(vec![]);
            let weights = raw_layer(
                &store,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "runtime/model.safetensors",
                b"weights",
            );
            let mut config = tar_layer(
                &store,
                "weight.config",
                suffix,
                &[
                    // The archive order differs from extraction's directory walk.
                    ("runtime-alt/config.json", b"{}"),
                    ("runtime/config.json", b"{}"),
                    ("runtime/part/modules.json", b"[]"),
                    ("runtime/modules.json", pool),
                ],
            );
            if suffix == "tar+gzip" {
                config.annotations = None;
            }
            m.layers = vec![weights, config];

            assert_eq!(capabilities(&store, &m), ["embedding"], "{suffix}");
            if suffix != "tar" {
                // Simulate a compressed archive just over the listing budget
                // without adding a 64 MiB fixture to the suite.
                let limit = m.layers[1].size - 1;
                assert_eq!(
                    listed_safetensors_capability(&store, &m, limit),
                    CAPABILITY_COMPLETION
                );
            }
            let cache = tempfile::tempdir().unwrap();
            let digest = manifest_digest(&store, &m);
            let extracted =
                extract_safetensors_dir(store.root(), cache.path(), &digest, &m).unwrap();
            assert_eq!(extracted.capability(), CAPABILITY_EMBEDDING);
        }
    }

    #[test]
    fn incomplete_archive_cannot_identify_the_served_model() {
        for suffix in ["tar+gzip", "tar+zstd"] {
            let (store, mut m) = manifest_with(vec![]);
            let component = tar_layer(
                &store,
                "weight.config",
                suffix,
                &[
                    ("part/config.json", b"{}"),
                    (
                        "part/modules.json",
                        br#"[{"type":"sentence_transformers.models.Pooling"}]"#,
                    ),
                ],
            );
            let model = tar_layer(
                &store,
                "weight",
                suffix,
                &[("model.safetensors", &[0; 4096]), ("config.json", b"{}")],
            );
            m.layers = vec![component, model];
            assert_eq!(
                listed_safetensors_capability(&store, &m, 8192),
                CAPABILITY_COMPLETION
            );

            // The first layer fits. The second hides the root config.
            assert_eq!(
                listed_safetensors_capability(&store, &m, 3072),
                CAPABILITY_COMPLETION
            );
            m.layers.pop();
            assert_eq!(
                listed_safetensors_capability(&store, &m, 3072),
                CAPABILITY_EMBEDDING
            );
            // A cut exactly between members looks like EOF.
            assert_eq!(
                listed_safetensors_capability(&store, &m, 2048),
                CAPABILITY_COMPLETION
            );
        }
    }

    #[test]
    fn capabilities_of_a_diffusion_model_are_its_output_types() {
        // A diffusion pull: the transformer GGUF plus role-annotated
        // sidecars, config listing what it generates. No "completion".
        let mut vae = descriptor("sha256:b", "ltx_video_vae.safetensors");
        vae.annotations.get_or_insert_with(Default::default).insert(
            crate::hf::oci::ANNOTATION_ROLE.to_string(),
            "vae".to_string(),
        );
        let mut te = descriptor("sha256:c", "gemma-3-12b-it-Q4_K_M.gguf");
        te.annotations.get_or_insert_with(Default::default).insert(
            crate::hf::oci::ANNOTATION_ROLE.to_string(),
            "text_encoder".to_string(),
        );
        let (store, mut m) =
            manifest_with(vec![descriptor("sha256:a", "ltx-Q4_K_M.gguf"), vae, te]);
        m.config = store
            .write_blob(
                "application/vnd.cncf.model.config.v1+json",
                br#"{"config":{"format":"gguf","capabilities":{"inputTypes":["text"],"outputTypes":["image","video","audio"]}}}"#,
            )
            .unwrap();
        assert_eq!(capabilities(&store, &m), vec!["image", "video", "audio"]);
        // the text encoder GGUF is a sidecar, not the model
        let (primary, mmproj) = gguf_layers(&m).unwrap();
        assert_eq!(primary.digest, "sha256:a");
        assert!(mmproj.is_none());
    }

    /// A decoder with its audio encoder layer, as `hf::pull` stores it.
    fn decoder_with_encoder() -> (OciStore, crate::storage::oci::Manifest) {
        let mut enc = descriptor("sha256:b", "Nemotron-Encoder-F16.gguf");
        enc.annotations.get_or_insert_with(Default::default).insert(
            crate::hf::oci::ANNOTATION_ROLE.to_string(),
            crate::hf::oci::ROLE_AUDIO_ENCODER.to_string(),
        );
        manifest_with(vec![descriptor("sha256:a", "Nemotron-IQ4_NL.gguf"), enc])
    }

    #[test]
    fn an_audio_encoder_layer_pairs_a_decoder_without_making_a_diffusion_model() {
        let (store, m) = decoder_with_encoder();
        assert!(has_audio_encoder_layer(&m));
        assert_eq!(manifest_format(&m), Some(ModelFormat::Gguf));
        let (primary, mmproj) = gguf_layers(&m).unwrap();
        assert_eq!(primary.digest, "sha256:a");
        assert!(mmproj.is_none());
        assert_eq!(gguf_weight_layers(&m).len(), 1);
        assert_eq!(capabilities(&store, &m), vec!["audio"]);
        let (_, plain) = manifest_with(vec![descriptor("sha256:a", "model.gguf")]);
        assert!(!has_audio_encoder_layer(&plain));
    }

    #[test]
    fn a_projector_role_layer_pairs_a_model_without_making_a_diffusion_model() {
        let mut proj = descriptor("sha256:a", "a-vision.gguf");
        proj.annotations
            .get_or_insert_with(Default::default)
            .insert(
                crate::hf::oci::ANNOTATION_ROLE.to_string(),
                crate::hf::oci::ROLE_PROJECTOR.to_string(),
            );
        let (store, m) = manifest_with(vec![proj.clone(), descriptor("sha256:b", "z-model.gguf")]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::Gguf));
        assert!(has_projector_layer(&m));
        let (primary, mmproj) = gguf_layers(&m).unwrap();
        assert_eq!(primary.digest, "sha256:b");
        assert_eq!(mmproj.unwrap().digest, "sha256:a");
        assert_eq!(gguf_weight_layers(&m).len(), 1);
        assert_eq!(capabilities(&store, &m), vec!["completion", "vision"]);

        // A lone projector-role layer still falls back to primary with no companion.
        let (solo_store, solo) = manifest_with(vec![proj]);
        assert_eq!(manifest_format(&solo), Some(ModelFormat::Gguf));
        assert!(!has_projector_layer(&solo));
        let (solo_primary, solo_mmproj) = gguf_layers(&solo).unwrap();
        assert_eq!(solo_primary.digest, "sha256:a");
        assert!(solo_mmproj.is_none());
        assert_eq!(gguf_weight_layers(&solo).len(), 1);
        assert_eq!(capabilities(&solo_store, &solo), vec!["completion"]);
    }

    #[test]
    fn built_non_mmproj_projector_resolves_and_reports_headers_across_raw_and_tar() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let cache = dir.path().join("cache");
        let context = dir.path().join("context");
        std::fs::create_dir_all(&context).unwrap();

        let proj = crate::gguf::write_test_gguf_with_bools(
            &[],
            &[("general.architecture", "clip")],
            &[("clip.has_vision_encoder", true)],
        );
        let model = crate::gguf::write_test_gguf_with(&[]);
        std::fs::copy(&proj, context.join("a-vision.gguf")).unwrap();
        std::fs::copy(&model, context.join("z-model.gguf")).unwrap();
        std::fs::remove_file(&proj).ok();
        std::fs::remove_file(&model).ok();

        for (raw, tag) in [
            (true, "example.invalid/raw-vl:v1"),
            (false, "example.invalid/tar-vl:v1"),
        ] {
            let desc = store
                .build(&context, tag, &std::collections::HashMap::new(), raw)
                .unwrap();
            let manifest = store.read_manifest(&desc.digest).unwrap();
            assert_eq!(manifest_format(&manifest), Some(ModelFormat::Gguf));
            assert_eq!(gguf_weight_layers(&manifest).len(), 1);
            assert!(has_projector_layer(&manifest));
            assert_eq!(
                capabilities(&store, &manifest),
                vec!["completion", "vision"]
            );
            // Both headers are read in place, before anything is extracted.
            assert_eq!(
                gguf_info(store.root(), &cache, &manifest)
                    .and_then(|i| i.architecture().map(str::to_string)),
                Some("llama".to_string())
            );
            assert_eq!(
                projector_info(store.root(), &cache, &manifest)
                    .and_then(|i| i.architecture().map(str::to_string)),
                Some("clip".to_string())
            );

            let resolved = resolve_model(store.root(), &cache, tag).unwrap();
            match resolved {
                ModelPath::Gguf(primary, Some(mmproj)) => {
                    assert_eq!(
                        crate::gguf::read_info(&primary).unwrap().architecture(),
                        Some("llama")
                    );
                    assert_eq!(
                        crate::gguf::read_info(&mmproj).unwrap().architecture(),
                        Some("clip")
                    );
                }
                other => {
                    panic!(
                        "expected GGUF with companion projector for raw={raw}, got {}",
                        other.format()
                    )
                }
            }
            assert_eq!(
                gguf_info(store.root(), &cache, &manifest)
                    .and_then(|i| i.architecture().map(str::to_string)),
                Some("llama".to_string())
            );
            assert_eq!(
                projector_info(store.root(), &cache, &manifest)
                    .and_then(|i| i.architecture().map(str::to_string)),
                Some("clip".to_string())
            );
        }
    }

    #[test]
    fn resolve_audio_encoder_returns_the_stored_encoder_blob_and_none_without_one() {
        let (store, mut m) = manifest_with(vec![]);
        let mut dec = store
            .write_blob(HF_GGUF_MEDIA_TYPE, b"GGUFdecoder")
            .unwrap();
        dec.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "m-IQ4_NL.gguf".to_string(),
            )]
            .into(),
        );
        let mut enc = store
            .write_blob(HF_GGUF_MEDIA_TYPE, b"GGUFencoder")
            .unwrap();
        enc.annotations = Some(
            [
                (
                    "org.cncf.model.filepath".to_string(),
                    "m-Encoder-F16.gguf".to_string(),
                ),
                (
                    crate::hf::oci::ANNOTATION_ROLE.to_string(),
                    crate::hf::oci::ROLE_AUDIO_ENCODER.to_string(),
                ),
            ]
            .into(),
        );
        let enc_digest = enc.digest.clone();
        m.layers = vec![dec.clone(), enc];
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc, "example.invalid/salm:v1").unwrap();
        let cache = store.root().join("cache");
        let resolved = resolve_model(store.root(), &cache, "example.invalid/salm:v1").unwrap();
        let ModelPath::Gguf(primary, mmproj) = resolved else {
            panic!("not a gguf")
        };
        assert_eq!(std::fs::read(&primary).unwrap(), b"GGUFdecoder");
        assert!(mmproj.is_none());
        let enc_path =
            resolve_audio_encoder(store.root(), &cache, "example.invalid/salm:v1").unwrap();
        let enc_path = enc_path.expect("encoder");
        assert_eq!(std::fs::read(&enc_path).unwrap(), b"GGUFencoder");
        assert!(enc_path.ends_with(digest_hex(&enc_digest).unwrap()));

        m.layers = vec![dec];
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc, "example.invalid/plain:v1").unwrap();
        assert_eq!(
            resolve_audio_encoder(store.root(), &cache, "example.invalid/plain:v1").unwrap(),
            None
        );
    }

    #[test]
    fn capabilities_ignores_input_types_at_the_document_root() {
        let (store, mut m) = manifest_with(vec![descriptor("sha256:a", "model.gguf")]);
        m.config = store
            .write_blob(
                "application/vnd.cncf.model.config.v1+json",
                br#"{"capabilities":{"inputTypes":["text","image"]}}"#,
            )
            .unwrap();
        assert_eq!(capabilities(&store, &m), vec!["completion"]);
    }

    #[test]
    fn manifest_format_follows_resolve_models_precedence() {
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "model.Q4_K_M.gguf"),
            descriptor("sha256:b", "extra.safetensors"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::Gguf));
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "config.json"),
            descriptor("sha256:b", "model-00001-of-00002.safetensors"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::SafeTensors));
        let mut vae = descriptor("sha256:b", "vae.safetensors");
        vae.annotations.get_or_insert_with(Default::default).insert(
            crate::hf::oci::ANNOTATION_ROLE.to_string(),
            "vae".to_string(),
        );
        let (_, m) = manifest_with(vec![descriptor("sha256:a", "ltx.gguf"), vae]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::Diffusion));
        let (_, m) = manifest_with(vec![descriptor("sha256:a", "README.md")]);
        assert_eq!(manifest_format(&m), None);
    }

    #[test]
    fn gguf_weight_layers_selects_only_the_primary_weights() {
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "model-00001-of-00003.gguf"),
            descriptor("sha256:b", "model-00002-of-00003.gguf"),
            descriptor("sha256:c", "model-00003-of-00003.gguf"),
            descriptor("sha256:d", "mmproj-F16.gguf"),
        ]);
        assert_eq!(gguf_weight_layers(&m).len(), 3);
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "model.Q4_K_M.gguf"),
            descriptor("sha256:b", "mmproj-F16.gguf"),
        ]);
        assert_eq!(gguf_weight_layers(&m).len(), 1);
        // A lone mmproj-named GGUF is the model here (see gguf_layers).
        let (_, m) = manifest_with(vec![descriptor("sha256:a", "mmproj-F16.gguf")]);
        assert_eq!(gguf_weight_layers(&m).len(), 1);
        // When every GGUF looks like mmproj, resolve_gguf treats the first as
        // primary and the second as its companion projector.
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "mmproj-F16.gguf"),
            descriptor("sha256:b", "mmproj-Q8.gguf"),
        ]);
        assert_eq!(
            gguf_weight_layers(&m)
                .iter()
                .map(|l| l.digest.as_str())
                .collect::<Vec<_>>(),
            vec!["sha256:a"]
        );
    }

    /// `/api/show` reports these strings, so they are the wire contract.
    #[test]
    fn model_format_as_str_matches_model_paths_vocabulary() {
        assert_eq!(ModelFormat::Gguf.as_str(), "gguf");
        assert_eq!(ModelFormat::SafeTensors.as_str(), "safetensors");
        assert_eq!(ModelFormat::Diffusion.as_str(), "diffusion");
        assert_eq!(ModelFormat::Omni.as_str(), "omni");
        assert_eq!(ModelFormat::OpenVino.as_str(), "openvino");
        assert_eq!(
            ModelPath::OpenVino(PathBuf::from("/x")).format(),
            "openvino"
        );
        assert_eq!(ModelPath::OpenVino(PathBuf::from("/x")).mmproj(), None);
    }

    /// The layers `llmman pull nvidia/Cosmos3-Edge` records (the
    /// Diffusers layout: a root pipeline index, per-component subdirs).
    fn cosmos3_layers() -> Vec<crate::storage::oci::Descriptor> {
        vec![
            descriptor("sha256:a", "config.json"),
            descriptor("sha256:b", "model_index.json"),
            descriptor("sha256:c", "scheduler/scheduler_config.json"),
            descriptor("sha256:d", "transformer/config.json"),
            descriptor(
                "sha256:e",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            ),
            descriptor("sha256:f", "vae/config.json"),
            descriptor("sha256:g", "vae/diffusion_pytorch_model.safetensors"),
            descriptor("sha256:h", "vision_encoder/model.safetensors"),
        ]
    }

    #[test]
    fn a_root_model_index_makes_a_safetensors_repo_omni() {
        let (_, m) = manifest_with(cosmos3_layers());
        assert_eq!(manifest_format(&m), Some(ModelFormat::Omni));
        // a GGUF transformer with role-annotated sidecars still wins
        let mut layers = cosmos3_layers();
        let mut vae = descriptor("sha256:z", "vae.safetensors");
        vae.annotations.get_or_insert_with(Default::default).insert(
            crate::hf::oci::ANNOTATION_ROLE.to_string(),
            "vae".to_string(),
        );
        layers.push(descriptor("sha256:y", "ltx.gguf"));
        layers.push(vae);
        let (_, m) = manifest_with(layers);
        assert_eq!(manifest_format(&m), Some(ModelFormat::Diffusion));
    }

    #[test]
    fn a_pipeline_mediagen_runs_is_diffusion_not_omni() {
        let with_index = |class: &str| {
            let (store, mut m) = manifest_with(cosmos3_layers());
            let index = store
                .write_blob(
                    "application/vnd.cncf.model.weight.config.v1.raw",
                    format!(r#"{{"_class_name": "{class}"}}"#).as_bytes(),
                )
                .unwrap();
            m.layers[1].digest = index.digest;
            stored_manifest_format(&store, &m)
        };
        assert_eq!(
            with_index("QwenImage21Pipeline"),
            Some(ModelFormat::Diffusion)
        );
        assert_eq!(with_index("Cosmos3OmniPipeline"), Some(ModelFormat::Omni));
        // the index in a tar layer is read the same, compressed or not
        for suffix in ["tar", "tar+gzip", "tar+zstd"] {
            let (store, mut m) = manifest_with(cosmos3_layers());
            let index = br#"{"_class_name": "QwenImage21Pipeline"}"#;
            m.layers[1] = tar_layer(
                &store,
                "weight.config",
                suffix,
                &[("model_index.json", index)],
            );
            assert_eq!(
                stored_manifest_format(&store, &m),
                Some(ModelFormat::Diffusion),
                "{suffix}"
            );
        }
        // an index missing from the store leaves it to vLLM-Omni
        let (store, m) = manifest_with(cosmos3_layers());
        assert_eq!(stored_manifest_format(&store, &m), Some(ModelFormat::Omni));
    }

    #[test]
    fn a_nested_model_index_or_one_without_weights_is_not_omni() {
        // A pipeline vendored inside an LLM repo does not make it one.
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "config.json"),
            descriptor("sha256:b", "model.safetensors"),
            descriptor("sha256:c", "examples/pipeline/model_index.json"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::SafeTensors));
        // An index with nothing to serve is still nothing to serve.
        let (_, m) = manifest_with(vec![descriptor("sha256:a", "model_index.json")]);
        assert_eq!(manifest_format(&m), None);
    }

    #[test]
    fn capabilities_of_an_omni_model_are_media_even_without_recorded_outputs() {
        // Pulled before the pull recorded outputTypes: still not a chat model.
        let (store, m) = manifest_with(cosmos3_layers());
        assert_eq!(capabilities(&store, &m), vec!["image"]);
        let (store, mut m) = manifest_with(cosmos3_layers());
        m.config = store
            .write_blob(
                "application/vnd.cncf.model.config.v1+json",
                br#"{"config":{"format":"safetensors","capabilities":{"inputTypes":["text"],"outputTypes":["image","video"]}}}"#,
            )
            .unwrap();
        assert_eq!(capabilities(&store, &m), vec!["image", "video"]);
    }

    #[test]
    fn model_dir_is_the_parent_of_the_shallowest_config_json() {
        let cache = Path::new("/cache/abc");
        // Diffusers: transformer/config.json is listed before the root one.
        let dir = safetensors_model_dir(
            cache,
            &[
                "transformer/config.json",
                "vae/config.json",
                "config.json",
                "model_index.json",
            ],
        );
        assert_eq!(dir, cache);
        // A plain LLM checkout, as before.
        assert_eq!(
            safetensors_model_dir(cache, &["config.json", "model.safetensors"]),
            cache
        );
        // A repo whose only config.json is nested still resolves into it.
        assert_eq!(
            safetensors_model_dir(cache, &["sub/config.json", "sub/model.safetensors"]),
            cache.join("sub")
        );
        // A pure Diffusers repo: no root config.json, only the pipeline
        // index there and a config.json per component.
        assert_eq!(
            safetensors_model_dir(cache, &["vae/config.json", "model_index.json"]),
            cache
        );
        assert_eq!(safetensors_model_dir(cache, &["a.safetensors"]), cache);
    }

    #[test]
    fn omni_variant_reports_its_format_and_path() {
        let p = ModelPath::Omni(PathBuf::from("/cache/cosmos"));
        assert_eq!(p.format(), "omni");
        assert_eq!(p.path(), Path::new("/cache/cosmos"));
        assert_eq!(p.mmproj(), None);
    }

    #[test]
    fn extract_safetensors_dir_replaces_dest_shorter_than_layer_size() {
        let weights = b"complete-weights-bytes";
        let layer_hex = "aa".repeat(32);
        let mut layer = descriptor(&format!("sha256:{layer_hex}"), "model.safetensors");
        layer.media_type = "application/vnd.cncf.model.weight.v1.raw".into();
        layer.size = weights.len() as u64;
        let (store, manifest) = manifest_with(vec![layer]);

        let blob = store.root().join("blobs").join("sha256").join(&layer_hex);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, weights).unwrap();

        let cache = store.root().join("cache");
        let dest = cache.join("bb".repeat(32)).join("model.safetensors");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, b"trunc").unwrap();

        let digest = format!("sha256:{}", "bb".repeat(32));
        extract_safetensors_dir(store.root(), &cache, &digest, &manifest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), weights);
    }

    #[test]
    fn extract_safetensors_dir_skips_dest_that_already_matches_layer_size() {
        let weights = b"complete-weights-bytes";
        let layer_hex = "aa".repeat(32);
        let mut layer = descriptor(&format!("sha256:{layer_hex}"), "model.safetensors");
        layer.media_type = "application/vnd.cncf.model.weight.v1.raw".into();
        layer.size = weights.len() as u64;
        let (store, manifest) = manifest_with(vec![layer]);

        let cache = store.root().join("cache");
        let dest = cache.join("bb".repeat(32)).join("model.safetensors");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, weights).unwrap();

        let digest = format!("sha256:{}", "bb".repeat(32));
        extract_safetensors_dir(store.root(), &cache, &digest, &manifest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), weights);
    }

    #[cfg(unix)]
    #[test]
    fn extract_safetensors_dir_links_dest_to_blob() {
        use std::os::unix::fs::MetadataExt;

        let weights = b"complete-weights-bytes";
        let layer_hex = "aa".repeat(32);
        let mut layer = descriptor(&format!("sha256:{layer_hex}"), "model.safetensors");
        layer.media_type = "application/vnd.cncf.model.weight.v1.raw".into();
        layer.size = weights.len() as u64;
        let (store, manifest) = manifest_with(vec![layer]);

        let blob = store.root().join("blobs").join("sha256").join(&layer_hex);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, weights).unwrap();

        let cache = store.root().join("cache");
        let dest = cache.join("bb".repeat(32)).join("model.safetensors");
        let digest = format!("sha256:{}", "bb".repeat(32));
        extract_safetensors_dir(store.root(), &cache, &digest, &manifest).unwrap();

        let dest_meta = std::fs::metadata(&dest).unwrap();
        let blob_meta = std::fs::metadata(&blob).unwrap();
        assert_eq!(
            (dest_meta.dev(), dest_meta.ino()),
            (blob_meta.dev(), blob_meta.ino())
        );
    }

    #[cfg(unix)]
    #[test]
    fn named_blob_path_replaces_symlink_with_hardlink() {
        use std::os::unix::fs::{symlink, MetadataExt};

        let weights = b"complete-weights-bytes";
        let layer_hex = "aa".repeat(32);
        let mut layer = descriptor(&format!("sha256:{layer_hex}"), "model.safetensors");
        layer.media_type = "application/vnd.cncf.model.weight.v1.raw".into();
        layer.size = weights.len() as u64;
        let (store, _) = manifest_with(vec![layer.clone()]);

        let blob = store.root().join("blobs").join("sha256").join(&layer_hex);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, weights).unwrap();

        let cache = store.root().join("cache");
        let dest = cache.join(&layer_hex).join("model.safetensors");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        symlink(&blob, &dest).unwrap();

        assert_eq!(named_blob_path(store.root(), &cache, &layer).unwrap(), dest);
        assert!(!std::fs::symlink_metadata(&dest)
            .unwrap()
            .file_type()
            .is_symlink());

        let dest_meta = std::fs::metadata(&dest).unwrap();
        let blob_meta = std::fs::metadata(&blob).unwrap();
        assert_eq!(
            (dest_meta.dev(), dest_meta.ino()),
            (blob_meta.dev(), blob_meta.ino())
        );
    }

    #[test]
    fn copy_file_atomic_replaces_dest_through_temp_file() {
        let dir = std::env::temp_dir().join(format!(
            "llmman-modelpack-copy-file-atomic-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("blob");
        let dest = dir.join("model.safetensors");
        let weights = b"complete-weights-bytes";
        std::fs::write(&src, weights).unwrap();
        std::fs::write(&dest, b"trunc").unwrap();

        copy_file_atomic(&src, &dest, weights.len() as u64).unwrap();

        assert_eq!(std::fs::read(&dest).unwrap(), weights);
        assert!(
            std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .all(|e| !e.file_name().to_string_lossy().contains(".tmp")),
            "copy temp file should not remain"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Concurrent placers of one file, as two `llmman resolve`s: all succeed.
    #[test]
    fn concurrent_callers_placing_one_file_all_succeed() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("blob");
        std::fs::write(&src, b"complete-weights-bytes").unwrap();
        for round in 0..150 {
            let dest = dir
                .path()
                .join(format!("tree-{round}"))
                .join("model.safetensors");
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..8)
                    .map(|_| s.spawn(|| cache_layer_file(&src, &dest, 22)))
                    .collect();
                for h in handles {
                    h.join().unwrap().unwrap();
                }
            });
            assert_eq!(std::fs::read(&dest).unwrap(), b"complete-weights-bytes");
            let leftovers: Vec<_> = std::fs::read_dir(dest.parent().unwrap())
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n != "model.safetensors")
                .collect();
            assert!(leftovers.is_empty(), "{leftovers:?}");
        }
    }

    #[test]
    fn link_or_copy_file_rejects_a_short_blob() {
        let dir = std::env::temp_dir().join(format!(
            "llmman-modelpack-short-blob-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("blob");
        let dest = dir.join("model.safetensors");
        std::fs::write(&src, b"short").unwrap();

        let error = link_or_copy_file(&src, &dest, 22).unwrap_err();
        assert!(
            error.to_string().contains("is 5 bytes, expected 22"),
            "{error:#}"
        );
        assert!(!dest.exists(), "short linked dest should be removed");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ── ModelPack tar layers (what `llmman build` and modctl write) ────────

    /// A tar archive of `(name, body)` files.
    fn tar_archive(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        for (name, body) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o644);
            builder.append_data(&mut header, name, *body).unwrap();
        }
        builder.into_inner().unwrap()
    }

    pub(super) fn gzip(data: &[u8]) -> Vec<u8> {
        use std::io::Write as _;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    /// A layer of `store` holding `files` as `<category>.v1.<suffix>`, with
    /// the first file's path as its `org.cncf.model.filepath`.
    fn tar_layer(
        store: &OciStore,
        category: &str,
        suffix: &str,
        files: &[(&str, &[u8])],
    ) -> crate::storage::oci::Descriptor {
        let archive = tar_archive(files);
        let blob = match suffix {
            "tar+gzip" => gzip(&archive),
            "tar+zstd" => zstd::encode_all(&archive[..], 3).unwrap(),
            _ => archive,
        };
        let media = format!("application/vnd.cncf.model.{category}.v1.{suffix}");
        let mut layer = store.write_blob(&media, &blob).unwrap();
        layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                files[0].0.to_string(),
            )]
            .into(),
        );
        layer
    }

    fn raw_layer(
        store: &OciStore,
        media: &str,
        path: &str,
        body: &[u8],
    ) -> crate::storage::oci::Descriptor {
        let mut layer = store.write_blob(media, body).unwrap();
        layer.annotations =
            Some([("org.cncf.model.filepath".to_string(), path.to_string())].into());
        layer
    }

    fn manifest_digest(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> String {
        store.write_manifest(manifest).unwrap().digest
    }

    fn draft_layer(store: &OciStore, path: &str, body: &[u8]) -> crate::storage::oci::Descriptor {
        let mut layer = store
            .write_blob("application/vnd.cncf.model.weight.v1.raw", body)
            .unwrap();
        layer.annotations = Some(
            [(
                crate::hf::oci::ANNOTATION_DRAFT.to_string(),
                path.to_string(),
            )]
            .into(),
        );
        layer
    }

    /// The model is the same with a draft as in a manifest from before there
    /// were any.
    #[test]
    fn a_bundled_gguf_draft_is_found_and_never_part_of_the_model() {
        let (store, mut m) = manifest_with(vec![]);
        let shard = crate::gguf::test_split_gguf_bytes;
        let old = vec![
            raw_layer(
                &store,
                HF_GGUF_MEDIA_TYPE,
                "m-00001-of-00002.gguf",
                &shard(0, 2),
            ),
            raw_layer(
                &store,
                HF_GGUF_MEDIA_TYPE,
                "m-00002-of-00002.gguf",
                &shard(1, 2),
            ),
            raw_layer(
                &store,
                HF_GGUF_MEDIA_TYPE,
                "mmproj-F16.gguf",
                &crate::gguf::test_projector_gguf_bytes(),
            ),
        ];
        let body = crate::gguf::test_gguf_bytes_with(&[]);
        let draft = draft_layer(&store, "dflash-m.gguf", &body);
        let cache = store.root().join("cache");

        // First, so that an order taken from the layers would show.
        for with_draft in [false, true] {
            m.layers = old.clone();
            if with_draft {
                m.layers.insert(0, draft.clone());
            }
            let (primary, mmproj) = gguf_layers(&m).unwrap();
            assert_eq!(primary.digest, old[0].digest);
            assert_eq!(mmproj.unwrap().digest, old[2].digest);
            assert_eq!(gguf_weight_layers(&m).len(), 2);
            assert_eq!(manifest_format(&m), Some(ModelFormat::Gguf));

            let digest = manifest_digest(&store, &m);
            let found = resolve_bundled_draft(store.root(), &cache, &digest).unwrap();
            assert_eq!(found.is_some(), with_draft);
            let size = if with_draft { body.len() as u64 } else { 0 };
            assert_eq!(bundled_draft_size(&m), size);
            if let Some(path) = found {
                assert_eq!(std::fs::read(path).unwrap(), body);
            }
        }
        let unknown = format!("sha256:{}", "0".repeat(64));
        assert_eq!(
            resolve_bundled_draft(store.root(), &cache, &unknown).unwrap(),
            None
        );
    }

    #[test]
    fn a_tar_draft_is_not_at_the_root_of_the_model_tree() {
        let (store, mut m) = manifest_with(vec![]);
        let body = crate::gguf::test_gguf_bytes_with(&[]);
        let mut draft = tar_layer(&store, "weight", "tar", &[("a.gguf", &body)]);
        draft.annotations = draft_layer(&store, "a.gguf", &body).annotations;
        let model = tar_layer(&store, "weight", "tar", &[("m.gguf", &body)]);
        m.layers = vec![draft, model];
        let digest = manifest_digest(&store, &m);
        let cache = store.root().join("cache");

        let (_, placed) =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Servable).unwrap();
        assert_eq!(placed, ["m.gguf"]);
        let (root, placed) =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Full).unwrap();
        assert_eq!(placed, ["draft/a.gguf", "m.gguf"]);
        let ModelPath::Gguf(primary, None) = resolve_model_dir(&root).unwrap() else {
            panic!("not a GGUF model");
        };
        assert_eq!(primary.file_name().unwrap(), "m.gguf");
    }

    #[test]
    fn a_bundled_safetensors_draft_has_a_directory_of_its_own() {
        const RAW: &str = "application/vnd.cncf.model.weight.v1.raw";
        const RAW_CONFIG: &str = "application/vnd.cncf.model.weight.config.v1.raw";
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            raw_layer(&store, RAW_CONFIG, "config.json", b"{}"),
            raw_layer(&store, RAW, "model.safetensors", b"model"),
            draft_layer(&store, "config.json", br#"{"dflash_config":{}}"#),
            draft_layer(&store, "model.safetensors", b"draft"),
        ];
        let desc = store.write_manifest(&m).unwrap();
        let digest = desc.digest.clone();
        store.tag(desc, "example.invalid/st:v1").unwrap();
        let cache = store.root().join("cache");
        let ModelPath::SafeTensors(dir) =
            resolve_model(store.root(), &cache, "example.invalid/st:v1").unwrap()
        else {
            panic!("not a safetensors model");
        };
        let draft = resolve_bundled_draft(store.root(), &cache, &digest)
            .unwrap()
            .unwrap();
        assert!(!draft.starts_with(&dir) && !dir.starts_with(&draft));
        let read = |dir: &Path| std::fs::read(dir.join("model.safetensors")).unwrap();
        assert_eq!(read(&dir), b"model");
        assert_eq!(read(&draft), b"draft");
        assert!(draft.join("config.json").is_file());
        assert!(!dir.join(DRAFT_SUBDIR).exists());

        // A draft's path is data from the registry.
        m.layers.push(draft_layer(&store, "../escape", b"x"));
        let digest = manifest_digest(&store, &m);
        assert!(resolve_bundled_draft(store.root(), &cache, &digest).is_err());
    }

    #[test]
    fn a_built_model_directory_resolves_to_its_files() {
        let src = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(src.path().join("tokenizer")).unwrap();
        std::fs::write(src.path().join("config.json"), br#"{"model_type":"llama"}"#).unwrap();
        std::fs::write(src.path().join("model.safetensors"), b"weights").unwrap();
        std::fs::write(src.path().join("tokenizer/tokenizer.json"), b"{}").unwrap();
        std::fs::write(src.path().join("README.md"), b"# docs").unwrap();
        let (store, _) = manifest_with(vec![]);
        store
            .build(
                src.path(),
                "example.invalid/m:v1",
                &Default::default(),
                false,
            )
            .unwrap();
        let cache = store.root().join("cache");

        let ModelPath::SafeTensors(dir) =
            resolve_model(store.root(), &cache, "example.invalid/m:v1").unwrap()
        else {
            panic!("not a safetensors model");
        };
        assert_eq!(
            std::fs::read(dir.join("model.safetensors")).unwrap(),
            b"weights"
        );
        assert_eq!(
            std::fs::read(dir.join("tokenizer/tokenizer.json")).unwrap(),
            b"{}"
        );
        assert!(dir.join("config.json").is_file());
        // serving does not need the docs
        assert!(!dir.join("README.md").exists());

        // the whole directory does
        let tree = resolve_model_tree(store.root(), &cache, "example.invalid/m:v1").unwrap();
        assert_eq!(tree.root, dir);
        assert_eq!(tree.format, Some(ModelFormat::SafeTensors));
        assert_eq!(
            std::fs::read(tree.root.join("README.md")).unwrap(),
            b"# docs"
        );
    }

    #[test]
    fn the_tree_places_every_category_and_encoding_at_its_path() {
        let (store, mut m) = manifest_with(vec![]);
        const RAW_W: &str = "application/vnd.cncf.model.weight.v1.raw";
        const RAW_DOC: &str = "application/vnd.cncf.model.doc.v1.raw";
        m.layers = vec![
            tar_layer(&store, "weight", "tar", &[("model-1.safetensors", b"one")]),
            raw_layer(&store, RAW_W, "model-2.safetensors", b"two"),
            tar_layer(
                &store,
                "weight.config",
                "tar+gzip",
                &[("config.json", b"{}")],
            ),
            tar_layer(
                &store,
                "weight.config",
                "tar+zstd",
                &[
                    ("tokenizer/tokenizer.json", b"tok"),
                    ("tokenizer/merges.txt", b"m"),
                ],
            ),
            tar_layer(&store, "doc", "tar", &[("docs/README.md", b"readme")]),
            raw_layer(&store, RAW_DOC, "LICENSE", b"license"),
            tar_layer(&store, "code", "tar+gzip", &[("handler.py", b"print(1)")]),
            tar_layer(&store, "dataset", "tar+zstd", &[("data/a.jsonl", b"{}")]),
        ];
        let digest = manifest_digest(&store, &m);
        let cache = store.root().join("cache");

        let (root, placed) =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Full).unwrap();
        let read = |p: &str| std::fs::read(root.join(p)).unwrap();
        assert_eq!(read("model-1.safetensors"), b"one");
        assert_eq!(read("model-2.safetensors"), b"two");
        assert_eq!(read("config.json"), b"{}");
        assert_eq!(read("tokenizer/tokenizer.json"), b"tok");
        assert_eq!(read("tokenizer/merges.txt"), b"m");
        assert_eq!(read("docs/README.md"), b"readme");
        assert_eq!(read("LICENSE"), b"license");
        assert_eq!(read("handler.py"), b"print(1)");
        assert_eq!(read("data/a.jsonl"), b"{}");
        assert_eq!(placed.len(), 9);

        // Idempotent: a second call places the same files.
        let (root2, placed2) =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Full).unwrap();
        assert_eq!((root2, placed2), (root.clone(), placed));

        // Nothing else lives in the tree.
        let mut on_disk: Vec<_> = walkdir::WalkDir::new(&root)
            .min_depth(1)
            .into_iter()
            .flatten()
            .filter(|e| e.file_type().is_file())
            .map(|e| {
                e.path()
                    .strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        on_disk.sort();
        assert_eq!(
            on_disk,
            [
                "LICENSE",
                "config.json",
                "data/a.jsonl",
                "docs/README.md",
                "handler.py",
                "model-1.safetensors",
                "model-2.safetensors",
                "tokenizer/merges.txt",
                "tokenizer/tokenizer.json",
            ]
        );
    }

    #[test]
    fn two_layers_placing_one_path_fail_the_tree() {
        const RAW_W: &str = "application/vnd.cncf.model.weight.v1.raw";
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            raw_layer(&store, RAW_W, "config.json", b"one"),
            tar_layer(&store, "weight.config", "tar", &[("config.json", b"two")]),
        ];
        let digest = manifest_digest(&store, &m);
        let err = extract_model_tree(
            store.root(),
            &store.root().join("cache"),
            &digest,
            &m,
            TreeScope::Full,
        )
        .unwrap_err();
        assert!(err.to_string().contains("two layers place config.json"));
    }

    #[test]
    fn the_serving_directory_is_picked_from_what_was_placed() {
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            // not placed when serving, so its path must not pick the root
            raw_layer(
                &store,
                "application/vnd.cncf.model.doc.v1.raw",
                "config.json",
                b"doc",
            ),
            tar_layer(
                &store,
                "weight",
                "tar",
                &[("runtime/model.safetensors", b"w")],
            ),
            tar_layer(
                &store,
                "weight.config",
                "tar",
                &[("runtime/config.json", b"{}")],
            ),
        ];
        let digest = manifest_digest(&store, &m);
        let cache = store.root().join("cache");
        let dir = extract_safetensors_dir(store.root(), &cache, &digest, &m)
            .unwrap()
            .dir;
        assert_eq!(
            dir,
            cache.join(digest_hex(&digest).unwrap()).join("runtime")
        );
    }

    #[test]
    fn a_servable_tree_leaves_out_docs_code_and_datasets() {
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            tar_layer(&store, "weight", "tar", &[("model.safetensors", b"w")]),
            tar_layer(&store, "weight.config", "tar", &[("config.json", b"{}")]),
            tar_layer(&store, "doc", "tar", &[("README.md", b"r")]),
            tar_layer(&store, "code", "tar+gzip", &[("run.py", b"c")]),
            tar_layer(&store, "dataset", "tar", &[("d.csv", b"d")]),
        ];
        let digest = manifest_digest(&store, &m);
        let (root, placed) = extract_model_tree(
            store.root(),
            &store.root().join("cache"),
            &digest,
            &m,
            TreeScope::Servable,
        )
        .unwrap();
        assert_eq!(placed, ["model.safetensors", "config.json"]);
        assert!(!root.join("README.md").exists());
        assert!(!root.join("run.py").exists());
        assert!(!root.join("d.csv").exists());
    }

    #[test]
    fn a_raw_layer_with_an_unsafe_filepath_stays_out_of_the_tree() {
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            raw_layer(
                &store,
                "application/vnd.cncf.model.weight.v1.raw",
                "../../escape.bin",
                b"x",
            ),
            raw_layer(
                &store,
                "application/vnd.cncf.model.weight.v1.raw",
                "ok.bin",
                b"y",
            ),
        ];
        let digest = manifest_digest(&store, &m);
        let cache = store.root().join("cache");
        let (root, placed) =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Full).unwrap();
        assert_eq!(placed, ["ok.bin"]);
        assert!(!cache.join("escape.bin").exists());
        assert!(!store.root().join("escape.bin").exists());
        assert!(root.join("ok.bin").is_file());
    }

    #[test]
    fn a_tar_layer_cannot_write_outside_the_tree() {
        let (store, mut m) = manifest_with(vec![]);
        let evil = {
            let mut header = tar::Header::new_gnu();
            header.set_size(1);
            header.set_mode(0o644);
            let name = b"../../escape.bin";
            header.as_old_mut().name[..name.len()].copy_from_slice(name);
            header.set_cksum();
            let mut tar = header.as_bytes().to_vec();
            tar.push(b'x');
            tar.resize(tar.len() + 511 + 1024, 0);
            tar
        };
        let mut layer = store
            .write_blob("application/vnd.cncf.model.weight.v1.tar", &evil)
            .unwrap();
        layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "model.bin".to_string(),
            )]
            .into(),
        );
        m.layers = vec![layer];
        let digest = manifest_digest(&store, &m);
        let cache = store.root().join("cache");
        let err =
            extract_model_tree(store.root(), &cache, &digest, &m, TreeScope::Full).unwrap_err();
        assert!(format!("{err:#}").contains("unsafe path"), "{err:#}");
        assert!(!cache.join("escape.bin").exists());
        assert!(!store.root().join("escape.bin").exists());
    }

    #[test]
    fn gguf_in_compressed_tar_layers_resolves_with_its_projector() {
        let gguf = |tail: &[u8]| [b"GGUF".as_slice(), &[3, 0, 0, 0], tail].concat();
        let main = gguf(b"model");
        let proj = gguf(b"proj");
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            tar_layer(
                &store,
                "weight",
                "tar+gzip",
                &[("model.Q4_K_M.gguf", &main)],
            ),
            tar_layer(&store, "weight", "tar+zstd", &[("mmproj-F16.gguf", &proj)]),
        ];
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc, "example.invalid/gguf:v1").unwrap();
        let cache = store.root().join("cache");
        let ModelPath::Gguf(path, Some(mmproj)) =
            resolve_model(store.root(), &cache, "example.invalid/gguf:v1").unwrap()
        else {
            panic!("not a gguf model with a projector");
        };
        assert_eq!(std::fs::read(&path).unwrap(), main);
        assert_eq!(std::fs::read(&mmproj).unwrap(), proj);
        // resolved again from what is cached
        let ModelPath::Gguf(again, _) =
            resolve_model(store.root(), &cache, "example.invalid/gguf:v1").unwrap()
        else {
            panic!("not a gguf model");
        };
        assert_eq!(again, path);
    }

    /// A model of raw layers, one per `(file path, body)`, tagged
    /// `example.invalid/<tag>:v1`; returns the split layout directory.
    fn raw_gguf_model(tag: &str, files: &[(&str, &[u8])]) -> (OciStore, PathBuf, PathBuf) {
        let (store, mut m) = manifest_with(vec![]);
        m.layers = files
            .iter()
            .map(|(name, body)| {
                let media = crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW;
                raw_layer(&store, media, name, body)
            })
            .collect();
        let desc = store.write_manifest(&m).unwrap();
        let hex = digest_hex(&desc.digest).unwrap().to_owned();
        store
            .tag(desc, &format!("example.invalid/{tag}:v1"))
            .unwrap();
        let cache = store.root().join("cache");
        let dir = cache.join(format!("{hex}{SPLIT_DIR_SUFFIX}"));
        (store, cache, dir)
    }

    #[test]
    fn split_suffix_caps_values_and_accepts_leading_zeroes() {
        let name = std::ffi::OsStr::new("dir/m-099999-OF-099999.GGUF_V2");
        assert_eq!(
            split_suffix(name).unwrap(),
            Some((MAX_SPLIT_SHARDS, MAX_SPLIT_SHARDS))
        );
        for name in ["m-1-of-100000.gguf", "m-100000-of-2.gguf_v2"] {
            let err = split_suffix(name.as_ref()).unwrap_err();
            assert!(err.to_string().contains(name), "{err}");
        }
    }

    #[test]
    fn an_over_limit_shard_does_not_report_a_standalone_parameter_count() {
        let name = "m-1-of-100000.gguf";
        let sources = vec![(name.into(), Some(PathBuf::from(name)))];
        let info = read_gguf_info_from_sources(sources, true, |_| {
            Ok(crate::gguf::Info {
                parameter_count: 42,
                ..Default::default()
            })
        })
        .unwrap();
        assert_eq!(info.parameter_count, 0);
    }

    #[test]
    fn a_split_gguf_is_laid_out_under_canonical_shard_names() {
        let (shard1, shard2) = (
            crate::gguf::test_split_gguf_bytes(0, 2),
            crate::gguf::test_split_gguf_bytes(1, 2),
        );
        let (store, cache, dir) = raw_gguf_model(
            "split",
            &[
                ("Q4-00002-of-00002.gguf", &shard2),
                ("mmproj-F16.gguf", b"GGUFproj"),
                ("LICENSE", b"MIT"),
                ("Q4-00001-of-00002.gguf", &shard1),
            ],
        );
        let ModelPath::Gguf(first, Some(mmproj)) =
            resolve_model(store.root(), &cache, "example.invalid/split:v1").unwrap()
        else {
            panic!("not a split gguf with a projector");
        };
        assert_eq!(first, dir.join("model-00001-of-00002.gguf"));
        assert_eq!(mmproj, dir.join("mmproj-F16.gguf"));
        assert_eq!(std::fs::read(&first).unwrap(), shard1);
        assert_eq!(
            std::fs::read(dir.join("model-00002-of-00002.gguf")).unwrap(),
            shard2
        );
        assert_eq!(std::fs::read(&mmproj).unwrap(), b"GGUFproj");
        assert!(!dir.join("LICENSE").exists());

        std::fs::write(dir.join("marker"), b"").unwrap();
        let ModelPath::Gguf(first_again, Some(mmproj_again)) =
            resolve_model(store.root(), &cache, "example.invalid/split:v1").unwrap()
        else {
            panic!("not a split gguf with a projector");
        };
        assert_eq!((first_again, mmproj_again), (first, mmproj));
        assert!(dir.join("marker").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_split_gguf_hardlinks_the_blobs_instead_of_copying_or_symlinking() {
        use sha2::Digest as _;
        use std::os::unix::fs::MetadataExt;
        let (shard1, shard2) = (
            crate::gguf::test_split_gguf_bytes(0, 2),
            crate::gguf::test_split_gguf_bytes(1, 2),
        );
        let (store, cache, dir) = raw_gguf_model(
            "links",
            &[
                ("m-00001-of-00002.gguf", &shard1),
                ("m-00002-of-00002.gguf", &shard2),
            ],
        );
        let ModelPath::Gguf(first, None) =
            resolve_model(store.root(), &cache, "example.invalid/links:v1").unwrap()
        else {
            panic!("not a split gguf");
        };
        let blob = store
            .root()
            .join("blobs/sha256")
            .join(hex::encode(sha2::Sha256::digest(&shard1)));
        assert_eq!(first, dir.join("model-00001-of-00002.gguf"));
        assert!(!first.symlink_metadata().unwrap().is_symlink());
        assert_eq!(
            first.metadata().unwrap().ino(),
            blob.metadata().unwrap().ino()
        );
    }

    #[test]
    fn a_split_gguf_leaves_the_full_tree_directory_alone() {
        let (shard1, shard2) = (
            crate::gguf::test_split_gguf_bytes(0, 2),
            crate::gguf::test_split_gguf_bytes(1, 2),
        );
        let names = ["main/m-00001-of-00002.gguf", "main/m-00002-of-00002.gguf"];
        let (store, cache, dir) =
            raw_gguf_model("tree", &[(names[0], &shard1), (names[1], &shard2)]);
        let tree = resolve_model_tree(store.root(), &cache, "example.invalid/tree:v1").unwrap();
        resolve_model(store.root(), &cache, "example.invalid/tree:v1").unwrap();
        assert_ne!(tree.root, dir);
        assert!(tree.root.join(names[0]).is_file());
        assert!(!tree.root.join("model-00001-of-00002.gguf").exists());
        assert!(dir.join("model-00001-of-00002.gguf").is_file());
    }

    #[test]
    fn a_rename_that_lost_the_race_to_a_valid_file_is_a_success() {
        let dir = tempfile::tempdir().unwrap();
        let (tmp, dest) = (dir.path().join("tmp"), dir.path().join("dest"));
        std::fs::write(&dest, b"GGUF").unwrap();
        rename_into_place(&tmp, &dest, 4).unwrap();
        assert!(rename_into_place(&tmp, &dest, 5).is_err());
    }

    #[test]
    fn a_single_gguf_is_used_straight_from_its_blob() {
        let (store, cache, dir) = raw_gguf_model(
            "single",
            &[
                ("model-Q4.gguf", b"GGUFsingle"),
                ("mmproj-F16.gguf", b"GGUFproj"),
            ],
        );
        let ModelPath::Gguf(path, Some(mmproj)) =
            resolve_model(store.root(), &cache, "example.invalid/single:v1").unwrap()
        else {
            panic!("not a gguf with a projector");
        };
        let blobs = store.root().join("blobs/sha256");
        assert_eq!(path.parent().unwrap(), blobs);
        assert_eq!(mmproj.parent().unwrap(), blobs);
        assert!(!dir.exists());
    }

    #[test]
    fn split_gguf_stages_by_split_no_across_raw_and_tar_layouts() {
        let gguf_shard = |split_no: u32, split_count: u32| -> Vec<u8> {
            crate::gguf::test_gguf_version(
                crate::gguf::test_split_gguf_bytes(split_no, split_count),
                2,
            )
        };

        // 1. Raw layers with arbitrary prefixes/case/widths and alphabetical order
        // opposite to `split.no`, plus a companion `.gguf_v2` mmproj.
        let s0 = gguf_shard(0, 2);
        let s1 = gguf_shard(1, 2);
        let (store, cache, dir) = raw_gguf_model(
            "splitv2",
            &[
                ("Q8_0/aaa-part-2.GGUF_V2", &s1),
                ("Q8_0/zzz-1-of-2.gguf_v2", &s0),
                ("mmproj-F16.gguf_v2", b"GGUFproj"),
            ],
        );
        let ModelPath::Gguf(first, Some(mmproj)) =
            resolve_model(store.root(), &cache, "example.invalid/splitv2:v1").unwrap()
        else {
            panic!("expected ModelPath::Gguf for split .gguf_v2");
        };
        assert_eq!(first, dir.join("model-00001-of-00002.gguf"));
        assert_eq!(mmproj, dir.join("mmproj-F16.gguf_v2"));
        assert_eq!(std::fs::read(&first).unwrap(), s0);
        assert_eq!(
            std::fs::read(dir.join("model-00002-of-00002.gguf")).unwrap(),
            s1
        );
        assert_eq!(std::fs::read(&mmproj).unwrap(), b"GGUFproj");
        assert!(!dir.join("zzz-1-of-2.gguf_v2").exists());

        // Full tree checkout keeps original manifest filepaths untouched.
        let tree = resolve_model_tree(store.root(), &cache, "example.invalid/splitv2:v1").unwrap();
        assert!(tree.root.join("Q8_0/zzz-1-of-2.gguf_v2").is_file());

        // 2. Single tar layer and multi-tar-layer manifests both stage all shards
        // into `<manifest_hex>.split/model-NNNNN-of-MMMMM.gguf` in `split.no` order.
        let s4_0 = gguf_shard(0, 4);
        let s4_1 = gguf_shard(1, 4);
        let s4_2 = gguf_shard(2, 4);
        let s4_3 = gguf_shard(3, 4);
        let tar_23 = tar_layer(
            &store,
            "weight",
            "tar",
            &[
                ("sub/a-last.GGUF_V2", &s4_3),
                ("sub/b-third.gguf_v2", &s4_2),
            ],
        );
        let tar_01 = tar_layer(
            &store,
            "weight",
            "tar",
            &[
                ("sub/c-second.gguf_v2", &s4_1),
                ("sub/d-first.gguf_v2", &s4_0),
                ("README.md", b"docs"),
            ],
        );
        let (_, mut m4) = manifest_with(vec![]);
        m4.layers = vec![tar_23, tar_01];
        let desc4 = store.write_manifest(&m4).unwrap();
        let m4_dir = cache.join(format!(
            "{}{SPLIT_DIR_SUFFIX}",
            digest_hex(&desc4.digest).unwrap()
        ));
        store
            .tag(desc4, "example.invalid/tar-four-shards:v1")
            .unwrap();
        for _ in 0..2 {
            let ModelPath::Gguf(first4, None) =
                resolve_model(store.root(), &cache, "example.invalid/tar-four-shards:v1").unwrap()
            else {
                panic!("expected ModelPath::Gguf for two multi-shard tar layers");
            };
            assert_eq!(first4, m4_dir.join("model-00001-of-00004.gguf"));
            for (i, expected) in [&s4_0, &s4_1, &s4_2, &s4_3].into_iter().enumerate() {
                assert_eq!(
                    std::fs::read(m4_dir.join(format!("model-{:05}-of-00004.gguf", i + 1)))
                        .unwrap(),
                    *expected
                );
            }
        }

        // Single tar layer holding two shards stages into `<manifest_hex>.split/` too.
        let single_tar = tar_layer(
            &store,
            "weight",
            "tar",
            &[("sub/a-two.gguf_v2", &s1), ("sub/z-one.gguf_v2", &s0)],
        );
        let (_, mut m1) = manifest_with(vec![]);
        m1.layers = vec![single_tar];
        let desc1 = store.write_manifest(&m1).unwrap();
        let m1_dir = cache.join(format!(
            "{}{SPLIT_DIR_SUFFIX}",
            digest_hex(&desc1.digest).unwrap()
        ));
        store
            .tag(desc1, "example.invalid/tar-one-layer:v1")
            .unwrap();
        let ModelPath::Gguf(first1, None) =
            resolve_model(store.root(), &cache, "example.invalid/tar-one-layer:v1").unwrap()
        else {
            panic!("expected ModelPath::Gguf for single multi-shard tar layer");
        };
        assert_eq!(first1, m1_dir.join("model-00001-of-00002.gguf"));
        assert_eq!(std::fs::read(&first1).unwrap(), s0);
        assert_eq!(
            std::fs::read(m1_dir.join("model-00002-of-00002.gguf")).unwrap(),
            s1
        );

        // 3. Unrelated non-split GGUF files (such as `imatrix.gguf`) beside a
        // split model must not be counted in `split.count` or staged as shards.
        let imatrix = {
            let p = crate::gguf::write_test_gguf_with(&[("imatrix.chunk_count", 4)]);
            let bytes = std::fs::read(&p).unwrap();
            let _ = std::fs::remove_file(&p);
            bytes
        };
        let (im_store, im_cache, im_dir) = raw_gguf_model(
            "split-with-imatrix",
            &[
                ("imatrix.gguf", &imatrix),
                ("qwen-00002-of-00002.gguf", &s1),
                ("qwen-00001-of-00002.gguf", &s0),
                ("mmproj-F16.gguf", b"GGUFproj"),
            ],
        );
        let ModelPath::Gguf(im_first, Some(im_mmproj)) = resolve_model(
            im_store.root(),
            &im_cache,
            "example.invalid/split-with-imatrix:v1",
        )
        .unwrap() else {
            panic!("expected ModelPath::Gguf for split model alongside imatrix.gguf");
        };
        assert_eq!(im_first, im_dir.join("model-00001-of-00002.gguf"));
        assert_eq!(im_mmproj, im_dir.join("mmproj-F16.gguf"));
        assert_eq!(std::fs::read(&im_first).unwrap(), s0);
        assert_eq!(
            std::fs::read(im_dir.join("model-00002-of-00002.gguf")).unwrap(),
            s1
        );
        assert!(!im_dir.join("model-00001-of-00003.gguf").exists());
        assert!(!im_dir.join("model-00003-of-00003.gguf").exists());

        // Same for a single tar layer carrying a 2-shard model plus `imatrix.gguf`.
        let tar_with_extra = tar_layer(
            &im_store,
            "weight",
            "tar",
            &[
                ("imatrix.gguf", &imatrix),
                ("sub/q-2.gguf", &s1),
                ("sub/q-1.gguf", &s0),
            ],
        );
        let (_, mut m_im) = manifest_with(vec![]);
        m_im.layers = vec![tar_with_extra];
        let desc_im = im_store.write_manifest(&m_im).unwrap();
        let tar_im_dir = im_cache.join(format!(
            "{}{SPLIT_DIR_SUFFIX}",
            digest_hex(&desc_im.digest).unwrap()
        ));
        im_store
            .tag(desc_im, "example.invalid/tar-with-imatrix:v1")
            .unwrap();
        let ModelPath::Gguf(tar_im_first, None) = resolve_model(
            im_store.root(),
            &im_cache,
            "example.invalid/tar-with-imatrix:v1",
        )
        .unwrap() else {
            panic!("expected ModelPath::Gguf for tar split model alongside imatrix.gguf");
        };
        assert_eq!(tar_im_first, tar_im_dir.join("model-00001-of-00002.gguf"));
        assert_eq!(std::fs::read(&tar_im_first).unwrap(), s0);
        assert_eq!(
            std::fs::read(tar_im_dir.join("model-00002-of-00002.gguf")).unwrap(),
            s1
        );
        assert!(!tar_im_dir.join("model-00001-of-00003.gguf").exists());
        assert!(!tar_im_dir.join("model-00003-of-00003.gguf").exists());

        // 4. Strict split validation: filename/header mismatches, missing or
        // non-integer split.no, corrupt shards, oversized split.count, and
        // incomplete split sets fail naming the offending file.
        let assert_split_fails = |tag: &str, files: &[(&str, &[u8])], expected_sub: &str| {
            let (st, c, _) = raw_gguf_model(tag, files);
            let err = resolve_model(st.root(), &c, &format!("example.invalid/{tag}:v1"))
                .err()
                .unwrap_or_else(|| panic!("expected {tag} to fail"));
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_sub), "{tag}: {msg}");
        };
        let s3_0 = gguf_shard(0, 3);
        let s3_2 = gguf_shard(2, 3);
        let s_max = gguf_shard(0, MAX_SPLIT_SHARDS as u32);
        let s_over_cap = gguf_shard(0, MAX_SPLIT_SHARDS as u32 + 1);
        let s_huge = gguf_shard(0, u32::MAX);
        let s_zero_count = crate::gguf::test_split_gguf_bytes(0, 0);
        let corrupt = b"GGUF    truncated".as_slice();
        for (tag, files, expected_sub) in [
            (
                "split-idx-mismatch",
                vec![
                    ("model-00002-of-00002.gguf", s0.as_slice()),
                    ("model-00001-of-00002.gguf", s1.as_slice()),
                ],
                "model-00002-of-00002.gguf",
            ),
            (
                "split-count-mismatch",
                vec![
                    ("model-00001-of-00003.gguf", s0.as_slice()),
                    ("model-00002-of-00002.gguf", s1.as_slice()),
                ],
                "model-00001-of-00003.gguf",
            ),
            (
                "split-plain-suffix",
                vec![
                    ("model-00001-of-00002.gguf", s0.as_slice()),
                    ("model-00002-of-00002.gguf", imatrix.as_slice()),
                ],
                "model-00002-of-00002.gguf",
            ),
            (
                "split-corrupt-shard",
                vec![("part0.gguf", s0.as_slice()), ("bad-part1.gguf", corrupt)],
                "bad-part1.gguf",
            ),
            (
                "split-missing-slot",
                vec![
                    ("part0.gguf", s3_0.as_slice()),
                    ("part2.gguf", s3_2.as_slice()),
                ],
                "declares 3 shards",
            ),
            (
                "split-lone-shard",
                vec![("only-part.gguf", s0.as_slice())],
                "declares 2 shards",
            ),
            (
                "split-max-count",
                vec![("max-part.gguf", s_max.as_slice())],
                "declares 99999 shards",
            ),
            (
                "split-over-five-digits",
                vec![("six-digit.gguf", s_over_cap.as_slice())],
                "exceeding maximum 99999",
            ),
            (
                "split-oversized-count",
                vec![("huge-part.gguf", s_huge.as_slice())],
                "huge-part.gguf",
            ),
            (
                "split-overflow-idx",
                vec![
                    ("model-18446744073709551616-of-2.gguf", s0.as_slice()),
                    ("model-00002-of-00002.gguf", s1.as_slice()),
                ],
                "model-18446744073709551616-of-2.gguf",
            ),
            (
                "split-overflow-count",
                vec![
                    ("model-1-of-18446744073709551616.gguf", s0.as_slice()),
                    ("model-00002-of-00002.gguf", s1.as_slice()),
                ],
                "model-1-of-18446744073709551616.gguf",
            ),
            (
                "plain-overflow-suffix",
                vec![
                    ("model-00001-of-00002.gguf", s0.as_slice()),
                    ("model-18446744073709551616-of-2.gguf", imatrix.as_slice()),
                ],
                "model-18446744073709551616-of-2.gguf",
            ),
            (
                "split-zero-count",
                vec![
                    ("part0.gguf", s0.as_slice()),
                    ("part1.gguf", s1.as_slice()),
                    ("zero-count.gguf", s_zero_count.as_slice()),
                ],
                "zero-count.gguf",
            ),
            (
                "split-lone-corrupt-suffix",
                vec![("m-00001-of-00002.gguf", corrupt)],
                "m-00001-of-00002.gguf",
            ),
            (
                "split-corrupt-overflow-suffix",
                vec![("m-18446744073709551616-of-2.gguf", corrupt)],
                "m-18446744073709551616-of-2.gguf",
            ),
        ] {
            assert_split_fails(tag, &files, expected_sub);
        }

        // Malformed split metadata shards: missing split.no, non-integer split.no,
        // and non-integer split.count.
        for (tag, bad_name, extra_u32, extra_str, peers) in [
            (
                "split-missing-no",
                "missing-no.gguf",
                &[("split.count", 2)][..],
                &[][..],
                vec![("part1.gguf", s1.as_slice())],
            ),
            (
                "split-non-int-no",
                "bad-no-type.gguf",
                &[("split.count", 2)][..],
                &[("split.no", "0")][..],
                vec![("part1.gguf", s1.as_slice())],
            ),
            (
                "split-non-int-count",
                "bad-count-type.gguf",
                &[("split.no", 2)][..],
                &[("split.count", "3")][..],
                vec![("part0.gguf", s0.as_slice()), ("part1.gguf", s1.as_slice())],
            ),
        ] {
            let bad = crate::gguf::test_gguf_bytes_with_strings(extra_u32, extra_str);
            let mut files = peers;
            files.push((bad_name, bad.as_slice()));
            assert_split_fails(tag, &files, bad_name);
        }
    }

    #[test]
    fn validate_stored_gguf_splits_checks_raw_and_uncompressed_tar_and_skips_compressed_tar() {
        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let s1 = crate::gguf::test_split_gguf_bytes(1, 2);
        let s_over_cap = crate::gguf::test_split_gguf_bytes(0, MAX_SPLIT_SHARDS as u32 + 1);
        let proj = crate::gguf::test_projector_gguf_bytes();

        // 1. Raw valid split + projector passes; invalid raw sets fail naming the file.
        let (store, mut ok_raw) = manifest_with(vec![]);
        let mut proj_layer = raw_layer(
            &store,
            crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
            "a-vision.gguf",
            &proj,
        );
        proj_layer
            .annotations
            .get_or_insert_with(std::collections::HashMap::new)
            .insert(
                crate::hf::oci::ANNOTATION_ROLE.to_string(),
                crate::hf::oci::ROLE_PROJECTOR.to_string(),
            );
        ok_raw.layers = vec![
            proj_layer,
            raw_layer(
                &store,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "m-00002-of-00002.gguf",
                &s1,
            ),
            raw_layer(
                &store,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "m-00001-of-00002.gguf",
                &s0,
            ),
        ];
        validate_stored_gguf_splits(store.root(), &ok_raw).unwrap();

        let (_, mut bad_raw) = manifest_with(vec![]);
        bad_raw.layers = vec![raw_layer(
            &store,
            crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
            "six-digit.gguf",
            &s_over_cap,
        )];
        let err = validate_stored_gguf_splits(store.root(), &bad_raw).unwrap_err();
        assert!(
            format!("{err:#}").contains("six-digit.gguf")
                && format!("{err:#}").contains("exceeding maximum 99999"),
            "{err:#}"
        );

        // 2. Uncompressed tar layers are inspected directly without extracting to cache.
        let (_, mut ok_tar) = manifest_with(vec![]);
        ok_tar.layers = vec![
            tar_layer(&store, "weight", "tar", &[("sub/p1.gguf", &s1)]),
            tar_layer(&store, "weight", "tar", &[("sub/p0.gguf", &s0)]),
        ];
        validate_stored_gguf_splits(store.root(), &ok_tar).unwrap();

        let (_, mut bad_tar) = manifest_with(vec![]);
        bad_tar.layers = vec![tar_layer(
            &store,
            "weight",
            "tar",
            &[
                ("sub/m-00002-of-00002.gguf", &s0),
                ("sub/m-00001-of-00002.gguf", &s1),
            ],
        )];
        let err = validate_stored_gguf_splits(store.root(), &bad_tar).unwrap_err();
        assert!(
            format!("{err:#}").contains("m-00001-of-00002.gguf"),
            "{err:#}"
        );

        // 3. Unreadable file with multi-shard filename suffix fails (raw & tar),
        // while an unreadable file without a split suffix preserves fallback.
        let (_, mut lone_corrupt_raw) = manifest_with(vec![]);
        lone_corrupt_raw.layers = vec![raw_layer(
            &store,
            crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
            "m-00001-of-00002.gguf",
            b"GGUF truncated",
        )];
        let err = validate_stored_gguf_splits(store.root(), &lone_corrupt_raw).unwrap_err();
        assert!(
            format!("{err:#}").contains("m-00001-of-00002.gguf"),
            "{err:#}"
        );

        let (_, mut plain_corrupt_raw) = manifest_with(vec![]);
        plain_corrupt_raw.layers = vec![raw_layer(
            &store,
            crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
            "plain.gguf",
            b"GGUF truncated",
        )];
        validate_stored_gguf_splits(store.root(), &plain_corrupt_raw).unwrap();

        // 4. Appended/updated tar archives use last-entry-wins per normalized full path,
        // matching `layers::unpack_tar` (including `./` prefixes); distinct paths still
        // collide on duplicate `split.no`.
        let raw_tar_blob = |entries: &[(&str, &[u8])]| -> crate::storage::oci::Descriptor {
            let mut out = Vec::new();
            for (name, body) in entries {
                let mut header = tar::Header::new_gnu();
                header.set_entry_type(tar::EntryType::Regular);
                header.set_size(body.len() as u64);
                header.set_mode(0o644);
                let name_bytes = name.as_bytes();
                header.as_old_mut().name[..name_bytes.len()].copy_from_slice(name_bytes);
                header.set_cksum();
                out.extend_from_slice(header.as_bytes());
                out.extend_from_slice(body);
                let rem = body.len() % 512;
                if rem != 0 {
                    out.resize(out.len() + (512 - rem), 0);
                }
            }
            out.resize(out.len() + 1024, 0);
            let mut layer = store
                .write_blob("application/vnd.cncf.model.weight.v1.tar", &out)
                .unwrap();
            layer.annotations = Some(
                [(
                    "org.cncf.model.filepath".to_string(),
                    "sub/p0.gguf".to_string(),
                )]
                .into(),
            );
            layer
        };
        let (_, mut appended_ok_tar) = manifest_with(vec![]);
        appended_ok_tar.layers = vec![raw_tar_blob(&[
            ("sub/p0.gguf", b"GGUF old corrupt"),
            ("./sub/p0.gguf", &s0),
            ("sub/p1.gguf", &s1),
        ])];
        validate_stored_gguf_splits(store.root(), &appended_ok_tar).unwrap();
        let app_desc = store.write_manifest(&appended_ok_tar).unwrap();
        store
            .tag(app_desc, "example.invalid/tar-appended-ok:v1")
            .unwrap();
        let cache = store.root().join("cache");
        assert!(matches!(
            resolve_model(store.root(), &cache, "example.invalid/tar-appended-ok:v1").unwrap(),
            ModelPath::Gguf(_, None)
        ));

        let (_, mut appended_bad_tar) = manifest_with(vec![]);
        appended_bad_tar.layers = vec![raw_tar_blob(&[
            ("sub/p0.gguf", &s0),
            ("./sub/p0.gguf", b"GGUF replacement corrupt"),
            ("sub/p1.gguf", &s1),
        ])];
        let err = validate_stored_gguf_splits(store.root(), &appended_bad_tar).unwrap_err();
        assert!(format!("{err:#}").contains("p0.gguf"), "{err:#}");

        let (_, mut distinct_dup_tar) = manifest_with(vec![]);
        distinct_dup_tar.layers = vec![tar_layer(
            &store,
            "weight",
            "tar",
            &[("a/p0.gguf", &s0), ("b/p0.gguf", &s0), ("a/p1.gguf", &s1)],
        )];
        let err = validate_stored_gguf_splits(store.root(), &distinct_dup_tar).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate split.no=0"),
            "{err:#}"
        );

        // 4b. Uncompressed tar layers selected as GGUF weight layers must contain at least
        // one `.gguf` entry; empty or non-GGUF tar layers fail immediately at pull time.
        let mut empty_tar_layer = raw_tar_blob(&[]);
        empty_tar_layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "m-00001-of-00002.gguf".to_string(),
            )]
            .into(),
        );
        let (_, mut empty_tar_manifest) = manifest_with(vec![]);
        empty_tar_manifest.layers = vec![empty_tar_layer];
        let err = validate_stored_gguf_splits(store.root(), &empty_tar_manifest).unwrap_err();
        assert!(
            format!("{err:#}").contains("no .gguf in tar layer"),
            "{err:#}"
        );

        let mut non_gguf_tar_layer = raw_tar_blob(&[("README.md", b"not a gguf")]);
        non_gguf_tar_layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "m-00001-of-00002.gguf".to_string(),
            )]
            .into(),
        );
        let (_, mut non_gguf_tar_manifest) = manifest_with(vec![]);
        non_gguf_tar_manifest.layers = vec![non_gguf_tar_layer];
        let err = validate_stored_gguf_splits(store.root(), &non_gguf_tar_manifest).unwrap_err();
        assert!(
            format!("{err:#}").contains("no .gguf in tar layer"),
            "{err:#}"
        );

        // 5. Compressed tar layers defer to load time (avoiding double decompression at pull).
        let (_, mut gz_tar) = manifest_with(vec![]);
        gz_tar.layers = vec![tar_layer(
            &store,
            "weight",
            "tar+gzip",
            &[("only-part.gguf", &s0)],
        )];
        validate_stored_gguf_splits(store.root(), &gz_tar).unwrap();
        let gz_desc = store.write_manifest(&gz_tar).unwrap();
        store.tag(gz_desc, "example.invalid/gz-bad:v1").unwrap();
        let load_err = resolve_model(store.root(), &cache, "example.invalid/gz-bad:v1")
            .err()
            .expect("compressed bad split must still fail at load");
        assert!(
            format!("{load_err:#}").contains("declares 2 shards"),
            "{load_err:#}"
        );

        // 6. Non-regular layer blobs (directory, and symlink/FIFO on Unix) are
        // rejected promptly without blocking, even for non-split filenames.
        let mut dir_blob_layer = store
            .write_blob(
                "application/vnd.docker.ai.gguf.v3",
                &crate::gguf::test_gguf_bytes_with(&[("llama.context_length", 512)]),
            )
            .unwrap();
        dir_blob_layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "plain.gguf".to_string(),
            )]
            .into(),
        );
        let dir_path = store.blob_path(&dir_blob_layer.digest).unwrap();
        std::fs::remove_file(&dir_path).unwrap();
        std::fs::create_dir(&dir_path).unwrap();
        let (_, mut dir_manifest) = manifest_with(vec![]);
        dir_manifest.layers = vec![dir_blob_layer];
        let err = validate_stored_gguf_splits(store.root(), &dir_manifest).unwrap_err();
        assert!(format!("{err:#}").contains("regular file"), "{err:#}");

        #[cfg(unix)]
        {
            let mut fifo_layer = store
                .write_blob(
                    "application/vnd.docker.ai.gguf.v3",
                    &crate::gguf::test_gguf_bytes_with(&[("llama.context_length", 768)]),
                )
                .unwrap();
            fifo_layer.annotations = Some(
                [(
                    "org.cncf.model.filepath".to_string(),
                    "fifo.gguf".to_string(),
                )]
                .into(),
            );
            let fifo_path = store.blob_path(&fifo_layer.digest).unwrap();
            std::fs::remove_file(&fifo_path).unwrap();
            let c_path = std::ffi::CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
            // SAFETY: `c_path` is a valid NUL-terminated string for the call.
            assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
            let (_, mut fifo_manifest) = manifest_with(vec![]);
            fifo_manifest.layers = vec![fifo_layer];
            let err = validate_stored_gguf_splits(store.root(), &fifo_manifest).unwrap_err();
            assert!(format!("{err:#}").contains("regular file"), "{err:#}");
        }
    }

    #[test]
    fn split_gguf_cross_checks_arch_file_type_tensor_count_and_duplicates() {
        let shard1 =
            |extra_u32: &[(&str, u32)], extra_str: &[(&str, &str)], tensor_names: &[&str]| {
                crate::gguf::test_split_shard_gguf_bytes(1, 2, extra_u32, extra_str, tensor_names)
            };

        let check = |shards: &[(&str, Vec<u8>)]| -> anyhow::Result<()> {
            let candidates = shards
                .iter()
                .map(|(name, bytes)| {
                    (
                        std::ffi::OsString::from(name),
                        crate::gguf::read_info_bytes(bytes),
                        false,
                    )
                })
                .collect();
            validate_gguf_shards(candidates)
        };

        // 1. Standard `llama-gguf-split` output: shard 0 carries model metadata,
        // secondary shards omit `general.architecture` / `general.file_type`, and
        // `split.tensors.count` equals the sum of tensors across shards.
        let std_s0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "llama",
            &[("general.file_type", 15), ("split.tensors.count", 3)],
            &[],
            &["token_embd.weight"],
        );
        let std_s1 = shard1(
            &[("split.tensors.count", 3)],
            &[],
            &["blk.0.weight", "output.weight"],
        );
        check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", std_s1.clone()),
        ])
        .expect("standard llama-gguf-split layout should pass");

        // 2. `--split-no-tensor-first`: metadata-only shard 0 with zero tensors.
        let meta_only_s0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "llama",
            &[("general.file_type", 15), ("split.tensors.count", 2)],
            &[],
            &[],
        );
        let all_tensors_s1 = shard1(&[], &[], &["blk.0.weight", "blk.1.weight"]);
        check(&[
            ("m-00001-of-00002.gguf", meta_only_s0),
            ("m-00002-of-00002.gguf", all_tensors_s1),
        ])
        .expect("zero-tensor shard 0 layout should pass");

        // 3. Matching explicit metadata on both shards passes.
        let full_s1 = shard1(
            &[("general.file_type", 15), ("split.tensors.count", 3)],
            &[("general.architecture", "llama")],
            &["blk.0.weight", "output.weight"],
        );
        check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", full_s1),
        ])
        .expect("matching arch/file_type/split.tensors.count across shards should pass");

        // 4. Reject mismatched or non-string `general.architecture`.
        let wrong_arch_s1 = shard1(
            &[("split.tensors.count", 3)],
            &[("general.architecture", "qwen3")],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", wrong_arch_s1),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("m-00002-of-00002.gguf")
                && msg.contains("general.architecture")
                && msg.contains("qwen3")
                && msg.contains("llama"),
            "{msg}"
        );

        let bad_arch_type_s1 = shard1(
            &[("general.architecture", 42), ("split.tensors.count", 3)],
            &[],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", bad_arch_type_s1),
        ])
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("non-string general.architecture"),
            "{err:#}"
        );

        // 5. Reject mismatched or non-integer `general.file_type`.
        let wrong_ftype_s1 = shard1(
            &[("general.file_type", 7), ("split.tensors.count", 3)],
            &[],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", wrong_ftype_s1),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("m-00002-of-00002.gguf")
                && msg.contains("general.file_type=7")
                && msg.contains("expected 15"),
            "{msg}"
        );

        let bad_ftype_s1 = shard1(
            &[("split.tensors.count", 3)],
            &[("general.file_type", "Q4_K_M")],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", bad_ftype_s1),
        ])
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("non-integer general.file_type"),
            "{err:#}"
        );

        // 6. Reject mismatched, non-integer, or wrong-total `split.tensors.count`.
        let disagree_tcount_s1 = shard1(
            &[("split.tensors.count", 4)],
            &[],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", disagree_tcount_s1),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("m-00002-of-00002.gguf")
                && msg.contains("split.tensors.count=4")
                && msg.contains("expected 3"),
            "{msg}"
        );

        let bad_tcount_s1 = shard1(
            &[],
            &[("split.tensors.count", "3")],
            &["blk.0.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", bad_tcount_s1),
        ])
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("non-integer split.tensors.count"),
            "{err:#}"
        );

        let short_s1 = shard1(&[("split.tensors.count", 3)], &[], &["blk.0.weight"]);
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", short_s1),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("split.tensors.count=3") && msg.contains("found 2 tensors"),
            "{msg}"
        );

        // 7. Reject duplicate tensor names across shards and within a single shard.
        let dup_across_s1 = shard1(
            &[("split.tensors.count", 3)],
            &[],
            &["token_embd.weight", "output.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", dup_across_s1.clone()),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("m-00002-of-00002.gguf")
                && msg.contains("duplicate tensor name")
                && msg.contains("token_embd.weight"),
            "{msg}"
        );

        let dup_within_s1 = shard1(
            &[("split.tensors.count", 3)],
            &[],
            &["blk.0.weight", "blk.0.weight"],
        );
        let err = check(&[
            ("m-00001-of-00002.gguf", std_s0.clone()),
            ("m-00002-of-00002.gguf", dup_within_s1),
        ])
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("m-00002-of-00002.gguf")
                && msg.contains("duplicate tensor name")
                && msg.contains("blk.0.weight"),
            "{msg}"
        );

        // 8. Stored OCI validation path enforces the same cross-shard checks.
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![
            raw_layer(
                &store,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "m-00001-of-00002.gguf",
                &std_s0,
            ),
            raw_layer(
                &store,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
                "m-00002-of-00002.gguf",
                &dup_across_s1,
            ),
        ];
        let err = validate_stored_gguf_splits(store.root(), &m).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate tensor name"),
            "{err:#}"
        );
    }

    #[test]
    fn inspect_tar_gguf_shards_seeks_past_large_payloads_without_reading_tensors() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;

        struct CountingCursor {
            inner: std::io::Cursor<Vec<u8>>,
            bytes_read: Arc<AtomicU64>,
        }
        impl std::io::Read for CountingCursor {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.inner.read(buf)?;
                self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
                Ok(n)
            }
        }
        impl std::io::Seek for CountingCursor {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        let padded_shard = |split_no: u32| -> Vec<u8> {
            let mut bytes = crate::gguf::test_split_gguf_bytes(split_no, 2);
            // Pad with 2 MiB of dummy tensor bytes after the GGUF header.
            bytes.resize(bytes.len() + 2 * 1024 * 1024, 0);
            bytes
        };

        let mut tar_bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_bytes);
            for (name, body) in [
                ("m-00001-of-00002.gguf", padded_shard(0)),
                ("m-00002-of-00002.gguf", padded_shard(1)),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(body.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder
                    .append_data(&mut header, name, body.as_slice())
                    .unwrap();
            }
            builder.finish().unwrap();
        }

        let blob_len = tar_bytes.len() as u64;
        let bytes_read = Arc::new(AtomicU64::new(0));
        let cursor = CountingCursor {
            inner: std::io::Cursor::new(tar_bytes),
            bytes_read: Arc::clone(&bytes_read),
        };
        let inspected = inspect_tar_gguf_shards_reader(cursor, blob_len).unwrap();
        assert_eq!(inspected.len(), 2);
        let mut seen_nos = Vec::new();
        for (_, info) in inspected {
            let info = info.expect("padded shard header should parse cleanly");
            assert_eq!(info.u64("split.count"), Some(2));
            seen_nos.push(info.u64("split.no").unwrap());
        }
        seen_nos.sort_unstable();
        assert_eq!(seen_nos, vec![0, 1]);

        let total_read = bytes_read.load(Ordering::Relaxed);
        assert!(
            total_read < 64 * 1024,
            "expected entries_with_seek() to skip 4+ MiB of tensor data, but read {total_read} bytes"
        );
    }

    #[test]
    fn inspect_tar_gguf_shards_rejects_truncated_member_body_past_blob_len() {
        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let s1 = crate::gguf::test_split_gguf_bytes(1, 2);
        let mut s1_padded = s1.clone();
        s1_padded.resize(s1.len() + 8192, 0);

        // Build a complete tar, then truncate the tail of the second shard's body
        // while keeping its GGUF header intact.
        let mut tar_bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_bytes);
            for (name, body) in [
                ("m-00001-of-00002.gguf", s0.as_slice()),
                ("m-00002-of-00002.gguf", s1_padded.as_slice()),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(body.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, name, body).unwrap();
            }
            builder.finish().unwrap();
        }
        // Keep shard 0 (header + padded body) + shard 1 tar header + shard 1 GGUF header,
        // dropping the trailing 4 KiB of shard 1's declared body.
        let s0_block_len = 512 + s0.len().div_ceil(512) * 512;
        let truncated_len = s0_block_len + 512 + s1.len().div_ceil(512) * 512;
        assert!(truncated_len < tar_bytes.len());
        tar_bytes.truncate(truncated_len);

        let err =
            inspect_tar_gguf_shards_reader(std::io::Cursor::new(tar_bytes), truncated_len as u64)
                .unwrap_err();
        assert!(
            format!("{err:#}").contains("truncated")
                && format!("{err:#}").contains("m-00002-of-00002.gguf"),
            "{err:#}"
        );
    }

    #[test]
    fn shards_without_a_numbered_first_resolve_to_the_first_by_name() {
        let (store, cache, dir) =
            raw_gguf_model("odd", &[("b.gguf", b"GGUFb"), ("a.gguf", b"GGUFa")]);
        let ModelPath::Gguf(path, None) =
            resolve_model(store.root(), &cache, "example.invalid/odd:v1").unwrap()
        else {
            panic!("not a gguf");
        };
        assert_eq!(path, dir.join("model-00001-of-00002.gguf"));
        assert_eq!(std::fs::read(&path).unwrap(), b"GGUFa");
        assert_eq!(
            std::fs::read(dir.join("model-00002-of-00002.gguf")).unwrap(),
            b"GGUFb"
        );
    }

    #[test]
    fn build_raw_stores_each_file_whole_and_resolves_the_gguf() {
        use sha2::Digest as _;
        let gguf = [b"GGUF".as_slice(), &[3, 0, 0, 0], b"raw model"].concat();
        let (store, _) = manifest_with(vec![]);
        let context = store.root().join("context");
        std::fs::create_dir_all(&context).unwrap();
        std::fs::write(context.join("model.gguf"), &gguf).unwrap();
        std::fs::write(context.join("config.json"), b"{}").unwrap();

        let desc = store
            .build(
                &context,
                "example.invalid/raw:v1",
                &std::collections::HashMap::new(),
                true,
            )
            .unwrap();

        let m = store.read_manifest(&desc.digest).unwrap();
        let mut media_types: Vec<&str> = m.layers.iter().map(|l| l.media_type.as_str()).collect();
        media_types.sort_unstable();
        assert_eq!(
            media_types,
            vec![
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW,
                crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW,
            ]
        );
        let weight = m
            .layers
            .iter()
            .find(|l| l.media_type == crate::hf::oci::MEDIA_TYPE_MODEL_WEIGHT_RAW)
            .unwrap();
        assert_eq!(
            weight.digest,
            format!("sha256:{}", hex::encode(sha2::Sha256::digest(&gguf)))
        );
        assert_eq!(weight.size, gguf.len() as u64);
        assert_eq!(
            weight.annotations.as_ref().unwrap()["org.cncf.model.filepath"],
            "model.gguf"
        );

        let config: crate::storage::oci::CncfModelConfig =
            serde_json::from_slice(&store.read_blob(&m.config.digest).unwrap()).unwrap();
        assert_eq!(config.config.format.as_deref(), Some("gguf"));
        assert_eq!(manifest_format(&m), Some(ModelFormat::Gguf));
        let digests: Vec<String> = m.layers.iter().map(|l| l.digest.clone()).collect();
        assert_eq!(
            config.modelfs.diff_ids, digests,
            "diffIds follow layer order"
        );
        assert_eq!(config.modelfs.fs_type, "layers");

        let cache = store.root().join("cache");
        let ModelPath::Gguf(path, None) =
            resolve_model(store.root(), &cache, "example.invalid/raw:v1").unwrap()
        else {
            panic!("not a gguf model without a projector");
        };
        assert_eq!(std::fs::read(&path).unwrap(), gguf);
    }

    #[test]
    fn a_gguf_cached_by_an_earlier_release_is_still_found() {
        let (store, _) = manifest_with(vec![]);
        let layer = tar_layer(&store, "weight", "tar", &[("old.gguf", b"GGUFxxxx")]);
        let hex = digest_hex(&layer.digest).unwrap();
        let cache = store.root().join("cache");
        std::fs::create_dir_all(cache.join(hex)).unwrap();
        std::fs::write(cache.join(hex).join("old.gguf"), b"already here").unwrap();
        let path = extract_gguf_layer(store.root(), &cache, &layer).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"already here");
    }

    #[test]
    fn a_gguf_stored_whole_under_a_tar_media_type_is_cached_by_name() {
        let (store, _) = manifest_with(vec![]);
        let mut layer = store
            .write_blob("application/vnd.cncf.model.weight.v1.tar", b"GGUF-whole")
            .unwrap();
        layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "dir/m.gguf".to_string(),
            )]
            .into(),
        );
        let cache = store.root().join("cache");
        let path = extract_gguf_layer(store.root(), &cache, &layer).unwrap();
        assert_eq!(path.file_name().unwrap(), "m.gguf");
        assert_eq!(std::fs::read(path).unwrap(), b"GGUF-whole");
    }

    #[test]
    fn read_layer_text_reads_a_single_file_layer_in_any_encoding() {
        let (store, _) = manifest_with(vec![]);
        let body = vec![b'x'; 600];
        for suffix in ["tar", "tar+gzip", "tar+zstd"] {
            let layer = tar_layer(&store, "weight.config", suffix, &[("a.json", &body)]);
            assert_eq!(
                read_layer_text(&store, &layer).unwrap().as_bytes(),
                body.as_slice(),
                "{suffix}"
            );
        }
        // An empty file is empty text, not the archive around it.
        let empty = tar_layer(&store, "weight.config", "tar", &[("a.json", b"")]);
        assert_eq!(read_layer_text(&store, &empty).unwrap(), "");
        let raw = raw_layer(
            &store,
            "application/vnd.cncf.model.weight.config.v1.raw",
            "a.json",
            b"{}",
        );
        assert_eq!(read_layer_text(&store, &raw).unwrap(), "{}");
    }

    #[test]
    fn a_tree_needs_layers_it_can_place() {
        let (store, mut m) = manifest_with(vec![]);
        // Docker's own artifact format is not ModelPack: no layers to place.
        let mut layer = store.write_blob(HF_GGUF_MEDIA_TYPE, b"GGUF").unwrap();
        layer.annotations =
            Some([("org.cncf.model.filepath".to_string(), "m.gguf".to_string())].into());
        m.layers = vec![layer];
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc, "example.invalid/docker:v1").unwrap();
        let err = resolve_model_tree(
            store.root(),
            &store.root().join("cache"),
            "example.invalid/docker:v1",
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("no ModelPack file layers"),
            "{err:#}"
        );
    }

    #[test]
    fn a_tree_of_an_artifact_llmman_cannot_serve_is_still_a_tree() {
        let (store, mut m) = manifest_with(vec![]);
        m.layers = vec![tar_layer(
            &store,
            "weight",
            "tar",
            &[("model.onnx", b"onnx")],
        )];
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc, "example.invalid/onnx:v1").unwrap();
        let tree = resolve_model_tree(
            store.root(),
            &store.root().join("cache"),
            "example.invalid/onnx:v1",
        )
        .unwrap();
        assert_eq!(tree.format, None);
        assert_eq!(
            std::fs::read(tree.root.join("model.onnx")).unwrap(),
            b"onnx"
        );
    }

    #[test]
    fn is_gguf_layer_matches_both_mmproj_and_primary_model_files() {
        // is_mmproj_layer only narrows *within* the GGUF files a manifest
        // has — is_gguf_layer itself must still say "yes" for an mmproj
        // file, or resolve_model's gguf_layers filter would silently
        // drop it instead of finding a companion.
        assert!(is_gguf_layer(&descriptor("sha256:a", "mmproj-F16.gguf")));
        assert!(is_gguf_layer(&descriptor("sha256:b", "model.Q4_K_M.gguf")));
        assert!(is_gguf_layer(&descriptor("sha256:c", "model.gguf_v2")));
        assert!(is_gguf_layer(&descriptor("sha256:d", "sub/MODEL.GGUF_V2")));
        assert!(is_gguf_layer(&descriptor("sha256:e", "mmproj-F16.gguf_v2")));
        assert!(!is_gguf_layer(&descriptor("sha256:f", ".gguf")));
        assert!(!is_gguf_layer(&descriptor("sha256:g", ".gguf_v2")));
        assert!(!is_gguf_layer(&descriptor("sha256:h", "model.safetensors")));
    }

    #[test]
    fn gguf_v2_resolves_across_raw_tar_cache_dir_and_mixed_artifacts() {
        let gguf = crate::gguf::test_gguf_version(crate::gguf::test_gguf_bytes_with(&[]), 2);

        // 1. Solo `.gguf_v2` built in tar mode: format, tar extraction, and cache hit.
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let tar_ctx = dir.path().join("tar-ctx");
        std::fs::create_dir_all(&tar_ctx).unwrap();
        std::fs::write(tar_ctx.join("model.gguf_v2"), &gguf).unwrap();
        let tar_desc = store
            .build(
                &tar_ctx,
                "example.invalid/gguf-v2-tar:v1",
                &std::collections::HashMap::new(),
                false,
            )
            .unwrap();
        let tar_manifest = store.read_manifest(&tar_desc.digest).unwrap();
        let tar_config: crate::storage::oci::CncfModelConfig =
            serde_json::from_slice(&store.read_blob(&tar_manifest.config.digest).unwrap()).unwrap();
        assert_eq!(tar_config.config.format.as_deref(), Some("gguf"));
        assert_eq!(manifest_format(&tar_manifest), Some(ModelFormat::Gguf));

        let cache = dir.path().join("cache");
        let ModelPath::Gguf(extracted, None) =
            resolve_model(store.root(), &cache, "example.invalid/gguf-v2-tar:v1").unwrap()
        else {
            panic!("expected ModelPath::Gguf for tar-mode .gguf_v2");
        };
        assert_eq!(extracted.file_name().unwrap(), "model.gguf_v2");
        assert_eq!(std::fs::read(&extracted).unwrap(), gguf);

        let layer_hex = digest_hex(&tar_manifest.layers[0].digest).unwrap();
        assert_eq!(cached_gguf(&cache, layer_hex), Some(extracted.clone()));
        assert_eq!(
            gguf_info(store.root(), &cache, &tar_manifest)
                .and_then(|info| info.architecture().map(str::to_string))
                .as_deref(),
            Some("llama")
        );

        // 1b. Mixed tar layer containing non-GGUF files alongside `.gguf_v2` finds
        // the `.gguf_v2`, while an ordinary `.gguf` tar layer resolves unchanged.
        let mixed_tar = tar_layer(
            &store,
            "weight",
            "tar",
            &[("README.md", b"docs"), ("sub/MODEL.GGUF_V2", &gguf)],
        );
        let mixed_tar_path = extract_gguf_layer(store.root(), &cache, &mixed_tar).unwrap();
        assert_eq!(mixed_tar_path.file_name().unwrap(), "MODEL.GGUF_V2");
        assert_eq!(std::fs::read(&mixed_tar_path).unwrap(), gguf);
        assert_eq!(
            cached_gguf(&cache, digest_hex(&mixed_tar.digest).unwrap()),
            Some(mixed_tar_path)
        );

        let plain_tar = tar_layer(&store, "weight", "tar", &[("ordinary.gguf", &gguf)]);
        let plain_tar_path = extract_gguf_layer(store.root(), &cache, &plain_tar).unwrap();
        assert_eq!(plain_tar_path.file_name().unwrap(), "ordinary.gguf");
        assert_eq!(
            cached_gguf(&cache, digest_hex(&plain_tar.digest).unwrap()),
            Some(plain_tar_path)
        );

        // 2. Mixed raw artifact (`model.safetensors` + `model.gguf_v2`): config.format
        // and manifest_format both report GGUF and resolve_model serves the GGUF file.
        let mixed_ctx = dir.path().join("mixed-ctx");
        std::fs::create_dir_all(&mixed_ctx).unwrap();
        std::fs::write(mixed_ctx.join("model.safetensors"), b"sf-weights").unwrap();
        std::fs::write(mixed_ctx.join("config.json"), b"{}").unwrap();
        std::fs::write(mixed_ctx.join("model.gguf_v2"), &gguf).unwrap();
        let mixed_desc = store
            .build(
                &mixed_ctx,
                "example.invalid/gguf-v2-mixed:v1",
                &std::collections::HashMap::new(),
                true,
            )
            .unwrap();
        let mixed_manifest = store.read_manifest(&mixed_desc.digest).unwrap();
        let mixed_config: crate::storage::oci::CncfModelConfig =
            serde_json::from_slice(&store.read_blob(&mixed_manifest.config.digest).unwrap())
                .unwrap();
        assert_eq!(mixed_config.config.format.as_deref(), Some("gguf"));
        assert_eq!(manifest_format(&mixed_manifest), Some(ModelFormat::Gguf));
        let ModelPath::Gguf(mixed_path, None) =
            resolve_model(store.root(), &cache, "example.invalid/gguf-v2-mixed:v1").unwrap()
        else {
            panic!("expected ModelPath::Gguf for mixed safetensors + .gguf_v2");
        };
        assert_eq!(std::fs::read(&mixed_path).unwrap(), gguf);

        // Mixed manifest with OpenVINO IR + `.gguf_v2` also resolves as GGUF.
        let (_, ov_mixed) = manifest_with(vec![
            descriptor("sha256:a", "openvino_model.xml"),
            descriptor("sha256:b", "openvino_model.bin"),
            descriptor("sha256:c", "model.gguf_v2"),
        ]);
        assert_eq!(manifest_format(&ov_mixed), Some(ModelFormat::Gguf));

        // 3. Direct top-level cache entry (whole `.gguf_v2` stored under a tar media type)
        // is written by name and hit by cached_gguf on reuse.
        let mut whole_layer = store
            .write_blob("application/vnd.cncf.model.weight.v1.tar", &gguf)
            .unwrap();
        whole_layer.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "dir/whole.gguf_v2".to_string(),
            )]
            .into(),
        );
        let whole_path = extract_gguf_layer(store.root(), &cache, &whole_layer).unwrap();
        assert_eq!(whole_path.file_name().unwrap(), "whole.gguf_v2");
        let whole_hex = digest_hex(&whole_layer.digest).unwrap();
        assert_eq!(cached_gguf(&cache, whole_hex), Some(whole_path));

        // 4. Local model directory resolution (`resolve_model_dir`).
        let solo_dir = dir.path().join("solo-dir");
        std::fs::create_dir_all(&solo_dir).unwrap();
        std::fs::write(solo_dir.join("model.gguf_v2"), &gguf).unwrap();
        std::fs::write(solo_dir.join("mmproj-F16.gguf_v2"), &gguf).unwrap();
        let ModelPath::Gguf(dir_primary, Some(dir_mmproj)) = resolve_model_dir(&solo_dir).unwrap()
        else {
            panic!("expected ModelPath::Gguf with companion mmproj for .gguf_v2 dir");
        };
        assert_eq!(dir_primary.file_name().unwrap(), "model.gguf_v2");
        assert_eq!(dir_mmproj.file_name().unwrap(), "mmproj-F16.gguf_v2");

        // Mixed directory (`config.json` + `.gguf_v2`) resolves as GGUF, while
        // an empty-stem `.gguf_v2` dotfile does not shadow `config.json`.
        std::fs::write(solo_dir.join("config.json"), b"{}").unwrap();
        assert_eq!(resolve_model_dir(&solo_dir).unwrap().format(), "gguf");

        let dot_dir = dir.path().join("dot-dir");
        std::fs::create_dir_all(&dot_dir).unwrap();
        std::fs::write(dot_dir.join(".gguf_v2"), &gguf).unwrap();
        std::fs::write(dot_dir.join("config.json"), b"{}").unwrap();
        assert_eq!(resolve_model_dir(&dot_dir).unwrap().format(), "safetensors");
    }

    #[test]
    fn manifest_format_recognizes_openvino_ir_pairs_and_rejects_unpaired_files() {
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "openvino_model.xml"),
            descriptor("sha256:b", "openvino_model.bin"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::OpenVino));

        // Nested subdir and case-insensitive extension match.
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "fp16/openvino_model.XML"),
            descriptor("sha256:b", "fp16/openvino_model.BIN"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::OpenVino));

        // Higher-precedence formats still win when present alongside IR files.
        let (_, m) = manifest_with(vec![
            descriptor("sha256:a", "model.safetensors"),
            descriptor("sha256:b", "openvino_model.xml"),
            descriptor("sha256:c", "openvino_model.bin"),
        ]);
        assert_eq!(manifest_format(&m), Some(ModelFormat::SafeTensors));

        // Lone .xml, lone .bin, different stems, different dirs, or unsafe paths do not match.
        for layers in [
            vec![descriptor("sha256:a", "openvino_model.xml")],
            vec![descriptor("sha256:a", "pytorch_model.bin")],
            vec![
                descriptor("sha256:a", "model_a.xml"),
                descriptor("sha256:b", "model_b.bin"),
            ],
            vec![
                descriptor("sha256:a", "a/openvino_model.xml"),
                descriptor("sha256:b", "b/openvino_model.bin"),
            ],
            vec![
                descriptor("sha256:a", "../openvino_model.xml"),
                descriptor("sha256:b", "../openvino_model.bin"),
            ],
        ] {
            let (_, m) = manifest_with(layers);
            assert_eq!(manifest_format(&m), None);
        }
    }

    #[test]
    fn openvino_ir_model_resolves_for_built_raw_nested_and_doc_xml_artifacts() {
        // 1. Built ModelPack (tar layers) with nested OpenVINO IR files and no safetensors.
        let src = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(src.path().join("fp16")).unwrap();
        std::fs::write(src.path().join("fp16/openvino_model.xml"), b"<net/>").unwrap();
        std::fs::write(src.path().join("fp16/openvino_model.bin"), b"weights").unwrap();
        std::fs::write(src.path().join("fp16/config.json"), b"{}").unwrap();
        std::fs::write(src.path().join("README.md"), b"# readme").unwrap();

        let (store, _) = manifest_with(vec![]);
        store
            .build(
                src.path(),
                "example.invalid/ov-tar:v1",
                &Default::default(),
                false,
            )
            .unwrap();
        let cache = store.root().join("cache");

        let ModelPath::OpenVino(dir) =
            resolve_model(store.root(), &cache, "example.invalid/ov-tar:v1").unwrap()
        else {
            panic!("expected ModelPath::OpenVino");
        };
        assert_eq!(dir.file_name().unwrap(), "fp16");
        assert_eq!(
            std::fs::read(dir.join("openvino_model.xml")).unwrap(),
            b"<net/>"
        );
        assert_eq!(
            std::fs::read(dir.join("openvino_model.bin")).unwrap(),
            b"weights"
        );
        assert!(dir.join("config.json").is_file());
        // Docs are omitted from servable extraction but present in resolve_model_tree.
        assert!(!dir.parent().unwrap().join("README.md").exists());

        let tree = resolve_model_tree(store.root(), &cache, "example.invalid/ov-tar:v1").unwrap();
        assert_eq!(tree.format, Some(ModelFormat::OpenVino));
        assert!(tree.root.join("README.md").is_file());

        // Built ModelPack config records format = "openvino".
        let built_desc = store.find("example.invalid/ov-tar:v1").unwrap();
        let built_manifest = store.read_manifest(&built_desc.digest).unwrap();
        let cfg: serde_json::Value =
            serde_json::from_slice(&store.read_blob(&built_manifest.config.digest).unwrap())
                .unwrap();
        assert_eq!(cfg["config"]["format"], "openvino");

        let temp_manifest = || {
            let dir = tempfile::tempdir().unwrap();
            let store = OciStore::open(dir.path().join("store")).unwrap();
            let config = store
                .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
                .unwrap();
            let manifest = crate::storage::oci::Manifest {
                schema_version: 2,
                media_type: "application/vnd.oci.image.manifest.v1+json".into(),
                artifact_type: None,
                config,
                layers: Vec::new(),
                annotations: None,
            };
            (dir, store, manifest)
        };

        // 2. Legacy/external ModelPack where both .xml and .bin were tagged as doc layers.
        let (_dir2, store2, mut m) = temp_manifest();
        m.layers = vec![
            raw_layer(
                &store2,
                "application/vnd.cncf.model.doc.v1.raw",
                "openvino_model.xml",
                b"<net id=\"legacy\"/>",
            ),
            raw_layer(
                &store2,
                "application/vnd.cncf.model.doc.v1.raw",
                "openvino_model.bin",
                b"bin-data",
            ),
            raw_layer(
                &store2,
                "application/vnd.cncf.model.doc.v1.raw",
                "README.md",
                b"# skip me",
            ),
        ];
        let desc = store2.write_manifest(&m).unwrap();
        store2.tag(desc, "example.invalid/ov-legacy:v1").unwrap();
        let cache2 = store2.root().join("cache");
        let ModelPath::OpenVino(dir2) =
            resolve_model(store2.root(), &cache2, "example.invalid/ov-legacy:v1").unwrap()
        else {
            panic!("expected ModelPath::OpenVino for legacy doc-tagged xml/bin");
        };
        assert_eq!(
            std::fs::read(dir2.join("openvino_model.xml")).unwrap(),
            b"<net id=\"legacy\"/>"
        );
        assert_eq!(
            std::fs::read(dir2.join("openvino_model.bin")).unwrap(),
            b"bin-data"
        );
        assert!(!dir2.join("README.md").exists());

        // 3. Config-declared OpenVINO format recognizes annotation-free
        //    multi-file tar/tar+gzip weight layers without probing tar
        //    contents, while still validating the extracted pair.
        for suffix in ["tar", "tar+gzip"] {
            let (_dir_cfg, store_cfg, mut cm) = temp_manifest();
            cm.config = store_cfg
                .write_blob(
                    "application/vnd.cncf.model.config.v1+json",
                    br#"{"config":{"format":"openvino"}}"#,
                )
                .unwrap();
            let mut cfg_layer = tar_layer(
                &store_cfg,
                "weight",
                suffix,
                &[
                    ("ir/openvino_model.xml", b"<net cfg=\"1\"/>"),
                    ("ir/openvino_model.bin", b"cfg-weights"),
                ],
            );
            cfg_layer.annotations = None;
            cm.layers = vec![cfg_layer];
            let desc_cfg = store_cfg.write_manifest(&cm).unwrap();
            let tag = format!("example.invalid/ov-config-{suffix}:v1");
            store_cfg.tag(desc_cfg, &tag).unwrap();
            assert_eq!(
                stored_manifest_format(&store_cfg, &cm),
                Some(ModelFormat::OpenVino),
                "{suffix}"
            );
            let cache_cfg = store_cfg.root().join("cache");
            let ModelPath::OpenVino(dir_cfg) =
                resolve_model(store_cfg.root(), &cache_cfg, &tag).unwrap()
            else {
                panic!("expected ModelPath::OpenVino for config-declared {suffix}");
            };
            assert_eq!(dir_cfg.file_name().unwrap(), "ir");
            assert_eq!(
                std::fs::read(dir_cfg.join("openvino_model.xml")).unwrap(),
                b"<net cfg=\"1\"/>"
            );
            assert_eq!(
                std::fs::read(dir_cfg.join("openvino_model.bin")).unwrap(),
                b"cfg-weights"
            );
            let tree_cfg = resolve_model_tree(store_cfg.root(), &cache_cfg, &tag).unwrap();
            assert_eq!(tree_cfg.format, Some(ModelFormat::OpenVino));
            assert!(tree_cfg.root.join("ir/openvino_model.xml").is_file());
        }

        // 4. Annotation-free tar without config.format is not decompressed or
        //    probed during read-only metadata classification.
        let (_dir_untagged, store_untagged, mut um) = temp_manifest();
        let mut untagged_layer = tar_layer(
            &store_untagged,
            "weight",
            "tar+gzip",
            &[
                ("openvino_model.xml", b"<net/>"),
                ("openvino_model.bin", b"weights"),
            ],
        );
        untagged_layer.annotations = None;
        um.layers = vec![untagged_layer];
        assert_eq!(stored_manifest_format(&store_untagged, &um), None);

        // 5. Annotation claims IR pair, but tar contents lack the .bin: fail loudly
        //    on both `resolve` and `resolve --dir`.
        let (_dir3, store3, mut bad) = temp_manifest();
        let mut fake_bin = tar_layer(&store3, "weight", "tar", &[("something_else.txt", b"x")]);
        fake_bin.annotations = Some(
            [(
                "org.cncf.model.filepath".to_string(),
                "openvino_model.bin".to_string(),
            )]
            .into(),
        );
        bad.layers = vec![
            tar_layer(
                &store3,
                "weight",
                "tar",
                &[("openvino_model.xml", b"<net/>")],
            ),
            fake_bin,
        ];
        let desc3 = store3.write_manifest(&bad).unwrap();
        store3.tag(desc3, "example.invalid/ov-bad:v1").unwrap();
        let err = resolve_model(
            store3.root(),
            &store3.root().join("cache"),
            "example.invalid/ov-bad:v1",
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("OpenVINO IR"), "{err:#}");
        let dir_err = resolve_model_tree(
            store3.root(),
            &store3.root().join("cache-dir"),
            "example.invalid/ov-bad:v1",
        )
        .err()
        .unwrap();
        assert!(dir_err.to_string().contains("OpenVINO IR"), "{dir_err:#}");

        // 6. Config declares OpenVINO, but extracted tree has no matching XML/BIN
        //    pair: fail loudly on both `resolve` and `resolve --dir`.
        let (_dir4, store4, mut bad_cfg) = temp_manifest();
        bad_cfg.config = store4
            .write_blob(
                "application/vnd.cncf.model.config.v1+json",
                br#"{"config":{"format":"openvino"}}"#,
            )
            .unwrap();
        let mut only_xml = tar_layer(
            &store4,
            "weight",
            "tar",
            &[("openvino_model.xml", b"<net/>")],
        );
        only_xml.annotations = None;
        bad_cfg.layers = vec![only_xml];
        let desc4 = store4.write_manifest(&bad_cfg).unwrap();
        store4.tag(desc4, "example.invalid/ov-bad-cfg:v1").unwrap();
        let err4 = resolve_model(
            store4.root(),
            &store4.root().join("cache"),
            "example.invalid/ov-bad-cfg:v1",
        )
        .err()
        .unwrap();
        assert!(err4.to_string().contains("OpenVINO IR"), "{err4:#}");
        let dir_err4 = resolve_model_tree(
            store4.root(),
            &store4.root().join("cache-dir"),
            "example.invalid/ov-bad-cfg:v1",
        )
        .err()
        .unwrap();
        assert!(dir_err4.to_string().contains("OpenVINO IR"), "{dir_err4:#}");
    }

    #[test]
    fn weight_format_precedence_casing_and_path_safety() {
        // Precedence: gguf (.gguf/.ggml) > safetensors > openvino > None.
        assert_eq!(
            weight_format([
                "openvino_model.xml",
                "openvino_model.bin",
                "model.safetensors",
                "model.gguf",
            ]),
            Some("gguf")
        );
        assert_eq!(
            weight_format(["model.safetensors", "sub/MODEL.GGML"]),
            Some("gguf")
        );
        assert_eq!(
            weight_format(["model.safetensors", "sub/MODEL.GGUF_V2"]),
            Some("gguf")
        );
        assert_eq!(
            weight_format(["FP16/Model.XML", "FP16/Model.BIN", "WEIGHTS.SAFETENSORS",]),
            Some("safetensors")
        );
        assert_eq!(
            weight_format(["openvino_model.xml", "openvino_model.bin"]),
            Some("openvino")
        );

        // .pt/.pth, unpaired .bin/.xml, .onnx, and config-only files do not
        // claim a ModelPack weight format on their own, and .pt/.pth do not
        // shadow a valid OpenVINO IR pair (consistent with manifest_format).
        for none_case in [
            vec!["weights.pt"],
            vec!["weights.pth"],
            vec!["weights.PT"],
            vec!["pytorch_model.bin", "config.json"],
            vec!["openvino_model.xml", "config.json"],
            vec!["model.onnx"],
            vec!["config.json"],
        ] {
            assert_eq!(weight_format(none_case.clone()), None, "{none_case:?}");
        }
        assert_eq!(
            weight_format(["FP16/Model.xml", "FP16/Model.bin", "weights.pt"]),
            Some("openvino")
        );
        assert_eq!(
            weight_format(["FP16/Model.xml", "FP16/Model.bin", "weights.PTH"]),
            Some("openvino")
        );

        // Case-sensitive filesystems: OpenVINO directory and stem casing must
        // match; only extensions are compared ASCII case-insensitively.
        assert_eq!(
            weight_format(["FP16/Model.XML", "FP16/Model.BIN"]),
            Some("openvino")
        );
        assert_eq!(
            weight_format(["FP16/Model.Xml", "FP16/Model.Bin"]),
            Some("openvino")
        );
        assert_eq!(weight_format(["FP16/model.xml", "fp16/model.bin"]), None);
        assert_eq!(weight_format(["Model.xml", "model.bin"]), None);
        assert_eq!(
            weight_format(["FP16/model.v2.xml", "FP16/model.V2.bin"]),
            None
        );
        assert_eq!(
            weight_format(["a/openvino_model.xml", "b/openvino_model.bin"]),
            None
        );

        // Empty-stem dotfiles and extensionless names are ignored.
        assert_eq!(weight_format([".xml", ".bin"]), None);
        assert_eq!(weight_format([".gguf"]), None);
        assert_eq!(weight_format([".gguf_v2"]), None);
        assert_eq!(weight_format([".safetensors"]), None);
        assert_eq!(weight_format(["gguf", "gguf_v2", "safetensors"]), None);

        // Unsafe relative paths are ignored for all formats.
        for unsafe_case in [
            vec!["../model.gguf"],
            vec!["/abs/model.gguf"],
            vec!["../model.safetensors"],
            vec!["../model.xml", "../model.bin"],
            vec!["a\\b.gguf"],
        ] {
            assert_eq!(weight_format(unsafe_case.clone()), None, "{unsafe_case:?}");
        }
        assert_eq!(
            weight_format([
                "../model.safetensors",
                "openvino_model.xml",
                "openvino_model.bin",
            ]),
            Some("openvino")
        );
    }

    #[test]
    fn keep_paired_xml_paths_drops_stray_mismatched_and_unsafe_xml() {
        let kept = keep_paired_xml_paths([
            "openvino_model.xml",
            "openvino_model.bin",
            "fp16/Model.XML",
            "fp16/Model.BIN",
            "stray.xml",
            "a/split.xml",
            "b/split.bin",
            "Case.xml",
            "case.bin",
            "../escape.xml",
            "../escape.bin",
            ".xml",
            ".bin",
            "model.safetensors",
            "config.json",
        ]);
        for expected in [
            "openvino_model.xml",
            "openvino_model.bin",
            "fp16/Model.XML",
            "fp16/Model.BIN",
            "b/split.bin",
            "case.bin",
            "../escape.bin",
            ".bin",
            "model.safetensors",
            "config.json",
        ] {
            assert!(kept.contains(expected), "{expected} should be kept");
        }
        for dropped in [
            "stray.xml",
            "a/split.xml",
            "Case.xml",
            "../escape.xml",
            ".xml",
        ] {
            assert!(!kept.contains(dropped), "{dropped} should be dropped");
        }
    }

    fn split_fixture_layer(
        store: &OciStore,
        bytes: &[u8],
        name: &str,
    ) -> crate::storage::oci::Descriptor {
        let mut d = store.write_blob(HF_GGUF_MEDIA_TYPE, bytes).unwrap();
        d.annotations
            .get_or_insert_with(Default::default)
            .insert("org.cncf.model.filepath".to_string(), name.to_string());
        d
    }

    fn split_primary_explicit_meta_fixture(split_count: u32) -> Vec<u8> {
        crate::gguf::test_split_primary_gguf_bytes(
            split_count,
            "llama",
            &[
                ("llama.context_length", 4096),
                ("general.parameter_count", 700_000_000),
                ("general.file_type", 15),
            ],
            &[],
            &["blk.0.weight"],
        )
    }

    fn split_fixture_shards() -> (Vec<u8>, Vec<u8>) {
        // Shard 0 carries architecture + 1 tensor (32 params); shard 1 omits
        // architecture and carries 2 tensors (64 params).
        let shard0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let shard1 =
            crate::gguf::test_split_sibling_with_tensors(1, 2, &["blk.1.weight", "blk.2.weight"]);
        (shard0, shard1)
    }

    #[test]
    fn gguf_info_sums_complete_stored_and_extracted_tar_split_shards() {
        let (shard0, shard1) = split_fixture_shards();
        let projector = crate::gguf::test_projector_gguf_bytes();
        let (store, mut manifest) = manifest_with(vec![]);
        let d1 = split_fixture_layer(&store, &shard1, "m-00002-of-00002.gguf");
        let d0 = split_fixture_layer(&store, &shard0, "m-00001-of-00002.gguf");
        let dproj = split_fixture_layer(&store, &projector, "mmproj-F16.gguf");
        manifest.layers = vec![d1.clone(), d0, dproj];

        // Complete 2-shard raw manifest (stored shard 1 before shard 0) + mmproj:
        // anchors metadata on shard 0 and sums only the primary weight shards (32 + 64 = 96).
        let cache = tempfile::tempdir().unwrap();
        let info = gguf_info(store.root(), cache.path(), &manifest).expect("split info");
        assert_eq!(info.architecture(), Some("llama"));
        assert_eq!(info.context_length(), Some(4096));
        assert_eq!(info.parameter_count, 96);
        assert_eq!(info.reported_parameter_count(), Some(96));

        // `--split-no-tensor-first`: shard 0 has 0 tensors; sum and quantization come from shard 1.
        let meta_only_shard0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "llama",
            &[("llama.context_length", 4096)],
            &[],
            &[],
        );
        let d0_empty = split_fixture_layer(&store, &meta_only_shard0, "m-00001-of-00002.gguf");
        let mut meta_first_manifest = manifest.clone();
        meta_first_manifest.layers = vec![d0_empty, d1];
        let info =
            gguf_info(store.root(), cache.path(), &meta_first_manifest).expect("meta-first info");
        assert_eq!(info.architecture(), Some("llama"));
        assert_eq!(info.parameter_count, 64);
        assert_eq!(info.quantization.as_deref(), Some("Q4_K"));

        // Single multi-shard tar layer sums across every shard, in place and extracted.
        let mut tar_buf = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_buf);
            for (name, bytes) in [
                ("m-00002-of-00002.gguf", shard1.as_slice()),
                ("m-00001-of-00002.gguf", shard0.as_slice()),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, name, bytes).unwrap();
            }
            builder.finish().unwrap();
        }
        let mut tar_desc = store
            .write_blob("application/vnd.oci.image.layer.v1.tar", &tar_buf)
            .unwrap();
        tar_desc
            .annotations
            .get_or_insert_with(Default::default)
            .insert(
                "org.cncf.model.filepath".to_string(),
                "m-00001-of-00002.gguf".to_string(),
            );
        let mut tar_manifest = manifest.clone();
        tar_manifest.layers = vec![tar_desc.clone()];
        let in_place = gguf_info(store.root(), cache.path(), &tar_manifest).expect("in-place info");
        assert_eq!(in_place.architecture(), Some("llama"));
        assert_eq!(in_place.parameter_count, 96);
        layers::extract_tar_layer(store.root(), cache.path(), &tar_desc, Compression::None)
            .unwrap();
        let tar_info =
            gguf_info(store.root(), cache.path(), &tar_manifest).expect("extracted tar info");
        assert_eq!(tar_info.architecture(), Some("llama"));
        assert_eq!(tar_info.parameter_count, 96);
    }

    #[test]
    fn a_tar_of_several_ggufs_gives_the_same_one_in_place_and_extracted() {
        let [a, b] =
            [2, 15].map(|t| crate::gguf::test_gguf_bytes_with(&[("general.file_type", t)]));
        // The second is picked: `a/` is before `a-b/` as a path, though not
        // as a string or in the archive.
        let weights = [("a-b/m.gguf", &a[..]), ("a/m.gguf", &b[..])];
        let projectors = [("a-b/mmproj.gguf", &a[..]), ("a/mmproj.gguf", &b[..])];
        // A name without `mmproj` goes first, as in the loader.
        let mixed = [("mmproj.gguf", &a[..]), ("n.gguf", &b[..])];
        let (store, mut manifest) = manifest_with(vec![]);
        let model = tar_layer(&store, "weight", "tar", &weights);
        for (projector, name) in [(&projectors, "same name"), (&mixed, "mixed")] {
            let projector = tar_layer(&store, "weight", "tar", projector);
            manifest.layers = vec![model.clone(), projector];
            let cache = tempfile::tempdir().unwrap();
            let file_types = || {
                [gguf_info, projector_info].map(|read| {
                    read(store.root(), cache.path(), &manifest)
                        .and_then(|info| info.u64("general.file_type"))
                })
            };
            assert_eq!(file_types(), [Some(15); 2], "{name}, in place");
            for layer in &manifest.layers {
                layers::extract_tar_layer(store.root(), cache.path(), layer, Compression::None)
                    .unwrap();
            }
            assert_eq!(file_types(), [Some(15); 2], "{name}, extracted");
        }
    }

    #[test]
    fn gguf_info_handles_incomplete_corrupt_and_missing_shard_zero_stored_splits() {
        let (shard0, shard1) = split_fixture_shards();
        let projector = crate::gguf::test_projector_gguf_bytes();
        let (store, manifest) = manifest_with(vec![]);
        let d0 = split_fixture_layer(&store, &shard0, "m-00001-of-00002.gguf");
        let d1 = split_fixture_layer(&store, &shard1, "m-00002-of-00002.gguf");
        let dproj = split_fixture_layer(&store, &projector, "mmproj-F16.gguf");
        let cache = tempfile::tempdir().unwrap();

        // Incomplete split set (missing shard 1): keeps shard 0 metadata, zeroes parameter_count.
        let mut incomplete = manifest.clone();
        incomplete.layers = vec![d0.clone(), dproj.clone()];
        let info = gguf_info(store.root(), cache.path(), &incomplete).expect("partial info");
        assert_eq!(info.architecture(), Some("llama"));
        assert_eq!(info.parameter_count, 0);
        assert_eq!(info.reported_parameter_count(), None);

        // Truncated extra raw GGUF layer suppresses parameter_count while keeping shard 0.
        let d_corrupt = split_fixture_layer(&store, b"GGUF\x03\x00", "m-00003-of-00002.gguf");
        let mut corrupt_manifest = manifest.clone();
        corrupt_manifest.layers = vec![d0, d1.clone(), d_corrupt];
        let corrupt_info =
            gguf_info(store.root(), cache.path(), &corrupt_manifest).expect("stored corrupt extra");
        assert_eq!(corrupt_info.architecture(), Some("llama"));
        assert_eq!(corrupt_info.parameter_count, 0);

        // Missing shard 0 (only shard 1 present) returns None rather than shard 1's keys.
        let mut shard1_only = manifest.clone();
        shard1_only.layers = vec![d1.clone(), dproj];
        assert!(
            gguf_info(store.root(), cache.path(), &shard1_only).is_none(),
            "missing shard 0 must not surface shard 1 as model_info"
        );

        // Corrupt shard 0 alongside readable shard 1 also returns None.
        let d0_corrupt = split_fixture_layer(&store, b"GGUF\x03\x00", "m-00001-of-00002.gguf");
        let mut corrupt_s0_manifest = manifest.clone();
        corrupt_s0_manifest.layers = vec![d0_corrupt, d1.clone()];
        assert!(
            gguf_info(store.root(), cache.path(), &corrupt_s0_manifest).is_none(),
            "corrupt shard 0 must not fall back to shard 1"
        );

        // Unextracted tar shard 0 alongside readable raw shard 1 returns (None, true).
        let mut tar_s0 = store
            .write_blob("application/vnd.oci.image.layer.v1.tar", b"not-extracted")
            .unwrap();
        tar_s0
            .annotations
            .get_or_insert_with(Default::default)
            .insert(
                "org.cncf.model.filepath".to_string(),
                "m-00001-of-00002.gguf".to_string(),
            );
        let mut pending_s0_manifest = manifest;
        pending_s0_manifest.layers = vec![tar_s0, d1];
        let (pending_info, pending_flag) =
            gguf_info_checked(store.root(), cache.path(), &pending_s0_manifest);
        assert!(pending_info.is_none());
        assert!(pending_flag);
    }

    #[test]
    fn gguf_info_and_chat_template_read_only_shard_zero_when_siblings_unneeded() {
        // Explicit general.parameter_count with tensor-derived quantization and
        // no general.file_type so the one-read fast path exercises
        // `info.quantization.is_some()`.
        let shard0_explicit = crate::gguf::test_split_primary_gguf_bytes(
            3,
            "llama",
            &[
                ("general.parameter_count", 700_000_000),
                ("llama.context_length", 4096),
            ],
            &[("tokenizer.chat_template", "{{ explicit_tmpl }}")],
            &["blk.0.weight"],
        );
        let shard0_no_explicit = crate::gguf::test_split_primary_gguf_bytes(
            3,
            "llama",
            &[("llama.context_length", 4096)],
            &[("tokenizer.chat_template", "{{ no_explicit_tmpl }}")],
            &["blk.0.weight"],
        );
        let shard1 = crate::gguf::test_split_sibling_gguf_bytes(1, 3);
        let shard2 = crate::gguf::test_split_sibling_gguf_bytes(2, 3);

        let dir = tempfile::tempdir().unwrap();
        let p0_exp = dir.path().join("m-00001-of-00003.gguf");
        let p1 = dir.path().join("m-00002-of-00003.gguf");
        let p2 = dir.path().join("m-00003-of-00003.gguf");
        std::fs::write(&p0_exp, &shard0_explicit).unwrap();
        std::fs::write(&p1, &shard1).unwrap();
        std::fs::write(&p2, &shard2).unwrap();

        // 1. Stored path with non-zero general.parameter_count: reads only shard 0 (1 read).
        let sources_exp = vec![
            (
                std::ffi::OsString::from("m-00001-of-00003.gguf"),
                Some(p0_exp.clone()),
            ),
            (
                std::ffi::OsString::from("m-00002-of-00003.gguf"),
                Some(p1.clone()),
            ),
            (
                std::ffi::OsString::from("m-00003-of-00003.gguf"),
                Some(p2.clone()),
            ),
        ];
        let mut reads = 0usize;
        let info = read_gguf_info_from_sources(sources_exp, true, |p| {
            reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("explicit param count info");
        assert_eq!(
            reads, 1,
            "sibling shards must not be read when general.parameter_count > 0"
        );
        assert_eq!(info.reported_parameter_count(), Some(700_000_000));
        assert_eq!(info.parameter_count, 0);
        assert!(
            info.u64("general.file_type").is_none(),
            "fixture must omit general.file_type to cover tensor-derived quantization"
        );
        assert!(info.quantization.is_some());

        // 2. Mounted dir with non-zero general.parameter_count: reads only shard 0 (1 read).
        let mut dir_reads = 0usize;
        let dir_info = dir_gguf_info_with_reader(dir.path(), |p| {
            dir_reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("mounted explicit param count info");
        assert_eq!(
            dir_reads, 1,
            "mounted dir must not read sibling shards when general.parameter_count > 0"
        );
        assert_eq!(dir_info.reported_parameter_count(), Some(700_000_000));
        assert!(dir_info.u64("general.file_type").is_none());
        assert!(dir_info.quantization.is_some());

        // 3. `chat_template` path (`sum_siblings = false`) WITHOUT general.parameter_count:
        // reads only shard 0 (1 read).
        let no_exp_dir = tempfile::tempdir().unwrap();
        let p0_no = no_exp_dir.path().join("m-00001-of-00003.gguf");
        let p1_no = no_exp_dir.path().join("m-00002-of-00003.gguf");
        let p2_no = no_exp_dir.path().join("m-00003-of-00003.gguf");
        std::fs::write(&p0_no, &shard0_no_explicit).unwrap();
        std::fs::write(&p1_no, &shard1).unwrap();
        std::fs::write(&p2_no, &shard2).unwrap();
        let sources_no = || {
            vec![
                (
                    std::ffi::OsString::from("m-00001-of-00003.gguf"),
                    Some(p0_no.clone()),
                ),
                (
                    std::ffi::OsString::from("m-00002-of-00003.gguf"),
                    Some(p1_no.clone()),
                ),
                (
                    std::ffi::OsString::from("m-00003-of-00003.gguf"),
                    Some(p2_no.clone()),
                ),
            ]
        };
        let mut tmpl_reads = 0usize;
        let tmpl_info = read_gguf_info_from_sources(sources_no(), false, |p| {
            tmpl_reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("chat_template shard 0 info");
        assert_eq!(tmpl_reads, 1, "chat_template must read only shard 0");
        assert_eq!(
            tmpl_info.str("tokenizer.chat_template"),
            Some("{{ no_explicit_tmpl }}")
        );

        // 4. Stored path WITHOUT general.parameter_count: reads each shard exactly once (3 reads)
        // and sums all three shards (32 + 32 + 32 = 96).
        let mut sum_reads = 0usize;
        let sum_info = read_gguf_info_from_sources(sources_no(), true, |p| {
            sum_reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("summed split info");
        assert_eq!(sum_reads, 3, "each shard must be read at most once");
        assert_eq!(sum_info.parameter_count, 96);
    }

    #[test]
    fn dir_gguf_info_sums_complete_mounted_split_sets_and_ignores_unrelated_files() {
        let (shard0, shard1) = split_fixture_shards();
        let projector = crate::gguf::test_projector_gguf_bytes();

        // Mounted directory with selected split shards + mmproj + unrelated
        // excluded files (including a truncated unrelated file): sums the
        // selected prefix and ignores deliberately excluded files.
        let mount = tempfile::tempdir().unwrap();
        std::fs::write(mount.path().join("alpha-00002-of-00002.gguf"), &shard1).unwrap();
        std::fs::write(mount.path().join("alpha-00001-of-00002.gguf"), &shard0).unwrap();
        std::fs::write(mount.path().join("mmproj-F16.gguf"), &projector).unwrap();
        std::fs::write(
            mount.path().join("imatrix.gguf"),
            crate::gguf::test_gguf_bytes_raw(&[], &[], &[], &["imp.0"]),
        )
        .unwrap();
        std::fs::write(mount.path().join("z-unrelated-corrupt.gguf"), b"GGUF\x03").unwrap();
        let mounted_info = dir_gguf_info(mount.path()).expect("mounted split info");
        assert_eq!(mounted_info.architecture(), Some("llama"));
        assert_eq!(mounted_info.parameter_count, 96);

        // Mounted directory containing two distinct split sets: selects the
        // first set (`alpha`, 32 + 32 = 64) rather than mixing `alpha0` with `beta1`.
        let alpha0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let alpha1 = crate::gguf::test_split_sibling_gguf_bytes(1, 2);
        let beta0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "qwen2",
            &[],
            &[],
            &["blk.0.weight", "blk.1.weight"],
        );
        let beta1 = crate::gguf::test_split_sibling_with_tensors(
            1,
            2,
            &["blk.2.weight", "blk.3.weight", "blk.4.weight"],
        );
        let two_sets = tempfile::tempdir().unwrap();
        std::fs::write(two_sets.path().join("alpha-00001-of-00002.gguf"), &alpha0).unwrap();
        std::fs::write(two_sets.path().join("alpha-00002-of-00002.gguf"), &alpha1).unwrap();
        std::fs::write(two_sets.path().join("beta-00001-of-00002.gguf"), &beta0).unwrap();
        std::fs::write(two_sets.path().join("beta-00002-of-00002.gguf"), &beta1).unwrap();
        let two_sets_info = dir_gguf_info(two_sets.path()).expect("selected alpha set");
        assert_eq!(two_sets_info.architecture(), Some("llama"));
        assert_eq!(two_sets_info.parameter_count, 64);

        // Compatible suffixless complete pair (`a0.gguf` llama + `a1.gguf`) sums cleanly.
        let compat_suffixless = tempfile::tempdir().unwrap();
        std::fs::write(compat_suffixless.path().join("a0.gguf"), &alpha0).unwrap();
        std::fs::write(compat_suffixless.path().join("a1.gguf"), &alpha1).unwrap();
        let compat_info =
            dir_gguf_info(compat_suffixless.path()).expect("compatible suffixless pair");
        assert_eq!(compat_info.architecture(), Some("llama"));
        assert_eq!(compat_info.parameter_count, 64);
    }

    #[test]
    fn dir_gguf_info_suppresses_sum_for_incomplete_ambiguous_or_corrupt_mounted_splits() {
        let (shard0, shard1) = split_fixture_shards();
        let alpha0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let alpha1 = crate::gguf::test_split_sibling_gguf_bytes(1, 2);
        let beta0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "qwen2",
            &[],
            &[],
            &["blk.0.weight", "blk.1.weight"],
        );
        let beta1 = crate::gguf::test_split_sibling_with_tensors(
            1,
            2,
            &["blk.2.weight", "blk.3.weight", "blk.4.weight"],
        );
        let qwen_s1 = crate::gguf::test_split_shard_gguf_bytes(
            1,
            2,
            &[],
            &[("general.architecture", "qwen2")],
            &["blk.1.weight"],
        );

        // Incomplete primary split prefix (`alpha0`) alongside another prefix's shard (`beta1`).
        let cross_prefix = tempfile::tempdir().unwrap();
        std::fs::write(
            cross_prefix.path().join("alpha-00001-of-00002.gguf"),
            &alpha0,
        )
        .unwrap();
        std::fs::write(cross_prefix.path().join("beta-00002-of-00002.gguf"), &beta1).unwrap();
        let cross_info = dir_gguf_info(cross_prefix.path()).expect("incomplete alpha set");
        assert_eq!(cross_info.architecture(), Some("llama"));
        assert_eq!(cross_info.parameter_count, 0);

        // Suffixless duplicate split indices in one directory suppress parameter_count.
        let dup_indices = tempfile::tempdir().unwrap();
        std::fs::write(dup_indices.path().join("a0.gguf"), &alpha0).unwrap();
        std::fs::write(dup_indices.path().join("a1.gguf"), &alpha1).unwrap();
        std::fs::write(dup_indices.path().join("b0.gguf"), &beta0).unwrap();
        std::fs::write(dup_indices.path().join("b1.gguf"), &beta1).unwrap();
        let dup_info = dir_gguf_info(dup_indices.path()).expect("ambiguous suffixless sets");
        assert_eq!(dup_info.architecture(), Some("llama"));
        assert_eq!(dup_info.parameter_count, 0);

        // Truncated extra shard matching the selected split prefix suppresses parameter_count.
        let truncated_extra = tempfile::tempdir().unwrap();
        std::fs::write(
            truncated_extra.path().join("m-00001-of-00002.gguf"),
            &shard0,
        )
        .unwrap();
        std::fs::write(
            truncated_extra.path().join("m-00002-of-00002.gguf"),
            &shard1,
        )
        .unwrap();
        std::fs::write(
            truncated_extra.path().join("m-00003-of-00002.gguf"),
            b"GGUF\x03\x00",
        )
        .unwrap();
        let truncated_info =
            dir_gguf_info(truncated_extra.path()).expect("selected prefix with truncated shard");
        assert_eq!(truncated_info.architecture(), Some("llama"));
        assert_eq!(truncated_info.parameter_count, 0);

        // Suffixless shard 0 next to a named shard 1 from another model.
        let suffixless_vs_named = tempfile::tempdir().unwrap();
        std::fs::write(suffixless_vs_named.path().join("a.gguf"), &alpha0).unwrap();
        std::fs::write(
            suffixless_vs_named.path().join("beta-00002-of-00002.gguf"),
            &qwen_s1,
        )
        .unwrap();
        let mixed_named_info =
            dir_gguf_info(suffixless_vs_named.path()).expect("suffixless vs named");
        assert_eq!(mixed_named_info.architecture(), Some("llama"));
        assert_eq!(mixed_named_info.parameter_count, 0);

        // Two suffixless shards with conflicting architectures preserve shard 0 and zero count.
        let suffixless_conflict = tempfile::tempdir().unwrap();
        std::fs::write(suffixless_conflict.path().join("a.gguf"), &alpha0).unwrap();
        std::fs::write(suffixless_conflict.path().join("b.gguf"), &qwen_s1).unwrap();
        let conflict_info =
            dir_gguf_info(suffixless_conflict.path()).expect("conflicting suffixless shards");
        assert_eq!(conflict_info.architecture(), Some("llama"));
        assert_eq!(conflict_info.parameter_count, 0);
    }

    #[test]
    fn dir_gguf_info_preserves_standalone_primary_next_to_split_siblings() {
        let (shard0, shard1) = split_fixture_shards();

        // Selected non-split file (`a.gguf`) next to a complete split set (`z-*`):
        // metadata stays tied to `a.gguf` (never replaced by `z`'s shard 0).
        let standalone_a = crate::gguf::test_gguf_bytes_raw(
            &[("qwen2.context_length", 8192)],
            &[
                ("general.architecture", "qwen2"),
                ("tokenizer.chat_template", "{{ a_prompt }}"),
            ],
            &[],
            &["blk.0.weight"],
        );
        let non_split_first = tempfile::tempdir().unwrap();
        std::fs::write(non_split_first.path().join("a.gguf"), &standalone_a).unwrap();
        std::fs::write(
            non_split_first.path().join("z-00001-of-00002.gguf"),
            &shard0,
        )
        .unwrap();
        std::fs::write(
            non_split_first.path().join("z-00002-of-00002.gguf"),
            &shard1,
        )
        .unwrap();
        let non_split_info = dir_gguf_info(non_split_first.path()).expect("standalone a.gguf");
        assert_eq!(non_split_info.architecture(), Some("qwen2"));
        assert_eq!(non_split_info.context_length(), Some(8192));
        assert_eq!(
            non_split_info.str("tokenizer.chat_template"),
            Some("{{ a_prompt }}")
        );
        assert_eq!(non_split_info.parameter_count, 0);

        // Malformed named `alpha-00001-of-00002.gguf` declaring `split.no=0, split.count=1`
        // next to `alpha-00002-of-00002.gguf` declaring `split.no=0, split.count=2`:
        // `resolve_model_dir` serves `alpha-00001`, so `dir_gguf_info` preserves it with count 0.
        let other_arch_extra = crate::gguf::test_split_primary_gguf_bytes(
            1,
            "other",
            &[("other.context_length", 2048)],
            &[("tokenizer.chat_template", "extra-tmpl")],
            &["blk.extra.weight"],
        );
        let named_malformed = tempfile::tempdir().unwrap();
        std::fs::write(
            named_malformed.path().join("alpha-00001-of-00002.gguf"),
            &other_arch_extra,
        )
        .unwrap();
        std::fs::write(
            named_malformed.path().join("alpha-00002-of-00002.gguf"),
            &shard0,
        )
        .unwrap();
        let named_malformed_info =
            dir_gguf_info(named_malformed.path()).expect("named malformed keeps files[0]");
        assert_eq!(named_malformed_info.architecture(), Some("other"));
        assert_eq!(named_malformed_info.context_length(), Some(2048));
        assert_eq!(
            named_malformed_info.str("tokenizer.chat_template"),
            Some("extra-tmpl")
        );
        assert_eq!(named_malformed_info.parameter_count, 0);
    }

    #[test]
    fn dir_gguf_info_requires_compatible_shard_zero_when_later_shard_sorts_first() {
        let alpha0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let qwen_s1 = crate::gguf::test_split_shard_gguf_bytes(
            1,
            2,
            &[],
            &[("general.architecture", "qwen2")],
            &["blk.1.weight"],
        );
        let sel_s1 = crate::gguf::test_split_shard_gguf_bytes(
            1,
            2,
            &[("llama.context_length", 4096)],
            &[
                ("general.architecture", "llama"),
                ("tokenizer.chat_template", "a-tmpl"),
            ],
            &["blk.1.weight"],
        );
        let single_s0 = crate::gguf::test_split_primary_gguf_bytes(
            1,
            "llama",
            &[("llama.context_length", 8192)],
            &[("tokenizer.chat_template", "b-tmpl")],
            &["blk.extra.weight"],
        );
        let count3_s0 = crate::gguf::test_split_primary_gguf_bytes(
            3,
            "llama",
            &[("llama.context_length", 16384)],
            &[("tokenizer.chat_template", "c3-tmpl")],
            &["blk.0.weight"],
        );
        let matching_s0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "llama",
            &[("llama.context_length", 8192)],
            &[("tokenizer.chat_template", "s0-tmpl")],
            &["blk.0.weight"],
        );

        // Standalone shard 1 with no shard 0 returns None.
        let only_s1 = tempfile::tempdir().unwrap();
        std::fs::write(only_s1.path().join("m-00002-of-00002.gguf"), &sel_s1).unwrap();
        assert!(dir_gguf_info(only_s1.path()).is_none());

        // Selected suffixless shard 1 next to conflicting / mismatched shard 0 returns None
        // rather than exposing shard 1's keys or promoting an incompatible shard 0.
        let reverse_conflict = tempfile::tempdir().unwrap();
        std::fs::write(reverse_conflict.path().join("a.gguf"), &qwen_s1).unwrap();
        std::fs::write(reverse_conflict.path().join("b.gguf"), &alpha0).unwrap();
        assert!(dir_gguf_info(reverse_conflict.path()).is_none());

        let count1_sibling = tempfile::tempdir().unwrap();
        std::fs::write(count1_sibling.path().join("a.gguf"), &sel_s1).unwrap();
        std::fs::write(count1_sibling.path().join("b.gguf"), &single_s0).unwrap();
        assert!(dir_gguf_info(count1_sibling.path()).is_none());

        let count3_sibling = tempfile::tempdir().unwrap();
        std::fs::write(count3_sibling.path().join("a.gguf"), &sel_s1).unwrap();
        std::fs::write(count3_sibling.path().join("b.gguf"), &count3_s0).unwrap();
        assert!(dir_gguf_info(count3_sibling.path()).is_none());

        // Compatible suffixless shard 0 (`split.no=0, split.count=2`) IS promoted over
        // selected shard 1 (`a.gguf`) and sums cleanly — both on its own and alongside
        // a `split.count=1` sibling.
        let rev_compat = tempfile::tempdir().unwrap();
        std::fs::write(rev_compat.path().join("a.gguf"), &sel_s1).unwrap();
        std::fs::write(rev_compat.path().join("b.gguf"), &matching_s0).unwrap();
        let rev_compat_info =
            dir_gguf_info(rev_compat.path()).expect("selected shard1 promotes matching shard0");
        assert_eq!(rev_compat_info.context_length(), Some(8192));
        assert_eq!(
            rev_compat_info.str("tokenizer.chat_template"),
            Some("s0-tmpl")
        );
        assert_eq!(rev_compat_info.parameter_count, 64);

        let rev_with_single = tempfile::tempdir().unwrap();
        std::fs::write(rev_with_single.path().join("a.gguf"), &sel_s1).unwrap();
        std::fs::write(rev_with_single.path().join("b.gguf"), &single_s0).unwrap();
        std::fs::write(rev_with_single.path().join("c.gguf"), &matching_s0).unwrap();
        let rev_with_single_info = dir_gguf_info(rev_with_single.path())
            .expect("selected shard1 skips split.count=1 and promotes matching shard0");
        assert_eq!(rev_with_single_info.context_length(), Some(8192));
        assert_eq!(
            rev_with_single_info.str("tokenizer.chat_template"),
            Some("s0-tmpl")
        );
        assert_eq!(rev_with_single_info.parameter_count, 64);
    }

    #[test]
    fn stored_and_mounted_gguf_info_match_served_primary_with_split_count_one_extra() {
        let sel_s1 = crate::gguf::test_split_shard_gguf_bytes(
            1,
            2,
            &[("llama.context_length", 4096)],
            &[
                ("general.architecture", "llama"),
                ("tokenizer.chat_template", "a-tmpl"),
            ],
            &["blk.1.weight"],
        );
        let matching_s0 = crate::gguf::test_split_primary_gguf_bytes(
            2,
            "llama",
            &[("llama.context_length", 8192)],
            &[("tokenizer.chat_template", "s0-tmpl")],
            &["blk.0.weight"],
        );
        let same_arch_extra = crate::gguf::test_split_primary_gguf_bytes(
            1,
            "llama",
            &[("llama.context_length", 1024)],
            &[("tokenizer.chat_template", "same-extra-tmpl")],
            &["blk.extra.weight"],
        );
        let other_arch_extra = crate::gguf::test_split_primary_gguf_bytes(
            1,
            "other",
            &[("other.context_length", 2048)],
            &[("tokenizer.chat_template", "extra-tmpl")],
            &["blk.extra.weight"],
        );

        let (store, manifest) = manifest_with(vec![]);
        for (tag, extra_bytes, expected_dir_arch, expected_dir_ctx, expected_dir_tmpl) in [
            (
                "same-arch",
                &same_arch_extra,
                "llama",
                1024u64,
                "same-extra-tmpl",
            ),
            (
                "other-arch",
                &other_arch_extra,
                "other",
                2048u64,
                "extra-tmpl",
            ),
        ] {
            let d_extra = split_fixture_layer(&store, extra_bytes, "a-extra.gguf");
            let d_s0 = split_fixture_layer(&store, &matching_s0, "m-00001-of-00002.gguf");
            let d_s1 = split_fixture_layer(&store, &sel_s1, "m-00002-of-00002.gguf");
            let mut stored_extra_manifest = manifest.clone();
            stored_extra_manifest.layers = vec![d_extra, d_s0, d_s1];

            let resolve_cache = tempfile::tempdir().unwrap();
            let digest = format!("sha256:{:064x}", tag.len());
            let (served_path, _) = resolve_gguf(
                store.root(),
                resolve_cache.path(),
                &digest,
                &stored_extra_manifest,
            )
            .expect("stored resolve_gguf accepts standalone split.count=1 extra")
            .expect("stored resolve_gguf returns split primary");
            let served_header = crate::gguf::read_info(&served_path).unwrap();
            assert_eq!(served_header.architecture(), Some("llama"));
            assert_eq!(served_header.context_length(), Some(8192));
            assert_eq!(
                served_header.str("tokenizer.chat_template"),
                Some("s0-tmpl")
            );

            let stored_info = gguf_info(store.root(), resolve_cache.path(), &stored_extra_manifest)
                .expect("stored gguf_info promotes split shard 0 over split.count=1 extra");
            assert_eq!(stored_info.architecture(), Some("llama"));
            assert_eq!(stored_info.context_length(), Some(8192));
            assert_eq!(stored_info.str("tokenizer.chat_template"), Some("s0-tmpl"));
            assert_eq!(stored_info.parameter_count, 64);

            let mounted_extra = tempfile::tempdir().unwrap();
            std::fs::write(mounted_extra.path().join("a-extra.gguf"), extra_bytes).unwrap();
            std::fs::write(
                mounted_extra.path().join("m-00001-of-00002.gguf"),
                &matching_s0,
            )
            .unwrap();
            std::fs::write(mounted_extra.path().join("m-00002-of-00002.gguf"), &sel_s1).unwrap();
            let ModelPath::Gguf(mounted_served, None) =
                resolve_model_dir(mounted_extra.path()).unwrap()
            else {
                panic!("expected mounted GGUF");
            };
            assert_eq!(
                mounted_served.file_name().and_then(|n| n.to_str()),
                Some("a-extra.gguf")
            );
            let mounted_info = dir_gguf_info(mounted_extra.path())
                .expect("mounted dir_gguf_info keeps served a-extra.gguf");
            assert_eq!(mounted_info.architecture(), Some(expected_dir_arch));
            assert_eq!(mounted_info.context_length(), Some(expected_dir_ctx));
            assert_eq!(
                mounted_info.str("tokenizer.chat_template"),
                Some(expected_dir_tmpl)
            );
            assert_eq!(mounted_info.parameter_count, 0);
        }
    }

    #[test]
    fn gguf_info_matches_resolve_gguf_filename_order_for_unsorted_non_split_layers() {
        let plain_a = crate::gguf::test_gguf_bytes_raw(
            &[("qwen2.context_length", 8192)],
            &[
                ("general.architecture", "qwen2"),
                ("general.license", "Apache-2.0"),
                ("tokenizer.chat_template", "a-chat-tmpl"),
            ],
            &[],
            &["blk.0.weight"],
        );
        let plain_b = crate::gguf::test_gguf_bytes_raw(
            &[("llama.context_length", 4096)],
            &[
                ("general.architecture", "llama"),
                ("general.license", "MIT"),
                ("tokenizer.chat_template", "b-chat-tmpl"),
            ],
            &[],
            &["blk.0.weight"],
        );
        let (store, manifest) = manifest_with(vec![]);
        let d_plain_b = split_fixture_layer(&store, &plain_b, "b.gguf");
        let d_plain_a = split_fixture_layer(&store, &plain_a, "a.gguf");
        let mut unsorted_manifest = manifest.clone();
        unsorted_manifest.layers = vec![d_plain_b.clone(), d_plain_a];

        let unsorted_cache = tempfile::tempdir().unwrap();
        let unsorted_digest = format!("sha256:{:064x}", 0x21u64);
        let (unsorted_resolved, _) = resolve_gguf(
            store.root(),
            unsorted_cache.path(),
            &unsorted_digest,
            &unsorted_manifest,
        )
        .expect("unsorted non-split resolve_gguf succeeds")
        .expect("unsorted non-split resolves primary path");
        let resolved_header = crate::gguf::read_info(&unsorted_resolved).unwrap();
        assert_eq!(resolved_header.architecture(), Some("qwen2"));
        assert_eq!(resolved_header.context_length(), Some(8192));
        assert_eq!(resolved_header.str("general.license"), Some("Apache-2.0"));

        let unsorted_info = gguf_info(store.root(), unsorted_cache.path(), &unsorted_manifest)
            .expect("unsorted non-split gguf_info returns resolved a.gguf metadata");
        assert_eq!(unsorted_info.architecture(), Some("qwen2"));
        assert_eq!(unsorted_info.context_length(), Some(8192));
        assert_eq!(unsorted_info.str("general.license"), Some("Apache-2.0"));
        assert_eq!(
            unsorted_info.str("tokenizer.chat_template"),
            Some("a-chat-tmpl")
        );
        assert_eq!(unsorted_info.parameter_count, 0);
        assert_eq!(
            chat_template(
                &store,
                store.root(),
                unsorted_cache.path(),
                &unsorted_manifest
            )
            .as_deref(),
            Some("a-chat-tmpl")
        );

        let corrupt_a = b"GGUF\x03\x00\x00\x00";
        let d_corrupt_a = split_fixture_layer(&store, corrupt_a, "a.gguf");
        let mut corrupt_first_manifest = manifest;
        corrupt_first_manifest.layers = vec![d_plain_b, d_corrupt_a];
        assert!(
            gguf_info(store.root(), unsorted_cache.path(), &corrupt_first_manifest).is_none(),
            "corrupt resolved a.gguf must not display b.gguf metadata"
        );
    }

    #[test]
    fn layer_default_gguf_name_matches_extract_and_weight_sources() {
        let gguf = crate::gguf::test_gguf_bytes_raw(
            &[("llama.context_length", 4096)],
            &[("general.architecture", "llama")],
            &[],
            &["blk.0.weight"],
        );
        let (store, mut manifest) = manifest_with(vec![]);

        // 1. Raw GGUF layer without filepath annotation falls back to digest hex in both helpers.
        let raw_unnamed = store.write_blob(HF_GGUF_MEDIA_TYPE, &gguf).unwrap();
        let raw_hex = digest_hex(&raw_unnamed.digest).unwrap();
        assert_eq!(
            layer_default_gguf_name(&raw_unnamed, Some(raw_hex)),
            std::ffi::OsString::from(raw_hex)
        );
        assert_eq!(
            layer_default_gguf_name(&raw_unnamed, None),
            std::ffi::OsString::from("")
        );

        let cache = tempfile::tempdir().unwrap();
        manifest.layers = vec![raw_unnamed.clone()];
        let (sources, pending) = gguf_weight_sources(store.root(), cache.path(), &manifest);
        assert!(!pending);
        let extracted = extract_gguf_layer_files(store.root(), cache.path(), &raw_unnamed).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(extracted.len(), 1);
        assert_eq!(sources[0].0, extracted[0].0);
        assert_eq!(sources[0].0, std::ffi::OsString::from(raw_hex));

        // 2. Whole GGUF stored under a tar media type without filepath falls back to "model.gguf".
        let tar_unnamed = store
            .write_blob("application/vnd.oci.image.layer.v1.tar", &gguf)
            .unwrap();
        let tar_hex = digest_hex(&tar_unnamed.digest).unwrap().to_string();
        assert_eq!(
            layer_default_gguf_name(&tar_unnamed, Some(&tar_hex)),
            std::ffi::OsString::from("model.gguf")
        );
        let tar_cache = tempfile::tempdir().unwrap();
        let tar_extracted =
            extract_gguf_layer_files(store.root(), tar_cache.path(), &tar_unnamed).unwrap();
        assert_eq!(tar_extracted.len(), 1);
        assert_eq!(tar_extracted[0].0, std::ffi::OsString::from("model.gguf"));

        // 3. Explicit nested filepath annotation resolves to its basename in both helpers.
        let mut nested = tar_unnamed;
        nested
            .annotations
            .get_or_insert_with(Default::default)
            .insert(
                "org.cncf.model.filepath".to_string(),
                "weights/nested-model.gguf".to_string(),
            );
        assert_eq!(
            layer_default_gguf_name(&nested, Some(&tar_hex)),
            std::ffi::OsString::from("nested-model.gguf")
        );
        let nested_cache = tempfile::tempdir().unwrap();
        manifest.layers = vec![nested.clone()];
        let (nested_sources, nested_pending) =
            gguf_weight_sources(store.root(), nested_cache.path(), &manifest);
        assert!(!nested_pending);
        let nested_extracted =
            extract_gguf_layer_files(store.root(), nested_cache.path(), &nested).unwrap();
        assert_eq!(nested_sources.len(), 1);
        assert_eq!(nested_extracted.len(), 1);
        assert_eq!(nested_sources[0].0, nested_extracted[0].0);
        assert_eq!(
            nested_sources[0].0,
            std::ffi::OsString::from("nested-model.gguf")
        );
    }

    #[test]
    fn dir_gguf_info_shared_probe_tail_reads_each_shard_once_and_checks_suffix_mismatch() {
        let shard0_no_explicit = crate::gguf::test_split_gguf_bytes(0, 3);
        let shard1 = crate::gguf::test_split_sibling_gguf_bytes(1, 3);
        let shard2 = crate::gguf::test_split_sibling_gguf_bytes(2, 3);

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("m-00001-of-00003.gguf"),
            &shard0_no_explicit,
        )
        .unwrap();
        std::fs::write(dir.path().join("m-00002-of-00003.gguf"), &shard1).unwrap();
        std::fs::write(dir.path().join("m-00003-of-00003.gguf"), &shard2).unwrap();

        // Summing path reuses the probed primary and reads each shard exactly once (3 reads total).
        let mut sum_reads = 0usize;
        let summed = dir_gguf_info_with_reader(dir.path(), |p| {
            sum_reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("mounted summed split info");
        assert_eq!(sum_reads, 3, "mounted reader must read each shard once");
        assert_eq!(summed.parameter_count, 96);

        // Filename total (3) disagrees with header split.count (2): does not skip validation
        // via the fast path, validates against siblings, and falls back to shard 0 with count 0.
        let shard0_mismatch = split_primary_explicit_meta_fixture(2);
        let mismatch_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            mismatch_dir.path().join("m-00001-of-00003.gguf"),
            &shard0_mismatch,
        )
        .unwrap();
        std::fs::write(mismatch_dir.path().join("m-00002-of-00003.gguf"), &shard1).unwrap();
        let mut mismatch_reads = 0usize;
        let mismatch_info = dir_gguf_info_with_reader(mismatch_dir.path(), |p| {
            mismatch_reads += 1;
            crate::gguf::read_info(p)
        })
        .expect("mismatched suffix falls back to shard 0");
        assert_eq!(
            mismatch_reads, 2,
            "suffix/header mismatch must not bypass sibling validation"
        );
        assert_eq!(mismatch_info.architecture(), Some("llama"));
        assert_eq!(mismatch_info.parameter_count, 0);
    }

    #[test]
    fn validate_stored_gguf_splits_uses_layer_default_gguf_name() {
        let bad_split = crate::gguf::test_split_sibling_gguf_bytes(2, 2);
        let (store, mut manifest) = manifest_with(vec![]);

        // 1. Unnamed raw HF_GGUF_MEDIA_TYPE blob falls back to digest hex via
        // `layer_default_gguf_name`.
        let raw_blob = store.write_blob(HF_GGUF_MEDIA_TYPE, &bad_split).unwrap();
        let raw_hex = digest_hex(&raw_blob.digest).unwrap().to_string();
        manifest.layers = vec![raw_blob];
        let raw_err = validate_stored_gguf_splits(store.root(), &manifest)
            .unwrap_err()
            .to_string();
        assert!(
            raw_err.contains(&raw_hex),
            "expected unnamed raw GGUF error to name digest hex {raw_hex}, got: {raw_err}"
        );

        // 2. Sniffed whole GGUF stored under a tar media type resolves its
        // basename via `layer_default_gguf_name`.
        let mut tar_blob = store
            .write_blob("application/vnd.oci.image.layer.v1.tar", &bad_split)
            .unwrap();
        let tar_hex = digest_hex(&tar_blob.digest).unwrap().to_string();
        tar_blob
            .annotations
            .get_or_insert_with(Default::default)
            .insert(
                "org.cncf.model.filepath".to_string(),
                "weights/sniffed-split.gguf".to_string(),
            );
        manifest.layers = vec![tar_blob];
        let tar_err = validate_stored_gguf_splits(store.root(), &manifest)
            .unwrap_err()
            .to_string();
        assert!(
            tar_err.contains("sniffed-split.gguf"),
            "expected sniffed tar-typed GGUF error to name basename, got: {tar_err}"
        );
        assert!(
            !tar_err.contains(&tar_hex),
            "sniffed tar-typed GGUF error should not fall back to digest hex: {tar_err}"
        );
    }

    #[test]
    fn stored_gguf_info_checks_filename_vs_split_count_mismatch() {
        let shard0_split2 = split_primary_explicit_meta_fixture(2);
        let shard1_split2 = crate::gguf::test_split_sibling_gguf_bytes(1, 2);
        let shard1_split3 = crate::gguf::test_split_sibling_gguf_bytes(1, 3);

        let (store, base_manifest) = manifest_with(vec![]);
        let cache = tempfile::tempdir().unwrap();

        // Matching filename total (2) and header split.count (2) with explicit
        // parameter_count + file_type takes the 1-read fast path.
        let mut valid_manifest = base_manifest.clone();
        valid_manifest.layers = vec![
            split_fixture_layer(&store, &shard0_split2, "m-00001-of-00002.gguf"),
            split_fixture_layer(&store, &shard1_split2, "m-00002-of-00002.gguf"),
        ];
        let (valid_sources, pending) =
            gguf_weight_sources(store.root(), cache.path(), &valid_manifest);
        assert!(!pending);
        let mut valid_reads = 0usize;
        let valid_info = read_gguf_info_from_sources(valid_sources, true, |s| {
            valid_reads += 1;
            s.read_info()
        })
        .expect("matching split.count fast-path info");
        assert_eq!(valid_reads, 1, "matching split.count should use fast path");
        assert!(!shard_zero_needs_siblings(&valid_info));

        // Filename total (3) disagrees with header split.count (2): stored reader
        // must not skip sibling validation via the fast path (with either
        // `sum_siblings = true` or `false`), and falls back to shard 0 with count 0.
        let mut mismatch_manifest = base_manifest;
        mismatch_manifest.layers = vec![
            split_fixture_layer(&store, &shard0_split2, "m-00001-of-00003.gguf"),
            split_fixture_layer(&store, &shard1_split3, "m-00002-of-00003.gguf"),
        ];
        for sum_siblings in [true, false] {
            let (sources, pending) =
                gguf_weight_sources(store.root(), cache.path(), &mismatch_manifest);
            assert!(!pending);
            let mut reads = 0usize;
            let info = read_gguf_info_from_sources(sources, sum_siblings, |s| {
                reads += 1;
                s.read_info()
            })
            .expect("mismatched suffix falls back to shard 0");
            assert_eq!(
                reads, 2,
                "stored reader (sum_siblings={sum_siblings}) must not bypass sibling validation on filename/split.count mismatch"
            );
            assert_eq!(info.architecture(), Some("llama"));
            assert_eq!(info.parameter_count, 0);
        }

        let end_to_end = gguf_info(store.root(), cache.path(), &mismatch_manifest)
            .expect("gguf_info falls back to shard 0 on filename/split.count mismatch");
        assert_eq!(end_to_end.architecture(), Some("llama"));
        assert_eq!(end_to_end.parameter_count, 0);
    }
}
