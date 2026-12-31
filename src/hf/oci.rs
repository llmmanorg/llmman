//! Local OCI layout types and read/write helpers — a Rust equivalent of
//! go-shim/shared_oci.go's blob helpers and manifest_ref.go, plus the
//! CNCF ModelPack manifest construction the Go shim's own (since
//! deleted) `buildCNCFManifest` used to do.
//!
//! Writes the exact same on-disk format Go's `push`/`inspect` and
//! `crate::storage`'s `build`/`tag`/`list`/`run`/`serve` already read
//! and write (content-addressed `blobs/<alg>/<hex>`, `manifests-v2/<repo>/<tag>.json`
//! pointer files, `oci-layout`) — a from-scratch equivalent, not a
//! replacement, so a native pull never needs to call into Go.
//!
//! Shared with `crate::sources`, which stores the ModelScope/NGC/S3/GCS/
//! local-directory sources in exactly this format too.

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

// ---------------------------------------------------------------------------
// OCI image-spec types — just enough of the public spec to round-trip
// what this codebase actually produces/reads (mirrors
// opencontainers/image-spec's Go structs field-for-field).
// ---------------------------------------------------------------------------

pub const MEDIA_TYPE_IMAGE_MANIFEST: &str = "application/vnd.oci.image.manifest.v1+json";
pub const ANNOTATION_REF_NAME: &str = "org.opencontainers.image.ref.name";
pub const ANNOTATION_TITLE: &str = "org.opencontainers.image.title";

/// Matches `ocispec.Descriptor`'s JSON shape exactly.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Descriptor {
    #[serde(rename = "mediaType")]
    pub media_type: String,
    pub digest: String,
    pub size: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urls: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<BTreeMap<String, String>>,
    #[serde(
        rename = "artifactType",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub artifact_type: Option<String>,
}

impl Descriptor {
    pub fn annotation(&self, key: &str) -> Option<&str> {
        self.annotations.as_ref()?.get(key).map(String::as_str)
    }
}

/// Matches `ocispec.Manifest`'s JSON shape exactly.
#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    #[serde(rename = "schemaVersion")]
    pub schema_version: i32,
    #[serde(
        rename = "mediaType",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub media_type: String,
    #[serde(
        rename = "artifactType",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub artifact_type: Option<String>,
    pub config: Descriptor,
    pub layers: Vec<Descriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<BTreeMap<String, String>>,
}

// ---------------------------------------------------------------------------
// CNCF ModelPack config (github.com/modelpack/model-spec) — just the
// fields buildCNCFManifest actually populates.
// ---------------------------------------------------------------------------

pub const ARTIFACT_TYPE_MODEL_MANIFEST: &str = "application/vnd.cncf.model.manifest.v1+json";
pub const MEDIA_TYPE_MODEL_CONFIG: &str = "application/vnd.cncf.model.config.v1+json";
pub const MEDIA_TYPE_MODEL_WEIGHT_RAW: &str = "application/vnd.cncf.model.weight.v1.raw";
pub const MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW: &str =
    "application/vnd.cncf.model.weight.config.v1.raw";
pub const MEDIA_TYPE_MODEL_DOC_RAW: &str = "application/vnd.cncf.model.doc.v1.raw";
/// Inference/handler scripts shipped alongside the weights. Only
/// `crate::sources` produces these — a HuggingFace repo's `.py` files
/// aren't among the ones `select_downloadable_hf_files` fetches.
pub const MEDIA_TYPE_MODEL_CODE_RAW: &str = "application/vnd.cncf.model.code.v1.raw";
pub const ANNOTATION_FILEPATH: &str = "org.cncf.model.filepath";

#[derive(Serialize, Default)]
struct ModelDescriptor {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    licenses: Vec<String>,
    /// The source control revision the weights were taken from (the Hub
    /// commit sha for a HuggingFace pull); CNCF model-spec `descriptor.revision`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    revision: String,
}

#[derive(Serialize)]
struct ModelFS {
    #[serde(rename = "type")]
    kind: String,
    #[serde(rename = "diffIds")]
    diff_ids: Vec<String>,
}

#[derive(Serialize, Default)]
struct ModelCapabilities {
    #[serde(rename = "inputTypes", default, skip_serializing_if = "Vec::is_empty")]
    input_types: Vec<&'static str>,
    #[serde(rename = "outputTypes", default, skip_serializing_if = "Vec::is_empty")]
    output_types: Vec<&'static str>,
}

#[derive(Serialize, Default)]
struct ModelConfig {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capabilities: Option<ModelCapabilities>,
}

#[derive(Serialize)]
struct Model {
    #[serde(rename = "descriptor")]
    descriptor: ModelDescriptor,
    modelfs: ModelFS,
    #[serde(default, skip_serializing_if = "is_default_config")]
    config: ModelConfig,
}

fn is_default_config(c: &ModelConfig) -> bool {
    c.format.is_empty() && c.capabilities.is_none()
}

/// Mirrors `modelMeta` in hf.go: the optional-but-valuable metadata
/// `build_cncf_manifest` populates beyond the bare config.format+modelfs.
#[derive(Default)]
pub struct ModelMeta {
    pub format: String,
    pub licenses: Vec<String>,
    pub vision: bool,
    /// A latent diffusion model: generates media instead of text. The
    /// listed output types (`"image"`, `"video"`, `"audio"`) become the
    /// model's capabilities.
    pub diffusion_outputs: Vec<&'static str>,
}

/// Layer annotation naming the part a sidecar plays in a diffusion
/// model: `"vae"`, `"audio_vae"`, `"text_proj"` or `"text_encoder"`.
/// Layers without it are the model itself (plus mmproj / license).
pub const ANNOTATION_ROLE: &str = "org.llmman.role";

/// [`ANNOTATION_ROLE`] of a speech-LM decoder's paired audio encoder GGUF; not a diffusion role.
pub const ROLE_AUDIO_ENCODER: &str = "audio_encoder";

/// [`ANNOTATION_ROLE`] of the optional DFlash2 draft GGUF; the worker speculates with it when present.
pub const ROLE_SPECULATIVE_DRAFT: &str = "speculative_draft";

/// Layer annotation of the draft model stored with a model: the path of this
/// file in it. The layer has no role, file path or title: older versions and
/// other tools skip it then, where they would take a further GGUF for a part
/// of the model.
pub const ANNOTATION_DRAFT: &str = "org.llmman.draft";

/// [`ANNOTATION_ROLE`] of a multimodal projector (`--mmproj`) GGUF; not a diffusion role.
pub const ROLE_PROJECTOR: &str = "projector";

/// Inspects an unroled raw GGUF weight layer once: records [`ROLE_PROJECTOR`]
/// when its header identifies a multimodal projector, and returns its shard
/// entry `(name, info, is_mmproj)` for split validation.
fn inspect_gguf_layer(
    layout_dir: &Path,
    single_layer_filepath: Option<&str>,
    layer: &mut Descriptor,
) -> Option<(std::ffi::OsString, Result<crate::gguf::Info>, bool)> {
    if layer.media_type != MEDIA_TYPE_MODEL_WEIGHT_RAW
        || layer.annotation(ANNOTATION_ROLE).is_some()
        || layer.annotation(ANNOTATION_DRAFT).is_some()
    {
        return None;
    }
    let explicit_name = layer
        .annotation(ANNOTATION_FILEPATH)
        .or_else(|| layer.annotation(ANNOTATION_TITLE))
        .or(single_layer_filepath)
        .map(str::to_owned);
    if let Some(name) = explicit_name.as_deref() {
        if !crate::modelpack::is_gguf_filename(name) {
            return None;
        }
    }
    let path = match digest_to_path(layout_dir, &layer.digest) {
        Ok(path) if path.exists() => path,
        _ => return None,
    };
    let info = crate::gguf::read_info(&path);
    if explicit_name.is_none() && info.is_err() {
        return None;
    }
    let is_projector = info.as_ref().is_ok_and(crate::gguf::Info::is_projector);
    if is_projector {
        layer
            .annotations
            .get_or_insert_with(BTreeMap::new)
            .insert(ANNOTATION_ROLE.to_string(), ROLE_PROJECTOR.to_string());
    }
    let display = explicit_name.as_deref().unwrap_or(&layer.digest);
    let is_mmproj = is_projector || crate::modelpack::is_mmproj_name(display);
    Some((std::ffi::OsString::from(display), info, is_mmproj))
}

/// Manifest annotation for the `owner/repo` a model was pulled from.
pub const ANNOTATION_REPO: &str = "ai.model.repo";
/// Manifest annotation carrying the same source revision as the config's
/// `descriptor.revision`, so `llmman show` surfaces it without reading
/// the config blob.
pub const ANNOTATION_REVISION: &str = "org.llmman.revision";

/// Builds a conformant CNCF model-spec config blob and manifest
/// referencing `layers`, writing each into `layout_dir`, and returns the
/// manifest's descriptor. `filepath_annotation` sets the manifest-level
/// `org.cncf.model.filepath` annotation for the single-weight-file case
/// (GGUF); pass `""` for the multi-layer safetensors case. `commit` is
/// the source revision recorded as `descriptor.revision` and the
/// `org.llmman.revision` annotation; pass `""` when the source has none.
pub fn build_cncf_manifest(
    layout_dir: &Path,
    meta: &ModelMeta,
    model_repo: &str,
    filepath_annotation: &str,
    commit: &str,
    mut layers: Vec<Descriptor>,
) -> Result<Descriptor> {
    let single_layer_filepath =
        (layers.len() == 1 && !filepath_annotation.is_empty()).then_some(filepath_annotation);
    let mut gguf_shards = Vec::new();
    for layer in &mut layers {
        if let Some(shard) = inspect_gguf_layer(layout_dir, single_layer_filepath, layer) {
            gguf_shards.push(shard);
        }
    }
    crate::modelpack::validate_gguf_shards(gguf_shards)?;
    let (cfg_data, mut manifest) = cncf_manifest_parts(
        meta,
        model_repo,
        filepath_annotation,
        commit,
        layers,
        BTreeMap::new(),
    )?;
    manifest.config = write_blob(layout_dir, MEDIA_TYPE_MODEL_CONFIG, &cfg_data)
        .context("store CNCF model config")?;
    let manifest_data = serde_json::to_vec(&manifest).context("marshal CNCF manifest")?;
    write_blob(layout_dir, MEDIA_TYPE_IMAGE_MANIFEST, &manifest_data).context("store CNCF manifest")
}

/// The config blob bytes and the manifest (its `config` still unset: store
/// the bytes and fill it) of a CNCF ModelPack over `layers`: what
/// [`build_cncf_manifest`] writes, for a caller that stores them itself (the
/// hub). `extra_annotations` are added to the manifest's own.
pub fn cncf_manifest_parts(
    meta: &ModelMeta,
    model_repo: &str,
    filepath_annotation: &str,
    commit: &str,
    layers: Vec<Descriptor>,
    extra_annotations: BTreeMap<String, String>,
) -> Result<(Vec<u8>, Manifest)> {
    let model = Model {
        descriptor: ModelDescriptor {
            licenses: meta.licenses.clone(),
            revision: commit.to_string(),
        },
        modelfs: ModelFS {
            kind: "layers".to_string(),
            diff_ids: layers.iter().map(|l| l.digest.clone()).collect(),
        },
        config: ModelConfig {
            format: meta.format.clone(),
            capabilities: if !meta.diffusion_outputs.is_empty() {
                Some(ModelCapabilities {
                    input_types: vec!["text"],
                    output_types: meta.diffusion_outputs.clone(),
                })
            } else {
                meta.vision.then(|| ModelCapabilities {
                    input_types: vec!["text", "image"],
                    output_types: vec!["text"],
                })
            },
        },
    };
    let cfg_data = serde_json::to_vec(&model).context("marshal CNCF model config")?;

    let mut annotations = BTreeMap::new();
    annotations.insert(ANNOTATION_REPO.to_string(), model_repo.to_string());
    if !filepath_annotation.is_empty() {
        annotations.insert(
            ANNOTATION_FILEPATH.to_string(),
            filepath_annotation.to_string(),
        );
    }
    if !commit.is_empty() {
        annotations.insert(ANNOTATION_REVISION.to_string(), commit.to_string());
    }
    annotations.extend(extra_annotations);
    let manifest = Manifest {
        schema_version: 2,
        media_type: MEDIA_TYPE_IMAGE_MANIFEST.to_string(),
        artifact_type: Some(ARTIFACT_TYPE_MODEL_MANIFEST.to_string()),
        config: Descriptor::default(),
        layers,
        annotations: Some(annotations),
    };
    Ok((cfg_data, manifest))
}

/// A licence file from disk, stored like one found in the source repository.
pub struct LicenseFile {
    name: String,
    pub data: Vec<u8>,
}

impl LicenseFile {
    pub fn read(path: &Path) -> Result<Self> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        anyhow::ensure!(
            crate::sources::is_license_file(name),
            "{}: a licence file is stored under its own name, which must be LICENSE, LICENCE, \
             NOTICE, USE_POLICY or USAGE_POLICY, optionally with .txt or .md",
            path.display()
        );
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        anyhow::ensure!(!data.is_empty(), "{} is empty", path.display());
        Ok(Self {
            name: name.to_string(),
            data,
        })
    }

    /// Reads every path; two files cannot share a name.
    pub fn read_all(paths: &[PathBuf]) -> Result<Vec<Self>> {
        let mut files: Vec<Self> = Vec::with_capacity(paths.len());
        for path in paths {
            let file = Self::read(path)?;
            anyhow::ensure!(
                !files.iter().any(|f| f.replaces(&file.name)),
                "two licence files are named {}",
                file.name
            );
            files.push(file);
        }
        Ok(files)
    }

    /// Whether this file takes the place of the source's file at `path`.
    pub fn replaces(&self, path: &str) -> bool {
        self.name.eq_ignore_ascii_case(path)
    }

    pub fn descriptor(&self) -> Descriptor {
        Descriptor {
            media_type: MEDIA_TYPE_MODEL_DOC_RAW.to_string(),
            digest: format!("sha256:{:x}", Sha256::digest(&self.data)),
            size: self.data.len() as i64,
            annotations: Some(BTreeMap::from([(
                ANNOTATION_FILEPATH.to_string(),
                self.name.clone(),
            )])),
            ..Default::default()
        }
    }
}

/// Adds `licenses` to the model staged under `reference`, in place of files of
/// the same name.
pub fn add_license_files(
    layout_dir: &Path,
    reference: &str,
    licenses: &[LicenseFile],
) -> Result<()> {
    if licenses.is_empty() {
        return Ok(());
    }
    let staged = read_manifest_ref(layout_dir, reference)?;
    let mut manifest: Manifest = serde_json::from_slice(&read_blob(layout_dir, &staged.digest)?)?;
    manifest.layers.retain(|l| {
        !l.annotation(ANNOTATION_FILEPATH)
            .is_some_and(|path| licenses.iter().any(|f| f.replaces(path)))
    });
    for file in licenses {
        write_blob(layout_dir, MEDIA_TYPE_MODEL_DOC_RAW, &file.data)?;
        manifest.layers.push(file.descriptor());
    }
    let mut config: serde_json::Value =
        serde_json::from_slice(&read_blob(layout_dir, &manifest.config.digest)?)?;
    config["modelfs"]["diffIds"] = manifest.layers.iter().map(|l| l.digest.clone()).collect();
    manifest.config = write_blob(
        layout_dir,
        MEDIA_TYPE_MODEL_CONFIG,
        &crate::storage::oci::sorted_json(config)?,
    )?;
    let desc = write_blob(
        layout_dir,
        MEDIA_TYPE_IMAGE_MANIFEST,
        &serde_json::to_vec(&manifest)?,
    )?;
    write_manifest_ref(layout_dir, reference, desc)
}

// ---------------------------------------------------------------------------
// Blob storage — mirrors shared_oci.go's blobPath/readBlob/writeBlob/
// writeBlobStream/blobExists.
// ---------------------------------------------------------------------------

/// Process-wide, so no two temp paths written here can ever collide.
fn next_counter() -> u64 {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn digest_to_path(layout_dir: &Path, digest: &str) -> Result<PathBuf> {
    let (alg, hex) = digest
        .split_once(':')
        .with_context(|| format!("malformed digest {digest:?}"))?;
    Ok(layout_dir.join("blobs").join(alg).join(hex))
}

/// True when `path` itself (without following symlinks) is a regular file of
/// `expected_size` bytes — matching the read-side regular-file guard.
pub(crate) fn is_reusable_blob(path: &Path, expected_size: u64) -> bool {
    std::fs::symlink_metadata(path)
        .is_ok_and(|m| m.file_type().is_file() && m.len() == expected_size)
}

/// Whether `s` is 64 lowercase hex digits, safe to use as a file name.
pub(crate) fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Renames `staged` to the blob `dest`, replacing a symlink or wrong-sized
/// entry. Returns false (staged left for its owner) if `dest` is already a
/// reusable blob; losing the race to an identical sibling is not an error
/// (Windows fails the rename).
pub(crate) fn publish_staged_blob(staged: &Path, dest: &Path, size: u64) -> std::io::Result<bool> {
    if is_reusable_blob(dest, size) {
        crate::fsutil::touch(dest);
        return Ok(false);
    }
    match std::fs::rename(staged, dest) {
        Ok(()) => Ok(true),
        Err(_) if is_reusable_blob(dest, size) => {
            crate::fsutil::touch(dest);
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

pub fn blob_exists(layout_dir: &Path, desc: &Descriptor) -> bool {
    let Ok(expected_size) = u64::try_from(desc.size) else {
        return false;
    };
    digest_to_path(layout_dir, &desc.digest).is_ok_and(|p| is_reusable_blob(&p, expected_size))
}

pub fn read_blob(layout_dir: &Path, digest: &str) -> Result<Vec<u8>> {
    let path = digest_to_path(layout_dir, digest)?;
    crate::verify::read_regular_blob(&path).context("read blob")
}

/// Atomically writes `data` to the layout's blobs directory, keyed by its
/// own sha256 — mirrors `writeBlob`.
pub fn write_blob(layout_dir: &Path, media_type: &str, data: &[u8]) -> Result<Descriptor> {
    let digest = format!("sha256:{:x}", Sha256::digest(data));
    let dir = layout_dir.join("blobs").join("sha256");
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(digest.trim_start_matches("sha256:"));
    if is_reusable_blob(&dest, data.len() as u64) {
        crate::fsutil::touch(&dest);
        return Ok(Descriptor {
            media_type: media_type.to_string(),
            digest,
            size: data.len() as i64,
            ..Default::default()
        });
    }
    // A counter, not a name derived from the digest: two concurrent
    // writes of byte-identical content (same digest) would otherwise
    // share a tmp path and could truncate each other mid-write.
    let tmp = dir.join(format!("{}-{}.tmp", std::process::id(), next_counter()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        let _ = std::fs::remove_file(&tmp);
        if !is_reusable_blob(&dest, data.len() as u64) {
            return Err(e.into());
        }
    }
    Ok(Descriptor {
        media_type: media_type.to_string(),
        digest,
        size: data.len() as i64,
        ..Default::default()
    })
}

/// Stores a file already on local disk as a blob, hashing a chunk at a
/// time rather than reading it whole into memory — the input here is a
/// multi-gigabyte safetensors shard.
///
/// `consume` moves the file in (a temp file this process owns and that
/// nothing else can be writing). Otherwise it is copied and hashed in
/// one pass into a temp file, so the bytes stored under the returned
/// digest are the exact bytes that were hashed even if the caller's own
/// file changes underneath; either way that file is left untouched.
///
/// A file whose digest is already stored costs nothing to re-offer, so
/// the caller still owns any staging file after this returns.
pub fn write_blob_from_file(
    layout_dir: &Path,
    media_type: &str,
    path: &Path,
    consume: bool,
) -> Result<Descriptor> {
    if consume {
        // Owning the file means nobody else is writing it, so hashing it
        // where it lies and then renaming is safe — and free.
        let hex = crate::fsutil::sha256_of_file(path)?;
        return adopt_hashed_file(layout_dir, media_type, path, &hex);
    }
    stage_blob_from_file(layout_dir, media_type, path, |_| Ok((Vec::new(), 0)))?.publish()
}

/// A blob written whole to a temp file of the layout, not yet visible under
/// its digest. Dropped unpublished, it leaves nothing behind.
pub struct StagedBlob {
    tmp: PathBuf,
    desc: Descriptor,
    /// Offset and size in the blob of the file it was made from.
    pub body: (u64, u64),
}

impl StagedBlob {
    pub fn descriptor(&self) -> &Descriptor {
        &self.desc
    }

    pub fn path(&self) -> &Path {
        &self.tmp
    }

    /// Renames the blob to its digest, so readers never see a partial one.
    pub fn publish(self) -> Result<Descriptor> {
        // It may have waited for others: to a sweep it is new only now.
        crate::fsutil::touch(&self.tmp);
        let dest = self
            .tmp
            .with_file_name(&self.desc.digest["sha256:".len()..]);
        publish_staged_blob(&self.tmp, &dest, self.desc.size as u64)
            .with_context(|| format!("publish blob {}", self.desc.digest))?;
        Ok(self.desc.clone())
    }
}

impl Drop for StagedBlob {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.tmp);
    }
}

/// Stages the file at `path` as a blob, copied and hashed in one pass of
/// constant memory. `frame` gets the file's size and returns the bytes to put
/// before it and the number of zero bytes to put after it. A file whose size
/// changes meanwhile is an error.
pub fn stage_blob_from_file(
    layout_dir: &Path,
    media_type: &str,
    path: &Path,
    frame: impl FnOnce(u64) -> Result<(Vec<u8>, u64)>,
) -> Result<StagedBlob> {
    let mut source =
        std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = |file: &std::fs::File| {
        file.metadata()
            .map(|m| m.len())
            .with_context(|| format!("stat {}", path.display()))
    };
    let size = len(&source)?;
    let (head, zeros) = frame(size)?;

    let dir = layout_dir.join("blobs").join("sha256");
    std::fs::create_dir_all(&dir)?;
    let mut staged = StagedBlob {
        tmp: dir.join(format!("{}-{}.tmp", std::process::id(), next_counter())),
        desc: Descriptor::default(),
        body: (head.len() as u64, size),
    };
    // Declared after `staged`, so closed before its drop removes the file:
    // Windows refuses to delete an open one.
    let mut out = std::fs::File::create(&staged.tmp)?;
    let mut body = (&mut source).take(size);
    let mut blob = head
        .as_slice()
        .chain(&mut body)
        .chain(std::io::repeat(0).take(zeros));
    let (written, hex) = crate::fsutil::copy_hashing(&mut blob, &mut out)
        .with_context(|| format!("copy {} into the blob store", path.display()))?;
    let unread = body.limit();
    anyhow::ensure!(
        unread == 0 && len(&source)? == size,
        "{} changed size while it was read",
        path.display()
    );
    staged.desc = Descriptor {
        media_type: media_type.to_string(),
        digest: format!("sha256:{hex}"),
        size: written as i64,
        ..Default::default()
    };
    Ok(staged)
}

/// Renames the already-hashed staged file `path` (`hex` is its sha256) into
/// `layout_dir` as a blob. If the blob exists, `path` is left for its owner.
pub fn adopt_hashed_file(
    layout_dir: &Path,
    media_type: &str,
    path: &Path,
    hex: &str,
) -> Result<Descriptor> {
    anyhow::ensure!(is_sha256_hex(hex), "{hex:?} is not a sha256");
    let size = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    let dir = layout_dir.join("blobs").join("sha256");
    std::fs::create_dir_all(&dir)?;
    publish_staged_blob(path, &dir.join(hex), size)
        .with_context(|| format!("publish blob for {}", path.display()))?;
    Ok(Descriptor {
        media_type: media_type.to_string(),
        digest: format!("sha256:{hex}"),
        size: size as i64,
        ..Default::default()
    })
}

/// Whether `layout_dir` holds the full blob `hex` of `size` bytes (and marks it
/// used). `hex` may come from a remote listing, so non-sha256 input is "no".
pub fn touch_stored_blob(layout_dir: &Path, hex: &str, size: i64) -> bool {
    if !is_sha256_hex(hex) {
        return false;
    }
    let dest = layout_dir.join("blobs").join("sha256").join(hex);
    let stored = u64::try_from(size).is_ok_and(|size| is_reusable_blob(&dest, size));
    if stored {
        crate::fsutil::touch(&dest);
    }
    stored
}

// ---------------------------------------------------------------------------
// Manifest-ref bookkeeping — mirrors manifest_ref.go.
// ---------------------------------------------------------------------------

fn manifest_ref_path(layout_dir: &Path, reference: &str) -> PathBuf {
    crate::storage::oci::manifest_ref_path(layout_dir, reference)
}

pub fn read_manifest_ref(layout_dir: &Path, reference: &str) -> Result<Descriptor> {
    for (i, path) in [
        manifest_ref_path(layout_dir, reference),
        crate::storage::oci::legacy_manifest_ref_path(layout_dir, reference),
    ]
    .into_iter()
    .enumerate()
    {
        match std::fs::read(path) {
            Ok(data) => {
                let desc: Descriptor = serde_json::from_slice(&data)?;
                if desc
                    .annotations
                    .as_ref()
                    .and_then(|ann| ann.get(ANNOTATION_REF_NAME))
                    .is_some_and(|name| {
                        crate::storage::default_tag(name) == crate::storage::default_tag(reference)
                    })
                {
                    return Ok(desc);
                }
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::NotFound
                    || (i == 1 && crate::storage::oci::missing_legacy_ref(&err)) =>
            {
                continue
            }
            Err(err) => return Err(err.into()),
        }
    }
    Err(std::io::Error::from(std::io::ErrorKind::NotFound).into())
}

/// Atomically records that `reference` now points at `manifest_desc` —
/// mirrors `writeManifestRef`.
pub fn write_manifest_ref(
    layout_dir: &Path,
    reference: &str,
    mut manifest_desc: Descriptor,
) -> Result<()> {
    let mut ann = manifest_desc.annotations.clone().unwrap_or_default();
    ann.insert(ANNOTATION_REF_NAME.to_string(), reference.to_string());
    manifest_desc.annotations = Some(ann);

    let _lock = crate::storage::oci::lock_refs(layout_dir)?;
    let path = manifest_ref_path(layout_dir, reference);
    let dir = path.parent().context("manifest ref path has no parent")?;
    std::fs::create_dir_all(dir)?;
    let data = serde_json::to_vec_pretty(&manifest_desc)?;

    let tmp = dir.join(format!(
        "{}.{}-{}.tmp",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id(),
        next_counter()
    ));
    std::fs::write(&tmp, &data)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Records `alias` as a second name for whatever `reference` already
/// points at. Needed when staging a pull into a throwaway layout that is
/// then pushed under a *different* reference: `llmman_push` resolves the
/// manifest by an exact ref lookup, so the staged model has to be
/// findable under the destination's own name.
pub fn alias_manifest_ref(layout_dir: &Path, reference: &str, alias: &str) -> Result<()> {
    if alias == reference {
        return Ok(());
    }
    let desc = read_manifest_ref(layout_dir, reference)
        .with_context(|| format!("read staged manifest for {reference}"))?;
    write_manifest_ref(layout_dir, alias, desc)
}

/// Initializes the OCI layout marker files and `manifests-v2/` directory if
/// not already present — mirrors `ensureLayout`. The legacy tree is read-only.
pub fn ensure_layout(layout_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(layout_dir)?;
    std::fs::create_dir_all(layout_dir.join("manifests-v2"))?;
    let marker = layout_dir.join("oci-layout");
    if !marker.exists() {
        std::fs::write(marker, br#"{"imageLayoutVersion":"1.0.0"}"#)?;
    }
    Ok(())
}

fn cached_manifest(
    layout_dir: &Path,
    reference: &str,
) -> Option<(String, crate::storage::oci::Manifest)> {
    let m = read_manifest_ref(layout_dir, reference).ok()?;
    if !blob_exists(layout_dir, &m) {
        return None;
    }
    let data = read_blob(layout_dir, &m.digest).ok()?;
    let manifest: crate::storage::oci::Manifest = serde_json::from_slice(&data).ok()?;
    for layer in &manifest.layers {
        let size = i64::try_from(layer.size).ok()?;
        let desc = Descriptor {
            digest: layer.digest.clone(),
            size,
            ..Default::default()
        };
        if !blob_exists(layout_dir, &desc) {
            return None;
        }
    }
    let name = manifest
        .layers
        .first()
        .and_then(|layer| {
            [ANNOTATION_FILEPATH, ANNOTATION_TITLE]
                .into_iter()
                .find_map(|key| {
                    layer
                        .annotations
                        .as_ref()?
                        .get(key)
                        .filter(|name| !name.is_empty())
                        .and_then(|name| Path::new(name).file_name())
                        .map(|f| f.to_string_lossy().into_owned())
                })
        })
        .unwrap_or_else(|| reference.to_string());
    Some((name, manifest))
}

/// Returns the cached layer's filename if `reference` is already fully
/// cached in `layout_dir` (manifest blob + every layer blob present), or
/// `None` — mirrors `cachedLayerName`.
pub fn cached_layer_name(layout_dir: &Path, reference: &str) -> Option<String> {
    cached_manifest(layout_dir, reference).map(|(name, _)| name)
}

/// Checks whether `reference` is already fully cached in `layout_dir` and,
/// when it is, validates its stored split GGUF set before accepting the
/// cache hit. Prints `"Cached   <label>"` only after validation passes.
pub(crate) fn check_cached(
    layout_dir: &Path,
    reference: &str,
    label: Option<&str>,
) -> Result<bool> {
    let Some((name, manifest)) = cached_manifest(layout_dir, reference) else {
        return Ok(false);
    };
    crate::modelpack::validate_stored_gguf_splits(layout_dir, &manifest)?;
    eprintln!("Cached   {}", label.unwrap_or(&name));
    Ok(true)
}

/// Prints "Cached &lt;label&gt;" and returns true if `reference` is
/// already fully cached — mirrors `reportCached`.
pub fn report_cached(layout_dir: &Path, reference: &str) -> bool {
    match cached_layer_name(layout_dir, reference) {
        Some(name) => {
            eprintln!("Cached   {name}");
            true
        }
        None => false,
    }
}

/// Writes a minimal OCI manifest containing `layers` and records `reference`
/// pointing at it, bypassing `build_cncf_manifest`'s split validation so tests
/// can construct pre-existing invalid cached entries.
#[cfg(test)]
pub(crate) fn write_test_manifest_ref(
    layout_dir: &Path,
    reference: &str,
    layers: Vec<Descriptor>,
) -> Descriptor {
    let cfg = write_blob(layout_dir, MEDIA_TYPE_MODEL_CONFIG, b"{}").unwrap();
    let manifest = Manifest {
        schema_version: 2,
        media_type: MEDIA_TYPE_IMAGE_MANIFEST.to_string(),
        artifact_type: Some(ARTIFACT_TYPE_MODEL_MANIFEST.to_string()),
        config: cfg,
        layers,
        annotations: None,
    };
    let desc = write_blob(
        layout_dir,
        MEDIA_TYPE_IMAGE_MANIFEST,
        &serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    write_manifest_ref(layout_dir, reference, desc.clone()).unwrap();
    desc
}

/// The stored manifest and config blob of `reference` in `layout_dir`.
#[cfg(test)]
pub(crate) fn read_manifest_and_config(
    layout_dir: &Path,
    reference: &str,
) -> (Manifest, serde_json::Value) {
    let desc = read_manifest_ref(layout_dir, reference).unwrap();
    let manifest: Manifest =
        serde_json::from_slice(&read_blob(layout_dir, &desc.digest).unwrap()).unwrap();
    let config: serde_json::Value =
        serde_json::from_slice(&read_blob(layout_dir, &manifest.config.digest).unwrap()).unwrap();
    (manifest, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_manifest_is_visible_to_local_store() {
        let dir = tempfile();
        let reference = "reg.example:5000/ns/model:t";
        let desc = Descriptor {
            media_type: MEDIA_TYPE_IMAGE_MANIFEST.into(),
            digest: "sha256:deadbeef".into(),
            size: 12,
            ..Default::default()
        };
        write_manifest_ref(&dir, reference, desc).unwrap();
        let store = crate::storage::oci::OciStore::open(&dir).unwrap();
        assert_eq!(store.find(reference).unwrap().digest, "sha256:deadbeef");
    }

    #[test]
    fn write_blob_then_read_blob_round_trips() {
        let dir = tempfile();
        let desc = write_blob(&dir, "text/plain", b"hello world").unwrap();
        assert_eq!(desc.size, 11);
        assert!(blob_exists(&dir, &desc));
        assert_eq!(read_blob(&dir, &desc.digest).unwrap(), b"hello world");
    }

    #[test]
    fn rewriting_a_stored_blob_refreshes_its_age() {
        let dir = tempfile();
        let desc = write_blob(&dir, "text/plain", b"manifest").unwrap();
        let path = digest_to_path(&dir, &desc.digest).unwrap();
        crate::fsutil::backdate_mtime(&path);

        write_blob(&dir, "text/plain", b"manifest").unwrap();

        let age = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert!(age.elapsed().unwrap() < std::time::Duration::from_secs(60));
    }

    #[test]
    fn write_blob_from_file_moves_a_file_it_owns_and_copies_one_it_does_not() {
        let dir = tempfile();
        let src = dir.join("weights.safetensors");
        std::fs::write(&src, b"weights").unwrap();

        let copied = write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &src, false).unwrap();
        assert_eq!(copied.size, 7);
        assert!(
            src.exists(),
            "consume=false must leave a user's own file alone"
        );
        assert_eq!(read_blob(&dir, &copied.digest).unwrap(), b"weights");

        // Same content, so the blob already exists and nothing is
        // written — but the caller still owns the staging file.
        let staged = dir.join("staged.part");
        std::fs::write(&staged, b"weights").unwrap();
        let moved = write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &staged, true).unwrap();
        assert_eq!(moved.digest, copied.digest);

        // Distinct content: consume=true really does move it away.
        let staged2 = dir.join("staged2.part");
        std::fs::write(&staged2, b"other weights").unwrap();
        let moved2 =
            write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &staged2, true).unwrap();
        assert!(!staged2.exists(), "consume=true must move, not copy");
        assert_eq!(read_blob(&dir, &moved2.digest).unwrap(), b"other weights");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A directory opens on Unix but fails to read, which is a copy that
    /// dies after the staging file exists.
    #[cfg(unix)]
    #[test]
    fn write_blob_from_file_leaves_no_staging_file_when_the_copy_fails() {
        let dir = tempfile();
        let src = dir.join("not-a-file");
        std::fs::create_dir_all(&src).unwrap();

        write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &src, false).unwrap_err();

        let leftovers: Vec<_> = std::fs::read_dir(dir.join("blobs").join("sha256"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stage_blob_from_file_refuses_a_file_that_changes_size_or_is_gone() {
        let dir = tempfile();
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("shard.bin");
        for changed in [&b"weights and more"[..], b"weig", b""] {
            std::fs::write(&src, b"weights").unwrap();
            // Runs once the size is known and before the file is read.
            let staged = stage_blob_from_file(&dir, "", &src, |size| {
                assert_eq!(size, 7);
                std::fs::write(&src, changed)?;
                Ok((vec![1], 1))
            });
            let err = staged.err().expect("a changed file must be refused");
            assert!(err.to_string().contains("changed size"), "{err:#}");
        }
        std::fs::remove_file(&src).unwrap();
        assert!(stage_blob_from_file(&dir, "", &src, |_| Ok((Vec::new(), 0))).is_err());

        assert_eq!(
            std::fs::read_dir(dir.join("blobs").join("sha256"))
                .unwrap()
                .count(),
            0
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn alias_manifest_ref_makes_a_staged_pull_findable_under_another_name() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let desc = Descriptor {
            media_type: MEDIA_TYPE_IMAGE_MANIFEST.to_string(),
            digest: "sha256:abc".to_string(),
            size: 3,
            ..Default::default()
        };
        write_manifest_ref(&dir, "s3://bucket/model:latest", desc).unwrap();
        alias_manifest_ref(&dir, "s3://bucket/model:latest", "ghcr.io/me/model:v1").unwrap();
        assert_eq!(
            read_manifest_ref(&dir, "ghcr.io/me/model:v1")
                .unwrap()
                .digest,
            "sha256:abc"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_blob_is_idempotent() {
        let dir = tempfile();
        let d1 = write_blob(&dir, "text/plain", b"same content").unwrap();
        let d2 = write_blob(&dir, "text/plain", b"same content").unwrap();
        assert_eq!(d1.digest, d2.digest);
    }

    #[cfg(unix)]
    #[test]
    fn write_blob_replaces_symlink_at_destination_with_regular_file() {
        let dir = tempfile();
        let data = b"cached blob";
        let digest = format!("sha256:{:x}", Sha256::digest(data));
        let dest = digest_to_path(&dir, &digest).unwrap();
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();

        let target = dir.join("external-target");
        std::fs::write(&target, b"other bytes").unwrap();
        assert_eq!(target.metadata().unwrap().len() as usize, data.len());
        crate::fsutil::backdate_mtime(&target);
        std::os::unix::fs::symlink(&target, &dest).unwrap();

        let desc = write_blob(&dir, "text/plain", data).unwrap();
        assert_eq!(desc.digest, digest);
        assert!(std::fs::symlink_metadata(&dest)
            .unwrap()
            .file_type()
            .is_file());
        assert_eq!(read_blob(&dir, &desc.digest).unwrap(), data);
        assert_eq!(std::fs::read(&target).unwrap(), b"other bytes");
        assert!(
            target
                .metadata()
                .unwrap()
                .modified()
                .unwrap()
                .elapsed()
                .unwrap()
                > std::time::Duration::from_secs(60),
            "symlink target must not be touched or reused"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn write_blob_from_file_replaces_symlink_at_destination_with_regular_file() {
        for consume in [false, true] {
            let dir = tempfile();
            let data = b"model shard";
            let digest = format!("sha256:{:x}", Sha256::digest(data));
            let dest = digest_to_path(&dir, &digest).unwrap();
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();

            let target = dir.join("external-target");
            std::fs::write(&target, b"placeholder").unwrap();
            assert_eq!(target.metadata().unwrap().len() as usize, data.len());
            crate::fsutil::backdate_mtime(&target);
            std::os::unix::fs::symlink(&target, &dest).unwrap();

            let src = dir.join("shard.bin");
            std::fs::write(&src, data).unwrap();

            let desc =
                write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &src, consume).unwrap();
            assert_eq!(desc.digest, digest);
            assert!(std::fs::symlink_metadata(&dest)
                .unwrap()
                .file_type()
                .is_file());
            assert_eq!(read_blob(&dir, &desc.digest).unwrap(), data);
            assert_eq!(std::fs::read(&target).unwrap(), b"placeholder");
            assert!(
                target
                    .metadata()
                    .unwrap()
                    .modified()
                    .unwrap()
                    .elapsed()
                    .unwrap()
                    > std::time::Duration::from_secs(60),
                "symlink target must not be touched or reused (consume={consume})"
            );
            assert_eq!(src.exists(), !consume);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn write_blob_from_file_replaces_wrong_sized_regular_file() {
        let dir = tempfile();
        let data = b"complete shard";
        let digest = format!("sha256:{:x}", Sha256::digest(data));
        let dest = digest_to_path(&dir, &digest).unwrap();
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, b"short").unwrap();

        let src = dir.join("shard.bin");
        std::fs::write(&src, data).unwrap();

        let desc = write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &src, false).unwrap();
        assert_eq!(desc.digest, digest);
        assert_eq!(read_blob(&dir, &desc.digest).unwrap(), data);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_blob_and_from_file_fail_cleanly_when_destination_is_a_directory() {
        let dir = tempfile();
        let data = b"directory collision";
        let digest = format!("sha256:{:x}", Sha256::digest(data));
        let dest = digest_to_path(&dir, &digest).unwrap();
        std::fs::create_dir_all(&dest).unwrap();

        assert!(write_blob(&dir, "text/plain", data).is_err());

        let src = dir.join("input.bin");
        std::fs::write(&src, data).unwrap();
        assert!(write_blob_from_file(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &src, false).is_err());

        let leftovers: Vec<_> = std::fs::read_dir(dest.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .filter(|n| n.to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn manifest_ref_round_trips_and_records_ref_name_annotation() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let desc = Descriptor {
            media_type: MEDIA_TYPE_IMAGE_MANIFEST.to_string(),
            digest: "sha256:abc".to_string(),
            size: 3,
            ..Default::default()
        };
        write_manifest_ref(&dir, "owner/repo:tag", desc).unwrap();
        let got = read_manifest_ref(&dir, "owner/repo:tag").unwrap();
        assert_eq!(got.annotation(ANNOTATION_REF_NAME), Some("owner/repo:tag"));
    }

    #[test]
    fn legacy_ancestor_file_does_not_block_staged_ref() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let reference = "reg.example/ns/model/sub:t";
        let ancestor =
            crate::storage::oci::legacy_manifest_ref_path(&dir, "reg.example/ns/model:sub");
        std::fs::create_dir_all(ancestor.parent().unwrap()).unwrap();
        std::fs::write(&ancestor, b"another pointer").unwrap();
        assert!(read_manifest_ref(&dir, reference).is_err());

        let desc = Descriptor {
            digest: "sha256:abc".into(),
            ..Default::default()
        };
        write_manifest_ref(&dir, reference, desc).unwrap();
        assert_eq!(
            read_manifest_ref(&dir, reference).unwrap().digest,
            "sha256:abc"
        );
        assert_eq!(std::fs::read(&ancestor).unwrap(), b"another pointer");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn long_opaque_key_ignores_unrepresentable_legacy_pointer() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let reference = format!("s3://bucket/{}", "a".repeat(256));
        let legacy = crate::storage::oci::legacy_manifest_ref_path(&dir, &reference);
        std::fs::create_dir_all(legacy.parent().unwrap().parent().unwrap()).unwrap();
        assert!(read_manifest_ref(&dir, &reference).is_err());
        write_manifest_ref(
            &dir,
            &reference,
            Descriptor {
                digest: "sha256:abc".into(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_manifest_ref(&dir, &reference).unwrap().digest,
            "sha256:abc"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cached_layer_name_is_none_when_nothing_cached() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        assert!(cached_layer_name(&dir, "owner/repo:tag").is_none());
    }

    #[test]
    fn cached_layer_name_returns_filename_once_fully_cached() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let layer = write_blob(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, b"weights").unwrap();
        let mut layer = layer;
        layer.annotations = Some(BTreeMap::from([(
            ANNOTATION_FILEPATH.to_string(),
            "model.gguf".to_string(),
        )]));
        let manifest_desc = build_cncf_manifest(
            &dir,
            &ModelMeta {
                format: "gguf".to_string(),
                ..Default::default()
            },
            "owner/repo",
            "model.gguf",
            "",
            vec![layer],
        )
        .unwrap();
        write_manifest_ref(&dir, "owner/repo:tag", manifest_desc).unwrap();
        assert_eq!(
            cached_layer_name(&dir, "owner/repo:tag").as_deref(),
            Some("model.gguf")
        );
    }

    #[test]
    fn check_cached_validates_split_gguf_and_keeps_missing_blobs_uncached() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        assert!(!check_cached(&dir, "owner/repo:missing", None).unwrap());

        let layer = |name: &str, bytes: &[u8]| {
            let mut l = write_blob(&dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, bytes).unwrap();
            l.annotations = Some(BTreeMap::from([(
                ANNOTATION_FILEPATH.to_string(),
                name.to_string(),
            )]));
            l
        };

        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let s1 = crate::gguf::test_split_gguf_bytes(1, 2);

        // Valid cached split set passes.
        write_test_manifest_ref(
            &dir,
            "owner/repo:good-split",
            vec![
                layer("m-00001-of-00002.gguf", &s0),
                layer("m-00002-of-00002.gguf", &s1),
            ],
        );
        assert!(check_cached(&dir, "owner/repo:good-split", None).unwrap());

        // Pre-existing incomplete cached split fails validation.
        write_test_manifest_ref(
            &dir,
            "owner/repo:bad-split",
            vec![layer("m-00001-of-00002.gguf", &s0)],
        );
        let err = check_cached(&dir, "owner/repo:bad-split", None).unwrap_err();
        assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");

        // A ref whose layer blob is missing on disk is treated as uncached (`Ok(false)`).
        let mut missing_layer = Descriptor {
            media_type: MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
            digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000"
                .to_string(),
            size: 16,
            ..Default::default()
        };
        missing_layer.annotations = Some(BTreeMap::from([(
            ANNOTATION_FILEPATH.to_string(),
            "m-00001-of-00002.gguf".to_string(),
        )]));
        write_test_manifest_ref(&dir, "owner/repo:missing-blob", vec![missing_layer]);
        assert!(!check_cached(&dir, "owner/repo:missing-blob", None).unwrap());

        std::fs::remove_dir_all(dir).ok();
    }

    fn manifest_and_config(dir: &Path, commit: &str) -> (Manifest, serde_json::Value) {
        let layer = write_blob(dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, b"weights").unwrap();
        let desc = build_cncf_manifest(
            dir,
            &ModelMeta {
                format: "gguf".to_string(),
                ..Default::default()
            },
            "owner/repo",
            "model.gguf",
            commit,
            vec![layer],
        )
        .unwrap();
        write_manifest_ref(dir, "owner/repo:tag", desc).unwrap();
        read_manifest_and_config(dir, "owner/repo:tag")
    }

    #[test]
    fn build_cncf_manifest_records_the_commit_in_config_and_annotation() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let commit = "7ae557604adf67be50417f59c2c2f167def9a775";

        let (manifest, config) = manifest_and_config(&dir, commit);
        assert_eq!(config["descriptor"]["revision"], commit);
        assert_eq!(
            manifest.annotations.as_ref().unwrap()[ANNOTATION_REVISION],
            commit
        );

        let (manifest, config) = manifest_and_config(&dir, "");
        assert!(config["descriptor"].get("revision").is_none());
        assert!(!manifest
            .annotations
            .as_ref()
            .unwrap()
            .contains_key(ANNOTATION_REVISION));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Digests earlier versions stored: a pull or build of the same input
    /// must find the same model.
    #[test]
    fn the_same_input_keeps_its_stored_digest() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let commit = "7ae557604adf67be50417f59c2c2f167def9a775";
        let digests = || {
            let (manifest, _) = read_manifest_and_config(&dir, "owner/repo:tag");
            let stored = read_manifest_ref(&dir, "owner/repo:tag").unwrap();
            [manifest.config.digest, stored.digest]
        };
        manifest_and_config(&dir, commit);
        let pulled = digests();

        let path = dir.join("LICENSE");
        std::fs::write(&path, "terms").unwrap();
        let license = [LicenseFile::read(&path).unwrap()];
        add_license_files(&dir, "owner/repo:tag", &license).unwrap();
        let licensed = digests();
        assert_eq!(
            [pulled, licensed.clone()],
            [
                [
                    "sha256:453b76090f3e124681d7a3cd5b2cb06087bddc9a948d13e91978bc9cf6b0c1e4",
                    "sha256:c526d7350b5b7cb8693cbbf6607ba2d95e2f4c85f7f93fc2a42bc68d3593ed80"
                ],
                [
                    "sha256:16ee7f8906c7981ea7b757bdf04dfb87ac32ff0737dd6a3d491dcfb2a1d64a0a",
                    "sha256:ec7aa89788b75feac58d37c9bee70ac5078371987d278c1b5da8144b0e4e3f41"
                ],
            ]
        );

        let store = crate::storage::oci::OciStore::open(&dir).unwrap();
        assert_eq!(store.find("owner/repo:tag").unwrap().digest, licensed[1]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn add_license_files_replaces_a_file_of_the_same_name() {
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        manifest_and_config(&dir, "");
        let license = |name: &str, text: &str| {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            LicenseFile::read(&path).unwrap()
        };
        let add = |licenses: &[LicenseFile]| {
            add_license_files(&dir, "owner/repo:tag", licenses).unwrap();
            read_manifest_ref(&dir, "owner/repo:tag").unwrap().digest
        };

        let plain = add(&[]);
        let first = add(&[license("LICENSE", "old")]);
        assert_ne!(first, plain);
        assert_eq!(add(&[license("LICENSE", "old")]), first);
        assert_ne!(
            add(&[license("license", "new"), license("NOTICE", "n")]),
            first
        );

        let (manifest, config) = read_manifest_and_config(&dir, "owner/repo:tag");
        let digests: Vec<&str> = manifest.layers.iter().map(|l| l.digest.as_str()).collect();
        assert_eq!(config["modelfs"]["diffIds"], serde_json::json!(digests));
        let added = &manifest.layers[1..];
        let paths: Vec<_> = added
            .iter()
            .map(|l| l.annotation(ANNOTATION_FILEPATH).unwrap())
            .collect();
        assert_eq!(paths, ["license", "NOTICE"]);
        assert_eq!(read_blob(&dir, &added[0].digest).unwrap(), b"new");
        assert_eq!(added[0].media_type, MEDIA_TYPE_MODEL_DOC_RAW);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn license_files_need_a_license_name_and_text() {
        let dir = tempfile();
        let write = |name: &str, text: &str| {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            path
        };
        std::fs::create_dir(dir.join("other")).unwrap();
        let paths = [write("LICENSE", "terms"), write("USE_POLICY.md", "policy")];
        assert_eq!(LicenseFile::read_all(&paths).unwrap().len(), 2);

        let refused = |paths: &[PathBuf]| LicenseFile::read_all(paths).err().unwrap().to_string();
        assert!(refused(&[write("terms.md", "t")]).contains("must be LICENSE"));
        assert!(refused(&[write("NOTICE", "")]).contains("is empty"));
        assert!(refused(&[dir.join("LICENCE")]).contains("read "));
        let twice = [paths[0].clone(), write("other/license", "t")];
        assert!(refused(&twice).contains("two licence files"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_cncf_manifest_records_projector_role_without_overwriting_existing_roles() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        ensure_layout(dir).unwrap();

        let proj_path = crate::gguf::write_test_gguf_with_bools(
            &[],
            &[("general.architecture", "clip")],
            &[("clip.has_vision_encoder", true)],
        );
        let proj_bytes = std::fs::read(&proj_path).unwrap();
        std::fs::remove_file(&proj_path).ok();
        let model_path = crate::gguf::write_test_gguf_with(&[]);
        let model_bytes = std::fs::read(&model_path).unwrap();
        std::fs::remove_file(&model_path).ok();

        let mut projector = write_blob(dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &proj_bytes).unwrap();
        projector.annotations = Some(BTreeMap::from([(
            ANNOTATION_FILEPATH.to_string(),
            "a-vision.gguf".to_string(),
        )]));
        let mut sidecar = projector.clone();
        sidecar
            .annotations
            .as_mut()
            .unwrap()
            .insert(ANNOTATION_ROLE.to_string(), "vision_encoder".to_string());
        let mut weights = write_blob(dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, &model_bytes).unwrap();
        weights.annotations = Some(BTreeMap::from([(
            ANNOTATION_FILEPATH.to_string(),
            "z-model.gguf".to_string(),
        )]));

        let desc = build_cncf_manifest(
            dir,
            &ModelMeta {
                format: "gguf".to_string(),
                ..Default::default()
            },
            "owner/repo",
            "",
            "",
            vec![projector, sidecar, weights],
        )
        .unwrap();
        let manifest: Manifest =
            serde_json::from_slice(&read_blob(dir, &desc.digest).unwrap()).unwrap();
        assert_eq!(
            manifest.layers[0].annotation(ANNOTATION_ROLE),
            Some(ROLE_PROJECTOR)
        );
        assert_eq!(
            manifest.layers[1].annotation(ANNOTATION_ROLE),
            Some("vision_encoder")
        );
        assert_eq!(manifest.layers[2].annotation(ANNOTATION_ROLE), None);
    }

    #[test]
    fn build_cncf_manifest_validates_split_gguf_shards() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        ensure_layout(dir).unwrap();

        let layer = |name: &str, bytes: &[u8]| {
            let mut d = write_blob(dir, MEDIA_TYPE_MODEL_WEIGHT_RAW, bytes).unwrap();
            d.annotations = Some(BTreeMap::from([(
                ANNOTATION_FILEPATH.to_string(),
                name.to_string(),
            )]));
            d
        };

        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let s1 = crate::gguf::test_split_gguf_bytes(1, 2);
        let s_over_cap =
            crate::gguf::test_split_gguf_bytes(0, crate::modelpack::MAX_SPLIT_SHARDS as u32 + 1);
        let imatrix = crate::gguf::test_gguf_bytes_with(&[("imatrix.chunk_count", 4)]);
        let proj = crate::gguf::test_projector_gguf_bytes();
        let meta = ModelMeta {
            format: "gguf".to_string(),
            ..Default::default()
        };

        // Valid 2-shard split + header-detected projector + imatrix succeeds.
        let desc = build_cncf_manifest(
            dir,
            &meta,
            "owner/repo",
            "",
            "",
            vec![
                layer("a-vision.gguf", &proj),
                layer("imatrix.gguf", &imatrix),
                layer("m-00002-of-00002.gguf", &s1),
                layer("m-00001-of-00002.gguf", &s0),
            ],
        )
        .unwrap();
        let manifest: Manifest =
            serde_json::from_slice(&read_blob(dir, &desc.digest).unwrap()).unwrap();
        assert_eq!(
            manifest.layers[0].annotation(ANNOTATION_ROLE),
            Some(ROLE_PROJECTOR)
        );

        // Incomplete split, over-cap split.count, filename mismatch, and corrupt shard all fail.
        for (layers, expected) in [
            (vec![layer("only-part.gguf", &s0)], "declares 2 shards"),
            (
                vec![layer("six-digit.gguf", &s_over_cap)],
                "exceeding maximum 99999",
            ),
            (
                vec![
                    layer("m-00002-of-00002.gguf", &s0),
                    layer("m-00001-of-00002.gguf", &s1),
                ],
                "m-00002-of-00002.gguf",
            ),
            (
                vec![
                    layer("m-00001-of-00002.gguf", &s0),
                    layer("bad-part2.gguf", b"GGUF truncated"),
                ],
                "bad-part2.gguf",
            ),
            (
                vec![layer("m-00001-of-00002.gguf", b"GGUF truncated")],
                "m-00001-of-00002.gguf",
            ),
        ] {
            let err = build_cncf_manifest(dir, &meta, "owner/repo", "", "", layers).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected), "expected {expected:?} in {msg:?}");
        }

        // Unreadable file without a split suffix preserves compatibility, and a
        // streaming transfer layout (no local weight blobs on disk) still builds.
        build_cncf_manifest(
            dir,
            &meta,
            "owner/repo",
            "plain.gguf",
            "",
            vec![layer("plain.gguf", b"not really a gguf")],
        )
        .unwrap();

        let empty_dir = tempfile::tempdir().unwrap();
        ensure_layout(empty_dir.path()).unwrap();
        let remote_layer = |name: &str, hex: &str| Descriptor {
            media_type: MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
            digest: format!("sha256:{hex}"),
            size: 16,
            annotations: Some(BTreeMap::from([(
                ANNOTATION_FILEPATH.to_string(),
                name.to_string(),
            )])),
            ..Default::default()
        };
        build_cncf_manifest(
            empty_dir.path(),
            &meta,
            "owner/repo",
            "",
            "",
            vec![
                remote_layer("m-00001-of-00002.gguf", &"a".repeat(64)),
                remote_layer("m-00002-of-00002.gguf", &"b".repeat(64)),
            ],
        )
        .unwrap();
    }

    #[test]
    fn a_hashed_file_is_renamed_into_place_under_its_hash() {
        use sha2::{Digest, Sha256};
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let staged = dir.join("staged.bin");
        std::fs::write(&staged, b"weights").unwrap();
        let hex = hex::encode(Sha256::digest(b"weights"));

        let desc = adopt_hashed_file(&dir, "application/octet-stream", &staged, &hex).unwrap();
        assert_eq!(desc.digest, format!("sha256:{hex}"));
        assert_eq!(desc.size, 7);
        assert_eq!(
            std::fs::read(dir.join("blobs/sha256").join(&hex)).unwrap(),
            b"weights"
        );
        assert!(!staged.exists());

        let again = dir.join("again.bin");
        std::fs::write(&again, b"weights").unwrap();
        let desc = adopt_hashed_file(&dir, "application/octet-stream", &again, &hex).unwrap();
        assert_eq!(desc.digest, format!("sha256:{hex}"));
        assert!(again.exists());

        for bad in ["", "ABC", &"G".repeat(64), &hex.to_uppercase()] {
            let f = dir.join("refused.bin");
            std::fs::write(&f, b"x").unwrap();
            assert!(
                adopt_hashed_file(&dir, "application/octet-stream", &f, bad).is_err(),
                "{bad:?}"
            );
            assert!(f.exists());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_staged_blob_is_moved_unless_the_destination_already_holds_it() {
        let dir = tempfile();
        let (staged, dest) = (dir.join("a.part"), dir.join("dest"));
        std::fs::write(&staged, b"content").unwrap();
        assert!(publish_staged_blob(&staged, &dest, 7).unwrap());
        assert!(!staged.exists());

        std::fs::write(&staged, b"content").unwrap();
        crate::fsutil::backdate_mtime(&dest);
        assert!(!publish_staged_blob(&staged, &dest, 7).unwrap());
        let age = std::fs::metadata(&dest).unwrap().modified().unwrap();
        assert!(age.elapsed().unwrap() < std::time::Duration::from_secs(60));
        assert!(staged.exists(), "the owner removes what was not moved");

        std::fs::write(&dest, b"short").unwrap();
        assert!(publish_staged_blob(&staged, &dest, 7).unwrap());
        assert_eq!(std::fs::read(&dest).unwrap(), b"content");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn a_hashed_file_replaces_a_symlink_or_wrong_sized_entry_at_the_destination() {
        use sha2::{Digest, Sha256};
        let dir = tempfile();
        ensure_layout(&dir).unwrap();
        let hex = hex::encode(Sha256::digest(b"weights"));
        let dest = dir.join("blobs/sha256").join(&hex);
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();

        let elsewhere = dir.join("elsewhere.bin");
        std::fs::write(&elsewhere, b"weights").unwrap();
        std::os::unix::fs::symlink(&elsewhere, &dest).unwrap();
        assert!(!touch_stored_blob(&dir, &hex, 7));
        let staged = dir.join("staged.bin");
        std::fs::write(&staged, b"weights").unwrap();
        adopt_hashed_file(&dir, "application/octet-stream", &staged, &hex).unwrap();
        assert!(std::fs::symlink_metadata(&dest)
            .unwrap()
            .file_type()
            .is_file());
        assert_eq!(std::fs::read(&dest).unwrap(), b"weights");
        assert!(touch_stored_blob(&dir, &hex, 7));

        std::fs::write(&dest, b"short").unwrap();
        assert!(!touch_stored_blob(&dir, &hex, 7));
        let staged = dir.join("staged2.bin");
        std::fs::write(&staged, b"weights").unwrap();
        adopt_hashed_file(&dir, "application/octet-stream", &staged, &hex).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"weights");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn tempfile() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "llmman-oci-test-{}-{}",
            std::process::id(),
            rand_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn rand_suffix() -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
    }
}
