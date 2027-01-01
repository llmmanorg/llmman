//! Local OCI Image Layout store.
//!
//! Implements a subset of the OCI Image Layout spec
//! (<https://github.com/opencontainers/image-spec/blob/main/image-layout.md>)
//! sufficient for llmman's local operations: build, list, rm, tag, inspect-local.
//!
//! Layout on disk:
//! ```text
//! <store-root>/
//!   oci-layout             {"imageLayoutVersion":"1.0.0"}
//!   manifests-v2/<host>/<repo>/<tag>.json
//!                          one small JSON OCI descriptor per reference,
//!                          pointing at the manifest blob under blobs/.
//!   manifests/<...>/<tag>  legacy per-reference paths, read as a fallback.
//!   blobs/
//!     sha256/
//!       <hex>              one file per blob — config, layers, and each
//!                          manifest's own raw JSON bytes
//! ```

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::{Digest as Sha2Digest, Sha256};

/// Per-process counter used only to make `OciStore::write_ref`'s temp
/// file name unique across concurrent writers — see there.
static WRITE_REF_COUNTER: AtomicU64 = AtomicU64::new(0);

const MANIFESTS_V2_DIR: &str = "manifests-v2";
const REF_LOCK_FILE: &str = ".ref.lock";

/// Exclusive advisory lock on `<root>/.ref.lock`, coordinating concurrent
/// manifest reference writes and removals across threads and processes. The
/// lock file is never unlinked, preventing inode races.
pub(crate) fn lock_refs(root: &Path) -> anyhow::Result<fs::File> {
    fs::create_dir_all(root).with_context(|| format!("create {}", root.display()))?;
    let path = root.join(REF_LOCK_FILE);
    let file = crate::managed::open_lock_file(&path)
        .with_context(|| format!("open {}", path.display()))?;
    file.lock()
        .with_context(|| format!("lock {}", path.display()))?;
    Ok(file)
}

// ---------------------------------------------------------------------------
// Minimal OCI spec types (no external crate needed)
// ---------------------------------------------------------------------------

fn serialize_sorted_annotations<S>(
    annotations: &Option<std::collections::HashMap<String, String>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match annotations {
        Some(map) => {
            let sorted: std::collections::BTreeMap<_, _> = map.iter().collect();
            sorted.serialize(serializer)
        }
        None => serializer.serialize_none(),
    }
}

/// The bytes a manifest or config held as a [`serde_json::Value`] is stored
/// as: members sorted, so that one document has one digest.
pub(crate) fn sorted_json(mut doc: serde_json::Value) -> serde_json::Result<Vec<u8>> {
    doc.sort_all_objects();
    serde_json::to_vec(&doc)
}

pub const MEDIA_TYPE_OCI_INDEX: &str = "application/vnd.oci.image.index.v1+json";
pub const MEDIA_TYPE_DOCKER_MANIFEST_LIST: &str =
    "application/vnd.docker.distribution.manifest.list.v2+json";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Descriptor {
    pub media_type: String,
    pub digest: String,
    pub size: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_sorted_annotations"
    )]
    pub annotations: Option<std::collections::HashMap<String, String>>,
}

impl TryFrom<crate::hf::oci::Descriptor> for Descriptor {
    type Error = anyhow::Error;

    /// Without annotations: a blob just written has none.
    fn try_from(desc: crate::hf::oci::Descriptor) -> anyhow::Result<Self> {
        Ok(Descriptor {
            media_type: desc.media_type,
            digest: desc.digest,
            size: u64::try_from(desc.size).context("blob size is negative")?,
            annotations: None,
        })
    }
}

impl Descriptor {
    /// True when this descriptor refers to an OCI image index or Docker
    /// manifest list (multi-manifest wrapper without `config`/`layers`).
    pub fn is_manifest_index(&self) -> bool {
        let mt = self.media_type.split(';').next().unwrap_or("").trim();
        mt.eq_ignore_ascii_case(MEDIA_TYPE_OCI_INDEX)
            || mt.eq_ignore_ascii_case(MEDIA_TYPE_DOCKER_MANIFEST_LIST)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub media_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_type: Option<String>,
    pub config: Descriptor,
    pub layers: Vec<Descriptor>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_sorted_annotations"
    )]
    pub annotations: Option<std::collections::HashMap<String, String>>,
}

/// `application/vnd.cncf.model.config.v1+json` — the CNCF Model Format Spec
/// (<https://github.com/modelpack/model-spec>) config document. The
/// deserializing counterpart of what `crate::hf::oci::build_cncf_manifest`
/// writes for HuggingFace/cloud-source pulls; this is the equivalent for
/// `llmman build`'s local-directory packaging path.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CncfConfigDescriptor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CncfConfigConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CncfModelFs {
    #[serde(rename = "type")]
    pub fs_type: String,
    pub diff_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CncfModelConfig {
    pub descriptor: CncfConfigDescriptor,
    pub config: CncfConfigConfig,
    pub modelfs: CncfModelFs,
}

/// `find`'s "no such reference" error, distinct from a broken store so
/// callers (e.g. `/api/show`) can answer 404 for one and 500 for the other.
#[derive(Debug)]
pub struct NotFound(pub String);

impl std::fmt::Display for NotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "image not found: {}", self.0)
    }
}

impl std::error::Error for NotFound {}

/// A pull the source answered with "no such model" (a registry's 404, a
/// Hugging Face repository that is not there), as opposed to one that failed
/// on the network, on credentials or part way through. The daemon answers it
/// with a 404 instead of a 500.
///
/// Transparent: it displays as the error it wraps and exposes that error's
/// source, so messages are unchanged. It takes the place of the wrapped
/// error's own chain entry, so wrap an error whose head is a message or a
/// context, not a typed error a caller downcasts to.
#[derive(Debug)]
pub struct SourceNotFound {
    cause: anyhow::Error,
}

impl std::fmt::Display for SourceNotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.cause, f)
    }
}

impl std::error::Error for SourceNotFound {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause.source()
    }
}

/// `cause`, marked as the source's "no such model".
pub fn source_not_found(cause: anyhow::Error) -> anyhow::Error {
    anyhow::Error::new(SourceNotFound { cause })
}

/// Whether `err`, or anything it wraps, is a [`SourceNotFound`].
pub fn is_source_not_found(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<SourceNotFound>())
}

/// Summary of a locally stored image shown by `list`.
#[derive(Debug)]
pub struct ImageSummary {
    pub reference: String,
    pub digest: String,
    #[allow(dead_code)]
    pub media_type: String,
    pub size: u64,
    pub modified_at: Option<std::time::SystemTime>,
}

impl ImageSummary {
    /// `modified_at` in seconds since the Unix epoch.
    pub fn modified_secs(&self) -> Option<u64> {
        let since = self.modified_at?.duration_since(std::time::UNIX_EPOCH);
        since.ok().map(|d| d.as_secs())
    }
}

// ---------------------------------------------------------------------------
// OciStore
// ---------------------------------------------------------------------------

pub struct OciStore {
    root: PathBuf,
}

impl OciStore {
    /// Open (or create) an OCI layout store at `root`.
    pub fn open(root: impl AsRef<Path>) -> anyhow::Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        fs::create_dir_all(root.join("blobs").join("sha256"))?;
        fs::create_dir_all(root.join(MANIFESTS_V2_DIR))?;

        // Write oci-layout marker if absent
        let marker = root.join("oci-layout");
        if !marker.exists() {
            fs::write(&marker, r#"{"imageLayoutVersion":"1.0.0"}"#)?;
        }

        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    // ------------------------------------------------------------------
    // Per-model manifest references
    // ------------------------------------------------------------------
    //
    // Each tagged/pulled/built model gets its own small JSON file (an OCI
    // `Descriptor`) recording which manifest blob it points to — see the
    // module doc comment. `ref_path` derives the file's path directly
    // from the reference, so the common lookup is an O(1) read, no index
    // to scan. `find`/`remove` fall back to a `list_refs` scan through
    // `matching_index` only for a reference spelled differently than it
    // was stored (see `ref_matches_precise`).

    /// The collision-resistant path for a reference's manifest pointer.
    fn ref_path(&self, reference: &str) -> PathBuf {
        manifest_ref_path(&self.root, reference)
    }

    fn legacy_ref_path(&self, reference: &str) -> PathBuf {
        legacy_manifest_ref_path(&self.root, reference)
    }

    fn read_ref_at(&self, path: &Path, reference: &str) -> anyhow::Result<Descriptor> {
        let data = fs::read(path).with_context(|| format!("read manifest ref {reference}"))?;
        serde_json::from_slice(&data).context("parse manifest ref")
    }

    fn read_ref_if_present(
        &self,
        path: &Path,
        reference: &str,
    ) -> anyhow::Result<Option<Descriptor>> {
        match self.read_ref_at(path, reference) {
            Ok(desc) => Ok(Some(desc)),
            Err(err)
                if err.chain().any(|cause| {
                    cause
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
                }) =>
            {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    fn read_legacy_ref(&self, reference: &str) -> anyhow::Result<Option<Descriptor>> {
        let path = self.legacy_ref_path(reference);
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.is_file() => return Ok(None),
            Ok(_) => {}
            Err(err) if missing_legacy_ref(&err) => return Ok(None),
            Err(err) => {
                return Err(err).with_context(|| format!("inspect manifest ref {reference}"))
            }
        }
        match self.read_ref_if_present(&path, reference) {
            Err(err) if err.chain().any(|cause| cause.is::<serde_json::Error>()) => Ok(None),
            result => result,
        }
    }

    fn write_ref(&self, reference: &str, desc: &Descriptor) -> anyhow::Result<()> {
        let _lock = lock_refs(&self.root)?;
        self.write_ref_locked(reference, desc)
    }

    /// [`OciStore::write_ref`] for a caller that already holds the ref lock.
    fn write_ref_locked(&self, reference: &str, desc: &Descriptor) -> anyhow::Result<()> {
        let path = self.ref_path(reference);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        // A uniquely-named temp file (pid + a per-process counter), not
        // a fixed one: two concurrent writers of the same reference must
        // not truncate/interleave each other's write. Appended as a
        // suffix, not via `with_extension` (which would eat whatever
        // follows the last '.' in a dotted tag, e.g. ".../0.8b" becoming
        // ".../0.tmp").
        let n = WRITE_REF_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp = path.clone().into_os_string();
        tmp.push(format!(".{}.{n}.tmp", std::process::id()));
        let tmp = PathBuf::from(tmp);
        if let Err(e) = fs::write(&tmp, serde_json::to_string_pretty(desc)?) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }

    fn remove_ref(&self, reference: &str) -> anyhow::Result<bool> {
        let _lock = lock_refs(&self.root)?;
        self.remove_ref_locked(reference, None)
    }

    /// Removes `reference`'s pointers under the held ref lock. With
    /// `expected_digest`, a pointer that names another digest is left alone.
    fn remove_ref_locked(
        &self,
        reference: &str,
        expected_digest: Option<&str>,
    ) -> anyhow::Result<bool> {
        let held = |desc: &Descriptor| {
            expected_digest.is_none_or(|digest| desc.digest.eq_ignore_ascii_case(digest))
        };
        let path = self.ref_path(reference);
        let legacy = self.legacy_ref_path(reference);
        // Explicit removal is the only operation allowed to delete an old
        // pointer; normal writes leave the legacy tree untouched. Otherwise
        // an old pointer would resurrect a model immediately after `rm`.
        // Read both candidates before deleting either one, so a filesystem
        // error on the legacy path cannot leave a partially removed ref.
        let remove_new = match self.read_ref_if_present(&path, reference) {
            Ok(Some(desc)) => match stored_ref_name(&desc) {
                Some(stored) if same_ref_name(stored, reference) => {
                    if !held(&desc) {
                        // Another write already repointed this reference
                        // (e.g. a concurrent `/api/copy` or `tag`): leave it.
                        return Ok(false);
                    }
                    true
                }
                _ => false,
            },
            Ok(None) => false,
            // The current path names exactly one reference, so an
            // unparsable pointer there is its own: let `rm` clear it.
            // A digest check has nothing to compare it with.
            Err(err)
                if expected_digest.is_none()
                    && err.chain().any(|cause| cause.is::<serde_json::Error>()) =>
            {
                true
            }
            Err(err) => return Err(err),
        };
        let remove_legacy = self
            .read_legacy_ref(reference)?
            .as_ref()
            .is_some_and(|desc| {
                stored_ref_name(desc).is_some_and(|stored| same_ref_name(stored, reference))
                    && held(desc)
            });
        for candidate in [
            remove_new.then_some(&path),
            remove_legacy.then_some(&legacy),
        ]
        .into_iter()
        .flatten()
        {
            match fs::remove_file(candidate) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(e).with_context(|| format!("remove manifest ref {reference}"));
                }
            }
        }
        Ok(remove_new || remove_legacy)
    }

    /// Every stored manifest descriptor, read from current and legacy paths — each
    /// still carries its own reference name in its
    /// `org.opencontainers.image.ref.name` annotation. A single
    /// unreadable or unparsable entry is skipped rather than failing the
    /// whole walk.
    pub(crate) fn list_refs(&self) -> Vec<Descriptor> {
        let mut out = Vec::new();
        collect_refs(&self.root.join(MANIFESTS_V2_DIR), &mut out);
        collect_refs(&self.root.join("manifests"), &mut out);
        dedup_refs(&mut out);
        out
    }

    /// The stored reference names alone. Unlike [`list`](Self::list) this reads
    /// no manifest blob; an entry without a name is left out.
    pub fn ref_names(&self) -> Vec<String> {
        self.list_refs()
            .iter()
            .filter_map(|desc| stored_ref_name(desc).map(str::to_owned))
            .collect()
    }

    /// Like [`list_refs`], but aborts on the first unreadable subtree or
    /// unparsable pointer file instead of silently skipping it. Required by
    /// the destructive GC path ([`crate::storage::gc::referenced_digests`]):
    /// a reference dropped by the lossy `list_refs` would make that model's
    /// blobs look unreferenced and get swept, so GC must instead refuse to
    /// run at all when it can't enumerate every surviving reference. A
    /// missing pointer directory (a fresh store) is an empty list.
    pub(crate) fn list_refs_strict(&self) -> anyhow::Result<Vec<Descriptor>> {
        let mut out = Vec::new();
        collect_refs_strict(&self.root.join(MANIFESTS_V2_DIR), &mut out)?;
        collect_refs_strict(&self.root.join("manifests"), &mut out)?;
        Ok(out)
    }

    /// When the tag pointer behind a listed `desc` was last written: the newest
    /// of its current and legacy files. None if unnamed or unreadable.
    pub(crate) fn ref_mtime(&self, desc: &Descriptor) -> Option<std::time::SystemTime> {
        let name = stored_ref_name(desc)?;
        [self.ref_path(name), self.legacy_ref_path(name)]
            .iter()
            .filter_map(|p| fs::metadata(p).ok()?.modified().ok())
            .max()
    }

    // ------------------------------------------------------------------
    // Blobs
    // ------------------------------------------------------------------

    pub(crate) fn blob_path(&self, digest: &str) -> anyhow::Result<PathBuf> {
        let (algo, hex) = split_digest(digest)?;
        Ok(self.root.join("blobs").join(algo).join(hex))
    }

    /// Write `data` as a blob. Returns its `Descriptor`.
    ///
    /// Delegates to [`crate::hf::oci::write_blob`] so store writes share the
    /// same regular-file reuse check and unique temp-file atomic rename.
    pub fn write_blob(&self, media_type: &str, data: &[u8]) -> anyhow::Result<Descriptor> {
        crate::hf::oci::write_blob(&self.root, media_type, data)?.try_into()
    }

    /// Write a large file as a blob, streaming to avoid buffering the whole file.
    ///
    /// Delegates to the layout-level writer the pull path uses: the file
    /// is copied and hashed in one pass into a uniquely named temp file,
    /// then renamed into place, and a blob that already exists has its
    /// age refreshed so a concurrent sweep's grace window covers it.
    pub fn write_blob_file(
        &self,
        media_type: &str,
        path: impl AsRef<Path>,
    ) -> anyhow::Result<Descriptor> {
        crate::hf::oci::write_blob_from_file(&self.root, media_type, path.as_ref(), false)?
            .try_into()
    }

    /// Read a blob's raw bytes, refusing non-regular entries without blocking.
    pub fn read_blob(&self, digest: &str) -> anyhow::Result<Vec<u8>> {
        let path = self.blob_path(digest)?;
        crate::verify::read_regular_blob(&path).with_context(|| format!("read blob {}", digest))
    }

    // ------------------------------------------------------------------
    // Manifest helpers
    // ------------------------------------------------------------------

    pub fn write_manifest(&self, manifest: &Manifest) -> anyhow::Result<Descriptor> {
        let data = serde_json::to_vec(manifest)?;
        self.write_blob("application/vnd.oci.image.manifest.v1+json", &data)
    }

    pub fn read_manifest(&self, digest: &str) -> anyhow::Result<Manifest> {
        let data = self.read_blob(digest)?;
        serde_json::from_slice(&data).context("parse manifest")
    }

    // ------------------------------------------------------------------
    // Tag operations
    // ------------------------------------------------------------------

    /// Records that `reference` now points at `desc`, replacing any prior
    /// entry stored under that exact reference. The full `reference`
    /// string is stored in the annotation so `list` shows it verbatim —
    /// `manifest_ref_path` encodes the name into a portable readable tree;
    /// a tagless reference and its `:latest` spelling share a pointer.
    pub fn tag(&self, mut desc: Descriptor, reference: &str) -> anyhow::Result<()> {
        let mut ann = desc.annotations.take().unwrap_or_default();
        ann.insert(
            "org.opencontainers.image.ref.name".into(),
            reference.to_string(),
        );
        desc.annotations = Some(ann);
        self.write_ref(reference, &desc)
    }

    /// Like [`OciStore::tag`], then flushes the pointer file and its directory
    /// so the new tag survives a crash. For writers (the hub) that publish
    /// tags to remote clients.
    pub fn tag_durable(&self, desc: Descriptor, reference: &str) -> anyhow::Result<()> {
        self.tag(desc, reference)?;
        self.sync_ref(reference)
    }

    /// Like [`OciStore::tag_durable`], but `check` first sees, under the ref
    /// lock, what is stored under exactly `reference` and can refuse the
    /// write. For writers that must not replace a tag they did not see (the
    /// ssh push), where a check followed by a separate write could race.
    pub fn tag_checked(
        &self,
        mut desc: Descriptor,
        reference: &str,
        check: impl FnOnce(Option<&Descriptor>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let _lock = lock_refs(&self.root)?;
        let current = self.find_exact(reference)?;
        check(current.as_ref())?;
        let mut ann = desc.annotations.take().unwrap_or_default();
        ann.insert(
            "org.opencontainers.image.ref.name".into(),
            reference.to_string(),
        );
        desc.annotations = Some(ann);
        self.write_ref_locked(reference, &desc)?;
        self.sync_ref(reference)
    }

    /// [`OciStore::tag`] for an update of the version `replaces` names: refused
    /// if `reference` was changed or removed since.
    pub fn tag_update(
        &self,
        desc: Descriptor,
        reference: &str,
        replaces: &str,
    ) -> anyhow::Result<()> {
        self.tag_checked(desc, reference, |_| {
            // Not the exact pointer given: an old store's is found elsewhere.
            anyhow::ensure!(
                self.find(reference).is_ok_and(|d| d.digest == replaces),
                "{reference} was changed or removed here while it was pulled; pull it again"
            );
            Ok(())
        })
    }

    /// Flushes the pointer file of `reference` and, on Unix, its directory.
    fn sync_ref(&self, reference: &str) -> anyhow::Result<()> {
        let path = self.ref_path(reference);
        // Windows refuses to flush a handle opened read-only.
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|f| f.sync_all())
            .with_context(|| format!("sync {}", path.display()))?;
        #[cfg(unix)]
        if let Some(dir) = path.parent() {
            fs::File::open(dir)
                .and_then(|f| f.sync_all())
                .with_context(|| format!("sync {}", dir.display()))?;
        }
        Ok(())
    }

    /// The descriptor stored under exactly `reference`, with none of
    /// [`OciStore::find`]'s fallback scan of every reference.
    pub fn find_exact(&self, reference: &str) -> anyhow::Result<Option<Descriptor>> {
        let found = self.read_ref_if_present(&self.ref_path(reference), reference)?;
        Ok(found.filter(|d| stored_ref_name(d).is_some_and(|s| same_ref_name(s, reference))))
    }

    /// Removes exactly `reference`'s pointer; false if there was none.
    pub fn remove_exact(&self, reference: &str) -> anyhow::Result<bool> {
        self.remove_ref(reference)
    }

    /// The directory holding the pointers of `reference`'s repository.
    pub fn repo_ref_dir(&self, reference: &str) -> Option<PathBuf> {
        self.ref_path(reference).parent().map(Path::to_path_buf)
    }

    /// Find the descriptor stored for `reference` — see this type's own
    /// doc comment on the direct pointer path and its fallback
    /// (`matching_index` over every stored reference).
    pub fn find(&self, reference: &str) -> anyhow::Result<Descriptor> {
        let path = self.ref_path(reference);
        for current in [true, false] {
            // A corrupt current pointer is a broken store, not a typo. The
            // old lossy path may hold another name's pointer, a directory,
            // or junk: skip it, and never return it just because the
            // filename happens to match.
            let found = if current {
                self.read_ref_if_present(&path, reference)?
            } else {
                self.read_legacy_ref(reference)?
            };
            let Some(desc) = found else { continue };
            let same_name =
                stored_ref_name(&desc).is_some_and(|stored| same_ref_name(stored, reference));
            match split_ref_digest(reference).1 {
                Some(digest) if !desc.digest.eq_ignore_ascii_case(digest) => {}
                Some(_) | None if same_name => return Ok(desc),
                _ => {}
            }
        }
        let refs = self.list_refs();
        matching_index(&refs, reference)
            .map(|i| refs[i].clone())
            .ok_or_else(|| NotFound(reference.to_string()).into())
    }

    /// The real total size of an image: the sum of its layer sizes, not
    /// `desc.size` (a `Descriptor`'s own `size` field is the *manifest
    /// blob's* size — just a few hundred bytes of JSON — not the image's
    /// actual content size). Falls back to `desc.size` if the manifest
    /// can't be read, so callers still get *something* rather than an
    /// error over what's only ever used for display.
    pub fn total_size(&self, desc: &Descriptor) -> u64 {
        self.read_manifest(&desc.digest)
            .map(|manifest| manifest.layers.iter().map(|l| l.size).sum())
            .unwrap_or(desc.size)
    }

    // ------------------------------------------------------------------
    // List / Remove
    // ------------------------------------------------------------------

    pub fn list(&self) -> anyhow::Result<Vec<ImageSummary>> {
        Ok(self
            .list_refs()
            .into_iter()
            .map(|m| self.summary(m))
            .collect())
    }

    /// What [`list`](Self::list) reports for the stored entry `m`.
    pub fn summary(&self, m: Descriptor) -> ImageSummary {
        let reference = m
            .annotations
            .as_ref()
            .and_then(|a| a.get("org.opencontainers.image.ref.name"))
            .cloned()
            .unwrap_or_else(|| m.digest.clone());
        let modified_at = self
            .blob_path(&m.digest)
            .ok()
            .and_then(|p| fs::metadata(p).ok())
            .and_then(|meta| meta.modified().ok());
        let size = self.total_size(&m);
        ImageSummary {
            reference,
            digest: m.digest,
            media_type: m.media_type,
            size,
            modified_at,
        }
    }

    /// Remove the same single entry `find` would return for `reference`
    /// (see `find`'s own doc comment on its fast path and fallback), and
    /// say which: the stored reference that went, since for a digest
    /// that is a tag the caller did not spell. Two differences from
    /// `find`: the pointer at the reference's own path goes whatever
    /// digest it holds, since a pointer `find` passes over for holding
    /// other content is exactly what `rm` has to be able to take away;
    /// and a digest held by several tags is refused with the tags listed,
    /// the way `docker rmi` refuses an image several tags point at,
    /// unless the reference spells one of them (`m:v9@sha256:…`), rather
    /// than taking whichever the tree is walked to first. A bare
    /// `m@sha256:…` spells no tag here, even though `find` reads it as
    /// `:latest` for a lookup: a removal takes the explicit form. Does not
    /// GC blobs.
    pub fn remove(&self, reference: &str) -> anyhow::Result<String> {
        if self.remove_ref(reference)? {
            return Ok(reference.to_owned());
        }
        let refs = self.list_refs();
        let (base, digest) = split_ref_digest(reference);
        if digest.is_some() {
            // `default_tag` leaves a reference alone only when it already
            // carries a tag: that is the spelled one.
            let spelled = (default_tag(base) == base).then_some(base);
            let held_by: Vec<&str> = refs
                .iter()
                .filter(|m| ref_matches_precise(m, reference))
                .filter_map(stored_ref_name)
                .collect();
            if held_by.len() > 1
                && !held_by
                    .iter()
                    .any(|s| spelled.is_some_and(|t| default_tag(s) == t))
            {
                return Err(anyhow!(
                    "{reference} is held by more than one tag: {}; name the tag to remove",
                    held_by.join(", ")
                ));
            }
        }
        let Some(i) = matching_index(&refs, reference) else {
            return Err(NotFound(reference.to_string()).into());
        };
        let Some(name) = stored_ref_name(&refs[i]) else {
            return Err(NotFound(reference.to_string()).into());
        };
        if !self.remove_ref(name)? {
            return Err(NotFound(reference.to_string()).into());
        }
        Ok(name.to_owned())
    }

    /// Removes `reference` only if its stored pointer still names
    /// `expected_digest` (ASCII case-insensitive), coordinated atomically with
    /// concurrent ref writes (`tag` / `copy` / `create` / `write_manifest_ref`)
    /// via `<root>/.ref.lock`.
    ///
    /// Returns `Ok(true)` if a matching pointer was removed, or `Ok(false)` if
    /// the reference was already removed or has since been repointed to a
    /// different digest.
    pub fn remove_if_digest(&self, reference: &str, expected_digest: &str) -> anyhow::Result<bool> {
        let _lock = lock_refs(&self.root)?;
        if self.remove_ref_locked(reference, Some(expected_digest))? {
            return Ok(true);
        }
        let refs = self.list_refs();
        let Some(i) = matching_index(&refs, reference) else {
            return Ok(false);
        };
        if !refs[i].digest.eq_ignore_ascii_case(expected_digest) {
            return Ok(false);
        }
        let Some(name) = stored_ref_name(&refs[i]) else {
            return Ok(false);
        };
        self.remove_ref_locked(name, Some(expected_digest))
    }

    /// The one stored tag whose manifest digest starts with `id` (see
    /// [`parse_id`]), or `None` if no digest does. A prefix of several
    /// manifests, or a manifest held by several tags, is an error naming them.
    pub fn find_by_id(&self, id: &str) -> anyhow::Result<Option<String>> {
        let mut matches: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for desc in self.list_refs() {
            let digest = desc.digest.to_ascii_lowercase();
            if let Some(name) = stored_ref_name(&desc).filter(|_| {
                digest
                    .strip_prefix("sha256:")
                    .is_some_and(|hex| hex.starts_with(id))
            }) {
                matches.entry(digest).or_default().push(name.to_owned());
            }
        }
        if matches.len() > 1 {
            let models: Vec<String> = matches
                .iter()
                .map(|(digest, names)| format!("{digest} ({})", names.join(", ")))
                .collect();
            anyhow::bail!(
                "ID {id} matches more than one model: {}; give more of the ID",
                models.join("; ")
            );
        }
        let Some((_, mut names)) = matches.into_iter().next() else {
            return Ok(None);
        };
        names.sort();
        names.dedup();
        match names.as_slice() {
            [name] => Ok(Some(name.clone())),
            _ => anyhow::bail!(
                "ID {id} is held by more than one tag: {}; name the tag",
                names.join(", ")
            ),
        }
    }

    // ------------------------------------------------------------------
    // Build helpers
    // ------------------------------------------------------------------

    /// Package all files in `src_dir` as a CNCF Model Format Spec
    /// (<https://github.com/modelpack/model-spec>) OCI artifact stored in
    /// this layout. Each file becomes one uncompressed tar layer, classified
    /// into the appropriate `application/vnd.cncf.model.*` media type by
    /// extension (mirroring [`crate::sources::classify_file`], the
    /// equivalent classifier used when pulling from HuggingFace/cloud
    /// sources), with `org.cncf.model.filepath` recording its path.
    /// With `raw`, each file is instead stored whole as a `*.v1.raw`
    /// layer classified by [`crate::sources::classify_file`], so the layer
    /// digest is the file's own SHA-256, as the pull path produces.
    /// Honors `SOURCE_DATE_EPOCH` (non-negative Unix seconds) for the config
    /// `createdAt` timestamp so identical inputs produce identical digests.
    /// Returns the manifest descriptor.
    pub fn build(
        &self,
        src_dir: impl AsRef<Path>,
        reference: &str,
        labels: &std::collections::HashMap<String, String>,
        raw: bool,
    ) -> anyhow::Result<Descriptor> {
        let created_at = source_date_epoch()?.unwrap_or_else(chrono::Utc::now);
        self.build_at(src_dir, reference, labels, raw, created_at)
    }

    fn build_at(
        &self,
        src_dir: impl AsRef<Path>,
        reference: &str,
        labels: &std::collections::HashMap<String, String>,
        raw: bool,
        created_at: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<Descriptor> {
        use walkdir::WalkDir;

        let src_dir = src_dir.as_ref();

        // Canonicalize the source directory so that symlinks, NTFS
        // junctions, and volume mount points all resolve to the real
        // path before any files are walked.  `dunce::canonicalize`
        // avoids the `\\?\` verbatim-path prefix on Windows that would
        // break `strip_prefix` below.
        let canonical_src = dunce::canonicalize(src_dir)
            .with_context(|| format!("canonicalize source dir {}", src_dir.display()))?;

        let mut candidates: Vec<(PathBuf, String)> = Vec::new();

        // Walk in deterministic path order first so unpaired `.xml` files can be
        // dropped before writing any blobs or layers.
        for entry in WalkDir::new(&canonical_src)
            .follow_links(true)
            .sort_by_file_name()
        {
            let entry = entry?;

            // Canonicalize each entry to resolve nested symlinks and
            // detect any that escape the source root.
            let canonical_entry = dunce::canonicalize(entry.path())
                .with_context(|| format!("canonicalize {}", entry.path().display()))?;
            if !canonical_entry.starts_with(&canonical_src) {
                return Err(anyhow!(
                    "path {} resolves to {} which is outside source dir {}",
                    entry.path().display(),
                    canonical_entry.display(),
                    canonical_src.display()
                ));
            }

            if !entry.file_type().is_file() {
                continue;
            }

            let rel = entry
                .path()
                .strip_prefix(&canonical_src)
                .with_context(|| {
                    format!(
                        "strip prefix {:?} from entry {:?}",
                        canonical_src,
                        entry.path()
                    )
                })?
                .to_string_lossy()
                .replace('\\', "/");

            candidates.push((canonical_entry, rel));
        }

        let keep: std::collections::HashSet<String> =
            crate::modelpack::keep_paired_xml_paths(candidates.iter().map(|(_, rel)| rel.as_str()))
                .into_iter()
                .map(str::to_string)
                .collect();

        // Held back until every file is read and checked, so a failed build
        // leaves no layer behind.
        let mut staged_layers = Vec::new();
        let mut refreshed = std::time::Instant::now();
        let mut layers: Vec<Descriptor> = Vec::new();
        let mut rel_paths: Vec<String> = Vec::new();
        let mut gguf_shards: Vec<(std::ffi::OsString, anyhow::Result<crate::gguf::Info>, bool)> =
            Vec::new();
        let mut drafts: Vec<(usize, String, anyhow::Result<crate::gguf::Info>)> = Vec::new();
        let mut has_model_gguf = false;

        // One layer per file in deterministic path order (uncompressed tar,
        // or the file itself with raw; filename preserved via annotations).
        for (canonical_entry, rel) in candidates {
            if !keep.contains(&rel) {
                continue;
            }
            let media_type = if raw {
                crate::sources::classify_file(&rel)
            } else {
                classify_model_layer(&rel)
            };

            let staged = crate::hf::oci::stage_blob_from_file(
                &self.root,
                media_type,
                &canonical_entry,
                |size| {
                    if raw {
                        Ok((Vec::new(), 0))
                    } else {
                        single_file_tar_frame(&rel, size)
                    }
                },
            )?;
            let mut desc = Descriptor::try_from(staged.descriptor().clone())?;
            rel_paths.push(rel.clone());
            let mut annotations = std::collections::HashMap::new();
            annotations.insert("org.cncf.model.filepath".into(), rel.clone());
            annotations.insert("org.opencontainers.image.title".into(), rel.clone());
            if crate::modelpack::is_gguf_filename(&rel) {
                let info = read_staged_gguf_info(&staged, &rel);
                let is_projector = info.as_ref().is_ok_and(crate::gguf::Info::is_projector);
                if is_projector {
                    annotations.insert(
                        crate::hf::oci::ANNOTATION_ROLE.into(),
                        crate::hf::oci::ROLE_PROJECTOR.into(),
                    );
                }
                let is_mmproj = is_projector || crate::modelpack::is_mmproj_name(&rel);
                let name = crate::hf::api::basename(&rel);
                let is_weights = !is_projector && crate::hf::api::is_weights_gguf(name);
                let info_ok = info.as_ref().ok();
                // A stored draft is one file, so a shard is part of a model.
                let is_shard = info_ok
                    .and_then(|i| i.metadata.get("split.count"))
                    .is_some_and(|count| count.as_u64() != Some(1));
                if is_weights && !is_shard && crate::modelpack::is_draft_gguf(&rel, info_ok) {
                    drafts.push((layers.len(), rel.clone(), info));
                } else {
                    has_model_gguf |= is_weights;
                    gguf_shards.push((std::ffi::OsString::from(&rel), info, is_mmproj));
                }
            }
            desc.annotations = Some(annotations);
            layers.push(desc);
            if crate::hf::oci::blob_exists(&self.root, staged.descriptor()) {
                // Already stored: frees the copy before the next file.
                staged.publish()?;
            } else {
                staged_layers.push(staged);
            }
            // Startup repair removes a temp file untouched for an hour.
            if refreshed.elapsed() >= std::time::Duration::from_secs(60) {
                for waiting in &staged_layers {
                    crate::fsutil::touch(waiting.path());
                }
                refreshed = std::time::Instant::now();
            }
        }

        if layers.is_empty() {
            return Err(anyhow!("no files found in {}", src_dir.display()));
        }

        // One draft model beside a model is that model's; by itself, or as one
        // of several, it is a model like any other.
        match &drafts[..] {
            [(layer, rel, _)] if has_model_gguf => {
                layers[*layer].annotations = Some(std::collections::HashMap::from([(
                    crate::hf::oci::ANNOTATION_DRAFT.into(),
                    crate::hf::api::basename(rel).into(),
                )]));
            }
            _ => gguf_shards.extend(
                drafts
                    .into_iter()
                    .map(|(_, rel, info)| (std::ffi::OsString::from(rel), info, false)),
            ),
        }
        crate::modelpack::validate_gguf_shards(gguf_shards)?;

        let format = crate::modelpack::weight_format(rel_paths.iter().map(String::as_str));

        // `application/vnd.cncf.model.config.v1+json` config. Every layer
        // above is uncompressed (a tar, or the file itself with `raw`), so
        // each layer's DiffID (hash of its uncompressed content) is simply
        // its own digest.
        let cncf_config = CncfModelConfig {
            descriptor: CncfConfigDescriptor {
                created_at: Some(created_at.to_rfc3339()),
            },
            config: CncfConfigConfig {
                format: format.map(str::to_string),
            },
            modelfs: CncfModelFs {
                fs_type: "layers".into(),
                diff_ids: layers.iter().map(|l| l.digest.clone()).collect(),
            },
        };
        let config_data = serde_json::to_vec(&cncf_config)?;
        let config_desc =
            self.write_blob("application/vnd.cncf.model.config.v1+json", &config_data)?;

        // `--label key=value` pairs have no dedicated slot in the model
        // config schema, so they're carried as manifest annotations instead.
        let manifest_annotations = if labels.is_empty() {
            None
        } else {
            Some(labels.clone())
        };

        // Manifest
        let manifest = Manifest {
            schema_version: 2,
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            artifact_type: Some("application/vnd.cncf.model.manifest.v1+json".into()),
            config: config_desc,
            layers,
            annotations: manifest_annotations,
        };
        let manifest_desc = self.write_manifest(&manifest)?;
        for staged in staged_layers {
            staged.publish()?;
        }
        self.tag(manifest_desc.clone(), reference)?;
        Ok(manifest_desc)
    }
}

/// Reads a GGUF layer's header from the exact bytes stored in the layer,
/// without re-reading the source path.
fn read_staged_gguf_info(
    staged: &crate::hf::oci::StagedBlob,
    name: &str,
) -> anyhow::Result<crate::gguf::Info> {
    let (offset, size) = staged.body;
    let mut blob = crate::verify::open_regular_blob(staged.path())?;
    crate::modelpack::read_gguf_info_at(&mut blob, offset, size, name)
}

// ---------------------------------------------------------------------------
// CNCF Model Format Spec layer classification
// ---------------------------------------------------------------------------

const WEIGHT_TAR_MEDIA_TYPE: &str = "application/vnd.cncf.model.weight.v1.tar";
const WEIGHT_CONFIG_TAR_MEDIA_TYPE: &str = "application/vnd.cncf.model.weight.config.v1.tar";
const DOC_TAR_MEDIA_TYPE: &str = "application/vnd.cncf.model.doc.v1.tar";
const CODE_TAR_MEDIA_TYPE: &str = "application/vnd.cncf.model.code.v1.tar";

/// [`crate::sources::classify_file`] (used for HuggingFace/cloud-source
/// pulls) with the `.tar` variants, because `build()` wraps each file in its
/// own uncompressed tar archive, rather than the `.raw` variants a pulled,
/// un-archived blob gets. One classifier, so the two cannot drift.
fn classify_model_layer(rel_path: &str) -> &'static str {
    use crate::hf::oci::{
        MEDIA_TYPE_MODEL_CODE_RAW, MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW, MEDIA_TYPE_MODEL_WEIGHT_RAW,
    };
    match crate::sources::classify_file(rel_path) {
        MEDIA_TYPE_MODEL_WEIGHT_RAW => WEIGHT_TAR_MEDIA_TYPE,
        MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW => WEIGHT_CONFIG_TAR_MEDIA_TYPE,
        MEDIA_TYPE_MODEL_CODE_RAW => CODE_TAR_MEDIA_TYPE,
        _ => DOC_TAR_MEDIA_TYPE,
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// True if the descriptor's ref annotation matches `reference` precisely
/// — exact match, tag-only match (a bare `reference` against a stored
/// `"reg/repo:tag"`), tagless match (`reference` with an implicit
/// `:latest` appended), or, for a `reference` carrying `@<digest>`, a
/// digest match (the branch below says what that compares). The tag-only
/// branch is unambiguous only when `reference` is a bare tag that's
/// unique across stored tags — two different repos sharing the same tag
/// (e.g. both `:0.8b`) can still both match here. A digest match is
/// ambiguous across the tags of one repository in the same way, and
/// `matching_index` is what settles that.
fn ref_matches_precise(desc: &Descriptor, reference: &str) -> bool {
    let Some(stored) = stored_ref_name(desc) else {
        return false;
    };

    // `<name>[:tag]@<digest>` names content, not a tag: it matches the
    // stored model with that manifest digest under the same repository,
    // whatever tag it was stored under. Without this a digest reference
    // for a model already in the store was "not found", and the daemon
    // pulled the same bytes again under a second reference and started a
    // second server for them. The hex is compared without regard to case
    // because `shortnames::validate_reference` accepts either while the
    // store records lowercase, so an uppercase spelling matched nothing.
    // Unlike the tag branches below, this one has no tag-only fallback: a
    // bare `m@sha256:…` against a stored `docker.io/ai/m:v9` misses on the
    // repository. Latent today, since each caller resolves a reference
    // through `shortnames::resolve` before it gets here.
    if let (base, Some(digest)) = split_ref_digest(reference) {
        return desc.digest.eq_ignore_ascii_case(digest) && repo_name(stored) == repo_name(base);
    }

    if stored == reference || tag_from_ref(stored) == reference {
        return true;
    }
    // `default_tag` also guards non-taggable sources (URI schemes, absolute
    // paths), so this can't accidentally match one of those against some
    // unrelated stored `"...:latest"`.
    if stored == default_tag(reference) {
        return true;
    }
    false
}

/// The lowercase hex of `raw` if it is spelled as an image ID: 4 to 64 hex
/// digits, optionally after `sha256:`, as `llmman ls` shows a digest's first 12.
pub fn parse_id(raw: &str) -> Option<String> {
    let hex = raw.strip_prefix("sha256:").unwrap_or(raw);
    ((4..=64).contains(&hex.len()) && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

/// Whether `reference` names a source, not a taggable registry reference: an
/// absolute path, a URI, or on Windows a drive-letter `.torrent` path. Its text
/// is the name, whatever `:` or `@` it holds.
pub(crate) fn is_opaque(reference: &str) -> bool {
    is_opaque_on(reference, cfg!(windows))
}

fn is_opaque_on(reference: &str, windows: bool) -> bool {
    reference.starts_with('/')
        || reference.contains("://")
        || crate::sources::torrent::reference::names_metainfo_path(reference, windows)
}

/// Splits `<name>[:tag]@<digest>` into the part before `@` and the digest.
/// The `@` has to follow the last `/`, so a host or namespace component
/// cannot be mistaken for one; a reference without a digest comes back
/// whole. `shortnames::parse_registry_ref` splits at the first `@`
/// instead; the two agree on any reference it has accepted, since no
/// part before the model admits an `@`. This one is also applied to
/// stored names, which reach `ref_matches_precise` from the annotation
/// and not through that parser.
pub fn split_ref_digest(reference: &str) -> (&str, Option<&str>) {
    match split_at_suffix(reference) {
        Some((base, suffix)) if suffix.contains(':') => (base, Some(suffix)),
        _ => (reference, None),
    }
}

/// Splits `<name>[:tag]@<revision>`, the Hugging Face branch, tag or commit
/// a pinned pull names. After an `@`, a ':' means a digest
/// ([`split_ref_digest`]) and none a revision, as a git ref cannot have one.
pub fn split_ref_revision(reference: &str) -> (&str, Option<&str>) {
    match split_at_suffix(reference) {
        Some((base, suffix)) if !suffix.contains(':') => (base, Some(suffix)),
        _ => (reference, None),
    }
}

/// `<name>@<digest>` for the name of `reference`, replacing any digest or
/// revision it carried.
pub fn pin_ref_to_digest(reference: &str, digest: &str) -> String {
    format!("{}@{digest}", without_ref_suffix(reference))
}

/// `reference` with the digest or revision after its `@` removed.
fn without_ref_suffix(reference: &str) -> &str {
    split_at_suffix(reference).map_or(reference, |(base, _)| base)
}

/// The cut shared by [`split_ref_digest`] and [`split_ref_revision`].
fn split_at_suffix(reference: &str) -> Option<(&str, &str)> {
    // The same guard as `default_tag`: an absolute path or a URI is
    // opaque to `shortnames::validate_reference`, so an `@` in its last
    // component is part of the name, not a digest, and splitting it
    // would let `s3://bucket/model@sha256:…` resolve to a stored
    // `s3://bucket/model` of that digest instead of importing the key.
    if is_opaque(reference) {
        return None;
    }
    let last_slash = reference.rfind('/').map_or(0, |i| i + 1);
    let at = last_slash + reference[last_slash..].find('@')?;
    Some((&reference[..at], &reference[at + 1..]))
}

/// The repository part of a reference: everything before a tag or digest,
/// so `docker.io/ai/m:v9`, `docker.io/ai/m` and `docker.io/ai/m@sha256:…`
/// all give `docker.io/ai/m`. The tag is cut by the rule
/// manifest references use, a `:` after the last `/`, so
/// a host port stays.
pub fn repo_name(reference: &str) -> &str {
    let base = without_ref_suffix(reference);
    let last_slash = base.rfind('/').map_or(0, |i| i + 1);
    match base[last_slash..].find(':') {
        Some(offset) => &base[..last_slash + offset],
        None => base,
    }
}

/// Splits `NAME[:TAG][@DIGEST]` into `(name_without_tag_or_digest, tag_or_digest)`,
/// defaulting to `"latest"` when neither `:` (after the last `/`) nor `@` is present.
/// Rejects an explicit empty tag (`app:`, `app:@sha256:...`), empty digest (`app@`),
/// or unexpected `@` before the last `/`.
pub fn split_name_and_reference(r: &str) -> anyhow::Result<(&str, String)> {
    let last_slash = r.rfind('/').map_or(0, |i| i + 1);
    let (before_at, digest) = match r[last_slash..].find('@') {
        Some(at_off) => {
            let at = last_slash + at_off;
            let digest = &r[at + 1..];
            if digest.is_empty() {
                bail!("{r} has an empty digest");
            }
            (&r[..at], Some(digest))
        }
        None => (r, None),
    };
    let name = repo_name(before_at);
    if name.contains('@') {
        bail!("{r} has an unexpected '@'");
    }
    let tag = match before_at
        .strip_prefix(name)
        .and_then(|s| s.strip_prefix(':'))
    {
        Some("") => bail!("{r} has an empty tag"),
        Some(t) => Some(t),
        None => None,
    };
    let reference = digest.or(tag).unwrap_or("latest").to_string();
    Ok((name, reference))
}

/// The index of the entry in `manifests` that `find`/`remove` should
/// treat as matching `reference`, or `None`.
///
/// One manifest can sit under several tags, so a digest reference can
/// match more than one entry. The tag the reference spells (`:latest`
/// when it spells none) wins: `m:v9@<digest>` with `m:v9` and `m:latest`
/// both at that digest picks `m:v9`, and a stored name with no tag
/// counts as `:latest`, as it does everywhere else in this store.
/// Between tags it does not spell, the first in the order `list_refs`
/// walks the tree wins, which is readdir order and not sorted; `remove`
/// refuses that case rather than take one (see its doc comment), `find`
/// answers with it.
fn matching_index(manifests: &[Descriptor], reference: &str) -> Option<usize> {
    let (base, digest) = split_ref_digest(reference);
    if digest.is_some() {
        let spelled = default_tag(base);
        let own_tag = manifests.iter().position(|m| {
            ref_matches_precise(m, reference)
                && stored_ref_name(m).is_some_and(|stored| default_tag(stored) == spelled)
        });
        if own_tag.is_some() {
            return own_tag;
        }
    }
    manifests
        .iter()
        .position(|m| ref_matches_precise(m, reference))
}

fn stored_ref_name(desc: &Descriptor) -> Option<&str> {
    desc.annotations
        .as_ref()
        .and_then(|a| a.get("org.opencontainers.image.ref.name"))
        .map(|s| s.as_str())
}

fn dedup_refs(refs: &mut Vec<Descriptor>) {
    let mut seen = HashSet::new();
    refs.retain(|desc| {
        stored_ref_name(desc)
            .map(|name| seen.insert(default_tag(name)))
            .unwrap_or(true)
    });
}

pub(crate) fn same_ref_name(stored: &str, requested: &str) -> bool {
    default_tag(stored) == default_tag(requested)
}

pub(crate) fn manifest_ref_path(root: &Path, reference: &str) -> PathBuf {
    let key = default_tag(reference);
    let opaque = is_opaque(reference);
    let mut path = root.join(MANIFESTS_V2_DIR);
    if opaque {
        // `~` cannot be emitted by escape_ref_segment, so opaque names cannot
        // collide with a registry named "~" or with its ordinary repo tree.
        path.push("~");
    }
    let (name, tag) = if opaque {
        key.rsplit_once('/')
            .map_or(("", key.as_str()), |(name, tag)| (name, tag))
    } else {
        let pos = key
            .rfind(':')
            .expect("canonical registry reference has a tag");
        (&key[..pos], &key[pos + 1..])
    };
    if !name.is_empty() || opaque {
        for segment in name.split('/') {
            push_ref_segment(&mut path, segment, true);
        }
    }
    push_ref_segment(&mut path, tag, false);
    path
}

// Percent encoding can triple a long uppercase component. Keep each filesystem
// component below common 255-byte limits without losing any source bytes.
// `~` and `~~` are reserved markers: ordinary escaped names cannot emit them.
fn push_ref_segment(path: &mut PathBuf, segment: &str, directory: bool) {
    let encoded = escape_ref_segment(segment, directory);
    if encoded.len() <= 200 {
        path.push(if directory {
            encoded
        } else {
            format!("{encoded}.json")
        });
    } else {
        for chunk in encoded.as_bytes().chunks(180) {
            let chunk = std::str::from_utf8(chunk).expect("escaped ASCII");
            path.push(format!("~{}", escape_chunk_trailing_dot(chunk)));
        }
        path.push(if directory { "~~" } else { "~~.json" });
    }
}

fn escape_chunk_trailing_dot(chunk: &str) -> String {
    chunk
        .strip_suffix('.')
        .map_or_else(|| chunk.to_owned(), |rest| format!("{rest}%2E"))
}

/// Percent-escape unsafe bytes and uppercase letters so paths stay distinct
/// even on case-insensitive filesystems. A repo component may never end in
/// `.json`: pointer files do, preventing file-as-ancestor collisions.
fn escape_ref_segment(segment: &str, directory: bool) -> String {
    if segment.is_empty() {
        return "~".to_owned();
    }
    let reserved = matches!(
        segment
            .split('.')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    );
    let mut out = String::new();
    for (i, byte) in segment.bytes().enumerate() {
        let safe = byte.is_ascii_lowercase()
            || byte.is_ascii_digit()
            || matches!(byte, b'-' | b'_' | b'.');
        if safe && !(reserved && i == 0) && !(matches!(segment, "." | "..") && byte == b'.') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    if directory && (out.ends_with(".json") || out.ends_with('.')) {
        let dot = out.rfind('.').expect("suffix contains a dot");
        out.replace_range(dot..=dot, "%2E");
    }
    out
}

pub(crate) fn legacy_manifest_ref_path(root: &Path, reference: &str) -> PathBuf {
    let mut path = root.join("manifests");
    for segment in legacy_ref_path_segments(reference) {
        path.push(segment);
    }
    path
}

pub(crate) fn missing_legacy_ref(err: &std::io::Error) -> bool {
    if matches!(
        err.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    ) {
        return true;
    }
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ENAMETOOLONG) {
        return true;
    }
    #[cfg(windows)]
    if err.raw_os_error() == Some(206) {
        return true; // ERROR_FILENAME_EXCED_RANGE
    }
    false
}

fn legacy_ref_path_segments(reference: &str) -> Vec<String> {
    let tagged = default_tag(reference);
    let (name, tag): (&str, &str) = match tagged.rfind(':') {
        Some(pos) if pos > tagged.rfind('/').unwrap_or(0) => (&tagged[..pos], &tagged[pos + 1..]),
        _ => (tagged.as_str(), "latest"),
    };
    name.split('/')
        .filter(|s| !s.is_empty())
        .map(legacy_sanitize_ref_segment)
        .chain(std::iter::once(legacy_sanitize_ref_segment(tag)))
        .collect()
}

/// The pre-fix mapper, needed only to locate already-written pointers.
fn legacy_sanitize_ref_segment(s: &str) -> String {
    if s.is_empty() || s == "." || s == ".." {
        return "__".to_string();
    }
    s.replace([':', '\\'], "_")
}

/// Recursively collects every manifest-pointer file under `dir` into
/// `out` — see `OciStore::list_refs`.
fn collect_refs(dir: &Path, out: &mut Vec<Descriptor>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return; // an unreadable subtree must not hide every other model
    };
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            collect_refs(&path, out);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("tmp") {
            continue; // an in-progress or abandoned write — see write_ref
        }
        let Ok(data) = fs::read(&path) else { continue };
        if let Ok(desc) = serde_json::from_slice::<Descriptor>(&data) {
            out.push(desc);
        }
    }
}

/// Strict counterpart to [`collect_refs`] for the GC path: any error that
/// `collect_refs` would swallow (an unreadable directory, an unreadable or
/// unparsable pointer file) is propagated instead, so an incomplete
/// enumeration can never be mistaken for "these blobs are unreferenced". A
/// non-existent `dir` (a store with no `manifests/` yet) is treated as
/// empty — that's a genuinely empty reference set, not a read failure.
fn collect_refs_strict(dir: &Path, out: &mut Vec<Descriptor>) -> anyhow::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("read {}", dir.display())),
    };
    for entry in entries {
        let entry = entry.with_context(|| format!("read entry in {}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?;
        if file_type.is_dir() {
            collect_refs_strict(&path, out)?;
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("tmp") {
            continue; // an in-progress or abandoned write — see write_ref
        }
        let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let desc = serde_json::from_slice::<Descriptor>(&data)
            .with_context(|| format!("parse manifest ref {}", path.display()))?;
        out.push(desc);
    }
    Ok(())
}

/// reference and its `:latest` spelling are one string wherever a
/// reference is used as a map/lock key. A no-op on anything that isn't a
/// taggable registry reference — a URI-scheme source (`s3://`, `ngc://`,
/// `ms://`, ...) or an absolute local path — since those never carry a
/// tag and appending one would corrupt them.
pub fn default_tag(reference: &str) -> String {
    if is_opaque(reference) {
        return reference.to_owned();
    }
    // The tag goes before a revision: `hf.co/o/r:latest@abc`.
    if let (base, Some(revision)) = split_ref_revision(reference) {
        return format!("{}@{revision}", default_tag(base));
    }
    let after_slash = &reference[reference.rfind('/').unwrap_or(0)..];
    if after_slash.contains(':') {
        reference.to_owned()
    } else {
        format!("{reference}:latest")
    }
}

/// Splits `algo:hex` and accepts only the shape this store writes:
/// `sha256` and 64 ASCII hex digits. The hex becomes a path component
/// under `blobs/`, and digests arrive from manifests that are themselves
/// blobs, so anything else (`/dev/zero`, `..`) is refused here rather
/// than joined onto the store root.
pub(crate) fn split_digest(digest: &str) -> anyhow::Result<(&str, &str)> {
    match digest.split_once(':') {
        Some((algo @ "sha256", hex))
            if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            Ok((algo, hex))
        }
        _ => Err(anyhow!("invalid digest: {}", digest)),
    }
}

pub fn tag_from_ref(reference: &str) -> &str {
    let reference = split_ref_revision(reference).0;
    if let Some(pos) = reference.rfind(':') {
        if pos > reference.rfind('/').unwrap_or(0) {
            return &reference[pos + 1..];
        }
    }
    "latest"
}

fn source_date_epoch() -> anyhow::Result<Option<chrono::DateTime<chrono::Utc>>> {
    match std::env::var("SOURCE_DATE_EPOCH") {
        Ok(raw) => parse_source_date_epoch(Some(&raw)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(anyhow!(
            "invalid SOURCE_DATE_EPOCH: expected a non-negative Unix timestamp in seconds"
        )),
    }
}

fn parse_source_date_epoch(
    raw: Option<&str>,
) -> anyhow::Result<Option<chrono::DateTime<chrono::Utc>>> {
    let Some(raw) = raw.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(anyhow!(
            "invalid SOURCE_DATE_EPOCH {raw:?}: expected a non-negative Unix timestamp in seconds"
        ));
    }
    let secs = raw
        .parse::<i64>()
        .ok()
        .and_then(|s| chrono::DateTime::from_timestamp(s, 0))
        .ok_or_else(|| {
            anyhow!("invalid SOURCE_DATE_EPOCH {raw:?}: timestamp is out of range for Unix seconds")
        })?;
    Ok(Some(secs))
}

/// What makes a file of `size` bytes an uncompressed tar holding only it: the
/// header, and how many zero bytes follow the file (the rest of its last
/// 512-byte block and the two blocks that end an archive).
fn single_file_tar_frame(name: &str, size: u64) -> anyhow::Result<(Vec<u8>, u64)> {
    let mut header = tar::Header::new_gnu();
    header.set_path(name)?;
    header.set_size(size);
    header.set_mode(0o644);
    header.set_cksum();
    Ok((
        header.as_bytes().to_vec(),
        size.next_multiple_of(512) - size + 2 * 512,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A marked error prints, and exposes its sources, as the original did.
    #[test]
    fn source_not_found_is_transparent() {
        use crate::hf::client::HttpStatusError;
        use anyhow::Context as _;

        let plain = || {
            Err::<(), _>(HttpStatusError::new(
                "GET https://huggingface.co/api/models/x/y",
                401,
                &reqwest::header::HeaderMap::new(),
            ))
            .context("HF model info")
            .unwrap_err()
        };
        let marked = source_not_found(plain());

        assert!(is_source_not_found(&marked));
        assert!(!is_source_not_found(&plain()));
        assert_eq!(marked.to_string(), plain().to_string());
        assert_eq!(format!("{marked:#}"), format!("{:#}", plain()));
        assert_eq!(
            marked.chain().count(),
            plain().chain().count(),
            "the marker takes the place of its cause's own link"
        );
        // A retry loop's downcast still reaches the inner error.
        assert!(crate::hf::client::is_permanent(&marked));

        // Further context on top does not hide it.
        let wrapped = marked.context("pull failed");
        assert!(is_source_not_found(&wrapped));
        assert_eq!(
            format!("{wrapped:#}"),
            "pull failed: HF model info: GET https://huggingface.co/api/models/x/y: HTTP 401"
        );
    }

    fn desc_with_ref(ref_name: &str) -> Descriptor {
        let mut ann = std::collections::HashMap::new();
        ann.insert(
            "org.opencontainers.image.ref.name".to_string(),
            ref_name.to_string(),
        );
        Descriptor {
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            digest: "sha256:deadbeef".into(),
            size: 123,
            annotations: Some(ann),
        }
    }

    /// The docker/containerd backend's own writer (go-shim/manifest_ref.go's
    /// writeManifestRef) always stores the full reference it was called with.
    #[test]
    fn ref_matches_precise_a_full_reference_stored_verbatim() {
        let d = desc_with_ref("docker.io/ai/qwen3.5:0.8b");
        assert!(ref_matches_precise(&d, "docker.io/ai/qwen3.5:0.8b"));
        assert!(!ref_matches_precise(&d, "docker.io/ai/qwen3.5:1.5b"));
        assert!(!ref_matches_precise(&d, "docker.io/ai/other:0.8b"));
    }

    /// Pins the digest branch of `ref_matches_precise` (see its own
    /// comment for why it exists): same digest and same repository match
    /// regardless of tag, and a different digest or repository does not.
    #[test]
    fn ref_matches_precise_resolves_a_digest_reference_by_content() {
        let mut d = desc_with_ref("docker.io/ai/m:v9");
        d.digest = "sha256:aaaa".into();
        assert!(ref_matches_precise(&d, "docker.io/ai/m@sha256:aaaa"));
        assert!(ref_matches_precise(&d, "docker.io/ai/m:latest@sha256:aaaa"));
        assert!(!ref_matches_precise(&d, "docker.io/ai/m@sha256:bbbb"));
        assert!(!ref_matches_precise(&d, "docker.io/ai/other@sha256:aaaa"));
        // A tag beside the digest does not narrow the match: the grammar
        // in docker/distribution's `reference.go` allows both, and there
        // the digest is what names content. `matching_index` is where the
        // tag counts, as a tie-breaker.
        assert!(ref_matches_precise(&d, "docker.io/ai/m:other@sha256:aaaa"));
        assert!(ref_matches_precise(&d, "docker.io/ai/m@sha256:AAAA"));
    }

    /// Two tags at one digest: the spelled tag is chosen, and without one
    /// the first entry is. See `matching_index`'s doc comment.
    #[test]
    fn matching_index_prefers_the_tag_a_digest_reference_spells() {
        let mut latest = desc_with_ref("docker.io/ai/m:latest");
        latest.digest = "sha256:aaaa".into();
        let mut v9 = desc_with_ref("docker.io/ai/m:v9");
        v9.digest = "sha256:aaaa".into();
        let manifests = [latest, v9];
        assert_eq!(
            matching_index(&manifests, "docker.io/ai/m:v9@sha256:aaaa"),
            Some(1)
        );
        assert_eq!(
            matching_index(&manifests, "docker.io/ai/m@sha256:aaaa"),
            Some(0)
        );
        assert_eq!(
            matching_index(&manifests, "docker.io/ai/m:v8@sha256:aaaa"),
            Some(0)
        );
        assert_eq!(
            matching_index(&manifests, "docker.io/ai/m@sha256:bbbb"),
            None
        );

        // A tagless stored name is `:latest` here too, ahead of `:v9`
        // whatever order the tree is walked in.
        let mut tagless = desc_with_ref("docker.io/ai/m");
        tagless.digest = "sha256:aaaa".into();
        let mut v9 = desc_with_ref("docker.io/ai/m:v9");
        v9.digest = "sha256:aaaa".into();
        assert_eq!(
            matching_index(&[v9, tagless], "docker.io/ai/m@sha256:aaaa"),
            Some(1)
        );
    }

    #[test]
    fn split_ref_digest_only_splits_after_the_last_slash() {
        assert_eq!(
            split_ref_digest("docker.io/ai/m@sha256:aa"),
            ("docker.io/ai/m", Some("sha256:aa"))
        );
        assert_eq!(
            split_ref_digest("docker.io/ai/m:v9@sha256:aa"),
            ("docker.io/ai/m:v9", Some("sha256:aa"))
        );
        assert_eq!(
            split_ref_digest("docker.io/ai/m:v9"),
            ("docker.io/ai/m:v9", None)
        );
        // Opaque sources keep their `@`, as `default_tag` keeps their `:`.
        assert_eq!(
            split_ref_digest("s3://bucket/model@sha256:aa"),
            ("s3://bucket/model@sha256:aa", None)
        );
        assert_eq!(
            split_ref_digest("/models/m@sha256:aa"),
            ("/models/m@sha256:aa", None)
        );
        assert_eq!(repo_name("docker.io/ai/m:v9@sha256:aa"), "docker.io/ai/m");
        assert_eq!(repo_name("localhost:5000/m"), "localhost:5000/m");
        assert_eq!(repo_name("localhost:5000/m:v1"), "localhost:5000/m");
    }

    #[test]
    fn split_name_and_reference_splits_tags_digests_and_rejects_empty_parts() {
        assert_eq!(
            split_name_and_reference("alpine").unwrap(),
            ("alpine", "latest".to_string())
        );
        assert_eq!(
            split_name_and_reference("localhost:5000/org/app").unwrap(),
            ("localhost:5000/org/app", "latest".to_string())
        );
        assert_eq!(
            split_name_and_reference("[::1]:5000/org/app:v1").unwrap(),
            ("[::1]:5000/org/app", "v1".to_string())
        );
        assert_eq!(
            split_name_and_reference("alpine@sha256:abc").unwrap(),
            ("alpine", "sha256:abc".to_string())
        );
        assert_eq!(
            split_name_and_reference("ghcr.io/org/app:v1@sha256:abc").unwrap(),
            ("ghcr.io/org/app", "sha256:abc".to_string())
        );
        for bad in ["app@", "app:", "app:@sha256:abc", "user@host/org/app:v1"] {
            assert!(
                split_name_and_reference(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    /// A Hugging Face revision after the `@` is part of the name, not a digest.
    #[test]
    fn a_revision_is_part_of_the_name_and_not_a_digest() {
        assert_eq!(
            split_ref_digest("hf.co/o/r:latest@abc123"),
            ("hf.co/o/r:latest@abc123", None)
        );
        assert_eq!(
            split_ref_revision("hf.co/o/r:latest@abc123"),
            ("hf.co/o/r:latest", Some("abc123"))
        );
        assert_eq!(split_ref_revision("hf.co/o/r"), ("hf.co/o/r", None));
        // A digest is still a digest; opaque names keep their `@`.
        assert_eq!(
            split_ref_revision("docker.io/ai/m@sha256:aa"),
            ("docker.io/ai/m@sha256:aa", None)
        );
        assert_eq!(
            split_ref_digest("docker.io/ai/m:v9@sha256:aa"),
            ("docker.io/ai/m:v9", Some("sha256:aa"))
        );
        assert_eq!(split_ref_revision("s3://b/k@x"), ("s3://b/k@x", None));

        assert_eq!(default_tag("hf.co/o/r@abc"), "hf.co/o/r:latest@abc");
        assert_eq!(default_tag("hf.co/o/r:Q4_K_M@abc"), "hf.co/o/r:Q4_K_M@abc");
        assert_eq!(
            default_tag("docker.io/ai/m@sha256:aa"),
            "docker.io/ai/m@sha256:aa"
        );
        assert_eq!(repo_name("hf.co/o/r@abc"), "hf.co/o/r");
        assert_eq!(repo_name("hf.co/o/r:Q4_K_M@abc"), "hf.co/o/r");
        assert_eq!(tag_from_ref("hf.co/o/r:Q4_K_M@abc"), "Q4_K_M");
        assert_eq!(tag_from_ref("hf.co/o/r@abc"), "latest");

        // A digest replaces a revision instead of stacking on it.
        assert_eq!(
            pin_ref_to_digest("hf.co/o/r:latest@abc", "sha256:aa"),
            "hf.co/o/r:latest@sha256:aa"
        );
        assert_eq!(
            pin_ref_to_digest("docker.io/ai/m:v1@sha256:00", "sha256:aa"),
            "docker.io/ai/m:v1@sha256:aa"
        );
    }

    #[test]
    fn the_store_keeps_each_pin_of_a_repository_apart() {
        let dir = temp_store_dir("revision-pins");
        let store = OciStore::open(&dir).unwrap();
        let tagged = |digest: &str, name: &str| {
            let mut d = desc_with_ref("unused");
            d.digest = digest.into();
            store.tag(d, name).unwrap();
        };
        tagged("sha256:aaaa", "hf.co/o/r:latest");
        tagged("sha256:bbbb", "hf.co/o/r:latest@v1");
        tagged("sha256:cccc", "hf.co/o/r:Q4_K_M@v1");

        let digest = |name: &str| store.find(name).unwrap().digest;
        assert_eq!(digest("hf.co/o/r"), "sha256:aaaa");
        assert_eq!(digest("hf.co/o/r:latest@v1"), "sha256:bbbb");
        assert_eq!(digest("hf.co/o/r@v1"), "sha256:bbbb");
        assert_eq!(digest("hf.co/o/r:Q4_K_M@v1"), "sha256:cccc");
        assert!(store.find("hf.co/o/r@v2").is_err());
        assert_eq!(digest("hf.co/o/r:latest@sha256:bbbb"), "sha256:bbbb");

        store.remove("hf.co/o/r@v1").unwrap();
        assert!(store.find("hf.co/o/r@v1").is_err());
        assert_eq!(digest("hf.co/o/r"), "sha256:aaaa");
        assert_eq!(digest("hf.co/o/r:Q4_K_M@v1"), "sha256:cccc");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A pointer at a digest-shaped path that holds another digest is not
    /// what a lookup by that digest gets; the content decides, and the
    /// pointer itself can still be removed by name.
    #[test]
    fn find_passes_over_a_digest_named_pointer_holding_other_content() {
        let dir = temp_store_dir("digest-pointer");
        let store = OciStore::open(&dir).unwrap();
        let mut lying = desc_with_ref("unused");
        lying.digest = "sha256:aaaa".into();
        store.tag(lying, "docker.io/ai/m@sha256:bbbb").unwrap();

        assert!(store.find("docker.io/ai/m@sha256:bbbb").is_err());
        assert_eq!(
            store.find("docker.io/ai/m@sha256:aaaa").unwrap().digest,
            "sha256:aaaa",
            "by content, the pointer is the entry for the digest it holds"
        );
        let mut real = desc_with_ref("unused");
        real.digest = "sha256:bbbb".into();
        store.tag(real, "docker.io/ai/m:v9").unwrap();
        assert_eq!(
            store
                .find("docker.io/ai/m@sha256:bbbb")
                .unwrap()
                .annotations
                .unwrap()["org.opencontainers.image.ref.name"],
            "docker.io/ai/m:v9"
        );
        store.remove("docker.io/ai/m@sha256:bbbb").unwrap();
        assert!(store.find("docker.io/ai/m@sha256:aaaa").is_err());
        assert!(store.find("docker.io/ai/m:v9").is_ok());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A digest held by several tags: the removal is refused with every
    /// holder listed, a bare `m@sha256:…` included even with `:latest`
    /// among them, unless the reference spells one of the tags; then that
    /// one goes and is named. Nothing goes in readdir order.
    #[test]
    fn remove_by_digest_names_what_went_and_refuses_an_ambiguous_one() {
        let dir = temp_store_dir("digest-remove");
        let store = OciStore::open(&dir).unwrap();
        let desc = |digest: &str| {
            let mut d = desc_with_ref("unused");
            d.digest = digest.into();
            d
        };
        store.tag(desc("sha256:aaaa"), "docker.io/ai/m:v8").unwrap();
        store.tag(desc("sha256:aaaa"), "docker.io/ai/m:v9").unwrap();
        store
            .tag(desc("sha256:aaaa"), "docker.io/ai/m:latest")
            .unwrap();

        let err = store.remove("docker.io/ai/m@sha256:aaaa").unwrap_err();
        let msg = err.to_string();
        assert!(
            [
                "docker.io/ai/m:v8",
                "docker.io/ai/m:v9",
                "docker.io/ai/m:latest"
            ]
            .iter()
            .all(|t| msg.contains(t)),
            "{msg}"
        );
        assert!(store.find("docker.io/ai/m:latest").is_ok());

        assert_eq!(
            store.remove("docker.io/ai/m:latest@sha256:aaaa").unwrap(),
            "docker.io/ai/m:latest"
        );
        assert_eq!(
            store.remove("docker.io/ai/m:v9@sha256:aaaa").unwrap(),
            "docker.io/ai/m:v9"
        );
        assert_eq!(
            store.remove("docker.io/ai/m@sha256:aaaa").unwrap(),
            "docker.io/ai/m:v8",
            "one holder left is not ambiguous, and the name that went is reported"
        );
        assert!(store.remove("docker.io/ai/m@sha256:aaaa").is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parse_id_takes_4_to_64_hex_digits() {
        assert_eq!(parse_id("ABCD").as_deref(), Some("abcd"));
        assert_eq!(parse_id("sha256:abcd").as_deref(), Some("abcd"));
        for not_an_id in ["abc", "gemma4", "ai/abcd", "abcd:v1", &"a".repeat(65)] {
            assert_eq!(parse_id(not_an_id), None, "{not_an_id}");
        }
    }

    /// An ID prefix names the one tag of the one manifest it starts;
    /// several manifests, or several tags of one, are refused.
    #[test]
    fn find_by_id_names_one_tag_or_refuses() {
        let dir = temp_store_dir("find-by-id");
        let store = OciStore::open(&dir).unwrap();
        for (digest, name) in [
            ("sha256:aaaa1111", "docker.io/ai/one:latest"),
            ("sha256:aaaa2222", "docker.io/ai/two:latest"),
            ("sha256:bbbb1111", "docker.io/ai/m:v8"),
            ("sha256:bbbb1111", "docker.io/ai/m:v9"),
        ] {
            let mut d = desc_with_ref("unused");
            d.digest = digest.into();
            store.tag(d, name).unwrap();
        }
        let found = |id| store.find_by_id(id).map_err(|e| e.to_string());
        assert_eq!(found("aaaa1"), Ok(Some("docker.io/ai/one:latest".into())));
        assert_eq!(found("cccc"), Ok(None));
        assert!(found("aaaa").unwrap_err().contains("more than one model"));
        assert!(found("bbbb")
            .unwrap_err()
            .contains("docker.io/ai/m:v8, docker.io/ai/m:v9"));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Same branch through `find`: stored under a tag, looked up by digest.
    #[test]
    fn find_resolves_a_digest_reference_to_the_tagged_entry() {
        let dir = temp_store_dir("digest-find");
        let store = OciStore::open(&dir).unwrap();
        let mut d = desc_with_ref("unused");
        d.digest = "sha256:cafe".into();
        store.tag(d, "docker.io/ai/m:latest").unwrap();

        let found = store.find("docker.io/ai/m@sha256:cafe").unwrap();
        assert_eq!(
            found.annotations.unwrap()["org.opencontainers.image.ref.name"],
            "docker.io/ai/m:latest"
        );
        assert!(store.find("docker.io/ai/m@sha256:dead").is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ref_matches_precise_defaults_a_tagless_reference_to_latest() {
        let d = desc_with_ref("docker.io/ai/qwen3.5:latest");
        assert!(ref_matches_precise(&d, "docker.io/ai/qwen3.5"));
    }

    #[test]
    fn default_tag_appends_latest_only_when_no_tag_is_present() {
        assert_eq!(
            default_tag("docker.io/ai/gemma4"),
            "docker.io/ai/gemma4:latest"
        );
        assert_eq!(
            default_tag("docker.io/ai/gemma4:latest"),
            "docker.io/ai/gemma4:latest"
        );
        assert_eq!(
            default_tag("docker.io/ai/gemma4:e4b"),
            "docker.io/ai/gemma4:e4b"
        );
        // A colon before the last '/' (a port in a registry host) must not
        // be mistaken for a tag separator.
        assert_eq!(
            default_tag("localhost:5000/gemma4"),
            "localhost:5000/gemma4:latest"
        );
    }

    #[test]
    fn default_tag_leaves_non_registry_sources_untouched() {
        // These never carry a tag; appending one would corrupt them.
        assert_eq!(default_tag("ngc://org/model"), "ngc://org/model");
        assert_eq!(default_tag("s3://bucket/key"), "s3://bucket/key");
        assert_eq!(default_tag("gs://bucket/key"), "gs://bucket/key");
        assert_eq!(default_tag("ms://owner/repo"), "ms://owner/repo");
        assert_eq!(default_tag("/abs/path/model.gguf"), "/abs/path/model.gguf");
    }

    #[test]
    fn a_windows_torrent_path_is_opaque_only_on_windows() {
        for path in ["C:/models/example.torrent", "C:\\models\\example.torrent"] {
            assert!(is_opaque_on(path, true), "{path}");
            assert!(!is_opaque_on(path, false), "{path}");
        }
        // not a metainfo path on any host, so a tag still applies
        assert!(!is_opaque_on("C:/models/example", true));
        assert!(!is_opaque_on("docker.io/ai/m.torrent", true));
        #[cfg(windows)]
        {
            assert_eq!(
                default_tag("C:/models/example.torrent"),
                "C:/models/example.torrent"
            );
            assert_eq!(
                split_ref_digest("C:/models/a@b:c.torrent"),
                ("C:/models/a@b:c.torrent", None)
            );
        }
    }

    #[test]
    fn ref_matches_precise_returns_false_without_a_ref_name_annotation() {
        let d = Descriptor {
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            digest: "sha256:deadbeef".into(),
            size: 123,
            annotations: None,
        };
        assert!(!ref_matches_precise(&d, "docker.io/ai/qwen3.5:0.8b"));
    }

    /// An unrelated model stored under a bare "latest" tag must not
    /// hijack a precisely-matching tagless reference (which also
    /// defaults to "latest").
    #[test]
    fn matching_index_prefers_a_precise_match_over_an_unrelated_bare_latest() {
        let unrelated_bare_latest = desc_with_ref("latest");
        let inferact = desc_with_ref("hf.co/Inferact/Qwen3.8-27B-NVFP4:latest");
        let manifests = vec![unrelated_bare_latest, inferact.clone()];

        let i = matching_index(&manifests, "hf.co/Inferact/Qwen3.8-27B-NVFP4")
            .expect("must find a match");
        assert_eq!(manifests[i].digest, inferact.digest);

        let i = matching_index(&manifests, "hf.co/Inferact/Qwen3.8-27B-NVFP4:latest")
            .expect("must find a match");
        assert_eq!(manifests[i].digest, inferact.digest);
    }

    #[test]
    fn tag_from_ref_extracts_the_tag_after_the_last_slash() {
        assert_eq!(tag_from_ref("docker.io/ai/qwen3.5:0.8b"), "0.8b");
        assert_eq!(tag_from_ref("docker.io/ai/qwen3.5"), "latest");
        assert_eq!(tag_from_ref("0.8b"), "latest");
    }

    /// Ported from ollama's types/model/name_test.go
    /// ("host:port/namespace/model:tag" and the tagless default): a colon
    /// inside the host component must never be mistaken for a tag
    /// separator, and a reference without a tag defaults to "latest".
    #[test]
    fn tag_from_ref_ignores_a_port_in_the_host_component() {
        assert_eq!(tag_from_ref("example.com:5000/ns/model"), "latest");
        assert_eq!(tag_from_ref("example.com:5000/ns/model:tag"), "tag");
        assert_eq!(tag_from_ref("localhost:11434/library/mistral:7b"), "7b");
    }

    // ---------------------------------------------------------------
    // One-file-per-model storage (OciStore itself)
    // ---------------------------------------------------------------

    fn temp_store_dir(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "llmman-oci-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn rewriting_an_existing_blob_refreshes_its_age() {
        let dir = temp_store_dir("blob-reuse");
        let store = OciStore::open(&dir).unwrap();
        let desc = store
            .write_blob("application/octet-stream", b"layer")
            .unwrap();
        let path = store.blob_path(&desc.digest).unwrap();
        crate::fsutil::backdate_mtime(&path);

        store
            .write_blob("application/octet-stream", b"layer")
            .unwrap();

        let age = fs::metadata(&path)
            .unwrap()
            .modified()
            .unwrap()
            .elapsed()
            .unwrap();
        assert!(age < std::time::Duration::from_secs(60), "{age:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rewriting_an_existing_blob_file_refreshes_its_age() {
        let dir = temp_store_dir("blob-file-reuse");
        let store = OciStore::open(&dir).unwrap();
        let src = dir.join("layer.bin");
        fs::write(&src, b"layer file").unwrap();
        let first = store
            .write_blob_file("application/octet-stream", &src)
            .unwrap();
        assert_eq!(first.size, 10);
        assert_eq!(
            first.digest,
            format!("sha256:{}", hex::encode(Sha256::digest(b"layer file")))
        );
        let path = store.blob_path(&first.digest).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"layer file");
        crate::fsutil::backdate_mtime(&path);

        let second = store
            .write_blob_file("application/octet-stream", &src)
            .unwrap();

        assert_eq!(second.digest, first.digest);
        assert_eq!(second.size, first.size);
        let age = fs::metadata(&path)
            .unwrap()
            .modified()
            .unwrap()
            .elapsed()
            .unwrap();
        assert!(age < std::time::Duration::from_secs(60), "{age:?}");
        let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .filter(|n| n.to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn write_blob_replaces_symlink_at_destination_with_regular_file() {
        let dir = temp_store_dir("blob-symlink-replace");
        let store = OciStore::open(&dir).unwrap();
        let data = b"layer";
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(data)));
        let dest = store.blob_path(&digest).unwrap();
        let target = dir.join("external-target");
        fs::write(&target, b"other").unwrap();
        crate::fsutil::backdate_mtime(&target);
        std::os::unix::fs::symlink(&target, &dest).unwrap();

        let desc = store.write_blob("application/octet-stream", data).unwrap();
        assert_eq!(desc.digest, digest);
        assert!(fs::symlink_metadata(&dest).unwrap().file_type().is_file());
        assert_eq!(store.read_blob(&desc.digest).unwrap(), data);
        assert_eq!(fs::read(&target).unwrap(), b"other");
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
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn build_wraps_each_file_in_its_own_tar_layer() {
        let dir = temp_store_dir("build-tar");
        let store = OciStore::open(&dir).unwrap();
        let context = dir.join("context");
        fs::create_dir_all(context.join("sub")).unwrap();
        fs::write(
            context.join("sub").join("model.Q4.gguf"),
            b"GGUF\x03\0\0\0body",
        )
        .unwrap();
        let labels: std::collections::HashMap<String, String> =
            [("org.example.team".to_string(), "canary".to_string())].into();

        let desc = store
            .build(&context, "example.invalid/tar:v1", &labels, false)
            .unwrap();

        let manifest = store.read_manifest(&desc.digest).unwrap();
        assert_eq!(manifest.layers.len(), 1);
        let layer = &manifest.layers[0];
        assert_eq!(layer.media_type, WEIGHT_TAR_MEDIA_TYPE);
        assert!(layer.media_type.ends_with(".tar"), "{}", layer.media_type);
        let ann = layer.annotations.as_ref().unwrap();
        assert_eq!(ann["org.cncf.model.filepath"], "sub/model.Q4.gguf");
        assert_eq!(ann["org.opencontainers.image.title"], "sub/model.Q4.gguf");

        let blob = store.read_blob(&layer.digest).unwrap();
        let mut archive = tar::Archive::new(blob.as_slice());
        let mut entries = archive.entries().unwrap();
        let mut entry = entries.next().unwrap().unwrap();
        assert_eq!(
            entry.path().unwrap().to_string_lossy().replace('\\', "/"),
            "sub/model.Q4.gguf"
        );
        let mut body = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut body).unwrap();
        assert_eq!(body, b"GGUF\x03\0\0\0body");
        assert!(entries.next().is_none(), "more than one tar entry");

        let config: CncfModelConfig =
            serde_json::from_slice(&store.read_blob(&manifest.config.digest).unwrap()).unwrap();
        assert_eq!(config.modelfs.fs_type, "layers");
        let digests: Vec<String> = manifest.layers.iter().map(|l| l.digest.clone()).collect();
        assert_eq!(config.modelfs.diff_ids, digests);
        assert_eq!(config.config.format.as_deref(), Some("gguf"));
        assert_eq!(manifest.annotations.as_ref(), Some(&labels));
        assert_eq!(
            store.find("example.invalid/tar:v1").unwrap().digest,
            desc.digest
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn build_records_projector_role_for_raw_and_tar_layers() {
        let dir = temp_store_dir("build-projector-role");
        let store = OciStore::open(&dir).unwrap();
        let context = dir.join("context");
        fs::create_dir_all(&context).unwrap();

        let proj = crate::gguf::write_test_gguf_with_bools(
            &[],
            &[("general.architecture", "clip")],
            &[("clip.has_vision_encoder", true)],
        );
        let model = crate::gguf::write_test_gguf_with(&[]);
        fs::copy(&proj, context.join("a-vision.gguf")).unwrap();
        fs::copy(&model, context.join("z-model.gguf")).unwrap();
        fs::remove_file(&proj).ok();
        fs::remove_file(&model).ok();

        for (raw, tag) in [
            (false, "example.invalid/tar-vl:v1"),
            (true, "example.invalid/raw-vl:v1"),
        ] {
            let desc = store
                .build(&context, tag, &std::collections::HashMap::new(), raw)
                .unwrap();
            let manifest = store.read_manifest(&desc.digest).unwrap();
            assert_eq!(manifest.layers.len(), 2);
            let role = |idx: usize| {
                manifest.layers[idx]
                    .annotations
                    .as_ref()
                    .and_then(|a| a.get(crate::hf::oci::ANNOTATION_ROLE))
                    .map(String::as_str)
            };
            assert_eq!(role(0), Some(crate::hf::oci::ROLE_PROJECTOR));
            assert_eq!(role(1), None);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stored_gguf_is_projector_classifies_stored_snapshot_after_source_mutation() {
        let dir = temp_store_dir("stored-projector-snapshot");
        let store = OciStore::open(&dir).unwrap();
        let src = dir.join("model.gguf");

        let proj_path = crate::gguf::write_test_gguf_with_bools(
            &[],
            &[("general.architecture", "clip")],
            &[("clip.has_vision_encoder", true)],
        );
        let model_path = crate::gguf::write_test_gguf_with(&[]);
        let proj_bytes = fs::read(&proj_path).unwrap();
        let model_bytes = fs::read(&model_path).unwrap();
        fs::remove_file(&proj_path).ok();
        fs::remove_file(&model_path).ok();

        for tar in [false, true] {
            for (stored, later, projector) in [
                (&model_bytes, &proj_bytes, false),
                (&proj_bytes, &model_bytes, true),
            ] {
                fs::write(&src, stored).unwrap();
                let staged = crate::hf::oci::stage_blob_from_file(store.root(), "", &src, |size| {
                    if tar {
                        single_file_tar_frame("model.gguf", size)
                    } else {
                        Ok((Vec::new(), 0))
                    }
                })
                .unwrap();
                fs::write(&src, later).unwrap();
                let info = read_staged_gguf_info(&staged, "model.gguf").unwrap();
                assert_eq!(info.is_projector(), projector, "tar={tar}");
            }
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn build_rejects_invalid_split_gguf_and_accepts_valid_split_with_projector() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();

        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let s1 = crate::gguf::test_split_gguf_bytes(1, 2);
        let s_over_cap =
            crate::gguf::test_split_gguf_bytes(0, crate::modelpack::MAX_SPLIT_SHARDS as u32 + 1);
        let imatrix = crate::gguf::test_gguf_bytes_with(&[("imatrix.chunk_count", 4)]);
        let proj = crate::gguf::test_projector_gguf_bytes();

        for raw in [false, true] {
            let ok_ctx = dir.path().join(format!("ok-{raw}"));
            fs::create_dir_all(&ok_ctx).unwrap();
            fs::write(ok_ctx.join("a-vision.gguf"), &proj).unwrap();
            fs::write(ok_ctx.join("imatrix.gguf"), &imatrix).unwrap();
            fs::write(ok_ctx.join("m-00001-of-00002.gguf"), &s0).unwrap();
            fs::write(ok_ctx.join("m-00002-of-00002.gguf"), &s1).unwrap();
            let ok_tag = format!("example.invalid/split-ok-{raw}:v1");
            store
                .build(&ok_ctx, &ok_tag, &std::collections::HashMap::new(), raw)
                .unwrap();
            assert!(store.find(&ok_tag).is_ok());

            for (case, files, expected) in [
                (
                    "incomplete",
                    vec![("only-part.gguf", s0.as_slice())],
                    "declares 2 shards",
                ),
                (
                    "over-cap",
                    vec![("six-digit.gguf", s_over_cap.as_slice())],
                    "exceeding maximum 99999",
                ),
                (
                    "mismatch",
                    vec![
                        ("m-00002-of-00002.gguf", s0.as_slice()),
                        ("m-00001-of-00002.gguf", s1.as_slice()),
                    ],
                    "m-00001-of-00002.gguf",
                ),
                (
                    "corrupt-split-suffix",
                    vec![("m-00001-of-00002.gguf", b"GGUF truncated".as_slice())],
                    "m-00001-of-00002.gguf",
                ),
            ] {
                let bad_ctx = dir.path().join(format!("bad-{case}-{raw}"));
                fs::create_dir_all(&bad_ctx).unwrap();
                for (name, bytes) in files {
                    fs::write(bad_ctx.join(name), bytes).unwrap();
                }
                let bad_tag = format!("example.invalid/split-bad-{case}-{raw}:v1");
                let err = store
                    .build(&bad_ctx, &bad_tag, &std::collections::HashMap::new(), raw)
                    .unwrap_err();
                assert!(
                    format!("{err:#}").contains(expected),
                    "raw={raw} case={case}: {err:#}"
                );
                assert!(
                    store.find(&bad_tag).is_err(),
                    "failed build must not tag {bad_tag}"
                );
            }

            // Unreadable file without a split suffix keeps the existing fallback.
            let plain_ctx = dir.path().join(format!("plain-corrupt-{raw}"));
            fs::create_dir_all(&plain_ctx).unwrap();
            fs::write(plain_ctx.join("plain.gguf"), b"GGUF truncated").unwrap();
            let plain_tag = format!("example.invalid/plain-corrupt-{raw}:v1");
            store
                .build(
                    &plain_ctx,
                    &plain_tag,
                    &std::collections::HashMap::new(),
                    raw,
                )
                .unwrap();
            assert!(store.find(&plain_tag).is_ok());
        }
    }

    #[test]
    fn build_marks_the_draft_model_beside_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let gguf = crate::gguf::test_gguf_bytes_with(&[]);
        let drafts = |files: &[&str], raw| -> Vec<Option<String>> {
            let ctx = tempfile::tempdir().unwrap();
            for name in files {
                fs::write(ctx.path().join(name), &gguf).unwrap();
            }
            let desc = store
                .build(
                    ctx.path(),
                    "example.invalid/m:v1",
                    &std::collections::HashMap::new(),
                    raw,
                )
                .and_then(|_| store.find("example.invalid/m:v1"))
                .unwrap();
            let cache = dir.path().join("cache");
            let found = crate::modelpack::resolve_bundled_draft(store.root(), &cache, &desc.digest)
                .unwrap();
            assert_eq!(found.is_some(), files == ["dflash-m.gguf", "m.gguf"]);
            if let Some(path) = found {
                assert_eq!(fs::read(path).unwrap(), gguf);
            }
            let layers = store.read_manifest(&desc.digest).unwrap().layers;
            layers
                .iter()
                .map(|l| {
                    let annotations = l.annotations.as_ref()?;
                    let draft = annotations.get(crate::hf::oci::ANNOTATION_DRAFT)?;
                    assert_eq!(annotations.len(), 1);
                    Some(draft.clone())
                })
                .collect()
        };
        for raw in [false, true] {
            let draft = Some("dflash-m.gguf".to_string());
            assert_eq!(drafts(&["dflash-m.gguf", "m.gguf"], raw), [draft, None]);
            // By itself it is the model.
            assert_eq!(drafts(&["dflash-m.gguf"], raw), [None]);
            let with_imatrix = drafts(&["dflash-m.gguf", "imatrix.gguf"], raw);
            assert_eq!(with_imatrix, [None, None]);
            assert_eq!(drafts(&["m.gguf"], raw), [None]);
        }

        // Only the first shard of a split draft says what it is.
        let ctx = tempfile::tempdir().unwrap();
        let first = crate::gguf::test_split_primary_gguf_bytes(2, "eagle3", &[], &[], &["a"]);
        let second = crate::gguf::test_split_sibling_gguf_bytes(1, 2);
        fs::write(ctx.path().join("m-00001-of-00002.gguf"), first).unwrap();
        fs::write(ctx.path().join("m-00002-of-00002.gguf"), second).unwrap();
        let labels = std::collections::HashMap::new();
        let built = store.build(ctx.path(), "example.invalid/split:v1", &labels, true);
        built.unwrap();

        // A draft with a header that no model may have is refused too.
        let bad = crate::gguf::test_gguf_bytes_with(&[("split.count", 0)]);
        fs::write(ctx.path().join("dflash-m.gguf"), bad).unwrap();
        let built = store.build(ctx.path(), "example.invalid/bad:v1", &labels, true);
        assert!(built.is_err());
    }

    #[test]
    fn build_records_modelpack_weight_format_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let build_format = |name: &str, files: &[&str]| -> Option<String> {
            let ctx = dir.path().join(name);
            fs::create_dir_all(&ctx).unwrap();
            for rel in files {
                let p = ctx.join(rel);
                if let Some(parent) = p.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::write(&p, b"data").unwrap();
            }
            let desc = store
                .build(
                    &ctx,
                    &format!("example.invalid/{name}:v1"),
                    &std::collections::HashMap::new(),
                    true,
                )
                .unwrap();
            let manifest = store.read_manifest(&desc.digest).unwrap();
            let config: CncfModelConfig =
                serde_json::from_slice(&store.read_blob(&manifest.config.digest).unwrap()).unwrap();
            config.config.format
        };

        assert_eq!(
            build_format(
                "gguf-wins",
                &[
                    "openvino_model.xml",
                    "openvino_model.bin",
                    "model.safetensors",
                    "model.gguf",
                ],
            )
            .as_deref(),
            Some("gguf")
        );
        assert_eq!(
            build_format("gguf-v2-wins", &["model.safetensors", "model.gguf_v2"],).as_deref(),
            Some("gguf")
        );
        assert_eq!(
            build_format(
                "safetensors-wins",
                &[
                    "openvino_model.xml",
                    "openvino_model.bin",
                    "model.safetensors",
                ],
            )
            .as_deref(),
            Some("safetensors")
        );
        assert_eq!(
            build_format(
                "openvino-with-pt",
                &["openvino_model.xml", "openvino_model.bin", "weights.pt"],
            )
            .as_deref(),
            Some("openvino")
        );
        assert_eq!(
            build_format("pt-only", &["weights.pt", "weights.pth"]),
            None
        );
    }

    #[test]
    fn build_drops_unpaired_xml_and_keeps_paired_openvino_xml() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let ctx = dir.path().join("ctx");
        fs::create_dir_all(ctx.join("a")).unwrap();
        fs::create_dir_all(ctx.join("b")).unwrap();
        fs::write(ctx.join("openvino_model.xml"), b"<net/>").unwrap();
        fs::write(ctx.join("openvino_model.bin"), b"weights").unwrap();
        fs::write(ctx.join("stray.xml"), b"<note/>").unwrap();
        fs::write(ctx.join("a").join("split.xml"), b"<split/>").unwrap();
        fs::write(ctx.join("b").join("split.bin"), b"data").unwrap();
        fs::write(ctx.join("config.json"), b"{}").unwrap();

        for raw in [false, true] {
            let desc = store
                .build(
                    &ctx,
                    &format!("example.invalid/xml-filter-{raw}:v1"),
                    &std::collections::HashMap::new(),
                    raw,
                )
                .unwrap();
            let manifest = store.read_manifest(&desc.digest).unwrap();
            let paths: Vec<&str> = manifest
                .layers
                .iter()
                .map(|l| l.annotations.as_ref().unwrap()["org.cncf.model.filepath"].as_str())
                .collect();
            assert_eq!(
                paths,
                vec![
                    "b/split.bin",
                    "config.json",
                    "openvino_model.bin",
                    "openvino_model.xml",
                ],
                "raw={raw}"
            );
        }

        let stray_only = dir.path().join("stray-only");
        fs::create_dir_all(&stray_only).unwrap();
        fs::write(stray_only.join("stray.xml"), b"<note/>").unwrap();
        let err = store
            .build(
                &stray_only,
                "example.invalid/stray-only:v1",
                &std::collections::HashMap::new(),
                true,
            )
            .unwrap_err();
        assert!(err.to_string().contains("no files found"), "{err}");
    }

    #[test]
    fn classify_model_layer_keeps_non_doc_text_files_as_config() {
        for config_txt in ["vocab.txt", "prompt.txt", "tokenizer/labels.txt"] {
            assert_eq!(
                classify_model_layer(config_txt),
                WEIGHT_CONFIG_TAR_MEDIA_TYPE,
                "{config_txt} should stay weight-config"
            );
        }
        for doc_txt in ["README.txt", "LICENSE.txt", "LICENCE.txt"] {
            assert_eq!(
                classify_model_layer(doc_txt),
                DOC_TAR_MEDIA_TYPE,
                "{doc_txt} should be doc"
            );
        }
        for (name, want) in [
            ("model.gguf_v2", WEIGHT_TAR_MEDIA_TYPE),
            ("sub/Model.SafeTensors", WEIGHT_TAR_MEDIA_TYPE),
            ("config.json", WEIGHT_CONFIG_TAR_MEDIA_TYPE),
            ("handler.py", CODE_TAR_MEDIA_TYPE),
            ("README.md", DOC_TAR_MEDIA_TYPE),
        ] {
            assert_eq!(classify_model_layer(name), want, "{name}");
        }
    }

    #[test]
    fn parse_source_date_epoch_accepts_unix_seconds_and_rejects_invalid_values() {
        assert_eq!(parse_source_date_epoch(None).unwrap(), None);
        assert_eq!(parse_source_date_epoch(Some("")).unwrap(), None);
        assert_eq!(
            parse_source_date_epoch(Some("0"))
                .unwrap()
                .unwrap()
                .to_rfc3339(),
            "1970-01-01T00:00:00+00:00"
        );
        assert_eq!(
            parse_source_date_epoch(Some("1700000000"))
                .unwrap()
                .unwrap()
                .to_rfc3339(),
            "2023-11-14T22:13:20+00:00"
        );
        for bad in ["-1", "+1700000000", " 1700000000", "1.5", "not-a-number"] {
            let err = parse_source_date_epoch(Some(bad)).expect_err(bad);
            assert!(
                err.to_string().contains("SOURCE_DATE_EPOCH"),
                "{bad}: {err}"
            );
        }
        let err =
            parse_source_date_epoch(Some("999999999999999999999")).expect_err("overflow must fail");
        assert!(err.to_string().contains("SOURCE_DATE_EPOCH"), "{err}");
    }

    #[test]
    fn build_with_fixed_timestamp_produces_identical_digests() {
        let fixed = parse_source_date_epoch(Some("1700000000"))
            .unwrap()
            .unwrap();
        let labels: std::collections::HashMap<String, String> = [
            ("org.example.z".to_string(), "1".to_string()),
            ("org.example.a".to_string(), "2".to_string()),
            ("org.example.m".to_string(), "3".to_string()),
        ]
        .into();

        for raw in [false, true] {
            let mut manifest_digests = HashSet::new();
            let mut config_digests = HashSet::new();
            for run in 0..5 {
                let dir = temp_store_dir(&format!("build-repro-{raw}-{run}"));
                let store = OciStore::open(&dir).unwrap();
                let context = dir.join("context");
                fs::create_dir_all(context.join("sub")).unwrap();
                fs::write(context.join("b.gguf"), b"GGUF\x03\0\0\0body").unwrap();
                fs::write(context.join("a.json"), b"{\"ok\":true}").unwrap();
                fs::write(context.join("sub").join("c.txt"), b"notes").unwrap();

                let desc = store
                    .build_at(&context, "example.invalid/repro:v1", &labels, raw, fixed)
                    .unwrap();
                let manifest = store.read_manifest(&desc.digest).unwrap();
                let paths: Vec<&str> = manifest
                    .layers
                    .iter()
                    .map(|l| l.annotations.as_ref().unwrap()["org.cncf.model.filepath"].as_str())
                    .collect();
                assert_eq!(paths, vec!["a.json", "b.gguf", "sub/c.txt"]);

                let config: CncfModelConfig =
                    serde_json::from_slice(&store.read_blob(&manifest.config.digest).unwrap())
                        .unwrap();
                assert_eq!(
                    config.descriptor.created_at.as_deref(),
                    Some("2023-11-14T22:13:20+00:00")
                );
                manifest_digests.insert(desc.digest);
                config_digests.insert(manifest.config.digest);
                fs::remove_dir_all(&dir).unwrap();
            }
            assert_eq!(
                manifest_digests.len(),
                1,
                "raw={raw}: manifest digest varied across identical builds: {manifest_digests:?}"
            );
            assert_eq!(
                config_digests.len(),
                1,
                "raw={raw}: config digest varied across identical builds: {config_digests:?}"
            );
        }
    }

    fn blob_names(store: &OciStore) -> Vec<std::ffi::OsString> {
        fs::read_dir(store.root().join("blobs").join("sha256"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect()
    }

    /// Neither the files read before the bad one nor the bad one stay.
    #[test]
    fn a_failed_build_leaves_no_blob() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        for (case, name, bytes) in [
            ("name", "n".repeat(101), b"x".to_vec()),
            (
                "split",
                "only-part.gguf".to_string(),
                crate::gguf::test_split_gguf_bytes(0, 2),
            ),
        ] {
            let context = dir.path().join(case);
            fs::create_dir_all(&context).unwrap();
            fs::write(context.join("a.json"), b"{}").unwrap();
            fs::write(context.join(name), bytes).unwrap();
            store
                .build(
                    &context,
                    "example.invalid/failed:v1",
                    &std::collections::HashMap::new(),
                    false,
                )
                .unwrap_err();
            assert_eq!(blob_names(&store), [""; 0], "{case}");
        }
    }

    /// Seen by its renewed mtime, though a later file fails the build.
    #[test]
    fn a_build_reuses_a_stored_layer_before_it_reads_the_next_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let context = dir.path().join("context");
        fs::create_dir_all(&context).unwrap();
        fs::write(context.join("a.json"), b"{}").unwrap();
        let build = || {
            store.build(
                &context,
                "example.invalid/reused:v1",
                &std::collections::HashMap::new(),
                false,
            )
        };
        let manifest = store.read_manifest(&build().unwrap().digest).unwrap();
        let layer = store.blob_path(&manifest.layers[0].digest).unwrap();
        crate::fsutil::backdate_mtime(&layer);

        fs::write(context.join("n".repeat(101)), b"x").unwrap();
        build().unwrap_err();
        let hour = std::time::Duration::from_secs(60 * 60);
        assert!(!crate::fsutil::is_older_than(&layer, hour));
        assert_eq!(blob_names(&store).len(), 3);
    }

    #[test]
    fn a_sweep_keeps_a_staged_blob() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let src = dir.path().join("model.bin");
        fs::write(&src, b"weights").unwrap();
        let staged = crate::hf::oci::stage_blob_from_file(store.root(), "", &src, |size| {
            single_file_tar_frame("model.bin", size)
        })
        .unwrap();

        crate::storage::gc::prune_blobs_and_cache(
            store.root(),
            &dir.path().join("cache"),
            &HashSet::new(),
            std::time::Duration::ZERO,
        )
        .unwrap();

        let desc = staged.publish().unwrap();
        assert_eq!(
            blob_names(&store),
            [desc.digest.trim_start_matches("sha256:")]
        );
    }

    #[test]
    fn concurrent_builds_of_the_same_file_all_succeed() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let context = dir.path().join("context");
        fs::create_dir_all(&context).unwrap();
        fs::write(context.join("model.bin"), vec![7u8; 3 << 20]).unwrap();
        let epoch = parse_source_date_epoch(Some("0")).unwrap().unwrap();

        let start = std::sync::Barrier::new(4);
        let digests: HashSet<String> = std::thread::scope(|scope| {
            let builds: Vec<_> = (0..4)
                .map(|n| {
                    let (store, context, start) = (&store, &context, &start);
                    scope.spawn(move || {
                        start.wait();
                        store
                            .build_at(
                                context,
                                &format!("example.invalid/same:v{n}"),
                                &std::collections::HashMap::new(),
                                false,
                                epoch,
                            )
                            .unwrap()
                            .digest
                    })
                })
                .collect();
            builds.into_iter().map(|b| b.join().unwrap()).collect()
        });

        assert_eq!(digests.len(), 1, "{digests:?}");
        // The layer, the config and the manifest.
        assert_eq!(blob_names(&store).len(), 3);
        let manifest = store.read_manifest(digests.iter().next().unwrap()).unwrap();
        let layer = &manifest.layers[0];
        let stored = store.read_blob(&layer.digest).unwrap();
        assert_eq!(
            layer.digest,
            format!("sha256:{}", hex::encode(Sha256::digest(&stored)))
        );
    }

    /// Digests taken from the builder that held each tar in memory: a tar
    /// layer, and so the manifest, must not change for the same input.
    #[test]
    fn tar_layers_keep_their_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        let context = dir.path().join("context");
        fs::create_dir_all(&context).unwrap();
        // The longest name a header holds.
        let long = format!("{}.bin", "n".repeat(96));
        for (name, bytes) in [
            ("a-small.txt", b"hello".to_vec()),
            ("b-empty.txt", Vec::new()),
            ("c-blocks.bin", (0..1024u32).map(|i| i as u8).collect()),
            (&long, b"long name".to_vec()),
        ] {
            fs::write(context.join(name), bytes).unwrap();
        }
        let build = || {
            let epoch = parse_source_date_epoch(Some("1700000000"))
                .unwrap()
                .unwrap();
            store.build_at(
                &context,
                "example.invalid/pinned:v1",
                &std::collections::HashMap::new(),
                false,
                epoch,
            )
        };

        let desc = build().unwrap();
        let layers: Vec<(String, u64)> = store
            .read_manifest(&desc.digest)
            .unwrap()
            .layers
            .into_iter()
            .map(|l| (l.digest, l.size))
            .collect();
        let pinned = [
            (
                "sha256:c3a4d47faa13d50883fb268c82c036e5282c196149555aef12e43ba2445c330a",
                2048,
            ),
            (
                "sha256:eda2ffc5b7a84919b4719edfc55c571515d82a381bc6850478b0720a66175243",
                1536,
            ),
            (
                "sha256:3055b362500db72ee02617857ee1879c341063bf87273c2f5ddfc7b3346b37f2",
                2560,
            ),
            (
                "sha256:3d6c538a0ed1fea2a4849ecb6307fedd03e3d80ad86e337c54b4633e28cc06f1",
                2048,
            ),
        ];
        assert_eq!(layers, pinned.map(|(d, size)| (d.to_string(), size)));
        assert_eq!(
            desc.digest,
            "sha256:719971f830c5e5aead175caa0a606ca42a849f8430656ec87fa8c2d7a7ce4b37"
        );

        // A longer name does not fit the header and has always been refused.
        fs::write(context.join(format!("n{long}")), b"x").unwrap();
        let err = build().unwrap_err();
        assert!(format!("{err:#}").contains("too long"), "{err:#}");
    }

    #[test]
    fn ref_path_segments_mirrors_ollama_host_namespace_model_tag() {
        assert_eq!(
            legacy_ref_path_segments("docker.io/ai/qwen3.5:0.8b"),
            vec!["docker.io", "ai", "qwen3.5", "0.8b"]
        );
        assert_eq!(
            legacy_ref_path_segments("docker.io/ai/qwen3.5"),
            vec!["docker.io", "ai", "qwen3.5", "latest"]
        );
    }

    #[test]
    fn current_paths_are_portable_and_distinct() {
        let root = Path::new("store");
        let path = manifest_ref_path(root, "s3://bucket/key");
        assert_eq!(
            path,
            root.join(MANIFESTS_V2_DIR)
                .join("~")
                .join("s3%3A")
                .join("~")
                .join("bucket")
                .join("key.json")
        );
        assert_eq!(
            manifest_ref_path(root, "reg.example:5000/ns/model:t"),
            root.join(MANIFESTS_V2_DIR)
                .join("reg.example%3A5000/ns/model/t.json")
        );
        assert_ne!(path, manifest_ref_path(root, "../../etc/passwd"));
        assert_ne!(path, manifest_ref_path(root, "S3://bucket/key"));
        assert_ne!(path, manifest_ref_path(root, "s3://bucket/key:latest"));
        assert_ne!(
            manifest_ref_path(root, "reg.example/ns/model:Prod"),
            manifest_ref_path(root, "reg.example/ns/model:prod")
        );
        assert_ne!(
            manifest_ref_path(root, "reg.example/ns/model:t"),
            manifest_ref_path(root, "reg.example/ns/model/t.json:x")
        );
    }

    #[test]
    fn manifest_ref_paths_match_shared_golden_vectors() {
        #[derive(serde::Deserialize)]
        struct Vector {
            reference: String,
            path: String,
        }
        let vectors: Vec<Vector> =
            serde_json::from_str(include_str!("../../tests/fixtures/manifest-ref-paths.json"))
                .unwrap();
        for vector in vectors {
            assert_eq!(
                manifest_ref_path(Path::new("store"), &vector.reference),
                Path::new("store").join(vector.path),
                "{}",
                vector.reference
            );
        }
    }

    #[test]
    fn new_store_does_not_create_legacy_tree() {
        let dir = temp_store_dir("new-v2-only");
        let store = OciStore::open(&dir).unwrap();
        assert!(store.root().join(MANIFESTS_V2_DIR).is_dir());
        assert!(!store.root().join("manifests").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn long_escaped_tags_stay_within_component_limits() {
        let root = Path::new("store");
        let ref_name = format!("reg.example/ns/model:{}", "A".repeat(128));
        let path = manifest_ref_path(root, &ref_name);
        for part in path.components() {
            assert!(part.as_os_str().len() <= 255);
        }
        assert!(path.ends_with("~~.json"));
    }

    #[cfg(unix)]
    #[test]
    fn long_opaque_key_ignores_unrepresentable_legacy_pointer() {
        let dir = temp_store_dir("long-opaque-key");
        let store = OciStore::open(&dir).unwrap();
        let reference = format!("s3://bucket/{}", "a".repeat(256));
        fs::create_dir_all(
            store
                .legacy_ref_path(&reference)
                .parent()
                .unwrap()
                .parent()
                .unwrap(),
        )
        .unwrap();
        store.tag(desc_with_ref(&reference), &reference).unwrap();
        assert_eq!(store.find(&reference).unwrap().digest, "sha256:deadbeef");
        store.remove(&reference).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn opaque_reference_and_literal_latest_suffix_remain_distinct() {
        let dir = temp_store_dir("opaque-latest");
        let store = OciStore::open(&dir).unwrap();
        let first = "s3://bucket/key";
        let second = "s3://bucket/key:latest";
        let mut first_desc = desc_with_ref(first);
        first_desc.digest = "sha256:first".into();
        let mut second_desc = desc_with_ref(second);
        second_desc.digest = "sha256:second".into();
        store.tag(first_desc, first).unwrap();
        store.tag(second_desc, second).unwrap();
        assert_eq!(store.find(first).unwrap().digest, "sha256:first");
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn distinct_references_never_share_a_manifest_pointer() {
        let dir = temp_store_dir("distinct-refs");
        let store = OciStore::open(&dir).unwrap();
        let first = "reg.example:5000/ns/model:t";
        let second = "reg.example_5000/ns/model:t";
        assert!(crate::shortnames::validate_reference(first).is_ok());
        assert!(crate::shortnames::validate_reference(second).is_ok());
        assert_eq!(store.legacy_ref_path(first), store.legacy_ref_path(second));
        assert_ne!(store.ref_path(first), store.ref_path(second));
        assert_ne!(
            store.ref_path("docker.io/ai/model:Prod"),
            store.ref_path("docker.io/ai/model:prod")
        );

        let mut first_desc = desc_with_ref(first);
        first_desc.digest = "sha256:first".into();
        let mut second_desc = desc_with_ref(second);
        second_desc.digest = "sha256:second".into();
        store.tag(first_desc, first).unwrap();
        store.tag(second_desc, second).unwrap();
        assert_eq!(store.find(first).unwrap().digest, "sha256:first");
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        store.remove(first).unwrap();
        assert!(store.find(first).is_err());
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_pointer_is_read_and_preserved_without_hiding_a_v2_reference() {
        let dir = temp_store_dir("legacy-collision");
        let store = OciStore::open(&dir).unwrap();
        let first = "reg.example:5000/ns/model:t";
        let second = "reg.example_5000/ns/model:t";
        let legacy = store.legacy_ref_path(first);
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        fs::write(&legacy, serde_json::to_vec(&desc_with_ref(first)).unwrap()).unwrap();
        assert_eq!(store.find(first).unwrap().digest, "sha256:deadbeef");

        let mut second_desc = desc_with_ref(second);
        second_desc.digest = "sha256:second".into();
        store.tag(second_desc, second).unwrap();
        assert!(
            legacy.exists(),
            "the other reference's old pointer must survive"
        );
        assert_eq!(store.find(first).unwrap().digest, "sha256:deadbeef");
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        assert_eq!(store.list_refs().len(), 2);
        assert_eq!(store.list_refs_strict().unwrap().len(), 2);

        let mut updated = desc_with_ref(first);
        updated.digest = "sha256:updated".into();
        store.tag(updated, first).unwrap();
        assert!(legacy.exists(), "the old tree remains a read-only fallback");
        assert_eq!(store.find(first).unwrap().digest, "sha256:updated");
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        assert_eq!(store.list_refs_strict().unwrap().len(), 3);
        store.remove(first).unwrap();
        assert!(store.find(first).is_err());
        assert!(!legacy.exists());
        assert_eq!(store.find(second).unwrap().digest, "sha256:second");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn malformed_legacy_pointer_does_not_block_tag_or_remove() {
        let dir = temp_store_dir("malformed-legacy");
        let store = OciStore::open(&dir).unwrap();
        let reference = "docker.io/ai/model:latest";
        let legacy = store.legacy_ref_path(reference);
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        fs::write(&legacy, b"not JSON").unwrap();

        store.tag(desc_with_ref(reference), reference).unwrap();
        assert!(store.ref_path(reference).is_file());
        assert_eq!(fs::read(&legacy).unwrap(), b"not JSON");
        assert_eq!(store.remove(reference).unwrap(), reference);
        assert!(!store.ref_path(reference).exists());
        assert_eq!(fs::read(&legacy).unwrap(), b"not JSON");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_directory_does_not_block_writing_or_removing() {
        let dir = temp_store_dir("legacy-directory");
        let store = OciStore::open(&dir).unwrap();
        let reference = "docker.io/ai/model:latest";
        let legacy = store.legacy_ref_path(reference);
        fs::create_dir_all(&legacy).unwrap();
        let nested = legacy.join("another-tag");
        fs::write(&nested, b"another model's pointer").unwrap();

        store.tag(desc_with_ref(reference), reference).unwrap();
        assert!(store.ref_path(reference).exists());
        assert_eq!(store.remove(reference).unwrap(), reference);
        assert!(!store.ref_path(reference).exists());
        assert!(legacy.is_dir());
        assert!(nested.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_ancestor_file_does_not_block_tag_or_remove() {
        let dir = temp_store_dir("legacy-ancestor-file");
        let store = OciStore::open(&dir).unwrap();
        let reference = "reg.example/ns/model/sub:t";
        let ancestor = store.legacy_ref_path("reg.example/ns/model:sub");
        fs::create_dir_all(ancestor.parent().unwrap()).unwrap();
        fs::write(&ancestor, b"another pointer").unwrap();

        store.tag(desc_with_ref(reference), reference).unwrap();
        assert!(store.ref_path(reference).is_file());
        assert_eq!(store.remove(reference).unwrap(), reference);
        assert!(!store.ref_path(reference).exists());
        assert_eq!(fs::read(&ancestor).unwrap(), b"another pointer");
        fs::remove_dir_all(dir).unwrap();
    }

    /// Core regression test for this change: two different references
    /// must resolve to two different files, so a torn write to one
    /// model's manifest file can never affect any other model's own file
    /// — unlike the old shared index.json, where every model's entry
    /// lived in the same file.
    #[test]
    fn tag_and_find_round_trip_one_file_per_model() {
        let dir = temp_store_dir("round-trip");
        let store = OciStore::open(&dir).unwrap();

        store
            .tag(desc_with_ref("unused"), "docker.io/ai/qwen3.5:0.8b")
            .unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/gemma4:latest")
            .unwrap();

        let a = store.ref_path("docker.io/ai/qwen3.5:0.8b");
        let b = store.ref_path("docker.io/ai/gemma4:latest");
        assert_ne!(a, b, "distinct references must live at distinct paths");
        assert!(a.is_file());
        assert!(b.is_file());

        let found = store.find("docker.io/ai/qwen3.5:0.8b").unwrap();
        assert_eq!(
            found.annotations.unwrap()["org.opencontainers.image.ref.name"],
            "docker.io/ai/qwen3.5:0.8b"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_ref_is_atomic_and_leaves_no_tmp_file() {
        let dir = temp_store_dir("atomic");
        let store = OciStore::open(&dir).unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/gemma4:latest")
            .unwrap();

        let path = store.ref_path("docker.io/ai/gemma4:latest");
        assert!(path.is_file());
        let leftover_tmp = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|ext| ext == "tmp"));
        assert!(
            !leftover_tmp,
            "no .tmp file should survive a successful write"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn list_and_remove_work_across_many_models() {
        let dir = temp_store_dir("list-remove");
        let store = OciStore::open(&dir).unwrap();
        for i in 0..5 {
            store
                .tag(
                    desc_with_ref("unused"),
                    &format!("docker.io/ai/model-{i}:latest"),
                )
                .unwrap();
        }

        let images = store.list().unwrap();
        assert_eq!(images.len(), 5);

        store.remove("docker.io/ai/model-2:latest").unwrap();
        let images = store.list().unwrap();
        assert_eq!(images.len(), 4);
        assert!(!images
            .iter()
            .any(|i| i.reference == "docker.io/ai/model-2:latest"));

        assert!(store.remove("docker.io/ai/model-2:latest").is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Regression test: one unreadable directory under manifests/ must
    /// not hide every other model from `list`.
    #[test]
    #[cfg(unix)]
    fn list_skips_an_unreadable_subtree() {
        use std::os::unix::fs::PermissionsExt;

        let dir = temp_store_dir("unreadable-subtree");
        let store = OciStore::open(&dir).unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/ok:latest")
            .unwrap();

        let blocked = dir.join("manifests").join("unreadable");
        std::fs::create_dir_all(&blocked).unwrap();
        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o0)).unwrap();

        let images = store.list().unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].reference, "docker.io/ai/ok:latest");

        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Concurrent writers of *distinct* references must never lose an
    /// entry — the whole point of one file per model is that there's no
    /// shared read-modify-write cycle left for them to race on at all,
    /// unlike the old shared index.json (see this repo's git history).
    #[test]
    fn concurrent_tag_calls_across_distinct_refs_lose_nothing() {
        let dir = temp_store_dir("concurrent");
        let store = std::sync::Arc::new(OciStore::open(&dir).unwrap());

        let handles: Vec<_> = (0..25)
            .map(|i| {
                let store = store.clone();
                std::thread::spawn(move || {
                    store
                        .tag(
                            desc_with_ref("unused"),
                            &format!("docker.io/ai/model-{i}:latest"),
                        )
                        .unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        let images = store.list().unwrap();
        assert_eq!(images.len(), 25);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Regression test: two concurrent writers of the *same* reference
    /// must each produce a valid, parsable file — never a truncated or
    /// interleaved one from racing on a shared temp file name.
    #[test]
    fn concurrent_writes_to_the_same_ref_never_corrupt_it() {
        let dir = temp_store_dir("concurrent-same-ref");
        let store = std::sync::Arc::new(OciStore::open(&dir).unwrap());

        let handles: Vec<_> = (0..25)
            .map(|i| {
                let store = store.clone();
                std::thread::spawn(move || {
                    let mut desc = desc_with_ref("unused");
                    desc.digest = format!("sha256:{i:064x}");
                    store.tag(desc, "docker.io/ai/same:latest").unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        // Whichever writer's rename won last, the result must be one
        // complete, valid entry — not a parse failure from interleaved
        // bytes.
        assert!(store.find("docker.io/ai/same:latest").is_ok());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Regression test for a real bug: `Path::with_extension("tmp")`
    /// replaces whatever follows the last '.' in the file name — for a
    /// tag like "0.8b" that turns the temp path into ".../0.tmp",
    /// clobbering another tag's temp file (e.g. "0.5b" would collide on
    /// the same ".../0.tmp"). write_ref must append ".tmp" as a suffix
    /// instead.
    #[test]
    fn tag_with_a_dot_does_not_collide_with_a_different_tag() {
        let dir = temp_store_dir("dotted-tag");
        let store = OciStore::open(&dir).unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/x:0.8b")
            .unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/x:0.5b")
            .unwrap();

        let images = store.list().unwrap();
        assert_eq!(images.len(), 2, "distinct dotted tags must not collide");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Regression test: an empty tag ("repo:") must not clobber the
    /// repo's own directory, or every subsequent tag of that repo would
    /// fail.
    #[test]
    fn tag_with_an_empty_tag_does_not_break_other_tags() {
        let dir = temp_store_dir("empty-tag");
        let store = OciStore::open(&dir).unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/x:")
            .unwrap();
        store
            .tag(desc_with_ref("unused"), "docker.io/ai/x:latest")
            .unwrap();

        assert!(store.find("docker.io/ai/x:latest").is_ok());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A corrupt (present but unparsable) ref file must not look like a
    /// typo — `find` should surface the parse error, not "not found".
    #[test]
    fn find_distinguishes_a_corrupt_ref_from_a_missing_one() {
        let dir = temp_store_dir("corrupt-ref");
        let store = OciStore::open(&dir).unwrap();
        let path = store.ref_path("docker.io/ai/broken:latest");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not json").unwrap();

        let err = store.find("docker.io/ai/broken:latest").unwrap_err();
        assert!(!err.to_string().contains("not found"), "got: {err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `rm` is the way out of a corrupt pointer: the current path names
    /// exactly one reference, so an unparsable file there is its own.
    #[test]
    fn corrupt_current_pointer_can_be_removed() {
        let dir = temp_store_dir("corrupt-remove");
        let store = OciStore::open(&dir).unwrap();
        let reference = "docker.io/ai/broken:latest";
        let path = store.ref_path(reference);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not json").unwrap();

        assert_eq!(store.remove(reference).unwrap(), reference);
        assert!(!path.exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Another reference's old pointer can make this reference's legacy
    /// path a directory; that is absence, not a broken store.
    #[test]
    fn find_ignores_a_legacy_directory_of_another_reference() {
        let dir = temp_store_dir("find-legacy-dir");
        let store = OciStore::open(&dir).unwrap();
        let nested = "reg.example/ns/model/sub:t";
        let legacy = store.legacy_ref_path(nested);
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(&legacy, serde_json::to_vec(&desc_with_ref(nested)).unwrap()).unwrap();

        let err = store.find("reg.example/ns/model:sub").unwrap_err();
        assert!(err.downcast_ref::<NotFound>().is_some(), "got: {err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn remove_if_digest_removes_matching_and_preserves_replaced_ref() {
        let dir = temp_store_dir("remove-if-digest");
        let store = OciStore::open(&dir).unwrap();
        let reference = "docker.io/ai/target:v1";

        let bad_desc = store
            .write_blob("application/vnd.oci.image.manifest.v1+json", b"bad")
            .unwrap();
        let good_desc = store
            .write_blob("application/vnd.oci.image.manifest.v1+json", b"good")
            .unwrap();
        assert_ne!(bad_desc.digest, good_desc.digest);

        // 1. Normal rollback: matching digest (case-insensitive) is removed.
        store.tag(bad_desc.clone(), reference).unwrap();
        assert!(store
            .remove_if_digest(reference, &bad_desc.digest.to_ascii_uppercase())
            .unwrap());
        assert!(store.find(reference).is_err());

        // 2. Already absent: returns Ok(false) cleanly.
        assert!(!store.remove_if_digest(reference, &bad_desc.digest).unwrap());

        // 3. Replaced by a different digest: preserved untouched.
        store.tag(good_desc.clone(), reference).unwrap();
        assert!(!store.remove_if_digest(reference, &bad_desc.digest).unwrap());
        assert_eq!(store.find(reference).unwrap().digest, good_desc.digest);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn remove_if_digest_and_concurrent_retag_never_lose_replacement() {
        let dir = temp_store_dir("remove-if-digest-race");
        let store = OciStore::open(&dir).unwrap();
        let reference = "docker.io/ai/raced:latest";

        let bad_desc = store
            .write_blob("application/vnd.oci.image.manifest.v1+json", b"bad-race")
            .unwrap();
        let good_desc = store
            .write_blob("application/vnd.oci.image.manifest.v1+json", b"good-race")
            .unwrap();

        // Repeatedly race `remove_if_digest(reference, bad)` against `tag(good, reference)`
        // from two OS threads starting on a barrier. Under `<root>/.ref.lock`, whichever
        // order wins must leave `reference` pointing at `good_desc` — never deleted.
        for _ in 0..40 {
            store.tag(bad_desc.clone(), reference).unwrap();
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b1 = std::sync::Arc::clone(&barrier);
            let dir_remove = dir.clone();
            let bad_digest = bad_desc.digest.clone();
            let remover = std::thread::spawn(move || {
                let s = OciStore::open(&dir_remove).unwrap();
                b1.wait();
                s.remove_if_digest(reference, &bad_digest).unwrap()
            });

            let b2 = std::sync::Arc::clone(&barrier);
            let dir_tag = dir.clone();
            let good_clone = good_desc.clone();
            let tagger = std::thread::spawn(move || {
                let s = OciStore::open(&dir_tag).unwrap();
                b2.wait();
                s.tag(good_clone, reference).unwrap();
            });

            let _ = remover.join().unwrap();
            tagger.join().unwrap();

            let found = store
                .find(reference)
                .expect("concurrent replacement must not be deleted by stale rollback");
            assert_eq!(found.digest, good_desc.digest);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
