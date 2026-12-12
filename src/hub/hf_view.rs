//! The Hugging Face view of the ModelPack store: a revision is a manifest, its files are the
//! layers carrying a file path (or one opaque `layer-<12 hex>` file, never unpacked), and its
//! commit id is the first 40 hex digits of the manifest digest (docs/hub.md).

use std::collections::BTreeMap;

use super::names;
use super::registry::{parse_manifest, Hub, ManifestInfo, ARTIFACT_SCAN, MT_OCI_MANIFEST};
use super::sign::SIGNATURE_MEDIA_TYPE;
use super::store::digest_hex;
use crate::hf::oci::{ANNOTATION_FILEPATH, ANNOTATION_TITLE};
use crate::storage::oci::Descriptor;

/// Files above this size are LFS objects; below it, text-like files are regular.
pub const LFS_THRESHOLD: u64 = 10 << 20;

const LFS_EXTENSIONS: &[&str] = &[
    "safetensors",
    "gguf",
    "ggml",
    "bin",
    "pt",
    "pth",
    "onnx",
    "h5",
    "ckpt",
    "msgpack",
    "npy",
    "npz",
    "zip",
    "tar",
    "gz",
    "tgz",
    "zst",
    "parquet",
    "arrow",
    "ot",
    "pkl",
    "pickle",
    "tflite",
    "mlmodel",
    "engine",
    "trt",
    "xz",
    "7z",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "mp3",
    "wav",
    "mp4",
    "flac",
    "ogg",
    "wasm",
    "so",
    "dylib",
    "dll",
];

pub fn is_lfs(path: &str, size: u64) -> bool {
    if size > LFS_THRESHOLD {
        return true;
    }
    let ext = path
        .rsplit('/')
        .next()
        .and_then(|f| f.rsplit_once('.'))
        .map(|(_, e)| e.to_ascii_lowercase());
    ext.is_some_and(|e| LFS_EXTENSIONS.contains(&e.as_str()))
}

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub media_type: String,
}

impl FileEntry {
    pub fn lfs(&self) -> bool {
        is_lfs(&self.path, self.size)
    }
    pub fn digest(&self) -> String {
        format!("sha256:{}", self.sha256)
    }
}

#[derive(Debug, Clone)]
pub struct Revision {
    pub sha: String,
    pub digest: String,
    pub info: ManifestInfo,
}

pub fn commit_sha(manifest_digest: &str) -> String {
    manifest_digest.trim_start_matches("sha256:")[..40].to_string()
}

pub fn is_commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn opaque_name(l: &Descriptor) -> String {
    let ext = if l.media_type.contains("gzip") {
        ".tar.gz"
    } else if l.media_type.contains("zstd") {
        ".tar.zst"
    } else if l.media_type.contains("tar") {
        ".tar"
    } else {
        ""
    };
    format!(
        "layer-{}{ext}",
        &l.digest.trim_start_matches("sha256:")[..12]
    )
}

/// The files of a manifest, by path.
pub fn files_of(info: &ManifestInfo) -> Vec<FileEntry> {
    let mut seen: BTreeMap<String, FileEntry> = BTreeMap::new();
    for l in &info.layers {
        let Some(sha) = digest_hex(&l.digest) else {
            continue;
        };
        let name = [ANNOTATION_FILEPATH, ANNOTATION_TITLE]
            .iter()
            .find_map(|k| l.annotations.as_ref().and_then(|a| a.get(*k)))
            .filter(|n| names::valid_file_path(n))
            .cloned()
            .unwrap_or_else(|| opaque_name(l));
        seen.entry(name.clone()).or_insert(FileEntry {
            path: name,
            size: l.size,
            sha256: sha.to_string(),
            media_type: l.media_type.clone(),
        });
    }
    seen.into_values().collect()
}

/// Whether every layer of a manifest is a file of its Hugging Face view: two layers that share a
/// path show as one file, and a commit built on that view would drop the other.
pub fn is_lossless(info: &ManifestInfo) -> bool {
    files_of(info).len()
        == info
            .layers
            .iter()
            .filter(|l| digest_hex(&l.digest).is_some())
            .count()
}

/// Whether a manifest is a model revision, not a signature or scan artifact.
fn is_revision(info: &ManifestInfo) -> bool {
    !info.is_index
        && super::image::classify(info) != super::image::Kind::Image
        && info.subject.is_none()
        && info.artifact_type.as_deref() != Some(ARTIFACT_SCAN)
        && !info
            .layers
            .iter()
            .any(|l| l.media_type == SIGNATURE_MEDIA_TYPE)
}

/// `(branches, tags)` with the revision each names.
pub type RefList = (Vec<(String, Revision)>, Vec<(String, Revision)>);

impl Hub {
    fn revision_of(&self, digest: &str) -> Option<Revision> {
        let raw = self.store.oci.read_blob(digest).ok()?;
        let info = parse_manifest(&raw, None).ok()?;
        is_revision(&info).then(|| Revision {
            sha: commit_sha(digest),
            digest: digest.to_string(),
            info,
        })
    }

    /// A branch, git tag, 40-hex commit or `refs/heads|tags/..` name to a revision.
    pub fn hf_revision(&self, repo: &str, rev: &str) -> Option<Revision> {
        let rev = rev
            .strip_prefix("refs/heads/")
            .or_else(|| rev.strip_prefix("refs/tags/"))
            .unwrap_or(rev);
        if is_commit_sha(rev) {
            let prefix = format!("sha256:{rev}");
            let d = self
                .repos
                .manifests(repo)
                .into_iter()
                .find(|d| d.starts_with(&prefix))?;
            return self.revision_of(&d);
        }
        if !names::valid_tag(rev) {
            return None;
        }
        if self.quarantined(repo, rev) {
            return None;
        }
        if let Some(d) = self.resolve_tag(repo, rev) {
            return self.revision_of(&d.digest);
        }
        if rev == "main" {
            if let Some(d) = self.resolve_tag(repo, "latest") {
                return self.revision_of(&d.digest);
            }
            let tags = self.tag_digests(repo);
            return tags
                .into_iter()
                .find_map(|(_, d)| self.revision_of(&d.digest));
        }
        None
    }

    /// Whether the Hugging Face API leaves `repo` out: it holds tags, and every one of them
    /// is a container image, an index or an artifact, so there is no revision to show.
    pub fn hf_hidden(&self, repo: &str) -> bool {
        let tags = self.tag_digests(repo);
        let tagged = tags
            .iter()
            .any(|(n, _)| super::sign::signed_digest(n).is_none() && !n.starts_with("sha256-"));
        tagged && {
            let (b, t) = self.hf_refs(repo);
            b.is_empty() && t.is_empty()
        }
    }

    /// `(branches, tags)`: git tags are the names the Hugging Face side recorded as such.
    pub fn hf_refs(&self, repo: &str) -> RefList {
        let git_tags = self.hf.meta(repo).map(|m| m.tags).unwrap_or_default();
        let (mut branches, mut tags) = (Vec::new(), Vec::new());
        for (name, d) in self.tag_digests(repo) {
            if super::sign::signed_digest(&name).is_some() || name.starts_with("sha256-") {
                continue;
            }
            let Some(rev) = self.revision_of(&d.digest) else {
                continue;
            };
            if git_tags.contains(&name) {
                tags.push((name, rev));
            } else {
                branches.push((name, rev));
            }
        }
        (branches, tags)
    }

    /// The manifest, config and layers of a new revision of `files` in the OCI repository `repo`
    /// (the Hugging Face id is `repo_id`), ready to publish.
    pub fn hf_build_manifest(
        &self,
        repo: &str,
        repo_id: &str,
        files: &BTreeMap<String, FileEntry>,
        parent: Option<&Revision>,
        message: &str,
        author: &str,
    ) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        use crate::hf::oci::{cncf_manifest_parts, ModelMeta};
        let layers: Vec<crate::hf::oci::Descriptor> = files
            .values()
            .map(|f| crate::hf::oci::Descriptor {
                media_type: if f.media_type.is_empty() {
                    crate::sources::classify_file(&f.path).to_string()
                } else {
                    f.media_type.clone()
                },
                digest: f.digest(),
                size: f.size as i64,
                annotations: Some(BTreeMap::from([
                    (ANNOTATION_FILEPATH.to_string(), f.path.clone()),
                    (ANNOTATION_TITLE.to_string(), f.path.clone()),
                ])),
                ..Default::default()
            })
            .collect();
        let meta = ModelMeta {
            format: crate::modelpack::weight_format(files.keys().map(String::as_str))
                .unwrap_or_default()
                .to_string(),
            ..Default::default()
        };
        let mut extra = BTreeMap::new();
        if let Some(p) = parent {
            extra.insert(super::registry::ANN_PARENT.to_string(), p.digest.clone());
        }
        if !message.is_empty() {
            extra.insert(
                super::registry::ANN_MESSAGE.to_string(),
                message.chars().take(2000).collect(),
            );
        }
        extra.insert(
            "org.opencontainers.image.created".to_string(),
            chrono::Utc::now().to_rfc3339(),
        );
        if !author.is_empty() {
            extra.insert(
                "org.opencontainers.image.authors".to_string(),
                author.to_string(),
            );
        }
        let (cfg, mut manifest) = cncf_manifest_parts(&meta, repo_id, "", "", layers, extra)?;
        let cfg_blob = self
            .store
            .put_small(&cfg)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        self.link_blob(repo, digest_hex(&cfg_blob.digest).unwrap())
            .map_err(|e| anyhow::anyhow!("{}", e.message))?;
        manifest.config = crate::hf::oci::Descriptor {
            media_type: crate::hf::oci::MEDIA_TYPE_MODEL_CONFIG.to_string(),
            digest: cfg_blob.digest,
            size: cfg_blob.size as i64,
            ..Default::default()
        };
        let _ = MT_OCI_MANIFEST;
        Ok((cfg, serde_json::to_vec(&manifest)?))
    }
}

/// Directory prefixes of `path`, shortest first (`a/b/c.txt` gives `a`, `a/b`).
pub fn parents_of(path: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = path[at..].find('/') {
        out.push(path[..at + i].to_string());
        at += i + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfs_classification_and_parents() {
        assert!(is_lfs("model.safetensors", 10));
        assert!(is_lfs("README.md", LFS_THRESHOLD + 1));
        assert!(!is_lfs("config.json", 100));
        assert!(!is_lfs("README.md", 100));
        assert!(is_lfs("a/b/Model.GGUF", 5));
        assert_eq!(parents_of("a/b/c.txt"), vec!["a", "a/b"]);
        assert!(parents_of("c.txt").is_empty());
        assert!(is_commit_sha(&"a".repeat(40)));
        assert!(!is_commit_sha("main"));
        assert_eq!(commit_sha(&format!("sha256:{}", "ab".repeat(32))).len(), 40);
    }

    #[test]
    fn opaque_layers_get_stable_names() {
        let l = Descriptor {
            media_type: "application/vnd.oci.image.layer.v1.tar+gzip".into(),
            digest: format!("sha256:{}", "c".repeat(64)),
            size: 3,
            annotations: None,
        };
        assert_eq!(opaque_name(&l), format!("layer-{}.tar.gz", "c".repeat(12)));
    }
}
