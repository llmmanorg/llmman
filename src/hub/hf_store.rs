//! The Hugging Face view's sidecar: repository settings, which tags are git
//! tags rather than branches, and a cache of git blob ids by content digest.
//! All of it is derived or defaulted when absent: commits, refs and file
//! trees come from the ModelPack manifests (docs/hub.md, "Hugging Face view").

use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha1::Digest as _;

use super::names;
use crate::storage::gc::ignore_not_found;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMeta {
    /// The id as the creator spelled it (the OCI name is its lowercase form).
    pub id: String,
    pub created: String,
    #[serde(default)]
    pub private: bool,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub branches: Vec<String>,
}

pub struct HfStore {
    dir: PathBuf,
}

impl HfStore {
    pub fn new(hub_dir: &Path) -> HfStore {
        HfStore {
            dir: hub_dir.join("hf"),
        }
    }

    fn repo_dir(&self, repo: &str) -> Option<PathBuf> {
        names::repo_dir(&self.dir, repo)
    }

    pub fn meta(&self, repo: &str) -> Option<RepoMeta> {
        let p = self.repo_dir(repo)?.join("meta.json");
        serde_json::from_slice(&std::fs::read(p).ok()?).ok()
    }

    pub fn save_meta(&self, repo: &str, meta: &RepoMeta) -> std::io::Result<()> {
        let dir = self
            .repo_dir(repo)
            .ok_or_else(|| std::io::Error::other("invalid repository name"))?;
        std::fs::create_dir_all(&dir)?;
        crate::fsutil::write_atomic(&dir.join("meta.json"), &serde_json::to_vec_pretty(meta)?)
    }

    /// Removes the settings of `repo`; none to remove is success.
    pub fn delete(&self, repo: &str) -> std::io::Result<()> {
        let Some(d) = self.repo_dir(repo) else {
            return Ok(());
        };
        ignore_not_found(std::fs::remove_dir_all(d)).map(|_| ())
    }

    /// Moves the settings of `from` to `to`; none to move is success.
    pub fn move_to(&self, from: &str, to: &str) -> std::io::Result<()> {
        let (Some(a), Some(b)) = (self.repo_dir(from), self.repo_dir(to)) else {
            return Ok(());
        };
        ignore_not_found(std::fs::rename(a, b)).map(|_| ())
    }

    fn oid_path(&self, sha256_hex: &str) -> PathBuf {
        self.dir.join("oids").join(sha256_hex)
    }

    /// The git blob id (`git hash-object`) of the content with this sha256, cached.
    pub fn git_oid(
        &self,
        sha256_hex: &str,
        file: &mut std::fs::File,
        size: u64,
    ) -> std::io::Result<String> {
        if let Ok(v) = std::fs::read_to_string(self.oid_path(sha256_hex)) {
            if v.len() == 40 {
                return Ok(v);
            }
        }
        let oid = git_blob_oid(file, size)?;
        let _ = std::fs::create_dir_all(self.dir.join("oids"));
        let _ = std::fs::write(self.oid_path(sha256_hex), &oid);
        Ok(oid)
    }
}

/// `sha1("blob <len>\0" + bytes)`, streamed.
pub fn git_blob_oid(reader: &mut impl Read, size: u64) -> std::io::Result<String> {
    let mut h = sha1::Sha1::new();
    h.update(format!("blob {size}\0").as_bytes());
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

pub fn git_oid_of_bytes(data: &[u8]) -> String {
    let mut h = sha1::Sha1::new();
    h.update(format!("blob {}\0", data.len()).as_bytes());
    h.update(data);
    hex::encode(h.finalize())
}

/// The text of a git-lfs pointer file for a content digest.
pub fn lfs_pointer(sha256_hex: &str, size: u64) -> String {
    format!("version https://git-lfs.github.com/spec/v1\noid sha256:{sha256_hex}\nsize {size}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_oids_match_git() {
        // `printf 'hello\n' | git hash-object --stdin`
        assert_eq!(
            git_oid_of_bytes(b"hello\n"),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
        assert_eq!(
            git_oid_of_bytes(b""),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        let mut r: &[u8] = b"hello\n";
        assert_eq!(
            git_blob_oid(&mut r, 6).unwrap(),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
        assert_eq!(lfs_pointer(&"a".repeat(64), 41).len(), 127);
    }
}
