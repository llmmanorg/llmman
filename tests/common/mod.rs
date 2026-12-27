//! Fixtures the CLI, hub and ssh integration tests share.

#![allow(dead_code)]

use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};

pub fn llmman() -> Command {
    Command::new(env!("CARGO_BIN_EXE_llmman"))
}

pub fn llmman_with_store(home: &Path, store: &Path) -> Command {
    let mut cmd = llmman();
    cmd.env("LLMMAN_MODELS", store)
        .env("HOME", home)
        .env("USERPROFILE", home);
    cmd
}

/// Everything a finished process wrote, stdout then stderr.
pub fn text(o: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

pub fn sha(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// `n` deterministic pseudo-random bytes.
pub fn prng(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n + 8);
    while out.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.truncate(n);
    out
}

/// A valid safetensors file with one `U8` tensor of `n` pseudo-random bytes.
pub fn safetensors(seed: u64, n: usize) -> Vec<u8> {
    let mut hdr =
        serde_json::json!({ "w": { "dtype": "U8", "shape": [n], "data_offsets": [0, n] } })
            .to_string()
            .into_bytes();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(b' ');
    }
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend(hdr);
    out.extend(prng(seed, n));
    out
}

/// A valid GGUF: one string key per `(key, value)` and one F32 tensor holding `tensor` (a multiple of 4 bytes).
pub fn gguf(strings: &[(&str, &str)], tensor: &[u8]) -> Vec<u8> {
    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&((strings.len() + 1) as u64).to_le_bytes());
    for (k, v) in std::iter::once(&("general.architecture", "llama")).chain(strings) {
        s(&mut out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        s(&mut out, v);
    }
    s(&mut out, "w");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&((tensor.len() / 4) as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(tensor);
    out
}

/// How a synthetic layer is compressed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Compression {
    None,
    Gzip,
    Zstd,
}

/// A tar of `files`, with fixed times and owners so equal input gives equal bytes.
pub fn tar_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut b = tar::Builder::new(Vec::new());
    for (name, data) in files {
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(0o644);
        h.set_mtime(0);
        h.set_uid(0);
        h.set_gid(0);
        h.set_cksum();
        b.append_data(&mut h, name, *data).unwrap();
    }
    b.into_inner().unwrap()
}

pub fn compress(tar: &[u8], c: Compression) -> Vec<u8> {
    use std::io::Write;
    match c {
        Compression::None => tar.to_vec(),
        Compression::Gzip => {
            let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            e.write_all(tar).unwrap();
            e.finish().unwrap()
        }
        Compression::Zstd => zstd::stream::encode_all(tar, 1).unwrap(),
    }
}

/// One blob of a synthetic image: its media type, bytes and digest.
#[derive(Clone)]
pub struct Blob {
    pub media_type: String,
    pub bytes: Vec<u8>,
}

impl Blob {
    pub fn digest(&self) -> String {
        format!("sha256:{}", sha(&self.bytes))
    }
    pub fn descriptor(&self) -> serde_json::Value {
        serde_json::json!({ "mediaType": self.media_type, "digest": self.digest(), "size": self.bytes.len() })
    }
}

/// A valid single-platform image: a config naming the uncompressed layer digests, the layers
/// as tar (plain, gzip or zstd) built in process, and the manifest over them.
pub struct SynthImage {
    pub config: Blob,
    pub layers: Vec<Blob>,
    pub manifest: Vec<u8>,
    pub manifest_type: String,
    pub arch: String,
}

pub fn synth_image(
    docker: bool,
    compression: Compression,
    arch: &str,
    layers: &[Vec<(&str, Vec<u8>)>],
) -> SynthImage {
    let mut blobs = Vec::new();
    let mut diff_ids = Vec::new();
    for files in layers {
        let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, d)| (*n, d.as_slice())).collect();
        let tar = tar_of(&refs);
        diff_ids.push(format!("sha256:{}", sha(&tar)));
        let media_type = match (docker, compression) {
            (true, Compression::Gzip) => "application/vnd.docker.image.rootfs.diff.tar.gzip",
            (true, Compression::None) => "application/vnd.docker.image.rootfs.diff.tar",
            (false, Compression::None) => "application/vnd.oci.image.layer.v1.tar",
            (false, Compression::Gzip) => "application/vnd.oci.image.layer.v1.tar+gzip",
            (false, Compression::Zstd) => "application/vnd.oci.image.layer.v1.tar+zstd",
            (true, Compression::Zstd) => panic!("docker schema 2 has no zstd layer"),
        };
        blobs.push(Blob {
            media_type: media_type.to_string(),
            bytes: compress(&tar, compression),
        });
    }
    let config = Blob {
        media_type: if docker {
            "application/vnd.docker.container.image.v1+json"
        } else {
            "application/vnd.oci.image.config.v1+json"
        }
        .to_string(),
        bytes: serde_json::to_vec(&serde_json::json!({
            "architecture": arch, "os": "linux", "config": {},
            "rootfs": { "type": "layers", "diff_ids": diff_ids },
        }))
        .unwrap(),
    };
    let manifest_type = if docker {
        "application/vnd.docker.distribution.manifest.v2+json"
    } else {
        "application/vnd.oci.image.manifest.v1+json"
    };
    let manifest = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2, "mediaType": manifest_type,
        "config": config.descriptor(),
        "layers": blobs.iter().map(Blob::descriptor).collect::<Vec<_>>(),
    }))
    .unwrap();
    SynthImage {
        config,
        layers: blobs,
        manifest,
        manifest_type: manifest_type.to_string(),
        arch: arch.to_string(),
    }
}

impl SynthImage {
    pub fn digest(&self) -> String {
        format!("sha256:{}", sha(&self.manifest))
    }
}

/// An index (OCI) or manifest list (Docker) over images, one platform each.
pub fn synth_index(docker: bool, images: &[&SynthImage]) -> (Vec<u8>, String) {
    let media_type = if docker {
        "application/vnd.docker.distribution.manifest.list.v2+json"
    } else {
        "application/vnd.oci.image.index.v1+json"
    };
    let manifests: Vec<_> = images
        .iter()
        .map(|i| {
            serde_json::json!({
                "mediaType": i.manifest_type, "digest": i.digest(), "size": i.manifest.len(),
                "platform": { "architecture": i.arch, "os": "linux" },
            })
        })
        .collect();
    (
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 2, "mediaType": media_type, "manifests": manifests,
        }))
        .unwrap(),
        media_type.to_string(),
    )
}

impl SynthImage {
    /// Stores the image in an llmman store under `reference`, as `llmman pull` of an image would.
    pub fn store_in(
        &self,
        store: &llmman::storage::OciStore,
        reference: &str,
    ) -> llmman::storage::oci::Descriptor {
        for b in std::iter::once(&self.config).chain(&self.layers) {
            let d = store.write_blob(&b.media_type, &b.bytes).unwrap();
            assert_eq!(d.digest, b.digest());
        }
        let d = store
            .write_blob(&self.manifest_type, &self.manifest)
            .unwrap();
        assert_eq!(d.digest, self.digest());
        store.tag(d.clone(), reference).unwrap();
        d
    }
}
