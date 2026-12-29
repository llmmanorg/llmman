//! The model graph that moves: building the offer from a local store, reading
//! and validating an offer from the other end, and finishing a received model
//! (blobs checked, manifests written, signature tags merged, the tag last).

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use super::proto::{self, kind, AuxTag, Frame, Node, Offer, RemoteError};
use crate::hub::sign;
use crate::hub::store::{digest_hex, sha256_digest};
use crate::storage::oci::{Descriptor, OciStore};

/// Blobs at most this big travel inside the offer (configs, signature payloads,
/// small tokenizer files), so the receiver can judge the model before any
/// weights move.
pub const INLINE_MAX: u64 = 64 << 10;
pub const INLINE_TOTAL_MAX: u64 = 8 << 20;
pub const MAX_MANIFEST: u64 = 4 << 20;
pub const MAX_MANIFEST_TOTAL: u64 = 64 << 20;
pub const MAX_MANIFESTS: usize = 1024;
pub const MAX_BLOBS: usize = 50_000;
pub const MAX_AUX: usize = 256;
const MAX_DEPTH: u32 = 8;

pub fn is_sha256_digest(d: &str) -> bool {
    digest_hex(d).is_some()
}

pub fn hex_of(d: &str) -> &str {
    d.strip_prefix("sha256:").unwrap_or(d)
}

/// What the sender holds for one model, ready to send.
pub struct Built {
    pub offer: Offer,
    pub manifests: Vec<Vec<u8>>,
    pub inline: Vec<Vec<u8>>,
}

fn node_of(d: &serde_json::Value, what: &str) -> Result<Node> {
    let digest = d
        .get("digest")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("{what} has no digest"))?;
    if !is_sha256_digest(digest) {
        bail!("{what} has an unsupported digest {digest:?} (only sha256 is transferred)");
    }
    Ok(Node {
        digest: digest.to_string(),
        size: d.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
        media_type: d
            .get("mediaType")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
    })
}

/// What a manifest blob points at.
pub enum Children {
    Index(Vec<Node>),
    Image(Vec<Node>),
}

pub fn children_of(raw: &[u8]) -> Result<Children> {
    let v: serde_json::Value = serde_json::from_slice(raw).context("parse manifest")?;
    if let Some(list) = v
        .get("manifests")
        .and_then(|m| m.as_array())
        .filter(|l| !l.is_empty())
    {
        if v.get("config").is_some() || v.get("layers").is_some() {
            bail!("a manifest that is both an index and an image");
        }
        let mut out = Vec::new();
        for d in list {
            out.push(node_of(d, "an index entry")?);
        }
        return Ok(Children::Index(out));
    }
    let mut out = Vec::new();
    if let Some(c) = v.get("config") {
        out.push(node_of(c, "the config")?);
    }
    if let Some(layers) = v.get("layers").and_then(|l| l.as_array()) {
        for l in layers {
            out.push(node_of(l, "a layer")?);
        }
    }
    if out.is_empty() {
        bail!("not an image manifest or index (no config, layers or manifests)");
    }
    Ok(Children::Image(out))
}

fn blob_file(store: &OciStore, digest: &str) -> Result<std::path::PathBuf> {
    store.blob_path(digest)
}

fn present_with_size(store: &OciStore, node: &Node) -> bool {
    blob_file(store, &node.digest)
        .ok()
        .is_some_and(|p| crate::hf::oci::is_reusable_blob(&p, node.size))
}

/// Walks the graph under the stored reference `stored` and records every
/// manifest and blob, the cosign signature tags that belong to it, and the
/// blobs small enough to inline. `reference` is the name the receiver stores
/// the model under.
pub fn build_offer(store: &OciStore, stored: &str, reference: &str) -> Result<Built> {
    let root = store.find(stored)?;
    if !is_sha256_digest(&root.digest) {
        bail!("{stored} has an unsupported digest {}", root.digest);
    }
    let mut b = Walk {
        store,
        manifests: Vec::new(),
        manifest_bytes: Vec::new(),
        blobs: Vec::new(),
        seen: HashSet::new(),
        absent: Vec::new(),
    };
    b.manifest(
        &Node {
            digest: root.digest.clone(),
            size: root.size,
            media_type: root.media_type.clone(),
        },
        0,
    )
    .with_context(|| format!("read {stored} from the local store"))?;

    let repo = crate::storage::repo_name(stored).to_string();
    let mut aux = Vec::new();
    let roots: Vec<String> = b.manifests.iter().map(|m| m.digest.clone()).collect();
    for d in roots {
        let tag = sign::signature_tag(&d);
        let Some(desc) = store.find_exact(&format!("{repo}:{tag}"))? else {
            continue;
        };
        if aux.len() >= MAX_AUX || !is_sha256_digest(&desc.digest) {
            continue;
        }
        b.manifest(
            &Node {
                digest: desc.digest.clone(),
                size: desc.size,
                media_type: desc.media_type.clone(),
            },
            1,
        )
        .with_context(|| format!("read signature {tag}"))?;
        aux.push(AuxTag {
            tag,
            digest: desc.digest,
        });
    }

    let mut inline_names = Vec::new();
    let mut inline_bytes = Vec::new();
    let mut total = 0u64;
    // Signature payloads first: the receiver checks policy on them before any blob moves.
    let is_sig = |n: &&Node| n.media_type == sign::SIGNATURE_MEDIA_TYPE;
    for n in b
        .blobs
        .iter()
        .filter(is_sig)
        .chain(b.blobs.iter().filter(|n| !is_sig(n)))
    {
        if n.size > INLINE_MAX || total + n.size > INLINE_TOTAL_MAX {
            continue;
        }
        let bytes = store
            .read_blob(&n.digest)
            .with_context(|| format!("read blob {}", n.digest))?;
        if bytes.len() as u64 != n.size {
            bail!(
                "blob {} is {} bytes, its manifest says {}",
                n.digest,
                bytes.len(),
                n.size
            );
        }
        total += n.size;
        inline_names.push(n.digest.clone());
        inline_bytes.push(bytes);
    }
    let offer = Offer {
        reference: reference.to_string(),
        root: root.digest.clone(),
        root_media_type: root.media_type.clone(),
        manifests: b.manifests,
        blobs: b.blobs,
        inline: inline_names,
        aux,
        absent: b.absent,
    };
    Ok(Built {
        offer,
        manifests: b.manifest_bytes,
        inline: inline_bytes,
    })
}

struct Walk<'a> {
    store: &'a OciStore,
    manifests: Vec<Node>,
    manifest_bytes: Vec<Vec<u8>>,
    blobs: Vec<Node>,
    seen: HashSet<String>,
    absent: Vec<String>,
}

impl Walk<'_> {
    fn manifest(&mut self, node: &Node, depth: u32) -> Result<()> {
        if depth > MAX_DEPTH {
            bail!("image index nested too deeply");
        }
        if !self.seen.insert(node.digest.clone()) {
            return Ok(());
        }
        let raw = self.store.read_blob(&node.digest)?;
        if raw.len() as u64 > MAX_MANIFEST {
            bail!(
                "manifest {} is larger than {MAX_MANIFEST} bytes",
                node.digest
            );
        }
        if self.manifests.len() >= MAX_MANIFESTS {
            bail!("more than {MAX_MANIFESTS} manifests in one model");
        }
        let children = children_of(&raw).with_context(|| format!("manifest {}", node.digest))?;
        self.manifests.push(Node {
            digest: node.digest.clone(),
            size: raw.len() as u64,
            media_type: node.media_type.clone(),
        });
        self.manifest_bytes.push(raw);
        match children {
            Children::Index(list) => {
                for c in list {
                    if blob_file(self.store, &c.digest).is_ok_and(|p| p.is_file()) {
                        self.manifest(&c, depth + 1)?;
                    } else if self.seen.insert(c.digest.clone()) {
                        self.absent.push(c.digest);
                    }
                }
            }
            Children::Image(list) => {
                for c in list {
                    if !self.seen.insert(c.digest.clone()) {
                        continue;
                    }
                    if !present_with_size(self.store, &c) {
                        bail!(
                            "blob {} ({} bytes) is missing or the wrong size in the local store; \
                             the model is incomplete",
                            c.digest,
                            c.size
                        );
                    }
                    if self.blobs.len() >= MAX_BLOBS {
                        bail!("more than {MAX_BLOBS} blobs in one model");
                    }
                    self.blobs.push(c);
                }
            }
        }
        Ok(())
    }
}

pub fn write_offer<W: Write + ?Sized>(w: &mut W, built: &Built) -> std::io::Result<()> {
    proto::send(w, &Frame::json(kind::OFFER, &built.offer))?;
    for m in &built.manifests {
        proto::write_frame(w, kind::MANIFEST, m)?;
    }
    for b in &built.inline {
        proto::write_frame(w, kind::INLINE, b)?;
    }
    proto::write_frame(w, kind::OFFER_END, &[])
}

/// An offer from the other end, with its bytes, every claim in it checked.
pub struct Received {
    pub offer: Offer,
    pub manifests: Vec<Vec<u8>>,
    pub inline: HashMap<String, Vec<u8>>,
}

fn bad(msg: impl Into<String>) -> anyhow::Error {
    anyhow!(RemoteError {
        code: "offer".into(),
        message: msg.into()
    })
}

/// Reads the frames after an OFFER frame and validates the whole offer: bounds,
/// digest syntax, that every manifest hashes to its digest and every inline
/// blob to its own, and that what the manifests reference is what is offered.
pub fn read_offer<R: Read + ?Sized>(r: &mut R, first: &Frame) -> Result<Received> {
    let offer: Offer = first.parse()?;
    if offer.manifests.is_empty() || offer.manifests.len() > MAX_MANIFESTS {
        return Err(bad("the offer lists no manifests or too many"));
    }
    if offer.blobs.len() > MAX_BLOBS || offer.aux.len() > MAX_AUX || offer.absent.len() > MAX_BLOBS
    {
        return Err(bad("the offer lists too many blobs"));
    }
    if offer.inline.len() > offer.blobs.len() {
        return Err(bad("the offer inlines more blobs than it lists"));
    }
    if !is_sha256_digest(&offer.root) || offer.manifests[0].digest != offer.root {
        return Err(bad("the offer's root is not its first manifest"));
    }
    let mut sizes: HashMap<&str, u64> = HashMap::new();
    for n in offer.manifests.iter().chain(offer.blobs.iter()) {
        if !is_sha256_digest(&n.digest) {
            return Err(bad(format!("unsupported digest {:?}", n.digest)));
        }
        if sizes.insert(&n.digest, n.size).is_some() {
            return Err(bad(format!("{} is listed twice", n.digest)));
        }
    }
    sizes
        .values()
        .try_fold(0u64, |a, s| a.checked_add(*s))
        .ok_or_else(|| bad("the offered sizes overflow"))?;
    for d in &offer.absent {
        if !is_sha256_digest(d) {
            return Err(bad(format!("unsupported digest {d:?}")));
        }
    }

    let mut manifests = Vec::new();
    let mut manifest_bytes = 0u64;
    for n in &offer.manifests {
        let f = proto::read_frame(r)?.ok_or_else(|| anyhow!("the offer ended early"))?;
        if f.kind != kind::MANIFEST {
            return Err(bad(format!(
                "expected a MANIFEST frame, got {}",
                proto::kind_name(f.kind)
            )));
        }
        if f.payload.len() as u64 != n.size || n.size > MAX_MANIFEST {
            return Err(bad(format!("manifest {} has the wrong size", n.digest)));
        }
        if sha256_digest(&f.payload) != n.digest {
            return Err(bad(format!(
                "manifest {} does not hash to its digest",
                n.digest
            )));
        }
        manifest_bytes += n.size;
        if manifest_bytes > MAX_MANIFEST_TOTAL {
            return Err(bad("the offered manifests are too large together"));
        }
        manifests.push(f.payload);
    }
    let blob_sizes: HashMap<&str, u64> = offer
        .blobs
        .iter()
        .map(|n| (n.digest.as_str(), n.size))
        .collect();
    let mut inline = HashMap::new();
    let mut total = 0u64;
    for d in &offer.inline {
        let f = proto::read_frame(r)?.ok_or_else(|| anyhow!("the offer ended early"))?;
        if f.kind != kind::INLINE {
            return Err(bad(format!(
                "expected an INLINE frame, got {}",
                proto::kind_name(f.kind)
            )));
        }
        let size = blob_sizes
            .get(d.as_str())
            .ok_or_else(|| bad(format!("inline blob {d} is not a listed blob")))?;
        total += f.payload.len() as u64;
        if f.payload.len() as u64 != *size || *size > INLINE_MAX || total > INLINE_TOTAL_MAX {
            return Err(bad(format!("inline blob {d} has the wrong size")));
        }
        if sha256_digest(&f.payload) != *d {
            return Err(bad(format!("inline blob {d} does not hash to its digest")));
        }
        inline.insert(d.clone(), f.payload);
    }
    let end = proto::read_frame(r)?.ok_or_else(|| anyhow!("the offer ended early"))?;
    if end.kind != kind::OFFER_END {
        return Err(bad("the offer has more frames than it declared"));
    }

    // The manifests must reference only what the offer lists.
    for (n, raw) in offer.manifests.iter().zip(&manifests) {
        match children_of(raw).map_err(|e| bad(format!("manifest {}: {e:#}", n.digest)))? {
            Children::Index(list) => {
                for c in list {
                    let known =
                        sizes.contains_key(c.digest.as_str()) || offer.absent.contains(&c.digest);
                    if !known {
                        return Err(bad(format!(
                            "index entry {} is neither offered nor marked absent",
                            c.digest
                        )));
                    }
                }
            }
            Children::Image(list) => {
                for c in list {
                    match sizes.get(c.digest.as_str()) {
                        Some(s) if *s == c.size => {}
                        _ => {
                            return Err(bad(format!(
                                "{} is referenced by manifest {} but not offered with that size",
                                c.digest, n.digest
                            )))
                        }
                    }
                }
            }
        }
    }
    let manifest_digests: HashSet<&str> =
        offer.manifests.iter().map(|m| m.digest.as_str()).collect();
    for a in &offer.aux {
        if !manifest_digests.contains(a.digest.as_str()) {
            return Err(bad(format!(
                "signature tag {} names a manifest that is not offered",
                a.tag
            )));
        }
        let ok = offer
            .manifests
            .iter()
            .any(|m| sign::signature_tag(&m.digest) == a.tag && m.digest != a.digest);
        if !ok {
            return Err(bad(format!(
                "{:?} is not a signature tag of an offered manifest",
                a.tag
            )));
        }
    }
    Ok(Received {
        offer,
        manifests,
        inline,
    })
}

/// What a receiver has to fetch, and whether there is nothing to do at all.
pub struct Plan {
    pub need: Vec<Node>,
    pub noop: bool,
    pub needed_bytes: u64,
}

/// Compares the offer with the store. With `force` false, a reference that
/// already points at other content is refused.
pub fn plan(store: &OciStore, recv: &Received, force: bool) -> Result<Plan> {
    let offer = &recv.offer;
    let existing = store.find_exact(&offer.reference)?;
    if let Some(d) = &existing {
        if !d.digest.eq_ignore_ascii_case(&offer.root) && !force {
            return Err(anyhow!(RemoteError {
                code: "exists".into(),
                message: format!(
                    "{} already exists with a different manifest ({} there, {} offered); \
                     pass --force to replace it",
                    offer.reference,
                    short(&d.digest),
                    short(&offer.root)
                ),
            }));
        }
    }
    let need: Vec<Node> = offer
        .blobs
        .iter()
        .filter(|n| !present_with_size(store, n))
        .cloned()
        .collect();
    let manifests_present = offer.manifests.iter().all(|n| present_with_size(store, n));
    let aux_same = offer.aux.iter().all(|a| {
        let name = format!("{}:{}", crate::storage::repo_name(&offer.reference), a.tag);
        matches!(store.find_exact(&name), Ok(Some(d)) if d.digest == a.digest)
    });
    let same_tag = existing
        .as_ref()
        .is_some_and(|d| d.digest.eq_ignore_ascii_case(&offer.root));
    let needed_bytes = need.iter().map(|n| n.size).sum();
    Ok(Plan {
        noop: need.is_empty() && manifests_present && aux_same && same_tag,
        need,
        needed_bytes,
    })
}

pub fn short(digest: &str) -> String {
    hex_of(digest).chars().take(12).collect()
}

/// Writes `data` as a blob: temp file beside the destination, `fsync`, rename,
/// directory `fsync`. A blob already stored with the same size is left alone.
pub fn put_durable(store: &OciStore, data: &[u8]) -> Result<String> {
    let digest = sha256_digest(data);
    let dest = store.blob_path(&digest)?;
    if crate::hf::oci::is_reusable_blob(&dest, data.len() as u64) {
        crate::fsutil::touch(&dest);
        return Ok(digest);
    }
    let dir = dest
        .parent()
        .ok_or_else(|| anyhow!("blob path has no parent"))?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        "{}-{}.tmp",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        let _ = std::fs::remove_file(&tmp);
        if !crate::hf::oci::is_reusable_blob(&dest, data.len() as u64) {
            return Err(e.into());
        }
    }
    crate::hub::store::sync_dir(dir)?;
    Ok(digest)
}

static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A cosign signature manifest holding the layers of both: what a tag keeps
/// when two sources signed the same digest. Existing layers come first.
pub fn merge_signatures(existing: &[u8], incoming: &[u8]) -> Result<Vec<u8>> {
    let mut base: serde_json::Value =
        serde_json::from_slice(existing).context("parse signature manifest")?;
    let extra: serde_json::Value =
        serde_json::from_slice(incoming).context("parse signature manifest")?;
    // Keys signing the same digest share a payload blob; only the signature differs.
    let key = |l: &serde_json::Value| {
        Some((
            l["digest"].as_str()?.to_string(),
            l["annotations"][sign::SIGNATURE_ANNOTATION]
                .as_str()
                .unwrap_or("")
                .to_string(),
        ))
    };
    let mut seen: HashSet<(String, String)> = base["layers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(key)
        .collect();
    let layers = base["layers"]
        .as_array_mut()
        .ok_or_else(|| anyhow!("signature manifest has no layers"))?;
    for l in extra["layers"].as_array().into_iter().flatten() {
        if let Some(k) = key(l) {
            if seen.insert(k) {
                anyhow::ensure!(
                    layers.len() < sign::MAX_SIGNATURES,
                    "the signature manifest already holds the most signatures ({}): the incoming one was not stored",
                    sign::MAX_SIGNATURES
                );
                layers.push(l.clone());
            }
        }
    }
    Ok(crate::storage::oci::sorted_json(base)?)
}

pub struct Committed {
    pub changed: bool,
}

/// Finishes a received model: its blobs must all be in the store; manifests and
/// the small inlined blobs are written durably, the signature tags merged, and
/// the model's own tag written last.
pub fn commit(store: &OciStore, cache: &Path, recv: &Received, force: bool) -> Result<Committed> {
    let offer = &recv.offer;
    for n in &offer.blobs {
        if recv.inline.contains_key(&n.digest) {
            continue;
        }
        if !present_with_size(store, n) {
            return Err(anyhow!(RemoteError {
                code: "incomplete".into(),
                message: format!("blob {} did not arrive; nothing was tagged", n.digest),
            }));
        }
    }
    let mut changed = false;
    for (d, bytes) in &recv.inline {
        let was = present_with_size(
            store,
            &Node {
                digest: d.clone(),
                size: bytes.len() as u64,
                media_type: String::new(),
            },
        );
        put_durable(store, bytes)?;
        changed |= !was;
    }
    for (n, bytes) in offer.manifests.iter().zip(&recv.manifests) {
        let was = present_with_size(store, n);
        let d = put_durable(store, bytes)?;
        if d != n.digest {
            bail!("manifest {} was stored as {d}", n.digest);
        }
        changed |= !was;
    }

    // The same split-GGUF validation a pull applies, before the tag exists.
    if let Children::Image(_) = children_of(&recv.manifests[0])? {
        let manifest: crate::storage::oci::Manifest =
            serde_json::from_slice(&recv.manifests[0]).context("parse manifest")?;
        crate::modelpack::validate_stored_gguf_splits(store.root(), &manifest)?;
    }

    // Signatures: tags in the repository, merged with any already there.
    let repo = crate::storage::repo_name(&offer.reference).to_string();
    for a in &offer.aux {
        let name = format!("{repo}:{}", a.tag);
        let idx = offer
            .manifests
            .iter()
            .position(|m| m.digest == a.digest)
            .ok_or_else(|| anyhow!("signature manifest missing"))?;
        let incoming = &recv.manifests[idx];
        let target = match store.find_exact(&name)? {
            Some(d) if d.digest == a.digest => continue,
            Some(d) => {
                let existing = store.read_blob(&d.digest)?;
                let merged = merge_signatures(&existing, incoming)?;
                let digest = put_durable(store, &merged)?;
                if digest == d.digest {
                    continue;
                }
                Descriptor {
                    media_type: d.media_type.clone(),
                    digest,
                    size: merged.len() as u64,
                    annotations: None,
                }
            }
            None => Descriptor {
                media_type: offer.manifests[idx].media_type.clone(),
                digest: a.digest.clone(),
                size: offer.manifests[idx].size,
                annotations: None,
            },
        };
        store.tag_durable(target, &name)?;
        changed = true;
    }

    let desc = Descriptor {
        media_type: offer.root_media_type.clone(),
        digest: offer.root.clone(),
        size: offer.manifests[0].size,
        annotations: None,
    };
    let before = store.find_exact(&offer.reference)?;
    crate::storage::gc::after_retag(store, cache, &offer.reference, || {
        store.tag_checked(desc, &offer.reference, |current| match current {
            Some(d) if !d.digest.eq_ignore_ascii_case(&offer.root) && !force => {
                Err(anyhow!(RemoteError {
                    code: "exists".into(),
                    message: format!(
                        "{} was changed by someone else during the transfer ({}); \
                     pass --force to replace it",
                        offer.reference,
                        short(&d.digest)
                    ),
                }))
            }
            _ => Ok(()),
        })
    })?;
    changed |= before.is_none_or(|d| !d.digest.eq_ignore_ascii_case(&offer.root));
    Ok(Committed { changed })
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_manifest_cannot_be_an_index_and_an_image() {
        let d = format!("sha256:{}", "a".repeat(64));
        let node = serde_json::json!({ "mediaType": "x", "digest": d, "size": 1 });
        let both = serde_json::json!({ "manifests": [node], "config": node, "layers": [] });
        assert!(children_of(both.to_string().as_bytes()).is_err());
        let image = serde_json::json!({ "manifests": [], "config": node, "layers": [node] });
        assert!(matches!(
            children_of(image.to_string().as_bytes()),
            Ok(Children::Image(_))
        ));
    }

    #[test]
    fn a_peer_digest_with_multibyte_text_does_not_panic_the_short_form() {
        assert_eq!(
            super::super::engine::short_digest("a:aéééééééééééé"),
            "a:aééééééééééé"
        );
    }

    use super::*;

    pub(crate) fn put_model(
        store: &OciStore,
        reference: &str,
        layers: &[(&str, Vec<u8>)],
    ) -> Descriptor {
        let cfg = store
            .write_blob("application/vnd.oci.image.config.v1+json", b"{}")
            .unwrap();
        let mut ls = Vec::new();
        for (name, data) in layers {
            let mut d = store
                .write_blob("application/vnd.oci.image.layer.v1.tar", data)
                .unwrap();
            d.annotations = Some(
                [(
                    "org.opencontainers.image.title".to_string(),
                    name.to_string(),
                )]
                .into_iter()
                .collect(),
            );
            ls.push(d);
        }
        let m = crate::storage::oci::Manifest {
            schema_version: 2,
            media_type: "application/vnd.oci.image.manifest.v1+json".into(),
            artifact_type: None,
            config: cfg,
            layers: ls,
            annotations: None,
        };
        let desc = store.write_manifest(&m).unwrap();
        store.tag(desc.clone(), reference).unwrap();
        desc
    }

    #[test]
    fn an_offer_round_trips_and_is_validated() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path()).unwrap();
        let big = vec![7u8; 100_000];
        put_model(
            &store,
            "docker.io/ai/m:v1",
            &[("a.bin", b"small".to_vec()), ("b.bin", big.clone())],
        );
        let built = build_offer(&store, "docker.io/ai/m:v1", "docker.io/ai/m:v1").unwrap();
        assert_eq!(built.offer.manifests.len(), 1);
        assert_eq!(built.offer.blobs.len(), 3);
        // The config and the small layer are inlined; the 100 kB layer is not.
        assert_eq!(built.offer.inline.len(), 2);
        let mut wire = Vec::new();
        write_offer(&mut wire, &built).unwrap();
        let mut r = &wire[..];
        let first = proto::read_frame(&mut r).unwrap().unwrap();
        let got = read_offer(&mut r, &first).unwrap();
        assert_eq!(got.offer.root, built.offer.root);
        assert_eq!(got.inline.len(), 2);

        // A manifest altered in transit no longer hashes to its digest.
        let mut tampered = Vec::new();
        let mut bad = Built {
            offer: built.offer.clone(),
            manifests: built.manifests.clone(),
            inline: built.inline.clone(),
        };
        bad.manifests[0][3] ^= 1;
        write_offer(&mut tampered, &bad).unwrap();
        let mut r = &tampered[..];
        let first = proto::read_frame(&mut r).unwrap().unwrap();
        let e = read_offer(&mut r, &first).err().unwrap();
        assert!(e.to_string().contains("does not hash"), "{e}");

        // An inline blob altered in transit is caught too.
        let mut tampered = Vec::new();
        let mut bad = Built {
            offer: built.offer.clone(),
            manifests: built.manifests.clone(),
            inline: built.inline.clone(),
        };
        bad.inline[1][0] ^= 1;
        write_offer(&mut tampered, &bad).unwrap();
        let mut r = &tampered[..];
        let first = proto::read_frame(&mut r).unwrap().unwrap();
        assert!(read_offer(&mut r, &first).is_err());
    }

    #[test]
    fn a_hostile_offer_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path()).unwrap();
        put_model(&store, "docker.io/ai/m:v1", &[("a.bin", vec![1; 10])]);
        let built = build_offer(&store, "docker.io/ai/m:v1", "docker.io/ai/m:v1").unwrap();
        let parse = |offer: Offer| -> Result<Received> {
            let mut wire = Vec::new();
            write_offer(
                &mut wire,
                &Built {
                    offer,
                    manifests: built.manifests.clone(),
                    inline: built.inline.clone(),
                },
            )
            .unwrap();
            let mut r = &wire[..];
            let first = proto::read_frame(&mut r).unwrap().unwrap();
            read_offer(&mut r, &first)
        };
        assert!(parse(built.offer.clone()).is_ok());
        let mut o = built.offer.clone();
        o.blobs.pop();
        assert!(
            parse(o).is_err(),
            "a layer the manifest needs is not offered"
        );
        let mut o = built.offer.clone();
        o.blobs[0].digest = "sha256:../../etc/passwd".into();
        assert!(parse(o).is_err());
        let mut o = built.offer.clone();
        o.aux.push(AuxTag {
            tag: "latest".into(),
            digest: o.root.clone(),
        });
        assert!(parse(o).is_err(), "only signature tags may ride along");
        let mut o = built.offer.clone();
        o.blobs[0].size += 1;
        assert!(parse(o).is_err());
        let mut o = built.offer.clone();
        o.root = format!("sha256:{}", "0".repeat(64));
        assert!(parse(o).is_err());
    }

    #[test]
    fn index_graphs_carry_every_present_child_and_name_the_absent() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path()).unwrap();
        let a = put_model(&store, "docker.io/ai/a:v1", &[("a", vec![1; 3000])]);
        let b = put_model(&store, "docker.io/ai/b:v1", &[("b", vec![2; 3000])]);
        let ghost = format!("sha256:{}", "9".repeat(64));
        let index = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {"mediaType": a.media_type, "digest": a.digest, "size": a.size, "platform": {"os":"linux","architecture":"amd64"}},
                {"mediaType": b.media_type, "digest": b.digest, "size": b.size, "platform": {"os":"linux","architecture":"arm64"}},
                {"mediaType": a.media_type, "digest": ghost, "size": 10, "platform": {"os":"linux","architecture":"s390x"}},
            ]
        });
        let idx = store
            .write_blob(
                crate::storage::oci::MEDIA_TYPE_OCI_INDEX,
                &serde_json::to_vec(&index).unwrap(),
            )
            .unwrap();
        store.tag(idx.clone(), "docker.io/ai/multi:v1").unwrap();
        let built = build_offer(&store, "docker.io/ai/multi:v1", "docker.io/ai/multi:v1").unwrap();
        assert_eq!(built.offer.manifests.len(), 3);
        assert_eq!(built.offer.manifests[0].digest, idx.digest);
        assert_eq!(built.offer.absent, vec![ghost]);
        let mut wire = Vec::new();
        write_offer(&mut wire, &built).unwrap();
        let mut r = &wire[..];
        let first = proto::read_frame(&mut r).unwrap().unwrap();
        read_offer(&mut r, &first).unwrap();
    }

    #[test]
    fn signature_manifests_merge_without_duplicates() {
        let a = br#"{"schemaVersion":2,"layers":[{"digest":"sha256:aa","size":1}]}"#;
        let b = br#"{"schemaVersion":2,"layers":[{"digest":"sha256:aa","size":1},{"digest":"sha256:bb","size":1}]}"#;
        let m: serde_json::Value =
            serde_json::from_slice(&merge_signatures(a, b).unwrap()).unwrap();
        let ds: Vec<&str> = m["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["digest"].as_str().unwrap())
            .collect();
        assert_eq!(ds, ["sha256:aa", "sha256:bb"]);
        // As earlier versions wrote it, whatever order it arrives in.
        let shuffled =
            br#"{"schemaVersion":2,"layers":[{"size":1,"digest":"sha256:aa"}],"config":{}}"#;
        assert_eq!(
            String::from_utf8(merge_signatures(shuffled, a).unwrap()).unwrap(),
            r#"{"config":{},"layers":[{"digest":"sha256:aa","size":1}],"schemaVersion":2}"#
        );
        let sig = |s: &str| {
            format!(
                r#"{{"schemaVersion":2,"layers":[{{"digest":"sha256:aa","size":1,"annotations":{{"{}":"{s}"}}}}]}}"#,
                sign::SIGNATURE_ANNOTATION
            )
        };
        let m: serde_json::Value = serde_json::from_slice(
            &merge_signatures(sig("one").as_bytes(), sig("two").as_bytes()).unwrap(),
        )
        .unwrap();
        assert_eq!(m["layers"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_signature_that_does_not_fit_is_refused_not_dropped() {
        let full: Vec<String> = (0..sign::MAX_SIGNATURES)
            .map(|i| format!(r#"{{"digest":"sha256:{i:02x}","size":1}}"#))
            .collect();
        let manifest =
            |layers: &[String]| format!(r#"{{"schemaVersion":2,"layers":[{}]}}"#, layers.join(","));
        let base = manifest(&full);
        assert!(merge_signatures(base.as_bytes(), base.as_bytes()).is_ok());
        let extra = manifest(&[r#"{"digest":"sha256:ff","size":1}"#.to_string()]);
        assert!(merge_signatures(base.as_bytes(), extra.as_bytes()).is_err());
    }
}
