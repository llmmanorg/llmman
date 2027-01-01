//! The registry core both protocols share: repositories, manifests, tags,
//! referrers, upload sessions and the publish gate (scan, signature policy,
//! signing). HTTP-agnostic; `oci_api` and `hf_api` map it to the wire.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use bytes::Bytes;
use serde_json::Value;

use super::auth::Auth;
use super::names::{self, Reference};
use super::scan::{ScanMode, ScanPolicy, Scanner};
use super::sign::{self, Signer, TrustSet};
use super::store::{
    digest_hex, sha256_digest, BlobInfo, HubStore, Staged, StoreConfig, StoreError,
};
use crate::fsutil::is_older_than;
use crate::storage::gc::ignore_not_found;
use crate::storage::oci::{sorted_json, Descriptor};

pub const MT_OCI_MANIFEST: &str = "application/vnd.oci.image.manifest.v1+json";
pub const MT_OCI_INDEX: &str = "application/vnd.oci.image.index.v1+json";
pub const MT_DOCKER_MANIFEST: &str = "application/vnd.docker.distribution.manifest.v2+json";
pub const MT_DOCKER_LIST: &str = "application/vnd.docker.distribution.manifest.list.v2+json";
pub const ARTIFACT_SCAN: &str = "application/vnd.llmman.scan.v1+json";
pub const ANN_REF_NAME: &str = "org.opencontainers.image.ref.name";
/// Manifest annotation of a Hugging Face commit naming the manifest of its parent commit.
pub const ANN_PARENT: &str = "org.llmman.commit.parent";
pub const ANN_MESSAGE: &str = "org.llmman.commit.message";

#[derive(Debug, Clone)]
pub struct OciError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    pub detail: Option<Value>,
}

impl OciError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> OciError {
        OciError {
            status,
            code,
            message: message.into(),
            detail: None,
        }
    }
    pub fn internal(e: impl std::fmt::Display) -> OciError {
        OciError::new(500, "UNKNOWN", format!("internal error: {e}"))
    }
    pub fn name_unknown(repo: &str) -> OciError {
        OciError::new(
            404,
            "NAME_UNKNOWN",
            format!("repository name not known to registry: {repo}"),
        )
    }
    pub fn name_invalid(repo: &str) -> OciError {
        OciError::new(
            400,
            "NAME_INVALID",
            format!("invalid repository name: {repo:?}"),
        )
    }
    pub fn blob_unknown(d: &str) -> OciError {
        OciError::new(
            404,
            "BLOB_UNKNOWN",
            format!("blob unknown to registry: {d}"),
        )
    }
    pub fn manifest_unknown(r: &str) -> OciError {
        OciError::new(404, "MANIFEST_UNKNOWN", format!("manifest unknown: {r}"))
    }
    pub fn digest_invalid(m: impl Into<String>) -> OciError {
        OciError::new(400, "DIGEST_INVALID", m)
    }
    pub fn manifest_invalid(m: impl Into<String>) -> OciError {
        OciError::new(400, "MANIFEST_INVALID", m)
    }
    pub fn denied(m: impl Into<String>) -> OciError {
        OciError::new(403, "DENIED", m)
    }
    pub fn to_json(&self) -> Value {
        let mut e = serde_json::json!({ "code": self.code, "message": self.message });
        if let Some(d) = &self.detail {
            e["detail"] = d.clone();
        }
        serde_json::json!({ "errors": [e] })
    }
}

impl From<StoreError> for OciError {
    fn from(e: StoreError) -> Self {
        match e {
            StoreError::DigestMismatch { expected, actual } => OciError::digest_invalid(format!(
                "digest mismatch: expected {expected}, computed {actual}"
            )),
            StoreError::Invalid(m) => OciError::new(400, "BLOB_UPLOAD_INVALID", m),
            other => OciError::internal(other),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Oci,
    Hf,
    Hub,
}

impl Protocol {
    pub fn as_str(self) -> &'static str {
        match self {
            Protocol::Oci => "oci",
            Protocol::Hf => "hf",
            Protocol::Hub => "hub",
        }
    }
}

#[derive(Clone)]
pub struct HubOptions {
    pub root: PathBuf,
    pub store: StoreConfig,
    pub scan: ScanPolicy,
    pub sign_key: Option<PathBuf>,
    pub sign_auto: bool,
    pub trust_keys: Vec<PathBuf>,
    pub require_signature: bool,
    /// Host the hub is known by, written into signatures; else each request's Host.
    pub public_host: Option<String>,
    pub max_manifest_bytes: u64,
    pub upload_ttl: std::time::Duration,
    pub scan_concurrency: usize,
    /// Tokens and grants (see [`super::auth`]); none means an open registry.
    pub auth_file: Option<PathBuf>,
    pub auth_toml: Option<String>,
    pub anonymous_pull: bool,
}

impl HubOptions {
    pub fn new(root: impl Into<PathBuf>) -> HubOptions {
        HubOptions {
            root: root.into(),
            store: StoreConfig::default(),
            scan: ScanPolicy::default(),
            sign_key: None,
            sign_auto: false,
            trust_keys: Vec::new(),
            require_signature: false,
            public_host: None,
            max_manifest_bytes: 4 << 20,
            upload_ttl: std::time::Duration::from_secs(24 * 3600),
            scan_concurrency: 2,
            auth_file: None,
            auth_toml: None,
            anonymous_pull: false,
        }
    }
}

/// A parsed manifest or index.
#[derive(Debug, Clone)]
pub struct ManifestInfo {
    pub digest: String,
    pub media_type: String,
    pub size: u64,
    pub is_index: bool,
    pub config: Option<Descriptor>,
    pub layers: Vec<Descriptor>,
    pub children: Vec<Descriptor>,
    pub subject: Option<String>,
    pub artifact_type: Option<String>,
    pub annotations: BTreeMap<String, String>,
}

fn descriptor_of(v: &Value, what: &str) -> Result<Descriptor, OciError> {
    let digest = v["digest"].as_str().unwrap_or("");
    if digest_hex(digest).is_none() {
        return Err(OciError::manifest_invalid(format!(
            "{what} has an invalid digest {digest:?}"
        )));
    }
    let size = v["size"]
        .as_u64()
        .ok_or_else(|| OciError::manifest_invalid(format!("{what} has no size")))?;
    let media_type = v["mediaType"].as_str().unwrap_or("").to_string();
    let annotations = v["annotations"].as_object().map(|m| {
        m.iter()
            .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
            .collect()
    });
    Ok(Descriptor {
        media_type,
        digest: digest.to_string(),
        size,
        annotations,
    })
}

const MAX_SIGNATURE_PAYLOAD: u64 = 64 * 1024;

/// A `sha256-<hex>.sig` tag skips scanning, so it may hold only cosign signatures.
fn check_signature_artifact(info: &ManifestInfo) -> Result<(), OciError> {
    let config_ok = info.config.as_ref().is_some_and(|c| {
        c.size <= MAX_SIGNATURE_PAYLOAD
            && matches!(
                c.media_type.as_str(),
                "application/vnd.oci.image.config.v1+json" | "application/vnd.oci.empty.v1+json"
            )
    });
    let ok = !info.is_index
        && config_ok
        && (1..=sign::MAX_SIGNATURES).contains(&info.layers.len())
        && info
            .layers
            .iter()
            .all(|l| l.media_type == sign::SIGNATURE_MEDIA_TYPE && l.size <= MAX_SIGNATURE_PAYLOAD);
    if ok {
        Ok(())
    } else {
        Err(OciError::manifest_invalid(
            "a sha256-<hex>.sig tag takes only cosign signatures",
        ))
    }
}

pub fn parse_manifest(body: &[u8], content_type: Option<&str>) -> Result<ManifestInfo, OciError> {
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| OciError::manifest_invalid(format!("manifest is not JSON: {e}")))?;
    if v["schemaVersion"] != 2 {
        return Err(OciError::manifest_invalid("schemaVersion must be 2"));
    }
    let declared = v["mediaType"].as_str();
    let content_type = content_type.map(|c| c.split(';').next().unwrap_or("").trim());
    let media_type = match (declared, content_type) {
        (Some(d), Some(c)) if !c.is_empty() && d != c => {
            return Err(OciError::manifest_invalid(format!(
                "Content-Type {c} does not match the manifest's mediaType {d}"
            )))
        }
        (Some(d), _) => d.to_string(),
        (None, Some(c)) if !c.is_empty() => c.to_string(),
        (None, _) => {
            if v.get("manifests").is_some() {
                MT_OCI_INDEX.to_string()
            } else {
                MT_OCI_MANIFEST.to_string()
            }
        }
    };
    let is_index = match media_type.as_str() {
        MT_OCI_INDEX | MT_DOCKER_LIST => true,
        MT_OCI_MANIFEST | MT_DOCKER_MANIFEST => false,
        other => {
            return Err(OciError::manifest_invalid(format!(
                "unsupported manifest media type {other:?}"
            )))
        }
    };
    let annotations = v["annotations"]
        .as_object()
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
                .collect()
        })
        .unwrap_or_default();
    let subject = match v.get("subject") {
        Some(s) if !s.is_null() => Some(descriptor_of(s, "subject")?.digest),
        _ => None,
    };
    let mut info = ManifestInfo {
        digest: sha256_digest(body),
        media_type,
        size: body.len() as u64,
        is_index,
        config: None,
        layers: Vec::new(),
        children: Vec::new(),
        subject,
        artifact_type: v["artifactType"].as_str().map(str::to_string),
        annotations,
    };
    if !is_index && serde_json::from_value::<crate::storage::oci::Manifest>(v.clone()).is_err() {
        return Err(OciError::manifest_invalid(
            "the manifest needs mediaType, config and layers with string annotations",
        ));
    }
    if is_index {
        let list = v["manifests"]
            .as_array()
            .ok_or_else(|| OciError::manifest_invalid("an index needs a manifests array"))?;
        for m in list {
            info.children.push(descriptor_of(m, "a manifest entry")?);
        }
    } else {
        info.config = Some(descriptor_of(&v["config"], "config")?);
        let layers = v["layers"]
            .as_array()
            .ok_or_else(|| OciError::manifest_invalid("a manifest needs a layers array"))?;
        for l in layers {
            info.layers.push(descriptor_of(l, "a layer")?);
        }
    }
    Ok(info)
}

impl ManifestInfo {
    /// `artifactType`, or the config media type an artifact falls back to.
    pub fn effective_artifact_type(&self) -> String {
        self.artifact_type
            .clone()
            .or_else(|| self.config.as_ref().map(|c| c.media_type.clone()))
            .unwrap_or_default()
    }

    /// The file name a layer or config is scanned and exposed under.
    pub fn layer_name(&self, d: &Descriptor) -> Option<String> {
        let ann = d.annotations.as_ref()?;
        [
            crate::hf::oci::ANNOTATION_FILEPATH,
            crate::hf::oci::ANNOTATION_TITLE,
        ]
        .iter()
        .find_map(|k| ann.get(*k).filter(|v| !v.is_empty()).cloned())
    }
}

#[derive(Default, Debug)]
pub struct RepoState {
    /// Manifest digests the repository holds (tagged, untagged, index children).
    manifests: BTreeSet<String>,
    /// Hex digests uploaded or mounted into the repository.
    links: HashSet<String>,
    /// Hex digests its manifests reference.
    blobs: HashSet<String>,
    /// Subject digest to the manifests that name it.
    referrers: HashMap<String, BTreeSet<String>>,
    /// Manifests listed by an index of the repository.
    children: BTreeSet<String>,
}

#[derive(Default)]
pub struct Repos {
    map: RwLock<BTreeMap<String, RepoState>>,
    /// Counts the changes made to `map`, so a rebuild from disk can tell it read stale state.
    epoch: std::sync::atomic::AtomicU64,
}

impl Repos {
    pub fn names(&self) -> Vec<String> {
        self.map.read().unwrap().keys().cloned().collect()
    }
    pub fn exists(&self, repo: &str) -> bool {
        self.map.read().unwrap().contains_key(repo)
    }
    pub fn ensure(&self, repo: &str) {
        let mut g = self.map.write().unwrap();
        self.bump();
        g.entry(repo.to_string()).or_default();
    }
    fn bump(&self) {
        self.epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    fn epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub fn blob_visible(&self, repo: &str, hex: &str) -> bool {
        self.map
            .read()
            .unwrap()
            .get(repo)
            .is_some_and(|r| r.links.contains(hex) || r.blobs.contains(hex))
    }
    pub fn has_manifest(&self, repo: &str, digest: &str) -> bool {
        self.map
            .read()
            .unwrap()
            .get(repo)
            .is_some_and(|r| r.manifests.contains(digest))
    }
    pub fn manifests(&self, repo: &str) -> Vec<String> {
        self.map
            .read()
            .unwrap()
            .get(repo)
            .map(|r| r.manifests.iter().cloned().collect())
            .unwrap_or_default()
    }
    pub fn referrers_of(&self, repo: &str, subject: &str) -> Vec<String> {
        self.map
            .read()
            .unwrap()
            .get(repo)
            .and_then(|r| r.referrers.get(subject))
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }
    pub fn blobs_of(&self, repo: &str) -> Vec<String> {
        self.map
            .read()
            .unwrap()
            .get(repo)
            .map(|r| r.blobs.union(&r.links).cloned().collect())
            .unwrap_or_default()
    }
    /// Manifests of `repo` that another manifest of it lists as a child or names as its subject.
    pub fn referenced_by_others(&self, repo: &str, _tagged: &HashSet<String>) -> HashSet<String> {
        let g = self.map.read().unwrap();
        let Some(r) = g.get(repo) else {
            return HashSet::new();
        };
        let mut out: HashSet<String> = r.children.iter().cloned().collect();
        for (subject, refs) in &r.referrers {
            if r.manifests.contains(subject) {
                out.extend(refs.iter().cloned());
            }
        }
        out
    }
    fn with<T>(&self, repo: &str, f: impl FnOnce(&mut RepoState) -> T) -> T {
        let mut g = self.map.write().unwrap();
        self.bump();
        f(g.entry(repo.to_string()).or_default())
    }
    pub fn remove_repo(&self, repo: &str) {
        let mut g = self.map.write().unwrap();
        self.bump();
        g.remove(repo);
    }
}

pub struct Session {
    pub id: String,
    pub repo: String,
    pub staged: Mutex<Option<Staged>>,
}

pub struct Uploads {
    dir: PathBuf,
    live: Mutex<HashMap<String, Arc<Session>>>,
    /// One reopen of a session from disk at a time: two would share, and then delete, one file.
    reopening: Mutex<()>,
}

impl Drop for Uploads {
    /// A clean stop keeps the staging files of open sessions, as a crash does, so they resume.
    fn drop(&mut self) {
        for s in self
            .live
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .values()
        {
            if let Some(staged) = s.staged.lock().unwrap_or_else(|e| e.into_inner()).take() {
                staged.keep();
            }
        }
    }
}

impl Uploads {
    pub fn new(hub_dir: &std::path::Path) -> Uploads {
        Uploads {
            dir: hub_dir.join("uploads"),
            live: Mutex::new(HashMap::new()),
            reopening: Mutex::new(()),
        }
    }

    fn session_dir(&self, id: &str) -> PathBuf {
        self.dir.join(id)
    }

    pub fn create(&self, store: &HubStore, repo: &str) -> Result<Arc<Session>, OciError> {
        let id = names::new_id();
        let dir = self.session_dir(&id);
        std::fs::create_dir_all(&dir).map_err(OciError::internal)?;
        std::fs::write(
            dir.join("meta.json"),
            serde_json::json!({ "repo": repo }).to_string(),
        )
        .map_err(OciError::internal)?;
        let staged = store
            .staged_at(dir.join("data"))
            .map_err(OciError::internal)?;
        let s = Arc::new(Session {
            id: id.clone(),
            repo: repo.to_string(),
            staged: Mutex::new(Some(staged)),
        });
        self.live.lock().unwrap().insert(id, s.clone());
        Ok(s)
    }

    /// The session `id` of `repo`, reopened from disk after a restart.
    pub fn get(&self, id: &str, repo: &str) -> Result<Arc<Session>, OciError> {
        let unknown = || OciError::new(404, "BLOB_UPLOAD_UNKNOWN", format!("upload unknown: {id}"));
        if !names::valid_upload_id(id) {
            return Err(unknown());
        }
        if let Some(s) = self.live.lock().unwrap().get(id) {
            return if s.repo == repo {
                Ok(s.clone())
            } else {
                Err(unknown())
            };
        }
        let _one_at_a_time = self.reopening.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = self.live.lock().unwrap().get(id) {
            return if s.repo == repo {
                Ok(s.clone())
            } else {
                Err(unknown())
            };
        }
        let dir = self.session_dir(id);
        let meta: Value = std::fs::read(dir.join("meta.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .ok_or_else(unknown)?;
        if meta["repo"] != repo {
            return Err(unknown());
        }
        let staged = Staged::reopen(&dir.join("data")).map_err(|_| unknown())?;
        let s = Arc::new(Session {
            id: id.to_string(),
            repo: repo.to_string(),
            staged: Mutex::new(Some(staged)),
        });
        Ok(self
            .live
            .lock()
            .unwrap()
            .entry(id.to_string())
            .or_insert(s)
            .clone())
    }

    pub fn remove(&self, id: &str) {
        // Not while `get` reopens the same upload from disk: it would register a session for the
        // directory removed below.
        let _one_at_a_time = self.reopening.lock().unwrap_or_else(|e| e.into_inner());
        let live = self.live.lock().unwrap().remove(id);
        // An append in progress holds the staging lock: wait for it, and let later ones see no upload.
        if let Some(s) = live {
            drop(s.staged.lock().unwrap_or_else(|e| e.into_inner()).take());
        }
        if names::valid_upload_id(id) {
            let _ = std::fs::remove_dir_all(self.session_dir(id));
        }
    }

    pub fn sweep(&self, ttl: std::time::Duration) -> usize {
        let mut n = 0;
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return 0;
        };
        for e in entries.flatten() {
            let Some(id) = e.file_name().to_str().map(str::to_string) else {
                continue;
            };
            // A Hugging Face LFS upload in progress is a single `lfs-<id>` file.
            if id.starts_with("lfs-") && e.path().is_file() {
                if is_older_than(&e.path(), ttl) && std::fs::remove_file(e.path()).is_ok() {
                    n += 1;
                }
                continue;
            }
            let (dir, data) = (e.path(), e.path().join("data"));
            // A session a crash cut short before its data file existed ages by its directory.
            if is_older_than(if data.exists() { &data } else { &dir }, ttl) {
                self.remove(&id);
                n += 1;
            }
        }
        n
    }

    pub fn count(&self) -> usize {
        std::fs::read_dir(&self.dir).map_or(0, |d| d.flatten().count())
    }
}

/// A repository's tags with the modification time of the tag directory they were read at.
type TagCacheEntry = (std::time::SystemTime, Arc<Vec<(String, Descriptor)>>);

pub struct Hub {
    pub store: HubStore,
    pub opts: HubOptions,
    pub auth: Auth,
    pub scanner: Scanner,
    pub signer: Option<Signer>,
    pub trust: TrustSet,
    pub repos: Repos,
    pub uploads: Uploads,
    pub metrics: super::metrics::Metrics,
    pub hf: super::hf_store::HfStore,
    scan_slots: Slots,
    ref_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    /// `(repo, quarantine key)` of every manifest waiting for its scan, with the number of
    /// the update that owns the wait: an update that is no longer the newest does not publish.
    pending: Mutex<HashMap<(String, String), u64>>,
    pending_seq: std::sync::atomic::AtomicU64,
    scan_workers: std::sync::atomic::AtomicUsize,
    /// Lowercase repository name to the mixed-case spelling its references have in the store.
    spellings: RwLock<HashMap<String, String>>,
    /// The staging area for Xet uploads, started by the first token request.
    pub xet: tokio::sync::OnceCell<Arc<super::xet::XetCas>>,
    /// `tag_digests` of a repository, valid while its tag directory keeps the modification time it had.
    tag_cache: Mutex<HashMap<String, TagCacheEntry>>,
    /// A publisher may reuse old layers before its tag or marker exists.
    pub(crate) publication: RwLock<()>,
    pub(crate) gc_requests: Mutex<Option<tokio::sync::mpsc::Sender<()>>>,
}

/// Manifests that may wait for a scan at once; a push beyond it is told to retry.
const MAX_PENDING_SCANS: usize = 64;

/// Repositories and tags served, and store references the hub cannot address.
pub struct Census {
    pub repos: usize,
    pub tags: usize,
    pub unserved: usize,
}

pub struct PublishCtx<'a> {
    pub host: &'a str,
    pub principal: &'a str,
    pub protocol: Protocol,
}

#[derive(Debug)]
pub struct Published {
    pub digest: String,
    pub subject: Option<String>,
    pub quarantined: bool,
    /// `not-applicable` for an ordinary container image, which is never scanned.
    pub scan_status: Option<&'static str>,
}

pub fn ref_for(store_host: &str, repo: &str, tag: &str) -> String {
    if repo.contains('/')
        && repo
            .split('/')
            .next()
            .is_some_and(|first| first.contains('.') && first != store_host)
    {
        format!("{repo}:{tag}")
    } else {
        format!("{store_host}/{repo}:{tag}")
    }
}

/// A store reference name back to `(repo, tag)`, for the references this
/// hub shows: its own host's and any other host-qualified one. The repository
/// keeps the case the store spells it with (`hf.co/Owner/Name`).
fn parse_ref(store_host: &str, name: &str) -> Option<(String, String)> {
    if name.contains("://") || name.starts_with('/') {
        return None;
    }
    let slash = name.rfind('/')?;
    let colon = name[slash..].find(':')? + slash;
    let (path, tag) = (&name[..colon], &name[colon + 1..]);
    let repo = path.strip_prefix(&format!("{store_host}/")).unwrap_or(path);
    (names::valid_repo(&repo.to_ascii_lowercase()) && names::valid_tag(tag))
        .then(|| (repo.to_string(), tag.to_string()))
}

/// [`parse_ref`] with the repository in the lowercase form clients name it by.
pub fn split_ref(store_host: &str, name: &str) -> Option<(String, String)> {
    parse_ref(store_host, name).map(|(repo, tag)| (repo.to_ascii_lowercase(), tag))
}

impl Hub {
    pub fn open(opts: HubOptions) -> anyhow::Result<Arc<Hub>> {
        use anyhow::Context as _;
        let opts_scan_concurrency = opts.scan_concurrency.max(1);
        let store = HubStore::open(&opts.root, opts.store.clone(), None)?;
        let secret_path = store.dir.join("keys").join("token-hmac.key");
        if !secret_path.exists() {
            let mut secret = [0u8; 32];
            getrandom::fill(&mut secret).map_err(|e| anyhow::anyhow!("no randomness: {e}"))?;
            crate::fsutil::write_private(&secret_path, hex::encode(secret).as_bytes())?;
        }
        let secret = std::fs::read(&secret_path)?;
        let auth = match (&opts.auth_file, &opts.auth_toml) {
            (Some(p), _) => Auth::load(p, opts.anonymous_pull, &secret)?,
            (None, Some(t)) => Auth::from_toml(t, opts.anonymous_pull, &secret)?,
            (None, None) => Auth::open(&secret),
        };
        let signer = match (&opts.sign_key, opts.sign_auto) {
            (Some(p), _) => Some(Signer::load(p)?),
            (None, true) => Some(Signer::load_or_generate(
                &store.dir.join("keys").join("signing.pem"),
            )?),
            (None, false) => None,
        };
        let mut trust = TrustSet::default();
        for k in &opts.trust_keys {
            trust
                .add_file(k)
                .with_context(|| format!("trust key {}", k.display()))?;
        }
        if let Some(s) = &signer {
            trust.add_pem("hub", s.public_pem())?;
        }
        let scanner = Scanner::new(&store.dir, opts.scan.clone());
        let uploads = Uploads::new(&store.dir);
        let hf = super::hf_store::HfStore::new(&store.dir);
        let hub = Hub {
            store,
            opts,
            auth,
            scanner,
            signer,
            trust,
            repos: Repos::default(),
            uploads,
            metrics: super::metrics::Metrics::default(),
            hf,
            scan_slots: Slots::new(opts_scan_concurrency),
            ref_locks: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            pending_seq: std::sync::atomic::AtomicU64::new(0),
            scan_workers: std::sync::atomic::AtomicUsize::new(0),
            spellings: RwLock::new(HashMap::new()),
            xet: tokio::sync::OnceCell::new(),
            tag_cache: Mutex::new(HashMap::new()),
            publication: RwLock::new(()),
            gc_requests: Mutex::new(None),
        };
        hub.reload_all()?;
        Ok(Arc::new(hub))
    }

    pub fn marker_dir_pub(&self, repo: &str, kind: &str) -> Option<PathBuf> {
        self.marker_dir(repo, kind)
    }

    /// `(digest, name)` of every file a manifest references, as scanned. An ordinary container
    /// image has none: its layers are filesystems, not model files (unless the policy asks for
    /// the model-like files inside them, or a layer is named as a model file by annotation).
    pub fn scan_manifest_files(&self, info: &ManifestInfo) -> Vec<(String, String)> {
        let mut files = Vec::new();
        if super::image::classify(info) == super::image::Kind::Image {
            for l in &info.layers {
                let name = info.layer_name(l).or_else(|| {
                    (self.scanner.policy.image_layers && !super::image::is_attestation_layer(l))
                        .then(|| super::scan::IMAGE_LAYER_NAME.to_string())
                });
                if let (Some(name), Some(hex)) = (name, digest_hex(&l.digest)) {
                    if self.store.has_blob(hex) {
                        files.push((l.digest.clone(), name));
                    }
                }
            }
            return files;
        }
        if let Some(c) = &info.config {
            files.push((
                c.digest.clone(),
                info.layer_name(c).unwrap_or_else(|| "config.json".into()),
            ));
        }
        for l in &info.layers {
            files.push((
                l.digest.clone(),
                info.layer_name(l)
                    .unwrap_or_else(|| default_layer_name(&l.media_type)),
            ));
        }
        files
    }

    /// The scan status of a manifest: `not-applicable` for an ordinary image.
    pub fn scan_status(&self, info: &ManifestInfo) -> Option<&'static str> {
        (self.scanner.policy.enabled
            && super::image::classify(info) == super::image::Kind::Image
            && self.scan_manifest_files(info).is_empty())
        .then_some(super::image::SCAN_NOT_APPLICABLE)
    }

    /// Whether a stored manifest is an image, or an index of images.
    pub fn kind_of_digest(&self, digest: &str) -> super::image::Kind {
        use super::image::Kind;
        let Ok(raw) = self.store.oci.read_blob(digest) else {
            return Kind::Other;
        };
        let Ok(info) = parse_manifest(&raw, None) else {
            return Kind::Other;
        };
        match super::image::classify(&info) {
            Kind::Index => {
                if info
                    .children
                    .iter()
                    .any(|c| self.kind_of_digest(&c.digest) == Kind::Image)
                {
                    Kind::Image
                } else {
                    Kind::Other
                }
            }
            k => k,
        }
    }

    fn marker_dir(&self, repo: &str, kind: &str) -> Option<PathBuf> {
        names::repo_dir(&self.store.dir.join("repos"), repo).map(|d| d.join(kind))
    }

    pub fn tag_ref(&self, repo: &str, tag: &str) -> String {
        let spelled = self.spellings.read().unwrap().get(repo).cloned();
        ref_for(
            &self.opts.store.store_host,
            spelled.as_deref().unwrap_or(repo),
            tag,
        )
    }

    pub async fn xet_cas(&self) -> anyhow::Result<Arc<super::xet::XetCas>> {
        let dir = self.store.dir.join("xet");
        self.xet
            .get_or_try_init(|| super::xet::XetCas::start(&dir))
            .await
            .cloned()
    }

    /// What a server starting on this store will offer.
    pub fn census(&self) -> Census {
        let repos = self.repos.names();
        let tags: usize = repos.iter().map(|r| self.tag_digests(r).len()).sum();
        Census {
            repos: repos.len(),
            tags,
            unserved: self.store.oci.list_refs().len().saturating_sub(tags),
        }
    }

    /// Rebuilds the in-memory repository index from the store and the sidecar markers.
    pub fn reload_all(&self) -> anyhow::Result<()> {
        let mut seen: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut spellings: BTreeMap<String, String> = BTreeMap::new();
        let mut lowercase: HashSet<String> = HashSet::new();
        for desc in self.store.oci.list_refs() {
            let Some(name) = desc.annotations.as_ref().and_then(|a| a.get(ANN_REF_NAME)) else {
                continue;
            };
            if let Some((spelled, _tag)) = parse_ref(&self.opts.store.store_host, name) {
                let repo = spelled.to_ascii_lowercase();
                if spelled == repo {
                    lowercase.insert(repo.clone());
                } else {
                    spellings
                        .entry(repo.clone())
                        .and_modify(|kept| {
                            if spelled < *kept {
                                kept.clone_from(&spelled);
                            }
                        })
                        .or_insert(spelled);
                }
                seen.entry(repo).or_default().push(desc.digest.clone());
            }
        }
        spellings.retain(|repo, _| !lowercase.contains(repo));
        *self.spellings.write().unwrap() = spellings.into_iter().collect();
        let repos_dir = self.store.dir.join("repos");
        if let Ok(entries) = std::fs::read_dir(&repos_dir) {
            for e in entries.flatten() {
                if let Some(repo) = e.file_name().to_str().map(|n| n.replace("%2F", "/")) {
                    if names::valid_repo(&repo) {
                        seen.entry(repo).or_default();
                    }
                }
            }
        }
        for (repo, digests) in seen {
            self.reload_repo_with(&repo, digests);
        }
        Ok(())
    }

    pub fn reload_repo(&self, repo: &str) {
        let digests = self
            .tag_digests(repo)
            .into_iter()
            .map(|(_, d)| d.digest)
            .collect();
        self.reload_repo_with(repo, digests);
    }

    fn reload_repo_with(&self, repo: &str, tagged: Vec<String>) {
        for _ in 0..3 {
            let epoch = self.repos.epoch();
            let state = self.read_repo_state(repo, &tagged);
            let mut map = self.repos.map.write().unwrap();
            if self.repos.epoch() == epoch {
                map.insert(repo.to_string(), state);
                return;
            }
        }
        // Writers keep changing it: read under the lock, so none can slip in.
        let mut map = self.repos.map.write().unwrap();
        let state = self.read_repo_state(repo, &tagged);
        map.insert(repo.to_string(), state);
    }

    fn read_repo_state(&self, repo: &str, tagged: &[String]) -> RepoState {
        let mut state = RepoState::default();
        if let Some(dir) = self.marker_dir(repo, "links") {
            if let Ok(es) = std::fs::read_dir(dir) {
                for e in es.flatten() {
                    if let Some(n) = e.file_name().to_str() {
                        state.links.insert(n.to_string());
                    }
                }
            }
        }
        let mut roots: Vec<String> = tagged.to_vec();
        if let Some(dir) = self.marker_dir(repo, "manifests") {
            if let Ok(es) = std::fs::read_dir(dir) {
                for e in es.flatten() {
                    if let Some(n) = e.file_name().to_str() {
                        roots.push(format!("sha256:{n}"));
                    }
                }
            }
        }
        for d in roots {
            self.index_manifest_into(&mut state, &d, 0);
        }
        state
    }

    /// Adds `digest` and what it reaches to `state`. A commit's parent chain is
    /// history, not nesting, so it is followed without the index depth limit.
    fn index_manifest_into(&self, state: &mut RepoState, digest: &str, depth: u32) {
        let mut digest = digest.to_string();
        let mut is_parent = false;
        loop {
            let Some(hex) = digest_hex(&digest) else {
                return;
            };
            if depth > 8 {
                return;
            }
            let Ok(raw) = self.store.oci.read_blob(&digest) else {
                return;
            };
            let Ok(info) = parse_manifest(&raw, None) else {
                return;
            };
            if !state.manifests.insert(digest.clone()) && (depth > 0 || is_parent) {
                return;
            }
            state.blobs.insert(hex.to_string());
            if let Some(c) = &info.config {
                state
                    .blobs
                    .insert(c.digest.trim_start_matches("sha256:").to_string());
            }
            for l in &info.layers {
                state
                    .blobs
                    .insert(l.digest.trim_start_matches("sha256:").to_string());
            }
            if let Some(subject) = &info.subject {
                state
                    .referrers
                    .entry(subject.clone())
                    .or_default()
                    .insert(digest.clone());
            }
            for child in &info.children {
                state.children.insert(child.digest.clone());
                self.index_manifest_into(state, &child.digest, depth + 1);
            }
            let Some(parent) = info.annotations.get(ANN_PARENT) else {
                return;
            };
            state.children.insert(parent.clone());
            digest = parent.clone();
            is_parent = true;
        }
    }

    pub fn link_blob(&self, repo: &str, hex: &str) -> Result<(), OciError> {
        let dir = self
            .marker_dir(repo, "links")
            .ok_or_else(|| OciError::name_invalid(repo))?;
        std::fs::create_dir_all(&dir).map_err(OciError::internal)?;
        std::fs::File::create(dir.join(hex)).map_err(OciError::internal)?;
        self.repos.with(repo, |r| {
            r.links.insert(hex.to_string());
        });
        Ok(())
    }

    pub fn blob_in_repo(&self, repo: &str, digest: &str) -> Option<u64> {
        let hex = digest_hex(digest)?;
        if !self.repos.blob_visible(repo, hex) {
            return None;
        }
        self.store.blob_size(hex)
    }

    pub fn finish_upload(
        &self,
        repo: &str,
        session: &Session,
        digest: Option<&str>,
    ) -> Result<BlobInfo, OciError> {
        let staged = session.staged.lock().unwrap().take();
        let Some(staged) = staged else {
            return Err(OciError::new(
                404,
                "BLOB_UPLOAD_UNKNOWN",
                "upload already finished",
            ));
        };
        let info = self.store.publish(staged, digest)?;
        let hex = digest_hex(&info.digest).expect("published digest");
        self.link_blob(repo, hex)?;
        self.record_ingest(Protocol::Oci, repo, &info.digest, info.size, info.existed);
        self.uploads.remove(&session.id);
        Ok(info)
    }

    pub fn delete_blob_link(&self, repo: &str, digest: &str) -> Result<(), OciError> {
        let hex = digest_hex(digest).ok_or_else(|| OciError::digest_invalid("invalid digest"))?;
        if !self.repos.blob_visible(repo, hex) {
            return Err(OciError::blob_unknown(digest));
        }
        if let Some(dir) = self.marker_dir(repo, "links") {
            ignore_not_found(std::fs::remove_file(dir.join(hex))).map_err(OciError::internal)?;
        }
        self.reload_repo(repo);
        Ok(())
    }

    /// `(tag, descriptor)` for every tag of `repo`, sorted by tag.
    pub fn tag_digests(&self, repo: &str) -> Vec<(String, Descriptor)> {
        let probe = self.tag_ref(repo, "x");
        let Some(dir) = self.store.oci.repo_ref_dir(&probe) else {
            return Vec::new();
        };
        // The directory changes whenever a tag is written, replaced or removed (each is a rename or
        // an unlink); a change within the last two seconds may share its timestamp with the next one.
        let stamp = std::fs::metadata(&dir).and_then(|m| m.modified()).ok();
        if let Some(t) = stamp {
            let hit = self
                .tag_cache
                .lock()
                .unwrap()
                .get(repo)
                .filter(|(m, _)| *m == t)
                .map(|(_, v)| v.clone());
            if let Some(v) = hit {
                return (*v).clone();
            }
        }
        let mut out = Vec::new();
        if let Ok(es) = std::fs::read_dir(dir) {
            for e in es.flatten() {
                if !e.file_type().is_ok_and(|t| t.is_file()) {
                    continue;
                }
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                let Ok(raw) = std::fs::read(&p) else { continue };
                let Ok(d) = serde_json::from_slice::<Descriptor>(&raw) else {
                    continue;
                };
                let Some(name) = d.annotations.as_ref().and_then(|a| a.get(ANN_REF_NAME)) else {
                    continue;
                };
                if let Some((r, tag)) = split_ref(&self.opts.store.store_host, name) {
                    if r == repo {
                        out.push((tag, d));
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(t) = stamp.filter(|t| {
            t.elapsed()
                .is_ok_and(|age| age > std::time::Duration::from_secs(2))
        }) {
            let mut cache = self.tag_cache.lock().unwrap();
            if cache.len() > 4096 {
                cache.clear();
            }
            cache.insert(repo.to_string(), (t, Arc::new(out.clone())));
        }
        out
    }

    pub fn resolve_tag(&self, repo: &str, tag: &str) -> Option<Descriptor> {
        self.store
            .oci
            .find_exact(&self.tag_ref(repo, tag))
            .ok()
            .flatten()
    }

    /// The manifest named by a tag or digest in `repo`: its descriptor and bytes.
    pub fn get_manifest(
        &self,
        repo: &str,
        reference: &Reference<'_>,
    ) -> Result<(Descriptor, Vec<u8>), OciError> {
        let digest = match reference {
            Reference::Digest(d) => {
                if !self.repos.has_manifest(repo, d) {
                    return Err(OciError::manifest_unknown(d));
                }
                (*d).to_string()
            }
            Reference::Tag(t) => {
                if self.quarantined(repo, t) {
                    return Err(OciError::manifest_unknown(t));
                }
                self.resolve_tag(repo, t)
                    .ok_or_else(|| OciError::manifest_unknown(t))?
                    .digest
            }
        };
        let raw = self
            .store
            .oci
            .read_blob(&digest)
            .map_err(|_| OciError::manifest_unknown(&digest))?;
        let media_type = parse_manifest(&raw, None)
            .map_or_else(|_| MT_OCI_MANIFEST.to_string(), |m| m.media_type);
        Ok((
            Descriptor {
                media_type,
                digest,
                size: raw.len() as u64,
                annotations: None,
            },
            raw,
        ))
    }

    fn quarantine_path(&self, repo: &str, key: &str) -> Option<PathBuf> {
        self.marker_dir(repo, "quarantine")
            .map(|d| d.join(key.replace(':', "-")))
    }

    /// Records why the manifest `key` of `repo` never became visible. Kept apart from the pending
    /// markers, whose names a tag such as `v1.blocked` could share.
    fn record_blocked(&self, repo: &str, key: &str, why: &str) {
        if let Some(dir) = self.marker_dir(repo, "blocked") {
            let _ = std::fs::create_dir_all(&dir)
                .and_then(|()| std::fs::write(dir.join(key.replace(':', "-")), why));
        }
    }

    /// Serializes read-modify-write updates of one branch.
    pub fn ref_lock(&self, repo: &str, tag: &str) -> Arc<Mutex<()>> {
        let mut locks = self.ref_locks.lock().unwrap();
        if locks.len() > 1024 {
            locks.retain(|_, l| Arc::strong_count(l) > 1);
        }
        locks.entry(self.tag_ref(repo, tag)).or_default().clone()
    }

    /// Background scans still running.
    pub fn scans_running(&self) -> usize {
        self.scan_workers.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Forgets that `key` of `repo` waits for a scan: a worker still holding it will not publish.
    pub fn cancel_pending(&self, repo: &str, key: &str) -> bool {
        let was = self
            .pending
            .lock()
            .unwrap()
            .remove(&(repo.to_string(), key.to_string()))
            .is_some();
        if let Some(q) = self.quarantine_path(repo, key) {
            let _ = std::fs::remove_file(q);
        }
        was
    }

    /// Cancels a waiting scan of `tag` and removes its pointer under the ref lock, so a worker that
    /// already passed its ownership check cannot publish after the removal. Whether `tag` existed
    /// or was waiting.
    pub fn remove_tag(&self, repo: &str, tag: &str) -> Result<bool, OciError> {
        let _publishing = self.publication.read().unwrap_or_else(|e| e.into_inner());
        let lock = self.ref_lock(repo, tag);
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let was_pending = self.cancel_pending(repo, &format!("tag-{tag}"));
        if self.resolve_tag(repo, tag).is_none() {
            return Ok(was_pending);
        }
        self.store
            .oci
            .remove_exact(&self.tag_ref(repo, tag))
            .map_err(OciError::internal)?;
        self.reload_repo(repo);
        Ok(true)
    }

    /// [`Hub::cancel_pending`] for everything `repo` waits on.
    fn cancel_pending_repo(&self, repo: &str) {
        let keys: Vec<String> = self
            .pending
            .lock()
            .unwrap()
            .keys()
            .filter(|(r, _)| r == repo)
            .map(|(_, k)| k.clone())
            .collect();
        for k in keys {
            self.cancel_pending(repo, &k);
        }
    }

    /// A restart cuts scans short and leaves their pending marker behind, hiding the tag they would
    /// have replaced: record them as interrupted so the last published manifest shows again. Only
    /// the process that serves the store may call this.
    pub fn drop_interrupted_scans(&self) {
        for repo in self.repos.names() {
            let Some(dir) = self.marker_dir(&repo, "quarantine") else {
                continue;
            };
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in entries.flatten() {
                let path = e.path();
                let key = e.file_name().to_string_lossy().into_owned();
                self.record_blocked(
                    &repo,
                    &key,
                    "interrupted by a restart before its scan finished: push it again",
                );
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    pub fn quarantined(&self, repo: &str, tag: &str) -> bool {
        self.quarantine_path(repo, &format!("tag-{tag}"))
            .is_some_and(|p| p.exists())
    }

    pub fn is_quarantined_digest(&self, repo: &str, digest: &str) -> bool {
        self.quarantine_path(repo, digest)
            .is_some_and(|p| p.exists())
    }

    /// Validates, scans and publishes a manifest. Blobs it names must already be stored in `repo`.
    pub fn put_manifest(
        self: &Arc<Self>,
        repo: &str,
        reference: &Reference<'_>,
        body: Bytes,
        content_type: Option<&str>,
        ctx: &PublishCtx<'_>,
    ) -> Result<Published, OciError> {
        let _publishing = self.publication.read().unwrap_or_else(|e| e.into_inner());
        if !names::valid_repo(repo) {
            return Err(OciError::name_invalid(repo));
        }
        if body.len() as u64 > self.opts.max_manifest_bytes {
            return Err(OciError::new(413, "SIZE_INVALID", "manifest is too large"));
        }
        let info = parse_manifest(&body, content_type)?;
        if let Reference::Digest(d) = reference {
            if *d != info.digest {
                return Err(OciError::digest_invalid(format!(
                    "the manifest hashes to {}, not {d}",
                    info.digest
                )));
            }
        }
        if let Some(parent) = info.annotations.get(ANN_PARENT) {
            // Reloading follows the parent, so a foreign one would expose its files here.
            if !self.repos.has_manifest(repo, parent) {
                return Err(OciError::new(
                    404,
                    "MANIFEST_BLOB_UNKNOWN",
                    format!("the parent commit is not in this repository: {parent}"),
                ));
            }
        }
        if info.is_index {
            for c in &info.children {
                if !self.repos.has_manifest(repo, &c.digest) {
                    return Err(OciError::new(
                        404,
                        "MANIFEST_BLOB_UNKNOWN",
                        format!(
                            "index references a manifest this repository does not hold: {}",
                            c.digest
                        ),
                    ));
                }
                let stored = digest_hex(&c.digest).and_then(|h| self.store.blob_size(h));
                if stored != Some(c.size) {
                    return Err(OciError::manifest_invalid(format!(
                        "manifest {} is {} bytes, the index says {}",
                        c.digest,
                        stored.unwrap_or(0),
                        c.size
                    )));
                }
            }
        } else {
            for d in info.config.iter().chain(info.layers.iter()) {
                match self.blob_in_repo(repo, &d.digest) {
                    // A foreign layer is fetched from its own URL, not from here.
                    None if super::image::is_foreign_layer(&d.media_type) => {}
                    None => {
                        return Err(OciError::new(
                            404,
                            "MANIFEST_BLOB_UNKNOWN",
                            format!(
                                "manifest references a blob unknown to the repository: {}",
                                d.digest
                            ),
                        ))
                    }
                    Some(size) if size != d.size => {
                        return Err(OciError::manifest_invalid(format!(
                            "blob {} is {size} bytes, the manifest says {}",
                            d.digest, d.size
                        )))
                    }
                    Some(_) => {}
                }
            }
        }
        if let Reference::Tag(t) = reference {
            if sign::signed_digest(t).is_some() {
                // A signature artifact: stored as is, verified when read.
                check_signature_artifact(&info)?;
            } else if self.opts.require_signature
                && ctx.protocol == Protocol::Oci
                && !self.has_trusted_signature(repo, &info.digest, ctx.host)
            {
                return Err(OciError::denied(
                    "this registry requires a signature by a trusted key: push the signature to the sha256-<hex>.sig tag first",
                ));
            }
        } else if self.opts.require_signature
            && ctx.protocol == Protocol::Oci
            && !self.has_trusted_signature(repo, &info.digest, ctx.host)
        {
            return Err(OciError::denied(
                "this registry requires a signature by a trusted key",
            ));
        }
        // A sweep that marked before this publish must find what it names too young to take.
        for d in info.config.iter().chain(&info.layers).chain(&info.children) {
            if let Some(hex) = digest_hex(&d.digest) {
                crate::fsutil::touch(&self.store.blob_path(hex));
                let absent_foreign = super::image::is_foreign_layer(&d.media_type)
                    && self.store.blob_size(hex).is_none();
                if !absent_foreign && self.store.blob_size(hex) != Some(d.size) {
                    return Err(OciError::new(
                        404,
                        "MANIFEST_BLOB_UNKNOWN",
                        format!("a blob this manifest names was removed: {}", d.digest),
                    ));
                }
            }
        }
        self.store.put_small(&body)?;
        self.store
            .faults
            .point("manifest.after_blob")
            .map_err(OciError::from)?;
        let tag_is_sig = matches!(reference, Reference::Tag(t) if sign::signed_digest(t).is_some());
        let scan_status = self.scan_status(&info);
        if self.scanner.policy.enabled
            && !tag_is_sig
            && self.scanner.policy.mode == ScanMode::Async
            && scan_status.is_none()
        {
            let key = match reference {
                Reference::Tag(t) => format!("tag-{t}"),
                Reference::Digest(d) => d.to_string(),
            };
            let owner = {
                let mut pending = self.pending.lock().unwrap();
                let slot = (repo.to_string(), key.clone());
                // Superseded and cancelled workers run on until they notice: they count too.
                if (pending.len() >= MAX_PENDING_SCANS && !pending.contains_key(&slot))
                    || self.scans_running() >= 2 * MAX_PENDING_SCANS
                {
                    return Err(OciError::new(
                        429,
                        "TOOMANYREQUESTS",
                        "too many manifests are waiting for their scan: retry shortly",
                    ));
                }
                let owner = self
                    .pending_seq
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                // The marker is written under the lock that orders owners, so an older update
                // cannot leave its marker behind a newer one's cleanup.
                let marked = self.quarantine_path(repo, &key).map_or(Ok(()), |q| {
                    std::fs::create_dir_all(q.parent().unwrap())
                        .and_then(|()| std::fs::write(&q, info.digest.as_bytes()))
                });
                if let Err(e) = marked {
                    pending.remove(&slot);
                    if let Some(q) = self.quarantine_path(repo, &key) {
                        let _ = std::fs::remove_file(q);
                    }
                    return Err(OciError::internal(e));
                }
                pending.insert(slot, owner);
                owner
            };
            let hub = Arc::clone(self);
            let repo = repo.to_string();
            let reference_owned = match reference {
                Reference::Tag(t) => OwnedRef::Tag((*t).to_string()),
                Reference::Digest(d) => OwnedRef::Digest((*d).to_string()),
            };
            let (host, principal, protocol) = (
                ctx.host.to_string(),
                ctx.principal.to_string(),
                ctx.protocol,
            );
            let (digest, subject) = (info.digest.clone(), info.subject.clone());
            self.scan_workers
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::thread::spawn(move || {
                let _running = ScanWorker(hub.clone());
                let ctx = PublishCtx {
                    host: &host,
                    principal: &principal,
                    protocol,
                };
                let r = reference_owned.as_ref();
                // Replaced or deleted while it queued: nothing to scan for.
                if !hub.owns_pending(&repo, &key, owner) {
                    return;
                }
                let res = hub.scan_gate_for(&repo, &r, &info).and_then(|()| {
                    let name = match &r {
                        Reference::Tag(t) => *t,
                        Reference::Digest(d) => *d,
                    };
                    let lock = hub.ref_lock(&repo, name);
                    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if hub.owns_pending(&repo, &key, owner) {
                        hub.commit(&repo, &r, &info, &ctx)
                    } else {
                        Ok(())
                    }
                });
                hub.finish_pending(&repo, &key, owner, res);
            });
            return Ok(Published {
                digest,
                subject,
                quarantined: true,
                scan_status: None,
            });
        }
        self.finalize(repo, reference, &info, ctx)?;
        Ok(Published {
            digest: info.digest.clone(),
            subject: info.subject.clone(),
            quarantined: false,
            scan_status,
        })
    }

    /// Whether the update numbered `owner` is still the one waiting on `key` of `repo`.
    fn owns_pending(&self, repo: &str, key: &str, owner: u64) -> bool {
        self.pending
            .lock()
            .unwrap()
            .get(&(repo.to_string(), key.to_string()))
            == Some(&owner)
    }

    /// Ends the wait numbered `owner`: the marker goes, or stays as a record of why the manifest
    /// never became visible. An update that was replaced or deleted meanwhile touches nothing.
    fn finish_pending(&self, repo: &str, key: &str, owner: u64, res: Result<(), OciError>) {
        let mut pending = self.pending.lock().unwrap();
        let slot = (repo.to_string(), key.to_string());
        if pending.get(&slot) != Some(&owner) {
            return;
        }
        pending.remove(&slot);
        if let Some(q) = self.quarantine_path(repo, key) {
            if let Err(e) = res {
                self.record_blocked(repo, key, &format!("{}: {}", e.code, e.message));
            }
            let _ = std::fs::remove_file(q);
        }
    }

    fn scan_gate_for(
        &self,
        repo: &str,
        reference: &Reference<'_>,
        info: &ManifestInfo,
    ) -> Result<(), OciError> {
        let tag_is_sig = matches!(reference, Reference::Tag(t) if sign::signed_digest(t).is_some());
        if self.scanner.policy.enabled && !tag_is_sig {
            self.scan_gate(repo, info)?;
        }
        Ok(())
    }

    /// The scan gate, the tag write, the index and the signature.
    fn finalize(
        &self,
        repo: &str,
        reference: &Reference<'_>,
        info: &ManifestInfo,
        ctx: &PublishCtx<'_>,
    ) -> Result<(), OciError> {
        self.scan_gate_for(repo, reference, info)?;
        self.commit(repo, reference, info, ctx)
    }

    /// The tag write, the index and the signature of a manifest that passed its scan.
    fn commit(
        &self,
        repo: &str,
        reference: &Reference<'_>,
        info: &ManifestInfo,
        ctx: &PublishCtx<'_>,
    ) -> Result<(), OciError> {
        let tag_is_sig = matches!(reference, Reference::Tag(t) if sign::signed_digest(t).is_some());
        self.store
            .faults
            .point("manifest.before_tag")
            .map_err(OciError::from)?;
        let desc = Descriptor {
            media_type: info.media_type.clone(),
            digest: info.digest.clone(),
            size: info.size,
            annotations: None,
        };
        self.repos.ensure(repo);
        if !tag_is_sig {
            self.sign_manifest(repo, &info.digest, ctx.host)
                .map_err(OciError::internal)?;
        }
        match reference {
            Reference::Tag(tag) => {
                // A signature tag is also extended by the hub's own signer: one writer at a time.
                let sig_lock = tag_is_sig.then(|| self.ref_lock(repo, tag));
                let _sig_held = sig_lock
                    .as_ref()
                    .map(|l| l.lock().unwrap_or_else(|e| e.into_inner()));
                let displaced = self.resolve_tag(repo, tag).map(|d| d.digest);
                self.store
                    .oci
                    .tag_durable(desc, &self.tag_ref(repo, tag))
                    .map_err(OciError::internal)?;
                if let Some(old) = displaced.filter(|o| *o != info.digest) {
                    self.mark_manifest(repo, &old)?;
                }
            }
            Reference::Digest(d) => self.mark_manifest(repo, d)?,
        }
        self.reload_repo(repo);
        if !tag_is_sig {
            if let Err(e) = self.publish_scan_artifact(repo, &info.digest, info) {
                super::metrics::log_event(
                    "error",
                    "scan_artifact_failed",
                    serde_json::json!({ "repo": repo, "digest": info.digest, "error": e }),
                );
            }
        }
        Ok(())
    }

    /// Forgets `repo`: its tags, markers and links. Unreferenced blobs are reclaimed by a
    /// grace-gated background GC sweep.
    pub fn delete_repo(&self, repo: &str) -> Result<(), OciError> {
        let _publishing = self.publication.read().unwrap_or_else(|e| e.into_inner());
        self.cancel_pending_repo(repo);
        for (tag, _) in self.tag_digests(repo) {
            self.store
                .oci
                .remove_exact(&self.tag_ref(repo, &tag))
                .map_err(OciError::internal)?;
        }
        if let Some(d) = names::repo_dir(&self.store.dir.join("repos"), repo) {
            match std::fs::remove_dir_all(d) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(OciError::internal(e))
                }
                _ => {}
            }
        }
        self.hf.delete(repo).map_err(OciError::internal)?;
        self.repos.remove_repo(repo);
        Ok(())
    }

    /// Renames `from` to `to`: every tag is re-pointed, markers and links move.
    pub fn rename_repo(&self, from: &str, to: &str) -> Result<(), OciError> {
        let _publishing = self.publication.read().unwrap_or_else(|e| e.into_inner());
        if self.repos.exists(to) {
            return Err(OciError::new(409, "NAME_INVALID", format!("{to} exists")));
        }
        self.cancel_pending_repo(from);
        for (tag, desc) in self.tag_digests(from) {
            self.store
                .oci
                .tag_durable(desc, &self.tag_ref(to, &tag))
                .map_err(OciError::internal)?;
        }
        if let (Some(a), Some(b)) = (
            names::repo_dir(&self.store.dir.join("repos"), from),
            names::repo_dir(&self.store.dir.join("repos"), to),
        ) {
            if a.exists() {
                std::fs::rename(a, b).map_err(OciError::internal)?;
            }
        }
        self.hf.move_to(from, to).map_err(OciError::internal)?;
        for (tag, _) in self.tag_digests(from) {
            self.store
                .oci
                .remove_exact(&self.tag_ref(from, &tag))
                .map_err(OciError::internal)?;
        }
        self.repos.remove_repo(from);
        self.reload_repo(to);
        Ok(())
    }

    pub fn mark_manifest(&self, repo: &str, digest: &str) -> Result<(), OciError> {
        let hex = digest_hex(digest).ok_or_else(|| OciError::digest_invalid("invalid digest"))?;
        let dir = self
            .marker_dir(repo, "manifests")
            .ok_or_else(|| OciError::name_invalid(repo))?;
        std::fs::create_dir_all(&dir).map_err(OciError::internal)?;
        let f = std::fs::File::create(dir.join(hex)).map_err(OciError::internal)?;
        f.sync_all().map_err(OciError::internal)?;
        // The marker is the manifest's only name: persist its directory entry and those of any
        // directories this call created (`manifests/`, the repository's, the repository root).
        for d in dir.ancestors().take(3) {
            super::store::sync_dir(d).map_err(OciError::internal)?;
        }
        Ok(())
    }

    /// Scans each file a manifest references; refuses the manifest if one is blocked.
    pub fn scan_gate(&self, _repo: &str, info: &ManifestInfo) -> Result<(), OciError> {
        let files = self.scan_manifest_files(info);
        if files.is_empty() {
            if self.scan_status(info).is_some() {
                self.metrics.inc("scans_not_applicable_total");
            }
            return Ok(());
        }
        let _slot = self.scan_slots.acquire();
        for (digest, name) in files {
            let hex = digest_hex(&digest).unwrap();
            let rec = self
                .scanner
                .scan_blob(&self.store, hex, &name)
                .map_err(OciError::internal)?;
            self.metrics.inc("scans_total");
            if let Some(f) = rec.blocking(self.scanner.policy.block_on) {
                self.metrics.inc("scans_blocked_total");
                super::metrics::log_event(
                    "warn",
                    "scan_blocked",
                    serde_json::json!({ "repo": _repo, "digest": digest, "file": name, "finding": f.id, "severity": f.severity }),
                );
                let mut e = OciError::denied(format!(
                    "{name} ({digest}) was blocked by the scan: {} ({}) {}",
                    f.id, f.severity, f.title
                ));
                e.detail = Some(
                    serde_json::json!({ "digest": digest, "file": name, "finding": f.id, "severity": f.severity }),
                );
                return Err(e);
            }
        }
        Ok(())
    }

    /// The scan result of every file of a manifest, for the referrer artifact and the HF API.
    pub fn scan_results(&self, info: &ManifestInfo) -> Vec<super::scan::ScanRecord> {
        self.scan_manifest_files(info)
            .into_iter()
            .filter_map(|(digest, name)| {
                digest_hex(&digest).and_then(|h| self.scanner.cached(h, &name))
            })
            .collect()
    }

    /// Writes the scan summary of a manifest as a referrer artifact (`application/vnd.llmman.scan.v1+json`).
    fn publish_scan_artifact(
        &self,
        repo: &str,
        digest: &str,
        info: &ManifestInfo,
    ) -> Result<(), String> {
        if !self.scanner.policy.enabled {
            return Ok(());
        }
        let results = self.scan_results(info);
        if results.is_empty() {
            return Ok(());
        }
        let findings: Vec<&super::scan::ScanRecord> = results.iter().collect();
        let doc = sorted_json(serde_json::json!({
            "subject": digest,
            "scanner": super::scan::current_scanner(),
            "files": findings,
        }))
        .map_err(|e| e.to_string())?;
        let blob = self.store.put_small(&doc).map_err(|e| e.to_string())?;
        let empty = self.store.put_small(b"{}").map_err(|e| e.to_string())?;
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": MT_OCI_MANIFEST,
            "artifactType": ARTIFACT_SCAN,
            "config": { "mediaType": "application/vnd.oci.empty.v1+json", "digest": empty.digest, "size": 2 },
            "layers": [{ "mediaType": ARTIFACT_SCAN, "digest": blob.digest, "size": blob.size }],
            "subject": { "mediaType": info.media_type, "digest": digest, "size": info.size },
            "annotations": { "org.opencontainers.image.created": results[0].scanned_at },
        });
        let body = sorted_json(manifest).map_err(|e| e.to_string())?;
        let m = self.store.put_small(&body).map_err(|e| e.to_string())?;
        for d in [&empty.digest, &blob.digest] {
            self.link_blob(repo, digest_hex(d).unwrap())
                .map_err(|e| e.message)?;
        }
        self.mark_manifest(repo, &m.digest).map_err(|e| e.message)?;
        self.reload_repo(repo);
        Ok(())
    }

    pub fn delete_manifest(&self, repo: &str, reference: &Reference<'_>) -> Result<(), OciError> {
        // remove_tag takes the publication guard itself. Keep this call out
        // of this method's guard so a waiting sweep cannot block a nested read.
        if let Reference::Tag(t) = reference {
            // Deleting a tag removes the tag only; the digest stays addressable if it has other names.
            return if self.remove_tag(repo, t)? {
                Ok(())
            } else {
                Err(OciError::manifest_unknown(t))
            };
        }
        let _publishing = self.publication.read().unwrap_or_else(|e| e.into_inner());
        let digest = match reference {
            Reference::Digest(d) => {
                let was_pending = self.cancel_pending(repo, d);
                if !self.repos.has_manifest(repo, d) {
                    return if was_pending {
                        Ok(())
                    } else {
                        Err(OciError::manifest_unknown(d))
                    };
                }
                (*d).to_string()
            }
            Reference::Tag(_) => unreachable!("tag deletes return before taking the guard"),
        };
        for (tag, d) in self.tag_digests(repo) {
            if d.digest == digest {
                self.store
                    .oci
                    .remove_exact(&self.tag_ref(repo, &tag))
                    .map_err(OciError::internal)?;
            }
        }
        if let (Some(dir), Some(hex)) = (self.marker_dir(repo, "manifests"), digest_hex(&digest)) {
            ignore_not_found(std::fs::remove_file(dir.join(hex))).map_err(OciError::internal)?;
        }
        self.reload_repo(repo);
        Ok(())
    }

    /// Descriptors of the manifests naming `subject`, optionally of one artifact type.
    pub fn referrers(&self, repo: &str, subject: &str, artifact_type: Option<&str>) -> Vec<Value> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for d in self.repos.referrers_of(repo, subject) {
            if self.is_quarantined_digest(repo, &d) {
                continue;
            }
            let Ok(raw) = self.store.oci.read_blob(&d) else {
                continue;
            };
            let Ok(info) = parse_manifest(&raw, None) else {
                continue;
            };
            let at = info.effective_artifact_type();
            if artifact_type.is_some_and(|f| f != at) || !seen.insert(d.clone()) {
                continue;
            }
            let mut desc = serde_json::json!({
                "mediaType": info.media_type, "digest": d, "size": info.size, "artifactType": at,
            });
            if !info.annotations.is_empty() {
                desc["annotations"] = serde_json::json!(info.annotations);
            }
            out.push(desc);
        }
        // A cosign signature is a referrer of the manifest it signs: its tag names the subject.
        let sig_tag = sign::signature_tag(subject);
        if let Some(d) = self.resolve_tag(repo, &sig_tag) {
            if seen.insert(d.digest.clone())
                && artifact_type.is_none_or(|f| f == sign::SIGNATURE_MEDIA_TYPE)
            {
                out.push(serde_json::json!({
                    "mediaType": MT_OCI_MANIFEST, "digest": d.digest, "size": d.size,
                    "artifactType": sign::SIGNATURE_MEDIA_TYPE,
                }));
            }
        }
        out.sort_by(|a, b| a["digest"].as_str().cmp(&b["digest"].as_str()));
        out
    }

    /// The identities a signature of `repo` may claim on a request to `host`.
    pub fn identities(&self, repo: &str, host: &str) -> Vec<String> {
        let mut ids = vec![format!("{host}/{repo}")];
        if let Some(p) = &self.opts.public_host {
            ids.push(format!("{p}/{repo}"));
        }
        ids
    }

    /// Writes (or extends) the hub's cosign signature of `digest`.
    pub fn sign_manifest(&self, repo: &str, digest: &str, host: &str) -> anyhow::Result<()> {
        let Some(signer) = &self.signer else {
            return Ok(());
        };
        let host = self.opts.public_host.as_deref().unwrap_or(host);
        let identity = format!("{host}/{repo}");
        let payload = sign::payload(&identity, digest);
        // Read, extend and write the signature manifest as one step: a client's own signature
        // pushed meanwhile (see `commit`) is merged, not replaced.
        let lock = self.ref_lock(repo, &sign::signature_tag(digest));
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let existing = self.signature_layers(repo, digest);
        if existing
            .iter()
            .any(|(p, sig)| p == &payload && self.trust.verify(p, sig) == Some("hub"))
        {
            return Ok(());
        }
        let raw = signer.sign(&payload)?;
        let b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, raw);
        let blob = self
            .store
            .put_small(&payload)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let config = self
            .store
            .put_small(sign::EMPTY_CONFIG)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut layers: Vec<Value> = self
            .signature_manifest(repo, digest)
            .map(|v| v["layers"].as_array().cloned().unwrap_or_default())
            .unwrap_or_default();
        anyhow::ensure!(
            layers.len() < sign::MAX_SIGNATURES,
            "{digest} already has the most signatures"
        );
        layers.push(serde_json::json!({
            "mediaType": sign::SIGNATURE_MEDIA_TYPE,
            "digest": blob.digest,
            "size": blob.size,
            "annotations": { sign::SIGNATURE_ANNOTATION: b64 },
        }));
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": MT_OCI_MANIFEST,
            "config": { "mediaType": sign::EMPTY_CONFIG_MEDIA_TYPE, "digest": config.digest, "size": config.size },
            "layers": layers,
        });
        let body = sorted_json(manifest)?;
        let m = self
            .store
            .put_small(&body)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        for d in [&blob.digest, &config.digest] {
            self.link_blob(repo, digest_hex(d).unwrap())
                .map_err(|e| anyhow::anyhow!("{}", e.message))?;
        }
        self.store.oci.tag_durable(
            Descriptor {
                media_type: MT_OCI_MANIFEST.into(),
                digest: m.digest.clone(),
                size: m.size,
                annotations: None,
            },
            &self.tag_ref(repo, &sign::signature_tag(digest)),
        )?;
        self.reload_repo(repo);
        Ok(())
    }

    fn signature_manifest(&self, repo: &str, digest: &str) -> Option<Value> {
        let d = self.resolve_tag(repo, &sign::signature_tag(digest))?;
        serde_json::from_slice(&self.store.oci.read_blob(&d.digest).ok()?).ok()
    }

    /// `(payload, DER signature)` of every signature layer of `digest`.
    fn signature_layers(&self, repo: &str, digest: &str) -> Vec<(Vec<u8>, Vec<u8>)> {
        let Some(m) = self.signature_manifest(repo, digest) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for l in m["layers"].as_array().into_iter().flatten() {
            let (Some(d), Some(b64)) = (
                l["digest"].as_str(),
                l["annotations"][sign::SIGNATURE_ANNOTATION].as_str(),
            ) else {
                continue;
            };
            let Ok(payload) = self.store.oci.read_blob(d) else {
                continue;
            };
            if let Ok(sig) = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64)
            {
                out.push((payload, sig));
            }
        }
        out
    }

    /// Every signature found for `digest` with whether a trusted key verifies it.
    pub fn signatures(&self, repo: &str, digest: &str, host: &str) -> Vec<sign::SignatureInfo> {
        let identities = self.identities(repo, host);
        let Some(m) = self.signature_manifest(repo, digest) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for l in m["layers"].as_array().into_iter().flatten() {
            let (Some(d), Some(b64)) = (
                l["digest"].as_str(),
                l["annotations"][sign::SIGNATURE_ANNOTATION].as_str(),
            ) else {
                continue;
            };
            let Ok(payload) = self.store.oci.read_blob(d) else {
                continue;
            };
            let claimed = serde_json::from_slice::<Value>(&payload)
                .ok()
                .and_then(|v| {
                    v["critical"]["identity"]["docker-reference"]
                        .as_str()
                        .map(str::to_string)
                })
                .unwrap_or_default();
            let checked = sign::check_layer(&payload, b64, digest, &identities, &self.trust);
            let signer = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64)
                .ok()
                .and_then(|sig| self.trust.verify(&payload, &sig).map(str::to_string));
            out.push(sign::SignatureInfo {
                payload_digest: d.to_string(),
                signer: signer.or_else(|| checked.clone().ok()),
                verified: checked.is_ok(),
                claimed_reference: claimed,
            });
        }
        out
    }

    /// Whether a key other than the hub's own signed `digest` (the `--require-signature` test).
    fn has_trusted_signature(&self, repo: &str, digest: &str, host: &str) -> bool {
        self.signatures(repo, digest, host)
            .iter()
            .any(|s| s.verified && s.signer.as_deref() != Some("hub"))
    }
}

/// A counting semaphore bounding concurrent scans (and so their memory).
struct Slots {
    free: Mutex<usize>,
    cv: std::sync::Condvar,
}

struct Slot<'a>(&'a Slots);

impl Slots {
    fn new(n: usize) -> Slots {
        Slots {
            free: Mutex::new(n),
            cv: std::sync::Condvar::new(),
        }
    }
    fn acquire(&self) -> Slot<'_> {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        while *g == 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        *g -= 1;
        Slot(self)
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.0.cv.notify_one();
    }
}

/// Counts a background scan until it ends.
struct ScanWorker(Arc<Hub>);

impl Drop for ScanWorker {
    fn drop(&mut self) {
        self.0
            .scan_workers
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

enum OwnedRef {
    Tag(String),
    Digest(String),
}

impl OwnedRef {
    fn as_ref(&self) -> Reference<'_> {
        match self {
            OwnedRef::Tag(t) => Reference::Tag(t),
            OwnedRef::Digest(d) => Reference::Digest(d),
        }
    }
}

/// The name a layer is scanned under when its annotations give none.
pub fn default_layer_name(media_type: &str) -> String {
    let m = media_type;
    if m.contains("+gzip") || m.contains("gzip") {
        "layer.tar.gz".into()
    } else if m.contains("+zstd") {
        "layer.tar.zst".into()
    } else if m.contains("tar") {
        "layer.tar".into()
    } else if m.ends_with("+json") || m.ends_with("/json") {
        "layer.json".into()
    } else {
        "layer".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::scan::ScanPolicy;

    #[test]
    fn host_qualified_repo_does_not_alias_a_plain_one() {
        let (plain, qualified) = (
            ref_for("hub.local", "x", "v1"),
            ref_for("hub.local", "hub.local/x", "v1"),
        );
        assert_ne!(plain, qualified);
        assert_eq!(split_ref("hub.local", &plain).unwrap().0, "x");
        assert_eq!(split_ref("hub.local", &qualified).unwrap().0, "hub.local/x");
    }

    fn open_hub(dir: &std::path::Path, mode: ScanMode) -> Arc<Hub> {
        let mut o = HubOptions::new(dir);
        o.scan = ScanPolicy {
            image_layers: false,
            enabled: true,
            block_on: None,
            mode,
        };
        o.scan_concurrency = 1;
        Hub::open(o).unwrap()
    }

    /// A manifest of one layer and an empty config, blobs stored and linked to `repo`.
    fn manifest_of(hub: &Hub, repo: &str, n: u8) -> Bytes {
        let layer = hub.store.put_small(&[n; 40]).unwrap();
        let cfg = hub.store.put_small(b"{}").unwrap();
        for d in [&layer, &cfg] {
            hub.link_blob(repo, digest_hex(&d.digest).unwrap()).unwrap();
        }
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "schemaVersion": 2, "mediaType": MT_OCI_MANIFEST,
                "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cfg.digest, "size": 2 },
                "layers": [{ "mediaType": "application/octet-stream", "digest": layer.digest, "size": 40 }],
            }))
            .unwrap(),
        )
    }

    fn put(hub: &Arc<Hub>, repo: &str, tag: &str, n: u8) -> Result<Published, OciError> {
        let body = manifest_of(hub, repo, n);
        let ctx = PublishCtx {
            host: "h",
            principal: "p",
            protocol: Protocol::Oci,
        };
        hub.put_manifest(repo, &Reference::Tag(tag), body, None, &ctx)
    }

    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "{what}");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn a_rebuild_from_disk_never_replaces_a_newer_link() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Inline);
        hub.repos.ensure("o/r");
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    hub.reload_repo("o/r");
                }
            });
            for i in 0..400u32 {
                let hex = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(i.to_le_bytes()));
                hub.link_blob("o/r", &hex).unwrap();
                assert!(hub.repos.blob_visible("o/r", &hex), "link {i} was lost");
            }
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    }

    #[test]
    fn a_clean_stop_keeps_the_data_of_open_uploads() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Inline);
        let session = hub.uploads.create(&hub.store, "o/r").unwrap();
        session
            .staged
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .write(b"abc")
            .unwrap();
        let data = hub.store.dir.join("uploads").join(&session.id).join("data");
        drop(session);
        drop(hub);
        assert!(data.is_file());
    }

    #[test]
    fn a_session_is_reopened_once_and_removal_waits_for_an_append() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Inline);
        let session = hub.uploads.create(&hub.store, "o/r").unwrap();
        session
            .staged
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .write(b"abc")
            .unwrap();
        let id = session.id.clone();
        let kept = session.staged.lock().unwrap().take().unwrap().keep();
        assert!(kept.is_file());
        let fresh = Uploads::new(&hub.store.dir);
        let got: Vec<Arc<Session>> = std::thread::scope(|s| {
            let tasks: Vec<_> = (0..8)
                .map(|_| s.spawn(|| fresh.get(&id, "o/r").unwrap()))
                .collect();
            tasks.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(got.iter().all(|g| Arc::ptr_eq(g, &got[0])));
        assert!(kept.is_file(), "a second owner removed the staging file");
        assert_eq!(got[0].staged.lock().unwrap().as_ref().unwrap().size, 3);
        // removal takes the staging file out from under no one: later appends find no upload
        fresh.remove(&id);
        assert!(got[0].staged.lock().unwrap().is_none());
        assert!(!kept.exists());
        assert!(fresh.get(&id, "o/r").is_err());
    }

    #[test]
    fn gc_defers_while_a_manifest_is_waiting_to_publish() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Async);
        let slot = hub.scan_slots.acquire();
        let manifest = put(&hub, "o/r", "pending", 42).unwrap();
        assert!(manifest.quarantined);
        let layer = sha256_digest(&[42; 40]);
        let hex = digest_hex(&layer).unwrap();
        let sweep =
            || crate::hub::maint::gc(&hub, std::time::Duration::ZERO, false, false).unwrap();
        assert!(sweep().transfer_in_flight);
        assert!(hub.store.has_blob(hex));
        drop(slot);
        wait_for("manifest published", || hub.scans_running() == 0);
        assert_eq!(
            hub.resolve_tag("o/r", "pending").unwrap().digest,
            manifest.digest
        );
        assert!(!sweep().transfer_in_flight);
        assert!(hub.store.has_blob(hex));
    }

    #[test]
    fn deleting_a_tag_cancels_the_scan_that_would_publish_it_and_the_wait_is_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Async);
        let slot = hub.scan_slots.acquire();
        let p = put(&hub, "o/r", "t1", 1).unwrap();
        assert!(p.quarantined && hub.quarantined("o/r", "t1"));
        hub.delete_manifest("o/r", &Reference::Tag("t1")).unwrap();
        assert!(!hub.quarantined("o/r", "t1"));
        // a second update replaces the first wait; only the newest may publish
        put(&hub, "o/r", "t2", 2).unwrap();
        put(&hub, "o/r", "t2", 3).unwrap();
        for i in 0..MAX_PENDING_SCANS - 1 {
            put(&hub, "o/r", &format!("bound{i}"), 10 + i as u8).unwrap();
        }
        let refused = put(&hub, "o/r", "one-too-many", 99).unwrap_err();
        assert_eq!(refused.status, 429);
        drop(slot);
        wait_for("the scans end", || hub.scans_running() == 0);
        assert!(
            hub.resolve_tag("o/r", "t1").is_none(),
            "a deleted tag came back"
        );
        let newest = hub
            .resolve_tag("o/r", "t2")
            .expect("t2 is published")
            .digest;
        let want = sha256_digest(&manifest_of(&hub, "o/r", 3));
        assert_eq!(newest, want, "an older update replaced a newer one");
        assert!(!hub.quarantined("o/r", "t2"));
        put(&hub, "o/r", "one-too-many", 99).unwrap();
    }

    #[test]
    fn a_scan_a_restart_cut_short_is_recorded_and_the_old_tag_shows_again() {
        let dir = tempfile::tempdir().unwrap();
        let hub = open_hub(dir.path(), ScanMode::Inline);
        put(&hub, "o/r", "v1", 1).unwrap();
        let marker = hub.quarantine_path("o/r", "tag-v1").unwrap();
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, "sha256:x").unwrap();
        assert!(hub.quarantined("o/r", "v1"));
        hub.drop_interrupted_scans();
        assert!(!hub.quarantined("o/r", "v1"));
        let record =
            std::fs::read_to_string(hub.marker_dir("o/r", "blocked").unwrap().join("tag-v1"))
                .unwrap();
        assert!(record.contains("restart"), "{record}");
        assert!(hub.get_manifest("o/r", &Reference::Tag("v1")).is_ok());
    }

    #[test]
    fn a_repository_llmman_spelled_with_capitals_is_named_in_lowercase() {
        let name = "hf.co/Unsloth/Qwen3-GGUF:Q4_K_M";
        assert_eq!(
            parse_ref("hub.local", name),
            Some(("hf.co/Unsloth/Qwen3-GGUF".into(), "Q4_K_M".into()))
        );
        assert_eq!(
            split_ref("hub.local", name),
            Some(("hf.co/unsloth/qwen3-gguf".into(), "Q4_K_M".into()))
        );
        assert!(parse_ref("hub.local", "hf.co/Un sloth/x:t").is_none());
        assert!(parse_ref("hub.local", "hf.co/../x:t").is_none());
    }
}
