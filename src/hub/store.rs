//! The hub's storage engine: an llmman OCI Image Layout store of whole, byte-exact blob files plus
//! a rebuildable sidecar under `<root>/hub/` (docs/hub.md has the layout). Durability order of a
//! blob: staged data `fsync`ed, renamed into `blobs/sha256/`, directory `fsync`ed; recipes and
//! index entries follow the blob, manifests and tags follow every blob they reference.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use sha2::{Digest as _, Sha256};

use super::chunker::{self, ChunkId, ChunkRef, Format, Params};
use super::clone::{align_runs, copy_range, write_all_at, Cloner, Run};
use super::recipe::Recipe;
use crate::fsutil::is_older_than;
use crate::storage::OciStore;

/// Version of the sidecar layout under `<root>/hub/`. A store opened by an
/// older hub than the one that wrote it is refused; a sidecar of an older
/// version is rebuilt from `blobs/` and `manifests-v2/` (see docs/hub.md).
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkMode {
    /// Whole-blob de-duplication only.
    Off,
    /// Content-defined chunking of every file as plain bytes.
    Plain,
    /// Chunking aligned to safetensors and GGUF tensor boundaries.
    FormatAware,
}

#[derive(Debug, Clone)]
pub struct StoreConfig {
    pub chunking: ChunkMode,
    pub params: Params,
    /// Share matched ranges with block cloning when the filesystem allows it.
    pub clone_ranges: bool,
    /// Chunk and clone before a blob is published; otherwise right after.
    pub index_inline: bool,
    pub hash_threads: usize,
    /// Host component of the references the store keeps (`<host>/<repo>:<tag>`).
    pub store_host: String,
    /// `fsync` blob data and the directory entry before a blob is acknowledged. Turning it off
    /// trades crash durability for speed: a power failure can lose an acknowledged blob, but a
    /// blob is still only ever published by rename, so it is never half written.
    pub fsync: bool,
    /// Start writeback of staged data while it is still arriving (Linux `sync_file_range`), so the
    /// final `fsync` has little left to flush.
    pub write_behind: bool,
}

impl Default for StoreConfig {
    fn default() -> Self {
        StoreConfig {
            chunking: ChunkMode::FormatAware,
            params: Params::DEFAULT,
            clone_ranges: true,
            index_inline: true,
            hash_threads: std::thread::available_parallelism().map_or(2, |n| n.get().min(4)),
            store_host: "hub.local".into(),
            fsync: true,
            write_behind: true,
        }
    }
}

#[derive(Debug)]
pub enum StoreError {
    DigestMismatch {
        expected: String,
        actual: String,
    },
    /// Chunks a recipe names that the hub has neither stored nor pending.
    Missing(Vec<ChunkId>),
    Corrupt(String),
    Invalid(String),
    Injected(&'static str),
    Io(io::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::DigestMismatch { expected, actual } => {
                write!(f, "digest mismatch: expected {expected}, computed {actual}")
            }
            StoreError::Missing(ids) => write!(f, "{} chunks are missing", ids.len()),
            StoreError::Corrupt(m) | StoreError::Invalid(m) => f.write_str(m),
            StoreError::Injected(p) => write!(f, "injected fault at {p}"),
            StoreError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<io::Error> for StoreError {
    fn from(e: io::Error) -> Self {
        StoreError::Io(e)
    }
}

pub type StoreResult<T> = Result<T, StoreError>;

/// Test hook: fails the named step once, leaving whatever the step had
/// already done on disk, as a crash would.
#[derive(Default)]
pub struct Faults {
    armed: Mutex<Option<&'static str>>,
}

impl Faults {
    pub fn arm(&self, point: &'static str) {
        *self.armed.lock().unwrap() = Some(point);
    }

    pub fn point(&self, name: &'static str) -> StoreResult<()> {
        let mut armed = self.armed.lock().unwrap();
        if *armed == Some(name) {
            *armed = None;
            return Err(StoreError::Injected(name));
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Counters {
    pub blobs_ingested: AtomicU64,
    pub bytes_ingested: AtomicU64,
    pub whole_blob_hits: AtomicU64,
    pub whole_blob_hit_bytes: AtomicU64,
    pub chunk_matched_bytes: AtomicU64,
    pub cloned_bytes: AtomicU64,
    pub clone_lost_to_alignment_bytes: AtomicU64,
    pub bytes_served: AtomicU64,
    pub recipes_committed: AtomicU64,
    pub chunks_received: AtomicU64,
    pub chunks_received_bytes: AtomicU64,
    pub chunks_served_bytes: AtomicU64,
}

#[derive(Debug, Clone, Copy)]
struct Loc {
    blob: u32,
    offset: u64,
    len: u32,
}

#[derive(Default)]
struct ChunkIndex {
    blobs: Vec<String>,
    blob_ids: HashMap<String, u32>,
    map: HashMap<ChunkId, Loc>,
}

impl ChunkIndex {
    fn blob_id(&mut self, hex: &str) -> u32 {
        if let Some(id) = self.blob_ids.get(hex) {
            return *id;
        }
        let id = self.blobs.len() as u32;
        self.blobs.push(hex.to_string());
        self.blob_ids.insert(hex.to_string(), id);
        id
    }

    fn insert(&mut self, hex: &str, recipe: &Recipe) {
        let blob = self.blob_id(hex);
        for c in recipe.refs() {
            self.map.entry(c.id).or_insert(Loc {
                blob,
                offset: c.offset,
                len: c.len,
            });
        }
    }
}

/// A file being written whose bytes are hashed as they go.
pub struct Staged {
    pub path: PathBuf,
    pub file: File,
    hasher: Sha256,
    pub size: u64,
    defused: bool,
    /// A failed write could not be undone: the file no longer matches the hash.
    broken: bool,
    /// Offset up to which writeback has been started.
    flushed: u64,
    write_behind: bool,
}

/// Bytes written between two write-behind requests.
const WRITE_BEHIND_STEP: u64 = 8 << 20;

impl Staged {
    pub fn write(&mut self, data: &[u8]) -> io::Result<()> {
        if self.broken {
            return Err(io::Error::other("the staging file is inconsistent"));
        }
        if let Err(e) = self.file.write_all(data) {
            // Drop any partial block so a retry appends at the recorded size.
            self.broken = self
                .file
                .set_len(self.size)
                .and_then(|()| self.file.seek(io::SeekFrom::Start(self.size)))
                .is_err();
            return Err(e);
        }
        self.hasher.update(data);
        self.size += data.len() as u64;
        if self.write_behind && self.size - self.flushed >= WRITE_BEHIND_STEP {
            start_writeback(&self.file, self.flushed, self.size - self.flushed);
            self.flushed = self.size;
        }
        Ok(())
    }

    /// Reopens a staging file written earlier (an upload session after a
    /// restart), re-hashing what it holds.
    pub fn reopen(path: &Path) -> io::Result<Staged> {
        // Not O_APPEND: FICLONERANGE and copy_file_range refuse an append-mode
        // destination, and pwrite on one ignores its offset. Reading to the end
        // below leaves the cursor there for the next `write`.
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut size = 0u64;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            size += n as u64;
        }
        Ok(Staged {
            path: path.to_path_buf(),
            file,
            hasher,
            size,
            defused: false,
            broken: false,
            flushed: size,
            write_behind: true,
        })
    }

    /// The sha256 of everything written so far.
    pub fn hex_so_far(&self) -> String {
        hex::encode(self.hasher.clone().finalize())
    }

    /// Leaves the staging file in place when dropped (a simulated crash).
    pub fn defuse(&mut self) {
        self.defused = true;
    }

    /// Keeps the staging file: the owner (an upload session) removes it.
    pub fn keep(mut self) -> PathBuf {
        self.defused = true;
        self.path.clone()
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.defused {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobInfo {
    pub digest: String,
    pub size: u64,
    /// The blob was already stored: nothing was added.
    pub existed: bool,
}

/// What a sweep or a rebuild did.
#[derive(Debug, Default, Clone)]
pub struct Rebuilt {
    pub recipes: usize,
    pub chunks: usize,
    pub dropped: usize,
}

/// Group commit for the `blobs/` directory's `fsync`: publishers that renamed a blob before a
/// sync began are all covered by that one sync.
#[derive(Default)]
struct DirSync {
    state: Mutex<DirSyncState>,
    cv: std::sync::Condvar,
}

#[derive(Default)]
struct DirSyncState {
    requested: u64,
    covered: u64,
    running: bool,
}

/// At most `MAX_CHUNKERS` callers inside at once; the others wait.
#[derive(Default)]
struct Gate {
    inside: Mutex<usize>,
    cv: std::sync::Condvar,
}

const MAX_CHUNKERS: usize = 2;

struct GateGuard<'a>(&'a Gate);

impl Gate {
    fn enter(&self) -> GateGuard<'_> {
        let mut n = self.inside.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= MAX_CHUNKERS {
            n = self.cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
        GateGuard(self)
    }
}

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        *self.0.inside.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.0.cv.notify_one();
    }
}

pub struct HubStore {
    pub root: PathBuf,
    pub dir: PathBuf,
    pub oci: OciStore,
    pub cfg: StoreConfig,
    pub cloner: Arc<dyn Cloner>,
    pub faults: Faults,
    pub counters: Counters,
    index: RwLock<ChunkIndex>,
    seq: AtomicU64,
    dir_sync: DirSync,
    /// Chunking passes in progress: each holds up to (threads + 3) read blocks of 8 MiB.
    chunk_gate: Gate,
}

/// Whether the file starts like a gzip, zstd, xz or bzip2 stream. A change anywhere in one of
/// those changes every byte after it, so chunks of it are never shared with another blob and
/// indexing them on the way in would only delay the answer; a client of the hub protocol still
/// gets a recipe, built when it asks (`ensure_recipe`).
fn is_compressed_stream(file: &File) -> bool {
    let mut head = [0u8; 6];
    let n = chunker::read_full_at(file, &mut head, 0).unwrap_or(0);
    let h = &head[..n];
    h.starts_with(&[0x1f, 0x8b, 0x08])
        || h.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
        || h.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0])
        || h.starts_with(b"BZh")
}

/// Asks the kernel to start writing `[offset, offset+len)` out, without waiting for it.
#[cfg(target_os = "linux")]
fn start_writeback(file: &File, offset: u64, len: u64) {
    use std::os::fd::AsRawFd;
    // SAFETY: an advisory syscall on an open descriptor; failure only means no early writeback.
    unsafe {
        libc::sync_file_range(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            libc::SYNC_FILE_RANGE_WRITE,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn start_writeback(_file: &File, _offset: u64, _len: u64) {}

pub fn sync_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(path)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

pub fn is_hex_digest(hex: &str) -> bool {
    crate::hf::oci::is_sha256_hex(hex)
}

/// `sha256:<hex>` of `data`.
pub fn sha256_digest(data: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(data))
}

/// The hex of a `sha256:<hex>` digest, if it is one.
pub fn digest_hex(digest: &str) -> Option<&str> {
    digest.strip_prefix("sha256:").filter(|h| is_hex_digest(h))
}

/// SHA-256 of a file's bytes and, when `chunks` is given, whether every chunk
/// hashes to its id.
pub fn verify_file(file: &File, chunks: Option<&[ChunkRef]>) -> io::Result<(String, bool)> {
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut offset = 0u64;
    let mut ok = true;
    let mut at = 0usize;
    let mut open: Option<(blake3::Hasher, u64)> = None;
    loop {
        let n = chunker::read_full_at(file, &mut buf, offset)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        if let Some(chunks) = chunks {
            let mut rest = &buf[..n];
            while !rest.is_empty() {
                if open.is_none() {
                    let Some(c) = chunks.get(at) else {
                        ok = false;
                        break;
                    };
                    open = Some((blake3::Hasher::new(), u64::from(c.len)));
                }
                let (hasher, left) = open.as_mut().unwrap();
                let take = (*left).min(rest.len() as u64) as usize;
                hasher.update(&rest[..take]);
                *left -= take as u64;
                rest = &rest[take..];
                if *left == 0 {
                    let (h, _) = open.take().unwrap();
                    if h.finalize().as_bytes() != &chunks[at].id.0 {
                        ok = false;
                    }
                    at += 1;
                }
            }
        }
        offset += n as u64;
    }
    if let Some(chunks) = chunks {
        ok &= open.is_none() && at == chunks.len();
    }
    Ok((hex::encode(sha.finalize()), ok))
}

impl HubStore {
    pub fn open(
        root: impl AsRef<Path>,
        cfg: StoreConfig,
        cloner: Option<Box<dyn Cloner>>,
    ) -> anyhow::Result<HubStore> {
        use anyhow::Context as _;
        let root = root.as_ref().to_path_buf();
        let oci =
            OciStore::open(&root).with_context(|| format!("open store {}", root.display()))?;
        let dir = root.join("hub");
        for sub in [
            "tmp",
            "uploads",
            "recipes",
            "pending",
            "scans",
            "repos",
            "hf",
            "quarantine",
            "keys",
        ] {
            std::fs::create_dir_all(dir.join(sub))?;
        }
        let version_path = dir.join("VERSION");
        match std::fs::read(&version_path) {
            Ok(raw) => {
                let v: serde_json::Value =
                    serde_json::from_slice(&raw).context("parse hub/VERSION")?;
                let found = v.get("format").and_then(|f| f.as_u64()).unwrap_or(0);
                anyhow::ensure!(
                    found <= u64::from(FORMAT_VERSION),
                    "{} was written by a newer hub (sidecar format {found}, this build reads {FORMAT_VERSION}); \
                     upgrade, or delete {} to rebuild it with `llmman hub reindex`",
                    root.display(),
                    dir.display()
                );
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                crate::fsutil::write_atomic(
                    &version_path,
                    serde_json::to_string(&serde_json::json!({
                        "format": FORMAT_VERSION,
                        "chunker": chunker::CHUNKER_ID,
                        "created": chrono::Utc::now().to_rfc3339(),
                    }))?
                    .as_bytes(),
                )?;
            }
            Err(e) => return Err(e).context("read hub/VERSION"),
        }
        let cloner: Arc<dyn Cloner> = match cloner {
            Some(c) => c.into(),
            None => super::clone::detect(&dir.join("tmp")).into(),
        };
        let store = HubStore {
            root,
            dir,
            oci,
            cfg,
            cloner,
            faults: Faults::default(),
            counters: Counters::default(),
            index: RwLock::new(ChunkIndex::default()),
            seq: AtomicU64::new(0),
            dir_sync: DirSync::default(),
            chunk_gate: Gate::default(),
        };
        store.sweep_stale_tmp();
        store.rebuild_index()?;
        Ok(store)
    }

    /// `fsync` of `blobs/sha256` after the caller's rename; concurrent callers share one sync.
    fn sync_blobs_dir(&self) -> io::Result<()> {
        let ds = &self.dir_sync;
        let mine = {
            let mut g = ds.state.lock().unwrap_or_else(|e| e.into_inner());
            g.requested += 1;
            g.requested
        };
        let mut g = ds.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if g.covered >= mine {
                return Ok(());
            }
            if g.running {
                g = ds.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            g.running = true;
            let cover = g.requested;
            drop(g);
            let res = sync_dir(&self.blobs_dir());
            g = ds.state.lock().unwrap_or_else(|e| e.into_inner());
            g.running = false;
            if res.is_ok() {
                g.covered = g.covered.max(cover);
            }
            ds.cv.notify_all();
            res?;
        }
    }

    pub fn blob_path(&self, hex: &str) -> PathBuf {
        self.root.join("blobs").join("sha256").join(hex)
    }

    pub fn blobs_dir(&self) -> PathBuf {
        self.root.join("blobs").join("sha256")
    }

    fn unique(&self) -> String {
        format!(
            "{}-{}-{}",
            std::process::id(),
            self.seq.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos())
        )
    }

    pub fn tmp_path(&self, label: &str) -> PathBuf {
        self.dir
            .join("tmp")
            .join(format!("{label}-{}", self.unique()))
    }

    /// Removes staging files a crash left behind (older than an hour, which
    /// no live writer has been idle for).
    fn sweep_stale_tmp(&self) {
        let Ok(entries) = std::fs::read_dir(self.dir.join("tmp")) else {
            return;
        };
        for e in entries.flatten() {
            if is_older_than(&e.path(), std::time::Duration::from_secs(3600)) {
                let p = e.path();
                let _ = if p.is_dir() {
                    std::fs::remove_dir_all(p)
                } else {
                    std::fs::remove_file(p)
                };
            }
        }
    }

    /// Starts a staged write in the sidecar's tmp directory.
    pub fn new_staged(&self) -> io::Result<Staged> {
        let path = self.tmp_path("blob");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(Staged {
            path,
            file,
            hasher: Sha256::new(),
            size: 0,
            defused: false,
            broken: false,
            flushed: 0,
            write_behind: self.cfg.write_behind,
        })
    }

    /// A staging file at a path of the caller's choosing (an upload session).
    pub fn staged_at(&self, path: PathBuf) -> io::Result<Staged> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(Staged {
            path,
            file,
            hasher: Sha256::new(),
            size: 0,
            defused: false,
            broken: false,
            flushed: 0,
            write_behind: self.cfg.write_behind,
        })
    }

    /// Stores `data` as a blob (a manifest, a config, a small file).
    pub fn put_small(&self, data: &[u8]) -> StoreResult<BlobInfo> {
        let mut staged = self.new_staged()?;
        staged.write(data)?;
        self.publish(staged, None)
    }

    /// The size of the stored blob, if `hex` is stored as a regular file.
    pub fn blob_size(&self, hex: &str) -> Option<u64> {
        if !is_hex_digest(hex) {
            return None;
        }
        let meta = std::fs::symlink_metadata(self.blob_path(hex)).ok()?;
        meta.file_type().is_file().then_some(meta.len())
    }

    pub fn has_blob(&self, hex: &str) -> bool {
        self.blob_size(hex).is_some()
    }

    pub fn open_blob(&self, hex: &str) -> io::Result<File> {
        if !is_hex_digest(hex) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a sha256"));
        }
        crate::verify::open_regular_blob(&self.blob_path(hex))
            .map_err(|e| io::Error::new(io::ErrorKind::NotFound, e.to_string()))
    }

    /// Verifies and publishes a staged file as the blob it hashes to. With
    /// `expected` set (a `sha256:<hex>` digest), a different hash refuses it.
    pub fn publish(&self, mut staged: Staged, expected: Option<&str>) -> StoreResult<BlobInfo> {
        let hex = staged.hex_so_far();
        let digest = format!("sha256:{hex}");
        if let Some(exp) = expected {
            if !exp.eq_ignore_ascii_case(&digest) {
                return Err(StoreError::DigestMismatch {
                    expected: exp.to_string(),
                    actual: digest,
                });
            }
        }
        if staged.broken {
            // A failed write left a partial block the hash does not cover.
            return Err(io::Error::other("the staging file is inconsistent").into());
        }
        let size = staged.size;
        let dest = self.blob_path(&hex);
        if crate::hf::oci::is_reusable_blob(&dest, size) {
            crate::fsutil::touch(&dest);
            self.counters
                .whole_blob_hits
                .fetch_add(1, Ordering::Relaxed);
            self.counters
                .whole_blob_hit_bytes
                .fetch_add(size, Ordering::Relaxed);
            return Ok(BlobInfo {
                digest,
                size,
                existed: true,
            });
        }
        match self.publish_new(&mut staged, &hex, size) {
            Ok(()) => {}
            Err(e) => {
                if matches!(e, StoreError::Injected(_)) {
                    staged.defuse();
                }
                return Err(e);
            }
        }
        staged.defuse();
        self.counters.blobs_ingested.fetch_add(1, Ordering::Relaxed);
        self.counters
            .bytes_ingested
            .fetch_add(size, Ordering::Relaxed);
        Ok(BlobInfo {
            digest,
            size,
            existed: false,
        })
    }

    fn publish_new(&self, staged: &mut Staged, hex: &str, size: u64) -> StoreResult<()> {
        self.faults.point("publish.start")?;
        // A blob under two minimum chunks is one chunk or two and shares nothing worth a recipe
        // file and its fsyncs; it is chunked when a hub-protocol client asks for it (`ensure_recipe`).
        let worth =
            size >= 2 * u64::from(self.cfg.params.min) && !is_compressed_stream(&staged.file);
        let recipe = if self.cfg.chunking != ChunkMode::Off && self.cfg.index_inline && worth {
            Some(self.dedup_staged(&staged.file, hex, size)?)
        } else {
            None
        };
        self.faults.point("publish.after_dedup")?;
        if self.cfg.fsync {
            staged.file.sync_data()?;
        }
        self.faults.point("publish.after_sync")?;
        let dest = self.blob_path(hex);
        std::fs::create_dir_all(self.blobs_dir())?;
        if let Err(e) = std::fs::rename(&staged.path, &dest) {
            // Losing a race to an identical sibling is not an error (Windows refuses to replace an open file).
            if !crate::hf::oci::is_reusable_blob(&dest, size) {
                return Err(e.into());
            }
            let _ = std::fs::remove_file(&staged.path);
        }
        self.faults.point("publish.after_rename")?;
        if self.cfg.fsync {
            self.sync_blobs_dir()?;
        }
        if let Some(recipe) = recipe {
            self.faults.point("publish.before_recipe")?;
            self.register_recipe(hex, &recipe)?;
        }
        Ok(())
    }

    fn chunk_file(&self, file: &File, size: u64) -> io::Result<(Format, Vec<ChunkRef>)> {
        let params = self.cfg.params;
        let _turn = self.chunk_gate.enter();
        match self.cfg.chunking {
            ChunkMode::FormatAware => {
                chunker::chunk_whole_file(file, size, params, self.cfg.hash_threads)
            }
            _ => {
                let seg = [chunker::Segment {
                    start: 0,
                    end: size,
                }];
                Ok((
                    Format::Plain,
                    chunker::chunk_file(file, &seg, params, self.cfg.hash_threads)?,
                ))
            }
        }
    }

    /// Chunks `file` (still staged), shares the ranges other stored blobs
    /// already hold, and checks the result still hashes to `hex`.
    fn dedup_staged(&self, file: &File, hex: &str, size: u64) -> StoreResult<Recipe> {
        let (format, chunks) = self.chunk_file(file, size)?;
        let recipe = Recipe::from_chunks(size, self.cfg.params, format, &chunks);
        if self.cfg.clone_ranges && self.cloner.supported() {
            let runs = self.runs_for(&chunks);
            let matched: u64 = runs.iter().map(|r| r.len).sum();
            let (ops, lost) = align_runs(&runs, self.cloner.block_size());
            self.counters
                .chunk_matched_bytes
                .fetch_add(matched, Ordering::Relaxed);
            self.counters
                .clone_lost_to_alignment_bytes
                .fetch_add(lost, Ordering::Relaxed);
            let mut shared = 0u64;
            let mut wrote = false;
            let mut sources: HashMap<u32, Option<File>> = HashMap::new();
            for op in &ops {
                let src = sources.entry(op.src).or_insert_with(|| {
                    let hex = self.index.read().unwrap().blobs[op.src as usize].clone();
                    self.open_blob(&hex).ok()
                });
                let Some(src) = src else { continue };
                wrote = true;
                if self
                    .cloner
                    .clone_range(src, op.src_off, file, op.dst_off, op.len)?
                    == super::clone::CloneOutcome::Shared
                {
                    shared += op.len;
                }
            }
            // A copy overwrites the staged bytes too, so it is checked like a clone.
            if wrote {
                self.counters
                    .cloned_bytes
                    .fetch_add(shared, Ordering::Relaxed);
                file.sync_data()?;
                let (actual, ids_ok) = verify_file(file, Some(&chunks))?;
                if actual != hex || !ids_ok {
                    return Err(StoreError::Corrupt(format!(
                        "blob {hex} no longer matches after block cloning"
                    )));
                }
            }
        }
        Ok(recipe)
    }

    /// Consecutive chunks of the new file that are consecutive in one stored blob.
    fn runs_for(&self, chunks: &[ChunkRef]) -> Vec<Run> {
        let idx = self.index.read().unwrap();
        let mut runs: Vec<Run> = Vec::new();
        for c in chunks {
            let Some(loc) = idx.map.get(&c.id) else {
                continue;
            };
            if loc.len != c.len {
                continue;
            }
            if let Some(last) = runs.last_mut() {
                if last.src == loc.blob
                    && last.src_off + last.len == loc.offset
                    && last.dst_off + last.len == c.offset
                {
                    last.len += u64::from(c.len);
                    continue;
                }
            }
            runs.push(Run {
                dst_off: c.offset,
                len: u64::from(c.len),
                src: loc.blob,
                src_off: loc.offset,
            });
        }
        runs
    }

    fn recipe_path(&self, hex: &str) -> PathBuf {
        self.dir.join("recipes").join(&hex[..2]).join(hex)
    }

    pub fn register_recipe(&self, hex: &str, recipe: &Recipe) -> StoreResult<()> {
        let path = self.recipe_path(hex);
        std::fs::create_dir_all(path.parent().unwrap())?;
        crate::fsutil::write_atomic(&path, &recipe.encode())?;
        if self.cfg.fsync {
            sync_dir(path.parent().unwrap())?;
        }
        self.index.write().unwrap().insert(hex, recipe);
        Ok(())
    }

    pub fn read_recipe(&self, hex: &str) -> Option<Recipe> {
        if !is_hex_digest(hex) {
            return None;
        }
        Recipe::decode(&std::fs::read(self.recipe_path(hex)).ok()?).ok()
    }

    /// The recipe of a stored blob, computing and keeping it if the blob
    /// predates the index (an llmman-written store, or chunking was off).
    pub fn ensure_recipe(&self, hex: &str) -> StoreResult<Recipe> {
        if let Some(r) = self.read_recipe(hex) {
            return Ok(r);
        }
        let file = self.open_blob(hex)?;
        let size = file.metadata()?.len();
        let (format, chunks) = self.chunk_file(&file, size)?;
        let recipe = Recipe::from_chunks(size, self.cfg.params, format, &chunks);
        self.register_recipe(hex, &recipe)?;
        Ok(recipe)
    }

    /// Drops the in-memory index and rebuilds it from the recipe files whose blob still exists.
    pub fn rebuild_index(&self) -> anyhow::Result<Rebuilt> {
        let mut fresh = ChunkIndex::default();
        let mut out = Rebuilt::default();
        let top = self.dir.join("recipes");
        let mut files = Vec::new();
        for shard in std::fs::read_dir(&top)?.flatten() {
            if let Ok(inner) = std::fs::read_dir(shard.path()) {
                files.extend(inner.flatten().map(|e| e.path()));
            }
        }
        files.sort();
        for path in files {
            let Some(hex) = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
            else {
                continue;
            };
            // Only recipes: a writer's temp file in the same directory is not ours to remove.
            if !is_hex_digest(&hex) {
                continue;
            }
            let live = self.blob_size(&hex);
            let recipe = std::fs::read(&path)
                .ok()
                .and_then(|b| Recipe::decode(&b).ok());
            match (live, recipe) {
                (Some(size), Some(r)) if r.size == size => {
                    out.chunks += r.chunks.len();
                    out.recipes += 1;
                    fresh.insert(&hex, &r);
                }
                _ => {
                    out.dropped += 1;
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        *self.index.write().unwrap() = fresh;
        Ok(out)
    }

    /// Chunks every stored blob that has no recipe (after a reindex, or for
    /// a store llmman wrote).
    pub fn index_missing_recipes(&self) -> anyhow::Result<usize> {
        let mut n = 0;
        for entry in std::fs::read_dir(self.blobs_dir())?.flatten() {
            let Some(hex) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if !is_hex_digest(&hex) || self.read_recipe(&hex).is_some() {
                continue;
            }
            if self.ensure_recipe(&hex).is_ok() {
                n += 1;
            }
        }
        Ok(n)
    }

    /// Whether the chunk can be read: from a stored blob that still exists, or pending.
    pub fn has_chunk(&self, id: &ChunkId) -> bool {
        let indexed = {
            let idx = self.index.read().unwrap();
            idx.map
                .get(id)
                .is_some_and(|loc| self.has_blob(&idx.blobs[loc.blob as usize]))
        };
        indexed || self.pending_path(id).is_file()
    }

    pub fn chunk_count(&self) -> usize {
        self.index.read().unwrap().map.len()
    }

    /// The bytes of a chunk from the blob that holds it, checked against its id.
    pub fn read_chunk(&self, id: &ChunkId) -> Option<Vec<u8>> {
        let loc = *self.index.read().unwrap().map.get(id)?;
        let hex = self
            .index
            .read()
            .unwrap()
            .blobs
            .get(loc.blob as usize)?
            .clone();
        let file = self.open_blob(&hex).ok()?;
        let mut buf = vec![0u8; loc.len as usize];
        if chunker::read_full_at(&file, &mut buf, loc.offset).ok()? != buf.len() {
            return None;
        }
        (ChunkId::of(&buf) == *id).then_some(buf)
    }

    fn pending_path(&self, id: &ChunkId) -> PathBuf {
        self.dir.join("pending").join(id.to_hex())
    }

    /// Keeps a client-sent chunk until a recipe names it. The id is the
    /// blake3 of the bytes, checked here; a chunk is never trusted by name.
    pub fn put_pending(&self, id: &ChunkId, data: &[u8]) -> StoreResult<()> {
        if ChunkId::of(data) != *id {
            return Err(StoreError::Invalid(
                "chunk bytes do not hash to the chunk id".into(),
            ));
        }
        let path = self.pending_path(id);
        // A file a crash left empty or torn is replaced, not trusted.
        if path.is_file() && self.read_pending(id).is_some() {
            crate::fsutil::touch(&path);
            return Ok(());
        }
        let tmp = self.tmp_path("chunk");
        {
            // No fsync: a pending chunk is only an input. It is verified when a recipe consumes it,
            // the blob it ends up in is fsynced before it is published, and a chunk a crash took is
            // a 409 that makes the client send it again.
            let mut f = File::create(&tmp)?;
            f.write_all(data)?;
        }
        std::fs::rename(&tmp, &path)?;
        self.counters
            .chunks_received
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .chunks_received_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Forgets a pending chunk once a blob that used it is stored.
    pub fn drop_pending(&self, id: &ChunkId) {
        let _ = std::fs::remove_file(self.pending_path(id));
    }

    fn read_pending(&self, id: &ChunkId) -> Option<Vec<u8>> {
        let data = std::fs::read(self.pending_path(id)).ok()?;
        (ChunkId::of(&data) == *id).then_some(data)
    }

    /// Builds the blob `digest` from the chunks of `recipe`: ranges other
    /// blobs hold are cloned or copied, the rest come from pending chunks.
    pub fn commit_recipe(&self, digest: &str, recipe: &Recipe) -> StoreResult<BlobInfo> {
        let hex = digest_hex(digest)
            .ok_or_else(|| StoreError::Invalid(format!("invalid digest {digest}")))?;
        if !recipe.is_consistent() {
            return Err(StoreError::Invalid(
                "recipe chunk lengths do not add up".into(),
            ));
        }
        if recipe.chunks.iter().any(|(_, l)| *l > 64 << 20) {
            return Err(StoreError::Invalid("recipe has a chunk over 64 MiB".into()));
        }
        if crate::hf::oci::is_reusable_blob(&self.blob_path(hex), recipe.size) {
            crate::fsutil::touch(&self.blob_path(hex));
            return Ok(BlobInfo {
                digest: digest.to_string(),
                size: recipe.size,
                existed: true,
            });
        }
        let refs = recipe.refs();
        let mut missing = Vec::new();
        let mut runs: Vec<Run> = Vec::new();
        let mut pending: Vec<ChunkRef> = Vec::new();
        {
            let idx = self.index.read().unwrap();
            let mut alive: HashMap<u32, bool> = HashMap::new();
            for c in &refs {
                match idx.map.get(&c.id) {
                    Some(loc)
                        if loc.len == c.len
                            && *alive.entry(loc.blob).or_insert_with(|| {
                                self.has_blob(&idx.blobs[loc.blob as usize])
                            }) =>
                    {
                        if let Some(last) = runs.last_mut() {
                            if last.src == loc.blob
                                && last.src_off + last.len == loc.offset
                                && last.dst_off + last.len == c.offset
                            {
                                last.len += u64::from(c.len);
                                continue;
                            }
                        }
                        runs.push(Run {
                            dst_off: c.offset,
                            len: u64::from(c.len),
                            src: loc.blob,
                            src_off: loc.offset,
                        });
                    }
                    _ if self.pending_path(&c.id).is_file() => pending.push(*c),
                    _ => missing.push(c.id),
                }
            }
        }
        if !missing.is_empty() {
            missing.sort();
            missing.dedup();
            return Err(StoreError::Missing(missing));
        }
        let mut staged = self.new_staged()?;
        staged.file.set_len(recipe.size)?;
        let result = (|| -> StoreResult<()> {
            let block = self.cloner.block_size();
            let mut sources: HashMap<u32, Option<File>> = HashMap::new();
            let mut lost_runs = Vec::new();
            for run in &runs {
                let src = sources.entry(run.src).or_insert_with(|| {
                    let hex = self.index.read().unwrap().blobs[run.src as usize].clone();
                    self.open_blob(&hex).ok()
                });
                match src {
                    Some(src) => {
                        let (ops, _) = if self.cloner.supported() && self.cfg.clone_ranges {
                            align_runs(std::slice::from_ref(run), block)
                        } else {
                            (Vec::new(), 0)
                        };
                        let mut at = run.dst_off;
                        let end = run.dst_off + run.len;
                        let mut shared = 0;
                        for op in &ops {
                            if op.dst_off > at {
                                copy_range(
                                    src,
                                    run.src_off + (at - run.dst_off),
                                    &staged.file,
                                    at,
                                    op.dst_off - at,
                                )?;
                            }
                            if self.cloner.clone_range(
                                src,
                                op.src_off,
                                &staged.file,
                                op.dst_off,
                                op.len,
                            )? == super::clone::CloneOutcome::Shared
                            {
                                shared += op.len;
                            }
                            at = op.dst_off + op.len;
                        }
                        if at < end {
                            copy_range(
                                src,
                                run.src_off + (at - run.dst_off),
                                &staged.file,
                                at,
                                end - at,
                            )?;
                        }
                        self.counters
                            .chunk_matched_bytes
                            .fetch_add(run.len, Ordering::Relaxed);
                        self.counters
                            .cloned_bytes
                            .fetch_add(shared, Ordering::Relaxed);
                        self.counters
                            .clone_lost_to_alignment_bytes
                            .fetch_add(run.len - shared, Ordering::Relaxed);
                    }
                    None => lost_runs.push(run.clone()),
                }
            }
            if !lost_runs.is_empty() {
                return Err(StoreError::Corrupt(
                    "a blob the chunk index points at is gone".into(),
                ));
            }
            // Every unreadable chunk is named at once: the client resends the lot in one retry.
            let mut unreadable = Vec::new();
            for c in &pending {
                match self.read_pending(&c.id) {
                    Some(data) => write_all_at(&staged.file, &data, c.offset)?,
                    None => unreadable.push(c.id),
                }
            }
            if !unreadable.is_empty() {
                unreadable.sort();
                unreadable.dedup();
                return Err(StoreError::Missing(unreadable));
            }
            if self.cfg.fsync {
                staged.file.sync_data()?;
            }
            let (actual, ids_ok) = verify_file(&staged.file, Some(&refs))?;
            if actual != hex {
                return Err(StoreError::DigestMismatch {
                    expected: digest.to_string(),
                    actual: format!("sha256:{actual}"),
                });
            }
            if !ids_ok {
                return Err(StoreError::Invalid(
                    "recipe chunk ids do not match the assembled bytes".into(),
                ));
            }
            self.faults.point("recipe.after_assemble")?;
            let dest = self.blob_path(hex);
            std::fs::rename(&staged.path, &dest)?;
            if self.cfg.fsync {
                self.sync_blobs_dir()?;
            }
            self.register_recipe(hex, recipe)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                staged.defuse();
                self.counters
                    .recipes_committed
                    .fetch_add(1, Ordering::Relaxed);
                self.counters.blobs_ingested.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bytes_ingested
                    .fetch_add(recipe.size, Ordering::Relaxed);
                Ok(BlobInfo {
                    digest: digest.to_string(),
                    size: recipe.size,
                    existed: false,
                })
            }
            Err(e) => {
                if matches!(e, StoreError::Injected(_)) {
                    staged.defuse();
                }
                Err(e)
            }
        }
    }

    /// Deletes pending chunks older than `age`.
    pub fn sweep_pending(&self, age: std::time::Duration) -> usize {
        let mut n = 0;
        if let Ok(entries) = std::fs::read_dir(self.dir.join("pending")) {
            for e in entries.flatten() {
                if is_older_than(&e.path(), age) && std::fs::remove_file(e.path()).is_ok() {
                    n += 1;
                }
            }
        }
        n
    }

    /// Every stored blob as `(hex, path)`.
    pub fn list_blobs(&self) -> Vec<(String, PathBuf)> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(self.blobs_dir()) {
            for e in entries.flatten() {
                if let Some(name) = e.file_name().to_str() {
                    if is_hex_digest(name) {
                        out.push((name.to_string(), e.path()));
                    }
                }
            }
        }
        out.sort();
        out
    }

    pub fn usage(&self) -> super::clone::Usage {
        super::clone::usage_of(self.list_blobs().into_iter().map(|(_, p)| p))
    }

    /// Reads a blob range for serving, without a mapping. Returns the bytes read.
    pub fn read_blob_range(&self, file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        let n = chunker::read_full_at(file, buf, offset)?;
        self.counters
            .bytes_served
            .fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::hub::chunker::tests::prng_bytes;
    use crate::hub::clone::{CopyCloner, RecordingCloner};

    pub(crate) fn small_cfg() -> StoreConfig {
        StoreConfig {
            params: Params {
                min: 256,
                avg: 1024,
                max: 4096,
            },
            hash_threads: 2,
            ..StoreConfig::default()
        }
    }

    pub(crate) fn temp_store(cloner: Box<dyn Cloner>) -> (tempfile::TempDir, HubStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = HubStore::open(dir.path(), small_cfg(), Some(cloner)).unwrap();
        (dir, store)
    }

    pub(crate) fn put(store: &HubStore, data: &[u8]) -> BlobInfo {
        let mut s = store.new_staged().unwrap();
        s.write(data).unwrap();
        store.publish(s, None).unwrap()
    }

    #[test]
    fn publish_verifies_and_is_whole_blob_dedup() {
        let (_d, store) = temp_store(Box::new(CopyCloner));
        let data = prng_bytes(1, 50_000);
        let a = put(&store, &data);
        assert!(!a.existed);
        let b = put(&store, &data);
        assert!(b.existed);
        assert_eq!(a.digest, b.digest);
        let on_disk = std::fs::read(store.blob_path(digest_hex(&a.digest).unwrap())).unwrap();
        assert_eq!(on_disk, data, "the blob file holds the exact bytes");
        let mut s = store.new_staged().unwrap();
        s.write(&data).unwrap();
        let err = store
            .publish(s, Some(&format!("sha256:{}", "0".repeat(64))))
            .unwrap_err();
        assert!(matches!(err, StoreError::DigestMismatch { .. }));
        assert_eq!(std::fs::read_dir(store.dir.join("tmp")).unwrap().count(), 0);
    }

    #[test]
    fn publish_refuses_a_broken_stage_even_for_an_existing_blob() {
        let (_d, store) = temp_store(Box::new(CopyCloner));
        let data = prng_bytes(2, 1000);
        put(&store, &data);
        let mut s = store.new_staged().unwrap();
        s.write(&data).unwrap();
        s.broken = true;
        assert!(store.publish(s, None).is_err());
    }

    /// The default cloner (what `hub serve` uses) on the real filesystem: gated
    /// on the data dir's filesystem cloning.
    #[cfg(target_os = "linux")]
    #[test]
    fn default_cloner_shares_extents_on_a_reflink_filesystem() {
        let dir = tempfile::tempdir_in(std::env::temp_dir()).unwrap();
        let store = HubStore::open(dir.path(), small_cfg(), None).unwrap();
        if !store.cloner.supported() {
            eprintln!(
                "SKIPPED default_cloner_shares_extents_on_a_reflink_filesystem: {} has no reflink ({}); \
                 run with TMPDIR on btrfs or XFS with reflink=1",
                dir.path().display(),
                store.cloner.name()
            );
            return;
        }
        let block = store.cloner.block_size() as usize;
        let base = prng_bytes(11, block * 256);
        put(&store, &base);
        let mut edited = base.clone();
        for b in &mut edited[block * 100..block * 100 + 100] {
            *b ^= 0xff;
        }
        let info = put(&store, &edited);
        let on_disk = std::fs::read(store.blob_path(digest_hex(&info.digest).unwrap())).unwrap();
        assert_eq!(on_disk, edited);
        assert!(store.counters.cloned_bytes.load(Ordering::Relaxed) > 0);
        let u = store.usage();
        assert!(
            u.shared_extent_bytes.unwrap_or(0) > 0,
            "clones happened but no shared extent was measured: {u:?}"
        );
        assert!(u.stored_bytes() < u.logical_bytes, "{u:?}");
    }

    /// An upload session stages through `staged_at` and `reopen`; their files must
    /// accept positioned writes and clones, which an append-mode file does not.
    #[test]
    fn upload_session_staging_files_take_clones_at_their_offsets() {
        let (_d, store) = temp_store(Box::new(RecordingCloner::new(4096)));
        let base = prng_bytes(21, 300_000);
        put(&store, &base);
        for (round, reopen) in [false, true].into_iter().enumerate() {
            let mut edited = base.clone();
            for b in &mut edited[150_000..150_100] {
                *b ^= 0xff ^ round as u8;
            }
            let path = store.dir.join("uploads").join(format!("session-{round}"));
            let mut staged = store.staged_at(path.clone()).unwrap();
            if reopen {
                staged.write(&edited[..100_000]).unwrap();
                staged.defuse();
                drop(staged);
                staged = Staged::reopen(&path).unwrap();
                staged.write(&edited[100_000..]).unwrap();
            } else {
                staged.write(&edited).unwrap();
            }
            let before = store.counters.cloned_bytes.load(Ordering::Relaxed);
            let info = store.publish(staged, None).unwrap();
            let on_disk =
                std::fs::read(store.blob_path(digest_hex(&info.digest).unwrap())).unwrap();
            assert!(
                on_disk == edited,
                "round {round}: the cloned blob differs from the upload"
            );
            assert!(store.counters.cloned_bytes.load(Ordering::Relaxed) > before);
        }
    }

    #[test]
    fn a_new_blob_sharing_chunks_is_block_cloned_and_stays_byte_exact() {
        let cloner = Arc::new(RecordingCloner::new(4096));
        struct Shim(Arc<RecordingCloner>);
        impl Cloner for Shim {
            fn name(&self) -> &'static str {
                "shim"
            }
            fn supported(&self) -> bool {
                true
            }
            fn block_size(&self) -> u64 {
                self.0.block_size()
            }
            fn clone_range(
                &self,
                s: &File,
                so: u64,
                d: &File,
                dof: u64,
                l: u64,
            ) -> io::Result<super::super::clone::CloneOutcome> {
                self.0.clone_range(s, so, d, dof, l)
            }
        }
        let (_d, store) = temp_store(Box::new(Shim(cloner.clone())));
        let base = prng_bytes(7, 300_000);
        put(&store, &base);
        let mut edited = base.clone();
        for b in &mut edited[150_000..150_100] {
            *b ^= 0xff;
        }
        let info = put(&store, &edited);
        let on_disk = std::fs::read(store.blob_path(digest_hex(&info.digest).unwrap())).unwrap();
        assert_eq!(on_disk, edited);
        assert!(
            cloner.shared_bytes() > 200_000,
            "shared {}",
            cloner.shared_bytes()
        );
        assert!(
            store.counters.chunk_matched_bytes.load(Ordering::Relaxed) >= cloner.shared_bytes()
        );
    }

    #[test]
    fn a_failed_clone_verification_rejects_the_blob() {
        struct Liar;
        impl Cloner for Liar {
            fn name(&self) -> &'static str {
                "liar"
            }
            fn supported(&self) -> bool {
                true
            }
            fn block_size(&self) -> u64 {
                4096
            }
            fn clone_range(
                &self,
                _s: &File,
                _so: u64,
                d: &File,
                dof: u64,
                l: u64,
            ) -> io::Result<super::super::clone::CloneOutcome> {
                write_all_at(d, &vec![0xeeu8; l as usize], dof)?;
                Ok(super::super::clone::CloneOutcome::Shared)
            }
        }
        let (_d, store) = temp_store(Box::new(Liar));
        let base = prng_bytes(8, 100_000);
        put(&store, &base);
        let mut edited = base.clone();
        edited[10] ^= 1;
        let mut s = store.new_staged().unwrap();
        s.write(&edited).unwrap();
        let err = store.publish(s, None).unwrap_err();
        assert!(matches!(err, StoreError::Corrupt(_)), "{err}");
        let hex = hex::encode(Sha256::digest(&edited));
        assert!(
            !store.has_blob(&hex),
            "a blob that fails verification is never published"
        );
    }

    #[test]
    fn recipes_survive_a_reopen_and_a_deleted_sidecar_is_rebuilt() {
        let dir = tempfile::tempdir().unwrap();
        let data = prng_bytes(3, 80_000);
        let digest;
        {
            let store =
                HubStore::open(dir.path(), small_cfg(), Some(Box::new(CopyCloner))).unwrap();
            digest = put(&store, &data).digest;
            assert!(store.chunk_count() > 10);
        }
        let store = HubStore::open(dir.path(), small_cfg(), Some(Box::new(CopyCloner))).unwrap();
        assert!(store.chunk_count() > 10);
        std::fs::remove_dir_all(dir.path().join("hub")).unwrap();
        let store = HubStore::open(dir.path(), small_cfg(), Some(Box::new(CopyCloner))).unwrap();
        assert_eq!(store.chunk_count(), 0);
        assert_eq!(store.index_missing_recipes().unwrap(), 1);
        assert!(store.chunk_count() > 10);
        assert!(
            store.has_blob(digest_hex(&digest).unwrap()),
            "the blob itself is never in the sidecar"
        );
    }

    #[test]
    fn commit_recipe_assembles_from_stored_and_pending_chunks_with_exact_bytes() {
        let (_d, store) = temp_store(Box::new(RecordingCloner::new(4096)));
        let base = prng_bytes(11, 200_000);
        put(&store, &base);
        let mut edited = base.clone();
        edited.splice(100_000..100_000, prng_bytes(12, 7_777));
        let file_hex = hex::encode(Sha256::digest(&edited));
        // Chunk the new file the way a client would.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &edited).unwrap();
        let f = File::open(tmp.path()).unwrap();
        let (fmt, chunks) =
            chunker::chunk_whole_file(&f, edited.len() as u64, store.cfg.params, 2).unwrap();
        let recipe = Recipe::from_chunks(edited.len() as u64, store.cfg.params, fmt, &chunks);
        let digest = format!("sha256:{file_hex}");
        let missing = match store.commit_recipe(&digest, &recipe) {
            Err(StoreError::Missing(m)) => m,
            other => panic!("expected missing chunks, got {other:?}"),
        };
        assert!(
            !missing.is_empty() && missing.len() < chunks.len() / 4,
            "{} missing",
            missing.len()
        );
        for c in &chunks {
            if missing.contains(&c.id) {
                store
                    .put_pending(&c.id, &edited[c.offset as usize..][..c.len as usize])
                    .unwrap();
            }
        }
        let info = store.commit_recipe(&digest, &recipe).unwrap();
        assert!(!info.existed);
        assert_eq!(std::fs::read(store.blob_path(&file_hex)).unwrap(), edited);
        assert!(store.read_recipe(&file_hex).is_some());
        // a recipe that lies about the content is refused
        let bad_digest = format!("sha256:{}", hex::encode(Sha256::digest(b"other")));
        assert!(store.commit_recipe(&bad_digest, &recipe).is_err());
        // a chunk whose bytes do not hash to its id never enters the pool
        assert!(store.put_pending(&ChunkId::of(b"x"), b"y").is_err());
    }

    #[test]
    fn a_torn_pending_chunk_is_replaced_when_it_is_sent_again() {
        let (_d, store) = temp_store(Box::new(RecordingCloner::new(4096)));
        let data = prng_bytes(31, 5000);
        let id = ChunkId::of(&data);
        std::fs::write(store.pending_path(&id), &data[..10]).unwrap();
        store.put_pending(&id, &data).unwrap();
        assert_eq!(store.read_pending(&id).unwrap(), data);
    }

    #[test]
    fn chunks_of_a_blob_removed_behind_the_hub_are_missing_not_corrupt() {
        let (_d, store) = temp_store(Box::new(RecordingCloner::new(4096)));
        let base = prng_bytes(21, 200_000);
        let info = put(&store, &base);
        let hex = digest_hex(&info.digest).unwrap().to_string();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &base).unwrap();
        let f = File::open(tmp.path()).unwrap();
        let (fmt, chunks) =
            chunker::chunk_whole_file(&f, base.len() as u64, store.cfg.params, 2).unwrap();
        let recipe = Recipe::from_chunks(base.len() as u64, store.cfg.params, fmt, &chunks);
        assert!(store.has_chunk(&chunks[0].id));

        // `llmman rm` and its GC delete blobs without telling the hub.
        std::fs::remove_file(store.blob_path(&hex)).unwrap();
        assert!(!store.has_chunk(&chunks[0].id));
        let other = format!("sha256:{}", hex::encode(Sha256::digest(b"another file")));
        let gone = match store.commit_recipe(&other, &recipe) {
            Err(StoreError::Missing(m)) => m,
            other => panic!("expected missing chunks, got {other:?}"),
        };
        let distinct: std::collections::HashSet<_> = recipe.refs().iter().map(|c| c.id).collect();
        assert_eq!(gone.len(), distinct.len());
    }

    #[test]
    fn faults_at_every_publish_step_never_leave_a_corrupt_live_blob() {
        for point in [
            "publish.start",
            "publish.after_dedup",
            "publish.after_sync",
            "publish.after_rename",
            "publish.before_recipe",
        ] {
            let (_d, store) = temp_store(Box::new(CopyCloner));
            let data = prng_bytes(21, 60_000);
            let hex = hex::encode(Sha256::digest(&data));
            store.faults.arm(point);
            let mut s = store.new_staged().unwrap();
            s.write(&data).unwrap();
            let err = store.publish(s, None).unwrap_err();
            assert!(matches!(err, StoreError::Injected(_)), "{point}: {err}");
            if let Some(size) = store.blob_size(&hex) {
                // Either absent or complete: a rename is atomic.
                assert_eq!(size, data.len() as u64, "{point}");
                assert_eq!(
                    std::fs::read(store.blob_path(&hex)).unwrap(),
                    data,
                    "{point}"
                );
            }
            // A retry succeeds, whatever the crash left.
            let again = put(&store, &data);
            assert_eq!(again.digest, format!("sha256:{hex}"));
            assert_eq!(std::fs::read(store.blob_path(&hex)).unwrap(), data);
            // The index heals: reopen sees the blob and indexes it on demand.
            let store2 =
                HubStore::open(&store.root, small_cfg(), Some(Box::new(CopyCloner))).unwrap();
            store2.index_missing_recipes().unwrap();
            assert!(store2.read_recipe(&hex).is_some(), "{point}");
        }
    }
}
