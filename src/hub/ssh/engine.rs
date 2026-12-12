//! The data phase of a transfer, the same code for both directions: the end holding the model
//! sends an OFFER, the receiver answers NEED, blobs and chunks stream without a reply per item,
//! and COMMIT writes manifests and signature tags with the tag last (docs/ssh.md has the exchange).
//! Resume state is content addressed: pending chunks by id, a partly received blob by its digest.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use super::graph::{self, Built};
use super::proto::{
    self, kind, ConnectionLost, Frame, Node, PeerError, RemoteError, TransferResult,
};
use crate::fsutil::is_older_than;
use crate::hub::chunker::{read_full_at, ChunkId};
use crate::hub::recipe::Recipe;
use crate::hub::store::{HubStore, StoreConfig, StoreError};
use crate::storage::oci::OciStore;

/// Blobs of at least this size go through the recipe exchange (when both ends
/// can); smaller ones are sent whole.
pub const CHUNK_MIN: u64 = 1 << 20;
/// One DATA frame.
pub const DATA_FRAME: usize = 1 << 20;
/// Recipes whose answer the sender has not yet seen.
pub const RECIPE_WINDOW: usize = 2;
/// The most bytes of recipe one blob may carry.
pub const MAX_RECIPE_BYTES: usize = 128 << 20;
/// A blob at least this fraction (percent) missing at the receiver is
/// streamed whole (resumable by byte) instead of by chunk.
pub const STREAM_IF_MISSING_PERCENT: u64 = 90;
/// Largest chunk the receiver accepts.
pub const MAX_CHUNK_LEN: u32 = 8 << 20;
/// How long a partly received blob is kept for a later run to resume.
pub const PART_TTL: Duration = Duration::from_secs(7 * 24 * 3600);

/// The shared, lazily opened chunk-aware view of a store. Opening reads the
/// recipe index, so a transfer with nothing to move never pays for it.
pub struct Lazy {
    root: PathBuf,
    cell: OnceLock<std::result::Result<Arc<HubStore>, String>>,
}

impl Lazy {
    pub fn new(root: &Path) -> Lazy {
        Lazy {
            root: root.to_path_buf(),
            cell: OnceLock::new(),
        }
    }

    pub fn get(&self) -> Result<Arc<HubStore>> {
        self.cell
            .get_or_init(|| {
                HubStore::open(&self.root, StoreConfig::default(), None)
                    .map(Arc::new)
                    .map_err(|e| format!("{e:#}"))
            })
            .clone()
            .map_err(|e| anyhow!("open the chunk index of {}: {e}", self.root.display()))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

/// Counters for one transfer, from this end's point of view.
#[derive(Default)]
pub struct Stats {
    /// Blob bytes (DATA and CHUNK payloads) that crossed the wire.
    pub payload: AtomicU64,
    pub chunks: AtomicU64,
    pub blobs: AtomicU64,
    /// A dry run: blobs the receiver lacks, and their size.
    pub planned_blobs: AtomicU64,
    pub planned_bytes: AtomicU64,
}

impl Stats {
    pub fn payload_bytes(&self) -> u64 {
        self.payload.load(Ordering::Relaxed)
    }

    pub fn planned(&self, blobs: u64, bytes: u64) {
        self.planned_blobs.store(blobs, Ordering::Relaxed);
        self.planned_bytes.store(bytes, Ordering::Relaxed);
    }
}

/// `sha256:` and the first twelve hex digits, for messages.
pub fn short_digest(d: &str) -> String {
    match d.split_once(':') {
        Some((algo, hex)) => format!("{algo}:{}", hex.chars().take(12).collect::<String>()),
        None => d.chars().take(12).collect(),
    }
}

/// Whether progress is shown: only on a terminal (`Auto`), always, or never.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    #[default]
    Auto,
    Always,
    Never,
}

/// Progress on stderr: a rewritten line on a terminal, a line every few
/// seconds otherwise.
pub struct Progress {
    label: String,
    total: AtomicU64,
    done: AtomicU64,
    started: Instant,
    last: Mutex<Instant>,
    tty: bool,
    enabled: bool,
}

impl Progress {
    pub fn new(label: &str) -> Arc<Progress> {
        Progress::with_mode(label, ProgressMode::Always)
    }

    /// `Auto` shows progress only when stderr is a terminal; lines in a log
    /// otherwise appear with `Always`.
    pub fn with_mode(label: &str, mode: ProgressMode) -> Arc<Progress> {
        use std::io::IsTerminal;
        let tty = std::io::stderr().is_terminal();
        Arc::new(Progress {
            label: label.to_string(),
            total: AtomicU64::new(0),
            done: AtomicU64::new(0),
            started: Instant::now(),
            last: Mutex::new(Instant::now()),
            tty,
            enabled: match mode {
                ProgressMode::Auto => tty,
                ProgressMode::Always => true,
                ProgressMode::Never => false,
            },
        })
    }

    pub fn silent() -> Arc<Progress> {
        Arc::new(Progress {
            label: String::new(),
            total: AtomicU64::new(0),
            done: AtomicU64::new(0),
            started: Instant::now(),
            last: Mutex::new(Instant::now()),
            tty: false,
            enabled: false,
        })
    }

    pub fn set_total(&self, total: u64) {
        self.total.store(total, Ordering::Relaxed);
    }

    pub fn add(&self, n: u64) {
        let done = self.done.fetch_add(n, Ordering::Relaxed) + n;
        if !self.enabled {
            return;
        }
        let every = if self.tty {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(5)
        };
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed() < every {
            return;
        }
        *last = Instant::now();
        self.print(done, false);
    }

    fn print(&self, done: u64, last: bool) {
        let total = self.total.load(Ordering::Relaxed);
        let secs = self.started.elapsed().as_secs_f64().max(0.001);
        let rate = crate::fmt::human_size((done as f64 / secs) as u64);
        let line = if total > 0 {
            format!(
                "[llmman] {}: {} / {} ({}%, {rate}/s)",
                self.label,
                crate::fmt::human_size(done),
                crate::fmt::human_size(total),
                (done.min(total) * 100) / total
            )
        } else {
            format!(
                "[llmman] {}: {} ({rate}/s)",
                self.label,
                crate::fmt::human_size(done)
            )
        };
        if self.tty {
            eprint!("\r{line}\x1b[K{}", if last { "\n" } else { "" });
        } else {
            eprintln!("{line}");
        }
    }

    pub fn finish(&self) {
        if self.enabled && self.done.load(Ordering::Relaxed) > 0 {
            self.print(self.done.load(Ordering::Relaxed), true);
        }
    }
}

/// The writing half of the connection, shared by the thread that streams and
/// the thread that answers.
pub struct Wire {
    w: Mutex<BufWriter<Box<dyn Write + Send>>>,
}

impl Wire {
    pub fn new(w: Box<dyn Write + Send>) -> Arc<Wire> {
        Arc::new(Wire {
            w: Mutex::new(BufWriter::with_capacity(1 << 20, w)),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BufWriter<Box<dyn Write + Send>>> {
        self.w.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A control frame, flushed so the other end sees it now.
    pub fn send(&self, f: &Frame) -> std::io::Result<()> {
        let mut g = self.lock();
        proto::send(&mut *g, f)?;
        g.flush()
    }

    /// A data frame, left in the buffer until it fills or something flushes.
    pub fn data(&self, kind: u8, head: &[u8], body: &[u8]) -> std::io::Result<()> {
        let mut g = self.lock();
        if head.is_empty() {
            return proto::write_frame(&mut *g, kind, body);
        }
        let mut payload = Vec::with_capacity(head.len() + body.len());
        payload.extend_from_slice(head);
        payload.extend_from_slice(body);
        proto::write_frame(&mut *g, kind, &payload)
    }

    pub fn offer(&self, built: &Built) -> std::io::Result<()> {
        let mut g = self.lock();
        graph::write_offer(&mut *g, built)?;
        g.flush()
    }

    pub fn flush(&self) -> std::io::Result<()> {
        self.lock().flush()
    }

    /// Bytes that are not frames (the start marker).
    pub fn raw(&self, bytes: &[u8]) -> std::io::Result<()> {
        let mut g = self.lock();
        g.write_all(bytes)?;
        g.flush()
    }
}

fn lost() -> anyhow::Error {
    anyhow!(ConnectionLost(
        "the connection closed before the transfer finished".into()
    ))
}

/// Frames from the other end, read on their own thread so a sender streaming
/// data still sees an error or an answer the moment it arrives.
pub struct Replies {
    rx: mpsc::Receiver<std::io::Result<Option<Frame>>>,
}

impl Replies {
    pub fn spawn(mut r: Box<dyn Read + Send>) -> Replies {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || loop {
            let f = proto::read_frame(&mut r);
            let end = !matches!(f, Ok(Some(_)));
            if tx.send(f).is_err() || end {
                break;
            }
        });
        Replies { rx }
    }

    /// The next frame; an ERROR frame or a lost connection is the error.
    pub fn next(&self) -> Result<Frame> {
        match self.rx.recv() {
            Ok(Ok(Some(f))) if f.kind == kind::ERROR => Err(proto::remote_error(&f)),
            Ok(Ok(Some(f))) => Ok(f),
            Ok(Ok(None)) | Err(_) => Err(lost()),
            Ok(Err(e)) => Err(anyhow!(e).context("the connection broke")),
        }
    }

    /// Like [`Replies::next`], giving up after `wait`.
    pub fn next_within(&self, wait: Duration) -> Result<Option<Frame>> {
        match self.rx.recv_timeout(wait) {
            Ok(Ok(Some(f))) if f.kind == kind::ERROR => Err(proto::remote_error(&f)),
            Ok(Ok(Some(f))) => Ok(Some(f)),
            Ok(Ok(None)) => Err(lost()),
            Ok(Err(e)) => Err(anyhow!(e).context("the connection broke")),
            Err(_) => Ok(None),
        }
    }

    pub fn try_next(&self) -> Result<Option<Frame>> {
        match self.rx.try_recv() {
            Ok(Ok(Some(f))) if f.kind == kind::ERROR => Err(proto::remote_error(&f)),
            Ok(Ok(Some(f))) => Ok(Some(f)),
            Ok(Ok(None)) => Err(lost()),
            Ok(Err(e)) => Err(anyhow!(e).context("the connection broke")),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => Err(lost()),
        }
    }
}

pub struct SendCtx {
    pub oci: OciStore,
    pub hub: Arc<Lazy>,
    pub wire: Arc<Wire>,
    pub chunks: bool,
    pub stats: Arc<Stats>,
    pub progress: Arc<Progress>,
    /// Stop once the receiver has said what it lacks: nothing is sent, and the
    /// receiver, which commits only on COMMIT, changes nothing.
    pub dry_run: bool,
}

/// Reads a list of byte ranges on a helper thread, so the disk read of the next
/// frame overlaps the write of the current one.
struct Prefetch {
    rx: mpsc::Receiver<std::io::Result<Vec<u8>>>,
}

impl Prefetch {
    /// `segments` are (offset, length, prefix) triples; each yields prefix + bytes.
    fn spawn(file: File, segments: Vec<(u64, usize, Vec<u8>)>) -> Prefetch {
        let (tx, rx) = mpsc::sync_channel(8);
        std::thread::spawn(move || {
            for (offset, len, prefix) in segments {
                let mut buf = Vec::with_capacity(prefix.len() + len);
                buf.extend_from_slice(&prefix);
                buf.resize(prefix.len() + len, 0);
                let res = match read_full_at(&file, &mut buf[prefix.len()..], offset) {
                    Ok(n) if n == len => Ok(buf),
                    Ok(_) => Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "the local blob is shorter than its manifest says",
                    )),
                    Err(e) => Err(e),
                };
                let stop = res.is_err();
                if tx.send(res).is_err() || stop {
                    break;
                }
            }
        });
        Prefetch { rx }
    }

    fn next(&self) -> Option<std::io::Result<Vec<u8>>> {
        self.rx.recv().ok()
    }
}

struct SendState {
    pending_ok: HashSet<String>,
    plans: VecDeque<proto::Plan>,
}

impl SendState {
    fn handle(&mut self, f: Frame) -> Result<()> {
        match f.kind {
            kind::BLOB_OK => {
                let r: proto::BlobRef = f.parse()?;
                self.pending_ok.remove(&r.digest);
            }
            kind::PLAN => self.plans.push_back(proto::Plan::decode(&f.payload)?),
            k => bail!(
                "protocol error: unexpected {} from the receiver",
                proto::kind_name(k)
            ),
        }
        Ok(())
    }
}

/// Sends an offer and, if the receiver wants anything, the blobs, then commits.
/// Returns the receiver's result.
pub fn send_model(ctx: &SendCtx, replies: &Replies, built: &Built) -> Result<TransferResult> {
    ctx.wire.offer(built).context("send the offer")?;
    let first = replies.next()?;
    let need: proto::Need = match first.kind {
        kind::RESULT => return first.parse(),
        kind::NEED => first.parse()?,
        k => bail!(
            "protocol error: expected NEED, received {}",
            proto::kind_name(k)
        ),
    };
    let sizes: HashMap<&str, &Node> = built
        .offer
        .blobs
        .iter()
        .map(|n| (n.digest.as_str(), n))
        .collect();
    let mut nodes = Vec::new();
    for d in &need.blobs {
        match sizes.get(d.as_str()) {
            Some(n) => nodes.push((*n).clone()),
            None => bail!("the receiver asked for {d}, which was not offered"),
        }
    }
    if ctx.dry_run {
        ctx.stats
            .planned(nodes.len() as u64, nodes.iter().map(|n| n.size).sum());
        return Ok(TransferResult {
            reference: built.offer.reference.clone(),
            digest: built.offer.root.clone(),
            ..Default::default()
        });
    }
    ctx.progress.set_total(nodes.iter().map(|n| n.size).sum());
    let sent = send_blobs(ctx, replies, &nodes).and_then(|()| {
        ctx.wire
            .send(&Frame::empty(kind::COMMIT))
            .context("send the commit")
    });
    if let Err(e) = sent {
        return Err(explain(replies, e));
    }
    let res = replies.next()?;
    if res.kind != kind::RESULT {
        bail!(
            "protocol error: expected RESULT, received {}",
            proto::kind_name(res.kind)
        );
    }
    ctx.progress.finish();
    res.parse()
}

/// A write that failed because the other end hung up usually has an ERROR
/// frame waiting that says why; that is the error worth showing.
fn explain(replies: &Replies, e: anyhow::Error) -> anyhow::Error {
    let io_failure = e.chain().any(|c| c.is::<std::io::Error>());
    if !io_failure {
        return e;
    }
    for _ in 0..64 {
        match replies.next_within(Duration::from_millis(500)) {
            Err(remote) if remote.chain().any(|c| c.is::<PeerError>()) => return remote,
            Ok(Some(_)) => continue,
            _ => break,
        }
    }
    e
}

fn send_blobs(ctx: &SendCtx, replies: &Replies, nodes: &[Node]) -> Result<()> {
    let mut st = SendState {
        pending_ok: nodes.iter().map(|n| n.digest.clone()).collect(),
        plans: VecDeque::new(),
    };
    let mut small = Vec::new();
    let mut large: VecDeque<Node> = VecDeque::new();
    for n in nodes {
        if ctx.chunks && n.size >= CHUNK_MIN {
            large.push_back(n.clone());
        } else {
            small.push(n.clone());
        }
    }
    let mut in_flight: VecDeque<(Node, Recipe)> = VecDeque::new();
    let prime =
        |large: &mut VecDeque<Node>, in_flight: &mut VecDeque<(Node, Recipe)>| -> Result<()> {
            while in_flight.len() < RECIPE_WINDOW {
                let Some(n) = large.pop_front() else { break };
                let recipe = send_recipe(ctx, &n)?;
                in_flight.push_back((n, recipe));
            }
            Ok(())
        };
    prime(&mut large, &mut in_flight)?;
    for n in &small {
        send_plain(ctx, n)?;
        while let Some(f) = replies.try_next()? {
            st.handle(f)?;
        }
    }
    while let Some((node, recipe)) = in_flight.pop_front() {
        ctx.wire.flush()?;
        let plan = loop {
            if let Some(p) = st.plans.pop_front() {
                break p;
            }
            let f = replies.next()?;
            st.handle(f)?;
        };
        send_planned(ctx, &node, &recipe, &plan)?;
        prime(&mut large, &mut in_flight)?;
        while let Some(f) = replies.try_next()? {
            st.handle(f)?;
        }
    }
    ctx.wire.flush()?;
    while !st.pending_ok.is_empty() {
        let f = replies.next()?;
        st.handle(f)?;
    }
    Ok(())
}

fn open_local(ctx: &SendCtx, digest: &str) -> Result<File> {
    let path = ctx.oci.blob_path(digest)?;
    crate::verify::open_regular_blob(&path).with_context(|| format!("open blob {digest}"))
}

fn send_plain(ctx: &SendCtx, n: &Node) -> Result<()> {
    ctx.wire.send(&Frame::json(
        kind::BLOB_BEGIN,
        &proto::BlobBegin {
            digest: n.digest.clone(),
            size: n.size,
            recipe: false,
            planned: false,
        },
    ))?;
    stream_from(ctx, n, 0)?;
    ctx.wire.send(&Frame::json(
        kind::BLOB_END,
        &proto::BlobRef {
            digest: n.digest.clone(),
        },
    ))?;
    ctx.stats.blobs.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn stream_from(ctx: &SendCtx, n: &Node, offset: u64) -> Result<()> {
    let file = open_local(ctx, &n.digest)?;
    let mut segs = Vec::new();
    let mut at = offset;
    while at < n.size {
        let len = (n.size - at).min(DATA_FRAME as u64) as usize;
        segs.push((at, len, Vec::new()));
        at += len as u64;
    }
    let pf = Prefetch::spawn(file, segs);
    while let Some(buf) = pf.next() {
        let buf = buf.with_context(|| format!("read blob {}", n.digest))?;
        ctx.wire.data(kind::DATA, &[], &buf)?;
        ctx.stats
            .payload
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        ctx.progress.add(buf.len() as u64);
    }
    Ok(())
}

fn send_recipe(ctx: &SendCtx, n: &Node) -> Result<Recipe> {
    let hub = ctx.hub.get()?;
    let hex = graph::hex_of(&n.digest).to_string();
    let recipe = hub
        .ensure_recipe(&hex)
        .map_err(|e| anyhow!("chunk {}: {e}", n.digest))?;
    if recipe.size != n.size {
        bail!(
            "blob {} is {} bytes locally, its manifest says {}",
            n.digest,
            recipe.size,
            n.size
        );
    }
    let bytes = recipe.encode();
    if bytes.len() > MAX_RECIPE_BYTES {
        bail!("blob {} has more chunks than a transfer carries", n.digest);
    }
    ctx.wire.send(&Frame::json(
        kind::BLOB_BEGIN,
        &proto::BlobBegin {
            digest: n.digest.clone(),
            size: n.size,
            recipe: true,
            planned: false,
        },
    ))?;
    for part in bytes.chunks(DATA_FRAME) {
        ctx.wire.data(kind::RECIPE_PART, &[], part)?;
    }
    ctx.wire.send(&Frame::empty(kind::RECIPE_END))?;
    Ok(recipe)
}

fn send_planned(ctx: &SendCtx, n: &Node, recipe: &Recipe, plan: &proto::Plan) -> Result<()> {
    ctx.wire.send(&Frame::json(
        kind::BLOB_BEGIN,
        &proto::BlobBegin {
            digest: n.digest.clone(),
            size: n.size,
            recipe: false,
            planned: true,
        },
    ))?;
    match plan.mode {
        proto::PLAN_STREAM => {
            if plan.offset > n.size {
                bail!(
                    "the receiver asked for {} from offset {}, past its end",
                    n.digest,
                    plan.offset
                );
            }
            stream_from(ctx, n, plan.offset)?;
        }
        _ => {
            let file = open_local(ctx, &n.digest)?;
            let refs = recipe.refs();
            let mut segs = Vec::new();
            for (i, c) in refs.iter().enumerate() {
                if plan.is_missing(i) {
                    segs.push((c.offset, c.len as usize, c.id.0.to_vec()));
                }
            }
            let pf = Prefetch::spawn(file, segs);
            while let Some(buf) = pf.next() {
                let buf = buf.with_context(|| format!("read blob {}", n.digest))?;
                ctx.wire.data(kind::CHUNK, &[], &buf)?;
                let body = buf.len() as u64 - 32;
                ctx.stats.payload.fetch_add(body, Ordering::Relaxed);
                ctx.stats.chunks.fetch_add(1, Ordering::Relaxed);
                ctx.progress.add(body);
            }
        }
    }
    ctx.wire.send(&Frame::json(
        kind::BLOB_END,
        &proto::BlobRef {
            digest: n.digest.clone(),
        },
    ))?;
    ctx.stats.blobs.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub struct RecvCtx {
    pub oci: OciStore,
    pub hub: Arc<Lazy>,
    pub wire: Arc<Wire>,
    pub chunks: bool,
    pub stats: Arc<Stats>,
    pub progress: Arc<Progress>,
    /// Replace a tag that holds other content.
    pub force: bool,
    /// Names what is being received, for the disk space message.
    pub what: String,
    /// The extracted-model cache that belongs with the store.
    pub cache: PathBuf,
    /// Free space to assume instead of asking the filesystem (tests).
    pub free_space: Option<u64>,
    /// Stop after planning: say what would be received and receive nothing.
    pub dry_run: bool,
}

enum Job {
    Publish {
        staged: crate::hub::store::Staged,
        digest: String,
    },
    Recipe {
        digest: String,
        recipe: Recipe,
    },
}

enum Cur {
    None,
    Plain {
        digest: String,
        size: u64,
        staged: crate::hub::store::Staged,
    },
    Recipe {
        digest: String,
        size: u64,
        buf: Vec<u8>,
    },
    Stream {
        digest: String,
        size: u64,
        staged: crate::hub::store::Staged,
    },
    Chunks {
        digest: String,
        recipe: Recipe,
        expected: HashSet<ChunkId>,
        /// Chunk bytes accepted so far: never more than the blob has.
        received: u64,
    },
}

fn part_dir(hub: &HubStore) -> PathBuf {
    hub.dir.join("ssh-part")
}

/// Removes partly received blobs older than [`PART_TTL`].
pub fn sweep_parts(hub: &HubStore) {
    let Ok(entries) = std::fs::read_dir(part_dir(hub)) else {
        return;
    };
    for e in entries.flatten() {
        if is_older_than(&e.path(), PART_TTL) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Receives the offer, applies the policy, and takes in whatever it lacks.
/// `reference` names the model at this end; `offer_frame` is the OFFER frame
/// already read.
pub fn receive_model(
    ctx: &RecvCtx,
    r: &mut dyn Read,
    offer_frame: &Frame,
    reference: &str,
) -> Result<TransferResult> {
    let mut recv = graph::read_offer(r, offer_frame)?;
    recv.offer.reference = reference.to_string();
    let notices = super::policy::check_offer(&recv)?;
    let plan = graph::plan(&ctx.oci, &recv, ctx.force)?;
    let previous = ctx.oci.find_exact(reference)?.map(|d| d.digest);
    let mut result = TransferResult {
        reference: reference.to_string(),
        digest: recv.offer.root.clone(),
        notices,
        ..Default::default()
    };
    if plan.noop {
        result.detail = "already up to date".into();
        ctx.wire.send(&Frame::json(kind::RESULT, &result))?;
        return Ok(result);
    }
    if plan.needed_bytes > 0 {
        let root = ctx.oci.root().to_path_buf();
        crate::fsutil::ensure_room(
            &ctx.what,
            &root,
            plan.needed_bytes,
            ctx.free_space
                .or_else(|| crate::fsutil::available_space(&root)),
        )
        .map_err(|e| {
            anyhow!(RemoteError {
                code: "space".into(),
                message: format!("{e:#}")
            })
        })?;
    }
    if ctx.dry_run {
        ctx.stats.planned(plan.need.len() as u64, plan.needed_bytes);
        return Ok(result);
    }
    if let Some(old) = previous.filter(|old| *old != recv.offer.root) {
        result.detail = format!("tag moved from {}", short_digest(&old));
    }
    ctx.progress.set_total(plan.needed_bytes);
    let need = proto::Need {
        blobs: plan.need.iter().map(|n| n.digest.clone()).collect(),
    };
    ctx.wire.send(&Frame::json(kind::NEED, &need))?;
    receive_blobs(ctx, r, &plan.need)?;
    let committed = graph::commit(&ctx.oci, &ctx.cache, &recv, ctx.force)?;
    result.changed = committed.changed;
    result.payload_bytes = ctx.stats.payload_bytes();
    ctx.progress.finish();
    ctx.wire.send(&Frame::json(kind::RESULT, &result))?;
    Ok(result)
}

struct Failure(Mutex<Option<(String, String)>>);

fn code_of(e: &StoreError) -> &'static str {
    match e {
        StoreError::DigestMismatch { .. } => "digest",
        StoreError::Missing(_) => "missing",
        StoreError::Corrupt(_) | StoreError::Invalid(_) => "corrupt",
        _ => "store",
    }
}

fn receive_blobs(ctx: &RecvCtx, r: &mut dyn Read, need: &[Node]) -> Result<()> {
    let wanted: HashMap<String, u64> = need.iter().map(|n| (n.digest.clone(), n.size)).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let failure = Arc::new(Failure(Mutex::new(None)));
    let completed = Arc::new(AtomicUsize::new(0));
    let (job_tx, job_rx) = mpsc::sync_channel::<Job>(4);
    let worker = {
        let wire = ctx.wire.clone();
        let hub = ctx.hub.clone();
        let failure = failure.clone();
        let completed = completed.clone();
        std::thread::spawn(move || {
            for job in job_rx {
                if failure.0.lock().unwrap().is_some() {
                    continue;
                }
                let (digest, res): (String, std::result::Result<(), (String, String)>) = match job {
                    Job::Publish { staged, digest } => {
                        let res = hub
                            .get()
                            .map_err(|e| ("store".to_string(), format!("{e:#}")))
                            .and_then(|h| {
                                h.publish(staged, Some(&digest)).map(|_| ()).map_err(|e| {
                                    (code_of(&e).to_string(), format!("{digest}: {e}"))
                                })
                            });
                        (digest, res)
                    }
                    Job::Recipe { digest, recipe } => {
                        let res = hub
                            .get()
                            .map_err(|e| ("store".to_string(), format!("{e:#}")))
                            .and_then(|h| {
                                let out =
                                    h.commit_recipe(&digest, &recipe).map(|_| ()).map_err(|e| {
                                        (code_of(&e).to_string(), format!("{digest}: {e}"))
                                    });
                                if out.is_ok() {
                                    for (id, _) in &recipe.chunks {
                                        h.drop_pending(id);
                                    }
                                }
                                out
                            });
                        (digest, res)
                    }
                };
                match res {
                    Ok(()) => {
                        completed.fetch_add(1, Ordering::Relaxed);
                        let _ = wire.send(&Frame::json(kind::BLOB_OK, &proto::BlobRef { digest }));
                    }
                    Err((code, message)) => {
                        let f = proto::error_frame(&code, message.clone());
                        let _ = wire.send(&f);
                        *failure.0.lock().unwrap() = Some((code, message));
                    }
                }
            }
        })
    };

    let mut cur = Cur::None;
    let mut planned: HashMap<String, Cur> = HashMap::new();
    let outcome = (|| -> Result<()> {
        loop {
            if let Some((code, message)) = failure.0.lock().unwrap().clone() {
                return Err(anyhow!(RemoteError { code, message }));
            }
            let f = proto::read_frame(r)
                .context("read from the other end")?
                .ok_or_else(|| {
                    anyhow!(ConnectionLost(
                        "the connection closed in the middle of the transfer".into()
                    ))
                })?;
            match f.kind {
                kind::BLOB_BEGIN => {
                    if !matches!(cur, Cur::None) {
                        bail!("protocol error: a blob began before the last one ended");
                    }
                    let b: proto::BlobBegin = f.parse()?;
                    if b.planned {
                        cur = planned.remove(&b.digest).ok_or_else(|| {
                            anyhow!(
                                "protocol error: {} has no recipe to send data for",
                                b.digest
                            )
                        })?;
                        continue;
                    }
                    if wanted.get(&b.digest) != Some(&b.size) || !seen.insert(b.digest.clone()) {
                        bail!(
                            "protocol error: {} was not requested, or arrives twice",
                            b.digest
                        );
                    }
                    if b.recipe {
                        if !ctx.chunks {
                            bail!("protocol error: a recipe arrived but chunking is off");
                        }
                        cur = Cur::Recipe {
                            digest: b.digest,
                            size: b.size,
                            buf: Vec::new(),
                        };
                    } else {
                        let hub = ctx.hub.get()?;
                        cur = Cur::Plain {
                            digest: b.digest,
                            size: b.size,
                            staged: hub.new_staged()?,
                        };
                    }
                }
                kind::RECIPE_PART => {
                    let Cur::Recipe { buf, .. } = &mut cur else {
                        bail!("protocol error: RECIPE_PART outside a recipe");
                    };
                    if buf.len() + f.payload.len() > MAX_RECIPE_BYTES {
                        bail!("a recipe is larger than {MAX_RECIPE_BYTES} bytes");
                    }
                    buf.extend_from_slice(&f.payload);
                }
                kind::RECIPE_END => {
                    let Cur::Recipe { digest, size, buf } = std::mem::replace(&mut cur, Cur::None)
                    else {
                        bail!("protocol error: RECIPE_END outside a recipe");
                    };
                    let recipe =
                        Recipe::decode(&buf).map_err(|e| anyhow!("recipe for {digest}: {e}"))?;
                    if recipe.size != size || recipe.chunks.iter().any(|(_, l)| *l > MAX_CHUNK_LEN)
                    {
                        bail!("recipe for {digest} does not match the blob");
                    }
                    let next = plan_recipe(ctx, digest.clone(), size, recipe)?;
                    planned.insert(digest, next);
                }
                kind::DATA => {
                    let (staged, size) = match &mut cur {
                        Cur::Plain { staged, size, .. } | Cur::Stream { staged, size, .. } => {
                            (staged, *size)
                        }
                        _ => bail!("protocol error: DATA outside a blob"),
                    };
                    if staged.size + f.payload.len() as u64 > size {
                        bail!("more bytes arrived than the blob has");
                    }
                    staged.write(&f.payload)?;
                    ctx.stats
                        .payload
                        .fetch_add(f.payload.len() as u64, Ordering::Relaxed);
                    ctx.progress.add(f.payload.len() as u64);
                }
                kind::CHUNK => {
                    let Cur::Chunks {
                        expected,
                        received,
                        recipe,
                        ..
                    } = &mut cur
                    else {
                        bail!("protocol error: CHUNK outside a chunked blob");
                    };
                    if f.payload.len() < 33 {
                        bail!("protocol error: short CHUNK frame");
                    }
                    let id = ChunkId(f.payload[..32].try_into().unwrap());
                    *received += (f.payload.len() - 32) as u64;
                    if *received > recipe.size {
                        bail!("more chunk bytes arrived than the blob has");
                    }
                    if !expected.remove(&id) {
                        bail!("protocol error: a chunk that was not asked for arrived");
                    }
                    ctx.hub
                        .get()?
                        .put_pending(&id, &f.payload[32..])
                        .map_err(|e| {
                            anyhow!(RemoteError {
                                code: code_of(&e).into(),
                                message: format!("chunk {}: {e}", id.to_hex())
                            })
                        })?;
                    let n = (f.payload.len() - 32) as u64;
                    ctx.stats.payload.fetch_add(n, Ordering::Relaxed);
                    ctx.stats.chunks.fetch_add(1, Ordering::Relaxed);
                    ctx.progress.add(n);
                }
                kind::BLOB_END => {
                    let end: proto::BlobRef = f.parse()?;
                    let job = match std::mem::replace(&mut cur, Cur::None) {
                        Cur::Plain {
                            digest,
                            size,
                            staged,
                        }
                        | Cur::Stream {
                            digest,
                            size,
                            staged,
                        } => {
                            if digest != end.digest || staged.size != size {
                                bail!(
                                    "{digest}: the blob ended after {} of {size} bytes",
                                    staged.size
                                );
                            }
                            Job::Publish { staged, digest }
                        }
                        Cur::Chunks {
                            digest,
                            recipe,
                            expected,
                            ..
                        } => {
                            if digest != end.digest || !expected.is_empty() {
                                bail!(
                                    "{digest}: the blob ended with {} chunks still missing",
                                    expected.len()
                                );
                            }
                            Job::Recipe { digest, recipe }
                        }
                        _ => bail!("protocol error: BLOB_END outside a blob"),
                    };
                    ctx.stats.blobs.fetch_add(1, Ordering::Relaxed);
                    if job_tx.send(job).is_err() {
                        // The worker stopped after a failure: reported at the top of the loop.
                        continue;
                    }
                }
                kind::COMMIT => {
                    if !matches!(cur, Cur::None) {
                        bail!("protocol error: COMMIT in the middle of a blob");
                    }
                    return Ok(());
                }
                kind::ERROR => return Err(proto::remote_error(&f)),
                k => bail!("protocol error: unexpected {} frame", proto::kind_name(k)),
            }
        }
    })();
    // A partly received blob streamed whole stays for the next run. A private copy, made while
    // another transfer held the shared partial, is not reopened by anything: it goes.
    let parts = ctx.hub.get().ok().map(|h| part_dir(&h));
    for left in std::iter::once(std::mem::replace(&mut cur, Cur::None)).chain(planned.into_values())
    {
        if let Cur::Stream { mut staged, .. } = left {
            if outcome.is_err() && parts.as_ref().is_some_and(|d| staged.path.starts_with(d)) {
                staged.defuse();
            }
        }
    }
    drop(job_tx);
    let _ = worker.join();
    outcome?;
    if let Some((code, message)) = failure.0.lock().unwrap().clone() {
        return Err(anyhow!(RemoteError { code, message }));
    }
    if completed.load(Ordering::Relaxed) != need.len() {
        bail!(
            "the other end committed with {} of {} blobs sent",
            completed.load(Ordering::Relaxed),
            need.len()
        );
    }
    Ok(())
}

/// Decides how a large blob arrives and tells the sender.
fn plan_recipe(ctx: &RecvCtx, digest: String, size: u64, recipe: Recipe) -> Result<Cur> {
    let hub = ctx.hub.get()?;
    let refs = recipe.refs();
    let mut bits = vec![0u8; refs.len().div_ceil(8)];
    let mut expected: HashSet<ChunkId> = HashSet::new();
    let mut missing_bytes = 0u64;
    for (i, c) in refs.iter().enumerate() {
        if hub.has_chunk(&c.id) || expected.contains(&c.id) {
            continue;
        }
        expected.insert(c.id);
        proto::bitmap_set(&mut bits, i);
        missing_bytes += u64::from(c.len);
    }
    if missing_bytes * 100 >= size * STREAM_IF_MISSING_PERCENT {
        // Little is shared: stream it whole, resuming a partial copy of the same blob.
        sweep_parts(&hub);
        let dir = part_dir(&hub);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(graph::hex_of(&digest));
        let mut staged = match crate::hub::store::Staged::reopen(&path) {
            Ok(s) => s,
            Err(_) => match hub.staged_at(path.clone()) {
                Ok(s) => s,
                // Another transfer of the same blob created it first: join the contest for it.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    match crate::hub::store::Staged::reopen(&path) {
                        Ok(s) => s,
                        Err(_) => hub.new_staged()?,
                    }
                }
                Err(e) => return Err(e.into()),
            },
        };
        // Usable only if this transfer holds the file and it is still the file at `path`: another
        // transfer that finished the same blob renames it away, and appending to what is by then a
        // published blob would corrupt it.
        let usable = staged.size < size
            && staged.file.try_lock().is_ok()
            && std::fs::metadata(&path).is_ok_and(|m| m.len() == staged.size);
        if !usable {
            // Complete, oversized or in use by another transfer: start a private copy.
            staged.defuse();
            drop(staged);
            staged = hub.new_staged()?;
        }
        let plan = proto::Plan {
            mode: proto::PLAN_STREAM,
            offset: staged.size,
            missing: Vec::new(),
        };
        ctx.wire.send(&Frame {
            kind: kind::PLAN,
            payload: plan.encode(),
        })?;
        return Ok(Cur::Stream {
            digest,
            size,
            staged,
        });
    }
    let plan = proto::Plan {
        mode: proto::PLAN_CHUNKS,
        offset: 0,
        missing: bits,
    };
    ctx.wire.send(&Frame {
        kind: kind::PLAN,
        payload: plan.encode(),
    })?;
    Ok(Cur::Chunks {
        digest,
        recipe,
        expected,
        received: 0,
    })
}
