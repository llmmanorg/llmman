//! The local end: runs `ssh [options] -- [user@]host <command>` with an argument vector (nothing
//! typed is interpreted by a shell, and `--` precedes the validated host), speaks the store
//! protocol to `llmman store-serve --stdio`, and implements push, pull and list.

use std::io::Read;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use super::engine::{self, Lazy, Progress, RecvCtx, Replies, SendCtx, Stats, Wire};
use super::graph;
use super::launch::{self, SshOpts};
use super::proto::{self, kind, Counting, Frame, Hello, TransferResult, CAP_CHUNKS, CAP_SIGS};
use super::remote::Remote;
use crate::storage::oci::OciStore;

/// The protocol end of a connection: the stream read, the stream written, and
/// what the server said in its HELLO.
pub struct Link {
    pub reader: Option<Box<dyn Read + Send>>,
    pub wire: Arc<Wire>,
    pub server: Hello,
    /// What the other end is called in messages (`user@host`).
    pub label: String,
}

/// The stream ended or carried no protocol: the remote command never started
/// it. The caller explains why from how the command ended.
#[derive(Debug)]
pub struct NoProtocol(pub String);

impl std::fmt::Display for NoProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoProtocol {}

/// What went wrong before or around the transfer, which decides the exit code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailKind {
    /// ssh itself failed: no route, refused, authentication, host key.
    Ssh,
    /// ssh worked but there is no usable llmman on the other side: missing,
    /// too old, or a protocol it does not share.
    Remote,
}

#[derive(Debug)]
pub struct Failed {
    pub kind: FailKind,
    pub message: String,
}

impl Failed {
    pub fn error(kind: FailKind, message: String) -> anyhow::Error {
        anyhow::Error::new(Failed { kind, message })
    }
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Failed {}

/// Exit statuses of `llmman push|pull|list` over ssh; 0 is success. A
/// failure that is not one of these exits 1 like every llmman command.
pub mod exit {
    /// The other end declined: the tag holds other content, or no room.
    pub const REFUSED: i32 = 3;
    /// ssh could not reach or log in to the remote.
    pub const SSH: i32 = 4;
    /// No usable llmman there: missing, too old, protocol mismatch.
    pub const REMOTE: i32 = 5;
    /// The connection ended or broke during the transfer.
    pub const LOST: i32 = 6;
}

/// The exit status for an error from an ssh transfer (1 when it is none of the
/// distinguished kinds, which is also what every other llmman error gives).
pub fn exit_code(e: &anyhow::Error) -> i32 {
    for c in e.chain() {
        if let Some(f) = c.downcast_ref::<Failed>() {
            return match f.kind {
                FailKind::Ssh => exit::SSH,
                FailKind::Remote => exit::REMOTE,
            };
        }
    }
    if proto::is_refusal(e) {
        exit::REFUSED
    } else if proto::is_connection_loss(e) {
        exit::LOST
    } else {
        1
    }
}

impl Link {
    /// Skips shell noise to the start marker, reads the server's HELLO, checks
    /// the protocol versions agree and answers with ours.
    pub fn establish(
        mut reader: Box<dyn Read + Send>,
        writer: Box<dyn std::io::Write + Send>,
        label: &str,
        caps: &[&str],
    ) -> Result<Link> {
        let wire = Wire::new(writer);
        let server: Hello = (|| -> Result<Hello> {
            proto::skip_to_marker(&mut reader)?;
            proto::expect_frame(&mut reader, kind::HELLO)?.parse()
        })()
        .map_err(|e| anyhow::Error::new(NoProtocol(format!("{e:#}"))))?;
        let local = Hello::local(caps);
        if server.protocol != local.protocol {
            let upgrade = if server.protocol > local.protocol {
                "here".to_string()
            } else {
                format!("on {label}")
            };
            return Err(Failed::error(
                FailKind::Remote,
                format!(
                    "llmman {} on {label} speaks ssh transfer protocol {}, this llmman ({}) speaks {}: upgrade llmman {upgrade}",
                    server.version, server.protocol, local.version, local.protocol
                ),
            ));
        }
        wire.send(&Frame::json(kind::HELLO, &local))
            .context("send HELLO")?;
        Ok(Link {
            reader: Some(reader),
            wire,
            server,
            label: label.to_string(),
        })
    }

    pub fn take_reader(&mut self) -> Box<dyn Read + Send> {
        self.reader.take().expect("reader already taken")
    }
}

/// An open ssh session: the child process and the protocol link over its pipes.
pub struct Conn {
    child: Child,
    pub link: Link,
    tail: Arc<Mutex<Vec<u8>>>,
    stderr_thread: Option<std::thread::JoinHandle<()>>,
    pub bytes_in: Arc<AtomicU64>,
    pub bytes_out: Arc<AtomicU64>,
}

/// How a closed session ended.
pub struct Closed {
    /// Bytes through the ssh pipe, framing included: (to the remote, from it).
    pub wire_bytes: (u64, u64),
    pub status: Option<ExitStatus>,
    /// The last of what ssh and the remote command wrote to stderr.
    pub stderr_tail: String,
}

const TAIL: usize = 4096;

/// ssh's own end-of-session notices: they are not the remote's words.
fn is_ssh_notice(line: &str) -> bool {
    line.starts_with("Connection to ")
        || line.starts_with("Killed by signal")
        || line.starts_with("Shared connection to ")
}

/// Relays everything ssh writes to stderr, a line at a time. Before the remote
/// llmman has said hello, that is ssh's own messages and the remote shell's
/// start-up output, shown as they are; after it, the lines are the remote
/// llmman's and are shown behind `remote: `, so a message cannot be taken for
/// a local one.
fn spawn_stderr_relay(
    err: impl Read + Send + 'static,
    tail: Arc<Mutex<Vec<u8>>>,
    live: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        use std::io::{BufRead, Read, Write};
        let mut err = std::io::BufReader::new(err);
        let mut line = Vec::new();
        loop {
            line.clear();
            // A line is shown in pieces of at most 64 KiB: a peer cannot grow it without end.
            match (&mut err).take(64 << 10).read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            {
                let mut t = tail.lock().unwrap_or_else(|e| e.into_inner());
                t.extend_from_slice(&line);
                let len = t.len();
                if len > TAIL {
                    t.drain(..len - TAIL);
                }
            }
            let text = String::from_utf8_lossy(&line);
            let text = text.trim_end_matches(['\n', '\r']);
            let mut out = std::io::stderr().lock();
            if live.load(Ordering::Relaxed) && !is_ssh_notice(text) {
                let _ = writeln!(out, "remote: {text}");
            } else {
                let _ = writeln!(out, "{text}");
            }
        }
    })
}

/// The first line a failed command left, for the user to read.
fn last_line(tail: &str) -> &str {
    tail.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim()
}

const ACCESS_HINT: &str =
    "Please make sure you have the correct access rights and that llmman is installed on the remote machine.";

/// Why the remote command failed, from how it ended and what it said.
pub fn diagnose(
    remote: &Remote,
    status: Option<ExitStatus>,
    tail: &str,
    opts: &SshOpts,
) -> anyhow::Error {
    let host = remote.display();
    let code = status.and_then(|s| s.code());
    let last = last_line(tail);
    if code == Some(127) || last.contains("command not found") {
        return Failed::error(
            FailKind::Remote,
            format!(
                "llmman was not found on {host} (looked on the non-interactive PATH and in the usual install \
                 locations). Install llmman there, or pass --remote-llmman PATH (LLMMAN_REMOTE_LLMMAN, ssh.remote_llmman)"
            ),
        );
    }
    let lower = tail.to_lowercase();
    if lower.contains("unrecognized subcommand")
        || lower.contains("unexpected argument 'store-serve'")
        || lower.contains("invalid subcommand")
        || lower.contains("unknown command")
    {
        return Failed::error(
            FailKind::Remote,
            format!(
                "the llmman on {host} is too old for ssh transfer (it has no store-serve command); upgrade llmman there"
            ),
        );
    }
    if code == Some(255) {
        let why = if last.is_empty() {
            "no error text"
        } else {
            last
        };
        return Failed::error(
            FailKind::Ssh,
            format!("could not read from {host}: ssh failed ({why})\n{ACCESS_HINT}"),
        );
    }
    let program = opts
        .command
        .as_deref()
        .or(opts.program.as_deref())
        .unwrap_or("ssh");
    let how = match code {
        Some(c) => format!("exited with status {c}"),
        None => "was ended by a signal".to_string(),
    };
    Failed::error(
        FailKind::Ssh,
        format!(
            "the remote command on {host} (through {program}) {how} before the transfer started{}",
            if last.is_empty() {
                String::new()
            } else {
                format!(": {last}")
            }
        ),
    )
}

impl Conn {
    pub fn open(remote: &Remote, opts: &SshOpts, caps: &[&str]) -> Result<Conn> {
        let launch::Invocation { program, args } = launch::ssh_invocation(remote, opts)?;
        let mut child = Command::new(&program)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "start {program}: is an ssh client installed? Set LLMMAN_SSH, ssh.command or --ssh to its path"
                )
            })?;
        super::reap::watch(child.id());
        let tail = Arc::new(Mutex::new(Vec::new()));
        let live = Arc::new(AtomicBool::new(false));
        let stderr_thread = child
            .stderr
            .take()
            .map(|e| spawn_stderr_relay(e, tail.clone(), live.clone()));
        let bytes_in = Arc::new(AtomicU64::new(0));
        let bytes_out = Arc::new(AtomicU64::new(0));
        let stdout = child.stdout.take().expect("piped stdout");
        let stdin = child.stdin.take().expect("piped stdin");
        let established = Link::establish(
            Box::new(Counting {
                inner: stdout,
                count: bytes_in.clone(),
            }),
            Box::new(Counting {
                inner: stdin,
                count: bytes_out.clone(),
            }),
            &remote.display(),
            caps,
        );
        match established {
            Ok(link) => {
                live.store(true, Ordering::Relaxed);
                Ok(Conn {
                    child,
                    link,
                    tail,
                    stderr_thread,
                    bytes_in,
                    bytes_out,
                })
            }
            Err(e) => {
                let mut c = Conn {
                    child,
                    link: Link {
                        reader: None,
                        wire: Wire::new(Box::new(std::io::sink())),
                        server: Hello::local(&[]),
                        label: remote.display(),
                    },
                    tail,
                    stderr_thread,
                    bytes_in,
                    bytes_out,
                };
                let status = c.finish_quiet();
                if e.is::<NoProtocol>() {
                    return Err(diagnose(remote, status, &c.tail_text(), opts));
                }
                Err(e)
            }
        }
    }

    fn tail_text(&self) -> String {
        String::from_utf8_lossy(&self.tail.lock().unwrap_or_else(|e| e.into_inner())).into_owned()
    }

    fn finish_quiet(&mut self) -> Option<ExitStatus> {
        // Closing our end of the pipe is what tells the remote to stop.
        drop(self.child.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match self.child.try_wait() {
                Ok(Some(s)) => {
                    if let Some(t) = self.stderr_thread.take() {
                        let _ = t.join();
                    }
                    return Some(s);
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                _ => {
                    let _ = self.child.kill();
                    let s = self.child.wait().ok();
                    if let Some(t) = self.stderr_thread.take() {
                        let _ = t.join();
                    }
                    return s;
                }
            }
        }
    }

    /// Ends the session, reaping ssh, and says how it ended.
    pub fn close(mut self) -> Closed {
        // The writer half lives in the wire; replace it so the pipe closes.
        self.link.wire = Wire::new(Box::new(std::io::sink()));
        let status = self.finish_quiet();
        Closed {
            wire_bytes: (
                self.bytes_out.load(Ordering::Relaxed),
                self.bytes_in.load(Ordering::Relaxed),
            ),
            status,
            stderr_tail: self.tail_text(),
        }
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        super::reap::unwatch(self.child.id());
    }
}

/// What a finished transfer tells the user, and what the tests assert on.
#[derive(Debug, Clone)]
pub struct Report {
    pub result: TransferResult,
    /// Blob bytes this end put on the wire (push) or took off it (pull).
    pub payload_bytes: u64,
    /// Bytes through the ssh pipe, framing included: (to the remote, from it).
    /// Zero for a link that is not an ssh child.
    pub wire_bytes: (u64, u64),
    pub chunks: u64,
    /// What a dry run found missing: (blobs, bytes), counting the blobs whole.
    /// `None` for a real transfer.
    pub dry_run: Option<(u64, u64)>,
    /// The digest the tag held before this transfer, when it held one and this
    /// end could tell (a pull knows its own store; a push is told by the remote).
    pub previous: Option<String>,
}

/// What a transfer is asked to do, besides moving the model.
#[derive(Debug, Clone, Default)]
pub struct TransferOpts {
    /// The name to store the model under at the other end.
    pub as_name: Option<String>,
    /// Replace a tag that holds other content (push only).
    pub force: bool,
    /// Say what would be sent or received and change nothing.
    pub dry_run: bool,
    pub progress: super::engine::ProgressMode,
}

/// A message the remote sent, with where it came from in front of it.
fn with_host(e: anyhow::Error, label: &str) -> anyhow::Error {
    match e.chain().find_map(|c| c.downcast_ref::<proto::PeerError>()) {
        Some(r) => anyhow!(proto::PeerError {
            code: r.code.clone(),
            message: format!("{label}: {}", r.message),
        }),
        None => e,
    }
}

/// Where a model is pushed from and how the local store is found.
pub struct LocalStore<'a> {
    pub root: &'a std::path::Path,
    /// The extracted-model cache that goes with `root`, swept when a pushed-over tag is replaced.
    pub cache: &'a std::path::Path,
}

/// Sends the local model `model` to the other end of `link`.
pub fn push_via(
    link: &mut Link,
    local: &LocalStore,
    model: &str,
    opts: &TransferOpts,
    progress: Arc<Progress>,
) -> Result<Report> {
    if model.is_empty() {
        bail!("name the model to push, as in user@host:gemma4");
    }
    if !local.root.join("oci-layout").exists() {
        bail!(
            "the local store at {} is empty or does not exist",
            local.root.display()
        );
    }
    let name = crate::cmd::local_model_with(model, &|| Ok(local.root.to_path_buf()))?;
    let store = OciStore::open(local.root)?;
    let desc = store.find(&name).map_err(|e| {
        if e.is::<crate::storage::oci::NotFound>() {
            anyhow!(crate::shortnames::not_found_message(&name)
                .unwrap_or_else(|| format!("model not found: {name}")))
        } else {
            e
        }
    })?;
    let stored = desc
        .annotations
        .as_ref()
        .and_then(|a| a.get("org.opencontainers.image.ref.name"))
        .cloned()
        .unwrap_or(name);
    let dest = match &opts.as_name {
        Some(n) => n.clone(),
        None => stored.clone(),
    };
    super::server::stored_name(&dest)
        .with_context(|| format!("the name {dest:?} for the remote"))?;
    let built = graph::build_offer(&store, &stored, &dest)?;
    if !built.offer.absent.is_empty() {
        eprintln!(
            "[llmman] {} platform manifest(s) listed by the index are not in the local store and are not sent",
            built.offer.absent.len()
        );
    }
    link.wire.send(&Frame::json(
        kind::PUSH,
        &proto::PushReq {
            name: dest.clone(),
            force: opts.force,
        },
    ))?;
    let stats = Arc::new(Stats::default());
    let ctx = SendCtx {
        oci: store,
        hub: Arc::new(Lazy::new(local.root)),
        wire: link.wire.clone(),
        chunks: link.server.has(CAP_CHUNKS),
        stats: stats.clone(),
        progress,
        dry_run: opts.dry_run,
    };
    let replies = Replies::spawn(link.take_reader());
    let result =
        engine::send_model(&ctx, &replies, &built).map_err(|e| with_host(e, &link.label))?;
    Ok(Report {
        payload_bytes: stats.payload_bytes(),
        chunks: stats.chunks.load(Ordering::Relaxed),
        wire_bytes: (0, 0),
        dry_run: opts.dry_run.then(|| {
            (
                stats.planned_blobs.load(Ordering::Relaxed),
                stats.planned_bytes.load(Ordering::Relaxed),
            )
        }),
        previous: None,
        result,
    })
}

/// Fetches `model` from the other end of `link` into the local store.
pub fn pull_via(
    link: &mut Link,
    local: &LocalStore,
    model: &str,
    opts: &TransferOpts,
    progress: Arc<Progress>,
) -> Result<Report> {
    if model.is_empty() {
        bail!("name the model to pull, as in user@host:gemma4");
    }
    let local_name = opts
        .as_name
        .as_deref()
        .map(super::server::stored_name)
        .transpose()
        .context("the local name for the model")?;
    link.wire.send(&Frame::json(
        kind::PULL,
        &proto::PullReq {
            name: model.to_string(),
        },
    ))?;
    let mut reader = link.take_reader();
    let offer =
        proto::expect_frame(&mut reader, kind::OFFER).map_err(|e| with_host(e, &link.label))?;
    let named: proto::Offer = offer.parse()?;
    if !offer_answers_request(model, &named.reference) {
        bail!(
            "{} offered the model {:?}, not the {model:?} that was asked for",
            link.label,
            named.reference
        );
    }
    let reference = match local_name {
        Some(n) => n,
        None => {
            super::server::check_name(&named.reference).with_context(|| {
                format!("{} offered the model {:?}", link.label, named.reference)
            })?;
            named.reference.clone()
        }
    };
    let stats = Arc::new(Stats::default());
    let ctx = RecvCtx {
        oci: OciStore::open(local.root)?,
        hub: Arc::new(Lazy::new(local.root)),
        wire: link.wire.clone(),
        chunks: link.server.has(CAP_CHUNKS),
        stats: stats.clone(),
        progress,
        // A pull replaces a local tag, as every pull does.
        force: true,
        what: reference.clone(),
        cache: local.cache.to_path_buf(),
        free_space: None,
        dry_run: opts.dry_run,
    };
    let previous = ctx.oci.find_exact(&reference)?.map(|d| d.digest);
    let result = engine::receive_model(&ctx, &mut reader, &offer, &reference)
        .map_err(|e| with_host(e, &link.label))?;
    Ok(Report {
        payload_bytes: stats.payload_bytes(),
        chunks: stats.chunks.load(Ordering::Relaxed),
        wire_bytes: (0, 0),
        dry_run: opts.dry_run.then(|| {
            (
                stats.planned_blobs.load(Ordering::Relaxed),
                stats.planned_bytes.load(Ordering::Relaxed),
            )
        }),
        previous,
        result,
    })
}

/// The models of the other end's store matching `filter`.
/// Whether a peer's offer can be the model that was asked for. A name with a registry host is
/// resolved by nobody, so the offer must carry that repository (and tag); a bare name or an id is
/// resolved by the peer and can be offered under any name.
fn offer_answers_request(model: &str, offered: &str) -> bool {
    use crate::storage::oci::{default_tag, repo_name, split_ref_digest};
    let (base, digest) = split_ref_digest(model);
    let first = base.split('/').next().unwrap_or("");
    let qualified =
        base.contains('/') && (first.contains('.') || first.contains(':') || first == "localhost");
    if !qualified {
        return true;
    }
    if repo_name(model) != repo_name(offered) {
        return false;
    }
    digest.is_some() || default_tag(base) == default_tag(split_ref_digest(offered).0)
}

pub fn list_via(link: &mut Link, filter: Option<&str>) -> Result<Vec<proto::ListEntry>> {
    link.wire.send(&Frame::json(
        kind::LIST,
        &proto::ListReq {
            filter: filter.map(str::to_string),
        },
    ))?;
    let mut reader = link.take_reader();
    let f =
        proto::expect_frame(&mut reader, kind::LISTING).map_err(|e| with_host(e, &link.label))?;
    Ok(f.parse::<proto::Listing>()?.entries)
}

fn local_store() -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    Ok((crate::default_store()?, crate::default_cache()?))
}

/// What the ssh process said about how it ended, added to a connection that
/// was lost: the status ssh left and the last thing it printed.
fn explain_loss(e: anyhow::Error, remote: &Remote, closed: &Closed) -> anyhow::Error {
    if !proto::is_connection_loss(&e) {
        return e;
    }
    let how = match closed.status.and_then(|s| s.code()) {
        Some(c) => format!("ssh exited with status {c}"),
        None => "ssh was ended by a signal".to_string(),
    };
    let last = last_line(&closed.stderr_tail);
    let why = if last.is_empty() {
        how
    } else {
        format!("{how}: {last}")
    };
    e.context(format!(
        "could not finish the transfer with {} ({why})",
        remote.display()
    ))
}

/// The dry-run outcome is the receiver's plan, so the connection is dropped
/// once it is known; the receiver commits only on the commit it never gets.
fn finish<T>(
    conn: Conn,
    remote: &Remote,
    out: Result<T>,
    set_wire: impl FnOnce(&mut T, (u64, u64)),
) -> Result<T> {
    let closed = conn.close();
    match out {
        Ok(mut v) => {
            set_wire(&mut v, closed.wire_bytes);
            Ok(v)
        }
        Err(e) => Err(explain_loss(e, remote, &closed)),
    }
}

/// `llmman push user@host:model`: sends a local model to the remote store.
pub fn push(remote: &Remote, ssh: &SshOpts, opts: &TransferOpts) -> Result<Report> {
    let (root, cache) = local_store()?;
    let mut conn = Conn::open(remote, ssh, &[CAP_CHUNKS, CAP_SIGS])?;
    let progress = Progress::with_mode(
        &format!("push {}", opts.as_name.as_deref().unwrap_or(&remote.model)),
        opts.progress,
    );
    let out = push_via(
        &mut conn.link,
        &LocalStore {
            root: &root,
            cache: &cache,
        },
        &remote.model,
        opts,
        progress,
    );
    finish(conn, remote, out, |r, w| r.wire_bytes = w)
}

/// `llmman pull user@host:model`: fetches a model from the remote store.
pub fn pull(remote: &Remote, ssh: &SshOpts, opts: &TransferOpts) -> Result<Report> {
    let (root, cache) = local_store()?;
    let mut conn = Conn::open(remote, ssh, &[CAP_CHUNKS, CAP_SIGS])?;
    let progress = Progress::with_mode(
        &format!("pull {}", opts.as_name.as_deref().unwrap_or(&remote.model)),
        opts.progress,
    );
    let out = pull_via(
        &mut conn.link,
        &LocalStore {
            root: &root,
            cache: &cache,
        },
        &remote.model,
        opts,
        progress,
    );
    finish(conn, remote, out, |r, w| r.wire_bytes = w)
}

/// `llmman list user@host:`: the models in the remote store.
pub fn list(remote: &Remote, ssh: &SshOpts) -> Result<Vec<proto::ListEntry>> {
    let mut conn = Conn::open(remote, ssh, &[CAP_CHUNKS, CAP_SIGS])?;
    let filter = (!remote.model.is_empty()).then(|| remote.model.clone());
    let out = list_via(&mut conn.link, filter.as_deref());
    finish(conn, remote, out, |_, _| {})
}

/// The listing as the summaries `llmman list` prints for a local store.
pub fn listing_images(entries: Vec<proto::ListEntry>) -> Vec<crate::storage::oci::ImageSummary> {
    entries
        .into_iter()
        .map(|e| crate::storage::oci::ImageSummary {
            reference: e.reference,
            digest: e.digest,
            media_type: e.media_type,
            size: e.size,
            modified_at: e
                .modified
                .and_then(|m| chrono::DateTime::parse_from_rfc3339(&m).ok())
                .map(|t| t.with_timezone(&chrono::Utc).into()),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote(s: &str) -> Remote {
        super::super::remote::parse(s).unwrap().unwrap()
    }

    #[test]
    fn an_offer_must_carry_the_registry_name_that_was_asked_for() {
        assert!(offer_answers_request(
            "gemma4",
            "docker.io/ai/gemma4:latest"
        ));
        assert!(offer_answers_request("abc123def456", "docker.io/ai/m:v1"));
        assert!(offer_answers_request(
            "docker.io/ai/m",
            "docker.io/ai/m:latest"
        ));
        assert!(offer_answers_request(
            "docker.io/ai/m:v1",
            "docker.io/ai/m:v1"
        ));
        assert!(!offer_answers_request(
            "docker.io/ai/m:v1",
            "docker.io/evil/m:v1"
        ));
        assert!(!offer_answers_request(
            "docker.io/ai/m:v1",
            "docker.io/ai/m:v2"
        ));
        assert!(!offer_answers_request(
            "localhost:5000/m",
            "docker.io/ai/m:latest"
        ));
        assert!(offer_answers_request(
            "docker.io/ai/m@sha256:aa",
            "docker.io/ai/m:v9"
        ));
    }

    #[test]
    fn failures_are_explained_with_the_reason_and_a_hint() {
        let r = remote("u@h:m");
        let none = SshOpts::default();
        let e = diagnose(&r, None, "sh: llmman: command not found\n", &none);
        let text = e.to_string();
        assert!(
            text.contains("not found on u@h") && text.contains("--remote-llmman"),
            "{text}"
        );
        assert_eq!(exit_code(&e), exit::REMOTE);
        let e = diagnose(
            &r,
            None,
            "error: unrecognized subcommand 'store-serve'\n",
            &none,
        );
        let text = e.to_string();
        assert!(
            text.contains("too old") && text.contains("upgrade"),
            "{text}"
        );
        assert_eq!(exit_code(&e), exit::REMOTE);
        assert!(!text.contains('\n'));
    }

    #[test]
    fn exit_codes_are_stable_and_distinct() {
        assert_eq!(exit_code(&anyhow!("anything else")), 1);
        let refused = anyhow::Error::new(proto::PeerError {
            code: "exists".into(),
            message: "tag already points elsewhere".into(),
        })
        .context("push");
        assert_eq!(exit_code(&refused), exit::REFUSED);
        let space = anyhow::Error::new(proto::RemoteError {
            code: "space".into(),
            message: "no room".into(),
        });
        assert_eq!(exit_code(&space), exit::REFUSED);
        let failed = anyhow::Error::new(proto::PeerError {
            code: "digest".into(),
            message: "digest mismatch".into(),
        });
        assert_eq!(exit_code(&failed), 1);
        let lost = anyhow::Error::new(proto::ConnectionLost("gone".into()));
        assert_eq!(exit_code(&lost), exit::LOST);
        let ssh = Failed::error(FailKind::Ssh, "no route".into());
        assert_eq!(exit_code(&ssh), exit::SSH);
        let mut codes = [exit::REFUSED, exit::SSH, exit::REMOTE, exit::LOST];
        codes.sort_unstable();
        assert!(codes.windows(2).all(|w| w[0] != w[1]) && codes[0] > 2);
    }

    #[test]
    fn what_ssh_said_is_added_to_a_lost_connection_only() {
        let r = remote("u@h:m");
        let closed = Closed {
            wire_bytes: (0, 0),
            status: None,
            stderr_tail: "client_loop: send disconnect: Broken pipe\n".into(),
        };
        let lost = anyhow::Error::new(proto::ConnectionLost("the connection closed".into()));
        let text = format!("{:#}", explain_loss(lost, &r, &closed));
        assert!(
            text.contains("could not finish the transfer with u@h") && text.contains("Broken pipe"),
            "{text}"
        );
        let other = format!(
            "{:#}",
            explain_loss(anyhow!("digest mismatch"), &r, &closed)
        );
        assert_eq!(other, "digest mismatch");
    }

    #[test]
    fn only_the_remote_llmmans_lines_are_prefixed() {
        assert!(is_ssh_notice("Connection to gpubox closed."));
        assert!(is_ssh_notice("Killed by signal 15."));
        assert!(!is_ssh_notice("[llmman] verify: refused"));
    }
}
