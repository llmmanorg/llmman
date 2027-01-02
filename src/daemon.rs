//! Shared client-side helpers for talking to a local `llmman serve`
//! instance over its Ollama-protocol HTTP API — `http://127.0.0.1:17434`
//! by default, overridable via `LLMMAN_HOST`.
//!
//! Used by any CLI subcommand that acts as a client of that API rather than
//! calling the FFI/model-management logic directly — `pull`, `push`,
//! `run`, `ps`, `stop`, `launch`, and `providers` — so bare model-name
//! resolution (see `shortnames::resolve`), the local model
//! store, any already-loaded models, and the provider catalog (see
//! [`providers`]) are always the daemon's, never duplicated
//! per-invocation.

use std::io::{BufRead, IsTerminal};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::Context;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use serde::Deserialize;

/// Default bind host/port when `LLMMAN_HOST` is unset/blank.
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 17434;

/// `(scheme, host, port)` parsed from `LLMMAN_HOST`, cached for the
/// process's life.
static PARSED_HOST: OnceLock<(String, String, u16)> = OnceLock::new();

fn parsed_host() -> &'static (String, String, u16) {
    PARSED_HOST.get_or_init(|| parse_host(std::env::var("LLMMAN_HOST").ok().as_deref()))
}

/// Parses `[scheme://]host[:port][/path]` — a bare host, `host:port`, or
/// nothing at all also work. `path` is discarded (unused). An explicit
/// `http://`/`https://` scheme shifts the default port to 80/443 when no
/// port is given; anything else keeps `DEFAULT_PORT`. A missing/
/// unparseable host or port falls back to its own default, independently.
fn parse_host(value: Option<&str>) -> (String, String, u16) {
    let raw = value.unwrap_or("");
    let trimmed = raw.trim().trim_matches(|c| c == '"' || c == '\'');

    let mut default_port = DEFAULT_PORT;
    let (scheme, hostport) = match trimmed.split_once("://") {
        Some((scheme, rest)) => {
            let scheme = scheme.to_ascii_lowercase();
            match scheme.as_str() {
                "http" => default_port = 80,
                "https" => default_port = 443,
                _ => {}
            }
            (scheme, rest)
        }
        None => ("http".to_string(), trimmed),
    };

    // Drop a trailing path, if any (e.g. "host:port/some/path") — never used.
    let hostport = hostport.split_once('/').map_or(hostport, |(h, _)| h);

    let (host, port) = split_host_port(hostport);
    let port = port
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(default_port);
    let host = host.unwrap_or_else(|| DEFAULT_HOST.to_string());
    (scheme, host, port)
}

/// Minimal `net.SplitHostPort` equivalent for what `parse_host` can pass
/// in: empty, a bare host, `host:port`, or a bracketed IPv6 literal
/// (`[::1]` or `[::1]:port`). A bare multi-colon literal (e.g. `::1`) is
/// kept whole with no port rather than guessed at.
fn split_host_port(hostport: &str) -> (Option<String>, Option<&str>) {
    if hostport.is_empty() {
        return (None, None);
    }
    if let Some(rest) = hostport.strip_prefix('[') {
        return match rest.split_once(']') {
            Some((host, after)) => {
                let port = after.strip_prefix(':').filter(|p| !p.is_empty());
                (Some(host.to_string()), port)
            }
            None => (Some(hostport.to_string()), None), // malformed bracket; keep as one host
        };
    }
    match hostport.rsplit_once(':') {
        Some((host, port)) if !host.contains(':') && !port.is_empty() => {
            (Some(host.to_string()), Some(port))
        }
        _ => (Some(hostport.to_string()), None),
    }
}

/// Renders `host:port`, bracketing `host` if it's an IPv6 literal.
pub(crate) fn format_host_port(host: &str, port: u16) -> String {
    if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// The `scheme://host:port` origin every client in this process talks
/// to: `https` only when `LLMMAN_HOST` spells it, and built from
/// `connect_addr` so a wildcard bind still gets a reachable host.
pub fn server() -> String {
    format!("{}://{}", scheme(), connect_addr())
}

fn scheme() -> &'static str {
    if parsed_host().0 == "https" {
        "https"
    } else {
        "http"
    }
}

/// Whether `LLMMAN_HOST` asks for TLS. `cmd::serve` requires this and
/// `LLMMAN_TLS_CERT` to agree.
pub fn tls_scheme() -> bool {
    scheme() == "https"
}

/// Whether this process reaches the daemon without a cleartext network
/// hop — over loopback or TLS — and so may send a credential along.
pub fn connects_securely() -> bool {
    connects_over_loopback() || tls_scheme()
}

/// A blocking client for the daemon: the process's key as a default
/// header ([`crate::auth::client_headers`]) plus `LLMMAN_TLS_CA`'s roots.
/// Every client of `server()` is built here or in
/// [`async_client_builder`], so none can forget either.
///
/// The usual trust roots stay on even for a cleartext daemon URL: an HTTPS
/// proxy or redirect can still need them.
pub fn client_builder() -> anyhow::Result<reqwest::blocking::ClientBuilder> {
    Ok(crate::auth::trusted_blocking_client()?.default_headers(crate::auth::client_headers()?))
}

pub fn client() -> anyhow::Result<reqwest::blocking::Client> {
    client_builder()?.build().context("build http client")
}

/// The async twin of [`client_builder`].
pub fn async_client_builder() -> anyhow::Result<reqwest::ClientBuilder> {
    Ok(crate::auth::trusted_client()?.default_headers(crate::auth::client_headers()?))
}

/// A peer's `scheme://host:port` origin from a `LLMMAN_HOST`-style spec
/// (`asahi`, `spark:17434`, `http://10.0.0.5`), port defaulting to ours.
pub fn peer_url(spec: &str) -> String {
    let (scheme, host, port) = parse_host(Some(spec));
    format!("{scheme}://{}", format_host_port(&host, port))
}

/// The bare `host:port` `llmman serve`'s own listener binds — the raw
/// configured host, since a wildcard bind (`0.0.0.0`/`::`) is meaningful
/// here, unlike for `connect_addr`.
pub fn bind_addr() -> String {
    let (_, host, port) = parsed_host();
    format_host_port(host, *port)
}

/// The configured host alone, as [`bind_addr`] has it.
pub fn bind_host() -> &'static str {
    &parsed_host().1
}

/// [`bind_addr`] with the port the listener got, which differs from the
/// configured one only when `LLMMAN_HOST` asks for port 0.
pub fn bound_addr(port: u16) -> String {
    format_host_port(&parsed_host().1, port)
}

/// The bare `host:port` a client should *connect* to — like `bind_addr`,
/// but a wildcard host is rewritten to loopback first, since a client
/// can't connect to "every interface", and port 0 by the port the running
/// daemon recorded ([`recorded_port`]).
fn connect_addr() -> String {
    let (_, host, port) = parsed_host();
    let port = match port {
        0 => recorded_port().unwrap_or(0),
        port => *port,
    };
    format_host_port(connectable_host(host), port)
}

/// Whether `LLMMAN_HOST` leaves the port to the OS (`127.0.0.1:0`).
pub fn os_picks_port() -> bool {
    parsed_host().2 == 0
}

/// `addr` (`host:port`) as a file name part: `host-port`, an IPv6 host
/// without its brackets and with its colons as `_`, since Windows forbids
/// `:` in file names.
pub fn file_safe_addr(addr: &str) -> String {
    let (host, port) = addr.rsplit_once(':').unwrap_or((addr, ""));
    let host = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .replace(':', "_");
    format!("{host}-{port}")
}

/// The directory and name prefix (`serve-<host>-0`) of the daemon's lock
/// and port records, from the configured address every client with the
/// same `LLMMAN_HOST` knows.
fn port_files() -> anyhow::Result<(PathBuf, String)> {
    Ok((
        crate::data_root()?,
        format!("serve-{}", file_safe_addr(&bind_addr())),
    ))
}

/// The port in a record's name, `<name>-<port>.port`.
fn record_port(file_name: &str, name: &str) -> Option<u16> {
    let port: u16 = file_name
        .strip_prefix(name)?
        .strip_prefix('-')?
        .strip_suffix(".port")?
        .parse()
        .ok()?;
    (port != 0).then_some(port)
}

/// A record someone holds a lock on: its daemon, if only its owner can open it.
struct LockedRecord {
    port: u16,
    path: PathBuf,
    owner_only: bool,
}

/// Whether someone else holds a lock on `file`. A probe that wins the lock
/// unlocks at once: closing its descriptor would not release the lock while a
/// forked child still holds an inherited copy.
fn locked_elsewhere(file: &std::fs::File) -> bool {
    match file.try_lock_shared() {
        Err(std::fs::TryLockError::WouldBlock) => true,
        Ok(()) => {
            let _ = file.unlock();
            false
        }
        Err(_) => false,
    }
}

/// The records someone holds a lock on. The OS releases a lock when
/// its holder exits, so a record left by a daemon that crashed is never
/// among them, even while another daemon is starting.
fn locked_records<'a>(dir: &Path, name: &'a str) -> impl Iterator<Item = LockedRecord> + 'a {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(move |entry| {
            let port = record_port(entry.file_name().to_str()?, name)?;
            let record = std::fs::File::open(entry.path()).ok()?;
            locked_elsewhere(&record).then(|| LockedRecord {
                port,
                path: entry.path(),
                owner_only: owner_only(&record),
            })
        })
}

/// The port in a locked record only its owner can open: the lock on one
/// that others can open could be theirs.
fn held_port(dir: &Path, name: &str) -> Option<u16> {
    locked_records(dir, name)
        .find(|record| record.owner_only)
        .map(|record| record.port)
}

/// Read on every call, since [`ensure_server`] can start the daemon
/// between calls.
fn recorded_port() -> Option<u16> {
    let (dir, name) = port_files().ok()?;
    held_port(&dir, &name)
}

/// Fails, naming the record, when the port lock and a record clients
/// ignore are both held, as by a daemon from an earlier version.
pub(crate) fn check_legacy_port_record() -> anyhow::Result<()> {
    if !os_picks_port() {
        return Ok(());
    }
    let Ok((dir, name)) = port_files() else {
        return Ok(());
    };
    if let Some(record) = legacy_port_record(&dir, &name) {
        anyhow::bail!(
            "an llmman serve is running for this LLMMAN_HOST, but {}",
            ignored_record(&record, &lock_path(&dir, &name))
        );
    }
    Ok(())
}

fn lock_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.lock"))
}

/// A locked record clients ignore, while the port lock is held. With no
/// holder there is no daemon, so a client can start one, which removes the
/// record.
fn legacy_port_record(dir: &Path, name: &str) -> Option<PathBuf> {
    let lock = std::fs::File::open(lock_path(dir, name)).ok()?;
    if !locked_elsewhere(&lock) {
        return None;
    }
    locked_records(dir, name)
        .find(|record| !record.owner_only)
        .map(|record| record.path)
}

/// Why clients ignore `record`, and what to do: whoever holds `lock` may be
/// another user, not a daemon.
fn ignored_record(record: &Path, lock: &Path) -> String {
    format!(
        "clients ignore its record {}: other users can open it, as earlier versions created it. \
         Restart that llmman serve, or if none is running, remove {}",
        record.display(),
        lock.display()
    )
}

/// Held by a daemon whose port the OS picked, from before its bind until it
/// exits, so a second daemon for the same `LLMMAN_HOST` cannot start.
pub struct PortLock {
    dir: PathBuf,
    name: String,
    lock: std::fs::File,
}

impl Drop for PortLock {
    fn drop(&mut self) {
        // Closing one descriptor does not release a Unix flock while a
        // concurrently forked child still holds an inherited O_CLOEXEC copy
        // before exec; an explicit unlock drops the lock on the shared open
        // file description immediately.
        let _ = self.lock.unlock();
    }
}

impl PortLock {
    /// `None` for a configured port, which clients already know.
    pub fn acquire() -> anyhow::Result<Option<PortLock>> {
        if !os_picks_port() {
            return Ok(None);
        }
        let (dir, name) = port_files()?;
        Self::acquire_in(dir, name, HOLDER_WAIT).map(Some)
    }

    fn acquire_in(dir: PathBuf, name: String, holder_wait: Duration) -> anyhow::Result<PortLock> {
        std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
        let path = lock_path(&dir, &name);
        // Never removed: a daemon that deleted and recreated it would lock a
        // new file while a running daemon still holds the old one.
        let file = open_owner_only(&path).with_context(|| format!("open {}", path.display()))?;
        // A holder without a record is still starting or is shutting down.
        // Waiting means this daemon refuses only once clients can find the
        // holder, and starts if the holder exits.
        let deadline = std::time::Instant::now() + holder_wait;
        let running = format!(
            "another llmman serve is running for this LLMMAN_HOST: it holds {}",
            path.display()
        );
        loop {
            match file.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) if held_port(&dir, &name).is_some() => {
                    anyhow::bail!(running)
                }
                Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() >= deadline => {
                    match legacy_port_record(&dir, &name) {
                        Some(record) => {
                            anyhow::bail!("{running}, but {}", ignored_record(&record, &path))
                        }
                        None => anyhow::bail!(
                            "{running}, but has published no port. If no llmman serve is \
                             running, remove {}",
                            path.display()
                        ),
                    }
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(e).with_context(|| format!("lock {}", path.display()));
                }
            }
        }
        Ok(PortLock {
            dir,
            name,
            lock: file,
        })
    }

    /// Records the port the listener got, for clients to use while the
    /// returned record lives, and removes records left by daemons that
    /// crashed.
    pub fn publish(&self, port: u16) -> anyhow::Result<PortRecord> {
        let path = self.dir.join(format!("{}-{port}.port", self.name));
        // Replaced, not narrowed, when others can open it: a chmod leaves
        // their descriptors, and any lock they hold, in place. Holding the
        // port lock, no other daemon can be using this record.
        #[cfg(unix)]
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() && !owner_only_metadata(&metadata) => {
                std::fs::remove_file(&path)
                    .with_context(|| format!("replace legacy record {}", path.display()))?;
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("inspect {}", path.display())),
        }
        let file = open_owner_only(&path).with_context(|| format!("create {}", path.display()))?;
        anyhow::ensure!(
            owner_only(&file),
            "other users can still open {}, as on a filesystem that ignores file modes, so \
             clients would ignore it. Give LLMMAN_HOST a fixed port",
            path.display()
        );
        // Blocking: only clients checking the record contend for it, and
        // each holds it for a moment.
        file.lock()
            .with_context(|| format!("lock {}", path.display()))?;
        let entries =
            std::fs::read_dir(&self.dir).with_context(|| format!("read {}", self.dir.display()))?;
        for entry in entries.filter_map(Result::ok) {
            let stale = entry
                .file_name()
                .to_str()
                .and_then(|n| record_port(n, &self.name))
                .is_some_and(|p| p != port);
            if stale {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        Ok(PortRecord { path, lock: file })
    }
}

/// How long a daemon that finds the port lock held waits for its holder to
/// publish a record or exit.
const HOLDER_WAIT: Duration = Duration::from_secs(5);

/// Opens `path`, creating it, for its owner alone on Unix: a read-only
/// descriptor is enough to lock a file, so anyone who could read it could
/// hold its lock.
fn open_owner_only(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(false);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let file = options.open(path)?;
    // The mode above reaches only a file this call creates.
    #[cfg(unix)]
    file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    Ok(file)
}

/// Whether only its owner can open `file`: earlier versions left records
/// readable by everyone.
#[cfg(unix)]
fn owner_only(file: &std::fs::File) -> bool {
    file.metadata()
        .is_ok_and(|metadata| owner_only_metadata(&metadata))
}

#[cfg(unix)]
fn owner_only_metadata(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    metadata.permissions().mode() & 0o077 == 0
}

/// Windows has no mode bits: the profile's ACL keeps other users out.
#[cfg(not(unix))]
fn owner_only(_: &std::fs::File) -> bool {
    true
}

/// A daemon's published port. Dropping it removes the record.
pub struct PortRecord {
    path: PathBuf,
    lock: std::fs::File,
}

impl Drop for PortRecord {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        // Release the lock on the shared open file description explicitly
        // rather than waiting for any inherited O_CLOEXEC copy to close.
        let _ = self.lock.unlock();
    }
}

/// Rewrites a wildcard host (any `is_unspecified` IP, e.g. `0.0.0.0`/`::`)
/// to its loopback equivalent, by value rather than by exact spelling —
/// so an expanded IPv6 form (`0:0:0:0:0:0:0:0`) is caught too.
fn connectable_host(host: &str) -> &str {
    match host.parse::<std::net::IpAddr>() {
        Ok(ip) if ip.is_unspecified() => {
            if ip.is_ipv4() {
                "127.0.0.1"
            } else {
                "::1"
            }
        }
        _ => host,
    }
}

/// Quick reachability check with a short timeout — a plain TCP connect
/// attempt is enough (no need to round-trip an HTTP request), but with
/// `LLMMAN_HOST` possibly pointing at a remote, unreachable address, an
/// unbounded `TcpStream::connect` could hang far longer than any caller
/// (`ensure_server`, `ps`) wants to wait.
pub fn server_alive() -> bool {
    use std::net::ToSocketAddrs;
    let Ok(mut addrs) = connect_addr().to_socket_addrs() else {
        return false;
    };
    addrs.any(|addr| std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(2)).is_ok())
}

/// The daemon's self-identity from GET /api/version, which tells a llmman
/// daemon from another server such as Ollama.
#[derive(Deserialize)]
pub(crate) struct DaemonIdentity {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    exe: Option<String>,
    #[serde(default)]
    pid: Option<u32>,
}

impl DaemonIdentity {
    pub(crate) fn version(&self) -> Option<&str> {
        self.version.as_deref().filter(|v| !v.is_empty())
    }

    fn exe(&self) -> Option<&str> {
        self.exe.as_deref().filter(|exe| !exe.is_empty())
    }

    pub(crate) fn pid(&self) -> Option<u32> {
        self.pid.filter(|&pid| pid > 0)
    }

    /// Any nonzero pid counts: a containerised daemon reports pid 1.
    fn is_llmman(&self) -> bool {
        self.version().is_some() && self.exe().is_some() && self.pid().is_some()
    }
}

fn daemon_identity() -> anyhow::Result<DaemonIdentity> {
    client_builder()?
        .timeout(Some(Duration::from_secs(2)))
        .build()?
        .get(format!("{}/api/version", server()))
        .send()
        .context("request /api/version")?
        .error_for_status()?
        .json()
        .context("parse /api/version")
}

/// A reachable port is not necessarily a llmman daemon.
pub fn check_server_identity() -> anyhow::Result<()> {
    let identity =
        daemon_identity().with_context(|| format!("check llmman daemon at {}", server()))?;
    anyhow::ensure!(
        identity.is_llmman(),
        "{} is reachable but did not return a llmman daemon identity",
        server()
    );
    Ok(())
}

/// Whether the configured host is this machine — a remote one's PID
/// belongs to another machine, so spawning/killing based on it must be
/// skipped.
fn host_is_local() -> bool {
    let (_, host, _) = parsed_host();
    is_local_host(host)
}

/// Whether the daemon is reachable *only* from this machine — i.e.
/// whether a request can have come from anyone else.
///
/// Deliberately not [`connects_over_loopback`]: a wildcard bind is
/// reached over loopback from here, but it is also reached by anyone who
/// can route to this host, and `0.0.0.0` is exactly that. `cmd::serve`
/// uses this to decide whether to spend the daemon's own credentials for
/// a caller it cannot authenticate.
pub fn reachable_only_locally() -> bool {
    host_reachable_only_locally(&parsed_host().1)
}

/// [`reachable_only_locally`] for an explicit host, so it is testable
/// without the process-wide `PARSED_HOST` already being fixed.
pub(crate) fn host_reachable_only_locally(host: &str) -> bool {
    crate::is_loopback_host(host)
}

/// Whether this process reaches the daemon without leaving the machine.
///
/// The other side of [`reachable_only_locally`]: a wildcard bind counts,
/// since `connect_addr` sends us to loopback for it. `cmd::launch` uses
/// this to decide whether handing an integration a real API key would put
/// it on the network in cleartext.
pub fn connects_over_loopback() -> bool {
    host_connects_over_loopback(&parsed_host().1)
}

/// [`connects_over_loopback`] for an explicit host. See
/// [`host_reachable_only_locally`].
fn host_connects_over_loopback(host: &str) -> bool {
    is_local_host(connectable_host(host))
}

/// By value rather than by exact spelling, same as `connectable_host` —
/// a loopback or unspecified IP (in any form) is local; a bare
/// "localhost" is too, since it always resolves to one.
fn is_local_host(host: &str) -> bool {
    crate::is_loopback_host(host)
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_unspecified())
}

/// Whether the server that answered /api/version is a llmman daemon: it sent
/// an exe, or (a daemon from before identity existed) llmman-only
/// `/llmman/providers` answers to `probe`. Ollama sends at most a `version`.
fn is_llmman_daemon(identity: &DaemonIdentity, probe: impl FnOnce() -> bool) -> bool {
    identity.is_llmman() || identity.exe().is_some() || probe()
}

/// Whether the server at `LLMMAN_HOST` positively answers as something
/// other than a llmman daemon, such as Ollama. One that cannot be asked
/// (down, or behind API keys) is not known to be foreign. `llmman run` asks
/// to send a bare model name as typed.
pub fn server_is_foreign() -> bool {
    identify_server().is_some_and(|(_, is_llmman)| !is_llmman)
}

/// Who answers at `LLMMAN_HOST`, and whether it is a llmman daemon. `None`
/// when it cannot be asked.
pub(crate) fn identify_server() -> Option<(DaemonIdentity, bool)> {
    let identity = daemon_identity().ok()?;
    let is_llmman = is_llmman_daemon(&identity, llmman_api_answers);
    Some((identity, is_llmman))
}

/// Whether `body`, from `GET /llmman/providers`, is a llmman daemon's:
/// an object with a `providers` list.
fn is_providers_list(body: &serde_json::Value) -> bool {
    body.get("providers").is_some_and(|p| p.is_array())
}

/// Whether `GET /llmman/providers` answers the way a llmman daemon does.
/// Ollama answers 404.
fn llmman_api_answers() -> bool {
    let answer = || -> anyhow::Result<serde_json::Value> {
        Ok(client_builder()?
            .timeout(Some(Duration::from_secs(2)))
            .build()?
            .get(format!("{}/llmman/providers", server()))
            .send()?
            .error_for_status()?
            .json()?)
    };
    answer().is_ok_and(|body| is_providers_list(&body))
}

/// `pid` as a `pid_t` that names one daemon, or `None` for one that cannot.
/// kill(0) hits the caller's own process group and kill(-1) every process
/// the user owns, so 0 and 1 are refused, and a pid past `pid_t` names
/// nothing.
#[cfg(unix)]
fn signalable_pid(pid: u32) -> Option<i32> {
    i32::try_from(pid).ok().filter(|pid| *pid > 1)
}

/// `taskkill /PID <pid> /T`, plus `/F` when `force`. Stdio is nulled because
/// it prints "ERROR: The process "1544" not found." for a pid that has
/// already gone, and the exit code is ignored.
#[cfg(windows)]
fn taskkill(pid: u32, force: bool) {
    let pid = pid.to_string();
    let mut args = vec!["/PID", pid.as_str(), "/T"];
    if force {
        args.push("/F");
    }
    let _ = Command::new("taskkill")
        .args(&args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Starts `llmman serve` as a background process if one isn't already
/// running, and waits (up to 60s) for it to start accepting connections.
/// The process is intentionally never stopped by this command — once
/// started it keeps running indefinitely, independent of this invocation,
/// so later commands (from this CLI or a concurrent one) reuse it instead
/// of starting a redundant copy.
///
/// stdin/stdout/stderr are all detached from this process (redirected to a
/// log file, or /dev/null if the log file can't be opened): the daemon
/// outlives this command, so anything that inherited its stdout/stderr
/// (a parent shell, a script capturing this command's output, `$(...)`,
/// etc.) would otherwise block forever waiting for those pipes to close,
/// since the daemon never exits to close them itself. The child is also
/// put in its own process group so terminal signals (e.g. Ctrl-C) sent to
/// this command's foreground process group don't reach it either.
///
/// `preload_model`, if non-empty, is passed through as `llmman serve`'s
/// optional positional argument so the daemon starts loading it
/// immediately (see cmd::serve::ServeArgs::model) instead of waiting for
/// the first request that references it. Pass "" when there's nothing to
/// preload — `run`/`pull`/`push` all pass "" so the daemon they spawn
/// stays a plain, model-agnostic `llmman serve` (only `launch` still
/// preloads, since its whole point is warming up one model for the
/// integration it's about to hand off to).
///
/// With `LLMMAN_NO_AUTOSTART` set, a server that does not answer is an error
/// instead of a spawn: whoever manages the daemon (sbx) must never get a
/// second one with this process's environment.
pub fn ensure_server(preload_model: &str) -> anyhow::Result<()> {
    ensure_server_with(preload_model, &[])
}

/// [`ensure_server`] for clients that run no model (`pull`, `push`): a daemon
/// it starts sets up its inference runtime after listening
/// (`llmman serve --defer-runtime`), so the command is not held up by it.
pub fn ensure_data_server() -> anyhow::Result<()> {
    ensure_server_with("", &["--defer-runtime"])
}

fn ensure_server_with(preload_model: &str, serve_args: &[&str]) -> anyhow::Result<()> {
    if crate::env_flag_set(NO_AUTOSTART_VAR) {
        let alive = server_alive();
        if !alive {
            check_legacy_port_record()?;
        }
        return require_server(alive, &server());
    }
    ensure_server_with_args(preload_model, serve_args)
}

/// `LLMMAN_NO_AUTOSTART`: client commands only talk to a running server.
pub const NO_AUTOSTART_VAR: &str = "LLMMAN_NO_AUTOSTART";

fn require_server(alive: bool, server: &str) -> anyhow::Result<()> {
    if alive {
        return Ok(());
    }
    anyhow::bail!(
        "no llmman server answers at {server} and {NO_AUTOSTART_VAR} is set, so none is \
         started. Start `llmman serve` (or unset {NO_AUTOSTART_VAR})"
    )
}

/// Like [`ensure_server`], forwarding additional `serve` options only when
/// spawning a new daemon. The caller must not pass `--detach` back to the child.
///
/// Whatever answers at `LLMMAN_HOST` is reused as is, a llmman daemon or an
/// Ollama alike: this never judges, stops or replaces a running server.
/// Nothing answering on a remote host is an error, since a daemon cannot be
/// started there.
pub fn ensure_server_with_args(preload_model: &str, serve_args: &[&str]) -> anyhow::Result<()> {
    if server_alive() {
        return Ok(());
    }
    check_legacy_port_record()?;
    if !host_is_local() {
        anyhow::bail!(
            "LLMMAN_HOST={} is unreachable, and llmman can't start a daemon on a remote host",
            server()
        );
    }
    let exe = std::env::current_exe().context("could not resolve own executable")?;

    let (log_path, in_temp) =
        serve_log_path(crate::default_store().ok().as_deref(), std::env::temp_dir());
    let log_path = Some(log_path);

    // create_dir_all the log's parent (e.g. ~/.local/share/llmman) before
    // ever trying to open it below: `OpenOptions::create(true)` only
    // creates the *file*, never missing intermediate directories, so on a
    // genuinely fresh machine (nothing has ever pulled/served a model
    // yet — confirmed missing on a real macOS CI runner) the `.open()`
    // below would otherwise fail every single time, permanently losing
    // the daemon's entire stdout/stderr to the `None` branch's
    // `Stdio::null()` fallback instead of just this one first call.
    if let Some(p) = log_path.as_ref().and_then(|p| p.parent()) {
        let _ = std::fs::create_dir_all(p);
    }
    // So the daemon's `main` does not repeat the moved-data-root note into
    // its log, which LLMMAN_MODELS may put outside the data root.
    if let Ok(root) = crate::data_root() {
        let _ = std::fs::create_dir_all(root);
    }

    // Rotate the previous daemon's log out of the way (serve.log ->
    // serve-1.log -> ... -> serve-5.log) instead of appending forever,
    // the same scheme Ollama's app uses for server.log (app/logrotate):
    // each spawned daemon gets a fresh log, the last MAX_LOG_FILES
    // daemons' logs stay around for diagnostics, and nothing grows
    // without bound. Only rotated here, right before an actual spawn — a
    // call that reuses an already-running daemon never touches its log.
    if let Some(p) = &log_path {
        rotate_log(p);
    }

    let mut cmd = Command::new(&exe);
    cmd.arg("serve");
    if !preload_model.is_empty() {
        cmd.arg(preload_model);
    }
    cmd.args(serve_args);
    cmd.stdin(Stdio::null());
    let pull_relay = log_path
        .as_deref()
        .and_then(|p| p.parent())
        .and_then(PullRelay::new);
    // Internal: never inherited from our own environment.
    cmd.env_remove(crate::container::PULL_PROGRESS_FILE_ENV)
        .env_remove(crate::container::PULL_PROGRESS_COLS_ENV);
    if let Some(relay) = &pull_relay {
        cmd.env(crate::container::PULL_PROGRESS_FILE_ENV, &relay.path)
            .env(
                crate::container::PULL_PROGRESS_COLS_ENV,
                relay.cols.to_string(),
            );
    }
    // Silently redirect the daemon's stdio to its log file (or /dev/null if
    // that file can't be opened) — no "starting serve" status line here:
    // every caller of ensure_server (run/pull/push/launch) wants to look
    // like a plain client of an already-running server, not announce that
    // it happened to be the one that started it this time. Anyone who
    // needs to know still can — see log_path above / `llmman serve.log`.
    match log_path
        .as_ref()
        .and_then(|p| open_serve_log(p, in_temp))
        .and_then(|f| f.try_clone().ok().map(|f2| (f, f2)))
    {
        Some((out, err)) => {
            cmd.stdout(out);
            cmd.stderr(err);
        }
        None => {
            cmd.stdout(Stdio::null());
            cmd.stderr(Stdio::null());
        }
    }
    detach(&mut cmd);
    let mut child = cmd.spawn().context("spawn llmman serve")?;

    // On its first start the daemon fetches its backends (llama.cpp; uv
    // and mlx-lm on macOS) before it binds, which can run well
    // past STARTUP_BUDGET. While a fetch is visibly live, keep waiting
    // and show what it is doing: stopping the daemon would discard the
    // partial work. The budget is the time spent neither listening nor
    // fetching, and restarts after each fetch so the daemon gets a full
    // budget to bind afterwards.
    let mut idle_since = std::time::Instant::now();
    let mut fetch_notice = FetchNotice::new(pull_relay);
    let mut polls = 0;
    loop {
        std::thread::sleep(startup_poll_interval(polls));
        polls += 1;
        if server_alive() {
            // The connect proves the daemon was alive an instant ago, not
            // that it survived: if it died right after accepting, report
            // its real exit status instead of an Ok the caller's next
            // request would contradict. A death after this check is
            // inherently unobservable from here.
            bail_if_exited(&mut child, log_path.as_deref())?;
            return Ok(());
        }
        // The daemon is in its own process group but still our child, so
        // try_wait catches an immediate startup failure (a bad LLMMAN_HOST,
        // say; a failed backend fetch is only a warning there) instead of
        // polling a dead port for 60s.
        bail_if_exited(&mut child, log_path.as_deref())?;
        match crate::llama_release::download_status() {
            Some(status) => {
                fetch_notice.update(&status);
                idle_since = std::time::Instant::now();
            }
            None if idle_since.elapsed() >= STARTUP_BUDGET => break,
            None => {}
        }
    }
    drop(fetch_notice);
    // The last in-loop probe may be stale by now; a daemon that
    // bound in that window is a healthy start, not a timeout. Same shape
    // as the in-loop success path: prove the daemon survived the accept
    // before reporting Ok.
    if server_alive() {
        bail_if_exited(&mut child, log_path.as_deref())?;
        return Ok(());
    }
    // The daemon may have exited right after the final poll above: check
    // once more so that narrow window still reports the exit status
    // instead of the generic timeout. If it exited because a competing
    // daemon won the bind, that daemon is the start.
    if bail_if_exited(&mut child, log_path.as_deref())? {
        return Ok(());
    }
    // Timed out with the daemon alive but not listening. If a backend
    // fetch began in the window since the loop's last look, leave the
    // daemon to finish it (see above) and say so.
    if crate::llama_release::download_in_progress() {
        anyhow::bail!(
            "llmman serve did not start within {}s: startup is still fetching an inference \
             backend (llama.cpp, or mlx-lm on macOS). The daemon was left running \
             so it can finish; retry this command once it does{}",
            STARTUP_BUDGET.as_secs(),
            log_tail(log_path.as_deref())
        );
    }
    // Otherwise stop it before reporting failure, rather than leave a
    // half-started daemon running detached after the user was told the
    // start failed, then wait so no zombie outlives this call. The
    // message must say the daemon was stopped, or the failure would read
    // as retryable against a daemon that is no longer there.
    // The daemon ends its own startup children first, so give it time.
    let pid = child.id();
    stop_group(pid, crate::childproc::STOP_BUDGET, || {
        child.try_wait().ok().flatten().is_some()
    });
    let _ = child.wait();
    anyhow::bail!(
        "llmman serve did not start within {}s and was stopped; run 'llmman serve' in the \
         foreground to watch what startup is doing{}",
        STARTUP_BUDGET.as_secs(),
        log_tail(log_path.as_deref())
    )
}

/// How long [`ensure_server_with_args`] waits before its `polls`-th probe of
/// the spawned daemon: exponential backoff from 5 ms, capped at 500 ms.
fn startup_poll_interval(polls: u32) -> Duration {
    Duration::from_millis(5u64.saturating_mul(1 << polls.min(7)).min(500))
}

/// Where a spawned daemon's output goes: `serve.log` beside the store, else
/// (`true`) a file in `temp` for the error to quote.
fn serve_log_path(
    store: Option<&std::path::Path>,
    temp: std::path::PathBuf,
) -> (std::path::PathBuf, bool) {
    match store.and_then(|store| store.parent()) {
        Some(dir) => (dir.join("serve.log"), false),
        None => (
            temp.join(format!("llmman-serve-{}.log", std::process::id())),
            true,
        ),
    }
}

/// Opens the daemon's log. A shared-temp-dir log is created exclusively, so a
/// planted file or symlink makes the open fail rather than be followed.
fn open_serve_log(path: &std::path::Path, exclusive: bool) -> Option<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if exclusive {
        options.create_new(true);
    } else {
        options.create(true).truncate(true);
    }
    options.open(path).ok()
}

/// How long [`ensure_server`] waits for a freshly spawned daemon that is
/// neither listening nor reporting a live backend fetch.
const STARTUP_BUDGET: Duration = Duration::from_secs(60);

/// How long a pull keeps the spinner before its output takes over: a
/// cached image answers in about a second, and "up to date" after every
/// daemon start would be noise.
const PULL_RELAY_DELAY: Duration = Duration::from_secs(2);

/// What [`ensure_server`] shows while its daemon is still fetching
/// backends: a spinner line with the daemon's latest progress text on a
/// terminal, else one plain notice the first time. A lasting container
/// image pull shows its own output instead ([`PullRelay`]). Cleared on drop.
struct FetchNotice {
    spinner: Option<ProgressBar>,
    announced: bool,
    relay: Option<PullRelay>,
    /// When a pull was first seen, until a different status is.
    pulling_since: Option<std::time::Instant>,
    /// Whether the last [`update`](Self::update) showed the relay.
    relaying: bool,
}

impl FetchNotice {
    fn new(relay: Option<PullRelay>) -> FetchNotice {
        FetchNotice {
            spinner: None,
            announced: false,
            relay,
            pulling_since: None,
            relaying: false,
        }
    }

    /// `status` is the marker text, `""` for a fetch that never set one.
    fn update(&mut self, status: &str) {
        if status == crate::container::PULL_STATUS {
            let pulling_for = self
                .pulling_since
                .get_or_insert_with(std::time::Instant::now)
                .elapsed();
            let relaying = self.relaying;
            if let Some(relay) = self
                .relay
                .as_mut()
                .filter(|_| relaying || pulling_for >= PULL_RELAY_DELAY)
            {
                // The pull's cursor movement would fight the spinner.
                if let Some(pb) = self.spinner.take() {
                    pb.finish_and_clear();
                }
                relay.drain();
                self.relaying = true;
                return;
            }
        } else {
            self.pulling_since = None;
        }
        self.finish_relay();
        let message = fetch_message(status);
        if !std::io::stderr().is_terminal() {
            if !self.announced {
                eprintln!("[llmman] {message}");
                self.announced = true;
            }
            return;
        }
        self.spinner
            .get_or_insert_with(|| crate::fmt::braille_spinner("{spinner} {msg}"))
            .set_message(message);
    }

    /// The marker can vanish before the last poll; show what it missed.
    fn finish_relay(&mut self) {
        if std::mem::take(&mut self.relaying) {
            if let Some(relay) = self.relay.as_mut() {
                relay.drain();
            }
        }
    }
}

impl Drop for FetchNotice {
    fn drop(&mut self) {
        self.finish_relay();
        if let Some(pb) = self.spinner.take() {
            pb.finish_and_clear();
        }
    }
}

/// Replays a spawned daemon's container image pull on this terminal. The
/// daemon runs the pull on a pty and appends what it draws to a file that
/// [`drain`](Self::drain) copies to stderr as it grows (see
/// `container::PULL_PROGRESS_FILE_ENV`). The file exists only while this
/// does, which is how the daemon knows someone is watching.
struct PullRelay {
    path: std::path::PathBuf,
    /// Terminal width for the daemon's pty.
    cols: u16,
    /// How much of the file has been shown.
    offset: u64,
}

/// One file per client process, so concurrent clients stay apart.
const PULL_PROGRESS_PREFIX: &str = "pull-progress-";

/// Older than this, another client's progress file is one a killed
/// client left behind.
const PULL_PROGRESS_STALE: Duration = Duration::from_secs(24 * 60 * 60);

impl PullRelay {
    /// `None` unless stderr is a terminal of known width.
    fn new(dir: &std::path::Path) -> Option<PullRelay> {
        Self::at(dir, crate::fmt::terminal_cols(2)?)
    }

    fn at(dir: &std::path::Path, cols: u16) -> Option<PullRelay> {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let stale = entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(PULL_PROGRESS_PREFIX)
                    && entry
                        .metadata()
                        .and_then(|m| m.modified())
                        .is_ok_and(|t| t.elapsed().is_ok_and(|age| age > PULL_PROGRESS_STALE));
                if stale {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        let path = dir.join(format!("{PULL_PROGRESS_PREFIX}{}", std::process::id()));
        crate::llama_release::create_new_file(&path).ok()?;
        Some(PullRelay {
            path,
            cols,
            offset: 0,
        })
    }

    /// Copies what the file has gained to stderr.
    fn drain(&mut self) {
        self.drain_to(&mut std::io::stderr());
    }

    fn drain_to(&mut self, out: &mut dyn std::io::Write) {
        use std::io::{Read, Seek, SeekFrom};
        let Ok(mut file) = std::fs::File::open(&self.path) else {
            return;
        };
        if file.seek(SeekFrom::Start(self.offset)).is_err() {
            return;
        }
        let mut chunk = Vec::new();
        if file.read_to_end(&mut chunk).is_ok() && !chunk.is_empty() {
            self.offset += chunk.len() as u64;
            let _ = out.write_all(&chunk);
            let _ = out.flush();
        }
    }
}

impl Drop for PullRelay {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The user-facing line for a daemon-side fetch reporting `status`, which
/// already names the backend ("downloading llama-…", "installing mlx-lm").
fn fetch_message(status: &str) -> String {
    const PREFIX: &str = "first run: setting up the llmman daemon's inference backends (one-time)";
    match status.trim() {
        "" => PREFIX.to_string(),
        status => format!("{PREFIX}: {status}"),
    }
}

/// Signals the process group led by `pid`; true if the group existed.
///
/// kill(2), not kill(1): procps-ng's kill(1) reads only the first digit
/// of a negative pid after a `-SIG` flag, so `kill -TERM -12345` issues
/// `kill(-1, SIGTERM)` — every process the user owns. It also exits 0
/// for a group that doesn't exist, defeating stop_group's escalation
/// check.
#[cfg(unix)]
pub(crate) fn kill_group(pid: u32, signal: libc::c_int) -> bool {
    let Some(pid) = signalable_pid(pid) else {
        return false;
    };
    // SAFETY: kill(2) has no memory-safety preconditions.
    unsafe { libc::kill(-pid, signal) == 0 }
}

/// Best-effort signal to the daemon's whole process group (it is its own
/// group leader, see detach), with no bare-pid fallback: callers here may
/// hold a reaped pid, and signalling that could hit a reused process.
#[cfg(unix)]
pub(crate) fn signal_group(pid: u32, force: bool) -> bool {
    kill_group(pid, if force { libc::SIGKILL } else { libc::SIGTERM })
}

/// Windows equivalent: taskkill's /T already targets the whole process
/// tree, and fails harmlessly on an already-dead pid.
#[cfg(windows)]
pub(crate) fn signal_group(pid: u32, force: bool) -> bool {
    taskkill(pid, force);
    // taskkill's exit codes don't reliably separate "no such pid" from
    // "needs /F" (a windowless process rejects the graceful form), so
    // always report possible survivors and let stop_group escalate.
    true
}

/// Best-effort stop of the daemon's whole process group: TERM first, then
/// escalate to a group KILL after a short grace so a slow-to-exit child
/// is actually stopped too. The escalation is skipped when the TERM found
/// nothing to signal (an already-empty group), which keeps bail_if_exited's
/// fast-fail path free of the grace sleep.
///
/// `grace` bounds the wait, which ends early once `exited` returns true.
pub(crate) fn stop_group(pid: u32, grace: Duration, mut exited: impl FnMut() -> bool) {
    if signal_group(pid, false) {
        let deadline = std::time::Instant::now() + grace;
        while !exited() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        signal_group(pid, true);
    }
}

/// Bails with the daemon's exit status (and its log tail) if the freshly
/// spawned `llmman serve` child has already exited; returns Ok(false) while
/// it's still running, and Ok(true) if it exited but a competing daemon is
/// serving. On the exited branch this also best-effort kills
/// the daemon's whole process group first, so a llama-server child the
/// daemon spawned before dying is not left holding a loaded model.
fn bail_if_exited(
    child: &mut std::process::Child,
    log_path: Option<&std::path::Path>,
) -> anyhow::Result<bool> {
    check_child_startup(child, log_path, server_alive)
}

/// Probe only after observing an exited child, including when another
/// caller won the bind. The injected probe makes that ordering testable.
fn check_child_startup(
    child: &mut std::process::Child,
    log_path: Option<&std::path::Path>,
    mut server_alive: impl FnMut() -> bool,
) -> anyhow::Result<bool> {
    let pid = child.id();
    let Some(status) = child.try_wait().context("wait on llmman serve")? else {
        return Ok(false);
    };
    // An exited child is not always a failed startup: two concurrent
    // clients can both spawn a daemon, and the loser can exit before the
    // winner answers: at the bind with "address in use", or on port 0 at
    // the port lock once the winner has published its port. Give the
    // competing listener a short grace period before reporting the child's
    // failure.
    // Do not depend on the shared serve.log to identify a bind conflict:
    // concurrent children can overwrite or rotate it.
    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    loop {
        if server_alive() {
            return Ok(true);
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(Duration::from_millis(50)));
    }
    // The daemon may have spawned a llama-server before dying, and that
    // child shares the daemon's process group (see detach), so stop the
    // group rather than orphan a loaded model. The leader itself is dead
    // and reaped by now; only the group form of the signal is meaningful
    // (see signal_group on why there is deliberately no single-pid
    // fallback here). stop_group only pays its grace sleep when the TERM
    // actually found a survivor, so the common childless fast-fail stays
    // fast.
    stop_group(pid, Duration::from_millis(500), || false);
    // Reading the log now needs no explicit sync: a daemon that fails via
    // its error-exit path reports on stderr, which Rust never buffers,
    // and that fd is redirected straight to the log file, so the reason
    // is visible to any reader before the exit is observable. A daemon
    // killed by a signal writes nothing; log_tail's "(see path)" fallback
    // covers that.
    anyhow::bail!(
        "llmman serve exited during startup ({status}){}",
        log_tail(log_path)
    )
}

/// The last few lines of the daemon's log, formatted for appending to an
/// error message; empty if there's no log path, just a pointer to the
/// path if the file is unreadable or has no content.
pub(crate) fn log_tail(log_path: Option<&std::path::Path>) -> String {
    let Some(path) = log_path else {
        return String::new();
    };
    let Ok(contents) = std::fs::read_to_string(path) else {
        return format!(" (see {})", path.display());
    };
    let lines: Vec<&str> = contents.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return format!(" (see {})", path.display());
    }
    let tail = &lines[lines.len().saturating_sub(5)..];
    format!("; last lines of {}:\n{}", path.display(), tail.join("\n"))
}

/// Puts the about-to-be-spawned child in its own process group (Unix) or
/// process group (Windows), so signals delivered to this process's
/// foreground process group (e.g. Ctrl-C in an interactive shell) don't
/// also terminate the daemon.
#[cfg(unix)]
pub(crate) fn detach(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    cmd.process_group(0);
}

#[cfg(windows)]
pub(crate) fn detach(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
}

/// How many rotated generations of serve.log to keep — the same count as
/// Ollama's app/logrotate.MaxLogFiles.
const MAX_LOG_FILES: u32 = 5;

/// Rotates `path` (e.g. serve.log) through numbered generations
/// (serve-1.log ... serve-5.log), dropping the oldest — a direct port of
/// Ollama's app/logrotate.Rotate, which its supervisor runs on every
/// server spawn. Purely best-effort: a rotation failure must never stop
/// the daemon from starting, the worst case is just an appended log.
fn rotate_log(path: &std::path::Path) {
    if !path.exists() {
        return;
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("serve");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("log");
    let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    for i in (1..=MAX_LOG_FILES).rev() {
        let older = dir.join(format!("{stem}-{i}.{ext}"));
        let newer = if i == 1 {
            path.to_path_buf()
        } else {
            dir.join(format!("{stem}-{}.{ext}", i - 1))
        };
        if newer.exists() {
            if older.exists() {
                let _ = std::fs::remove_file(&older);
            }
            let _ = std::fs::rename(&newer, &older);
        }
    }
}

// ---------------------------------------------------------------------------
// Windows-only: stop this process's own stdio handles from leaking into
// whatever it spawns
// ---------------------------------------------------------------------------

/// Root-caused a real Windows-only E2E hang: `cargo test`'s own harness
/// (tests/launch_e2e.rs's `spawn_with_timeout`) spawns `llmman run` with
/// piped stdout/stderr to capture its output live, and that child's own
/// `try_wait()`-detected exit was always reported correctly and promptly
/// — the hang was in the *next* step, `stdout_thread`/`stderr_thread`'s
/// `.join()`, which blocks on each reader thread's `read()` returning
/// `Ok(0)` (EOF). A pipe only reaches EOF once *every* handle to its
/// write end is closed — not just the one held by the process the reader
/// thinks it's reading from.
///
/// On Windows, any `CreateProcess` call that redirects a child's stdio via
/// a handle (a `File`, or another pipe — exactly what `ensure_server`
/// below does, redirecting the daemon's stdout/stderr to its log file)
/// requires `bInheritHandles = TRUE`, and that flag does not selectively
/// inherit only the handles you asked to redirect — it inherits *every*
/// handle in the parent's own handle table that's currently marked
/// inheritable. `llmman run`'s own stdout/stderr handles — received from
/// the test harness above specifically so they could be piped and
/// captured, which requires them to be inheritable in the first place —
/// are exactly such handles. So when `llmman run` calls `ensure_server`
/// and spawns the detached daemon below, that daemon process — which is
/// deliberately left running indefinitely — ends up with its own
/// duplicate, still-open handle to `llmman run`'s original stdout/stderr
/// pipes, even though its own stdio was separately, correctly redirected
/// to the log file. The pipe's write end therefore never fully closes,
/// the test harness's reader thread blocks on `read()` forever waiting
/// for an EOF that can now never come, and the *entire* E2E job times out
/// 45 minutes later with no error of its own — indistinguishable from
/// there being no bug at all up to that point, since `llmman run` itself
/// already exited successfully.
///
/// The fix: explicitly clear the inheritable flag on this process's own
/// three standard handles, once, as early as possible (see `main.rs`) —
/// before this process (or anything it calls into) ever spawns another
/// child with `bInheritHandles = TRUE` for any reason. This does not
/// affect this process's own use of those handles at all (only whether a
/// *future child* of this process can inherit them), and is safe to call
/// unconditionally even when nothing was ever piped in the first place
/// (`GetStdHandle` returning a real console handle, or even
/// `INVALID_HANDLE_VALUE`/null when there's no console at all, are all
/// handled as no-ops below).
#[cfg(windows)]
mod win_handles {
    use std::ffi::c_void;

    #[allow(non_snake_case)]
    extern "system" {
        fn GetStdHandle(nStdHandle: i32) -> *mut c_void;
        fn SetHandleInformation(hObject: *mut c_void, dwMask: u32, dwFlags: u32) -> i32;
    }

    const STD_INPUT_HANDLE: i32 = -10;
    const STD_OUTPUT_HANDLE: i32 = -11;
    const STD_ERROR_HANDLE: i32 = -12;
    const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;

    pub fn disable_std_handle_inheritance() {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                // SAFETY: GetStdHandle/SetHandleInformation are ordinary
                // kernel32 calls; `handle` is only ever passed to the one
                // API that accepts exactly this value (including the
                // documented NULL/INVALID_HANDLE_VALUE "no such stream"
                // cases, which SetHandleInformation simply fails on
                // harmlessly — the return value is deliberately ignored).
                unsafe {
                    let handle = GetStdHandle(which);
                    if !handle.is_null() && handle != usize::MAX as *mut c_void {
                        let _ = SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
                    }
                }
            }
        });
    }
}

/// See `win_handles`' own module doc comment. Must be called once, as
/// early as possible in `main()` — a no-op on every platform but Windows.
pub fn disable_std_handle_inheritance() {
    #[cfg(windows)]
    win_handles::disable_std_handle_inheritance();
}

/// The loopback entries for `NO_PROXY`. `127.0.0.1` stands beside its range
/// because some clients, such as Python's `urllib`, read no ranges. The
/// IPv4-mapped form has no range at all: Python's `httpx` fails on an IPv6 one.
const LOOPBACK_NO_PROXY: [&str; 5] = [
    "127.0.0.1",
    "127.0.0.0/8",
    "localhost",
    "::1",
    "::ffff:127.0.0.1",
];

/// Keeps requests to this machine away from a proxy, which cannot reach it:
/// adds [`LOOPBACK_NO_PROXY`] to `NO_PROXY` and `no_proxy`, for this process and
/// those it starts. On Windows, only where the environment sets up the proxy
/// or its exceptions. Must be called in `main()` before any of our threads or
/// HTTP clients exist.
pub fn bypass_proxy_for_loopback() {
    // On Windows, reqwest reads the system's proxy exceptions only while
    // `NO_PROXY` is unset: do not hide them when the system names the proxy.
    let proxy_in_env = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()));
    if cfg!(windows) && !proxy_in_env {
        return;
    }
    for (name, value) in no_proxy_env(
        &LOOPBACK_NO_PROXY,
        std::env::var("NO_PROXY").ok().as_deref(),
        std::env::var("no_proxy").ok().as_deref(),
    ) {
        std::env::set_var(name, value);
    }
}

/// `NO_PROXY`/`no_proxy` with `hosts` added to their values `upper` and
/// `lower`. Tools read either spelling, so both get the hosts; a spelling that
/// is unset or empty inherits the other's entries. A lone `*` already covers
/// every host, and curl and Python know it only on its own.
pub(crate) fn no_proxy_env(
    hosts: &[&str],
    upper: Option<&str>,
    lower: Option<&str>,
) -> Vec<(&'static str, String)> {
    [("NO_PROXY", upper, lower), ("no_proxy", lower, upper)]
        .into_iter()
        .map(|(name, own, other)| {
            let mut list = [own, other]
                .into_iter()
                .flatten()
                .map(|list| list.trim().trim_end_matches(','))
                .find(|list| !list.is_empty())
                .unwrap_or_default()
                .to_string();
            for host in hosts {
                if list == "*" || list.split(',').any(|e| e.trim().eq_ignore_ascii_case(host)) {
                    continue;
                }
                if !list.is_empty() {
                    list.push(',');
                }
                list.push_str(host);
            }
            (name, list)
        })
        .collect()
}

/// A single line of Ollama's streamed NDJSON progress protocol (see
/// api.ProgressResponse) — status text plus an optional error, and
/// either our own aggregate total/completed byte counts across the whole
/// pull/push (no digest), once cmd::serve::ollama's stream_ffi_progress has
/// one to report — see that function's own doc comment for where these
/// come from — or real Ollama's per-layer digest/total/completed.
#[derive(Deserialize)]
struct ProgressLine {
    status: Option<String>,
    error: Option<String>,
    /// A message the daemon needs a human to see — today, the outcome of
    /// a signature check (see `crate::verify::Verdict`). Relayed rather
    /// than logged because the daemon's stderr is a log file, while this
    /// process is the one attached to a terminal.
    #[serde(default)]
    notice: Option<String>,
    /// The manifest digest a push landed on, for `--sign-key` to sign
    /// here rather than in the daemon. See `cmd::serve::ollama`'s `push_impl`.
    /// With a `total`, the layer an Ollama pull line is about instead.
    #[serde(default)]
    digest: Option<String>,
    /// How a pull of a stored model ended; see [`PullEnd`].
    #[serde(default)]
    result: Option<PullEnd>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    completed: Option<u64>,
    /// Bytes in `completed` that did not come over this connection (a
    /// cached layer, a resumed part file, a blob another pull fetched).
    /// They fill the bar, but must not read as transfer speed.
    #[serde(default)]
    skipped: Option<u64>,
}

/// What a pull did about a model that was stored already.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PullEnd {
    Updated,
    UpToDate,
    /// Its source could not be asked, as a notice explains.
    Kept,
    #[serde(other)]
    Unknown,
}

/// What a pull/push stream reported besides its progress.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct StreamEnd {
    /// The manifest digest `/api/push` landed on, for `--sign-key`.
    pub digest: Option<String>,
    pub pull: Option<PullEnd>,
}

/// The indicatif template shared by `llmman pull`/`llmman push`'s
/// byte-level bar — deliberately similar in shape to `llmman transfer`'s
/// own mpb bars (go-shim/shared_oci.go's addLayerBar) so both commands'
/// output looks like the same family of progress bar.
///
/// The leading `{msg}` is the *reference* being pulled/pushed, not the
/// generic status word ("pulling"/"pushing") — that word was already
/// printed as its own plain line the moment byte-level reporting hadn't
/// started yet (see stream_progress), so repeating it here as the bar's
/// own label just showed "pulling" twice in a row, stacked directly on
/// top of each other, for no added information.
///
/// `wide_bar` fills whatever width the terminal has left (a fixed 32-cell
/// bar made the line 90 columns, which wrapped at 80), and the label is
/// truncated (`!`) so a long reference can't push the line past the edge.
/// The time left comes last, from [`ETA_COLUMNS`] on: at 60 columns the
/// fixed parts already use 58. It is blank, not `0s`, before any bytes arrive.
fn progress_bar_style(columns: u16) -> ProgressStyle {
    ProgressStyle::with_template(if columns >= ETA_COLUMNS {
        "{msg:<20!} [{wide_bar:.cyan/blue}] {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>12} {eta:>4}"
    } else {
        "{msg:<20!} [{wide_bar:.cyan/blue}] {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>12}"
    })
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .with_key(
        "eta",
        |state: &indicatif::ProgressState, w: &mut dyn std::fmt::Write| {
            if state.per_sec() > 0.0 {
                let _ = write!(w, "{:#}", indicatif::HumanDuration(state.eta()));
            }
        },
    )
    .progress_chars("=> ")
}

/// The narrowest terminal whose pull bar shows the time left.
const ETA_COLUMNS: u16 = 80;

fn new_pull_bar(
    total: u64,
    reference: &str,
    target: ProgressDrawTarget,
    columns: u16,
) -> ProgressBar {
    let pb = ProgressBar::with_draw_target(Some(total), target);
    pb.set_style(progress_bar_style(columns));
    pb.set_message(reference.to_string());
    pb
}

/// The width of stderr in columns, or 0 when it is not a terminal or the
/// width cannot be read: 0 keeps the narrow layout without a time left.
fn terminal_columns() -> u16 {
    console::Term::stderr()
        .size_checked()
        .map_or(0, |(_, columns)| columns)
}

/// POSTs `{"model": reference}` to `path` (e.g. "/api/pull" or "/api/push")
/// on the local daemon and renders each streamed line as it arrives: when
/// stderr is a terminal, a byte-level progress bar for any line carrying a
/// nonzero `total` (see ProgressLine); when stderr is not a terminal,
/// periodic plain byte-progress lines on stderr (first update, each new
/// 10% bucket, a drop of more than one bucket, a newly completed total, or
/// every 30 seconds). Plain status lines go to stdout — matching how
/// `llmman transfer`'s own mpb bars render foreground FFI progress.
///
/// A pull to a server on this machine also warns, once, when the model is
/// bigger than this computer's memory (see `memory_warning`).
///
/// One case gets special-cased rather than handed to the animated bar:
/// llmman's local store is content-addressed, so a very common pull is
/// one where every blob is already on disk under a *different* reference
/// (see go-shim/backend_podman.go's ProgressEventSkipped handling) —
/// go.podman.io/image credits that instantly, so the very first
/// byte-count line this function ever sees already has completed==total.
/// Handing that straight to indicatif produced a bar that renders
/// "already 100% full" from its first frame (never visibly animating at
/// all — indistinguishable, at a glance, from a bar that's stuck) with a
/// `bytes_per_sec` figure computed as total/elapsed since the bar was
/// just created a moment ago — a wildly inflated number (multiple GiB/s
/// or even TiB/s) that then decays back down over the next several
/// polling ticks purely because the (fixed) numerator is being divided by
/// a (growing) denominator, not because anything is actually slowing
/// down. Nothing about that display was wrong, exactly, but it looked
/// exactly like a hang to a real reader, however briefly. Detecting that
/// exact shape up front and printing one plain "already have it" line
/// instead is both more honest (no bytes are moving) and reads instantly
/// as "done", not "stuck".
///
/// Returns an error if the stream reports one, or if it ends without ever
/// reporting "success".
pub fn stream_progress(
    path: &str,
    reference: &str,
    hf_token: Option<&crate::hf::RequestToken>,
) -> anyhow::Result<StreamEnd> {
    let mut body = serde_json::json!({"model": reference});
    if let Some(token) = hf_token {
        body["hf_token"] = token.as_str().into();
    }
    // `reference` may carry a tracker passkey or URL credentials: the request
    // needs them, nothing printed may show them.
    let shown = crate::sources::torrent::reference::redact(reference);

    let client = progress_client(hf_token.is_some() || shown != reference)?;
    let resp = client
        .post(format!("{}{path}", server()))
        .json(&body)
        .send()
        .with_context(|| format!("request {path} for {shown}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        anyhow::bail!(
            "{}",
            api_error(&body)
                .unwrap_or_else(|| format!("{path} {shown}: server returned {status}: {body}"))
        );
    }

    let mut progress = PullProgress::new(
        &shown,
        ProgressDrawTarget::stderr,
        std::io::stderr().is_terminal(),
    );
    // Not for a push, nor for a server on another machine, which loads the
    // model into its own memory.
    if path == "/api/pull" && host_is_local() {
        let memory = std::sync::Arc::new(OnceLock::new());
        let found = std::sync::Arc::clone(&memory);
        // Detecting the GPU can take a moment: the download does not wait.
        std::thread::spawn(move || found.set(crate::hostgpu::model_memory_bytes()));
        progress.memory = Some(memory);
    }
    progress.follow(
        std::io::BufReader::new(resp),
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    )
}

/// The error for a pull/push stream that ended before its "success" line.
/// `log` is the log a server that llmman started here writes to.
fn stream_cut(reference: &str, log: Option<&Path>) -> anyhow::Error {
    let log = log
        .map(|log| {
            format!(
                ". If llmman started it in the background, its log is {}",
                log.display()
            )
        })
        .unwrap_or_default();
    anyhow::anyhow!(
        "the connection to the llmman server ended before {reference} was finished; \
         the server may have stopped. Run the same command again{log}"
    )
}

/// The log of a server on this machine that llmman started in the background.
fn local_serve_log() -> Option<PathBuf> {
    if !host_is_local() {
        return None;
    }
    let (log, in_temp) =
        serve_log_path(crate::default_store().ok().as_deref(), std::env::temp_dir());
    (!in_temp).then_some(log)
}

/// The client for a pull/push stream. A request carrying a credential must not
/// follow a 307/308 to another origin, which would resend the body there.
fn progress_client(carries_token: bool) -> anyhow::Result<reqwest::blocking::Client> {
    let mut builder = client_builder()?.timeout(None); // transfers outlast any fixed timeout
    if carries_token {
        builder = builder.redirect(crate::authscheme::same_origin_redirects());
    }
    builder.build().context("build http client")
}

/// Step and time bounds for plain progress lines when stderr is not a terminal.
const PLAIN_PROGRESS_STEP_PCT: u64 = 10;
const PLAIN_PROGRESS_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// The warning for a model of `size` bytes on a computer whose models can
/// load into `memory` bytes (0 if unknown), when it does not fit.
fn memory_warning(size: u64, memory: u64) -> Option<String> {
    (memory > 0 && size > memory).then(|| {
        format!(
            "this model is {} and this computer has {} of memory; \
             it may fail to load or be very slow (Ctrl-C to stop)",
            crate::fmt::human_size(size),
            crate::fmt::human_size(memory),
        )
    })
}

/// The state [`stream_progress`] keeps across a pull/push stream's
/// lines, apart from the HTTP so it can be fed fake streams.
struct PullProgress<'a> {
    reference: &'a str,
    draw_target: Box<dyn Fn() -> ProgressDrawTarget + 'a>,
    // Read again on every byte line so a terminal resized mid-transfer
    // switches between the wide (with time left) and narrow layouts.
    term_columns: Box<dyn Fn() -> u16 + 'a>,
    // The width the bar's current style was built for.
    bar_columns: Option<u16>,
    // The cumulative skipped bytes already seen on the stream.
    skipped_seen: u64,
    stderr_is_tty: bool,
    last_plain_bucket: Option<u64>,
    last_plain_total: Option<u64>,
    last_plain_at: Option<std::time::Instant>,
    saw_success: bool,
    end: StreamEnd,
    last_status: String,
    bar: Option<ProgressBar>,
    // Set once we've printed the "already have it" shortcut line (see
    // `stream_progress`'s doc comment), so a pull whose bytes were all
    // instant-credited doesn't print that line again on every further
    // completed==total poll before "success" finally arrives.
    printed_instant_complete: bool,
    // Ollama's per-layer progress, by digest. llmman's daemon sends one
    // aggregate with no digest, which bypasses this.
    layers: std::collections::HashMap<String, (u64, u64)>,
    // The total of an instant-credited first byte line not yet announced.
    // From a layer-by-layer stream it waits for the end of the layers, as
    // the first layer on its own can be complete while the next is not.
    instant_total: Option<u64>,
    had_bar: bool,
    // This computer's memory, for `memory_warning`, once a thread has
    // found it (0 if unknown). None when there is nothing to warn about: a
    // push, a server on another machine, or a warning already printed.
    memory: Option<std::sync::Arc<OnceLock<u64>>>,
}

impl<'a> PullProgress<'a> {
    fn new(
        reference: &'a str,
        draw_target: fn() -> ProgressDrawTarget,
        stderr_is_tty: bool,
    ) -> Self {
        Self {
            reference,
            draw_target: Box::new(draw_target),
            term_columns: Box::new(terminal_columns),
            bar_columns: None,
            skipped_seen: 0,
            stderr_is_tty,
            last_plain_bucket: None,
            last_plain_total: None,
            last_plain_at: None,
            saw_success: false,
            end: StreamEnd::default(),
            last_status: String::new(),
            bar: None,
            printed_instant_complete: false,
            layers: std::collections::HashMap::new(),
            instant_total: None,
            had_bar: false,
            memory: None,
        }
    }

    /// Prints `[llmman] {text}` to `err`, above the bar if one is drawn.
    fn notice(&self, text: &str, err: &mut dyn std::io::Write) {
        // suspend(), so the message doesn't land in the middle of a
        // half-drawn bar and get overwritten by the next frame.
        match &self.bar {
            Some(b) => b.suspend(|| {
                let _ = writeln!(err, "[llmman] {text}");
            }),
            None => {
                let _ = writeln!(err, "[llmman] {text}");
            }
        }
    }

    /// Warns, once, when a model of `total` bytes is bigger than this
    /// computer's memory. Checked on every byte line, as the total can
    /// grow and the memory be found only after the first.
    fn warn_if_too_big(&mut self, total: u64, err: &mut dyn std::io::Write) {
        let memory = self.memory.as_ref().and_then(|m| m.get().copied());
        if let Some(warning) = memory.and_then(|memory| memory_warning(total, memory)) {
            self.memory = None;
            self.notice(&warning, err);
        }
    }

    /// Prints a plain progress line to `err` when stderr is not a terminal,
    /// at the first byte update and whenever progress crosses a 10% bucket,
    /// drops by more than one bucket, finishes a new total, or 30s passes.
    fn maybe_print_plain_progress(
        &mut self,
        completed: u64,
        total: u64,
        now: std::time::Instant,
        err: &mut dyn std::io::Write,
    ) {
        if self.stderr_is_tty || total == 0 {
            return;
        }
        let pct = (u128::from(completed) * 100 / u128::from(total)) as u64;
        let bucket = pct / PLAIN_PROGRESS_STEP_PCT;
        let first = self.last_plain_bucket.is_none();
        let bucket_changed = self
            .last_plain_bucket
            .is_some_and(|last| bucket > last || last > bucket + 1);
        let total_completed = completed == total && self.last_plain_total != Some(total);
        let timed_out = self
            .last_plain_at
            .is_some_and(|last| now.saturating_duration_since(last) >= PLAIN_PROGRESS_INTERVAL);
        if !(first || bucket_changed || total_completed || timed_out) {
            return;
        }
        let _ = writeln!(
            err,
            "{}: {} of {} ({pct}%)",
            self.reference,
            crate::fmt::human_size(completed),
            crate::fmt::human_size(total),
        );
        self.last_plain_bucket = Some(bucket);
        self.last_plain_total = Some(total);
        self.last_plain_at = Some(now);
    }

    /// Prints the pending "already have it" line, if any.
    fn announce_instant(&mut self, out: &mut dyn std::io::Write) {
        let Some(total) = self.instant_total.take() else {
            return;
        };
        if !self.printed_instant_complete {
            let _ = writeln!(
                out,
                "Already have {} ({})",
                self.reference,
                crate::fmt::human_size(total)
            );
            self.printed_instant_complete = true;
        }
        self.last_status = "pulling".to_string(); // suppress a redundant plain "pulling" line
    }

    /// Handles one line of the stream; `out` is stdout and `err` stderr.
    fn line(
        &mut self,
        line: &str,
        out: &mut dyn std::io::Write,
        err: &mut dyn std::io::Write,
    ) -> anyhow::Result<()> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        let Ok(msg) = serde_json::from_str::<ProgressLine>(line) else {
            return Ok(()); // tolerate stray non-JSON keepalive output
        };
        let digest = msg.digest.filter(|d| !d.is_empty());
        let total = msg.total.filter(|&t| t > 0);
        // A digest alone is a push's result; with a total it is one layer
        // of an Ollama pull.
        if let (Some(d), None) = (&digest, total) {
            self.end.digest = Some(d.clone());
            return Ok(());
        }
        // Left for the caller's last line to say.
        if msg.result.is_some() {
            self.end.pull = msg.result;
            return Ok(());
        }
        if let Some(notice) = msg.notice.filter(|n| !n.is_empty()) {
            self.notice(&notice, err);
            return Ok(());
        }
        if let Some(e) = msg.error.filter(|e| !e.is_empty()) {
            if let Some(b) = self.bar.take() {
                b.abandon(); // leave whatever was drawn in place instead of clearing it
            }
            // Only prefix with `reference` if the error doesn't already
            // mention it — many pull failures (e.g. containerd's "not
            // found") already embed the exact reference themselves, and
            // piling this prefix on unconditionally produced the same
            // reference two or three times over in one error line.
            if e.contains(self.reference) {
                anyhow::bail!("{e}");
            }
            anyhow::bail!("{}: {e}", self.reference);
        }

        if let Some(total) = total {
            let completed = msg.completed.unwrap_or(0).min(total);
            let (total, completed) = match digest {
                Some(d) => {
                    self.layers.insert(d, (total, completed));
                    self.layers
                        .values()
                        .fold((0, 0), |(t, c), (lt, lc)| (t + lt, c + lc))
                }
                None => (total, completed),
            };

            // Instant-credit shortcut (see `stream_progress`'s doc
            // comment): the *first* poll this function ever sees a
            // nonzero total on is already ≥99% complete, so whatever
            // sliver (if any) is still outstanding isn't a real,
            // animatable transfer — it's noise from total/completed being
            // credited by two separate calls a poll interval apart on the
            // Go side (go-shim/progress_state.go's progressAddTotal/
            // progressAddCompleted), not a meaningful amount of remaining
            // work. A genuine transfer's first-ever byte line is nowhere
            // near this close to done (that's what makes the animated
            // bar below worth showing at all). Checked only while
            // bar.is_none(): once a real bar has been created because an
            // earlier poll didn't clear this bar, later polls update it
            // normally even if they happen to also reach ≥99%.
            //
            // 99%, not 100% exactly: an earlier version of this required
            // completed==total on the nose and missed a real case where
            // two multi-hundred-MB blobs were skip-credited instantly but
            // a trailing few-hundred-byte config blob's own (separate,
            // genuinely tiny) transfer hadn't landed yet on that same
            // poll — 99.99996% done, not 100.000% done, but just as
            // clearly "nothing left worth animating" either way.
            let layered = !self.layers.is_empty();
            if self.bar.is_none() && completed * 100 >= total * 99 && !(layered && self.had_bar) {
                self.instant_total = Some(total);
                if !layered {
                    self.announce_instant(out);
                }
                return Ok(());
            }

            // Only while bytes are moving, when Ctrl-C saves the wait.
            self.warn_if_too_big(total, err);

            // A byte-level progress line: render/update the bar instead of
            // printing a new line for every update.
            self.instant_total = None;
            self.had_bar = true;
            let skipped = msg.skipped.unwrap_or(0);
            let columns = (self.term_columns)();
            let created = self.bar.is_none();
            let resized = !created && self.bar_columns != Some(columns);
            let (reference, draw_target) = (self.reference, &self.draw_target);
            let pb = self.bar.get_or_insert_with(|| {
                let pb = new_pull_bar(total, reference, draw_target(), columns);
                // Bytes stored before count at once: not a speed to go by.
                pb.set_position(completed);
                pb.reset_eta();
                pb
            });
            if resized {
                // indicatif only shrinks wide_bar by itself; the fixed
                // fields around it, including the time left, come from
                // the template, so rebuild it for the new width.
                pb.set_style(progress_bar_style(columns));
            }
            self.bar_columns = Some(columns);
            pb.set_length(total);
            pb.set_position(completed);
            if !created && skipped > self.skipped_seen {
                // Bytes credited at once (a cached layer, a resumed part
                // file) jump `completed`. Make that the estimator's new
                // starting point so the jump is not taken for this
                // connection's speed and the time left does not collapse.
                pb.tick();
                pb.reset_eta();
                pb.tick();
            }
            self.skipped_seen = skipped;
            self.maybe_print_plain_progress(completed, total, std::time::Instant::now(), err);
            return Ok(());
        }
        // No byte counts on this line: finish/clear any bar in progress
        // before falling back to plain status text, so the two don't
        // interleave on the same terminal lines.
        self.announce_instant(out);
        if let Some(b) = self.bar.take() {
            b.finish_and_clear();
        }
        if let Some(status) = msg.status {
            if !status.is_empty() && status != self.last_status {
                let _ = writeln!(out, "{status}");
                self.last_status = status;
            }
            self.saw_success = self.last_status == "success";
        }
        Ok(())
    }

    /// Reads the stream to its end, where a server that stops breaks it off:
    /// what it reported.
    fn follow(
        mut self,
        stream: impl BufRead,
        out: &mut dyn std::io::Write,
        err: &mut dyn std::io::Write,
    ) -> anyhow::Result<StreamEnd> {
        for line in stream.lines().map_while(Result::ok) {
            self.line(&line, out, err)?;
        }
        self.finish(out)
    }

    /// The end of the stream: what it reported.
    fn finish(mut self, out: &mut dyn std::io::Write) -> anyhow::Result<StreamEnd> {
        self.announce_instant(out);
        if let Some(b) = self.bar.take() {
            b.finish_and_clear();
        }
        if !self.saw_success {
            return Err(stream_cut(self.reference, local_serve_log().as_deref()));
        }
        Ok(self.end)
    }
}

/// The part of Ollama's `api.ShowResponse` that `llmman run` and
/// `llmman launch` read.
#[derive(Debug, Default, Deserialize)]
pub struct ShowResponse {
    /// `"completion"`, `"vision"`, … — see `crate::modelpack::capabilities`.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// The model's chat template, if any (see `crate::modelpack::chat_template`).
    #[serde(default)]
    pub template: Option<String>,
    /// The GGUF header's metadata keys. Untyped so that any shape an
    /// older daemon sends decodes.
    #[serde(default)]
    pub model_info: serde_json::Value,
}

impl ShowResponse {
    /// The trained context, `{general.architecture}.context_length`;
    /// `None` when absent or zero.
    pub fn context_length(&self) -> Option<u64> {
        let arch = self.model_info.get("general.architecture")?.as_str()?;
        self.model_info
            .get(format!("{arch}.context_length"))?
            .as_u64()
            .filter(|n| *n > 0)
    }

    /// The template's thinking controls; `None` without a template.
    pub fn thinking_controls(&self) -> Option<crate::chat_template::ThinkingControls> {
        self.template
            .as_deref()
            .map(crate::chat_template::thinking_controls)
    }

    /// Ollama's `RunHandler`: `opts.MultiModal` = vision or audio.
    pub fn multimodal(&self) -> bool {
        self.capabilities
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_VISION || c == "audio")
    }

    /// Takes images *in* — unlike [`Self::image`], which generates them,
    /// and [`Self::multimodal`], which audio alone also satisfies.
    pub fn vision(&self) -> bool {
        self.capabilities
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_VISION)
    }

    /// A decision model (see `cmd::run::decide`).
    pub fn decision(&self) -> bool {
        self.capabilities
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_DECISION)
    }

    /// An image generation model (see `crate::imagegen`).
    pub fn image(&self) -> bool {
        self.capabilities
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_IMAGE)
    }
}

/// Ollama's `client.Show`: a read-only `/api/show` lookup. `Ok(None)` is
/// a 404 only; any other failure is an error, as in `showOrPullModel`.
pub fn show(reference: &str) -> anyhow::Result<Option<ShowResponse>> {
    let resp = client()?
        .post(format!("{}/api/show", server()))
        .json(&serde_json::json!({"model": reference}))
        .send()
        .with_context(|| format!("request /api/show for {reference}"))?;
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !resp.status().is_success() {
        let body = resp.text().unwrap_or_default();
        anyhow::bail!("{}", api_error(&body).unwrap_or(body));
    }
    // An older daemon omits `capabilities`; serde(default) handles it.
    let body = resp
        .json::<ShowResponse>()
        .with_context(|| format!("decode /api/show for {reference}"))?;
    Ok(Some(body))
}

/// Ensures `reference` is in the daemon's local store, pulling it (with
/// `llmman pull`'s progress) if not, and returns its `/api/show` info.
///
/// Mirrors ollama's `showOrPullModel`: Show, Pull on a 404, Show again —
/// so a bad reference fails before the prompt loop.
///
/// `hf_token` is asked only when a pull is needed.
pub fn ensure_model_pulled(
    reference: &str,
    hf_token: impl FnOnce() -> anyhow::Result<Option<crate::hf::RequestToken>>,
) -> anyhow::Result<ShowResponse> {
    if let Some(info) = show(reference)? {
        return Ok(info);
    }
    let pull = crate::sources::torrent::reference::pull_reference(reference);
    stream_progress("/api/pull", &pull, hf_token()?.as_ref())?;
    show(reference)?.ok_or_else(|| anyhow::anyhow!("{reference}: not found after pull"))
}

/// Pushes `reference` via the daemon's `/api/push` and returns the
/// manifest digest it landed on, for `cmd::push --sign-key` to sign.
///
/// The daemon is deliberately not asked to sign: see
/// `cmd::serve::ollama`'s `push_impl` for why a caller-supplied key path
/// is not something an unauthenticated loopback endpoint may accept.
pub fn push(reference: &str) -> anyhow::Result<Option<String>> {
    stream_progress("/api/push", reference, None).map(|end| end.digest)
}

/// POSTs the Ollama unload sentinel (`{"model": reference, "keep_alive":
/// 0}`, no `prompt` field — i.e. an empty prompt) to `/api/generate` —
/// see `cmd::serve::ollama`'s `handle_ollama_generate` for the server side that
/// reads this exact shape as an immediate-unload request, mirroring real
/// Ollama's own `ollama stop` (`cmd/cmd.go`'s `loadOrUnloadModel`). Used
/// by `llmman stop`.
///
/// `Ok(false)` is the daemon's "no such model" answer, which `llmman
/// stop` renders as its error; `Ok(true)` covers a model loaded or not,
/// which the unload does not distinguish, matching ollama. Any other
/// failure is reported with the server's own message, or its status and
/// body when there is none, a 404 included: a proxy in front of the
/// daemon answers 404 too, and "couldn't find model" would be the wrong
/// story for that.
pub fn unload(reference: &str) -> anyhow::Result<bool> {
    let resp = client()?
        .post(format!("{}/api/generate", server()))
        .json(&serde_json::json!({"model": reference, "keep_alive": 0}))
        .send()
        .with_context(|| format!("request /api/generate (unload) for {reference}"))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(true);
    }
    let body = resp.text().unwrap_or_default();
    if status == reqwest::StatusCode::NOT_FOUND && is_model_not_found_body(&body, reference) {
        return Ok(false);
    }
    anyhow::bail!(
        "{}",
        api_error(&body)
            .unwrap_or_else(|| format!("stop {reference}: server returned {status}: {body}"))
    );
}

/// Loads `reference` and reports the context window the runner actually
/// got, from `/api/ps` — the post-load `n_ctx`, not the trained context
/// `/api/show` reports. `None` when the daemon does not report one (a
/// vLLM- or MLX-backed model) or could not be asked; a load that failed is an
/// error ([`load_at`]).
///
/// The load is the point. `ensure_model_pulled` only pulls, and
/// `ensure_server` preloads only when it spawns, so on a reused daemon
/// the model is usually still cold — and an OOM retry halves `--ctx-size`
/// during that load, which is exactly the value a caller needs to read
/// back rather than predict.
pub fn loaded_context_length(reference: &str) -> anyhow::Result<Option<u64>> {
    Ok(load_at(&server(), reference)?
        .then(|| running_context_length(reference))
        .flatten())
}

/// Loads `reference` at the daemon at `origin`: whether it did, or the
/// daemon's reason when the model does not load (its 500). Anything else that
/// goes wrong, such as a full queue, says nothing about the model.
fn load_at(origin: &str, reference: &str) -> anyhow::Result<bool> {
    // Ollama's load sentinel: no prompt, and no `keep_alive` of its
    // own, so the daemon's default decides how long the model stays
    // (an absent field never reads as an unload — see
    // `is_explicit_unload` in cmd::serve). This only asks for the load,
    // so `/api/ps` has something to report. A big model takes longer than the
    // client's default 30 seconds.
    let client = client_builder()?
        .timeout(None)
        .build()
        .context("build http client")?;
    let Ok(resp) = client
        .post(format!("{origin}/api/generate"))
        .json(&serde_json::json!({"model": reference}))
        .send()
    else {
        return Ok(false);
    };
    if resp.status() == reqwest::StatusCode::INTERNAL_SERVER_ERROR {
        if let Some(why) = api_error(&resp.text().unwrap_or_default()) {
            anyhow::bail!("{reference} does not load: {why}");
        }
        return Ok(false);
    }
    Ok(resp.status().is_success())
}

/// `reference`'s window from `/api/ps`, without loading it: `None` when it
/// is not loaded, or the daemon reports no window or cannot be asked.
pub fn running_context_length(reference: &str) -> Option<u64> {
    let ps: PsWindows = get_json("/api/ps").ok()?;
    ps_window(ps.models, reference)
}

/// `reference`'s `context_length` in its `/v1/models` row, from
/// `GET /v1/models/{reference}`, or the whole list on a daemon older than that
/// route: `None` for a model the daemon does not list (a provider model, a
/// pair), a daemon older than the field, or one that cannot be asked.
pub fn listed_context_length(reference: &str) -> Option<u64> {
    listed_context_length_at(&server(), reference)
}

/// [`listed_context_length`] from the daemon at `origin`.
pub(crate) fn listed_context_length_at(origin: &str, reference: &str) -> Option<u64> {
    let resp = client()
        .ok()?
        .get(format!("{origin}{}", model_path(reference)))
        .send()
        .ok()?;
    let rows = if resp.status() == reqwest::StatusCode::NOT_FOUND {
        // The route's own 404: the daemon lists no such model. v0.1.836 to
        // v0.1.839 sent it for every ID but a registry or Hugging Face name.
        let not_found = format!("model '{reference}' not found");
        if crate::shortnames::is_registry_or_hf_ref(reference)
            && api_error(&resp.text().unwrap_or_default()).is_some_and(|e| e == not_found)
        {
            return None;
        }
        get_json_at::<ListedModels>(origin, "/v1/models").ok()?.data
    } else {
        vec![resp.error_for_status().ok()?.json::<ModelWindow>().ok()?]
    };
    // Pool looks its model up by this reference: a row under another ID,
    // such as the tag a digest resolves to, is no window it will find.
    let name = crate::storage::default_tag(reference);
    rows.into_iter()
        .find(|row| crate::storage::default_tag(&row.name) == name)?
        .context_length
}

/// `/v1/models/{reference}`, the reference percent-encoded as one path segment.
pub(crate) fn model_path(reference: &str) -> String {
    format!("/v1/models/{}", encode_path_segment(reference))
}

/// `reference`'s window among the models `/api/ps` reports loaded.
///
/// The tag is defaulted on both sides: `/api/ps` answers under the
/// reference `ensure_model` loaded the model as, which it ran through
/// `default_tag` first, while a caller's own spelling is untagged
/// (`resolve` leaves `gemma4` as `docker.io/ai/gemma4`). An
/// exact match therefore finds nothing and reports no window at all.
fn ps_window(models: Vec<ModelWindow>, reference: &str) -> Option<u64> {
    let local = crate::storage::default_tag(crate::hybrid::local_half(reference));
    models
        .into_iter()
        .find(|m| crate::storage::default_tag(&m.name) == local)
        .and_then(|m| m.context_length)
}

/// The two `/api/ps` fields [`loaded_context_length`] needs; the CLI's
/// own `cmd::ps` parses the rest for display.
#[derive(serde::Deserialize)]
struct PsWindows {
    models: Vec<ModelWindow>,
}

#[derive(serde::Deserialize)]
struct ListedModels {
    data: Vec<ModelWindow>,
}

#[derive(serde::Deserialize)]
struct ModelWindow {
    #[serde(alias = "id")]
    name: String,
    context_length: Option<u64>,
}

#[cfg(test)]
impl ModelWindow {
    fn new(name: &str, context_length: Option<u64>) -> Self {
        Self {
            name: name.to_string(),
            context_length,
        }
    }
}

/// The `{"error":"model '<name>' not found"}` this daemon sends for
/// `reference` (see `unload_model` in cmd::serve), with the name the
/// daemon was asked for, a pair's local half; parsed through `api_error`,
/// so an HTML page or a proxy's own JSON does not pass by containing the
/// words, and a 404 about some other model does not pass either.
pub(crate) fn is_model_not_found_body(body: &str, reference: &str) -> bool {
    let expected = format!("model '{}' not found", crate::hybrid::local_half(reference));
    api_error(body).is_some_and(|e| e == expected)
}

/// A plain `GET {server()}{path}` returning the parsed JSON body — for
/// callers (`ps`, and the provider helpers below) that don't need
/// `stream_progress`'s newline-delimited-JSON streaming, just a single
/// request/response.
pub fn get_json<T: serde::de::DeserializeOwned>(path: &str) -> anyhow::Result<T> {
    get_json_at(&server(), path)
}

/// [`get_json`] from `origin`, so a caller can name the daemon that answered.
pub(crate) fn get_json_at<T: serde::de::DeserializeOwned>(
    origin: &str,
    path: &str,
) -> anyhow::Result<T> {
    let resp = client()?
        .get(format!("{origin}{path}"))
        .send()
        .with_context(|| format!("request {path}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        // The daemon's errors are `{"error": "<message>"}` (see AppError
        // in cmd::serve), and that message is written for a person — the
        // "did you mean" suggestions, say. An envelope and a status code
        // around it bury the part meant to be read.
        anyhow::bail!(
            "{}",
            api_error(&body).unwrap_or(format!("{path}: server returned {status}: {body}"))
        );
    }
    resp.json()
        .with_context(|| format!("parse response from {path}"))
}

/// The `error` message out of a failed response body: an `AppError`'s
/// `{"error": "…"}`, or the `{"error": {"message": "…"}}` of a backend it was
/// passed through from; `None` for a body that is neither (an empty 404 from
/// axum's router, say). Public for the clients that read a body themselves.
pub fn api_error(body: &str) -> Option<String> {
    let error = serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("error")?
        .clone();
    error
        .as_str()
        .or_else(|| error.get("message")?.as_str())
        .map(str::to_string)
        .filter(|e| !e.is_empty())
}

// ---------------------------------------------------------------------------
// Providers — clients of the daemon's own /llmman API
// ---------------------------------------------------------------------------

/// Wire shape of one entry in `GET /llmman/providers` — see
/// `ProviderSummary` in `cmd::serve` for the server side these field
/// names must match.
#[derive(Debug, Deserialize, serde::Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct ProviderSummary {
    pub id: String,
    pub name: String,
    /// Absent for a configured provider that names no variable.
    #[serde(default)]
    pub key_env: Option<String>,
    /// Whether the key is set *where the daemon runs*. What this process
    /// itself holds is [`ProviderSummary::key_here`].
    pub key_set: bool,
    /// Whether the daemon would actually spend that key for a request
    /// presenting none. Only it can tell: that depends on how it is
    /// bound, which this process's `LLMMAN_HOST` says nothing about.
    #[serde(default)]
    pub key_usable: bool,
    /// Whether a keyless request is forwarded (see
    /// `Provider::key_optional`); absent from an older daemon means no.
    #[serde(default)]
    pub key_optional: bool,
    /// What the daemon would spend, from `credential` in
    /// `GET /llmman/providers`; absent when it holds none, and from an
    /// older daemon.
    #[serde(default)]
    pub credential: Option<CredentialStatus>,
    pub models: usize,
}

/// Wire shape of `credential` in `GET /llmman/providers` — see
/// `crate::credentials::Status`. Never a secret.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct CredentialStatus {
    /// `env`, `config`, `api_key`, `oauth`, `token`, `command`, `file` or
    /// `cli_login`.
    pub kind: String,
    /// `ready`, `refresh` or `expired`.
    pub state: String,
    #[serde(default)]
    pub expires_at_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ProvidersResponse {
    providers: Vec<ProviderSummary>,
}

impl ProviderSummary {
    /// Whether *this* process holds the key — the other way one reaches
    /// a provider, sent per request (see `client_api_key` in cmd::serve).
    pub fn key_here(&self) -> bool {
        own_key(&self.id).is_some()
    }
}

/// Provider `id`'s key, from the variable this process itself ties to it
/// ([`crate::providers::own_key_env`]).
fn own_key(id: &str) -> Option<String> {
    let own = crate::providers::own_key_env(id).flatten();
    crate::providers::key_for(id, own.as_deref())
}

/// Every provider `--provider` accepts, as the running daemon sees them.
pub fn providers() -> anyhow::Result<Vec<ProviderSummary>> {
    Ok(get_json::<ProvidersResponse>("/llmman/providers")?.providers)
}

/// One service in `GET /llmman/web-search`; see `cmd::serve::websearch`.
#[derive(Debug, Deserialize)]
pub struct SearchService {
    pub id: String,
    pub name: String,
    /// Absent for a server of the user's own that has none set.
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub key_env: Option<String>,
    pub needs_key: bool,
    #[serde(default)]
    pub credential: Option<CredentialStatus>,
    /// Its place among the services asked, from 1.
    #[serde(default)]
    pub order: Option<usize>,
}

/// The web search services the daemon knows, set up or not.
pub fn search_services() -> anyhow::Result<Vec<SearchService>> {
    #[derive(Deserialize)]
    struct Services {
        services: Vec<SearchService>,
    }
    Ok(get_json::<Services>("/llmman/web-search")?.services)
}

/// Wire shape of `GET /llmman/providers/:id` — one provider, with the
/// models it serves. See `ProviderResponse` in `cmd::serve`.
#[derive(Debug, Deserialize)]
pub struct ProviderDetail {
    pub id: String,
    pub name: String,
    pub base_url: String,
    /// See [`ProviderSummary::key_env`].
    #[serde(default)]
    pub key_env: Option<String>,
    /// See [`ProviderSummary::key_set`].
    pub key_set: bool,
    /// See [`ProviderSummary::key_usable`].
    #[serde(default)]
    pub key_usable: bool,
    /// See [`ProviderSummary::key_optional`].
    #[serde(default)]
    pub key_optional: bool,
    pub models: Vec<ProviderModel>,
}

/// One model in a [`ProviderDetail`].
#[derive(Debug, Deserialize)]
pub struct ProviderModel {
    pub id: String,
    /// `None` where models.dev publishes no price, which is not free.
    #[serde(default)]
    pub cost: Option<ModelCost>,
    /// See `crate::providers::Model::thinking`; `None` from an older daemon too.
    #[serde(default)]
    pub thinking: Option<Vec<String>>,
    /// The window this model can hold (models.dev `limit.context`).
    /// `None` from an older daemon, and for a provider defined in
    /// `llmman.conf`, which has no catalog entry.
    #[serde(default)]
    pub context: Option<u64>,
    /// The most this model will emit in one reply (models.dev
    /// `limit.output`), `None` on the same terms as `context`.
    #[serde(default)]
    pub output: Option<u32>,
    /// Whether it answers chat; `None` from a daemon that predates the
    /// field, which a caller judges by the id (see [`Self::answers_chat`]).
    #[serde(default)]
    pub chat: Option<bool>,
    /// Whether it takes images in.
    #[serde(default)]
    pub vision: bool,
    /// models.dev's `tool_call`; `None` where it says nothing.
    #[serde(default)]
    pub tools: Option<bool>,
    /// models.dev's `release_date`; `None` where it has none, and from a
    /// daemon that predates the field.
    #[serde(default)]
    pub released: Option<String>,
    /// See `crate::providers::Model::created`.
    #[serde(default)]
    pub created: Option<u64>,
}

impl ProviderModel {
    /// Whether this model can be offered as a chat model. A daemon that
    /// does not say is read by the id: embedding, speech, transcription,
    /// image and video models, and rerankers, name themselves.
    pub fn answers_chat(&self) -> bool {
        self.chat
            .unwrap_or_else(|| crate::providers::Caps::of_id(&self.id).chat)
    }
}

/// US dollars per million tokens (see [`crate::providers::Cost`]).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct ModelCost {
    pub input: f64,
    pub output: f64,
    /// `None` where models.dev publishes none, or from an older daemon.
    #[serde(default)]
    pub cache_read: Option<f64>,
    #[serde(default)]
    pub cache_write: Option<f64>,
    #[serde(default)]
    pub reasoning: Option<f64>,
}

impl ProviderDetail {
    /// This provider's key as *this* process resolves it, to travel with
    /// each request (see `client_api_key` in cmd::serve). `None` need not
    /// be fatal — the daemon may hold it ([`ProviderDetail::key_set`]).
    ///
    /// The variable is the one this process itself ties to the provider
    /// ([`crate::providers::own_key_env`]), never the one the daemon names:
    /// a daemon on another machine, or a process squatting the port, could
    /// otherwise name any secret in this environment and be sent it. The
    /// `llmman.conf` entry is keyed by the provider id.
    pub fn api_key(&self) -> Option<String> {
        own_key(&self.id)
    }

    /// Just the ids, for a caller that only needs to name one (see
    /// `crate::providers::example_models`).
    pub fn model_ids(&self) -> Vec<&str> {
        self.models.iter().map(|m| m.id.as_str()).collect()
    }

    /// The catalog's thinking levels for `model`, if it lists any.
    pub fn thinking_levels(&self, model: &str) -> Option<Vec<String>> {
        self.models
            .iter()
            .find(|m| m.id == model)
            .and_then(|m| m.thinking.clone())
    }

    /// The catalog's window for `model` (models.dev `limit.context`).
    /// `None` from an older daemon, and for a provider defined in
    /// `llmman.conf`.
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.models
            .iter()
            .find(|m| m.id == model)
            .and_then(|m| m.context)
    }

    /// The catalog's output ceiling for `model` (models.dev
    /// `limit.output`), on the same terms as [`Self::context_window`].
    /// What the provider will actually accept as a max-output request,
    /// which is not derivable from the window: a 128k-context model may
    /// still refuse to be asked for more than 8k of reply.
    pub fn max_output(&self, model: &str) -> Option<u32> {
        self.models
            .iter()
            .find(|m| m.id == model)
            .and_then(|m| m.output)
    }

    /// Whether the catalog says `model` takes images.
    pub fn vision(&self, model: &str) -> bool {
        self.models.iter().any(|m| m.id == model && m.vision)
    }

    /// Where a key for this provider would go (see
    /// `crate::providers::key_hint`).
    pub fn key_hint(&self) -> String {
        crate::providers::key_hint(&self.id, self.key_env.as_deref())
    }

    /// Resolves the key this process would send, warning once if it is
    /// about to cross the network in cleartext — the daemon's own
    /// startup warning only covers the key *it* holds.
    pub fn client_key(&self) -> Option<String> {
        let key = self.api_key();
        if key.is_some() && self.base_url.starts_with("http://") {
            eprintln!(
                "[llmman] warning: the API key for {} goes to {} over plain http",
                self.name, self.base_url
            );
        }
        key
    }

    /// Warns when this provider does not list `model` — a warning, since
    /// models.dev is a snapshot and a provider can serve a model before it
    /// lists one. Silent for a provider whose own `/models` said nothing:
    /// there is no list to be absent from.
    pub fn warn_unlisted(&self, model: &str) {
        if self.models.is_empty() {
            return;
        }
        if !self.models.iter().any(|m| m.id == model) {
            eprintln!(
                "[llmman] warning: {} does not list model {model:?}\n{}",
                self.name,
                crate::providers::example_models(&self.name, &self.model_ids())
            );
        }
    }

    /// Whether the *daemon's* own key gets spent for a request that
    /// presents none — its own answer (see `resolve_remote_target` in
    /// cmd::serve), not a guess from this process's `LLMMAN_HOST`, which
    /// describes the host it dials rather than how that daemon is bound.
    pub fn daemon_key_usable(&self) -> bool {
        self.key_usable
    }
}

/// One stored model in [`LaunchModels`]; see `LocalModelResponse` in
/// `cmd::serve::ollama`.
#[derive(Debug, Deserialize)]
pub struct LocalModel {
    pub name: String,
    pub chat: bool,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub tools: bool,
    /// The window a load would serve, else the trained one.
    #[serde(default)]
    pub context: Option<u64>,
    /// The chat template's thinking choices; `None` without a template.
    #[serde(default)]
    pub thinking: Option<Vec<String>>,
    /// Whether it is loaded now.
    #[serde(default)]
    pub loaded: bool,
    /// When it was pulled, in seconds since the epoch.
    #[serde(default)]
    pub pulled: Option<u64>,
}

/// Wire shape of `GET /llmman/models`: every stored model and every
/// provider with its models, in one answer.
#[derive(Debug, Deserialize)]
pub struct LaunchModels {
    pub local: Vec<LocalModel>,
    pub providers: Vec<ProviderDetail>,
}

/// Every model the daemon can serve, in one request that loads nothing.
/// `Ok(None)` when the daemon predates the route, which only a restart fixes.
pub fn launch_models() -> anyhow::Result<Option<LaunchModels>> {
    let resp = client()?
        .get(format!("{}/llmman/models", server()))
        .send()
        .context("request /llmman/models")?;
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    anyhow::ensure!(
        resp.status().is_success(),
        "/llmman/models: server returned {}: {}",
        resp.status(),
        api_error(&resp.text().unwrap_or_default()).unwrap_or_default()
    );
    Ok(Some(resp.json().context("parse /llmman/models")?))
}

/// Names the server at `LLMMAN_HOST` for an error about what it cannot do, and how to stop it.
pub fn describe_server_to_stop() -> String {
    let identity = daemon_identity().ok();
    let killable = identity
        .as_ref()
        .and_then(|i| Some((i.pid.filter(|&pid| pid > 1)?, i.exe.as_deref()?)))
        .filter(|&(pid, exe)| host_is_local() && pid_runs_exe(pid, Path::new(exe)))
        .map(|(pid, _)| pid);
    describe_server_to_stop_from(identity.as_ref(), &server(), killable)
}

/// `killable` is a pid verified as running the daemon's exe on this machine.
fn describe_server_to_stop_from(
    identity: Option<&DaemonIdentity>,
    server: &str,
    killable: Option<u32>,
) -> String {
    let what = match identity.filter(|i| i.exe().is_some()) {
        Some(i) => format!(
            "the llmman serve {} at {server}",
            i.version().unwrap_or("of unknown version")
        ),
        None => format!("the server at {server}"),
    };
    let stop = match killable {
        Some(pid) => format!("Stop it (`kill {pid}`) and launch again"),
        None => "Stop it, or point LLMMAN_HOST at a current llmman serve, and launch again".into(),
    };
    format!("{what} has no model list. {stop}.")
}

/// The executable `pid` runs, where the platform can say; a container's pid names another process.
#[cfg(target_os = "linux")]
fn process_exe(pid: u32) -> Option<PathBuf> {
    std::fs::read_link(format!("/proc/{pid}/exe")).ok()
}

#[cfg(target_os = "macos")]
fn process_exe(pid: u32) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: proc_pidpath writes at most `buf.len()` bytes into `buf`.
    let len = unsafe {
        libc::proc_pidpath(
            i32::try_from(pid).ok()?,
            buf.as_mut_ptr().cast(),
            buf.len() as u32,
        )
    };
    buf.truncate(usize::try_from(len).ok().filter(|&len| len > 0)?);
    Some(std::ffi::OsString::from_vec(buf).into())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn process_exe(_: u32) -> Option<PathBuf> {
    None
}

/// Whether `pid` is a process here running `exe`; false where the platform cannot say.
pub(crate) fn pid_runs_exe(pid: u32, exe: &Path) -> bool {
    let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    process_exe(pid).is_some_and(|running| canonical(&running) == canonical(exe))
}

/// Registers `keys` (provider id to key) with the daemon for one agent
/// session and returns the token the agent sends in their place (see
/// `cmd::serve::sessions`). Only over [`connects_securely`], which every
/// caller has already checked.
pub fn open_session(keys: &std::collections::BTreeMap<String, String>) -> anyhow::Result<String> {
    #[derive(Deserialize)]
    struct Opened {
        token: String,
    }
    // No redirects: a 307/308 would replay the keys to wherever it points.
    let resp = client_builder()?
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .context("build http client")?
        .post(format!("{}/llmman/sessions", server()))
        .json(&serde_json::json!({ "keys": keys }))
        .send()
        .context("request /llmman/sessions")?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().unwrap_or_default();
        anyhow::bail!(
            "{}",
            api_error(&body).unwrap_or(format!(
                "/llmman/sessions: server returned {status}; an older llmman serve has no \
                 sessions, so stop it and launch again"
            ))
        );
    }
    Ok(resp
        .json::<Opened>()
        .context("parse /llmman/sessions")?
        .token)
}

/// Closes a session [`open_session`] opened, best effort: the daemon
/// forgets an idle one anyway.
pub fn close_session(token: &str) {
    if let Ok(client) = client() {
        let _ = client
            .delete(format!("{}/llmman/sessions", server()))
            .bearer_auth(token)
            .timeout(Duration::from_secs(2))
            .send();
    }
}

/// Looks one provider up in the daemon's catalog. An unknown id comes
/// back as the daemon's own error, near-matches included (see
/// `crate::providers::unknown_provider_error`).
///
/// `model` is the one the caller is about to use, if any: a daemon whose
/// catalog lacks it re-fetches before answering. Older daemons ignore it.
pub fn provider(id: &str, model: Option<&str>) -> anyhow::Result<ProviderDetail> {
    get_json(&provider_path(id, model))
}

/// The route for [`provider`], `model` as one encoded query value.
fn provider_path(id: &str, model: Option<&str>) -> String {
    let query = model
        .map(|m| format!("?model={}", encode_path_segment(m)))
        .unwrap_or_default();
    format!("/llmman/providers/{}{query}", encode_path_segment(id))
}

/// Percent-encodes everything outside the unreserved set, so a typo'd id
/// stays one path segment: `a/b` would otherwise miss the daemon's
/// single-segment route (an empty 404 from axum's router instead of
/// llmman's "unknown provider"), and `../` would address another. Also
/// right for a query value, where `&` and `#` would end it.
fn encode_path_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char)
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_proxy_gains_the_missing_hosts_and_keeps_the_rest() {
        let all = "127.0.0.1,127.0.0.0/8,localhost,::1,::ffff:127.0.0.1";
        let after_a = "a.test,127.0.0.1,127.0.0.0/8,localhost,::1,::ffff:127.0.0.1";
        let after_b = "b.test,127.0.0.1,127.0.0.0/8,localhost,::1,::ffff:127.0.0.1";
        let merged = "LOCALHOST, a.test,127.0.0.1,127.0.0.0/8,::1,::ffff:127.0.0.1";
        for (upper, lower, want_upper, want_lower) in [
            (None, None, all, all),
            (Some(""), Some(" "), all, all),
            (Some("a.test"), None, after_a, after_a),
            (None, Some("b.test"), after_b, after_b),
            (Some("a.test,"), Some("b.test"), after_a, after_b),
            (Some("LOCALHOST, a.test"), None, merged, merged),
            (Some(all), Some("*"), all, "*"),
        ] {
            assert_eq!(
                no_proxy_env(&LOOPBACK_NO_PROXY, upper, lower),
                [
                    ("NO_PROXY", want_upper.to_string()),
                    ("no_proxy", want_lower.to_string())
                ],
                "{upper:?} {lower:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn an_exited_startup_child_reuses_a_competing_listener() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "exit 1"]);
        detach(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        assert!(!child.wait().unwrap().success());

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let probed = std::cell::Cell::new(false);
        assert!(check_child_startup(&mut child, None, || {
            probed.set(true);
            std::net::TcpStream::connect(addr).is_ok()
        })
        .unwrap());
        assert!(probed.get(), "an exited child must recheck the listener");

        let mut attempts = 0;
        assert!(check_child_startup(&mut child, None, || {
            attempts += 1;
            attempts > 1 && std::net::TcpStream::connect(addr).is_ok()
        })
        .unwrap());
        assert!(
            attempts > 1,
            "wait for a competing listener to become ready"
        );

        drop(listener);
        let started = std::time::Instant::now();
        let err = check_child_startup(&mut child, None, || false).unwrap_err();
        assert!(err.to_string().contains("exited during startup"));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// Answers one request with a 200 `pong`; returns the address.
    fn one_shot_server() -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\npong",
                );
            }
        });
        addr
    }

    #[test]
    fn a_daemon_client_trusts_the_usual_roots_and_reaches_a_cleartext_daemon() {
        let addr = one_shot_server();
        let client = client_builder().unwrap().build().unwrap();
        let body = client
            .get(format!("http://{addr}/api/version"))
            .send()
            .unwrap()
            .text()
            .unwrap();
        assert_eq!(body, "pong");
    }

    #[test]
    fn a_pull_carrying_a_token_does_not_follow_a_redirect_to_another_origin() {
        use std::io::{Read, Write};
        let elsewhere = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        elsewhere.set_nonblocking(true).unwrap();
        let target = format!("http://{}/", elsewhere.local_addr().unwrap());
        let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/api/pull", proxy.local_addr().unwrap());
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = proxy.accept() {
                let _ = stream.read(&mut [0u8; 1024]);
                let _ = write!(
                    stream,
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
            }
        });
        let status = progress_client(true)
            .unwrap()
            .post(&url)
            .json(&serde_json::json!({"model": "m", "hf_token": "hf_x"}))
            .send()
            .unwrap()
            .status();
        assert_eq!(status, 307, "stopped at the redirect");
        assert!(
            elsewhere.accept().is_err(),
            "nothing reached the other origin"
        );
    }

    #[test]
    fn the_spawned_daemon_is_looked_at_soon_and_then_less_and_less_often() {
        let ms: Vec<u128> = (0..10)
            .map(|n| startup_poll_interval(n).as_millis())
            .collect();
        assert_eq!(ms, [5, 10, 20, 40, 80, 160, 320, 500, 500, 500]);
        assert_eq!(startup_poll_interval(u32::MAX).as_millis(), 500);
    }

    #[test]
    fn no_autostart_turns_a_missing_server_into_an_error_naming_the_address() {
        assert!(require_server(true, "http://127.0.0.1:1").is_ok());
        let err = require_server(false, "http://127.0.0.1:1")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("http://127.0.0.1:1") && err.contains(NO_AUTOSTART_VAR),
            "{err}"
        );
    }

    const NAME: &str = "serve-127.0.0.1-0";

    fn acquire(dir: &Path, holder_wait: Duration) -> anyhow::Result<PortLock> {
        PortLock::acquire_in(dir.to_path_buf(), NAME.into(), holder_wait)
    }

    #[test]
    fn a_record_is_named_by_the_address_and_the_port() {
        assert_eq!(
            record_port("serve-127.0.0.1-0-53097.port", NAME),
            Some(53097)
        );
        assert_eq!(record_port("serve-127.0.0.1-0-0.port", NAME), None);
        assert_eq!(record_port("serve-127.0.0.1-0-x.port", NAME), None);
        assert_eq!(record_port("serve-127.0.0.1-0.lock", NAME), None);
        assert_eq!(record_port("serve-127.0.0.10-0-53097.port", NAME), None);
    }

    #[test]
    fn clients_use_a_record_only_while_its_daemon_holds_it() {
        let dir = tempfile::tempdir().unwrap();
        // A new daemon holds the lock; the record of one that crashed is still there.
        let stale = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&stale, "").unwrap();
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();
        assert_eq!(held_port(dir.path(), NAME), None);

        let record = lock.publish(53098).unwrap();
        assert_eq!(held_port(dir.path(), NAME), Some(53098));
        assert!(!stale.exists());

        drop(record);
        assert_eq!(held_port(dir.path(), NAME), None);
        assert!(!dir.path().join(format!("{NAME}-53098.port")).exists());
    }

    #[test]
    fn a_second_daemon_is_refused_once_the_first_publishes() {
        let dir = tempfile::tempdir().unwrap();
        let first = acquire(dir.path(), Duration::ZERO).unwrap();
        let started = std::time::Instant::now();
        let publisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            let record = first.publish(53097).unwrap();
            (first, record)
        });
        let err = acquire(dir.path(), Duration::from_secs(30))
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("another llmman serve"), "{err}");
        // Clients can reach this holder, so its lock must not be removed.
        assert!(!err.contains("remove"), "{err}");
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(100) && waited < Duration::from_secs(30),
            "{waited:?}"
        );
        let _first = publisher.join().unwrap();
    }

    #[test]
    fn a_second_daemon_takes_the_lock_once_the_first_exits_without_publishing() {
        let dir = tempfile::tempdir().unwrap();
        let first = acquire(dir.path(), Duration::ZERO).unwrap();
        let err = acquire(dir.path(), Duration::ZERO)
            .err()
            .unwrap()
            .to_string();
        let remove = format!("remove {}", lock_path(dir.path(), NAME).display());
        assert!(err.contains(&remove), "{err}");
        let exit = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            drop(first);
        });
        // The wait also covers a child another test forked, which holds a
        // copy of the descriptor, and so the lock, until it execs.
        acquire(dir.path(), Duration::from_secs(30)).unwrap();
        exit.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn the_lock_and_record_are_for_their_owner_alone() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        // A lock left readable by others, as one is never removed.
        let lock_path = dir.path().join(format!("{NAME}.lock"));
        std::fs::write(&lock_path, "").unwrap();
        std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();
        let _record = lock.publish(53097).unwrap();
        for name in [format!("{NAME}.lock"), format!("{NAME}-53097.port")] {
            let mode = std::fs::metadata(dir.path().join(&name))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "{name}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn clients_ignore_a_record_others_can_open() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        // Another user locks, through a read-only descriptor, a record an
        // earlier version left readable by everyone.
        let path = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let holder = std::fs::File::open(&path).unwrap();
        holder.lock().unwrap();
        assert_eq!(held_port(dir.path(), NAME), None);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(held_port(dir.path(), NAME), Some(53097));
    }

    #[cfg(unix)]
    #[test]
    fn a_daemon_refused_by_an_earlier_version_names_its_record() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        // An earlier version's daemon holds the port lock and its record,
        // which everyone can read.
        let earlier = acquire(dir.path(), Duration::ZERO).unwrap();
        let path = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let record = std::fs::File::open(&path).unwrap();
        record.lock().unwrap();
        let err = acquire(dir.path(), Duration::ZERO)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains(&path.display().to_string()), "{err}");
        let remove = format!("remove {}", lock_path(dir.path(), NAME).display());
        assert!(err.contains(&remove), "{err}");
        assert_eq!(legacy_port_record(dir.path(), NAME), Some(path));

        // Someone else still holds the record, but with no daemon holding
        // the port lock, clients start one.
        drop(earlier);
        assert_eq!(legacy_port_record(dir.path(), NAME), None);
    }

    /// Simulates a concurrently forked child that inherited an O_CLOEXEC copy
    /// of the lock descriptor and has not yet called exec. Dropping `PortLock`
    /// or `PortRecord` must still release the flock immediately rather than
    /// waiting for the inherited descriptor to close.
    #[cfg(unix)]
    #[test]
    fn dropping_port_lock_and_record_releases_flock_despite_inherited_descriptor() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();
        let path = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let legacy_holder = std::fs::File::open(&path).unwrap();
        legacy_holder.lock().unwrap();

        // Duplicate the open file description just like fork() before exec().
        let _inherited_lock_fd = lock.lock.try_clone().unwrap();
        assert_eq!(legacy_port_record(dir.path(), NAME), Some(path));

        drop(lock);
        assert_eq!(
            legacy_port_record(dir.path(), NAME),
            None,
            "dropping PortLock must unlock the shared open file description immediately"
        );
        drop(legacy_holder);

        // Same invariant for PortRecord: use a fresh directory so this
        // zero-wait acquire does not share a `.lock` file with the preceding
        // `legacy_port_record` probe, and verify dropping `PortRecord` unlocks
        // the open file description even if a duplicate descriptor is open.
        let record_dir = tempfile::tempdir().unwrap();
        let lock = acquire(record_dir.path(), Duration::ZERO).unwrap();
        let record = lock.publish(53098).unwrap();
        let record_path = record_dir.path().join(format!("{NAME}-53098.port"));
        let probe = std::fs::File::open(&record_path).unwrap();
        let _inherited_record_fd = record.lock.try_clone().unwrap();
        assert!(matches!(
            probe.try_lock_shared(),
            Err(std::fs::TryLockError::WouldBlock)
        ));

        drop(record);
        assert!(
            probe.try_lock_shared().is_ok(),
            "dropping PortRecord must unlock the shared open file description immediately"
        );
        let _ = probe.unlock();
    }

    #[cfg(unix)]
    #[test]
    fn publishing_replaces_the_inode_of_a_legacy_port_record() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let legacy = std::fs::File::open(&path).unwrap();
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();

        let _record = lock.publish(53097).unwrap();
        assert_ne!(
            legacy.metadata().unwrap().ino(),
            path.metadata().unwrap().ino()
        );
        assert!(!owner_only(&legacy));
        assert_eq!(held_port(dir.path(), NAME), Some(53097));
    }

    #[test]
    fn a_client_checking_a_record_does_not_stop_its_daemon_publishing_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("{NAME}-53097.port"));
        std::fs::write(&path, "").unwrap();
        let probe = std::fs::File::open(&path).unwrap();
        probe.try_lock_shared().unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            drop(probe);
        });
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();
        let _record = lock.publish(53097).unwrap();
        release.join().unwrap();
        assert_eq!(held_port(dir.path(), NAME), Some(53097));
    }

    #[test]
    fn a_record_that_cannot_be_created_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let lock = acquire(dir.path(), Duration::ZERO).unwrap();
        std::fs::create_dir(dir.path().join(format!("{NAME}-53097.port"))).unwrap();
        let err = format!("{:#}", lock.publish(53097).err().unwrap());
        assert!(err.contains(&format!("{NAME}-53097.port")), "{err}");
    }

    #[test]
    fn daemon_identity_requires_llmman_fields() {
        let mut identity: DaemonIdentity =
            serde_json::from_str(r#"{"version":"0.1.0","exe":"/bin/llmman","pid":42}"#).unwrap();
        assert!(identity.is_llmman());
        identity.pid = Some(1);
        assert!(identity.is_llmman());
        identity.pid = Some(0);
        assert!(!identity.is_llmman());
        identity.pid = None;
        assert!(!identity.is_llmman());
        identity.pid = Some(42);
        identity.version = None;
        assert!(!identity.is_llmman());
        identity.version = Some("0.1.0".into());
        identity.exe = None;
        assert!(!identity.is_llmman());
    }

    fn show_response(body: serde_json::Value) -> ShowResponse {
        serde_json::from_value(body).expect("a ShowResponse")
    }

    #[test]
    fn context_length_is_read_under_the_declared_architecture() {
        let info = show_response(serde_json::json!({
            "model_info": {
                "general.architecture": "qwen35",
                "qwen35.context_length": 32768,
                "llama.context_length": 4096,
            }
        }));
        assert_eq!(info.context_length(), Some(32768));
    }

    #[test]
    fn context_length_is_none_without_a_usable_header() {
        assert_eq!(show_response(serde_json::json!({})).context_length(), None);
        for model_info in [
            // What a daemon older than #512 sends.
            serde_json::json!({ "digest": "sha256:a", "size": 1 }),
            serde_json::json!(null),
            serde_json::json!({}),
            serde_json::json!({ "llama.context_length": 4096 }),
            serde_json::json!({
                "general.architecture": "llama",
                "llama.context_length": "4096",
            }),
            serde_json::json!({
                "general.architecture": "llama",
                "llama.context_length": 0,
            }),
        ] {
            let info = show_response(serde_json::json!({ "model_info": model_info.clone() }));
            assert_eq!(info.context_length(), None, "{model_info}");
        }
    }

    /// The two locality questions differ on exactly one host, and it is
    /// the one that matters: a wildcard bind is reached over loopback
    /// from here, *and* by anyone who can route to this machine.
    /// Collapsing them either leaks the daemon's credentials to the
    /// network or refuses `--provider` on a perfectly local hop.
    #[test]
    fn wildcard_binds_are_locally_reachable_but_not_only_locally() {
        // The host-taking forms the two public predicates delegate to,
        // since those read a PARSED_HOST fixed once per process.
        for host in ["127.0.0.1", "::1", "localhost", "LOCALHOST"] {
            assert!(host_connects_over_loopback(host), "{host}");
            assert!(host_reachable_only_locally(host), "{host}");
        }
        // The one host the two disagree on, and the reason there are two:
        // we reach it over loopback, but so does the rest of the network.
        for wildcard in ["0.0.0.0", "::", "0:0:0:0:0:0:0:0"] {
            assert!(host_connects_over_loopback(wildcard), "{wildcard}");
            assert!(!host_reachable_only_locally(wildcard), "{wildcard}");
        }
        for remote in ["192.168.1.50", "10.0.0.1", "example.com"] {
            assert!(!host_connects_over_loopback(remote), "{remote}");
            assert!(!host_reachable_only_locally(remote), "{remote}");
        }
    }

    /// A typo'd id has to stay one segment, or the daemon's "unknown
    /// provider" answer never gets printed.
    /// The model stays one query value, whatever `/`, `&` or `#` it holds.
    #[test]
    fn provider_path_carries_the_model_as_one_query_value() {
        assert_eq!(
            provider_path("anthropic", None),
            "/llmman/providers/anthropic"
        );
        assert_eq!(
            provider_path("anthropic", Some("claude-sonnet-5-5")),
            "/llmman/providers/anthropic?model=claude-sonnet-5-5"
        );
        assert_eq!(
            provider_path("openrouter", Some("anthropic/claude-sonnet-5.5&x=1#f")),
            "/llmman/providers/openrouter?model=anthropic%2Fclaude-sonnet-5.5%26x%3D1%23f"
        );
    }

    #[test]
    fn encode_path_segment_keeps_a_typo_inside_one_segment() {
        assert_eq!(encode_path_segment("openrouter"), "openrouter");
        assert_eq!(
            encode_path_segment("together-ai_1.0~x"),
            "together-ai_1.0~x"
        );
        assert_eq!(encode_path_segment("a/b"), "a%2Fb");
        assert_eq!(encode_path_segment("../api/tags"), "..%2Fapi%2Ftags");
        assert_eq!(encode_path_segment("open ai"), "open%20ai");
        assert_eq!(encode_path_segment("a?b#c"), "a%3Fb%23c");
        // Non-ASCII goes out as its UTF-8 bytes, percent-encoded.
        assert_eq!(encode_path_segment("é"), "%C3%A9");
    }

    /// Whether the daemon spends its own key is the daemon's answer, not
    /// a guess from this process's `LLMMAN_HOST`: a daemon bound to
    /// `0.0.0.0` withholds it while the client dialing loopback would
    /// conclude the opposite, and only find out at the first request.
    #[test]
    fn daemon_key_usable_is_the_daemons_own_answer() {
        let body = |extra: &str| {
            serde_json::from_str::<ProviderDetail>(&format!(
                r#"{{"id":"openai","name":"OpenAI","base_url":"https://api.openai.com/v1",
                     "key_env":"LLMMAN_TEST_PROVIDER_KEY_UNSET","models":[]{extra}}}"#
            ))
            .expect("parses")
        };
        assert!(body(r#","key_set":true,"key_usable":true"#).daemon_key_usable());
        // Has the key, would withhold it — a wildcard-bound daemon.
        assert!(!body(r#","key_set":true,"key_usable":false"#).daemon_key_usable());
        // Says nothing at all: assume the conservative answer.
        assert!(!body(r#","key_set":true"#).daemon_key_usable());
    }

    /// The daemon's messages are written to be read; the JSON envelope
    /// around them is not.
    #[test]
    fn api_error_unwraps_the_daemons_own_message() {
        assert_eq!(
            api_error(r#"{"error":"unknown provider \"togethr\""}"#).as_deref(),
            Some("unknown provider \"togethr\"")
        );
        // Not an AppError body: nothing to unwrap, and the caller falls
        // back to reporting the status and the raw body.
        assert_eq!(api_error(""), None);
        assert_eq!(api_error("Not Found"), None);
        assert_eq!(api_error(r#"{"error":""}"#), None);
        // A backend's own envelope, passed through.
        assert_eq!(
            api_error(r#"{"error":{"code":501,"message":"not a decision model"}}"#).as_deref(),
            Some("not a decision model")
        );
        assert_eq!(api_error(r#"{"detail":"nope"}"#), None);
    }

    #[test]
    fn a_load_the_daemon_fails_is_an_error_with_its_reason_and_a_refusal_is_not() {
        let daemon = crate::testserver::server();
        daemon.fake.on(
            "/api/generate",
            vec![
                (500, serde_json::json!({ "error": "unknown projector 'p'" })),
                (503, serde_json::json!({ "error": "server busy" })),
                (200, serde_json::json!({ "done": true })),
            ],
        );
        let load = || load_at(&daemon.origin, "m");
        let err = load().unwrap_err().to_string();
        assert_eq!(err, "m does not load: unknown projector 'p'");
        assert!(!load().unwrap());
        assert!(load().unwrap());
    }

    /// Unset/blank `LLMMAN_HOST` — the common case — resolves to the
    /// documented default.
    #[test]
    fn parse_host_defaults_when_unset_or_blank() {
        assert_eq!(
            parse_host(None),
            ("http".to_string(), "127.0.0.1".to_string(), 17434)
        );
        assert_eq!(
            parse_host(Some("  ")),
            ("http".to_string(), "127.0.0.1".to_string(), 17434)
        );
    }

    #[test]
    fn parse_host_accepts_a_bare_host() {
        assert_eq!(
            parse_host(Some("0.0.0.0")),
            ("http".to_string(), "0.0.0.0".to_string(), 17434)
        );
    }

    #[test]
    fn parse_host_accepts_a_bare_host_and_port() {
        assert_eq!(
            parse_host(Some("0.0.0.0:8080")),
            ("http".to_string(), "0.0.0.0".to_string(), 8080)
        );
    }

    #[test]
    fn parse_host_accepts_an_explicit_scheme() {
        assert_eq!(
            parse_host(Some("https://example.com:9999")),
            ("https".to_string(), "example.com".to_string(), 9999)
        );
    }

    /// An explicit `http://`/`https://` scheme with no port shifts the
    /// *default* port to 80/443.
    #[test]
    fn parse_host_shifts_default_port_for_http_and_https_schemes() {
        assert_eq!(
            parse_host(Some("http://example.com")),
            ("http".to_string(), "example.com".to_string(), 80)
        );
        assert_eq!(
            parse_host(Some("https://example.com")),
            ("https".to_string(), "example.com".to_string(), 443)
        );
    }

    /// A non-http(s) scheme (or none at all) keeps llmman's own default
    /// port rather than shifting to 80.
    #[test]
    fn parse_host_keeps_default_port_for_other_schemes() {
        assert_eq!(
            parse_host(Some("grpc://example.com")),
            ("grpc".to_string(), "example.com".to_string(), 17434)
        );
    }

    #[test]
    fn parse_host_accepts_a_bracketed_ipv6_literal_with_port() {
        assert_eq!(
            parse_host(Some("[::1]:8080")),
            ("http".to_string(), "::1".to_string(), 8080)
        );
    }

    #[test]
    fn parse_host_accepts_a_bare_ipv6_literal_with_no_port() {
        assert_eq!(
            parse_host(Some("::1")),
            ("http".to_string(), "::1".to_string(), 17434)
        );
    }

    /// An out-of-range/unparseable port falls back to the default port,
    /// keeping whatever host was given.
    #[test]
    fn parse_host_falls_back_to_default_port_when_unparseable() {
        assert_eq!(
            parse_host(Some("example.com:not-a-port")),
            ("http".to_string(), "example.com".to_string(), 17434)
        );
        assert_eq!(
            parse_host(Some("example.com:99999")),
            ("http".to_string(), "example.com".to_string(), 17434)
        );
    }

    #[test]
    fn parse_host_trims_whitespace_and_surrounding_quotes() {
        assert_eq!(
            parse_host(Some("  \"0.0.0.0:8080\"  ")),
            ("http".to_string(), "0.0.0.0".to_string(), 8080)
        );
    }

    #[test]
    fn parse_host_drops_a_trailing_path() {
        assert_eq!(
            parse_host(Some("example.com:8080/some/path")),
            ("http".to_string(), "example.com".to_string(), 8080)
        );
    }

    #[test]
    fn peer_url_spells_a_peer_the_way_llmman_host_is_spelled() {
        assert_eq!(peer_url("asahi"), "http://asahi:17434");
        assert_eq!(peer_url("spark:8080"), "http://spark:8080");
        assert_eq!(peer_url("https://x.example/"), "https://x.example:443");
        assert_eq!(peer_url("[fe80::1]"), "http://[fe80::1]:17434");
    }

    #[test]
    fn format_host_port_brackets_ipv6_literals() {
        assert_eq!(format_host_port("::1", 17434), "[::1]:17434");
        assert_eq!(format_host_port("127.0.0.1", 17434), "127.0.0.1:17434");
        assert_eq!(format_host_port("example.com", 17434), "example.com:17434");
    }

    #[test]
    fn connectable_host_rewrites_wildcard_hosts_to_loopback() {
        assert_eq!(connectable_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(connectable_host("::"), "::1");
        assert_eq!(connectable_host("0:0:0:0:0:0:0:0"), "::1"); // expanded IPv6 form
        assert_eq!(connectable_host("example.com"), "example.com");
    }

    #[test]
    fn is_local_host_only_accepts_loopback_and_wildcard_hosts() {
        for host in [
            "127.0.0.1",
            "::1",
            "0:0:0:0:0:0:0:1", // expanded IPv6 loopback
            "localhost",
            "0.0.0.0",
            "::",
        ] {
            assert!(is_local_host(host), "{host} should be local");
        }
        assert!(!is_local_host("example.com"));
        assert!(!is_local_host("192.168.1.5"));
    }

    #[test]
    fn log_tail_none_path_is_empty() {
        assert_eq!(log_tail(None), "");
    }

    /// The daemon's marker text rides along when there is one (a release
    /// download's byte counts, an mlx-lm install step); a bare marker
    /// still says what is happening and that it is a first-run one-off.
    #[test]
    fn fetch_message_carries_the_daemon_status_when_present() {
        let bare = fetch_message("");
        assert!(bare.contains("first run"), "got: {bare}");
        assert!(bare.contains("backends"), "got: {bare}");
        assert!(!bare.ends_with(':'), "got: {bare}");
        assert_eq!(fetch_message("  \n"), bare);
        let with = fetch_message("downloading llama.tar.gz: 12 MB / 40 MB (30%)\n");
        assert!(with.starts_with(&bare), "got: {with}");
        assert!(
            with.ends_with(": downloading llama.tar.gz: 12 MB / 40 MB (30%)"),
            "got: {with}"
        );
    }

    /// The relay shows each byte once, creates its own file (clearing
    /// only stale ones of a killed client), and removes it when dropped.
    #[test]
    fn pull_relay_shows_what_the_file_gains() {
        let dir = std::env::temp_dir().join(format!("llmman-pull-relay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = dir.join(format!("{PULL_PROGRESS_PREFIX}1"));
        let other = dir.join(format!("{PULL_PROGRESS_PREFIX}2"));
        for p in [&old, &other] {
            std::fs::write(p, b"x").unwrap();
        }
        crate::fsutil::backdate_mtime_by(&old, PULL_PROGRESS_STALE * 2);

        let mut relay = PullRelay::at(&dir, 80).unwrap();
        assert!(!old.exists(), "a dead client's file is swept");
        assert!(other.exists(), "a recent one may be live");
        assert_eq!(relay.cols, 80);

        let mut shown = Vec::new();
        relay.drain_to(&mut shown);
        assert!(shown.is_empty());
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&relay.path)
            .unwrap();
        std::io::Write::write_all(&mut file, b"one\r\n").unwrap();
        relay.drain_to(&mut shown);
        relay.drain_to(&mut shown);
        std::io::Write::write_all(&mut file, b"two\r\n").unwrap();
        relay.drain_to(&mut shown);
        assert_eq!(shown, b"one\r\ntwo\r\n");

        let path = relay.path.clone();
        drop(relay);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pull shows its own output only once it has outlasted
    /// PULL_RELAY_DELAY, stops when the status moves on, and without a
    /// relay (a pipe, not a terminal) never does.
    #[test]
    fn fetch_notice_relays_only_a_lasting_pull() {
        // Never created: nothing is drained from it here.
        let relay = PullRelay {
            path: std::env::temp_dir().join("llmman-no-such-pull-progress"),
            cols: 80,
            offset: 0,
        };
        let pull = crate::container::PULL_STATUS;
        let mut notice = FetchNotice::new(Some(relay));

        notice.update(pull);
        assert!(!notice.relaying, "a fresh pull keeps the spinner");
        notice.pulling_since = Some(std::time::Instant::now() - PULL_RELAY_DELAY);
        notice.update(pull);
        assert!(notice.relaying);
        notice.update("downloading llama.tar.gz: 12 MB / 40 MB (30%)");
        assert!(!notice.relaying);
        assert!(notice.pulling_since.is_none());

        let mut bare = FetchNotice::new(None);
        bare.update(pull);
        bare.pulling_since = Some(std::time::Instant::now() - PULL_RELAY_DELAY);
        bare.update(pull);
        assert!(!bare.relaying);
    }

    #[test]
    fn log_tail_missing_file_points_at_path() {
        let path =
            std::env::temp_dir().join(format!("llmman-log-tail-missing-{}", std::process::id()));
        // A crashed prior run could have left the file behind; make sure
        // the missing-file branch is actually the one under test.
        let _ = std::fs::remove_file(&path);
        let tail = log_tail(Some(&path));
        assert!(tail.contains("see "), "got: {tail}");
        assert!(tail.contains(&path.display().to_string()), "got: {tail}");
    }

    #[test]
    fn log_tail_returns_last_five_nonempty_lines() {
        let path = std::env::temp_dir().join(format!("llmman-log-tail-{}", std::process::id()));
        std::fs::write(&path, "one\ntwo\n\nthree\nfour\nfive\nsix\n").unwrap();
        let tail = log_tail(Some(&path));
        std::fs::remove_file(&path).unwrap();
        assert!(tail.contains("last lines of"), "got: {tail}");
        // Only the part after the header line is the log excerpt; the
        // header contains the temp path, which may itself contain "one".
        let excerpt = tail.split_once('\n').map(|(_, rest)| rest).unwrap_or("");
        assert_eq!(excerpt, "two\nthree\nfour\nfive\nsix", "got: {tail}");
    }

    #[test]
    fn the_serve_log_falls_back_to_the_temp_dir_without_a_store() {
        let temp = std::path::PathBuf::from("/tmp/t");
        let store = std::path::Path::new("/data/llmman/store");
        assert_eq!(
            serve_log_path(Some(store), temp.clone()),
            (std::path::PathBuf::from("/data/llmman/serve.log"), false)
        );
        let (fallback, in_temp) = serve_log_path(None, temp.clone());
        assert!(in_temp);
        assert_eq!(fallback.parent(), Some(temp.as_path()));
        assert!(fallback
            .to_string_lossy()
            .contains(&std::process::id().to_string()));
    }

    #[test]
    fn a_temp_dir_serve_log_is_never_truncated_or_followed() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("llmman-serve.log");
        assert!(open_serve_log(&log, true).is_some());
        std::fs::write(&log, "kept").unwrap();
        assert!(open_serve_log(&log, true).is_none());
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "kept");
        #[cfg(unix)]
        {
            let link = dir.path().join("link.log");
            std::os::unix::fs::symlink(&log, &link).unwrap();
            assert!(open_serve_log(&link, true).is_none());
            assert_eq!(std::fs::read_to_string(&log).unwrap(), "kept");
        }
        assert!(open_serve_log(&log, false).is_some());
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "");
    }

    #[cfg(unix)]
    #[test]
    fn a_daemon_that_exits_during_startup_has_its_own_message_in_the_error() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("startup.log");
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "echo 'Error: could not determine local data directory: set HOME' >&2; exit 1",
        ]);
        cmd.stderr(std::fs::File::create(&log).unwrap());
        let mut child = cmd.spawn().unwrap();
        child.wait().unwrap();
        let err = check_child_startup(&mut child, Some(&log), || false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exited during startup"), "{err}");
        assert!(
            err.contains("could not determine local data directory: set HOME"),
            "{err}"
        );
    }

    /// A group signal must never degrade into `kill(0, sig)` or
    /// `kill(-1, sig)`. Signal 0 is a no-op probe, so a regression fails
    /// the assertion rather than the machine.
    #[cfg(unix)]
    #[test]
    fn kill_group_refuses_pids_that_would_signal_everything() {
        assert!(!kill_group(0, 0), "pid 0 = the caller's own process group");
        assert!(!kill_group(1, 0), "pid 1 = every process the user owns");
        // Too large for pid_t, so it can't name a group either.
        assert!(!kill_group(u32::MAX, 0));
    }

    /// An empty group must report false, so stop_group skips its grace
    /// and escalation on a childless fast-fail; kill(1) exits 0 here.
    /// `child` inherits this process's group rather than leading one, and
    /// a live pid is never reused, so group `child.id()` is empty.
    #[cfg(unix)]
    #[test]
    fn kill_group_reports_missing_group_as_nothing_signalled() {
        let mut child = Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn child");
        let signalled = kill_group(child.id(), 0);
        let _ = child.kill();
        let _ = child.wait();
        assert!(!signalled, "an empty group reported as signalled");
    }

    /// The signal reaches its own group and nothing else. `control` stays
    /// in the harness's group, so the user-wide `kill(-1, ...)` this used
    /// to issue would take it — and this test binary — down too.
    #[cfg(unix)]
    #[test]
    fn kill_group_kills_only_its_own_group() {
        use std::os::unix::process::CommandExt;

        let mut target = Command::new("sleep");
        target.arg("30").process_group(0); // its own leader: pgid == pid
        let mut target = target.spawn().expect("spawn target");

        let mut control = Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn control");

        assert!(
            kill_group(target.id(), libc::SIGKILL),
            "a live group should report as signalled"
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match target.try_wait().expect("poll target") {
                Some(_) => break,
                None if std::time::Instant::now() >= deadline => {
                    let _ = target.kill();
                    let _ = control.kill();
                    panic!("target process group survived SIGKILL");
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        }

        let survived = control.try_wait().expect("poll control").is_none();
        let _ = control.kill();
        let _ = control.wait();
        assert!(
            survived,
            "a process outside the targeted group was signalled too"
        );
    }

    #[test]
    fn only_the_not_found_error_envelope_for_that_model_means_a_missing_model() {
        let m = "docker.io/ai/m";
        assert!(is_model_not_found_body(
            r#"{"error":"model 'docker.io/ai/m' not found"}"#,
            m
        ));
        // A pair is unloaded by its local half, which is what the daemon
        // names.
        assert!(is_model_not_found_body(
            r#"{"error":"model 'gemma4' not found"}"#,
            "llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5"
        ));
        assert!(!is_model_not_found_body(
            r#"{"error":"model 'other' not found"}"#,
            m
        ));
        assert!(!is_model_not_found_body(r#"{"error":"no route"}"#, m));
        assert!(!is_model_not_found_body("<html>404 Not Found</html>", m));
        assert!(!is_model_not_found_body("", m));
        assert!(!is_model_not_found_body(
            r#"{"message":"model 'docker.io/ai/m' not found"}"#,
            m
        ));
    }

    /// The window is found under the caller's own spelling, not only
    /// the one the daemon loaded the model under. The untagged form
    /// `resolve` hands `llmman launch` is the common case.
    #[test]
    fn a_loaded_window_is_found_however_its_reference_is_tagged() {
        let loaded = || {
            vec![
                ModelWindow::new("docker.io/ai/other:latest", Some(4096)),
                ModelWindow::new("docker.io/ai/gemma4:latest", Some(32_768)),
            ]
        };
        assert_eq!(ps_window(loaded(), "docker.io/ai/gemma4"), Some(32_768));
        assert_eq!(
            ps_window(loaded(), "docker.io/ai/gemma4:latest"),
            Some(32_768)
        );
        // A pair is read back on its local half, the only loaded one.
        assert_eq!(
            ps_window(
                loaded(),
                "llmman.hybrid/docker.io/ai/gemma4,anthropic/claude-sonnet-4-5"
            ),
            Some(32_768)
        );
        // Another tag is another model, and a backend that reports no
        // window of its own reports none.
        assert_eq!(ps_window(loaded(), "docker.io/ai/gemma4:8b"), None);
        assert_eq!(
            ps_window(
                vec![ModelWindow::new("docker.io/ai/gemma4:latest", None)],
                "docker.io/ai/gemma4"
            ),
            None
        );
    }

    /// Answers each `(path, status, body)` in `routes`, and any other path
    /// with the bare 404 a daemon's fallback sends; returns its origin and
    /// the paths asked.
    fn routes_server(
        routes: Vec<(&'static str, u16, String)>,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = asked.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]);
                let path = request.split(' ').nth(1).unwrap_or("").to_string();
                let (status, body) = routes
                    .iter()
                    .find(|(route, ..)| *route == path)
                    .map_or((404, ""), |(_, status, body)| (*status, body.as_str()));
                recorded.lock().unwrap().push(path);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (origin, asked)
    }

    /// The list is fetched after a bare 404, and after the route's own only for
    /// an ID that is not a registry or Hugging Face name.
    #[test]
    fn a_listed_window_comes_from_the_models_row_or_the_list_on_an_older_daemon() {
        let list = r#"{"data": [
            {"id": "docker.io/ai/old:latest", "context_length": 4096},
            {"id": "s3://bucket/old", "context_length": 2048},
            {"id": "/models/import", "context_length": 512}
        ]}"#;
        let (origin, asked) = routes_server(vec![
            ("/v1/models", 200, list.to_string()),
            (
                "/v1/models/s3%3A%2F%2Fbucket%2Fnew",
                200,
                r#"{"id": "s3://bucket/new", "context_length": 1024}"#.to_string(),
            ),
            (
                "/v1/models/docker.io%2Fai%2Fgone%3Alatest",
                404,
                r#"{"error": "model 'docker.io/ai/gone:latest' not found"}"#.to_string(),
            ),
            (
                "/v1/models/%2Fmodels%2Fimport",
                404,
                r#"{"error": "model '/models/import' not found"}"#.to_string(),
            ),
        ]);
        let windows = [
            "s3://bucket/new",
            "docker.io/ai/gone:latest",
            "docker.io/ai/old",
            "s3://bucket/old",
            "docker.io/ai/missing:latest",
            "/models/import",
        ]
        .map(|model| listed_context_length_at(&origin, model));
        assert_eq!(
            windows,
            [Some(1024), None, Some(4096), Some(2048), None, Some(512)]
        );
        assert_eq!(
            *asked.lock().unwrap(),
            [
                "/v1/models/s3%3A%2F%2Fbucket%2Fnew",
                "/v1/models/docker.io%2Fai%2Fgone%3Alatest",
                "/v1/models/docker.io%2Fai%2Fold",
                "/v1/models",
                "/v1/models/s3%3A%2F%2Fbucket%2Fold",
                "/v1/models",
                "/v1/models/docker.io%2Fai%2Fmissing%3Alatest",
                "/v1/models",
                "/v1/models/%2Fmodels%2Fimport",
                "/v1/models",
            ]
        );
    }

    /// A fixed-width terminal that records what indicatif writes to it.
    /// Its width is shared so a test can resize it mid-transfer.
    #[derive(Debug)]
    struct FixedWidthTerm {
        width: std::sync::Arc<std::sync::atomic::AtomicU16>,
        written: std::sync::Arc<std::sync::Mutex<String>>,
    }

    impl indicatif::TermLike for FixedWidthTerm {
        fn width(&self) -> u16 {
            self.width.load(std::sync::atomic::Ordering::SeqCst)
        }
        fn move_cursor_up(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_down(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_right(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_left(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn write_line(&self, s: &str) -> std::io::Result<()> {
            self.write_str(&format!("{s}\n"))
        }
        fn write_str(&self, s: &str) -> std::io::Result<()> {
            // Each chunk is one whole frame; a newline keeps them apart in
            // the record so a test can pick the latest one.
            let mut written = self.written.lock().unwrap();
            written.push_str(s);
            written.push('\n');
            Ok(())
        }
        fn clear_line(&self) -> std::io::Result<()> {
            Ok(())
        }
        fn flush(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A [`PullProgress`] drawing to a resizable fixed-width terminal whose
    /// width is also what [`terminal_columns`] would report for stderr.
    fn resizable_progress<'a>(
        reference: &'a str,
        width: std::sync::Arc<std::sync::atomic::AtomicU16>,
        written: std::sync::Arc<std::sync::Mutex<String>>,
    ) -> PullProgress<'a> {
        let mut progress = PullProgress::new(reference, ProgressDrawTarget::hidden, true);
        let (term_width, column_width) = (width.clone(), width);
        progress.draw_target = Box::new(move || {
            ProgressDrawTarget::term_like(Box::new(FixedWidthTerm {
                width: term_width.clone(),
                written: written.clone(),
            }))
        });
        progress.term_columns =
            Box::new(move || column_width.load(std::sync::atomic::Ordering::SeqCst));
        progress
    }

    /// The last complete frame written, without ANSI codes.
    fn last_frame(written: &std::sync::Arc<std::sync::Mutex<String>>) -> String {
        let raw = std::mem::take(&mut *written.lock().unwrap());
        let raw = console::strip_ansi_codes(&raw);
        raw.lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or_default()
            .trim_end()
            .to_string()
    }

    fn last_word(line: &str) -> &str {
        line.rsplit(' ').next().unwrap_or_default()
    }

    /// A time left of at least `seconds`, or minutes; a busy machine only
    /// slows the transfer down and makes the time left longer.
    fn time_left_at_least(word: &str, seconds: u32) -> bool {
        word.strip_suffix('m')
            .and_then(|n| n.parse::<u32>().ok())
            .is_some()
            || word
                .strip_suffix('s')
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|s| s >= seconds)
    }

    /// The pull bar must fill, and never exceed, the terminal width.
    #[test]
    fn pull_bar_fits_the_terminal_width() {
        const MIB: u64 = 1024 * 1024;
        for reference in [
            "qwen3.5:0.8b",
            "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
        ] {
            for width in [60u16, 80, 100, 120, 200] {
                let written = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
                let term = FixedWidthTerm {
                    width: std::sync::Arc::new(std::sync::atomic::AtomicU16::new(width)),
                    written: written.clone(),
                };
                let pb = new_pull_bar(
                    703 * MIB,
                    reference,
                    ProgressDrawTarget::term_like(Box::new(term)),
                    width,
                );
                written.lock().unwrap().clear();
                pb.set_position(16 * MIB);

                let frame = written.lock().unwrap().clone();
                let frame = console::strip_ansi_codes(&frame);
                let line = frame.trim_end();
                assert!(!line.contains('\n'), "{reference} at {width}: {line:?}");
                assert_eq!(
                    console::measure_text_width(line),
                    usize::from(width),
                    "{reference} at {width}: {line:?}"
                );
                let last_word = line.rsplit(' ').next().unwrap_or_default();
                assert_eq!(
                    last_word.ends_with("/s"),
                    width < ETA_COLUMNS,
                    "{reference} at {width}: {line:?}"
                );
            }
        }
    }

    /// With 400 of 1000 MiB stored before and 10 MiB/s since, a minute is left.
    #[test]
    fn a_wide_pull_bar_shows_the_time_left() {
        const MIB: u64 = 1024 * 1024;
        let last_word = |width: u16| {
            let written = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            let term = FixedWidthTerm {
                width: std::sync::Arc::new(std::sync::atomic::AtomicU16::new(width)),
                written: written.clone(),
            };
            let target = ProgressDrawTarget::term_like(Box::new(term));
            let pb = new_pull_bar(1000 * MIB, "qwen3.5:0.8b", target, width);
            pb.set_position(400 * MIB);
            pb.reset_eta();
            let frame = || {
                let frame = std::mem::take(&mut *written.lock().unwrap());
                let frame = console::strip_ansi_codes(&frame).trim_end().to_string();
                frame.rsplit(' ').next().unwrap_or_default().to_string()
            };
            frame();
            pb.tick();
            let no_bytes_yet = frame();
            assert!(no_bytes_yet.ends_with("/s"), "{width}: {no_bytes_yet:?}");
            // A stalled pull with gigabytes left stays blank, never `0s`.
            std::thread::sleep(Duration::from_millis(200));
            pb.tick();
            let stalled = frame();
            assert!(stalled.ends_with("/s"), "{width}: {stalled:?}");
            assert_ne!(stalled, "0s", "{width}: {stalled:?}");
            pb.set_position(402 * MIB);
            frame()
        };
        assert!(last_word(60).ends_with("/s"));
        for width in [80, 100] {
            let eta = last_word(width);
            // Slower on a busy machine, never as fast as the stored bytes.
            assert!(time_left_at_least(&eta, 50), "{width}: {eta:?}");
        }
    }

    /// Resizing the terminal refreshes the bar's template: the time left
    /// leaves the line when the terminal narrows below [`ETA_COLUMNS`] and
    /// comes back when it widens, and no frame spills past the edge.
    #[test]
    fn a_pull_bar_refreshes_its_layout_when_the_terminal_is_resized() {
        use std::sync::atomic::{AtomicU16, Ordering};
        const MIB: u64 = 1024 * 1024;
        let written = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let width = std::sync::Arc::new(AtomicU16::new(80));
        let mut progress = resizable_progress("qwen3.5:0.8b", width.clone(), written.clone());
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut feed = |progress: &mut PullProgress, completed: u64| {
            let line = format!(
                r#"{{"status":"pulling","total":{},"completed":{completed}}}"#,
                1000 * MIB
            );
            progress.line(&line, &mut out, &mut err).unwrap();
            last_frame(&written)
        };

        feed(&mut progress, 0); // The bar is created at 80 columns.
        std::thread::sleep(Duration::from_millis(200));
        let wide = feed(&mut progress, 2 * MIB);
        assert_eq!(console::measure_text_width(&wide), 80, "{wide:?}");
        assert!(!last_word(&wide).ends_with("/s"), "{wide:?}");

        // Narrow past the point where the fixed fields leave room for the
        // bar itself: the time-left column must go rather than wrap.
        width.store(60, Ordering::SeqCst);
        let narrow = feed(&mut progress, 2 * MIB);
        assert_eq!(console::measure_text_width(&narrow), 60, "{narrow:?}");
        assert!(last_word(&narrow).ends_with("/s"), "{narrow:?}");

        // Widening again brings the time left back.
        width.store(120, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(200));
        let wide_again = feed(&mut progress, 4 * MIB);
        assert_eq!(
            console::measure_text_width(&wide_again),
            120,
            "{wide_again:?}"
        );
        assert!(
            time_left_at_least(last_word(&wide_again), 20),
            "{wide_again:?}"
        );
    }

    /// A cached layer credited mid-transfer fills the bar at once, but its
    /// jump is not taken for the connection's speed: the time left restarts
    /// from the real transfer instead of collapsing to zero.
    #[test]
    fn skipped_bytes_do_not_collapse_the_time_left() {
        use std::sync::atomic::AtomicU16;
        const MIB: u64 = 1024 * 1024;
        let written = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let width = std::sync::Arc::new(AtomicU16::new(120));
        let mut progress = resizable_progress("qwen3.5:0.8b", width, written.clone());
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut feed = |progress: &mut PullProgress, total: u64, completed: u64, skipped: u64| {
            let line = if skipped > 0 {
                format!(
                    r#"{{"status":"pulling","total":{total},"completed":{completed},"skipped":{skipped}}}"#
                )
            } else {
                format!(r#"{{"status":"pulling","total":{total},"completed":{completed}}}"#)
            };
            progress.line(&line, &mut out, &mut err).unwrap();
            last_frame(&written)
        };

        feed(&mut progress, 400 * MIB, 0, 0); // The bar is created.
        std::thread::sleep(Duration::from_millis(200));
        let before = feed(&mut progress, 400 * MIB, 2 * MIB, 0);
        assert!(time_left_at_least(last_word(&before), 20), "{before:?}");

        // 4600 MiB already on disk arrives as a single mid-transfer jump.
        let jump = feed(&mut progress, 5000 * MIB, 4602 * MIB, 4600 * MIB);
        let bar = progress.bar.as_ref().unwrap();
        assert_eq!(bar.position(), 4602 * MIB);
        assert_eq!(bar.length(), Some(5000 * MIB));
        // No speed has been measured since the reset: blank, not `0s`.
        assert!(last_word(&jump).ends_with("/s"), "{jump:?}");
        assert_ne!(last_word(&jump), "0s", "{jump:?}");

        // The real transfer goes on at the same pace, so the time left is
        // the same order as before, not the seconds the jump would give.
        std::thread::sleep(Duration::from_millis(200));
        let after = feed(&mut progress, 5000 * MIB, 4604 * MIB, 4600 * MIB);
        assert!(time_left_at_least(last_word(&after), 20), "{after:?}");
        assert_ne!(last_word(&after), "0s", "{after:?}");
    }

    fn identity_from(body: &str) -> anyhow::Result<DaemonIdentity> {
        Ok(serde_json::from_str(body)?)
    }

    #[test]
    fn a_server_without_a_model_list_is_named_with_the_command_that_stops_it() {
        let old =
            identity_from(r#"{"version":"0.1.571 (d76ad9e)","exe":"/bin/llmman","pid":25805}"#)
                .unwrap();
        let host = "http://127.0.0.1:17434";
        assert_eq!(
            describe_server_to_stop_from(Some(&old), host, Some(25805)),
            "the llmman serve 0.1.571 (d76ad9e) at http://127.0.0.1:17434 has no model list. \
             Stop it (`kill 25805`) and launch again."
        );
        let ollama = identity_from(r#"{"version":"0.40.13"}"#).unwrap();
        for identity in [Some(&old), Some(&ollama), None] {
            let said = describe_server_to_stop_from(identity, host, None);
            assert!(
                !said.contains("kill") && said.contains("LLMMAN_HOST"),
                "{said}"
            );
        }
    }

    /// Ollama answers a bare version and a 404 for llmman's own routes; a
    /// daemon from before identity existed answers only a version too, and
    /// is told from it by llmman's own route answering.
    #[test]
    fn a_server_is_llmman_by_its_identity_or_by_answering_llmman_routes() {
        let current = identity_from(r#"{"version":"0.1.0","exe":"/bin/llmman","pid":42}"#).unwrap();
        let never_probed = || panic!("a daemon that identifies itself needs no probe");
        assert!(is_llmman_daemon(&current, never_probed));
        // An exe without a pid is still llmman's.
        let no_pid = identity_from(r#"{"version":"0.1.350","exe":"/bin/llmman"}"#).unwrap();
        assert!(is_llmman_daemon(&no_pid, never_probed));
        for body in [
            r#"{"version":"0.40.17"}"#,
            r#"{"version":""}"#,
            r#"{}"#,
            r#"{"pid":7}"#,
        ] {
            let bare = identity_from(body).unwrap();
            assert!(is_llmman_daemon(&bare, || true), "{body}");
            assert!(!is_llmman_daemon(&bare, || false), "{body}");
        }
        assert!(identity_from("not json").is_err());
        assert!(identity_from("404 page not found").is_err());
    }

    #[test]
    fn only_a_providers_list_marks_a_llmman_daemon() {
        let json = |body: &str| serde_json::from_str::<serde_json::Value>(body).unwrap();
        assert!(is_providers_list(&json(r#"{"providers":[]}"#)));
        assert!(is_providers_list(&json(
            r#"{"providers":[{"id":"openai"}]}"#
        )));
        assert!(!is_providers_list(&json(r#"{"providers":"x"}"#)));
        assert!(!is_providers_list(&json(r#"{"error":"not found"}"#)));
        assert!(!is_providers_list(&json(r#"[]"#)));
        assert!(!is_providers_list(&json(r#""404 page not found""#)));
    }

    /// The stream of lines through [`PullProgress`]: stdout, stderr, the bar
    /// (position, length) after each line, and the outcome.
    struct Pulled {
        out: String,
        err: String,
        bars: Vec<Option<(u64, u64)>>,
        result: anyhow::Result<StreamEnd>,
    }

    fn pull_stream(reference: &str, lines: &[&str]) -> Pulled {
        pull_stream_with_tty(reference, lines, true)
    }

    fn pull_stream_with_tty(reference: &str, lines: &[&str], stderr_is_tty: bool) -> Pulled {
        pull_stream_through(
            PullProgress::new(reference, ProgressDrawTarget::hidden, stderr_is_tty),
            lines,
        )
    }

    fn pull_stream_through(mut progress: PullProgress, lines: &[&str]) -> Pulled {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut bars = Vec::new();
        for line in lines {
            let step = progress.line(line, &mut out, &mut err);
            bars.push(
                progress
                    .bar
                    .as_ref()
                    .map(|bar| (bar.position(), bar.length().unwrap())),
            );
            if let Err(error) = step {
                return Pulled {
                    out: String::from_utf8(out).unwrap(),
                    err: String::from_utf8(err).unwrap(),
                    bars,
                    result: Err(error),
                };
            }
        }
        let result = progress.finish(&mut out);
        Pulled {
            out: String::from_utf8(out).unwrap(),
            err: String::from_utf8(err).unwrap(),
            bars,
            result,
        }
    }

    /// llmman's own daemon: one aggregate, no digest on a progress line.
    #[test]
    fn a_llmman_daemon_stream_draws_one_bar_from_its_aggregate() {
        let pulled = pull_stream(
            "qwen3:0.6b",
            &[
                r#"{"status":"pulling manifest"}"#,
                r#"{"status":"pulling","total":1000,"completed":0}"#,
                r#"{"status":"pulling","total":1000,"completed":400}"#,
                "",
                "keepalive, not json",
                r#"{"status":"pulling","total":2000,"completed":2000}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.out, "pulling manifest\nsuccess\n");
        assert_eq!(pulled.err, "");
        assert_eq!(
            pulled.bars,
            [
                None,
                Some((0, 1000)),
                Some((400, 1000)),
                Some((400, 1000)),
                Some((400, 1000)),
                Some((2000, 2000)),
                None,
            ]
        );
        assert_eq!(pulled.result.unwrap(), StreamEnd::default());
    }

    #[test]
    fn a_llmman_daemon_stream_already_complete_prints_one_line_and_no_bar() {
        for (total, completed) in [(5_000_000, 5_000_000), (1_000_000, 990_000)] {
            let progress =
                format!(r#"{{"status":"pulling","total":{total},"completed":{completed}}}"#);
            let pulled = pull_stream(
                "m:1",
                &[
                    r#"{"status":"pulling manifest"}"#,
                    &progress,
                    &progress,
                    r#"{"status":"pulling"}"#,
                    r#"{"status":"success"}"#,
                ],
            );
            assert_eq!(
                pulled.out,
                format!(
                    "pulling manifest\nAlready have m:1 ({})\nsuccess\n",
                    crate::fmt::human_size(total)
                ),
                "{total}/{completed}"
            );
            assert!(pulled.bars.iter().all(Option::is_none));
            pulled.result.unwrap();
        }
        // Under 99% is a real transfer.
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling","total":1000000,"completed":980000}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.bars[0], Some((980_000, 1_000_000)));
        assert_eq!(pulled.out, "success\n");
    }

    #[test]
    fn a_llmman_daemon_stream_ending_complete_after_a_bar_keeps_updating_it() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling","total":100,"completed":10}"#,
                r#"{"status":"pulling","total":100,"completed":100}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.bars[1], Some((100, 100)));
        assert_eq!(pulled.out, "success\n");
    }

    #[test]
    fn a_push_digest_without_a_total_is_the_result_not_progress() {
        let pulled = pull_stream(
            "reg.example/m:1",
            &[
                r#"{"status":"pushing manifest"}"#,
                r#"{"status":"pushing","total":500,"completed":100}"#,
                r#"{"digest":"sha256:abc"}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.out, "pushing manifest\nsuccess\n");
        assert_eq!(pulled.bars[2], Some((100, 500)));
        assert_eq!(pulled.result.unwrap().digest.as_deref(), Some("sha256:abc"));
        // A zero total is no progress either.
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"digest":"sha256:abc","total":0,"completed":0}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert!(pulled.bars.iter().all(Option::is_none));
        assert_eq!(pulled.result.unwrap().digest.as_deref(), Some("sha256:abc"));
    }

    #[test]
    fn notices_and_errors_are_handled_as_before() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"notice":"unsigned"}"#,
                r#"{"status":"pulling","total":100,"completed":1}"#,
                r#"{"notice":"verified"}"#,
                r#"{"error":"disk full"}"#,
            ],
        );
        assert_eq!(pulled.err, "[llmman] unsigned\n[llmman] verified\n");
        assert_eq!(pulled.result.unwrap_err().to_string(), "m:1: disk full");
        // An error that already names the reference is not prefixed.
        let pulled = pull_stream("m:1", &[r#"{"error":"pull m:1: not found"}"#]);
        assert_eq!(
            pulled.result.unwrap_err().to_string(),
            "pull m:1: not found"
        );
        // No success status.
        let pulled = pull_stream("m:1", &[r#"{"status":"pulling manifest"}"#]);
        assert_eq!(
            pulled.result.unwrap_err().to_string(),
            stream_cut("m:1", local_serve_log().as_deref()).to_string()
        );
        let pulled = pull_stream("m:1", &[]);
        assert!(pulled.result.is_err());
    }

    /// How a pull of a stored model ended is for the command to say, once.
    #[test]
    fn the_result_of_a_pull_is_returned_and_not_printed() {
        for (result, end) in [
            ("updated", PullEnd::Updated),
            ("up_to_date", PullEnd::UpToDate),
            ("kept", PullEnd::Kept),
            ("of a newer daemon", PullEnd::Unknown),
        ] {
            let line = format!(r#"{{"status":"how it ended","result":"{result}"}}"#);
            let pulled = pull_stream("m:1", &[&line, r#"{"status":"success"}"#]);
            assert_eq!(pulled.result.unwrap().pull, Some(end));
            let shown = pulled.out + &pulled.err;
            assert!(!shown.contains("how it ended"), "{shown}");
        }
    }

    #[test]
    fn a_stream_that_breaks_off_is_reported_as_cut() {
        struct Cut;
        impl std::io::Read for Cut {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("connection reset"))
            }
        }
        let sent = b"{\"status\":\"pulling\",\"total\":100,\"completed\":1}\n";
        let stream = std::io::BufReader::new(std::io::Read::chain(&sent[..], Cut));
        let error = PullProgress::new("m:1", ProgressDrawTarget::hidden, true)
            .follow(stream, &mut Vec::new(), &mut Vec::new())
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            stream_cut("m:1", local_serve_log().as_deref()).to_string()
        );
    }

    #[test]
    fn a_cut_stream_names_the_log_only_of_a_local_server() {
        let cut = "the connection to the llmman server ended before m:1 was finished; the server \
                   may have stopped. Run the same command again";
        assert_eq!(stream_cut("m:1", None).to_string(), cut);
        assert_eq!(
            stream_cut("m:1", Some(Path::new("/d/serve.log"))).to_string(),
            format!("{cut}. If llmman started it in the background, its log is /d/serve.log")
        );
    }

    #[test]
    fn memory_warning_only_for_a_model_bigger_than_a_known_memory() {
        const GB: u64 = 1_000_000_000;
        assert_eq!(
            memory_warning(40_200_000_000, 16 * GB).as_deref(),
            Some(
                "this model is 40.2 GB and this computer has 16.0 GB of memory; \
                 it may fail to load or be very slow (Ctrl-C to stop)"
            )
        );
        assert!(memory_warning(16 * GB + 1, 16 * GB).is_some());
        assert_eq!(memory_warning(16 * GB, 16 * GB), None);
        assert_eq!(memory_warning(8 * GB, 16 * GB), None);
        assert_eq!(memory_warning(40 * GB, 0), None, "unknown memory");
    }

    /// Ollama's layers add up past the memory only at the second layer, and
    /// the warning is printed once, above the bar, while the pull goes on.
    #[test]
    fn a_model_bigger_than_the_memory_is_warned_about_once() {
        let mut progress = PullProgress::new("big:1", ProgressDrawTarget::hidden, true);
        progress.memory = Some(std::sync::Arc::new(OnceLock::from(150)));
        let pulled = pull_stream_through(
            progress,
            &[
                r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":0}"#,
                r#"{"status":"pulling bbbb","digest":"sha256:bbbb","total":100,"completed":0}"#,
                r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":100}"#,
                r#"{"status":"pulling bbbb","digest":"sha256:bbbb","total":100,"completed":100}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(
            pulled.err,
            "[llmman] this model is 200 B and this computer has 150 B of memory; \
             it may fail to load or be very slow (Ctrl-C to stop)\n"
        );
        assert!(pulled.result.is_ok());
    }

    /// Nothing is said of a model already stored: no download to stop.
    #[test]
    fn no_memory_warning_for_a_model_already_stored() {
        let mut progress = PullProgress::new("big:1", ProgressDrawTarget::hidden, true);
        progress.memory = Some(std::sync::Arc::new(OnceLock::from(150)));
        let pulled = pull_stream_through(
            progress,
            &[
                r#"{"status":"pulling","total":200,"completed":200}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.out, "Already have big:1 (200 B)\nsuccess\n");
        assert_eq!(pulled.err, "");
    }

    /// Nothing is said before the memory is known, nor when it is unknown.
    #[test]
    fn no_memory_warning_while_the_memory_is_not_known() {
        for memory in [OnceLock::new(), OnceLock::from(0)] {
            let mut progress = PullProgress::new("big:1", ProgressDrawTarget::hidden, true);
            progress.memory = Some(std::sync::Arc::new(memory));
            let pulled = pull_stream_through(
                progress,
                &[
                    r#"{"status":"pulling","total":200,"completed":0}"#,
                    r#"{"status":"pulling","total":200,"completed":200}"#,
                    r#"{"status":"success"}"#,
                ],
            );
            assert_eq!(pulled.err, "");
            assert!(pulled.result.is_ok());
        }
    }

    /// A relayed rate limit reaches stderr without ending the pull.
    #[test]
    fn a_rate_limit_notice_mid_pull_is_shown_and_the_pull_goes_on() {
        let pulled = pull_stream(
            "hf.co/o/m",
            &[
                r#"{"status":"pulling","total":100,"completed":0}"#,
                r#"{"notice":"huggingface.co rate limited this IP, retrying in 61s; pass --hf-token, set HF_TOKEN or run `llmman login hf.co` for higher limits"}"#,
                r#"{"status":"pulling","total":100,"completed":100}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert!(
            pulled
                .err
                .starts_with("[llmman] huggingface.co rate limited this IP, retrying in 61s;"),
            "{}",
            pulled.err
        );
        assert!(pulled.err.contains("llmman login hf.co") && pulled.err.contains("HF_TOKEN"));
        assert!(pulled.result.is_ok());
    }

    /// Ollama's layer-by-layer stream, with concurrent layers.
    #[test]
    fn an_ollama_stream_draws_one_bar_summing_its_layers() {
        let pulled = pull_stream(
            "all-minilm:22m",
            &[
                r#"{"status":"pulling manifest"}"#,
                r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":0}"#,
                r#"{"status":"pulling bbbb","digest":"sha256:bbbb","total":50,"completed":0}"#,
                r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":60}"#,
                r#"{"status":"pulling bbbb","digest":"sha256:bbbb","total":50,"completed":50}"#,
                r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":100}"#,
                r#"{"status":"verifying sha256 digest"}"#,
                r#"{"status":"writing manifest"}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(
            pulled.out,
            "pulling manifest\nverifying sha256 digest\nwriting manifest\nsuccess\n"
        );
        assert_eq!(
            pulled.bars,
            [
                None,
                Some((0, 100)),
                Some((0, 150)),
                Some((60, 150)),
                Some((110, 150)),
                Some((150, 150)),
                None,
                None,
                None,
            ]
        );
        assert_eq!(pulled.result.unwrap(), StreamEnd::default());
    }

    #[test]
    fn an_ollama_layer_cannot_complete_past_its_total() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":40}"#,
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":900}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.bars[1], Some((100, 100)));
    }

    /// A pull of layers already stored is one "Already have" line, and
    /// only once all layers are in: the first one alone is complete in
    /// every pull that has a stored layer.
    #[test]
    fn an_ollama_pull_of_stored_layers_prints_already_have_once_after_the_layers() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling manifest"}"#,
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":100}"#,
                r#"{"status":"pulling b","digest":"sha256:b","total":50,"completed":50}"#,
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":100}"#,
                r#"{"status":"verifying sha256 digest"}"#,
                r#"{"status":"writing manifest"}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(
            pulled.out,
            "pulling manifest\nAlready have m:1 (150 B)\n\
             verifying sha256 digest\nwriting manifest\nsuccess\n"
        );
        assert!(pulled.bars.iter().all(Option::is_none));
    }

    #[test]
    fn an_ollama_pull_with_a_stored_first_layer_still_draws_the_bar() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":100}"#,
                r#"{"status":"pulling b","digest":"sha256:b","total":5000,"completed":0}"#,
                r#"{"status":"pulling b","digest":"sha256:b","total":5000,"completed":2500}"#,
                r#"{"status":"verifying sha256 digest"}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert_eq!(pulled.bars[0], None);
        assert_eq!(pulled.bars[1], Some((100, 5100)));
        assert_eq!(pulled.bars[2], Some((2600, 5100)));
        assert!(!pulled.out.contains("Already have"), "{}", pulled.out);
    }

    #[test]
    fn a_late_ollama_layer_line_after_the_bar_closed_does_not_announce() {
        let pulled = pull_stream(
            "m:1",
            &[
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":10}"#,
                r#"{"status":"verifying sha256 digest"}"#,
                r#"{"status":"pulling a","digest":"sha256:a","total":100,"completed":100}"#,
                r#"{"status":"success"}"#,
            ],
        );
        assert!(!pulled.out.contains("Already have"), "{}", pulled.out);
        pulled.result.unwrap();
    }

    #[test]
    fn an_ollama_error_line_fails_the_pull_and_a_failed_pull_has_no_success() {
        let pulled = pull_stream(
            "nope:1",
            &[
                r#"{"status":"pulling manifest"}"#,
                r#"{"error":"pull model manifest: file does not exist"}"#,
            ],
        );
        assert_eq!(
            pulled.result.unwrap_err().to_string(),
            "nope:1: pull model manifest: file does not exist"
        );
    }

    #[test]
    fn non_tty_stream_prints_periodic_plain_progress_to_stderr() {
        const TOTAL: u64 = 1_000_000_000;
        let mut raw = vec![r#"{"status":"pulling manifest"}"#.to_string()];
        for pct in 0..=100u64 {
            let completed = TOTAL * pct / 100;
            raw.push(format!(
                r#"{{"status":"pulling","total":{TOTAL},"completed":{completed}}}"#
            ));
        }
        raw.push(r#"{"status":"success"}"#.to_string());
        let refs: Vec<&str> = raw.iter().map(String::as_str).collect();

        let pulled = pull_stream_with_tty("qwen3.8", &refs, false);
        assert_eq!(pulled.out, "pulling manifest\nsuccess\n");
        let lines: Vec<&str> = pulled.err.lines().collect();
        let expected: Vec<String> = (0..=100u64)
            .step_by(10)
            .map(|pct| {
                format!(
                    "qwen3.8: {} of {} ({pct}%)",
                    crate::fmt::human_size(TOTAL * pct / 100),
                    crate::fmt::human_size(TOTAL)
                )
            })
            .collect();
        assert_eq!(
            lines,
            expected.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert!(pulled.result.is_ok());
    }

    #[test]
    fn non_tty_stream_already_complete_prints_no_plain_progress() {
        let pulled = pull_stream_with_tty(
            "m:1",
            &[
                r#"{"status":"pulling manifest"}"#,
                r#"{"status":"pulling","total":5000000,"completed":5000000}"#,
                r#"{"status":"success"}"#,
            ],
            false,
        );
        assert_eq!(
            pulled.out,
            "pulling manifest\nAlready have m:1 (5.0 MB)\nsuccess\n"
        );
        assert_eq!(pulled.err, "");
        assert!(pulled.result.is_ok());
    }

    #[test]
    fn tty_stream_prints_no_plain_progress_lines() {
        const TOTAL: u64 = 1_000_000_000;
        let mut raw = vec![r#"{"status":"pulling manifest"}"#.to_string()];
        for pct in 0..=100u64 {
            let completed = TOTAL * pct / 100;
            raw.push(format!(
                r#"{{"status":"pulling","total":{TOTAL},"completed":{completed}}}"#
            ));
        }
        raw.push(r#"{"status":"success"}"#.to_string());
        let refs: Vec<&str> = raw.iter().map(String::as_str).collect();

        let pulled = pull_stream_with_tty("qwen3.8", &refs, true);
        assert_eq!(pulled.out, "pulling manifest\nsuccess\n");
        assert_eq!(pulled.err, "");
        assert!(pulled.result.is_ok());
    }

    #[test]
    fn non_tty_progress_prints_after_interval_without_crossing_ten_percent() {
        let mut progress = PullProgress::new("qwen3.8", ProgressDrawTarget::hidden, false);
        let mut err = Vec::new();
        let start = std::time::Instant::now();
        let total = 4_800_000_000u64;

        progress.maybe_print_plain_progress(0, total, start, &mut err);
        progress.maybe_print_plain_progress(
            total / 100,
            total,
            start + std::time::Duration::from_secs(29),
            &mut err,
        );
        progress.maybe_print_plain_progress(
            total * 2 / 100,
            total,
            start + std::time::Duration::from_secs(30),
            &mut err,
        );

        let printed = String::from_utf8(err).unwrap();
        assert_eq!(
            printed,
            format!(
                "qwen3.8: 0 B of 4.8 GB (0%)\nqwen3.8: {} of 4.8 GB (2%)\n",
                crate::fmt::human_size(total * 2 / 100)
            )
        );
    }

    #[test]
    fn non_tty_progress_prints_after_total_grows_or_progress_drops_without_jitter_spam() {
        // Total grows when a new layer arrives after the previous total hit 100%.
        let mut progress = PullProgress::new("m:1", ProgressDrawTarget::hidden, false);
        let mut err = Vec::new();
        let now = std::time::Instant::now();
        for (completed, total) in [(0, 100), (100, 100), (100, 1000), (550, 1000), (1000, 1000)] {
            progress.maybe_print_plain_progress(completed, total, now, &mut err);
        }
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "m:1: 0 B of 100 B (0%)\n\
             m:1: 100 B of 100 B (100%)\n\
             m:1: 100 B of 1.0 kB (10%)\n\
             m:1: 550 B of 1.0 kB (55%)\n\
             m:1: 1.0 kB of 1.0 kB (100%)\n"
        );

        // Retry drops progress from 90% to 10%, then climbs back to 100%.
        let mut progress = PullProgress::new("m:1", ProgressDrawTarget::hidden, false);
        let mut err = Vec::new();
        for completed in [90, 10, 50, 100] {
            progress.maybe_print_plain_progress(completed, 100, now, &mut err);
        }
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "m:1: 90 B of 100 B (90%)\n\
             m:1: 10 B of 100 B (10%)\n\
             m:1: 50 B of 100 B (50%)\n\
             m:1: 100 B of 100 B (100%)\n"
        );

        // Small boundary jitter (10% -> 9% -> 10%) does not emit extra lines.
        let mut progress = PullProgress::new("m:1", ProgressDrawTarget::hidden, false);
        let mut err = Vec::new();
        for completed in [10, 9, 10] {
            progress.maybe_print_plain_progress(completed, 100, now, &mut err);
        }
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "m:1: 10 B of 100 B (10%)\n"
        );
    }
}
