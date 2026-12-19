//! HuggingFace Hub support: auth, reference classification, and (in
//! `api`/`client`/`download`/`oci`/`pull`/`transfer`/`progress`) the
//! full `pull`/`transfer` fetch path, run natively and using `hf-xet`
//! directly for Xet-backed files (see `crate::xet_fetch`).
//!
//! [`classify`] below is where every reference is routed, once: to this
//! module, to `crate::sources` (`ms://`, `ngc://`, `s3://`, `gs://`, a
//! local directory), or to the Go shim (`crate::ffi`) — which is now
//! reached only for actual OCI-registry-protocol work (`push`,
//! `inspect`, and registry `pull`/`transfer`), the only part that needs
//! containerd's/podman's Go libraries.
//!
//! Auth (this module): `token_path()` follows `huggingface_hub`'s default
//! chain for the token file (`HF_TOKEN_PATH`, else `HF_HOME`, else
//! `XDG_CACHE_HOME`, else `~/.cache`). Differences remain, among them:
//! llmman does not expand `~`/`$VAR` in these variables, treats an empty
//! value as unset, has no staging mode (`HUGGINGFACE_CO_STAGING`), and
//! falls back to a pre-#736 token file `huggingface_hub` does not read
//! (`legacy_token_path()`). A
//! token saved by either tool is picked up by the other when both resolve
//! the same file and nothing shadows it in the reading process (here a
//! nonblank `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`; `huggingface_hub` has
//! further sources, such as `HF_OIDC_RESOURCE`). Resolution order:
//! `HF_TOKEN` env var (fallback `HUGGING_FACE_HUB_TOKEN`), then the token
//! file at `token_path()` (`$HF_HOME/token`, or `$HF_TOKEN_PATH` if set),
//! then, only while that file does not exist, the pre-#736 location
//! `legacy_token_path()`. A token sent with the request ([`PullToken`]) comes
//! before all of these.

pub mod api;
pub mod client;
pub mod download;
pub mod oci;
pub mod progress;
pub mod pull;
pub(crate) mod ranged;
pub mod transfer;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;

/// Returns true if `server` names a HuggingFace Hub host, so `llmman
/// login`/`llmman logout` route it to token-based auth instead of the OCI
/// registry credential store. `modelscope.cn` is deliberately excluded —
/// it has no bearer-token login flow implemented here — unlike
/// [`is_known_hf_host`], which is about pull/transfer routing instead.
pub fn is_hf_host(server: &str) -> bool {
    let host = server
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap_or(server)
        .to_ascii_lowercase();
    matches!(
        host.as_str(),
        "hf.co" | "huggingface.co" | "www.huggingface.co"
    )
}

/// The HuggingFace Hub API base URL, honoring `HF_ENDPOINT` — same
/// override the official client accepts.
pub fn endpoint() -> String {
    endpoint_from(|var| std::env::var_os(var))
}

/// [`endpoint`] with the environment injected.
fn endpoint_from(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> String {
    endpoint_override(env, &["HF_ENDPOINT"]).unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// The first of `vars` that is set, without trailing slashes. A value
/// that is not valid Unicode counts as unset, as with `std::env::var`;
/// an empty value counts as unset too, so the next variable is tried.
fn endpoint_override(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    vars: &[&str],
) -> Option<String> {
    vars.iter()
        .find_map(|var| {
            env(var)
                .and_then(|v| v.into_string().ok())
                .filter(|v| !v.is_empty())
        })
        .map(|v| v.trim_end_matches('/').to_string())
}

/// The process environment and home directory, in the form the `*_from`
/// functions here take them.
fn process_env() -> (impl Fn(&str) -> Option<std::ffi::OsString>, Option<PathBuf>) {
    (|var: &str| std::env::var_os(var), dirs::home_dir())
}

/// `$HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else
/// `~/.cache/huggingface`: the same fallback order as `huggingface_hub`'s
/// default (which, unlike this, expands `~`/`$VAR` and does not treat an
/// empty value as unset). The environment and home directory are
/// injected, so the fallback order can be tested without touching the
/// process environment. An empty variable counts as unset
/// (`crate::env_dir_from`, shared with `cmd::launch`).
fn hf_home_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> PathBuf {
    crate::env_dir_from(&env, "HF_HOME").unwrap_or_else(|| {
        crate::env_dir_from(&env, "XDG_CACHE_HOME")
            .unwrap_or_else(|| home.unwrap_or_else(|| PathBuf::from(".")).join(".cache"))
            .join("huggingface")
    })
}

/// Matches Ollama's own default for `OLLAMA_MAX_TRANSFER_STREAMS`.
const DEFAULT_MAX_TRANSFER_STREAMS: usize = 4;

/// Files [`pull::pull`] downloads concurrently (`LLMMAN_MAX_TRANSFER_STREAMS`).
pub fn max_transfer_streams() -> usize {
    parse_max_transfer_streams(std::env::var("LLMMAN_MAX_TRANSFER_STREAMS").ok().as_deref())
}

/// Unset/blank/unparseable falls back to the default. An explicit `0`
/// is clamped to `1` (sequential), not bumped up to the default — same
/// as Ollama's own `max(1, envconfig.MaxTransferStreams())` — since `0`
/// would otherwise deadlock `buffer_unordered` (nothing would poll) and
/// an operator explicitly minimizing concurrency shouldn't get more of
/// it than unset would.
fn parse_max_transfer_streams(value: Option<&str>) -> usize {
    match value.map(str::trim).and_then(|v| v.parse::<usize>().ok()) {
        None => DEFAULT_MAX_TRANSFER_STREAMS,
        Some(n) => n.max(1),
    }
}

/// Path to the active-token file, honoring `HF_TOKEN_PATH`.
pub fn token_path() -> PathBuf {
    let (env, home) = process_env();
    token_path_from(env, home)
}

/// [`token_path`] with the environment and home directory injected.
fn token_path_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> PathBuf {
    match crate::env_dir_from(&env, "HF_TOKEN_PATH") {
        Some(path) => path,
        None => hf_home_from(&env, home).join("token"),
    }
}

/// Where llmman kept the token file before the default honoured
/// `XDG_CACHE_HOME` (#736): `~/.cache/huggingface/token`. `Some` only
/// when that is no longer [`token_path`], i.e. neither `HF_TOKEN_PATH`
/// nor `HF_HOME` is set (nonempty) and `XDG_CACHE_HOME` moved the
/// default; [`token`] reads it while the current file does not exist,
/// so a token saved before the change keeps working, and [`logout`]
/// removes it too.
fn legacy_token_path() -> Option<PathBuf> {
    let (env, home) = process_env();
    legacy_token_path_from(env, home)
}

/// [`legacy_token_path`] with the environment and home directory injected.
fn legacy_token_path_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    if crate::env_dir_from(&env, "HF_TOKEN_PATH").is_some()
        || crate::env_dir_from(&env, "HF_HOME").is_some()
    {
        return None;
    }
    let legacy = home
        .clone()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("huggingface")
        .join("token");
    (legacy != token_path_from(&env, home)).then_some(legacy)
}

/// The contents of `path`, or, only when `path` does not exist, of
/// `legacy`. A file that exists but cannot be read is not skipped over.
fn read_token_file(path: &std::path::Path, legacy: Option<&std::path::Path>) -> Option<String> {
    match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            legacy.and_then(|legacy| std::fs::read_to_string(legacy).ok())
        }
        other => other.ok(),
    }
}

/// Resolve the token to use for HuggingFace requests, in the same order
/// the Python client checks: `HF_TOKEN`, then the legacy
/// `HUGGING_FACE_HUB_TOKEN`, then the on-disk token file written by
/// [`login`].
///
/// Resolved on every call, in the process that makes the request: for
/// `llmman pull` that is the daemon, so the env vars are the daemon's.
/// A `llmman login hf.co` made after it started is picked up only when no
/// nonblank env var is set there and both resolve the same token file.
pub fn token() -> Option<String> {
    let (env, home) = process_env();
    token_from(env, home)
}

/// [`token`] with the environment and home directory injected, so the
/// whole resolution (env vars, then the token file, then the legacy
/// file) can be tested without touching the process environment. A
/// variable that is not valid Unicode counts as unset for the token
/// variables, as with `std::env::var`.
fn token_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Option<String> {
    resolve_token(
        |var| env(var).and_then(|v| v.into_string().ok()),
        || {
            read_token_file(
                &token_path_from(&env, home.clone()),
                legacy_token_path_from(&env, home).as_deref(),
            )
        },
    )
}

/// [`token`] with the environment and the token file injected, so its
/// order can be tested without touching the process environment.
fn resolve_token(
    env: impl Fn(&str) -> Option<String>,
    file: impl FnOnce() -> Option<String>,
) -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Some(t) = env(var) {
            let t = t.trim().to_string();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    file()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// The token in this process's environment only, which a command forwards to
/// the daemon.
pub fn env_token() -> Option<String> {
    resolve_token(|var| std::env::var(var).ok(), || None)
}

/// A token given with a command or request, for that pull only. `Debug`
/// redacts it, so no struct holding it can leak it.
#[derive(Clone, Deserialize)]
#[serde(transparent)]
pub struct RequestToken(String);

impl RequestToken {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for RequestToken {
    fn from(token: String) -> Self {
        Self(token)
    }
}

impl std::str::FromStr for RequestToken {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(s.to_string().into())
    }
}

impl std::fmt::Debug for RequestToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RequestToken(<redacted>)")
    }
}

/// The token one pull or transfer sends to the Hub: a nonblank request token,
/// else [`token`]. It also remembers which, for the 401/403 hint.
pub(crate) struct PullToken {
    value: Option<String>,
    from_request: bool,
}

impl PullToken {
    pub(crate) fn resolve(request: Option<&str>) -> Self {
        Self::resolve_with(request, token)
    }

    fn resolve_with(request: Option<&str>, stored: impl FnOnce() -> Option<String>) -> Self {
        let given = request
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string);
        let from_request = given.is_some();
        Self {
            value: given.or_else(stored),
            from_request,
        }
    }

    pub(crate) fn as_deref(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// `err` with a hint when the Hub answered 401 or 403: whether a token was
    /// sent and from where, never the token.
    pub(crate) fn explain(&self, err: anyhow::Error) -> anyhow::Error {
        let denied = err
            .chain()
            .filter_map(|e| e.downcast_ref::<client::HttpStatusError>())
            .map(|e| e.status)
            .find(|s| matches!(s, 401 | 403));
        match denied {
            Some(status) => err.context(self.denied_hint(status)),
            None => err,
        }
    }

    fn denied_hint(&self, status: u16) -> String {
        const HOW: &str = "pass one with --hf-token or --hf-token-file, set HF_TOKEN in the \
                           environment of the command, run `llmman login hf.co`, or fill in the \
                           Hugging Face token field in the Web UI";
        match (&self.value, self.from_request) {
            (None, _) => format!(
                "Hugging Face answered {status} and no token was sent: the repository is gated \
                 or private (or does not exist); {HOW}"
            ),
            (Some(_), true) => format!(
                "Hugging Face answered {status} to the token given with this request: it may be \
                 invalid, or its account may lack access to this gated or private repository"
            ),
            (Some(_), false) => format!(
                "Hugging Face answered {status} to the token taken from HF_TOKEN or `llmman \
                 login hf.co`: it may be invalid, or its account may lack access to this gated \
                 or private repository; to use another, {HOW}"
            ),
        }
    }
}

#[derive(Deserialize)]
struct WhoAmI {
    name: Option<String>,
}

/// Validate `token` against `GET {endpoint}/api/whoami-v2` and return the
/// username on success.
pub fn whoami(token: &str) -> Result<String> {
    let client = crate::auth::trusted_blocking_client()?
        .timeout(Duration::from_secs(30))
        .build()
        .context("build http client")?;
    let resp = client
        .get(format!("{}/api/whoami-v2", endpoint()))
        .header("authorization", format!("Bearer {token}"))
        .send()
        .context("request whoami-v2")?;

    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED {
        anyhow::bail!("invalid user token");
    }
    if !status.is_success() {
        let body = resp.text().unwrap_or_default();
        anyhow::bail!("whoami-v2 returned {status}: {body}");
    }
    let info: WhoAmI = resp.json().context("parse whoami-v2 response")?;
    info.name
        .ok_or_else(|| anyhow!("whoami-v2 response missing \"name\""))
}

/// Validate `token` via [`whoami`], then persist it as the active token.
pub fn login(token: &str) -> Result<String> {
    let username = whoami(token)?;
    let path = token_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    // Create with mode 0600 from the start on unix, not write-then-chmod:
    // the latter leaves the token world-readable for the brief window
    // between the two calls.
    #[cfg(unix)]
    {
        use std::io::Write as _;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)
            .and_then(|mut f| {
                // `mode(0o600)` only applies when this call creates the
                // file — an already-existing one (from a previous run,
                // or from huggingface_hub itself) keeps whatever
                // permissions it already had otherwise.
                f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
                f.write_all(token.trim().as_bytes())
            })
            .with_context(|| format!("write {}", path.display()))?;
    }
    #[cfg(not(unix))]
    std::fs::write(&path, token.trim()).with_context(|| format!("write {}", path.display()))?;
    Ok(username)
}

/// Remove the stored active token, if present, and the pre-#736 one
/// [`token`] would otherwise fall back to (see [`legacy_token_path`]).
pub fn logout() -> Result<()> {
    for path in std::iter::once(token_path()).chain(legacy_token_path()) {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).context(format!("remove {}", path.display())),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Host/ref classification — the single decision point for which of
// llmman's three pull/transfer implementations owns a reference. The Go
// shim used to re-derive this for itself on the other side of the FFI
// boundary, at the cost of a second /v2/ probe per pull; go-shim/
// classify.go is what is left of that, and it now only rejects what
// should never have reached it.
// ---------------------------------------------------------------------------

fn is_known_oci_host(host: &str) -> bool {
    matches!(
        host,
        "ghcr.io"
            | "docker.io"
            | "index.docker.io"
            | "registry-1.docker.io"
            | "quay.io"
            | "gcr.io"
            | "mcr.microsoft.com"
            | "public.ecr.aws"
    )
}

/// Unlike [`is_hf_host`] (login/logout routing), this includes
/// `modelscope.cn`: llmman's plain HF-API-shaped pull/transfer path
/// (`pull`/`transfer` modules, endpoint-parameterized) already works
/// against ModelScope's HF-compatible API surface when given as a bare
/// host, no separate implementation needed — only the explicit `ms://`
/// scheme uses ModelScope's own dedicated (non-HF-compatible) API.
pub(crate) fn is_known_hf_host(host: &str) -> bool {
    matches!(host, "hf.co" | "huggingface.co" | "modelscope.cn")
}

/// Probes `/v2/` over HTTPS and plain HTTP concurrently (insecure local
/// registries only answer on HTTP). True once either answer has
/// `Docker-Distribution-Api-Version` or a bare `401` with `WWW-Authenticate`.
///
/// Registries are remembered for the process; other hosts are re-probed, as
/// they may only have been unreachable.
async fn is_oci_registry(host: &str) -> bool {
    static FOUND: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    let found = FOUND.get_or_init(Default::default);
    if found.lock().is_ok_and(|set| set.contains(host)) {
        return true;
    }
    let https = tokio::spawn(probe_registry(host.to_string(), "https"));
    let http = tokio::spawn(probe_registry(host.to_string(), "http"));
    tokio::pin!(https, http);
    let (mut https_open, mut http_open) = (true, true);
    let mut is_registry = false;
    while https_open || http_open {
        tokio::select! {
            r = &mut https, if https_open => {
                https_open = false;
                is_registry = r.unwrap_or(false);
            }
            r = &mut http, if http_open => {
                http_open = false;
                is_registry = r.unwrap_or(false);
            }
        }
        if is_registry {
            break;
        }
    }
    if is_registry {
        if let Ok(mut set) = found.lock() {
            set.insert(host.to_string());
        }
    }
    is_registry
}

/// One probe of [`is_oci_registry`] over `scheme`; plain HTTP skips loading the OS trust store.
async fn probe_registry(host: String, scheme: &'static str) -> bool {
    let Ok(builder) = crate::auth::trusted_client() else {
        return false;
    };
    let builder = if scheme == "http" {
        builder.tls_built_in_root_certs(false)
    } else {
        builder
    };
    let Ok(client) = builder.timeout(Duration::from_secs(5)).build() else {
        return false;
    };
    let Ok(resp) = client
        .get(format!("{scheme}://{host}/v2/"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    else {
        return false;
    };
    let headers = resp.headers();
    headers.contains_key("docker-distribution-api-version")
        || (resp.status() == reqwest::StatusCode::UNAUTHORIZED
            && headers.contains_key("www-authenticate"))
}

/// Reports whether `host` should be treated as an OCI Distribution
/// registry (true) or a HuggingFace-compatible host (false): known-host
/// shortcuts first, then a live `/v2/` probe as the fallback.
///
/// A host `llmman.conf` configures mirrors for counts as known: only an
/// OCI registry has them, and the point of a mirror is to keep pulls
/// working when the registry itself is slow or unreachable — which is
/// exactly when the probe of *it* would fail and misfile the reference
/// as HuggingFace before the mirror ever got a chance.
pub async fn is_oci_host(host: &str) -> bool {
    if is_known_hf_host(host) {
        return false;
    }
    if is_known_oci_host(host) || crate::config::has_registry_mirrors(host) {
        return true;
    }
    is_oci_registry(host).await
}

/// Which of llmman's three pull/transfer implementations owns a given
/// reference.
pub enum ClassifiedRef {
    /// A bare "host/owner/repo[:tag][@revision]" ref (`hf://`/
    /// `huggingface://` prefix already stripped, if present) whose host is
    /// HuggingFace-compatible — handled by [`pull`]/[`transfer`].
    Hf(String),
    /// One of the `ms://`/`ngc://`/`s3://`/`gs://`/BitTorrent/local-path sources —
    /// handled by [`crate::sources`], verbatim (none of those reference
    /// forms is tag-normalized).
    Source(String),
    /// An actual OCI Distribution registry, normalized (`:latest`
    /// defaulted in) — the only kind still handled by the Go shim,
    /// which takes either spelling since it applies the same rule.
    ///
    /// Not a progress key: the shim tracks byte progress under the
    /// literal string it is handed, so a caller that also polls
    /// `ffi::progress` must pass `ffi::pull` the reference it polls
    /// with. See `cmd::serve`'s `ffi_pull_ref`.
    Other(String),
}

/// Classifies `reference` the way `pullToLayout`'s `classifyPullRef` used
/// to on the Go side — now the single decision point `cmd::pull`/
/// `cmd::resolve`/`cmd::serve`/`cmd::transfer` all use to pick between
/// this module's native path and the Go shim's.
pub async fn classify(reference: &str) -> ClassifiedRef {
    for prefix in ["hf://", "huggingface://"] {
        if let Some(rest) = reference.strip_prefix(prefix) {
            // "hf://owner/repo[:tag]" has no host; parse_hf_ref always
            // needs one.
            let host_less = rest.split('/').filter(|s| !s.is_empty()).count() == 2;
            return ClassifiedRef::Hf(if host_less {
                format!("huggingface.co/{rest}")
            } else {
                rest.to_string()
            });
        }
    }
    // ms://, ngc://, s3://, gs://, magnet:/torrent:// and https .torrent
    // references, and any local path (starting with "/") are now native
    // too — see `crate::sources`, which owns exactly the set
    // `sources::handles` names.
    if crate::sources::handles(reference) {
        return ClassifiedRef::Source(reference.to_string());
    }
    // Any *other* scheme is left verbatim for the Go shim to fail on
    // with its own message, rather than being tag-normalized into
    // something that looks like a registry reference here first.
    if reference.contains("://") || reference.starts_with('/') {
        return ClassifiedRef::Other(reference.to_string());
    }

    let normalized = crate::storage::default_tag(reference);
    let host = normalized.split('/').next().unwrap_or(&normalized);
    if !is_oci_host(host).await {
        ClassifiedRef::Hf(normalized)
    } else {
        ClassifiedRef::Other(normalized)
    }
}

/// The HuggingFace API base URL for `host` — mirrors `hfEndpoint`,
/// honoring `MODEL_ENDPOINT`/`HF_ENDPOINT` env var overrides.
pub fn hf_endpoint(host: &str) -> String {
    hf_endpoint_from(|var| std::env::var_os(var), host)
}

/// A file of a Hugging Face repository resolved to a commit: the text
/// encoder or a sidecar a diffusion model takes from another repository.
pub struct RepoFile {
    pub endpoint: String,
    pub owner: String,
    pub repo: String,
    pub commit: String,
    pub file: api::HfFile,
}

/// Resolves `reference` (`owner/repo[:tag]`) on `host` and picks one of its
/// files with `pick(files, tag)`; `what` names the file in errors.
pub async fn resolve_repo_file(
    client: &reqwest::Client,
    host: &str,
    reference: &str,
    token: Option<&str>,
    what: &str,
    pick: impl FnOnce(&[api::HfFile], &str) -> anyhow::Result<api::HfFile>,
) -> anyhow::Result<RepoFile> {
    use anyhow::Context;
    let api::HfRef {
        owner,
        repo,
        tag,
        revision,
        ..
    } = api::parse_hf_ref(&format!("{host}/{reference}"))?;
    if revision.is_some() {
        anyhow::bail!("{what} {reference}: a revision is not supported here");
    }
    let endpoint = hf_endpoint(host);
    let info = api::fetch_model_info(client, &endpoint, &owner, &repo, token)
        .await
        .with_context(|| format!("{what} {reference}"))?;
    let commit = info.commit().to_string();
    let files = api::fetch_files(client, &endpoint, &owner, &repo, &commit, token)
        .await
        .with_context(|| format!("{what} {reference}"))?;
    let file = pick(&files, &tag).with_context(|| format!("{what} {reference}"))?;
    Ok(RepoFile {
        endpoint,
        owner,
        repo,
        commit,
        file,
    })
}

/// A diffusion model's text encoder: the one GGUF of `reference`.
pub async fn resolve_text_encoder(
    client: &reqwest::Client,
    host: &str,
    reference: &str,
    token: Option<&str>,
) -> anyhow::Result<RepoFile> {
    resolve_repo_file(
        client,
        host,
        reference,
        token,
        "text encoder",
        |files, tag| match <[api::HfFile; 1]>::try_from(api::select_gguf(files, tag)?) {
            Ok([f]) => Ok(f),
            Err(_) => anyhow::bail!("split GGUFs are not supported"),
        },
    )
    .await
}

/// `path` in the repository `from` (`owner/repo`), a sidecar with `role`.
pub async fn resolve_external(
    client: &reqwest::Client,
    host: &str,
    from: &str,
    path: &str,
    role: &str,
    token: Option<&str>,
) -> anyhow::Result<RepoFile> {
    resolve_repo_file(client, host, from, token, role, |files, _| {
        files
            .iter()
            .find(|f| f.kind == "file" && f.path == path)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("no {path}"))
    })
    .await
}

/// [`hf_endpoint`] with the environment injected.
fn hf_endpoint_from(env: impl Fn(&str) -> Option<std::ffi::OsString>, host: &str) -> String {
    match endpoint_override(env, &["MODEL_ENDPOINT", "HF_ENDPOINT"]) {
        Some(base) => format!("{base}/"),
        None if host == "hf.co" => "https://huggingface.co/".to_string(),
        None => format!("https://{host}/"),
    }
}

/// `[pull] pickle` / `LLMMAN_PULL_PICKLE`, see [`crate::config::pull_pickle`].
pub(crate) fn pickle_policy() -> Result<crate::config::PicklePolicy> {
    crate::config::pull_pickle().map_err(|e| anyhow!(e))
}

/// Sent by every download and metadata client: ModelScope's CDN answers a
/// request without a `User-Agent` with 403.
const USER_AGENT: &str = concat!("llmman/", env!("CARGO_PKG_VERSION"));

/// The HTTP client used for HuggingFace metadata requests (model info,
/// file listing, HEAD digest probes) — a short total timeout suffices
/// since these responses are small. Shared with `crate::sources`, whose
/// own listing APIs (ModelScope, NGC, GCS) have the same shape.
pub(crate) fn api_client() -> Result<reqwest::Client> {
    api_client_builder()?.build().context("build HF API client")
}

/// [`api_client`] before it is built, for a caller that adds a setting.
pub(crate) fn api_client_builder() -> Result<reqwest::ClientBuilder> {
    Ok(crate::auth::trusted_client()?
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(120)))
}

/// The HTTP client used for actually downloading HuggingFace file
/// content: no *total* deadline, so a large file can take as long as it
/// needs, but `read_timeout` still times out an individual read that
/// stalls, and `connect_timeout` a stalled connection attempt. Shared
/// with `crate::sources` — a ModelScope/NGC/GCS weight file needs the
/// same "no total deadline, but do notice a stalled read" treatment.
///
/// HTTP/1.1 only: concurrent bodies must not share an HTTP/2 connection, where
/// a body whose consumer is blocked holds flow-control window the others need.
pub(crate) fn download_client() -> Result<reqwest::Client> {
    crate::auth::trusted_client()?
        .user_agent(USER_AGENT)
        .http1_only()
        .connect_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .build()
        .context("build HF download client")
}

/// The client [`download::head_metadata`] needs: redirects disabled (see
/// its own doc comment for why), shared across a whole pull/transfer
/// rather than rebuilt per file so repeated HEAD requests to the same
/// host can reuse a connection.
pub(crate) fn head_client() -> Result<reqwest::Client> {
    crate::auth::trusted_client()?
        .user_agent(USER_AGENT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .context("build no-redirect HTTP client")
}

/// A mock Hub for tests: each exact `path` answers its body, anything else
/// is a 404. Returns the endpoint and every path asked.
#[cfg(test)]
pub(crate) async fn mock_routes(
    routes: Vec<(String, Vec<u8>)>,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = seen.clone();
    let app = axum::Router::new().fallback(move |uri: axum::http::Uri| {
        let body = routes.iter().find(|(path, _)| path == uri.path());
        log.lock().unwrap().push(uri.path().to_string());
        let reply = match body {
            Some((_, body)) => (axum::http::StatusCode::OK, body.clone()),
            None => (axum::http::StatusCode::NOT_FOUND, Vec::new()),
        };
        async move { reply }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (endpoint, seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_hf_host_matches_known_hosts_case_insensitively() {
        assert!(is_hf_host("hf.co"));
        assert!(is_hf_host("HuggingFace.co"));
        assert!(is_hf_host("https://huggingface.co"));
        assert!(is_hf_host("www.huggingface.co"));
        assert!(!is_hf_host("registry.example.com"));
        assert!(!is_hf_host("docker.io"));
        assert!(!is_hf_host("modelscope.cn"));
    }

    #[test]
    fn parse_max_transfer_streams_defaults_to_four_on_unset_or_unparseable() {
        assert_eq!(parse_max_transfer_streams(None), 4);
        assert_eq!(parse_max_transfer_streams(Some("")), 4);
        assert_eq!(parse_max_transfer_streams(Some("garbage")), 4);
        assert_eq!(parse_max_transfer_streams(Some("8")), 8);
        assert_eq!(parse_max_transfer_streams(Some(" 2 ")), 2);
    }

    #[test]
    fn parse_max_transfer_streams_clamps_an_explicit_zero_to_one() {
        // Matches Ollama's own max(1, ...) — an explicit 0 means
        // "minimize concurrency", not "same as unset".
        assert_eq!(parse_max_transfer_streams(Some("0")), 1);
    }

    #[test]
    fn hf_home_follows_huggingface_hub_defaults() {
        let home = || Some(PathBuf::from("/home/u"));
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |var: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == var)
                    .map(|(_, v)| std::ffi::OsString::from(v))
            }
        };
        // (environment, expected HF home)
        let cases: &[(&'static [(&'static str, &'static str)], &str)] = &[
            (&[], "/home/u/.cache/huggingface"),
            (&[("XDG_CACHE_HOME", "/x")], "/x/huggingface"),
            (&[("HF_HOME", "/h"), ("XDG_CACHE_HOME", "/x")], "/h"),
            // Empty counts as unset at each step.
            (
                &[("HF_HOME", ""), ("XDG_CACHE_HOME", "/x")],
                "/x/huggingface",
            ),
            (&[("XDG_CACHE_HOME", "")], "/home/u/.cache/huggingface"),
        ];
        for (pairs, expected) in cases {
            assert_eq!(
                hf_home_from(env(pairs), home()),
                PathBuf::from(expected),
                "env {pairs:?}"
            );
        }
    }

    #[test]
    fn legacy_token_path_only_when_xdg_cache_home_moved_the_default() {
        let home = || Some(PathBuf::from("/home/u"));
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |var: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == var)
                    .map(|(_, v)| std::ffi::OsString::from(v))
            }
        };
        type Env = &'static [(&'static str, &'static str)];
        let legacy = Some("/home/u/.cache/huggingface/token");
        // (environment, expected legacy path)
        let cases: &[(Env, Option<&str>)] = &[
            (&[], None),
            (&[("XDG_CACHE_HOME", "/x")], legacy),
            (&[("XDG_CACHE_HOME", "/home/u/.cache")], None),
            (&[("XDG_CACHE_HOME", "")], None),
            (&[("HF_HOME", "/h"), ("XDG_CACHE_HOME", "/x")], None),
            (&[("HF_TOKEN_PATH", "/t"), ("XDG_CACHE_HOME", "/x")], None),
            // Empty counts as unset, as in token_path.
            (&[("HF_HOME", ""), ("XDG_CACHE_HOME", "/x")], legacy),
        ];
        for (pairs, expected) in cases {
            assert_eq!(
                legacy_token_path_from(env(pairs), home()),
                expected.map(PathBuf::from),
                "env {pairs:?}"
            );
        }
    }

    #[test]
    fn read_token_file_falls_back_only_when_the_file_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let current = dir.path().join("current");
        let legacy = dir.path().join("legacy");
        std::fs::write(&legacy, "hf_old").unwrap();

        assert_eq!(
            read_token_file(&current, Some(&legacy)).as_deref(),
            Some("hf_old")
        );
        assert_eq!(read_token_file(&current, None), None);

        std::fs::write(&current, "hf_new").unwrap();
        assert_eq!(
            read_token_file(&current, Some(&legacy)).as_deref(),
            Some("hf_new")
        );
        // An existing but blank file is not skipped over: resolve_token
        // then finds no token, as before.
        std::fs::write(&current, "").unwrap();
        assert_eq!(
            read_token_file(&current, Some(&legacy)).as_deref(),
            Some("")
        );
    }

    #[test]
    fn read_token_file_does_not_fall_back_when_the_path_cannot_be_read() {
        // A directory at the token path fails with an error other than
        // NotFound, so the legacy file is not read in its place.
        let dir = tempfile::tempdir().unwrap();
        let current = dir.path().join("current");
        let legacy = dir.path().join("legacy");
        std::fs::create_dir(&current).unwrap();
        std::fs::write(&legacy, "hf_old").unwrap();
        assert_eq!(read_token_file(&current, Some(&legacy)), None);
    }

    #[test]
    fn token_resolves_env_then_token_file_then_legacy_file() {
        let home = tempfile::tempdir().unwrap();
        let xdg = home.path().join("xdg");
        let legacy = home.path().join(".cache/huggingface/token");
        let current = xdg.join("huggingface/token");
        let env = |pairs: Vec<(&'static str, std::ffi::OsString)>| {
            move |var: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == var)
                    .map(|(_, v)| v.clone())
            }
        };
        let token = |pairs: Vec<(&'static str, std::ffi::OsString)>| {
            token_from(env(pairs), Some(home.path().to_path_buf()))
        };
        let xdg_only = || vec![("XDG_CACHE_HOME", xdg.clone().into_os_string())];

        // Nothing on disk, only XDG_CACHE_HOME set.
        assert_eq!(token(xdg_only()), None);

        // XDG_CACHE_HOME moved the default: the pre-#736 file is read
        // while the current one does not exist.
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(&legacy, "hf_old\n").unwrap();
        assert_eq!(token(xdg_only()).as_deref(), Some("hf_old"));
        // HF_HOME set: no legacy fallback.
        let hf_home = home.path().join("hf");
        assert_eq!(
            token(vec![
                ("HF_HOME", hf_home.into_os_string()),
                ("XDG_CACHE_HOME", xdg.clone().into_os_string()),
            ]),
            None
        );

        // Once the current file exists, it wins over the legacy one.
        std::fs::create_dir_all(current.parent().unwrap()).unwrap();
        std::fs::write(&current, "hf_new").unwrap();
        assert_eq!(token(xdg_only()).as_deref(), Some("hf_new"));

        // HF_TOKEN_PATH points elsewhere.
        let elsewhere = home.path().join("elsewhere");
        std::fs::write(&elsewhere, "hf_path").unwrap();
        assert_eq!(
            token(vec![("HF_TOKEN_PATH", elsewhere.clone().into_os_string())]).as_deref(),
            Some("hf_path")
        );

        // HF_TOKEN_PATH wins over a simultaneously set HF_HOME.
        let both = home.path().join("both");
        std::fs::create_dir_all(&both).unwrap();
        std::fs::write(both.join("token"), "hf_home").unwrap();
        assert_eq!(
            token(vec![
                ("HF_TOKEN_PATH", elsewhere.into_os_string()),
                ("HF_HOME", both.into_os_string()),
            ])
            .as_deref(),
            Some("hf_path")
        );

        // A nonblank HF_TOKEN wins over every file.
        let mut pairs = xdg_only();
        pairs.push(("HF_TOKEN", " hf_env ".into()));
        assert_eq!(token(pairs).as_deref(), Some("hf_env"));
    }

    #[cfg(unix)]
    #[test]
    fn token_from_treats_a_non_unicode_env_var_as_unset() {
        use std::os::unix::ffi::OsStringExt;
        let home = tempfile::tempdir().unwrap();
        let invalid = std::ffi::OsString::from_vec(vec![0xff]);
        let token = token_from(
            |var| match var {
                "HF_TOKEN" => Some(invalid.clone()),
                "HUGGING_FACE_HUB_TOKEN" => Some("hf_legacy".into()),
                _ => None,
            },
            Some(home.path().to_path_buf()),
        );
        assert_eq!(token.as_deref(), Some("hf_legacy"));
    }

    #[test]
    fn resolve_token_prefers_hf_token_then_legacy_var_then_file() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |var| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == var)
                    .map(|(_, v)| v.to_string())
            }
        }
        fn file(s: Option<&str>) -> impl FnOnce() -> Option<String> + '_ {
            move || s.map(str::to_string)
        }
        // (environment, token file, expected token)
        type Case<'a> = (&'a [(&'a str, &'a str)], Option<&'a str>, Option<&'a str>);
        let cases: &[Case] = &[
            (&[], None, None),
            (&[], Some("hf_file\n"), Some("hf_file")),
            (&[], Some(" \n"), None),
            (&[("HF_TOKEN", " hf_env ")], Some("hf_file"), Some("hf_env")),
            (
                &[
                    ("HF_TOKEN", "hf_env"),
                    ("HUGGING_FACE_HUB_TOKEN", "hf_legacy"),
                ],
                None,
                Some("hf_env"),
            ),
            (
                &[("HUGGING_FACE_HUB_TOKEN", "hf_legacy")],
                Some("hf_file"),
                Some("hf_legacy"),
            ),
            // A set-but-blank variable falls through rather than
            // shadowing the next source.
            (
                &[("HF_TOKEN", ""), ("HUGGING_FACE_HUB_TOKEN", "hf_legacy")],
                None,
                Some("hf_legacy"),
            ),
            (&[("HF_TOKEN", "  ")], Some("hf_file"), Some("hf_file")),
        ];
        for (pairs, on_disk, expected) in cases {
            assert_eq!(
                resolve_token(env(pairs), file(*on_disk)).as_deref(),
                *expected,
                "env {pairs:?}, file {on_disk:?}"
            );
        }
    }

    #[test]
    fn a_request_token_beats_the_environment_and_the_file_for_that_pull_only() {
        let stored = || resolve_token(|_| Some("hf_env".to_string()), || Some("hf_file".into()));
        assert_eq!(stored().as_deref(), Some("hf_env"));
        let given = PullToken::resolve_with(Some(" hf_request \n"), stored);
        assert_eq!(given.as_deref(), Some("hf_request"));
        for blank in [None, Some(""), Some("  \n")] {
            let t = PullToken::resolve_with(blank, stored);
            assert_eq!(t.as_deref(), Some("hf_env"), "{blank:?}");
        }
        assert_eq!(PullToken::resolve_with(None, || None).as_deref(), None);
    }

    #[test]
    fn a_denied_pull_says_whether_a_token_was_sent_and_never_shows_it() {
        let denied = |status| {
            anyhow::Error::new(client::HttpStatusError::new(
                "GET x",
                status,
                &reqwest::header::HeaderMap::new(),
            ))
        };
        let none = PullToken::resolve_with(None, || None);
        let shown = format!("{:#}", none.explain(denied(401)));
        assert!(
            shown.contains("no token was sent") && shown.contains("gated or private"),
            "{shown}"
        );
        for way in [
            "--hf-token",
            "--hf-token-file",
            "HF_TOKEN",
            "llmman login hf.co",
            "Web UI",
        ] {
            assert!(shown.contains(way), "{way}: {shown}");
        }
        let request = PullToken::resolve_with(Some("hf_secret_request"), || None);
        let shown = format!("{:#}", request.explain(denied(403)));
        assert!(
            shown.contains("403") && shown.contains("token given with this request"),
            "{shown}"
        );
        let stored = PullToken::resolve_with(None, || Some("hf_secret_stored".to_string()));
        let shown = format!("{:#}", stored.explain(denied(401)));
        assert!(
            shown.contains("HF_TOKEN or `llmman login hf.co`"),
            "{shown}"
        );
        assert!(!shown.contains("hf_secret"), "{shown}");
        let other = format!("{:#}", none.explain(denied(500)));
        assert_eq!(other, "GET x: HTTP 500");
    }

    #[test]
    fn the_env_token_ignores_the_token_file() {
        let env = |var: &str| (var == "HUGGING_FACE_HUB_TOKEN").then(|| "hf_legacy".to_string());
        assert_eq!(resolve_token(env, || None).as_deref(), Some("hf_legacy"));
        assert_eq!(resolve_token(|_| None, || None), None);
    }

    #[test]
    fn resolve_token_reads_the_file_only_when_no_env_var_is_set() {
        let read = std::cell::Cell::new(false);
        let token = resolve_token(
            |var| (var == "HF_TOKEN").then(|| "hf_env".to_string()),
            || {
                read.set(true);
                Some("hf_file".to_string())
            },
        );
        assert_eq!(token.as_deref(), Some("hf_env"));
        assert!(
            !read.get(),
            "the token file was read although HF_TOKEN was set"
        );
    }

    #[test]
    fn is_known_hf_host_includes_modelscope() {
        assert!(is_known_hf_host("modelscope.cn"));
        assert!(is_known_hf_host("huggingface.co"));
        assert!(!is_known_hf_host("docker.io"));
    }

    #[test]
    fn is_known_oci_host_matches_the_usual_registries() {
        assert!(is_known_oci_host("docker.io"));
        assert!(is_known_oci_host("ghcr.io"));
        assert!(!is_known_oci_host("huggingface.co"));
    }

    /// A server replying `response` (a full HTTP reply) to every connection, and counting them.
    async fn canned_server(
        response: &'static str,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap().to_string();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = hits.clone();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    if stream.read(&mut buf).await.unwrap_or(0) > 0 && buf.starts_with(b"GET ") {
                        let _ = stream.write_all(response.as_bytes()).await;
                    }
                });
            }
        });
        (host, hits)
    }

    #[tokio::test]
    async fn a_registry_that_only_speaks_plain_http_is_found_and_remembered() {
        let (host, hits) = canned_server(
            "HTTP/1.1 200 OK\r\nDocker-Distribution-Api-Version: registry/2.0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(is_oci_registry(&host).await);
        let after_first = hits.load(std::sync::atomic::Ordering::SeqCst);
        assert!(after_first >= 1);
        assert!(is_oci_registry(&host).await);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), after_first);
    }

    #[tokio::test]
    async fn a_host_that_is_not_a_registry_is_not_one_and_is_asked_again() {
        let (host, hits) = canned_server(
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(!is_oci_registry(&host).await);
        let after_first = hits.load(std::sync::atomic::Ordering::SeqCst);
        assert!(!is_oci_registry(&host).await);
        assert!(hits.load(std::sync::atomic::Ordering::SeqCst) > after_first);
    }

    #[tokio::test]
    async fn a_registry_answering_with_a_bare_challenge_counts() {
        let (host, _) = canned_server(
            "HTTP/1.1 401 Unauthorized\r\nWww-Authenticate: Bearer realm=\"https://auth.example/token\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(is_oci_registry(&host).await);
    }

    #[tokio::test]
    async fn classify_strips_hf_scheme_prefixes_and_defaults_the_host() {
        match classify("hf://owner/repo:tag").await {
            ClassifiedRef::Hf(r) => assert_eq!(r, "huggingface.co/owner/repo:tag"),
            _ => panic!("expected Hf"),
        }
        match classify("huggingface://owner/repo").await {
            ClassifiedRef::Hf(r) => assert_eq!(r, "huggingface.co/owner/repo"),
            _ => panic!("expected Hf"),
        }
    }

    #[tokio::test]
    async fn classify_leaves_an_explicit_host_after_the_hf_scheme_alone() {
        match classify("hf://modelscope.cn/owner/repo").await {
            ClassifiedRef::Hf(r) => assert_eq!(r, "modelscope.cn/owner/repo"),
            _ => panic!("expected Hf"),
        }
    }

    #[tokio::test]
    async fn classify_routes_every_uri_scheme_source_and_local_path_to_sources() {
        for r in [
            "ms://owner/repo",
            "modelscope://owner/repo",
            "ngc://org/team/model",
            "s3://bucket/key",
            "gs://bucket/key",
            "/abs/path",
        ] {
            match classify(r).await {
                ClassifiedRef::Source(got) => assert_eq!(got, r),
                _ => panic!("expected Source for {r}"),
            }
        }
    }

    /// A scheme nothing implements must reach the Go shim verbatim, so
    /// its error names what the user actually typed — not a `:latest`-
    /// normalized rewrite of it.
    #[tokio::test]
    async fn classify_leaves_an_unknown_scheme_alone() {
        match classify("wat://owner/repo").await {
            ClassifiedRef::Other(got) => assert_eq!(got, "wat://owner/repo"),
            _ => panic!("expected Other"),
        }
    }

    #[tokio::test]
    async fn classify_treats_a_known_registry_host_as_other() {
        match classify("docker.io/library/alpine").await {
            ClassifiedRef::Other(got) => assert_eq!(got, "docker.io/library/alpine:latest"),
            _ => panic!("expected Other"),
        }
    }

    #[tokio::test]
    async fn classify_treats_a_bare_hf_host_as_hf() {
        match classify("huggingface.co/owner/repo").await {
            ClassifiedRef::Hf(got) => assert_eq!(got, "huggingface.co/owner/repo:latest"),
            _ => panic!("expected Hf"),
        }
    }

    #[test]
    fn endpoint_defaults_to_huggingface_and_drops_trailing_slashes() {
        let env = |value: Option<&'static str>| {
            move |var: &str| match var {
                "HF_ENDPOINT" => value.map(std::ffi::OsString::from),
                _ => None,
            }
        };
        assert_eq!(endpoint_from(env(None)), "https://huggingface.co");
        assert_eq!(endpoint_from(env(Some(""))), "https://huggingface.co");
        assert_eq!(
            endpoint_from(env(Some("https://hf-mirror.example/"))),
            "https://hf-mirror.example"
        );
        assert_eq!(
            endpoint_from(env(Some("https://hf-mirror.example//"))),
            "https://hf-mirror.example"
        );
    }

    #[cfg(unix)]
    #[test]
    fn endpoint_from_treats_a_non_unicode_env_var_as_unset() {
        use std::os::unix::ffi::OsStringExt;
        let invalid = std::ffi::OsString::from_vec(vec![0xff]);
        let endpoint = endpoint_from(|var| (var == "HF_ENDPOINT").then(|| invalid.clone()));
        assert_eq!(endpoint, "https://huggingface.co");
    }

    #[test]
    fn hf_endpoint_defaults_hf_co_to_the_canonical_huggingface_domain() {
        assert_eq!(
            hf_endpoint_from(|_| None, "hf.co"),
            "https://huggingface.co/"
        );
    }

    #[test]
    fn hf_endpoint_uses_the_host_verbatim_otherwise() {
        assert_eq!(
            hf_endpoint_from(|_| None, "modelscope.cn"),
            "https://modelscope.cn/"
        );
    }

    #[test]
    fn hf_endpoint_prefers_model_endpoint_then_hf_endpoint_with_one_trailing_slash() {
        let env = |model: Option<&'static str>, hf: Option<&'static str>| {
            move |var: &str| match var {
                "MODEL_ENDPOINT" => model.map(std::ffi::OsString::from),
                "HF_ENDPOINT" => hf.map(std::ffi::OsString::from),
                _ => None,
            }
        };
        assert_eq!(
            hf_endpoint_from(
                env(Some("https://model.example//"), Some("https://hf.example")),
                "hf.co"
            ),
            "https://model.example/"
        );
        assert_eq!(
            hf_endpoint_from(env(Some(""), Some("https://hf.example")), "modelscope.cn"),
            "https://hf.example/"
        );
        assert_eq!(
            hf_endpoint_from(env(None, Some("https://hf.example/")), "modelscope.cn"),
            "https://hf.example/"
        );
        assert_eq!(
            hf_endpoint_from(env(Some(""), Some("")), "hf.co"),
            "https://huggingface.co/"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hf_endpoint_from_skips_a_non_unicode_model_endpoint() {
        use std::os::unix::ffi::OsStringExt;
        let invalid = std::ffi::OsString::from_vec(vec![0xff]);
        let endpoint = hf_endpoint_from(
            |var| match var {
                "MODEL_ENDPOINT" => Some(invalid.clone()),
                "HF_ENDPOINT" => Some("https://hf.example".into()),
                _ => None,
            },
            "hf.co",
        );
        assert_eq!(endpoint, "https://hf.example/");
    }
}
