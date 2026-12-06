//! What the provider catalog needs a daemon for: the models.dev fetch and its
//! on-disk cache, and resolving a provider's credential from the environment,
//! `llmman.conf`, the credential store and the cloud chains. The catalog's
//! types and parsing, which need none of that, are in the parent module.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use anyhow::Context;

use super::*;

/// Where the catalog is fetched from.
const CATALOG_URL: &str = "https://models.dev/api.json";

/// Cache filename under [`crate::default_cache`].
const CACHE_FILE: &str = "models-dev.json";

/// How long a cached catalog is served without re-fetching. Long,
/// deliberately: the provider list moves in days, while a fetch on every
/// `llmman launch` would put a network round-trip in front of an
/// otherwise instant command.
pub(super) const CACHE_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// Bounded so a hung models.dev can't wedge `llmman launch`; a failed
/// fetch falls back to any cached copy, however stale.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);

impl Provider {
    /// This provider's API key, or `None` when neither the environment
    /// nor `llmman.conf` has one. See [`key_for`].
    pub fn api_key(&self) -> Option<String> {
        key_for(&self.id, self.key_env.as_deref())
    }

    /// A provider as `llmman.conf` defines it. No models: `cmd::serve`
    /// asks the endpoint when a caller wants the list.
    pub fn from_configured(conf: &crate::config::ConfiguredProvider) -> Self {
        Self::from_configured_with(conf, crate::config::provider_auth(&conf.id))
    }

    /// Whether this daemon holds a credential for it, of any kind: a key
    /// in the environment or `llmman.conf`, a stored login, or a command
    /// or file that yields one. Never runs the command or refreshes.
    ///
    /// One that has run out for good (`expired`: a token past its date)
    /// does not count: it cannot be spent, and saying so lets the caller
    /// point at `llmman login`.
    pub fn has_credential(&self) -> bool {
        self.credential_status()
            .is_some_and(|status| status.state != "expired")
    }

    /// The kind and health of the credential [`Provider::credential`]
    /// would spend, without spending it, no secret, no network, no
    /// command: `env`, `config`, or what the store holds
    /// ([`crate::credentials::Credential::kind`]).
    pub fn credential_status(&self) -> Option<crate::credentials::Status> {
        use crate::credentials::Status;
        let ready = |kind| {
            Some(Status {
                kind,
                state: "ready",
                expires_at_ms: None,
            })
        };
        if self.key_env.as_deref().and_then(key_from_env).is_some() {
            return ready("env");
        }
        if let Some(stored) = crate::credentials::Store::user().and_then(|s| s.get(&self.id)) {
            return Some(stored.status(crate::credentials::now_ms()));
        }
        if crate::config::provider_api_key(&self.id).is_some() {
            return ready("config");
        }
        if let Some(source) = crate::config::provider_external(&self.id) {
            return match source {
                crate::credentials::ExternalSource::Command { .. } => ready("command"),
                crate::credentials::ExternalSource::File { .. } => ready("file"),
                crate::credentials::ExternalSource::CliLogin { .. } => ready("cli_login"),
            };
        }
        // Last, as a request looks last: the cloud chain, if the machine
        // says there is one ([`crate::chains`]).
        crate::chains::chain_for(&self.id)?.status(&self.id)
    }

    /// [`Provider::credential_status`], and whether the login store holds
    /// a credential for this provider.
    pub fn credential_report(&self) -> Option<crate::credentials::Report> {
        let status = self.credential_status()?;
        let stored = crate::credentials::Store::user().is_some_and(|s| s.get(&self.id).is_some());
        Some(crate::credentials::Report { status, stored })
    }

    /// The credential to spend, in the order environment variable, stored
    /// credential, `llmman.conf` (`api_key`, then `api_key_command` /
    /// `api_key_file`). The environment wins as it always has: it is the
    /// deliberate this-session override. A stored login outranks the file
    /// because it is the newer, explicit act (`llmman login`), and a
    /// `llmman.conf` key may be a leftover from before it.
    ///
    /// Blocking: an OAuth credential is refreshed here and a command run.
    /// `Ok(None)` when there is none; a stored login that can no longer
    /// be used is an error ([`crate::credentials::ReloginRequired`]), not
    /// a silent fall back to a lesser credential.
    ///
    /// A login's token is only handed back for a destination that login
    /// owns ([`crate::logins::destination_allowed`]): `llmman.conf` can
    /// point a provider anywhere, and a subscription token must not follow.
    pub fn credential(&self) -> anyhow::Result<Option<crate::credentials::Resolved>> {
        let Some(mut resolved) = self.unshaped_credential()? else {
            return Ok(None);
        };
        crate::logins::shape(&mut resolved);
        if let Some(flow) = resolved.flow.as_deref() {
            let to = self.base_url_for(&resolved);
            anyhow::ensure!(
                !crate::logins::fixed_host(flow)
                    || crate::logins::destination_allowed_with(flow, &to, &resolved.metadata),
                "the {flow} login for provider {:?} is only sent to its own https host, and this provider's base URL is {to}",
                self.id
            );
        }
        Ok(Some(resolved))
    }

    /// Where requests spending `credential` go: the base URL, unless the
    /// login learned a better one (Copilot's per-plan API host).
    pub fn base_url_for(&self, credential: &crate::credentials::Resolved) -> String {
        credential
            .flow
            .as_deref()
            .and_then(|flow| crate::logins::endpoint_for(flow, &credential.metadata))
            .unwrap_or_else(|| self.base_url.clone())
    }

    fn unshaped_credential(&self) -> anyhow::Result<Option<crate::credentials::Resolved>> {
        use crate::credentials::Resolved;
        let plain = Resolved::from_key;
        if let Some(key) = self.key_env.as_deref().and_then(key_from_env) {
            return Ok(Some(plain(key, "env")));
        }
        if let Some(store) = crate::credentials::Store::user() {
            let refresher = crate::logins::Live::new();
            if let Some(resolved) =
                store.resolve(&self.id, &refresher, crate::credentials::now_ms())?
            {
                return Ok(Some(resolved));
            }
            // A stored chain selection ranks as a login does.
            if matches!(
                store.get(&self.id),
                Some(crate::credentials::Credential::Chain(_))
            ) {
                if let Some(chain) = crate::chains::chain_for(&self.id) {
                    return chain.resolve(&self.id, &self.base_url);
                }
            }
        }
        if let Some(key) = crate::config::provider_api_key(&self.id)
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
        {
            return Ok(Some(plain(key, "config")));
        }
        if let Some(source) = crate::config::provider_external(&self.id) {
            let (secret, kind) = crate::credentials::read_external(&source)?;
            return Ok(Some(plain(secret.expose().to_string(), kind)));
        }
        match crate::chains::chain_for(&self.id) {
            Some(chain) => chain.resolve(&self.id, &self.base_url),
            None => Ok(None),
        }
    }
}

/// `run \`llmman login --provider <id>\``, for a provider that has a login
/// of its own, to put in a missing-credential message.
pub fn login_hint(id: &str) -> Option<String> {
    crate::logins::profile(id).map(|_| format!("run `llmman login --provider {id}`"))
}

/// The API key for provider `id` that *this process* can send with a
/// request: `var` from the environment, else the `[providers.<id>]` entry
/// in `llmman.conf` (see [`crate::config`]). `None` when neither has one.
///
/// The environment wins, as it does for `aws` and `gh`: the file is the
/// standing answer, an `export` the deliberate this-session-only
/// override. The reverse would make `OPENAI_API_KEY=... llmman run`
/// silently spend the wrong key.
///
/// A stored login, or a key command or file, is not a string this process
/// should put in a request: the daemon holds it and resolves it itself
/// ([`Provider::credential`]). When one exists the `llmman.conf` key is
/// not sent either, the login outranks it, so `None` here does not
/// mean "no credential"; ask [`Provider::has_credential`].
///
/// Free-standing because a `/llmman/providers` client learns only the id
/// and the variable's *name* from the daemon, never a [`Provider`].
pub fn key_for(id: &str, var: Option<&str>) -> Option<String> {
    let from_env = var.and_then(key_from_env);
    if from_env.is_none() && held_by_the_daemon(id) {
        return None;
    }
    resolve_key(from_env, crate::config::provider_api_key(id).as_deref())
}

/// The variable that holds `id`'s key, as this process itself knows it and
/// not as a daemon says: `llmman.conf`, else a built-in endpoint, else the
/// catalog this process holds or has cached on disk (whatever its age).
/// Nothing is fetched. `None` where it cannot place `id`; `Some(None)` where
/// it can and the provider names no variable.
///
/// A daemon's own `key_env` names the variable only to its own client, and
/// a client that reads whatever a daemon names would hand it any secret
/// in its environment.
pub fn own_key_env(id: &str) -> Option<Option<String>> {
    if let Some(conf) = crate::config::configured_providers()
        .iter()
        .find(|p| p.id == id)
    {
        return Some(conf.key_env.clone());
    }
    if let Some(var) = login_only_key_env(id) {
        return Some(Some(var.to_string()));
    }
    if let Some(builtin) = BUILTIN_ENDPOINTS.iter().find(|b| b.id == id) {
        return Some(Some(builtin.key_env.to_string()));
    }
    own_catalog()?.get(id).map(|p| p.key_env.clone())
}

/// The catalog this process holds, else the one cached on disk, read once.
fn own_catalog() -> Option<Arc<Catalog>> {
    static CACHED: OnceLock<Option<Arc<Catalog>>> = OnceLock::new();
    if let Some((_, _, Ok(held))) = CATALOG.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return Some(held.clone());
    }
    CACHED
        .get_or_init(|| {
            let raw = std::fs::read(cache_path()?).ok()?;
            Catalog::from_json_with(&raw, &Sources::live())
                .ok()
                .map(Arc::new)
        })
        .clone()
}

/// Whether a stored login or a key command/file outranks `llmman.conf`'s
/// `api_key` for `id`.
fn held_by_the_daemon(id: &str) -> bool {
    crate::credentials::Store::user().is_some_and(|s| s.get(id).is_some())
        || crate::config::provider_external(id).is_some()
        || crate::chains::chain_for(id).is_some_and(|c| c.status(id).is_some())
}

/// Split out so the precedence is testable without touching the process
/// environment or the filesystem.
pub(super) fn resolve_key(from_env: Option<String>, from_conf: Option<&str>) -> Option<String> {
    from_env.or_else(|| {
        from_conf
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
    })
}

/// An API key read out of `var`, or `None` when it is unset or blank.
pub(crate) fn key_from_env(var: &str) -> Option<String> {
    non_blank(&std::env::var(var).ok()?)
}

/// `name` from `fixed` where a chain was given an environment of its own,
/// else from the process's, trimmed and not blank.
pub(crate) fn env_var(
    fixed: Option<&std::collections::BTreeMap<String, String>>,
    name: &str,
) -> Option<String> {
    match fixed {
        Some(fixed) => non_blank(fixed.get(name)?),
        None => key_from_env(name),
    }
}

fn non_blank(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_string())
}

/// What to do about a missing key, for every error that reports one.
/// `config set` rather than a hand edit: it rejects a misspelt key and
/// makes the file owner-only, without which the key is ignored.
pub fn key_hint(id: &str, var: Option<&str>) -> String {
    // A subscription provider has no key to set: it has a login.
    if var.is_none() {
        if let Some(login) = login_hint(id) {
            return login;
        }
    }
    let key = shell_word(&format!(
        "providers.{}.api_key",
        crate::config::toml_key(id)
    ));
    let set = format!("run `llmman config set {key} <key>`");
    match var {
        Some(var) => format!("set {var} in the environment, or {set}"),
        None => set,
    }
}

/// `word` as one POSIX shell word, single-quoted unless it is plain.
pub(super) fn shell_word(word: &str) -> String {
    let plain = !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c));
    if plain {
        word.to_string()
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

impl Catalog {
    /// The providers `llmman.conf` defines and nothing else (see [`catalog`]).
    pub fn from_configured(configured: &[crate::config::ConfiguredProvider]) -> Self {
        Self::default().with_configured(configured)
    }

    /// Adds the providers `llmman.conf` defines. One with a catalog id
    /// shadows the catalog entry, the way to put a proxy in front of
    /// `api.openai.com`. A plain-http `base_url` with a key behind it is
    /// warned about once per load, not refused: the URL is the user's own.
    pub fn with_configured(self, configured: &[crate::config::ConfiguredProvider]) -> Self {
        self.merge_configured(configured, &crate::config::provider_auth, &mut |provider| {
            if provider.base_url.starts_with("http://") && provider.has_credential() {
                eprintln!(
                    "[llmman] warning: provider {} has an API key and a plain-http base_url \
                     ({}); the key will cross the network in cleartext",
                    provider.id, provider.base_url
                );
            }
        })
    }
}

impl Sources<'static> {
    /// Variables from the environment, then `[providers.<id>] vars`;
    /// login-driven providers on.
    pub fn live() -> Self {
        Self {
            vars: &|id, var| {
                key_from_env(var)
                    .or_else(|| crate::config::provider_var(id, var))
                    .or_else(|| crate::logins::browser::login_var(id, var))
            },
            logins: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Fetch + cache
// ---------------------------------------------------------------------------

/// How long a failed load is remembered before the next call retries.
/// Short, because `llmman serve` outlives the transient failure that
/// produced it, but not zero, or every request on a machine that cannot
/// reach models.dev would pay [`FETCH_TIMEOUT`] again.
pub(super) const RETRY_COOLDOWN: Duration = Duration::from_secs(60);

/// The soonest [`catalog_listing`] re-fetches after any fetch, so a model
/// models.dev never lists (a typo) costs one download, not one per request.
const MISS_REFRESH_COOLDOWN: Duration = Duration::from_secs(5 * 60);

static GATE: Gate = Gate::new(MISS_REFRESH_COOLDOWN);

/// Serializes catalog downloads (the background refresh and
/// [`catalog_listing`] share one) and remembers when the last one ran, so
/// a queued download that another already covered is skipped.
pub(super) struct Gate {
    cooldown: Duration,
    turn: Mutex<()>,
    last: Mutex<Option<Instant>>,
}

impl Gate {
    /// A gate whose downloads are `cooldown` apart at the soonest.
    pub(super) const fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            turn: Mutex::new(()),
            last: Mutex::new(None),
        }
    }

    /// Notes that models.dev was just asked, whatever came of it.
    pub(super) fn record(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }

    /// When models.dev was last asked.
    pub(super) fn last(&self) -> Option<Instant> {
        *self.last.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs the background `load` in its turn, unless a download finished
    /// while it queued: that one already answered.
    pub(super) fn background(&self, load: impl FnOnce()) {
        self.background_since(Instant::now(), load);
    }

    /// [`Gate::background`] for a `load` queued at `queued`.
    pub(super) fn background_since(&self, queued: Instant, load: impl FnOnce()) {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        if self.last().is_none_or(|at| at < queued) {
            load();
        }
    }

    /// `held()`, replaced by `fetch()` when it lacks `model` and no download
    /// ran within the cooldown. A failed fetch keeps the held catalog.
    pub(super) fn listing(
        &self,
        provider: &str,
        model: &str,
        held: impl Fn() -> anyhow::Result<Arc<Catalog>>,
        fetch: impl FnOnce() -> anyhow::Result<Arc<Catalog>>,
    ) -> anyhow::Result<Arc<Catalog>> {
        let current = held()?;
        if !current.lacks_model(provider, model) {
            return Ok(current);
        }
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // A download that ran while this waited may already list it.
        let current = held()?;
        let cooling = self.last().is_some_and(|at| at.elapsed() < self.cooldown);
        if !current.lacks_model(provider, model) || cooling {
            return Ok(current);
        }
        fetch().or_else(|e| {
            eprintln!("[llmman] could not refresh the provider list ({e:#})");
            Ok(current)
        })
    }
}

/// The last [`load`], when it happened, and how long it is good for. The
/// error is kept as a message rather than an `anyhow::Error`, which is
/// not cloneable.
type Cached = (Instant, Duration, Result<Arc<Catalog>, String>);
static CATALOG: Mutex<Option<Cached>> = Mutex::new(None);

/// Holds `json` as the catalog for an hour, so a test of a route that
/// looks a provider up does not reach models.dev.
#[cfg(test)]
pub(crate) fn hold_catalog_for_tests(json: &str) {
    hold_catalog_with_for_tests(json, &Sources::none());
}

/// Holds exactly `providers` as the catalog, for a test that needs one
/// pointed at a local server over plain http, which no catalog entry may
/// be.
#[cfg(test)]
pub(crate) fn hold_providers_for_tests(providers: Vec<Provider>) {
    let catalog = Catalog {
        providers: providers.into_iter().map(|p| (p.id.clone(), p)).collect(),
    };
    *CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = Some((
        Instant::now(),
        Duration::from_secs(3600),
        Ok(Arc::new(catalog)),
    ));
}

/// [`hold_catalog_for_tests`], read with `sources`.
#[cfg(test)]
pub(crate) fn hold_catalog_with_for_tests(json: &str, sources: &Sources<'_>) {
    let catalog = Catalog::from_json_with(json.as_bytes(), sources).expect("test catalog parses");
    *CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = Some((
        Instant::now(),
        Duration::from_secs(3600),
        Ok(Arc::new(catalog)),
    ));
}

/// Whether a background refresh (see [`catalog`]) is in flight.
static REFRESHING: AtomicBool = AtomicBool::new(false);

/// The routable provider catalog, fetched from models.dev on first use,
/// with the providers `llmman.conf` defines merged on top
/// ([`Catalog::with_configured`]).
///
/// Memoized, but not for the life of the process: `llmman serve` runs for
/// days, so a success is re-checked after [`CACHE_TTL`] and a failure
/// after [`RETRY_COOLDOWN`]. An expired *success* is served as-is while
/// a background thread refreshes it, so a request never waits on
/// models.dev once there is anything to serve, in particular on an
/// offline machine, where the configured providers stand alone and the
/// retry would otherwise block a request for [`FETCH_TIMEOUT`] every
/// cooldown. Only the first load, or one after a total failure, runs
/// inline; the lock is held across it so concurrent callers wait for one
/// load rather than racing several. Blocking: callers on an async
/// runtime (`cmd::serve`) must go through `spawn_blocking`.
pub fn catalog() -> anyhow::Result<Arc<Catalog>> {
    let mut cached = CATALOG.lock().unwrap_or_else(|e| e.into_inner());
    match cached.as_ref() {
        Some((at, good_for, result)) if at.elapsed() < *good_for => result_of(result),
        Some((_, _, Ok(stale))) => {
            let stale = stale.clone();
            if !REFRESHING.swap(true, Ordering::AcqRel) {
                std::thread::spawn(|| {
                    // Cleared on the way out however the load ends.
                    struct Done;
                    impl Drop for Done {
                        fn drop(&mut self) {
                            REFRESHING.store(false, Ordering::Release);
                        }
                    }
                    let _done = Done;
                    GATE.background(|| {
                        let entry = load_entry();
                        *CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(entry);
                    });
                });
            }
            Ok(stale)
        }
        _ => {
            let entry = load_entry();
            let result = result_of(&entry.2);
            *cached = Some(entry);
            result
        }
    }
}

/// [`catalog`], re-fetched first if `provider` is a models.dev entry that
/// does not list `model`: the snapshot may predate the model. Waits out a
/// background refresh rather than duplicating it, re-fetches at most once
/// per [`MISS_REFRESH_COOLDOWN`], and keeps the held catalog if the fetch
/// fails. Blocking, like [`catalog`].
pub fn catalog_listing(provider: &str, model: &str) -> anyhow::Result<Arc<Catalog>> {
    GATE.listing(provider, model, catalog, || {
        let fresh = entry(Instant::now(), refresh(cache_path().as_deref())?, CACHE_TTL);
        let result = result_of(&fresh.2);
        *CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(fresh);
        result
    })
}

fn result_of(result: &Result<Arc<Catalog>, String>) -> anyhow::Result<Arc<Catalog>> {
    result.clone().map_err(anyhow::Error::msg)
}

/// One load, as [`catalog`] caches it. A failed load still yields a
/// catalog when `llmman.conf` defines providers: a machine with no route
/// out and a vLLM on the LAN is exactly where those are wanted. A stale
/// or configured-only result is held only for [`RETRY_COOLDOWN`], since
/// what produced it was a failed refresh.
fn load_entry() -> Cached {
    let configured = crate::config::configured_providers();
    let now = Instant::now();
    match load() {
        Ok(loaded) => {
            let good_for = loaded.good_for();
            entry(now, loaded.into_catalog(), good_for)
        }
        Err(e) if !configured.is_empty() => {
            eprintln!(
                "[llmman] using only the {} provider(s) defined in llmman.conf ({e:#})",
                configured.len()
            );
            (
                now,
                RETRY_COOLDOWN,
                Ok(Arc::new(Catalog::from_configured(configured))),
            )
        }
        Err(e) => (now, RETRY_COOLDOWN, Err(format!("{e:#}"))),
    }
}

/// `catalog` with `llmman.conf`'s providers merged in, as [`catalog`]
/// caches it.
fn entry(at: Instant, catalog: Catalog, good_for: Duration) -> Cached {
    let configured = crate::config::configured_providers();
    (
        at,
        good_for,
        Ok(Arc::new(catalog.with_configured(configured))),
    )
}

fn cache_path() -> Option<PathBuf> {
    crate::default_cache().ok().map(|d| d.join(CACHE_FILE))
}

/// Whether `path` was written within [`CACHE_TTL`]. An mtime that can't
/// be read, or is in the future on a machine whose clock moved, counts as
/// stale: re-fetching is cheap, serving something unbounded is not.
fn is_fresh(path: &std::path::Path) -> bool {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|m| SystemTime::now().duration_since(m).ok())
        .is_some_and(|age| age < CACHE_TTL)
}

/// A loaded catalog, and whether it is the result llmman wanted.
///
/// [`Loaded::Stale`] is a success the caller should not settle into: the
/// refresh behind it failed, so [`catalog`] re-tries it on
/// [`RETRY_COOLDOWN`] rather than the full [`CACHE_TTL`] it gives a real
/// one. Without the distinction, going offline once for a second would
/// pin an out-of-date provider list for a day.
pub(super) enum Loaded {
    Fresh(Catalog),
    Stale(Catalog),
}

impl Loaded {
    /// How long [`catalog`] may serve this without loading again.
    pub(super) fn good_for(&self) -> Duration {
        match self {
            Self::Fresh(_) => CACHE_TTL,
            Self::Stale(_) => RETRY_COOLDOWN,
        }
    }

    fn into_catalog(self) -> Catalog {
        match self {
            Self::Fresh(c) | Self::Stale(c) => c,
        }
    }
}

/// Cache-first catalog load: a fresh cache is used as-is, otherwise
/// models.dev is fetched and the result cached. If that refresh fails,
/// falls back to a stale cache, an out-of-date provider list beats no
/// provider list on a machine that is merely offline.
fn load() -> anyhow::Result<Loaded> {
    let path = cache_path();

    if let Some(path) = path.as_deref().filter(|p| is_fresh(p)) {
        if let Ok(raw) = std::fs::read(path) {
            if let Ok(catalog) = Catalog::from_json_with(&raw, &Sources::live()) {
                crate::debug_log!("provider catalog: {} cached", path.display());
                return Ok(Loaded::Fresh(catalog));
            }
        }
    }

    match refresh(path.as_deref()) {
        Ok(catalog) => Ok(Loaded::Fresh(catalog)),
        Err(err) => {
            let stale = path
                .as_deref()
                .and_then(|p| std::fs::read(p).ok())
                .and_then(|raw| Catalog::from_json_with(&raw, &Sources::live()).ok());
            match stale {
                Some(catalog) => {
                    eprintln!("[llmman] using cached provider list ({err:#})");
                    Ok(Loaded::Stale(catalog))
                }
                None => Err(err.context(format!(
                    "could not fetch the provider list from {CATALOG_URL}, and no cached \
                     copy is available"
                ))),
            }
        }
    }
}

/// Fetches models.dev whatever the cache says, and caches what it sent.
/// Parsing is part of it: a truncated body or a captive portal's HTML is a
/// failed refresh, which [`load`] answers from the stale cache.
fn refresh(path: Option<&std::path::Path>) -> anyhow::Result<Catalog> {
    crate::debug_log!("provider catalog: fetching {CATALOG_URL}");
    let fetched = fetch(CATALOG_URL);
    GATE.record();
    let raw = fetched?;
    let catalog = Catalog::from_json_with(&raw, &Sources::live())?;
    // Best-effort: an unwritable cache costs a fetch next time, nothing
    // more, so it must not fail the load.
    if let Some(path) = path {
        let _ = write_cache(path, &raw);
    }
    Ok(catalog)
}

/// Writes the cache atomically (`fsutil::write_atomic`), as opencode does
/// for its own copy: `llmman launch` and `llmman serve` refresh it
/// independently and do overlap, and a plain write leaves a window in
/// which the other reads a half-written file.
fn write_cache(path: &std::path::Path, raw: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    crate::fsutil::write_atomic(path, raw)
}

fn fetch(url: &str) -> anyhow::Result<Vec<u8>> {
    let resp = crate::auth::trusted_blocking_client()?
        .timeout(FETCH_TIMEOUT)
        .build()
        .context("build HTTP client")?
        .get(url)
        .send()
        .with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    anyhow::ensure!(status.is_success(), "GET {url} returned {status}");
    Ok(resp.bytes().context("read models.dev response")?.to_vec())
}
