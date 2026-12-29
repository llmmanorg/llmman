//! Web search through whichever services `[search]` in `llmman.conf` names,
//! and fetching one page ([`fetch`]). Behind `/api/web_search`,
//! `/api/web_fetch` and the hosted search of `/v1/messages` and
//! `/v1/responses` (`cmd::serve::websearch`).
//!
//! Off unless configured, and nothing is asked that the user did not name: a
//! key found in the environment never selects a service, and a second service
//! gets a query only when the list has one and the first could not answer.

use std::time::Duration;

use anyhow::{anyhow, Context};
use serde_json::{json, Value};

use crate::config::SearchSettings;
use crate::credentials::{Secret, Status, Store};
use crate::wire::websearch::{Domains, Hit};

pub mod fetch;
mod html;

/// Results when a request does not say, and at most, as Ollama has them.
pub const DEFAULT_RESULTS: usize = 3;
pub const MAX_RESULTS: usize = 10;

/// Longest query taken; the services' own limits are of this order.
pub const MAX_QUERY_CHARS: usize = 2000;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const TIMEOUT: Duration = Duration::from_secs(20);

/// Most of a service's reply that is read.
const MAX_REPLY_BYTES: usize = 8 << 20;

// ---------------------------------------------------------------------------
// Services
// ---------------------------------------------------------------------------

/// A search service llmman can ask, in alphabetical order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Service {
    Brave,
    /// Any server with Ollama's `web_search` request and reply.
    Custom,
    Exa,
    Ollama,
    Perplexity,
    Searxng,
    Serper,
    Tavily,
}

/// What differs between services besides the shape of a request and reply.
struct Profile {
    id: &'static str,
    name: &'static str,
    /// `None`: the user's own server, so `url` must be set.
    url: Option<&'static str>,
    key_env: Option<&'static str>,
    needs_key: bool,
    /// Whether it also extracts pages, and so can be `[search] fetch`.
    extracts: bool,
}

impl Service {
    pub const ALL: [Service; 8] = [
        Self::Brave,
        Self::Custom,
        Self::Exa,
        Self::Ollama,
        Self::Perplexity,
        Self::Searxng,
        Self::Serper,
        Self::Tavily,
    ];

    fn profile(self) -> Profile {
        let hosted = |id, name, url, key_env, extracts| Profile {
            id,
            name,
            url: Some(url),
            key_env: Some(key_env),
            needs_key: true,
            extracts,
        };
        let own = |id, name, extracts| Profile {
            id,
            name,
            url: None,
            key_env: None,
            needs_key: false,
            extracts,
        };
        match self {
            Self::Brave => hosted(
                "brave",
                "Brave Search",
                "https://api.search.brave.com/res/v1",
                "BRAVE_API_KEY",
                false,
            ),
            Self::Custom => own("custom", "Your own server, with Ollama's API", true),
            Self::Exa => hosted("exa", "Exa", "https://api.exa.ai", "EXA_API_KEY", true),
            Self::Ollama => hosted(
                "ollama",
                "Ollama",
                "https://ollama.com",
                "OLLAMA_API_KEY",
                true,
            ),
            Self::Perplexity => hosted(
                "perplexity",
                "Perplexity Search",
                "https://api.perplexity.ai",
                "PERPLEXITY_API_KEY",
                false,
            ),
            Self::Searxng => own("searxng", "SearXNG, your own server", false),
            Self::Serper => hosted(
                "serper",
                "Serper",
                "https://google.serper.dev",
                "SERPER_API_KEY",
                false,
            ),
            Self::Tavily => hosted(
                "tavily",
                "Tavily",
                "https://api.tavily.com",
                "TAVILY_API_KEY",
                true,
            ),
        }
    }

    pub fn id(self) -> &'static str {
        self.profile().id
    }

    /// The service `id` names, or an error listing them.
    pub fn parse(id: &str) -> Result<Self, String> {
        let id = id.trim();
        Self::ALL
            .into_iter()
            .find(|s| s.id().eq_ignore_ascii_case(id))
            .ok_or_else(|| {
                format!(
                    "{id:?} is not a search service; choose from {}",
                    ids(|_| true)
                )
            })
    }

    /// The comma-separated services of `[search] provider`, in order.
    pub fn parse_list(list: &str) -> Result<Vec<Self>, String> {
        let mut out = Vec::new();
        for id in list.split(',').filter(|id| !id.trim().is_empty()) {
            let service = Self::parse(id)?;
            if out.contains(&service) {
                return Err(format!("{:?} is listed twice", service.id()));
            }
            out.push(service);
        }
        Ok(out)
    }

    /// The request for one search. `base` has no trailing slash.
    fn search_request(
        self,
        client: &reqwest::Client,
        base: &str,
        key: Option<&Secret>,
        query: &Query,
    ) -> reqwest::RequestBuilder {
        // More than asked for when the reply is filtered here afterwards.
        let filtered = !query.domains.is_empty();
        let count = if filtered { 20 } else { query.max_results };
        let Domains { allowed, blocked } = &query.domains;
        let q = || with_site_operators(&query.text, &query.domains);
        let post = |path: &str| client.post(format!("{base}{path}"));
        match self {
            Self::Brave => client
                .get(format!("{base}/web/search"))
                .query(&[("q", q().as_str()), ("count", &count.to_string())])
                .query(&[("text_decorations", "false"), ("result_filter", "web")])
                .header("accept", "application/json")
                .headers(key_header("x-subscription-token", key)),
            Self::Custom | Self::Ollama => client
                .post(ollama_route(base, "web_search"))
                .headers(bearer(key))
                .json(&json!({
                    "query": query.text,
                    "max_results": if filtered { MAX_RESULTS } else { query.max_results },
                })),
            Self::Exa => {
                let mut body = json!({
                    "query": query.text,
                    "numResults": count,
                    "contents": { "highlights": true },
                });
                set_list(&mut body, "includeDomains", allowed);
                set_list(&mut body, "excludeDomains", blocked);
                post("/search")
                    .headers(key_header("x-api-key", key))
                    .json(&body)
            }
            Self::Perplexity => {
                let mut body = json!({ "query": query.text, "max_results": count });
                let filter: Vec<String> = allowed
                    .iter()
                    .cloned()
                    .chain(blocked.iter().map(|d| format!("-{d}")))
                    .collect();
                set_list(&mut body, "search_domain_filter", &filter);
                post("/search").headers(bearer(key)).json(&body)
            }
            Self::Searxng => client
                .get(format!("{base}/search"))
                .query(&[("q", q().as_str()), ("format", "json")])
                .headers(bearer(key)),
            Self::Serper => post("/search")
                .headers(key_header("x-api-key", key))
                .json(&json!({ "q": q(), "num": count })),
            Self::Tavily => {
                let mut body = json!({ "query": query.text, "max_results": count });
                // It filters by host alone; the path is checked on the reply.
                let hosts = |list: &[String]| -> Vec<String> {
                    list.iter()
                        .map(|d| d.split('/').next().unwrap_or_default().to_string())
                        .collect()
                };
                set_list(&mut body, "include_domains", &hosts(allowed));
                // A blocked path must not block the rest of its host.
                let whole: Vec<String> = blocked
                    .iter()
                    .filter(|d| !d.contains('/'))
                    .cloned()
                    .collect();
                set_list(&mut body, "exclude_domains", &whole);
                post("/search").headers(bearer(key)).json(&body)
            }
        }
    }

    /// The results of a successful reply, or `None` when it is not one.
    fn hits(self, reply: &Value) -> Option<Vec<Hit>> {
        // Where the results are, then each one's URL, text and date.
        let (list, url, content, date): (_, _, &[&str], _) = match self {
            Self::Brave => {
                // `web` is absent when nothing was found.
                if reply.get("web").is_none() && reply["type"] == "search" {
                    return Some(Vec::new());
                }
                let content: &[&str] = &["description", "extra_snippets"];
                ("/web/results", "url", content, "page_age")
            }
            Self::Custom | Self::Ollama => ("/results", "url", &["content"], ""),
            Self::Exa => ("/results", "url", &["highlights"], "publishedDate"),
            Self::Perplexity => ("/results", "url", &["snippet"], "date"),
            Self::Searxng => ("/results", "url", &["content"], "publishedDate"),
            Self::Serper => ("/organic", "link", &["snippet"], "date"),
            Self::Tavily => ("/results", "url", &["content"], "published_date"),
        };
        let text = |v: &Value| v.as_str().map(|s| s.trim().to_string());
        let results = reply.pointer(list)?.as_array()?;
        Some(
            results
                .iter()
                .filter_map(|result| {
                    let url = text(&result[url]).filter(|u| !u.is_empty())?;
                    let passages: Vec<String> = content
                        .iter()
                        .flat_map(|field| match &result[*field] {
                            Value::Array(parts) => parts.iter().filter_map(text).collect(),
                            one => text(one).into_iter().collect::<Vec<_>>(),
                        })
                        .filter(|p| !p.is_empty())
                        .collect();
                    Some(Hit {
                        title: text(&result["title"]).unwrap_or_default(),
                        url,
                        content: passages.join("\n"),
                        date: text(&result[date]).filter(|d| !d.is_empty()),
                    })
                })
                .collect(),
        )
    }
}

/// Every service's id that `wanted` keeps, as a list in prose.
fn ids(wanted: impl Fn(&Profile) -> bool) -> String {
    Service::ALL
        .iter()
        .map(|s| s.profile())
        .filter(wanted)
        .map(|p| p.id)
        .collect::<Vec<_>>()
        .join(", ")
}

/// `domains` as the `site:` operators of the engines that read them.
fn with_site_operators(query: &str, domains: &Domains) -> String {
    let site = |d: &String| format!("site:{}", d.split('*').next().unwrap_or_default());
    let mut out = query.to_string();
    match &domains.allowed[..] {
        [] => {}
        [one] => out.push_str(&format!(" {}", site(one))),
        many => out.push_str(&format!(
            " ({})",
            many.iter().map(site).collect::<Vec<_>>().join(" OR ")
        )),
    }
    // Cut at its `*`, one would block more than was asked; `permit` has it.
    for domain in domains.blocked.iter().filter(|d| !d.contains('*')) {
        out.push_str(&format!(" -{}", site(domain)));
    }
    out
}

fn set_list(body: &mut Value, field: &str, list: &[String]) {
    if !list.is_empty() {
        body[field] = json!(list);
    }
}

/// `base` as written when it is the route itself, else Ollama's path on it.
fn ollama_route(base: &str, name: &str) -> String {
    match base.strip_suffix("/web_search") {
        Some(root) => format!("{root}/{name}"),
        None => format!("{base}/api/{name}"),
    }
}

fn key_header(name: &'static str, key: Option<&Secret>) -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(key) = key {
        // Checked by `Endpoint::key`, which refuses one that does not fit.
        if let Ok(mut value) = reqwest::header::HeaderValue::from_str(key.expose()) {
            value.set_sensitive(true);
            headers.insert(name, value);
        }
    }
    headers
}

fn bearer(key: Option<&Secret>) -> reqwest::header::HeaderMap {
    let key = key.map(|k| Secret::new(format!("Bearer {}", k.expose())));
    key_header("authorization", key.as_ref())
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// One service as configured.
#[derive(Clone, Debug)]
pub struct Endpoint {
    pub service: Service,
    /// Without a trailing slash; `None` for one of the user's own not set yet.
    pub url: Option<String>,
    key_env: Option<String>,
    settings: crate::config::SearchKey,
}

/// The store id of a service's login. No provider id has a slash.
fn store_id(service: Service) -> String {
    format!("search/{}", service.id())
}

impl Endpoint {
    fn new(service: Service, settings: &SearchSettings) -> Self {
        let profile = service.profile();
        let own = settings
            .services
            .get(profile.id)
            .cloned()
            .unwrap_or_default();
        Self {
            service,
            url: own.url.or_else(|| profile.url.map(str::to_string)),
            key_env: own
                .key_env
                .unwrap_or_else(|| profile.key_env.map(str::to_string)),
            settings: own.key,
        }
    }

    /// What this daemon holds for it, without running or fetching anything.
    pub fn key_status(&self) -> Option<Status> {
        let ready = |kind| Status {
            kind,
            state: "ready",
            expires_at_ms: None,
        };
        use crate::credentials::ExternalSource as Source;
        if self.env_key().is_some() {
            return Some(ready("env"));
        }
        if let Some(stored) = Store::user().and_then(|s| s.get(&store_id(self.service))) {
            return Some(stored.status(crate::credentials::now_ms()));
        }
        if self.settings.api_key.is_some() {
            return Some(ready("config"));
        }
        self.settings.external.as_ref().map(|source| match source {
            Source::Command { .. } => ready("command"),
            Source::File { .. } => ready("file"),
            Source::CliLogin { .. } => ready("cli_login"),
        })
    }

    fn env_key(&self) -> Option<String> {
        crate::providers::key_from_env(self.key_env.as_deref()?)
    }

    /// The key to spend, in the order a provider's is found: environment,
    /// stored login, `api_key`, then `api_key_command` / `api_key_file`.
    /// Blocking.
    fn key(&self) -> anyhow::Result<Option<Secret>> {
        let id = self.service.id();
        let key = if let Some(key) = self.env_key() {
            Some(Secret::new(key))
        } else if let Some(stored) = match Store::user() {
            Some(store) => store.resolve(
                &store_id(self.service),
                &crate::logins::Live::new(),
                crate::credentials::now_ms(),
            )?,
            None => None,
        } {
            Some(stored.secret)
        } else if let Some(key) = &self.settings.api_key {
            Some(key.clone())
        } else if let Some(source) = &self.settings.external {
            Some(crate::credentials::read_external(source)?.0)
        } else {
            None
        };
        if let Some(key) = &key {
            anyhow::ensure!(
                reqwest::header::HeaderValue::from_str(key.expose()).is_ok(),
                "the key for search service {id} has characters a header cannot carry"
            );
        }
        if key.is_none() && self.service.profile().needs_key {
            let env = match &self.key_env {
                Some(var) => format!("set {var}, or "),
                None => String::new(),
            };
            anyhow::bail!(
                "search service {id} has no key: {env}run `llmman login --search {id}` or \
                 `llmman config set search.{id}.api_key <key>`"
            );
        }
        Ok(key)
    }

    /// The URL and key of a request, off the runtime.
    async fn ready(&self) -> anyhow::Result<(String, Option<Secret>)> {
        let id = self.service.id();
        let url = self.url.clone().ok_or_else(|| {
            anyhow!(
                "search service {id} has no URL: run `llmman config set search.{id}.url \
                 http://host:port`"
            )
        })?;
        let endpoint = self.clone();
        let key = tokio::task::spawn_blocking(move || endpoint.key())
            .await
            .context("credential task panicked")??;
        Ok((url, key))
    }

    /// Whether a key would cross the network in cleartext.
    fn exposes_key(&self) -> bool {
        let plain = |url: &String| {
            reqwest::Url::parse(url).is_ok_and(|u| {
                u.scheme() == "http" && !u.host_str().is_some_and(crate::is_loopback_host)
            })
        };
        self.url.as_ref().is_some_and(plain) && self.key_status().is_some()
    }
}

/// Where `/api/web_fetch` gets a page.
#[derive(Clone, Copy, Debug)]
enum FetchFrom {
    Off,
    Direct,
    Service(Service),
}

/// `[search] fetch`, checked when `llmman.conf` is parsed.
pub fn check_fetch(value: &str) -> Result<(), String> {
    parse_fetch(value).map(|_| ())
}

fn parse_fetch(value: &str) -> Result<FetchFrom, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "direct" => return Ok(FetchFrom::Direct),
        "off" => return Ok(FetchFrom::Off),
        _ => {}
    }
    Service::parse(value)
        .ok()
        .filter(|s| s.profile().extracts)
        .map(FetchFrom::Service)
        .ok_or_else(|| {
            format!(
                "{value:?} cannot fetch pages; choose from off, direct, {}",
                ids(|p| p.extracts)
            )
        })
}

/// One search.
#[derive(Clone, Debug)]
pub struct Query {
    pub text: String,
    pub max_results: usize,
    pub domains: Domains,
}

/// A page from `/api/web_fetch`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Page {
    pub title: String,
    pub content: String,
    pub links: Vec<String>,
}

/// Why a search or fetch failed. `Display` is for the daemon's own user: it
/// names the service and never holds the key.
#[derive(Debug)]
pub struct Failure {
    pub kind: FailureKind,
    message: String,
    /// What the service answered. It may repeat the query, so it is not for
    /// the log.
    said: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// Not configured, or a service without its URL or key.
    Setup,
    /// What was asked for is not allowed or makes no sense.
    Request,
    /// No connection, or no answer in time.
    Unreachable,
    /// 429.
    RateLimited,
    /// 5xx.
    Server,
    /// The service refused the request or the key, or its reply was not one.
    Refused,
}

impl FailureKind {
    /// Whether the next service of the list may be asked instead.
    fn try_next(self) -> bool {
        matches!(self, Self::Unreachable | Self::RateLimited | Self::Server)
    }
}

impl Failure {
    fn new(kind: FailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            said: String::new(),
        }
    }
}

/// `text` without `key`, as it is or as JSON writes it.
fn redact(text: &str, key: &str) -> String {
    if key.is_empty() {
        return text.to_string();
    }
    let quoted = Value::from(key).to_string();
    // First: what is escaped can hold the key itself.
    text.replace(&quoted[1..quoted.len() - 1], "<redacted>")
        .replace(key, "<redacted>")
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        if !self.said.is_empty() {
            write!(f, ": {}", self.said)?;
        }
        Ok(())
    }
}

impl std::error::Error for Failure {}

/// A service as `GET /llmman/web-search` lists it.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Listed {
    id: &'static str,
    name: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_env: Option<String>,
    needs_key: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    credential: Option<Status>,
    /// Its place in `[search] provider`, from 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    order: Option<usize>,
}

/// The configured services.
#[derive(Clone, Debug)]
pub struct Search {
    /// In the order of [`Service::ALL`].
    all: Vec<Endpoint>,
    order: Vec<Service>,
    fetch: FetchFrom,
    client: reqwest::Client,
    fetcher: fetch::Fetcher,
}

impl Search {
    /// From the files and the environment, at startup.
    pub fn from_config() -> anyhow::Result<Self> {
        let settings = crate::config::search_settings().map_err(anyhow::Error::msg)?;
        let search = Self::new(&settings)?;
        search.announce();
        Ok(search)
    }

    pub fn new(settings: &SearchSettings) -> anyhow::Result<Self> {
        let order =
            Service::parse_list(&settings.provider).map_err(|e| anyhow!("search.provider: {e}"))?;
        let fetch = match settings.fetch.as_deref() {
            Some(value) => parse_fetch(value).map_err(|e| anyhow!("search.fetch: {e}"))?,
            None if order.is_empty() => FetchFrom::Off,
            None => FetchFrom::Direct,
        };
        Ok(Self {
            all: Service::ALL.map(|s| Endpoint::new(s, settings)).to_vec(),
            order,
            fetch,
            // A redirect could carry the query, or a key in a header of its
            // own name, to a host nobody configured.
            client: crate::auth::trusted_client()?
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(CONNECT_TIMEOUT)
                .timeout(TIMEOUT)
                .build()
                .context("build the web search client")?,
            fetcher: fetch::Fetcher::new()?,
        })
    }

    fn announce(&self) {
        if !self.order.is_empty() {
            let ids: Vec<_> = self.order.iter().map(|s| s.id()).collect();
            eprintln!("[llmman] web search: {}", ids.join(", then "));
        }
        let used = |e: &&Endpoint| {
            self.order.contains(&e.service)
                || matches!(self.fetch, FetchFrom::Service(s) if s == e.service)
        };
        for endpoint in self.all.iter().filter(used) {
            if endpoint.exposes_key() {
                eprintln!(
                    "[llmman] warning: the key for search service {} goes to {} over plain http",
                    endpoint.service.id(),
                    endpoint.url.as_deref().unwrap_or_default()
                );
            }
        }
    }

    /// Whether a search can be tried at all.
    pub fn enabled(&self) -> bool {
        !self.order.is_empty()
    }

    /// Every service, configured or not; see [`Listed`].
    pub fn services(&self) -> Vec<Listed> {
        let place = |s: Service| self.order.iter().position(|o| *o == s);
        self.all
            .iter()
            .map(|endpoint| {
                let profile = endpoint.service.profile();
                Listed {
                    id: profile.id,
                    name: profile.name,
                    url: endpoint.url.clone(),
                    key_env: endpoint.key_env.clone(),
                    needs_key: profile.needs_key,
                    credential: endpoint.key_status(),
                    order: place(endpoint.service).map(|i| i + 1),
                }
            })
            .collect()
    }

    /// `off`, `direct` or the id of a service.
    pub fn fetches_from(&self) -> &'static str {
        match self.fetch {
            FetchFrom::Off => "off",
            FetchFrom::Direct => "direct",
            FetchFrom::Service(service) => service.id(),
        }
    }

    /// Asks the services in order. The next one is asked only when one could
    /// not be reached, was rate limited or failed; a refused key is reported.
    pub async fn search(&self, query: &Query) -> Result<Vec<Hit>, Failure> {
        let mut last = Failure::new(
            FailureKind::Setup,
            format!(
                "web search is off: run `llmman config set search.provider <service>` and restart \
                 llmman serve. The services are {}",
                ids(|_| true)
            ),
        );
        for service in &self.order {
            let id = service.id();
            let answer = self.ask(*service, query).await;
            let asked = !matches!(&answer, Err(f) if f.kind == FailureKind::Setup);
            if asked {
                crate::metrics::record_web_search(id, answer.is_ok());
            }
            match answer {
                Ok(hits) => {
                    eprintln!(
                        "[llmman] web search answered by {id}: {} results",
                        hits.len()
                    );
                    return Ok(hits);
                }
                Err(failure) => {
                    eprintln!("[llmman] web search: {}", failure.message);
                    let stop = !failure.kind.try_next();
                    last = failure;
                    if stop {
                        break;
                    }
                }
            }
        }
        Err(last)
    }

    fn endpoint(&self, service: Service) -> &Endpoint {
        &self.all[service as usize]
    }

    async fn ask(&self, service: Service, query: &Query) -> Result<Vec<Hit>, Failure> {
        let (url, key) = self
            .endpoint(service)
            .ready()
            .await
            .map_err(|e| Failure::new(FailureKind::Setup, format!("{e:#}")))?;
        let request = service.search_request(&self.client, &url, key.as_ref(), query);
        let reply = self.call(service, request, key.as_ref()).await?;
        let mut hits = service.hits(&reply).ok_or_else(|| not_a_reply(service))?;
        hits.retain(|hit| query.domains.permit(&hit.url));
        hits.truncate(query.max_results);
        Ok(hits)
    }

    /// Sends `request` and reads its JSON reply.
    async fn call(
        &self,
        service: Service,
        request: reqwest::RequestBuilder,
        key: Option<&Secret>,
    ) -> Result<Value, Failure> {
        let id = service.id();
        // A GET's URL holds the query, which is not for the log.
        let unreachable = |e: reqwest::Error| {
            let e = anyhow::Error::new(e.without_url());
            Failure::new(
                FailureKind::Unreachable,
                format!("search service {id} could not be reached: {e:#}"),
            )
        };
        let reply = request.send().await.map_err(unreachable)?;
        let status = reply.status();
        let body = fetch::read_capped(reply, MAX_REPLY_BYTES).await;
        if status.is_success() {
            let (body, _) = body.map_err(unreachable)?;
            return serde_json::from_slice(&body).map_err(|_| not_a_reply(service));
        }
        // The status says enough when the rest did not arrive.
        let (body, _) = body.unwrap_or_default();
        let kind = match status.as_u16() {
            429 => FailureKind::RateLimited,
            500..=599 => FailureKind::Server,
            _ => FailureKind::Refused,
        };
        // Before `clean` cuts it short, which could leave part of the key.
        let mut said = String::from_utf8_lossy(&body).into_owned();
        if let Some(key) = key {
            said = redact(&said, key.expose());
        }
        let said = crate::logins::clean(&said);
        let hint = match (service, status.as_u16()) {
            (_, 401) => " (is the key right?)",
            (Service::Searxng, 403) => " (add json to search.formats in its settings.yml)",
            _ => "",
        };
        Err(Failure {
            kind,
            message: format!("search service {id} answered {status}{hint}"),
            said,
        })
    }

    /// One page, from where `[search] fetch` says.
    pub async fn fetch(&self, url: &str) -> Result<Page, Failure> {
        let service = match self.fetch {
            FetchFrom::Off => {
                return Err(Failure::new(
                    FailureKind::Setup,
                    format!(
                        "web fetch is off: run `llmman config set search.fetch <how>` and restart \
                         llmman serve, with direct, {}",
                        ids(|p| p.extracts)
                    ),
                ))
            }
            FetchFrom::Direct => return self.fetcher.fetch(url).await,
            FetchFrom::Service(service) => service,
        };
        // The service reaches only what it can, but what is refused should
        // not depend on who fetches.
        let url = fetch::public_url(url)?;
        let (base, key) = self
            .endpoint(service)
            .ready()
            .await
            .map_err(|e| Failure::new(FailureKind::Setup, format!("{e:#}")))?;
        let post = |path: &str| self.client.post(format!("{base}{path}"));
        let request = match service {
            Service::Exa => post("/contents")
                .headers(key_header("x-api-key", key.as_ref()))
                .json(&json!({ "urls": [url.as_str()], "text": true })),
            Service::Tavily => post("/extract")
                .headers(bearer(key.as_ref()))
                .json(&json!({ "urls": [url.as_str()] })),
            _ => self
                .client
                .post(ollama_route(&base, "web_fetch"))
                .headers(bearer(key.as_ref()))
                .json(&json!({ "url": url.as_str() })),
        };
        let reply = self.call(service, request, key.as_ref()).await?;
        page(service, &reply).ok_or_else(|| {
            Failure::new(
                FailureKind::Refused,
                format!("search service {} could not extract the page", service.id()),
            )
        })
    }
}

fn not_a_reply(service: Service) -> Failure {
    Failure::new(
        FailureKind::Refused,
        format!(
            "search service {} sent something other than its search reply",
            service.id()
        ),
    )
}

/// The page in an extract reply.
fn page(service: Service, reply: &Value) -> Option<Page> {
    let (page, content) = match service {
        Service::Exa => (reply.pointer("/results/0")?, "text"),
        Service::Tavily => (reply.pointer("/results/0")?, "raw_content"),
        _ => (reply, "content"),
    };
    Some(Page {
        title: page["title"].as_str().unwrap_or_default().to_string(),
        content: fetch::cut_page(page[content].as_str()?),
        links: page["links"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|l| l.as_str().map(str::to_string))
            .collect(),
    })
}

/// `llmman login --search <id>`: stores a key, a key command or a key file
/// for a service.
pub fn login(service: Service, opts: &crate::logins::Options) -> anyhow::Result<()> {
    crate::logins::login_key(&store_id(service), opts)?;
    println!(
        "Select it with `llmman config set search.provider {}`",
        service.id()
    );
    Ok(())
}

/// `llmman logout --search <id>`.
pub fn logout(service: Service) -> anyhow::Result<()> {
    crate::logins::logout_key(&store_id(service))
}

#[cfg(test)]
mod tests;
