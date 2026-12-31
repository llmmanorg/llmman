//! NVIDIA NGC (`ngc://org[/team]/model[:version]`).
//!
//! NGC has two routes with the same answers: the guest route needs no key and
//! ignores one, the org route needs a key and has the gated models too. File
//! downloads redirect to a signed URL on another host, which is sent no key.

use std::convert::Infallible;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use serde::de::DeserializeOwned;
use serde::Deserialize;

use super::{Listed, Target};
use crate::credentials::{Credential, Secret, Store};
use crate::hf::client::{self, HttpStatusError};
use crate::hf::{oci, progress};
use crate::storage::oci::source_not_found;

const API_BASE: &str = "https://api.ngc.nvidia.com/v2";
const AUTHN: &str = "https://authn.nvidia.com";
const CATALOG: &str = "https://catalog.ngc.nvidia.com";

/// What `llmman login` and the credentials file call NGC.
pub(crate) const HOST: &str = "ngc.nvidia.com";
pub(crate) const KEYS_PAGE: &str = "https://org.ngc.nvidia.com/setup/api-keys";
/// In the order NVIDIA's own CLI reads them.
const KEY_VARS: [&str; 2] = ["NGC_CLI_API_KEY", "NGC_API_KEY"];
/// [`Key::from`] of a key that is not from the environment.
const STORED_LOGIN: &str = "`llmman login ngc.nvidia.com`";
/// A key of this kind is sent as it is; an older one is exchanged for a token.
const PERSONAL_KEY: &str = "nvapi-";

/// Below this a version is not suggested as one that has weights.
const WEIGHTS_MIN: u64 = 1 << 20;
const SUGGESTED: usize = 5;

// ---------------------------------------------------------------------------
// The API's answers
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ModelAnswer {
    model: ModelInfo,
}

#[derive(Deserialize)]
struct ModelInfo {
    #[serde(rename = "latestVersionIdStr")]
    latest: Option<String>,
}

/// A page of a version's files or of a model's versions.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Page {
    #[serde(default)]
    model_files: Vec<File>,
    #[serde(default)]
    model_versions: Vec<Version>,
    #[serde(default)]
    pagination_info: Paging,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Paging {
    #[serde(default)]
    total_pages: usize,
}

#[derive(Deserialize)]
struct File {
    path: String,
    #[serde(rename = "sizeInBytes", default)]
    size: i64,
    #[serde(default)]
    sha256_base64: Option<String>,
}

impl TryFrom<File> for Listed {
    type Error = anyhow::Error;

    /// A listed sha256 that is not one is an error: without it the file would
    /// be stored unchecked.
    fn try_from(file: File) -> Result<Self> {
        let sha256 = file
            .sha256_base64
            .filter(|b64| !b64.is_empty())
            .map(|b64| {
                let sum = base64::engine::general_purpose::STANDARD.decode(&b64);
                let sum = sum.ok().filter(|sum| sum.len() == 32);
                sum.map(hex::encode).with_context(|| {
                    format!(
                        "NGC lists {b64:?} as the sha256 of {}, which is not one",
                        file.path
                    )
                })
            })
            .transpose()?;
        Ok(Listed::new(file.path, file.size, sha256.as_deref()))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Version {
    version_id: String,
    #[serde(default)]
    created_date: String,
    #[serde(default)]
    total_size_in_bytes: u64,
}

#[derive(Deserialize)]
struct TokenAnswer {
    token: String,
    #[serde(default)]
    expires_in: i64,
}

// ---------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------

struct Model<'a> {
    org: &'a str,
    team: Option<&'a str>,
    name: &'a str,
}

impl std::fmt::Display for Model<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/", self.org)?;
        if let Some(team) = self.team {
            write!(f, "{team}/")?;
        }
        f.write_str(self.name)
    }
}

impl Model<'_> {
    /// Its page in the catalog, where access is asked for.
    fn page(&self) -> String {
        let team = self.team.map(|t| format!("/teams/{t}")).unwrap_or_default();
        format!("{CATALOG}/orgs/{}{team}/models/{}", self.org, self.name)
    }
}

/// `rest`, an `ngc://` reference without its scheme, as a model and a version.
fn parse(rest: &str) -> Result<(Model<'_>, Option<&str>)> {
    const EXPECTED: &str = "expected ngc://org[/team]/model[:version]";
    if let Some((whole, _)) = rest.split_once('?') {
        bail!(
            "ngc://{rest}: llmman pulls a whole model version, not one file of it; \
             use ngc://{whole}"
        );
    }
    let (path, version) = match rest.split_once(':') {
        Some((path, version)) => (path, Some(version)),
        None => (rest, None),
    };
    let parts: Vec<&str> = path.split('/').collect();
    let plain = |s: &&str| {
        !matches!(*s, "" | "." | "..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.+~".contains(&b))
    };
    ensure!(
        parts.iter().chain(&version).all(plain),
        "invalid NGC reference ngc://{rest}: {EXPECTED}"
    );
    let model = match parts[..] {
        [org, name] => Model {
            org,
            team: None,
            name,
        },
        [org, team, name] => Model {
            org,
            team: Some(team),
            name,
        },
        _ => bail!("invalid NGC reference ngc://{rest}: {EXPECTED}"),
    };
    Ok((model, version))
}

// ---------------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------------

struct Key {
    secret: Secret,
    /// Where it was found, for an error.
    from: &'static str,
}

/// The key a pull sends: the environment's, else the stored login's, as for
/// Hugging Face.
fn find_key(
    env: impl Fn(&str) -> Option<String>,
    stored: impl FnOnce() -> Option<String>,
) -> Option<Key> {
    let key = |value: String, from| {
        let value = value.trim();
        (!value.is_empty()).then(|| Key {
            secret: Secret::new(value.to_string()),
            from,
        })
    };
    KEY_VARS
        .iter()
        .find_map(|var| key(env(var)?, *var))
        .or_else(|| key(stored()?, STORED_LOGIN))
}

fn stored_key(store: Option<Store>) -> Option<String> {
    match store?.get(HOST)? {
        Credential::ApiKey { key, .. } => Some(key),
        _ => None,
    }
}

/// Whether `llmman login` and `logout` take `server` for NGC's API. `nvcr.io`, its
/// container registry, has a registry login.
pub(crate) fn is_login_host(server: &str) -> bool {
    server.eq_ignore_ascii_case(HOST)
}

/// Checks `key` with NGC, then stores it for every later pull.
pub(crate) fn login(key: &str) -> Result<()> {
    let store = Store::user().context("no home directory to keep the login in")?;
    tokio::runtime::Runtime::new()?.block_on(login_at(API_BASE, AUTHN, key, &store))?;
    if let Some(var) = KEY_VARS
        .iter()
        .find(|v| std::env::var(v).is_ok_and(|k| !k.trim().is_empty()))
    {
        println!("note: {var} is set in the environment and is used before this login");
    }
    Ok(())
}

async fn login_at(base: &str, authn: &str, key: &str, store: &Store) -> Result<()> {
    let key = find_key(|_| None, || Some(key.to_string())).context("no key was given")?;
    let secret = key.secret.expose().to_string();
    let api = Api::new(base, authn, Some(key))?;
    let checked = match secret.starts_with(PERSONAL_KEY) {
        true => api.send(&format!("{base}/users/me")).await.map(drop),
        false => api.exchange(None).await.map(drop),
    };
    checked.map_err(|e| match status_of(&e) {
        Some(401 | 403) => anyhow!("NGC did not accept this key; make one at {KEYS_PAGE}"),
        _ => e.context("could not check the key with NGC"),
    })?;
    store.put(
        HOST,
        Credential::ApiKey {
            key: secret,
            flow: None,
        },
    )
}

/// Whether there was a login to remove.
pub(crate) fn logout() -> Result<bool> {
    Store::user()
        .context("no home directory to keep logins in")?
        .remove(HOST)
}

// ---------------------------------------------------------------------------
// The API
// ---------------------------------------------------------------------------

struct Api {
    base: String,
    authn: String,
    http: reqwest::Client,
    key: Option<Key>,
    /// What is sent for `key`: itself, or the token it was exchanged for.
    bearer: Mutex<Option<Secret>>,
}

fn refusal_in(err: &anyhow::Error) -> Option<&HttpStatusError> {
    err.chain().find_map(|e| e.downcast_ref())
}

fn status_of(err: &anyhow::Error) -> Option<u16> {
    refusal_in(err).map(|e| e.status)
}

impl Api {
    fn live() -> Result<Self> {
        let key = find_key(|v| std::env::var(v).ok(), || stored_key(Store::user()));
        Self::new(API_BASE, AUTHN, key)
    }

    fn new(base: &str, authn: &str, key: Option<Key>) -> Result<Self> {
        let personal = key
            .as_ref()
            .filter(|k| k.secret.expose().starts_with(PERSONAL_KEY))
            .map(|k| k.secret.clone());
        Ok(Self {
            base: base.to_string(),
            authn: authn.to_string(),
            http: crate::hf::api_client()?,
            key,
            bearer: Mutex::new(personal),
        })
    }

    fn origin(&self) -> Option<String> {
        let base = url::Url::parse(&self.base).ok()?;
        Some(base.origin().ascii_serialization())
    }

    /// `model`'s URL on the route that goes with having a key or not.
    fn model_url(&self, model: &Model<'_>) -> String {
        let Self { base, .. } = self;
        let Model { org, team, name } = model;
        if self.key.is_none() {
            return format!("{base}/models/{model}");
        }
        let team = team.map(|t| format!("/team/{t}")).unwrap_or_default();
        format!("{base}/org/{org}{team}/models/{name}")
    }

    fn file_url(&self, model: &Model<'_>, version: &str, path: &str) -> Result<url::Url> {
        let mut url = url::Url::parse(&self.model_url(model))?;
        url.path_segments_mut()
            .map_err(|()| anyhow!("not a base URL: {}", self.base))?
            .extend(["versions", version, "files"])
            .extend(path.split('/'));
        Ok(url)
    }

    /// Reqwest drops the header when a redirect leaves the host.
    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &*self.bearer.lock().unwrap() {
            Some(bearer) => request.bearer_auth(bearer.expose()),
            None => request,
        }
    }

    async fn send(&self, url: &str) -> Result<reqwest::Response> {
        send(url, || self.authorize(self.http.get(url))).await
    }

    async fn get<T: DeserializeOwned>(&self, url: &str) -> Result<T> {
        let answer = self.send(url).await?;
        answer.json().await.with_context(|| format!("GET {url}"))
    }

    /// Every page of the listing at `url`.
    async fn list<T>(&self, url: &str, items: impl Fn(Page) -> Vec<T>) -> Result<Vec<T>> {
        let mut all = Vec::new();
        for number in 0.. {
            let page: Page = self.get(&format!("{url}?page-number={number}")).await?;
            let pages = page.pagination_info.total_pages;
            let got = items(page);
            let done = got.is_empty() || number + 1 >= pages;
            all.extend(got);
            if done {
                break;
            }
        }
        Ok(all)
    }

    async fn files(&self, model: &Model<'_>, version: &str) -> Result<Vec<Listed>> {
        let url = format!("{}/versions/{version}/files", self.model_url(model));
        let files = self.list(&url, |page| page.model_files).await?;
        files.into_iter().map(Listed::try_from).collect()
    }

    /// The version that `asked` stands for: with none, or `latest` where there is
    /// no version of that name, the newest one NGC names.
    async fn version(&self, model: &Model<'_>, asked: Option<&str>) -> Result<String> {
        if let Some(version) = asked.filter(|v| *v != "latest") {
            return Ok(version.to_string());
        }
        let url = self.model_url(model);
        let newest = self.get::<ModelAnswer>(&url).await?.model.latest;
        if asked.is_some() && newest.as_deref() != asked {
            match self.send(&format!("{url}/versions/latest")).await {
                Ok(_) => return Ok("latest".to_string()),
                Err(e) if status_of(&e) == Some(404) => {}
                Err(e) => return Err(e),
            }
        }
        let newest = newest.filter(|v| !v.is_empty());
        match newest {
            Some(version) => Ok(version),
            None => bail!(
                "NGC does not say which version of {model} is the newest.{}",
                self.suggest(model, None).await
            ),
        }
    }

    /// Lines naming the newest versions that can have weights, but for the one
    /// `tried`, and how to pull one; else the model's page.
    async fn suggest(&self, model: &Model<'_>, tried: Option<&str>) -> String {
        let url = format!("{}/versions", self.model_url(model));
        let mut versions = self
            .list(&url, |page| page.model_versions)
            .await
            .unwrap_or_default();
        versions.retain(|v| v.total_size_in_bytes >= WEIGHTS_MIN && Some(&*v.version_id) != tried);
        // RFC 3339 in UTC, which sorts as text.
        versions.sort_by(|a, b| b.created_date.cmp(&a.created_date));
        let Some(first) = versions.first() else {
            return format!(" See {}", model.page());
        };
        let mut lines = String::from(" Its newest larger versions:\n");
        for v in versions.iter().take(SUGGESTED) {
            let date = v.created_date.get(..10).unwrap_or_default();
            let size = crate::fmt::human_size(v.total_size_in_bytes);
            lines += &format!("  {}  {size}  {date}\n", v.version_id);
        }
        lines
            + &format!(
                "Name one, for example: llmman pull ngc://{model}:{}",
                first.version_id
            )
    }

    /// The token `key`, one that is not a personal key, stands for, limited to
    /// `model`'s org and team, and how long it lasts.
    async fn exchange(&self, model: Option<&Model<'_>>) -> Result<Option<Duration>> {
        let Some(key) = &self.key else {
            return Ok(None);
        };
        let mut url = format!("{}/token?service=ngc", self.authn);
        if let Some(Model { org, team, .. }) = model {
            url += &format!("&scope=group/ngc:{org}");
            if let Some(team) = team {
                url += &format!("&scope=group/ngc:{org}/{team}");
            }
        }
        let request = || {
            let request = self.http.get(&url);
            request.basic_auth("$oauthtoken", Some(key.secret.expose()))
        };
        let answer: TokenAnswer = send(&url, request)
            .await?
            .json()
            .await
            .context("NGC's token answer")?;
        *self.bearer.lock().unwrap() = Some(Secret::new(answer.token));
        let lasts = u64::try_from(answer.expires_in).ok().filter(|s| *s > 0);
        Ok(lasts.map(Duration::from_secs))
    }

    /// Gets the token for a key that needs one.
    async fn sign_in(&self, model: &Model<'_>) -> Result<Option<Duration>> {
        let has_bearer = self.bearer.lock().unwrap().is_some();
        if has_bearer {
            return Ok(None);
        }
        self.exchange(Some(model)).await
    }

    /// Renews a token that lasts `lasts` at half its life, for a long download.
    async fn keep_signed_in(&self, model: &Model<'_>, lasts: Option<Duration>) -> Infallible {
        let Some(mut lasts) = lasts else {
            loop {
                std::future::pending::<()>().await;
            }
        };
        loop {
            tokio::time::sleep(lasts / 2).await;
            match self.exchange(Some(model)).await {
                Ok(renewed) => lasts = renewed.unwrap_or(lasts),
                Err(e) => {
                    eprintln!("[llmman] could not renew the NGC token: {e:#}");
                    lasts = Duration::from_secs(60);
                }
            }
        }
    }

    /// Whether the catalog, which lists gated models too, has no `model`.
    async fn guests_find_nothing(&self, model: &Model<'_>) -> bool {
        let url = format!("{}/models/{model}", self.base);
        let answer = send(&url, || self.http.get(&url)).await;
        answer.is_err_and(|e| status_of(&e) == Some(404))
    }

    /// `err` as what to do about it, if NGC refused `ngc://{rest}` or does not have it.
    async fn explain(
        &self,
        rest: &str,
        model: &Model<'_>,
        version: Option<&str>,
        err: anyhow::Error,
    ) -> anyhow::Error {
        // What the host that files are downloaded from answers says nothing
        // about the key or the model.
        let status = refusal_in(&err)
            .filter(|e| e.origin.is_none() || e.origin == self.origin())
            .map(|e| e.status);
        let page = model.page();
        match (&self.key, status) {
            (None, Some(401..=403)) => anyhow!(
                "ngc://{rest} needs an NGC key: ask for access at {page}, then run \
                 `llmman login {HOST}` with a key from {KEYS_PAGE} and pull again. \
                 NGC_API_KEY works too, in the environment of the llmman daemon."
            ),
            (Some(key), Some(401)) => anyhow!(
                "NGC did not accept the key from {} for ngc://{rest}. Make a new one at \
                 {KEYS_PAGE} and {}.",
                key.from,
                match key.from {
                    STORED_LOGIN => format!("run {STORED_LOGIN}"),
                    var => format!("set {var} to it, or unset {var} to use {STORED_LOGIN}"),
                }
            ),
            // With a key, NGC's answer for a model that does not exist too.
            (Some(key), Some(403)) if self.guests_find_nothing(model).await => {
                source_not_found(anyhow!(
                    "NGC has no model {model}, or none that the key from {} may see. Search for \
                     it at {CATALOG}/models",
                    key.from
                ))
            }
            (Some(key), Some(402 | 403)) => anyhow!(
                "The NGC account of the key from {} has no access to ngc://{rest}. Ask for it \
                 at {page}, or use the key of an account that has it.",
                key.from
            ),
            (_, Some(404)) => {
                let known = match version {
                    Some(_) => self.send(&self.model_url(model)).await.is_ok(),
                    None => false,
                };
                source_not_found(match version {
                    Some(version) if known => anyhow!(
                        "NGC has no version {version} of {model}.{}",
                        self.suggest(model, None).await
                    ),
                    _ => anyhow!("NGC has no model {model}. Search for it at {CATALOG}/models"),
                })
            }
            _ => err,
        }
    }
}

/// Sends the request `build` makes; `url` names it in an error.
async fn send(url: &str, build: impl Fn() -> reqwest::RequestBuilder) -> Result<reqwest::Response> {
    let label = format!("GET {url}");
    let attempt = || async {
        let request = build().header(reqwest::header::ACCEPT, "application/json");
        let answer = request.send().await.with_context(|| label.clone())?;
        let status = answer.status();
        if status.is_success() {
            return Ok(Ok(answer));
        }
        let refused = HttpStatusError::new(label.clone(), status.as_u16(), answer.headers());
        match status.as_u16() {
            429 => Err(refused.into()),
            // The caller's to explain, so not one for `probe` to print.
            _ => Ok(Err(refused)),
        }
    };
    Ok(client::probe(&label, attempt).await??)
}

fn has_weights(files: &[Listed]) -> bool {
    files
        .iter()
        .any(|f| super::classify_file(&f.path) == oci::MEDIA_TYPE_MODEL_WEIGHT_RAW)
}

// ---------------------------------------------------------------------------
// Pulling
// ---------------------------------------------------------------------------

/// `reference` is the full `ngc://…` reference, kept verbatim as the
/// stored ref; `rest` is it with the scheme stripped.
pub(crate) async fn pull(reference: &str, rest: &str, target: &Target<'_>) -> Result<()> {
    pull_with(Api::live, reference, rest, target).await
}

async fn pull_with(
    api: impl FnOnce() -> Result<Api>,
    reference: &str,
    rest: &str,
    target: &Target<'_>,
) -> Result<()> {
    let (model, asked) = parse(rest)?;
    if target.report_cached(reference, &model.to_string())? {
        return Ok(());
    }
    let api = api()?;
    let mut version = asked.map(str::to_string);
    let pulled = async {
        let lasts = api.sign_in(&model).await?;
        let found = api.version(&model, asked).await?;
        if asked != Some(&found) {
            let notice = format!("{reference}: using version {found}, the newest NGC names");
            eprintln!("[llmman] {notice}");
            progress::notify(target.progress_key, notice);
        }
        let version = &*version.insert(found);
        let files = super::packable(api.files(&model, version).await?);
        if !has_weights(&files) {
            let what = match asked == Some(version) {
                true => format!("ngc://{rest}"),
                false => format!("the newest version of ngc://{rest}, {version},"),
            };
            bail!(
                "{what} has no model weights llmman can use, so nothing was pulled.{}",
                api.suggest(&model, Some(version)).await
            );
        }
        let dl = crate::hf::download_client()?;
        let urls = files
            .iter()
            .map(|f| Ok((f.path.as_str(), api.file_url(&model, version, &f.path)?)))
            .collect::<Result<std::collections::HashMap<_, _>>>()?;
        let fetch = super::fetch_listed(reference, target, "ngc", "NGC", &files, |f| {
            api.authorize(dl.get(urls[f.path.as_str()].clone()))
        });
        let packed = tokio::select! {
            packed = fetch => packed?,
            never = api.keep_signed_in(&model, lasts) => match never {},
        };
        super::pack_revision(
            target,
            reference,
            &model.to_string(),
            version,
            packed,
            format!("no model files found in NGC model {model}"),
        )
    }
    .await;
    match pulled {
        Ok(()) => Ok(()),
        Err(e) => Err(api.explain(rest, &model, version.as_deref(), e).await),
    }
}

/// Whether NGC has another version, or other files in it, than the stored
/// manifest `stored` was pulled from.
pub(crate) async fn moved(rest: &str, layout_dir: &std::path::Path, stored: &str) -> Result<bool> {
    moved_with(Api::live()?, rest, layout_dir, stored).await
}

async fn moved_with(
    api: Api,
    rest: &str,
    layout_dir: &std::path::Path,
    stored: &str,
) -> Result<bool> {
    let (model, asked) = parse(rest)?;
    let manifest: oci::Manifest = serde_json::from_slice(&oci::read_blob(layout_dir, stored)?)?;
    let recorded = |key: &str| manifest.annotations.as_ref()?.get(key).cloned();
    let had = recorded(oci::ANNOTATION_REVISION)
        .filter(|_| recorded(oci::ANNOTATION_REPO).is_some_and(|r| r == model.to_string()))
        .with_context(|| {
            format!("it does not say which version of {model} it is, so it may have been made here")
        })?;
    let mut version = asked.map(str::to_string);
    let checked = async {
        api.sign_in(&model).await?;
        let version = &*version.insert(api.version(&model, asked).await?);
        let files = super::packable(api.files(&model, version).await?);
        if !has_weights(&files) {
            bail!("its newest version, {version}, has no model weights llmman can use");
        }
        if *version != had {
            return Ok(true);
        }
        let layers: std::collections::HashMap<&str, &oci::Descriptor> = manifest
            .layers
            .iter()
            .filter_map(|l| Some((l.annotations.as_ref()?.get(oci::ANNOTATION_FILEPATH)?, l)))
            .map(|(path, layer)| (path.as_str(), layer))
            .collect();
        let same = |f: &Listed| {
            layers
                .get(f.path.as_str())
                .is_some_and(|l| match &f.sha256 {
                    Some(hex) => l.digest.strip_prefix("sha256:") == Some(hex),
                    None => l.size == f.size,
                })
        };
        Ok(files.len() != layers.len() || !files.iter().all(same))
    }
    .await;
    match checked {
        Ok(moved) => Ok(moved),
        Err(e) => Err(api.explain(rest, &model, version.as_deref(), e).await),
    }
}

#[cfg(test)]
mod tests;
