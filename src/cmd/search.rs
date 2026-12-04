//! `llmman search` — find models on Docker Hub and Hugging Face.
//!
//! Both registries are queried at once; Docker Hub's rows come first,
//! since `docker.io/ai/` is where a bare `llmman run <name>` already
//! looks. Every NAME printed is fully qualified so it pastes straight
//! into `run`/`pull` (a bare `ai/qwen3` would resolve to hf.co).
//!
//! Docker Hub is queried through its website's search API
//! (`hub.docker.com/api/search/v4`, no credentials). Hub reports the
//! manifest media types pushed to each repo; only repos carrying a CNCF
//! ModelPack manifest are listed, since that is the format `pull` reads.
//! Repos published solely in Docker Model Runner's own format
//! (`application/vnd.docker.ai.model.config.v0.1+json`) are left out.
//! Hugging Face goes through `hf::api::search_models`, with the user's
//! token when configured.
//!
//! The CLI adds a FIT column (and `--json` includes `size` and `fit`);
//! it costs a request per row, so `/llmman/search` omits them unless
//! `fit=1` is passed.

use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use futures::{stream, StreamExt};
use serde::{Deserialize, Serialize};

use crate::fmt::{
    columns, human_count, paint, relative_time_rfc3339, stdout_color, GREEN, RED, YELLOW,
};
use crate::{hf, hostgpu};

/// Docker Hub's website search API; not part of the OCI registry
/// protocol, so it doesn't go through the Go shim.
const DOCKER_HUB_SEARCH_URL: &str = "https://hub.docker.com/api/search/v4";

/// Page size requested from Docker Hub, and the cap on `--limit`.
pub const MAX_LIMIT: u32 = 64;

/// Rows per registry when `--limit` is not given.
pub const DEFAULT_LIMIT: u32 = 25;

/// The manifest media type of a CNCF ModelPack artifact.
const MODELPACK_MANIFEST: &str = "application/vnd.cncf.model.manifest.v1+json";

const FIT_HELP: &str = "\
FIT is the percent of this machine's model memory (GPU, else RAM) that a \
row's default download takes, weights only. Green is up to 60%, yellow up \
to 90%, red above; `-` is unknown. Colors show only on a terminal, and not \
with NO_COLOR set.";

/// Size lookups in flight at once for FIT.
const SIZE_LOOKUPS: usize = 16;

/// All of FIT's lookups and the memory probe get this long; rows still
/// unanswered show `-`.
const FIT_BUDGET: Duration = Duration::from_secs(10);

#[derive(Args, Debug)]
#[command(after_help = FIT_HELP)]
pub struct SearchArgs {
    /// Do not pipe output into a pager
    #[arg(long)]
    pub no_pager: bool,
    /// Text to match against model names and descriptions
    #[arg(value_name = "QUERY")]
    pub query: String,

    /// Maximum number of results to show from each registry
    #[arg(
        long,
        short = 'n',
        default_value_t = DEFAULT_LIMIT,
        value_parser = clap::value_parser!(u32).range(1..=MAX_LIMIT as i64)
    )]
    pub limit: u32,

    /// Only search one registry instead of both
    #[arg(long, value_enum)]
    pub registry: Option<Registry>,

    /// Print results as JSON (including `size` and `fit`)
    #[arg(long)]
    pub json: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Registry {
    /// Docker Hub (docker.io)
    #[value(alias = "docker.io", alias = "hub")]
    Docker,
    /// Hugging Face (hf.co)
    #[value(alias = "huggingface", alias = "hf.co")]
    Hf,
}

/// Why a [`FitInfo`] lookup could not determine a row's default download size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitError {
    /// Registry request failed (non-404 HTTP status, transport error, invalid
    /// JSON, or HTTP client setup failure).
    LookupFailed,
    /// Lookup did not finish within the shared fit budget.
    Timeout,
}

/// Default-download size and hardware fit for one [`Hit`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct FitInfo {
    /// Bytes `pull` downloads for the default variant, if known.
    pub size: Option<u64>,
    /// Percent of this machine's model memory `size` takes, rounded up,
    /// if both size and memory are known.
    pub fit: Option<u64>,
    /// Present only when the size lookup failed or timed out, distinguishing
    /// an unavailable lookup from a repo with no known default size.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_error: Option<FitError>,
}

impl FitInfo {
    fn error(kind: FitError) -> Self {
        Self {
            size: None,
            fit: None,
            fit_error: Some(kind),
        }
    }
}

/// One table row, from either registry; also a `/llmman/search` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Hit {
    /// Fully qualified reference, ready for `llmman run`/`pull`.
    pub name: String,
    /// Docker Hub pulls; Hugging Face (last-30-day) downloads.
    pub pulls: Option<u64>,
    /// Docker Hub stars; Hugging Face likes.
    pub likes: Option<u64>,
    /// RFC 3339 timestamp of the last update, if reported.
    pub updated: Option<String>,
    /// Default-download `size` and `fit` percent, present only when looked
    /// up (`llmman search --json` and `/llmman/search?fit=1`).
    #[serde(flatten)]
    pub fit: Option<FitInfo>,
}

pub fn run(args: &SearchArgs) -> Result<()> {
    let query = args.query.trim();
    anyhow::ensure!(!query.is_empty(), "search query must not be empty");

    let runtime = tokio::runtime::Runtime::new().context("start tokio runtime")?;
    let mut hits = runtime.block_on(search(query, args.limit, args.registry))?;

    if hits.is_empty() {
        if args.json {
            runtime.shutdown_background();
            return crate::pager::emit("search", "[]\n", false);
        }
        anyhow::bail!("no models found for {query:?}");
    }
    let fits = runtime.block_on(fits(&hits));
    let out = if args.json {
        attach_fits(&mut hits, &fits);
        render_json(&hits)?
    } else {
        render(&hits, &fits, stdout_color())
    };
    // Not `drop`, which would wait out a hung memory probe.
    runtime.shutdown_background();
    crate::pager::emit("search", &out, !args.no_pager && !args.json)
}

/// Docker Hub's rows first. With both registries selected, one failing
/// is a warning and the other's rows still print; both failing is an
/// error. Also `llmman serve`'s `/llmman/search`.
pub async fn search(query: &str, limit: u32, registry: Option<Registry>) -> Result<Vec<Hit>> {
    let client = hf::api_client()?;
    match registry {
        Some(Registry::Docker) => search_docker_hub(&client, query, limit).await,
        Some(Registry::Hf) => search_hugging_face(&client, query, limit).await,
        None => {
            let (docker, hugging_face) = tokio::join!(
                search_docker_hub(&client, query, limit),
                search_hugging_face(&client, query, limit),
            );
            both(docker, hugging_face)
        }
    }
}

/// What `llmman serve`'s Models page lists before any search: Docker
/// Hub's most pulled models, which Docker's own `ai/` ones lead, then
/// Hugging Face's most downloaded GGUF text-generation repos, the kind
/// llama.cpp serves.
pub async fn popular(limit: u32) -> Result<Vec<Hit>> {
    let client = hf::api_client()?;
    let (docker, hugging_face) = tokio::join!(
        search_docker_hub(&client, "", limit),
        popular_hugging_face(&client, limit),
    );
    both(docker, hugging_face)
}

/// Docker Hub's rows, then Hugging Face's; one registry failing is a
/// warning, both an error.
fn both(docker: Result<Vec<Hit>>, hugging_face: Result<Vec<Hit>>) -> Result<Vec<Hit>> {
    match (docker, hugging_face) {
        (Ok(mut hits), Ok(more)) => {
            hits.extend(more);
            Ok(hits)
        }
        (Ok(hits), Err(e)) => {
            eprintln!("[llmman] Hugging Face search failed, showing Docker Hub only: {e:#}");
            Ok(hits)
        }
        (Err(e), Ok(hits)) => {
            eprintln!("[llmman] Docker Hub search failed, showing Hugging Face only: {e:#}");
            Ok(hits)
        }
        (Err(docker), Err(hugging_face)) => Err(docker
            .context(format!("Hugging Face: {hugging_face:#}"))
            .context("search failed on both registries")),
    }
}

// ---------------------------------------------------------------------------
// Docker Hub
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct HubSearchResponse {
    #[serde(default)]
    results: Vec<HubResult>,
}

#[derive(Debug, Deserialize)]
struct HubResult {
    /// `namespace/repo`, or a bare `repo` for the official `library/`
    /// namespace.
    name: String,
    #[serde(default)]
    star_count: u64,
    /// The exact figure; `pull_count` is a display string like `"500K+"`.
    #[serde(default)]
    raw_pull_count: Option<u64>,
    #[serde(default)]
    updated_at: Option<String>,
    #[serde(default)]
    archived: bool,
    /// Every manifest/config media type pushed to the repo.
    #[serde(default)]
    media_types: Vec<String>,
}

impl HubResult {
    /// A repo can hold several formats (Docker's `ai/` models are
    /// published in both), so this is "has one", not "has only this".
    fn is_modelpack(&self) -> bool {
        self.media_types.iter().any(|t| t == MODELPACK_MANIFEST)
    }
}

/// Two Hub queries, merged: `type=model` only matches repos carrying
/// Model Runner's media type, so it misses ModelPack-only repos like
/// `ai/qwen3.8`; the unfiltered query finds those. Both are sorted by
/// pulls, since Hub's relevance order puts every `<user>/qwen` image
/// ahead of `ai/qwen3.8`. Each fetches a full page since
/// [`docker_hub_hits`] drops most rows before the cut to `limit`. One
/// failing page is tolerated.
async fn search_docker_hub(client: &reqwest::Client, query: &str, limit: u32) -> Result<Vec<Hit>> {
    let page = |kind| async move {
        let url = docker_hub_search_url(query, kind)?;
        hf::api::get_json::<HubSearchResponse>(client, url.as_str(), None).await
    };
    let (typed, untyped) = tokio::join!(page(Some("model")), page(None));
    let pages = match (typed, untyped) {
        (Ok(a), Ok(b)) => vec![a, b],
        (Ok(a), Err(_)) | (Err(_), Ok(a)) => vec![a],
        (Err(e), Err(_)) => return Err(e.context("Docker Hub model search")),
    };
    Ok(docker_hub_hits(pages, limit))
}

/// One page, most pulled first, optionally limited to a Hub `type`.
fn docker_hub_search_url(query: &str, kind: Option<&'static str>) -> Result<reqwest::Url> {
    let size = MAX_LIMIT.to_string();
    let mut params = vec![
        ("query", query),
        ("from", "0"),
        ("size", size.as_str()),
        ("sort", "pull_count"),
        ("order", "desc"),
    ];
    params.extend(kind.map(|k| ("type", k)));
    reqwest::Url::parse_with_params(DOCKER_HUB_SEARCH_URL, params)
        .context("build Docker Hub search URL")
}

/// Filters and merges Hub pages, dropping repeats, most pulled first;
/// stable, so ties keep Hub's order.
fn docker_hub_hits(pages: Vec<HubSearchResponse>, limit: u32) -> Vec<Hit> {
    let mut seen = std::collections::HashSet::new();
    let mut rows: Vec<HubResult> = pages
        .into_iter()
        .flat_map(|r| r.results)
        .filter(|r| !r.archived && r.is_modelpack())
        .filter(|r| seen.insert(r.name.clone()))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.raw_pull_count.unwrap_or(0)));
    rows.into_iter()
        .take(limit as usize)
        .map(|r| {
            // Hub omits the official namespace; a pullable reference needs it.
            let name = if r.name.contains('/') {
                format!("docker.io/{}", r.name)
            } else {
                format!("docker.io/library/{}", r.name)
            };
            Hit {
                name,
                pulls: r.raw_pull_count,
                likes: Some(r.star_count),
                updated: r.updated_at,
                fit: None,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Hugging Face
// ---------------------------------------------------------------------------

async fn search_hugging_face(
    client: &reqwest::Client,
    query: &str,
    limit: u32,
) -> Result<Vec<Hit>> {
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    let models = hf::api::search_models(client, &endpoint, query, limit, token.as_deref()).await?;
    Ok(models.into_iter().map(hugging_face_hit).collect())
}

async fn popular_hugging_face(client: &reqwest::Client, limit: u32) -> Result<Vec<Hit>> {
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    let limit = limit.to_string();
    let url = reqwest::Url::parse_with_params(
        &format!("{endpoint}api/models"),
        [
            ("filter", "gguf"),
            ("pipeline_tag", "text-generation"),
            ("limit", limit.as_str()),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("expand[]", "lastModified"),
            ("expand[]", "downloads"),
            ("expand[]", "likes"),
        ],
    )
    .context("build HF popular-models URL")?;
    let models: Vec<hf::api::SearchHit> = hf::api::get_json(client, url.as_str(), token.as_deref())
        .await
        .context("HF popular models")?;
    Ok(models.into_iter().map(hugging_face_hit).collect())
}

fn hugging_face_hit(model: hf::api::SearchHit) -> Hit {
    Hit {
        name: format!("hf.co/{}", model.id),
        pulls: Some(model.downloads),
        likes: Some(model.likes),
        updated: model.last_modified,
        fit: None,
    }
}

// ---------------------------------------------------------------------------
// One result in detail: `llmman serve`'s `/llmman/search/model` and
// `/llmman/search/avatar`, for the web UI's Models page
// ---------------------------------------------------------------------------

/// What a search row expands to: every tag `pull` can take for it, with
/// its size, plus the repo's own facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelCard {
    pub name: String,
    /// The repo's page on its registry's website.
    pub page: String,
    pub pulls: Option<u64>,
    pub likes: Option<u64>,
    pub updated: Option<String>,
    pub license: Option<String>,
    /// Hugging Face's task tag (`text-generation`, ...).
    pub task: Option<String>,
    pub gated: bool,
    /// Hugging Face's tags, minus the `license:`/`region:` bookkeeping.
    pub tags: Vec<String>,
    pub variants: Vec<Variant>,
    /// The repo's README as its registry serves it (Markdown, often with
    /// HTML in it), cut at [`README_MAX`].
    pub readme: Option<String>,
}

/// Bytes of README kept: model cards run long, and the page shows the top.
const README_MAX: usize = 64 * 1024;

/// `text` cut at [`README_MAX`] bytes, on a character boundary.
fn cap_readme(mut text: String) -> String {
    if text.len() > README_MAX {
        let mut end = README_MAX;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("\n\n…");
    }
    text
}

/// One pullable tag of a repo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Variant {
    /// The full reference to pull, tag included.
    pub name: String,
    pub tag: String,
    /// Bytes `pull` downloads for it, when the registry says.
    pub size: Option<u64>,
    /// What `pull` takes when no tag is given.
    pub default: bool,
}

pub async fn model_card(name: &str) -> Result<ModelCard> {
    let client = hf::api_client()?;
    if let Some(repo) = name.strip_prefix("hf.co/") {
        hugging_face_card(&client, name, repo).await
    } else if let Some(repo) = name.strip_prefix("docker.io/") {
        docker_hub_card(&client, name, repo).await
    } else {
        anyhow::bail!("{name:?} is not a Docker Hub or Hugging Face search result")
    }
}

/// The image URL of the repo owner's avatar: `None` when the registry
/// says it has none, an error when the registry could not say.
pub async fn avatar(name: &str) -> Result<Option<String>> {
    let client = hf::api_client()?;
    let (owner, hub) = match (name.strip_prefix("hf.co/"), name.strip_prefix("docker.io/")) {
        (Some(repo), _) => (repo.split('/').next().unwrap_or(repo), false),
        (_, Some(repo)) => (repo.split('/').next().unwrap_or(repo), true),
        _ => return Ok(None),
    };
    // Each registry has separate org and user namespaces; an owner is in one.
    let urls: [String; 2] = if hub {
        ["orgs", "users"].map(|kind| format!("https://hub.docker.com/v2/{kind}/{owner}"))
    } else {
        let endpoint = hf::hf_endpoint("hf.co");
        ["organizations", "users"].map(|kind| format!("{endpoint}api/{kind}/{owner}/avatar"))
    };
    #[derive(Deserialize)]
    struct Account {
        #[serde(default, alias = "avatarUrl")]
        gravatar_url: Option<String>,
    }
    for url in urls {
        match hf::api::get_json::<Account>(&client, &url, None).await {
            Ok(a) => return Ok(a.gravatar_url.filter(|u| !u.is_empty())),
            Err(e) if is_not_found(&e) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

fn is_not_found(e: &anyhow::Error) -> bool {
    e.chain()
        .filter_map(|c| c.downcast_ref::<hf::client::HttpStatusError>())
        .any(|e| e.status == 404)
}

async fn hugging_face_card(client: &reqwest::Client, name: &str, repo: &str) -> Result<ModelCard> {
    let (owner, repo_name) = repo
        .split_once('/')
        .with_context(|| format!("{name:?}: expected hf.co/<owner>/<repo>"))?;
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    let info =
        hf::api::fetch_model_info(client, &endpoint, owner, repo_name, token.as_deref()).await?;
    let readme_url = format!(
        "{endpoint}{owner}/{repo_name}/raw/{}/README.md",
        info.commit()
    );
    let (files, readme) = tokio::join!(
        hf::api::fetch_files(
            client,
            &endpoint,
            owner,
            repo_name,
            info.commit(),
            token.as_deref()
        ),
        // One byte past the cap tells `cap_readme` the file went on.
        hf::api::get_prefix(client, &readme_url, token.as_deref(), README_MAX + 1),
    );
    let files = files?;
    // A repo without a README (404), or one that failed to load, still has a card.
    let readme = readme
        .ok()
        .map(|b| cap_readme(String::from_utf8_lossy(&b).into_owned()));
    Ok(ModelCard {
        name: name.to_owned(),
        page: format!("https://huggingface.co/{repo}"),
        pulls: info.downloads,
        likes: info.likes,
        updated: info.last_modified.clone(),
        license: info.license(),
        task: info.pipeline_tag.clone(),
        gated: info.gated(),
        tags: info
            .tags
            .iter()
            .filter(|t| !t.starts_with("license:") && !t.starts_with("region:"))
            .cloned()
            .collect(),
        variants: hugging_face_variants(name, &files),
        readme,
    })
}

/// A GGUF repo's quantizations, each a tag `hf::api::select_gguf` resolves
/// back to exactly the files it is listed with, plus the projector `pull`
/// adds, so what is shown is what `pull` fetches. A diffusion repo (whose
/// pull picks and adds files its own way) or a safetensors one is its one
/// default download, under the `:latest` a tagless pull is stored as. A
/// repo `pull` would refuse has none.
fn hugging_face_variants(name: &str, files: &[hf::api::HfFile]) -> Vec<Variant> {
    let size =
        |picked: &[hf::api::HfFile]| picked.iter().map(|f| f.size.max(0) as u64).sum::<u64>();
    let only = |size: Option<u64>| {
        vec![Variant {
            name: format!("{name}:latest"),
            tag: "latest".into(),
            size,
            default: true,
        }]
    };
    if hf::api::is_diffusion_repo(files) {
        // Pull refuses a split diffusion transformer, or none at all.
        return match hf::api::select_diffusion_gguf(files, "") {
            Ok(picked) if picked.len() == 1 => only(None),
            _ => Vec::new(),
        };
    }
    let Ok(default) = hf::api::select_gguf(files, "") else {
        let weights = hf::api::select_downloadable_hf_files(files);
        if weights.is_empty() {
            return Vec::new();
        }
        return only(Some(size(&weights)).filter(|&s| s > 0));
    };
    let projector = hf::api::select_mmproj(files).map_or(0, |f| f.size.max(0) as u64);
    let mut seen = std::collections::HashSet::new();
    let mut variants: Vec<Variant> = files
        .iter()
        .filter_map(|f| gguf_quant_label(&f.path))
        .filter(|label| seen.insert(label.to_uppercase()))
        .filter_map(|label| {
            let picked = hf::api::select_gguf(files, &label).ok()?;
            // Only a label that selects its own file: a substring of a
            // longer one (`Q4_K` of `Q4_K_M`) would pull something else.
            gguf_quant_label(&picked.first()?.path).filter(|l| l.eq_ignore_ascii_case(&label))?;
            Some(Variant {
                name: format!("{name}:{label}"),
                default: picked.first().map(|f| &f.path) == default.first().map(|f| &f.path),
                size: Some(size(&picked) + projector),
                tag: label,
            })
        })
        .collect();
    variants.sort_by_key(|v| v.size);
    variants
}

/// The Hub API's URL for one repo; `/tags` and `/tags/<tag>` hang off it.
fn docker_hub_repo_url(namespace: &str, repo_name: &str) -> String {
    format!("https://hub.docker.com/v2/namespaces/{namespace}/repositories/{repo_name}")
}

async fn docker_hub_tags(client: &reqwest::Client, base: &str) -> Result<Vec<HubTag>> {
    let mut url = Some(format!("{base}/tags?page_size=100"));
    let mut tags = Vec::new();
    for _ in 0..HUB_TAG_PAGES {
        let Some(next) = url.take() else { break };
        let page: HubTags = hf::api::get_json(client, &next, None).await?;
        tags.extend(page.results);
        url = page.next;
    }
    Ok(tags)
}

/// `Q4_K_M` from `Model-Q4_K_M.gguf` or `Model-Q4_K_M-00001-of-00002.gguf`;
/// `None` for a projector or importance matrix.
fn gguf_quant_label(path: &str) -> Option<String> {
    let base = path.rsplit('/').next().unwrap_or(path);
    let lower = base.to_lowercase();
    if !lower.ends_with(".gguf") || lower.contains("mmproj") || lower.contains("imatrix") {
        return None;
    }
    let stem = &base[..base.len() - ".gguf".len()];
    let stem = match stem.rsplit_once("-of-") {
        Some((head, total)) if total.chars().all(|c| c.is_ascii_digit()) => {
            head.rsplit_once('-').map(|(h, _)| h).unwrap_or(head)
        }
        _ => stem,
    };
    let label = stem.rsplit(['-', '.']).next()?;
    (!label.is_empty()).then(|| label.to_owned())
}

#[derive(Debug, Deserialize)]
struct HubTags {
    #[serde(default)]
    results: Vec<HubTag>,
    next: Option<String>,
}

/// A bound on the pages of tags read, only against a runaway repo: `ai/`
/// ones run to a couple of hundred tags, well inside it.
const HUB_TAG_PAGES: usize = 20;

#[derive(Debug, Deserialize)]
struct HubTag {
    name: String,
    #[serde(default)]
    full_size: Option<u64>,
    #[serde(default)]
    media_type: String,
}

#[derive(Debug, Deserialize)]
struct HubRepo {
    /// The repo's overview page, in Markdown.
    #[serde(default)]
    full_description: Option<String>,
    #[serde(default)]
    pull_count: Option<u64>,
    #[serde(default)]
    star_count: Option<u64>,
    #[serde(default)]
    last_updated: Option<String>,
}

async fn docker_hub_card(client: &reqwest::Client, name: &str, repo: &str) -> Result<ModelCard> {
    let (namespace, repo_name) = repo
        .split_once('/')
        .with_context(|| format!("{name:?}: expected docker.io/<namespace>/<repo>"))?;
    let base = docker_hub_repo_url(namespace, repo_name);
    let (info, tags) = tokio::join!(
        hf::api::get_json::<HubRepo>(client, &base, None),
        docker_hub_tags(client, &base),
    );
    let info = info.context("Docker Hub repository")?;
    let tags = tags.context("Docker Hub tags")?;
    let page = if namespace == "library" {
        format!("https://hub.docker.com/_/{repo_name}")
    } else {
        format!("https://hub.docker.com/r/{namespace}/{repo_name}")
    };
    Ok(ModelCard {
        name: name.to_owned(),
        page,
        pulls: info.pull_count,
        likes: info.star_count,
        updated: info.last_updated,
        license: None,
        task: None,
        gated: false,
        tags: Vec::new(),
        variants: tags
            .into_iter()
            .filter(|t| t.media_type == MODELPACK_MANIFEST)
            .map(|t| Variant {
                name: format!("{name}:{}", t.name),
                default: t.name == "latest",
                size: t.full_size,
                tag: t.name,
            })
            .collect(),
        readme: info
            .full_description
            .filter(|d| !d.trim().is_empty())
            .map(cap_readme),
    })
}

// ---------------------------------------------------------------------------
// Fit
// ---------------------------------------------------------------------------

/// Up to this percent of model memory is green, up to the next yellow,
/// above red: `fitOf` in `app/components/models/logic.ts`.
const FIT_OK_MAX: u64 = 60;
const FIT_TIGHT_MAX: u64 = 90;

/// Percent of `memory` that `size` bytes take, rounded up so it never
/// reads under a tier edge it has crossed. `None` if either is unknown.
fn fit_percent(size: u64, memory: u64) -> Option<u64> {
    if size == 0 || memory == 0 {
        return None;
    }
    let percent = (size as u128 * 100).div_ceil(memory as u128);
    Some(u64::try_from(percent).unwrap_or(u64::MAX))
}

fn fit_color(percent: u64) -> &'static str {
    match percent {
        p if p <= FIT_OK_MAX => GREEN,
        p if p <= FIT_TIGHT_MAX => YELLOW,
        _ => RED,
    }
}

/// Each hit's default download [`FitInfo`], in order; unknown fields are
/// `None`, and lookup failures/timeouts set `fit_error` (also debug-logged).
pub async fn fits(hits: &[Hit]) -> Vec<FitInfo> {
    if hits.is_empty() {
        return Vec::new();
    }
    let client = match hf::api_client() {
        Ok(client) => client,
        Err(e) => {
            crate::debug_log!("fit lookup client init failed: {e:#}");
            return vec![FitInfo::error(FitError::LookupFailed); hits.len()];
        }
    };
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    lookup_fits(
        &client,
        &endpoint,
        token.as_deref(),
        hits,
        FIT_BUDGET,
        |deadline| probe_model_memory(deadline, None),
    )
    .await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    Pending,
    Resolved(u64),
    Failed,
}

#[derive(Default)]
struct FitMemoryState {
    /// Cached model memory once a probe completes (or seeded at startup with
    /// aggregation peers).
    resolved: Option<u64>,
    /// Shared broadcast for a currently running probe; cleared only after the
    /// probe finishes (and, on timeout, after its child is killed and reaped).
    in_flight: Option<tokio::sync::watch::Receiver<ProbeOutcome>>,
}

/// Daemon-scoped cache and single-flight coordinator for model-memory probes
/// (GPU VRAM when present, else system RAM).
#[derive(Clone, Default)]
pub(crate) struct FitMemoryCache {
    state: std::sync::Arc<std::sync::Mutex<FitMemoryState>>,
}

impl FitMemoryCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn seeded(memory: u64) -> Self {
        Self {
            state: std::sync::Arc::new(std::sync::Mutex::new(FitMemoryState {
                resolved: Some(memory),
                in_flight: None,
            })),
        }
    }

    /// Seeds the cache only when a startup GPU probe succeeded (either GPU VRAM
    /// or a confirmed CPU-only host); leaves the cache empty on probe failure so
    /// subsequent `/llmman/search?fit=1` requests can retry GPU detection.
    pub(crate) fn from_startup_probe(probe: Option<(hostgpu::HostGpu, u64)>) -> Self {
        match probe {
            Some((_, vram)) => Self::seeded(hostgpu::memory_bytes(vram)),
            None => Self::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn get(&self) -> Option<u64> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolved
    }

    #[cfg(test)]
    pub(crate) fn has_in_flight(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight
            .is_some()
    }

    #[cfg(test)]
    pub(crate) fn set(&self, memory: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.resolved.get_or_insert(memory);
    }

    /// Resolves model memory via at most one in-flight probe at a time.
    /// Concurrent callers share the active probe instead of spawning extra
    /// probes; a probe that completes caches its result for future callers,
    /// while a timeout or failure falls back to `fallback_ram()` without
    /// poisoning the cache and only clears `in_flight` once the probe task has
    /// finished cleaning up.
    async fn resolve_with<P, Fut, F>(
        &self,
        deadline: tokio::time::Instant,
        probe: P,
        fallback_ram: F,
    ) -> u64
    where
        P: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Option<u64>> + Send + 'static,
        F: FnOnce() -> u64,
    {
        let mut rx = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bytes) = g.resolved {
                return bytes;
            }
            if let Some(existing) = &g.in_flight {
                existing.clone()
            } else {
                let (tx, rx) = tokio::sync::watch::channel(ProbeOutcome::Pending);
                g.in_flight = Some(rx.clone());
                let state = std::sync::Arc::clone(&self.state);
                tokio::spawn(async move {
                    struct ClearGuard {
                        state: std::sync::Arc<std::sync::Mutex<FitMemoryState>>,
                        tx: tokio::sync::watch::Sender<ProbeOutcome>,
                        done: bool,
                    }
                    impl Drop for ClearGuard {
                        fn drop(&mut self) {
                            if !self.done {
                                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                                g.in_flight = None;
                                let _ = self.tx.send(ProbeOutcome::Failed);
                            }
                        }
                    }

                    let mut guard = ClearGuard {
                        state,
                        tx,
                        done: false,
                    };
                    let result = probe().await;
                    let outcome = {
                        let mut g = guard.state.lock().unwrap_or_else(|e| e.into_inner());
                        g.in_flight = None;
                        match result {
                            Some(bytes) => {
                                let cached = *g.resolved.get_or_insert(bytes);
                                ProbeOutcome::Resolved(cached)
                            }
                            None => ProbeOutcome::Failed,
                        }
                    };
                    let _ = guard.tx.send(outcome);
                    guard.done = true;
                });
                rx
            }
        };

        let wait = rx.wait_for(|o| *o != ProbeOutcome::Pending);
        let outcome = match tokio::time::timeout_at(deadline, wait).await {
            Ok(Ok(outcome)) => *outcome,
            Ok(Err(_)) => {
                crate::debug_log!("fit memory probe failed; falling back to system RAM");
                return fallback_ram();
            }
            Err(_) => {
                crate::debug_log!("fit memory probe timed out; falling back to system RAM");
                return fallback_ram();
            }
        };
        match outcome {
            ProbeOutcome::Resolved(bytes) => bytes,
            ProbeOutcome::Failed | ProbeOutcome::Pending => {
                crate::debug_log!("fit memory probe timed out; falling back to system RAM");
                fallback_ram()
            }
        }
    }
}

/// Same lookups as [`fits`], caching the host's model memory (GPU VRAM when
/// present, else system RAM) in `memory` and coalescing concurrent probes so a
/// long-lived daemon never piles up probe subprocesses across
/// `/llmman/search?fit=1` requests.
pub(crate) async fn fits_cached(hits: &[Hit], memory: &FitMemoryCache) -> Vec<FitInfo> {
    if hits.is_empty() {
        return Vec::new();
    }
    let client = match hf::api_client() {
        Ok(client) => client,
        Err(e) => {
            crate::debug_log!("fit lookup client init failed: {e:#}");
            return vec![FitInfo::error(FitError::LookupFailed); hits.len()];
        }
    };
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    lookup_fits(
        &client,
        &endpoint,
        token.as_deref(),
        hits,
        FIT_BUDGET,
        |deadline| probe_model_memory(deadline, Some(memory)),
    )
    .await
}

async fn probe_model_memory(deadline: tokio::time::Instant, cache: Option<&FitMemoryCache>) -> u64 {
    match cache {
        Some(cache) => {
            cache
                .resolve_with(
                    deadline,
                    || async {
                        hostgpu::detect_with_vram_timeout(FIT_BUDGET)
                            .await
                            .map(|(_, vram)| hostgpu::memory_bytes(vram))
                    },
                    || hostgpu::memory_bytes(0),
                )
                .await
        }
        None => {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            match tokio::time::timeout_at(deadline, hostgpu::detect_with_vram_timeout(remaining))
                .await
            {
                Ok(Some((_, vram))) => hostgpu::memory_bytes(vram),
                Ok(None) | Err(_) => {
                    crate::debug_log!(
                        "fit memory probe failed or timed out; falling back to system RAM"
                    );
                    hostgpu::memory_bytes(0)
                }
            }
        }
    }
}

async fn lookup_fits<M, MFut>(
    client: &reqwest::Client,
    endpoint: &str,
    token: Option<&str>,
    hits: &[Hit],
    budget: Duration,
    resolve_memory: M,
) -> Vec<FitInfo>
where
    M: FnOnce(tokio::time::Instant) -> MFut,
    MFut: std::future::Future<Output = u64>,
{
    let deadline = tokio::time::Instant::now() + budget;
    // Unordered, so a stalled lookup does not hold up the rest.
    let names: Vec<(usize, String)> = hits
        .iter()
        .enumerate()
        .map(|(i, hit)| (i, hit.name.clone()))
        .collect();
    let size_lookups = async {
        stream::iter(names)
            .map(|(i, name)| async move {
                let size = default_size(client, endpoint, token, &name);
                let outcome = match tokio::time::timeout_at(deadline, size).await {
                    Ok(res) => res,
                    Err(_) => {
                        crate::debug_log!("fit lookup for {name} timed out");
                        Err(FitError::Timeout)
                    }
                };
                (i, outcome)
            })
            .buffer_unordered(SIZE_LOOKUPS)
            .collect::<Vec<_>>()
            .await
    };
    // A subprocess on Linux/Windows, so it runs alongside the lookups.
    let (found, memory) = tokio::join!(size_lookups, resolve_memory(deadline));
    let mut outcomes: Vec<Result<Option<u64>, FitError>> = vec![Ok(None); hits.len()];
    for (i, outcome) in found {
        outcomes[i] = outcome;
    }
    outcomes
        .into_iter()
        .map(|outcome| match outcome {
            Ok(size) => FitInfo {
                size,
                fit: size.and_then(|s| fit_percent(s, memory)),
                fit_error: None,
            },
            Err(kind) => FitInfo::error(kind),
        })
        .collect()
}

/// Attaches looked-up [`FitInfo`] rows onto `hits` in place so JSON output
/// includes `size` and `fit` (plus `fit_error` on lookup failure/timeout) on
/// every row.
pub fn attach_fits(hits: &mut [Hit], fits: &[FitInfo]) {
    for (hit, info) in hits.iter_mut().zip(fits) {
        hit.fit = Some(*info);
    }
}

fn is_http_not_found(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|e| e.downcast_ref::<hf::client::HttpStatusError>())
        .any(|e| e.status == 404)
}

/// Bytes `pull` downloads for `name` with no tag: the default variant of
/// its web UI card. `Ok(None)` means the repo genuinely has no known default
/// download size (missing `:latest`/`main` or no pullable weights); `Err`
/// means the registry lookup itself failed.
async fn default_size(
    client: &reqwest::Client,
    endpoint: &str,
    token: Option<&str>,
    name: &str,
) -> Result<Option<u64>, FitError> {
    if let Some(repo) = name.strip_prefix("hf.co/") {
        let Some((owner, repo_name)) = repo.split_once('/') else {
            return Ok(None);
        };
        let url = hf::api::files_url(endpoint, owner, repo_name, "main");
        match hf::api::try_get_json_quiet::<Vec<hf::api::HfFile>>(client, &url, token).await {
            Ok(files) => Ok(hugging_face_variants(name, &files)
                .into_iter()
                .find(|v| v.default)
                .and_then(|v| v.size)),
            Err(e) if is_http_not_found(&e) => Ok(None),
            Err(e) => {
                crate::debug_log!("fit lookup for {name} failed: {e:#}");
                Err(FitError::LookupFailed)
            }
        }
    } else {
        let Some((namespace, repo_name)) = name
            .strip_prefix("docker.io/")
            .and_then(|r| r.split_once('/'))
        else {
            return Ok(None);
        };
        let url = format!("{}/tags/latest", docker_hub_repo_url(namespace, repo_name));
        match hf::api::try_get_json_quiet::<HubTag>(client, &url, None).await {
            Ok(tag) => Ok(tag
                .full_size
                .filter(|_| tag.media_type == MODELPACK_MANIFEST)),
            Err(e) if is_http_not_found(&e) => Ok(None),
            Err(e) => {
                crate::debug_log!("fit lookup for {name} failed: {e:#}");
                Err(FitError::LookupFailed)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// `list`-style columns; with `color`, each FIT is painted by its tier.
/// `fits` runs alongside `hits`.
fn render(hits: &[Hit], fits: &[FitInfo], color: bool) -> String {
    let dash = || "-".to_string();
    let header = ["NAME", "PULLS", "LIKES", "UPDATED", "FIT"].map(String::from);
    let mut rows = vec![header.to_vec()];
    for (h, info) in hits.iter().zip(fits) {
        rows.push(vec![
            h.name.clone(),
            h.pulls.map(human_count).unwrap_or_else(dash),
            h.likes.map(|n| n.to_string()).unwrap_or_else(dash),
            h.updated
                .as_deref()
                .map(relative_time_rfc3339)
                .unwrap_or_else(dash),
            info.fit
                .map_or_else(dash, |p| paint(&format!("{p}%"), fit_color(p), color)),
        ]);
    }
    columns(&rows, 4)
}

fn render_json(hits: &[Hit]) -> Result<String> {
    Ok(format!("{}\n", serde_json::to_string_pretty(hits)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relevance order buries `ai/qwen3.8` under `<user>/qwen` images;
    /// both pages must ask for pull-count order.
    #[test]
    fn docker_hub_search_url_sorts_by_pulls() {
        for (kind, suffix) in [(Some("model"), "&type=model"), (None, "")] {
            let url = docker_hub_search_url("qwen", kind).unwrap();
            assert_eq!(
                url.as_str(),
                format!(
                    "{DOCKER_HUB_SEARCH_URL}?query=qwen&from=0&size=64\
                     &sort=pull_count&order=desc{suffix}"
                )
            );
        }
    }

    /// A `type=model` page and an unfiltered page, plus rows that must
    /// not print: Model Runner-only, archived, a container image, a raw
    /// Hugging Face mirror, one repeated across pages, and one past
    /// `limit`. ModelPack-only `ai/qwen3.8` appears only on the
    /// unfiltered page and must print, ranked by pulls among the first
    /// page's rows.
    #[test]
    fn docker_hub_rows_become_pullable_references() {
        let typed = r#"{"total": 4, "results": [
            {"name": "ai/qwen3", "short_description": "Qwen3 LLM", "star_count": 210,
             "pull_count": "500K+", "raw_pull_count": 614283,
             "updated_at": "2026-08-17T14:03:18.618971Z", "archived": false,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json",
                             "application/vnd.docker.ai.model.config.v0.1+json"],
             "content_types": ["model"]},
            {"name": "ai/qwen2.5", "star_count": 13, "raw_pull_count": 163532,
             "media_types": ["application/vnd.docker.ai.model.config.v0.1+json"],
             "content_types": ["model"]},
            {"name": "ai/qwen3-embedding", "star_count": 1, "raw_pull_count": 74850,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json",
                             "application/vnd.docker.ai.model.config.v0.1+json"],
             "content_types": ["model"]},
            {"name": "ai/old", "archived": true, "star_count": 0,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json",
                             "application/vnd.docker.ai.model.config.v0.1+json"],
             "content_types": ["model"]}
        ]}"#;
        let untyped = r#"{"total": 6, "results": [
            {"name": "ai/qwen3", "star_count": 210, "raw_pull_count": 614283,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json",
                             "application/vnd.docker.ai.model.config.v0.1+json"],
             "content_types": ["model"]},
            {"name": "library/nginx", "star_count": 99999, "raw_pull_count": 9999999,
             "media_types": ["application/vnd.docker.distribution.manifest.v2+json"],
             "content_types": ["image"]},
            {"name": "ai/qwen3.8", "star_count": 4, "raw_pull_count": 98764,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"],
             "content_types": ["unrecognized"]},
            {"name": "someone/qwen3.8-27b", "star_count": 0, "raw_pull_count": 90000,
             "media_types": ["application/vnd.huggingface.model.v1"],
             "content_types": ["unrecognized"]},
            {"name": "official-thing", "star_count": 1,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]},
            {"name": "ai/third", "star_count": 0,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]}
        ]}"#;
        let typed: HubSearchResponse = serde_json::from_str(typed).unwrap();
        let untyped: HubSearchResponse = serde_json::from_str(untyped).unwrap();
        let hits = docker_hub_hits(vec![typed, untyped], 4);
        let names: Vec<&str> = hits.iter().map(|h| h.name.as_str()).collect();
        // A bare name is the official `library/` namespace. Rows with no
        // pull count sort last, keeping Hub's order among themselves.
        assert_eq!(
            names,
            [
                "docker.io/ai/qwen3",
                "docker.io/ai/qwen3.8",
                "docker.io/ai/qwen3-embedding",
                "docker.io/library/official-thing"
            ]
        );
        assert_eq!(
            hits[0],
            Hit {
                name: "docker.io/ai/qwen3".into(),
                pulls: Some(614283),
                likes: Some(210),
                updated: Some("2026-08-17T14:03:18.618971Z".into()),
                fit: None,
            }
        );
        assert_eq!(hits[3].pulls, None);
        assert_eq!(hits[3].updated, None);
    }

    #[test]
    fn hugging_face_rows_become_pullable_references() {
        let body = r#"[
            {"id": "unsloth/Qwen3-8B-GGUF", "likes": 989, "downloads": 12853002,
             "lastModified": "2025-07-31T10:27:38.000Z"},
            {"id": "someone/bare"}
        ]"#;
        let models: Vec<hf::api::SearchHit> = serde_json::from_str(body).unwrap();
        let hits: Vec<Hit> = models.into_iter().map(hugging_face_hit).collect();
        assert_eq!(
            hits[0],
            Hit {
                name: "hf.co/unsloth/Qwen3-8B-GGUF".into(),
                pulls: Some(12853002),
                likes: Some(989),
                updated: Some("2025-07-31T10:27:38.000Z".into()),
                fit: None,
            }
        );
        assert_eq!(hits[1].pulls, Some(0));
        assert_eq!(hits[1].updated, None);
    }

    #[test]
    fn a_long_readme_is_cut_on_a_character_boundary() {
        assert_eq!(cap_readme("short".into()), "short");
        let long = "é".repeat(README_MAX); // two bytes each
        let cut = cap_readme(long);
        assert!(cut.len() <= README_MAX + "\n\n…".len());
        assert!(cut.ends_with("\n\n…"));
    }

    #[test]
    fn gguf_quant_labels_come_from_the_file_name() {
        assert_eq!(
            gguf_quant_label("Qwen3.5-0.8B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            gguf_quant_label("Qwen3.5-0.8B-BF16.gguf").as_deref(),
            Some("BF16")
        );
        assert_eq!(
            gguf_quant_label("Q8_0/Big-Model-Q8_0-00001-of-00003.gguf").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(gguf_quant_label("mmproj-F16.gguf"), None);
        assert_eq!(gguf_quant_label("README.md"), None);
    }

    fn file_of(path: &str, size: i64) -> hf::api::HfFile {
        hf::api::HfFile {
            path: path.into(),
            size,
            kind: "file".into(),
            lfs: None,
        }
    }

    #[test]
    fn hugging_face_variants_are_tags_that_pull_their_own_file() {
        // Nothing `pull` can take (it would refuse the repo): no variant.
        let none = hugging_face_variants(
            "hf.co/o/N",
            &[file_of("model.onnx", 99), file_of(".gitattributes", 1)],
        );
        assert!(none.is_empty());
        // a skipped DFlash draft plus a README has no weights either
        let draft_only = hugging_face_variants(
            "hf.co/o/D",
            &[
                file_of("M-DFlash2-BF16.gguf", 99),
                file_of("README.md", 1),
                file_of("config.json", 1),
            ],
        );
        assert!(draft_only.is_empty());

        let file = file_of;
        let files = [
            file("M-Q4_K_M.gguf", 500),
            file("M-Q8_0-00001-of-00002.gguf", 400),
            file("M-Q8_0-00002-of-00002.gguf", 400),
            file("mmproj-F16.gguf", 90),
        ];
        let variants = hugging_face_variants("hf.co/o/M", &files);
        let got: Vec<_> = variants
            .iter()
            .map(|v| (v.name.as_str(), v.size, v.default))
            .collect();
        // Each with the projector `pull` adds to it.
        assert_eq!(
            got,
            [
                ("hf.co/o/M:Q4_K_M", Some(590), true),
                ("hf.co/o/M:Q8_0", Some(890), false),
            ]
        );

        // A safetensors repo is one download, named as a tagless pull is stored.
        let weights = [
            file("model-00001-of-00002.safetensors", 300),
            file("model-00002-of-00002.safetensors", 200),
            file("config.json", 1),
        ];
        let only = hugging_face_variants("hf.co/o/S", &weights);
        assert_eq!(only.len(), 1);
        assert_eq!(only[0].name, "hf.co/o/S:latest");
        assert!(only[0].default);
    }

    fn hit(name: &str, pulls: u64, likes: u64) -> Hit {
        Hit {
            name: name.into(),
            pulls: Some(pulls),
            likes: Some(likes),
            updated: None,
            fit: None,
        }
    }

    fn fit_only(fit: Option<u64>) -> FitInfo {
        FitInfo {
            size: None,
            fit,
            fit_error: None,
        }
    }

    #[test]
    fn render_aligns_columns_and_dashes_missing_values() {
        let hits = vec![
            hit("docker.io/ai/qwen3", 614_283, 210),
            hit("hf.co/unsloth/Qwen3-8B-GGUF", 12_853_002, 989),
        ];
        let out = render(&hits, &[fit_only(Some(42)), fit_only(None)], false);
        assert_eq!(
            out,
            "NAME                           PULLS     LIKES    UPDATED    FIT\n\
             docker.io/ai/qwen3             614.3K    210      -          42%\n\
             hf.co/unsloth/Qwen3-8B-GGUF    12.9M     989      -          -\n"
        );
    }

    /// The web UI's tiers: 60% exactly is still green, 90% still yellow.
    #[test]
    fn fit_percent_rounds_up_so_it_never_reads_under_a_tier_it_has_left() {
        let memory = 1_000;
        let at = |size| fit_percent(size, memory).unwrap();
        assert_eq!(at(600), 60);
        assert_eq!(at(601), 61);
        assert_eq!(at(900), 90);
        assert_eq!(at(901), 91);
        assert_eq!(at(1), 1);
        assert_eq!(at(3_720), 372);

        let color = |size| fit_color(at(size));
        assert_eq!(color(600), GREEN);
        assert_eq!(color(601), YELLOW);
        assert_eq!(color(900), YELLOW);
        assert_eq!(color(901), RED);
        assert_eq!(color(3_720), RED);
    }

    #[test]
    fn fit_is_unknown_without_a_size_or_memory() {
        assert_eq!(fit_percent(0, 16_000_000_000), None);
        assert_eq!(fit_percent(5_000_000_000, 0), None);
        assert_eq!(fit_percent(u64::MAX, 1), Some(u64::MAX));
    }

    /// Color wraps only the last cell, so the columns line up as uncolored.
    #[test]
    fn render_paints_fit_by_tier_and_leaves_the_rest_alone() {
        let hits = vec![
            hit("docker.io/ai/a", 1, 1),
            hit("docker.io/ai/b", 1, 1),
            hit("docker.io/ai/c", 1, 1),
            hit("docker.io/ai/d", 1, 1),
        ];
        let fits = [
            fit_only(Some(30)),
            fit_only(Some(75)),
            fit_only(Some(140)),
            fit_only(None),
        ];
        let plain = render(&hits, &fits, false);
        let colored = render(&hits, &fits, true);
        assert_eq!(
            colored,
            "NAME              PULLS    LIKES    UPDATED    FIT\n\
             docker.io/ai/a    1        1        -          \x1b[32m30%\x1b[0m\n\
             docker.io/ai/b    1        1        -          \x1b[33m75%\x1b[0m\n\
             docker.io/ai/c    1        1        -          \x1b[31m140%\x1b[0m\n\
             docker.io/ai/d    1        1        -          -\n"
        );
        let stripped = colored
            .replace(GREEN, "")
            .replace(YELLOW, "")
            .replace(RED, "")
            .replace("\x1b[0m", "");
        assert_eq!(stripped, plain);
    }

    #[test]
    fn render_json_includes_size_and_fit_and_distinguishes_unknown_vs_errors() {
        let mut hits = vec![
            hit("docker.io/ai/qwen3", 614_283, 210),
            hit("hf.co/unsloth/Qwen3-8B-GGUF", 12_853_002, 989),
            hit("hf.co/org/unavailable", 100, 1),
            hit("hf.co/org/slow", 50, 0),
        ];
        // Without attach_fits, size, fit, and fit_error stay absent (default /llmman/search shape).
        let base: serde_json::Value = serde_json::from_str(&render_json(&hits).unwrap()).unwrap();
        assert!(base[0].get("size").is_none());
        assert!(base[0].get("fit").is_none());
        assert!(base[0].get("fit_error").is_none());

        attach_fits(
            &mut hits,
            &[
                FitInfo {
                    size: Some(4_200_000_000),
                    fit: Some(27),
                    fit_error: None,
                },
                FitInfo::default(),
                FitInfo::error(FitError::LookupFailed),
                FitInfo::error(FitError::Timeout),
            ],
        );
        let got: serde_json::Value = serde_json::from_str(&render_json(&hits).unwrap()).unwrap();
        assert_eq!(
            got,
            serde_json::json!([
                {
                    "name": "docker.io/ai/qwen3",
                    "pulls": 614_283,
                    "likes": 210,
                    "updated": null,
                    "size": 4_200_000_000u64,
                    "fit": 27,
                },
                {
                    "name": "hf.co/unsloth/Qwen3-8B-GGUF",
                    "pulls": 12_853_002,
                    "likes": 989,
                    "updated": null,
                    "size": null,
                    "fit": null,
                },
                {
                    "name": "hf.co/org/unavailable",
                    "pulls": 100,
                    "likes": 1,
                    "updated": null,
                    "size": null,
                    "fit": null,
                    "fit_error": "lookup_failed",
                },
                {
                    "name": "hf.co/org/slow",
                    "pulls": 50,
                    "likes": 0,
                    "updated": null,
                    "size": null,
                    "fit": null,
                    "fit_error": "timeout",
                }
            ])
        );
    }

    #[test]
    fn search_args_accepts_json_flag() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            search: SearchArgs,
        }
        let parsed = Cli::try_parse_from(["search", "qwen", "--json", "--limit", "5"]).unwrap();
        assert!(parsed.search.json);
        assert_eq!(parsed.search.query, "qwen");
        assert_eq!(parsed.search.limit, 5);
    }

    #[tokio::test]
    async fn lookup_fits_distinguishes_known_unknown_error_and_timeout_over_http() {
        use axum::{http::StatusCode, routing::get, Json, Router};
        use tokio::net::TcpListener;

        let app = Router::new()
            .route(
                "/api/models/org/demo/tree/main",
                get(|| async {
                    Json(serde_json::json!([
                        {"path": "demo-Q4_K_M.gguf", "size": 500, "type": "file"},
                        {"path": "mmproj-F16.gguf", "size": 100, "type": "file"},
                        {"path": "demo-Q8_0.gguf", "size": 900, "type": "file"},
                    ]))
                }),
            )
            .route(
                "/api/models/org/empty/tree/main",
                get(|| async { Json(serde_json::json!([])) }),
            )
            .route(
                "/api/models/org/broken/tree/main",
                get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
            )
            .route(
                "/api/models/org/gated/tree/main",
                get(|| async { StatusCode::UNAUTHORIZED }),
            )
            .route(
                "/api/models/org/badjson/tree/main",
                get(|| async { "not-json" }),
            )
            .route(
                "/api/models/org/slow/tree/main",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    Json(serde_json::json!([
                        {"path": "slow-Q4_K_M.gguf", "size": 500, "type": "file"},
                    ]))
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let endpoint = format!("http://{addr}/");
        let mut hits = vec![
            hit("hf.co/org/demo", 10, 2),
            hit("hf.co/org/empty", 9, 1),
            hit("hf.co/org/missing", 8, 1),
            hit("hf.co/org/broken", 7, 1),
            hit("hf.co/org/gated", 6, 1),
            hit("hf.co/org/badjson", 5, 1),
            hit("hf.co/org/slow", 4, 1),
        ];
        let got = lookup_fits(
            &client,
            &endpoint,
            None,
            &hits,
            Duration::from_millis(80),
            |_| async { 1_000 },
        )
        .await;
        assert_eq!(
            got,
            vec![
                FitInfo {
                    size: Some(600),
                    fit: Some(60),
                    fit_error: None,
                },
                // 200 OK with no pullable default variant: genuinely unknown.
                FitInfo::default(),
                // 404 Not Found: genuinely unknown (no default tree/tag).
                FitInfo::default(),
                // 500 Internal Server Error: lookup failure.
                FitInfo::error(FitError::LookupFailed),
                // 401 Unauthorized: lookup failure.
                FitInfo::error(FitError::LookupFailed),
                // 200 OK with malformed JSON: lookup failure.
                FitInfo::error(FitError::LookupFailed),
                // Exceeded shared budget: timeout.
                FitInfo::error(FitError::Timeout),
            ]
        );

        // Table rendering keeps `-` for unknown, lookup_failed, and timeout rows.
        let table = render(&hits, &got, false);
        assert!(table.contains("60%"), "{table}");
        assert_eq!(table.matches("    -\n").count(), 6, "{table}");

        // JSON keeps `size`/`fit` nullable and emits `fit_error` only on error/timeout.
        attach_fits(&mut hits, &got);
        let json: serde_json::Value = serde_json::from_str(&render_json(&hits).unwrap()).unwrap();
        assert_eq!(json[0]["size"], 600);
        assert_eq!(json[0]["fit"], 60);
        assert!(json[0].get("fit_error").is_none());
        for idx in [1, 2] {
            assert_eq!(json[idx]["size"], serde_json::Value::Null);
            assert_eq!(json[idx]["fit"], serde_json::Value::Null);
            assert!(json[idx].get("fit_error").is_none(), "idx={idx}");
        }
        for idx in [3, 4, 5] {
            assert_eq!(json[idx]["size"], serde_json::Value::Null);
            assert_eq!(json[idx]["fit"], serde_json::Value::Null);
            assert_eq!(json[idx]["fit_error"], "lookup_failed", "idx={idx}");
        }
        assert_eq!(json[6]["size"], serde_json::Value::Null);
        assert_eq!(json[6]["fit"], serde_json::Value::Null);
        assert_eq!(json[6]["fit_error"], "timeout");

        // Zero memory keeps size while reporting fit as unknown without fit_error.
        let no_mem = lookup_fits(
            &client,
            &endpoint,
            None,
            &hits[..1],
            Duration::from_secs(1),
            |_| async { 0 },
        )
        .await;
        assert_eq!(
            no_mem,
            vec![FitInfo {
                size: Some(600),
                fit: None,
                fit_error: None,
            }]
        );
        server.abort();
    }

    #[tokio::test]
    async fn fit_prefers_gpu_vram_over_larger_system_ram_and_caches_probe() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        const GIB: u64 = 1024 * 1024 * 1024;
        let model_bytes = 12 * GIB;
        let gpu_vram = 8 * GIB;
        let system_ram = 64 * GIB;

        // GPU host: VRAM wins over larger system RAM (12 GiB on 8 GiB GPU = 150%, not 19%).
        let gpu_memory = hostgpu::memory_bytes(gpu_vram);
        assert_eq!(gpu_memory, gpu_vram);
        assert_eq!(fit_percent(model_bytes, gpu_memory), Some(150));
        assert_eq!(fit_percent(model_bytes, system_ram), Some(19));

        // Lazy daemon cache probes once, caches GPU VRAM, and reuses it on subsequent calls.
        let cache = FitMemoryCache::new();
        let probes = Arc::new(AtomicUsize::new(0));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);

        let p1 = probes.clone();
        let first = cache
            .resolve_with(
                deadline,
                move || async move {
                    p1.fetch_add(1, Ordering::SeqCst);
                    Some(hostgpu::memory_bytes(gpu_vram))
                },
                || system_ram,
            )
            .await;
        assert_eq!(first, gpu_vram);
        assert_eq!(cache.get(), Some(gpu_vram));
        assert!(!cache.has_in_flight());
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        let p2 = probes.clone();
        let second = cache
            .resolve_with(
                deadline,
                move || async move {
                    p2.fetch_add(1, Ordering::SeqCst);
                    Some(system_ram)
                },
                || system_ram,
            )
            .await;
        assert_eq!(second, gpu_vram);
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        // CPU-only host (vram = 0) falls back to system RAM and caches that figure.
        let cpu_cache = FitMemoryCache::new();
        let cpu_mem = cpu_cache
            .resolve_with(
                deadline,
                move || async move { Some(system_ram) },
                || system_ram,
            )
            .await;
        assert_eq!(cpu_mem, system_ram);
        assert_eq!(fit_percent(model_bytes, cpu_mem), Some(19));
        assert_eq!(cpu_cache.get(), Some(system_ram));
    }

    #[tokio::test]
    async fn concurrent_fit_memory_probes_are_coalesced_even_after_caller_timeout() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        const GIB: u64 = 1024 * 1024 * 1024;
        let gpu_vram = 8 * GIB;
        let system_ram = 64 * GIB;
        let cache = FitMemoryCache::new();
        let probes = Arc::new(AtomicUsize::new(0));

        // Caller 1 has a short caller deadline while the shared probe takes 120ms.
        let p1 = probes.clone();
        let c1 = cache.clone();
        let h1 = tokio::spawn(async move {
            c1.resolve_with(
                tokio::time::Instant::now() + Duration::from_millis(30),
                move || async move {
                    p1.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    Some(gpu_vram)
                },
                || system_ram,
            )
            .await
        });

        // Caller 2 arrives concurrently; Caller 3 arrives after Caller 1 times out
        // while probe #1 is still running. None may start a second probe.
        let p2 = probes.clone();
        let c2 = cache.clone();
        let h2 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            c2.resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(1),
                move || async move {
                    p2.fetch_add(1, Ordering::SeqCst);
                    Some(system_ram)
                },
                || system_ram,
            )
            .await
        });

        assert_eq!(h1.await.unwrap(), system_ram);
        assert!(cache.has_in_flight(), "probe #1 should still be in flight");

        let p3 = probes.clone();
        let r3 = cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(1),
                move || async move {
                    p3.fetch_add(1, Ordering::SeqCst);
                    Some(system_ram)
                },
                || system_ram,
            )
            .await;

        assert_eq!(h2.await.unwrap(), gpu_vram);
        assert_eq!(r3, gpu_vram);
        assert_eq!(probes.load(Ordering::SeqCst), 1);
        assert_eq!(cache.get(), Some(gpu_vram));
        assert!(!cache.has_in_flight());
    }

    #[tokio::test]
    async fn timed_out_probe_releases_in_flight_without_poisoning_cache_and_allows_retry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        const GIB: u64 = 1024 * 1024 * 1024;
        let gpu_vram = 8 * GIB;
        let system_ram = 64 * GIB;
        let cache = FitMemoryCache::new();
        let probes = Arc::new(AtomicUsize::new(0));

        // Two concurrent callers hit a probe that times out internally and
        // returns `None` after killing/reaping its child.
        let p1 = probes.clone();
        let c1 = cache.clone();
        let t1 = tokio::spawn(async move {
            c1.resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(1),
                move || async move {
                    p1.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    None
                },
                || system_ram,
            )
            .await
        });

        let p2 = probes.clone();
        let c2 = cache.clone();
        let t2 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            c2.resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(1),
                move || async move {
                    p2.fetch_add(1, Ordering::SeqCst);
                    Some(gpu_vram)
                },
                || system_ram,
            )
            .await
        });

        assert_eq!(t1.await.unwrap(), system_ram);
        assert_eq!(t2.await.unwrap(), system_ram);
        assert_eq!(probes.load(Ordering::SeqCst), 1);
        assert!(
            cache.get().is_none(),
            "timeout must not poison fit_memory cache"
        );
        assert!(
            !cache.has_in_flight(),
            "in_flight must be cleared after probe finishes"
        );

        // A subsequent retry starts cleanly, succeeds, and caches GPU VRAM.
        let p3 = probes.clone();
        let resolved = cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(1),
                move || async move {
                    p3.fetch_add(1, Ordering::SeqCst);
                    Some(gpu_vram)
                },
                || system_ram,
            )
            .await;
        assert_eq!(resolved, gpu_vram);
        assert_eq!(probes.load(Ordering::SeqCst), 2);
        assert_eq!(cache.get(), Some(gpu_vram));
        assert!(!cache.has_in_flight());
    }

    #[tokio::test]
    async fn real_standin_probe_timeout_kills_reaps_coalesces_and_retries() {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
        use std::sync::Arc;

        const GIB: u64 = 1024 * 1024 * 1024;
        let system_ram = 64 * GIB;
        let cache = FitMemoryCache::new();
        let starts = Arc::new(AtomicUsize::new(0));
        let pid_seen = Arc::new(AtomicU32::new(0));

        let spawn_hanging = || {
            #[cfg(unix)]
            let mut cmd = {
                let mut c = tokio::process::Command::new("sleep");
                c.arg("60");
                c
            };
            #[cfg(windows)]
            let mut cmd = {
                let mut c = tokio::process::Command::new("ping");
                c.args(["-n", "61", "127.0.0.1"]);
                c
            };
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .kill_on_drop(true);
            cmd.spawn().expect("spawn hanging stand-in")
        };

        let s1 = starts.clone();
        let pid1 = pid_seen.clone();
        let c1 = cache.clone();
        let r1 = tokio::spawn(async move {
            c1.resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(2),
                move || async move {
                    s1.fetch_add(1, Ordering::SeqCst);
                    let child = spawn_hanging();
                    if let Some(pid) = child.id() {
                        pid1.store(pid, Ordering::SeqCst);
                    }
                    match hostgpu::run_child_with_timeout(child, Duration::from_millis(80)).await {
                        Ok(Some(out)) => {
                            hostgpu::parse_probe_output_with_vram(&String::from_utf8_lossy(&out))
                                .map(|(_, vram)| hostgpu::memory_bytes(vram))
                        }
                        Ok(None) => Some(hostgpu::memory_bytes(0)),
                        Err(_) => None,
                    }
                },
                || system_ram,
            )
            .await
        });

        let s2 = starts.clone();
        let c2 = cache.clone();
        let r2 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            c2.resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(2),
                move || async move {
                    s2.fetch_add(1, Ordering::SeqCst);
                    Some(8 * GIB)
                },
                || system_ram,
            )
            .await
        });

        assert_eq!(r1.await.unwrap(), system_ram);
        assert_eq!(r2.await.unwrap(), system_ram);
        assert_eq!(
            starts.load(Ordering::SeqCst),
            1,
            "concurrent probes must coalesce"
        );
        assert!(cache.get().is_none(), "timeout must not poison cache");
        assert!(
            !cache.has_in_flight(),
            "in_flight must clear after reaping child"
        );

        #[cfg(unix)]
        {
            let pid = pid_seen.load(Ordering::SeqCst);
            assert_ne!(pid, 0);
            let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
            assert_eq!(rc, -1, "stand-in pid {pid} still alive/unreaped");
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::ESRCH)
            );
        }

        // Retry with a succeeding stand-in child printing 8 GiB CUDA VRAM.
        let s3 = starts.clone();
        let resolved = cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(5),
                move || async move {
                    s3.fetch_add(1, Ordering::SeqCst);
                    #[cfg(unix)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("sh");
                        c.args(["-c", "printf 'cuda:12\\n8589934592\\n'"]);
                        c
                    };
                    #[cfg(windows)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("cmd");
                        c.args(["/C", "echo cuda:12& echo 8589934592"]);
                        c
                    };
                    match hostgpu::run_probe_command_with_timeout(cmd, Duration::from_secs(5)).await
                    {
                        Ok(Some(out)) => {
                            hostgpu::parse_probe_output_with_vram(&String::from_utf8_lossy(&out))
                                .map(|(_, vram)| hostgpu::memory_bytes(vram))
                        }
                        Ok(None) => Some(hostgpu::memory_bytes(0)),
                        Err(_) => None,
                    }
                },
                || system_ram,
            )
            .await;
        assert_eq!(resolved, 8 * GIB);
        assert_eq!(starts.load(Ordering::SeqCst), 2);
        assert_eq!(cache.get(), Some(8 * GIB));
        assert!(!cache.has_in_flight());
    }

    #[tokio::test]
    async fn failed_probe_does_not_cache_ram_while_confirmed_cpu_only_caches_ram() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        const GIB: u64 = 1024 * 1024 * 1024;
        let system_ram = 64 * GIB;
        let cache = FitMemoryCache::new();
        let starts = Arc::new(AtomicUsize::new(0));

        // Nonzero exit (probe failure) falls back to system RAM without caching it.
        let s1 = starts.clone();
        let failed = cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(5),
                move || async move {
                    s1.fetch_add(1, Ordering::SeqCst);
                    #[cfg(unix)]
                    let cmd = tokio::process::Command::new("false");
                    #[cfg(windows)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("cmd");
                        c.args(["/C", "exit", "1"]);
                        c
                    };
                    match hostgpu::run_probe_command_with_timeout(cmd, Duration::from_secs(5)).await
                    {
                        Ok(Some(out)) => {
                            hostgpu::parse_probe_output_with_vram(&String::from_utf8_lossy(&out))
                                .map(|(_, vram)| hostgpu::memory_bytes(vram))
                        }
                        Ok(None) | Err(_) => None,
                    }
                },
                || system_ram,
            )
            .await;
        assert_eq!(failed, system_ram);
        assert!(
            cache.get().is_none(),
            "probe failure must leave cache empty for retry"
        );

        // Later retry succeeds with 8 GiB GPU VRAM and caches it.
        let s2 = starts.clone();
        let recovered = cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(5),
                move || async move {
                    s2.fetch_add(1, Ordering::SeqCst);
                    #[cfg(unix)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("sh");
                        c.args(["-c", "printf 'cuda:12\\n8589934592\\n'"]);
                        c
                    };
                    #[cfg(windows)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("cmd");
                        c.args(["/C", "echo cuda:12& echo 8589934592"]);
                        c
                    };
                    match hostgpu::run_probe_command_with_timeout(cmd, Duration::from_secs(5)).await
                    {
                        Ok(Some(out)) => {
                            hostgpu::parse_probe_output_with_vram(&String::from_utf8_lossy(&out))
                                .map(|(_, vram)| hostgpu::memory_bytes(vram))
                        }
                        Ok(None) | Err(_) => None,
                    }
                },
                || system_ram,
            )
            .await;
        assert_eq!(recovered, 8 * GIB);
        assert_eq!(cache.get(), Some(8 * GIB));
        assert_eq!(starts.load(Ordering::SeqCst), 2);

        // Confirmed CPU-only stand-in (`none\n0\n`, exit 0) DOES cache system RAM.
        let cpu_cache = FitMemoryCache::new();
        let cpu_starts = Arc::new(AtomicUsize::new(0));
        let c1 = cpu_starts.clone();
        let cpu_first = cpu_cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(5),
                move || async move {
                    c1.fetch_add(1, Ordering::SeqCst);
                    #[cfg(unix)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("sh");
                        c.args(["-c", "printf 'none\\n0\\n'"]);
                        c
                    };
                    #[cfg(windows)]
                    let cmd = {
                        let mut c = tokio::process::Command::new("cmd");
                        c.args(["/C", "echo none& echo 0"]);
                        c
                    };
                    match hostgpu::run_probe_command_with_timeout(cmd, Duration::from_secs(5)).await
                    {
                        Ok(Some(out)) => {
                            hostgpu::parse_probe_output_with_vram(&String::from_utf8_lossy(&out))
                                .map(|(_, vram)| if vram > 0 { vram } else { system_ram })
                        }
                        Ok(None) | Err(_) => None,
                    }
                },
                || system_ram,
            )
            .await;
        assert_eq!(cpu_first, system_ram);
        assert_eq!(cpu_cache.get(), Some(system_ram));
        let c2 = cpu_starts.clone();
        let cpu_second = cpu_cache
            .resolve_with(
                tokio::time::Instant::now() + Duration::from_secs(5),
                move || async move {
                    c2.fetch_add(1, Ordering::SeqCst);
                    Some(8 * GIB)
                },
                || system_ram,
            )
            .await;
        assert_eq!(cpu_second, system_ram);
        assert_eq!(cpu_starts.load(Ordering::SeqCst), 1);

        // Startup probe seeding: seeds on valid GPU or valid CPU-only, stays empty on failure.
        let seeded_gpu = FitMemoryCache::from_startup_probe(Some((
            hostgpu::HostGpu::Cuda { major: 12 },
            8 * GIB,
        )));
        assert_eq!(seeded_gpu.get(), Some(8 * GIB));
        let seeded_cpu = FitMemoryCache::from_startup_probe(Some((hostgpu::HostGpu::None, 0)));
        assert_eq!(seeded_cpu.get(), Some(hostgpu::memory_bytes(0)));
        let failed_seed = FitMemoryCache::from_startup_probe(None);
        assert!(failed_seed.get().is_none());
    }
}
