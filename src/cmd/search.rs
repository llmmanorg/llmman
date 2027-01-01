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
use crate::hf::client::name_unreachable;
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

/// Default-download size and hardware fit for one [`Hit`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct FitInfo {
    /// Bytes `pull` downloads for the default variant, if known.
    pub size: Option<u64>,
    /// Percent of this machine's model memory `size` takes, rounded up,
    /// if both size and memory are known.
    pub fit: Option<u64>,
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
    let (named, query) = split_reference(query);
    let registry = match (registry, named) {
        // `--registry` contradicting the pasted prefix matches nothing.
        (Some(asked), Some(named)) if asked != named => return Ok(Vec::new()),
        (asked, named) => asked.or(named),
    };
    if query.is_empty() {
        return Ok(Vec::new());
    }
    let client = hf::api_client()?;
    match registry {
        Some(Registry::Docker) => search_docker_hub(&client, query, limit)
            .await
            .map_err(name_unreachable),
        Some(Registry::Hf) => search_hugging_face(&client, query, limit)
            .await
            .map_err(name_unreachable),
        None => {
            let (docker, hugging_face) = tokio::join!(
                search_docker_hub(&client, query, limit),
                search_hugging_face(&client, query, limit),
            );
            both(docker, hugging_face)
        }
    }
}

/// A pasted reference (`hf://o/r`, `https://huggingface.co/o/r/tree/main`,
/// `docker.io/ai/qwen3:latest`) as the registry it names and the `owner/repo`
/// to search there; a tag is dropped from any `owner/repo`. Else unchanged.
fn split_reference(query: &str) -> (Option<Registry>, &str) {
    use Registry::{Docker, Hf};
    fn strip<'a, T: Copy>(s: &'a str, table: &[(&str, T)]) -> Option<(T, &'a str)> {
        table.iter().find_map(|&(prefix, t)| {
            let head = s.get(..prefix.len())?;
            head.eq_ignore_ascii_case(prefix)
                .then(|| (t, &s[prefix.len()..]))
        })
    }
    let scheme = strip(
        query,
        &[
            ("hf://", Some(Hf)),
            ("huggingface://", Some(Hf)),
            ("https://", None),
            ("http://", None),
        ],
    );
    let rest = scheme.map_or(query, |(_, rest)| rest);
    let host = strip(
        rest,
        &[
            ("hf.co/", Hf),
            ("huggingface.co/", Hf),
            ("docker.io/", Docker),
        ],
    );
    let named = host
        .map(|(registry, _)| registry)
        .or(scheme.and_then(|s| s.0));
    if named.is_none() && (scheme.is_some() || !query.contains('/')) {
        return (None, query);
    }
    let path = host.map_or(rest, |(_, path)| path);
    let path = path[..path.find(['@', '?', '#']).unwrap_or(path.len())].trim_end_matches('/');
    let path = match path.match_indices('/').nth(1) {
        Some((i, _)) if named.is_some() => &path[..i],
        _ => path,
    };
    let path = match path.rsplit_once(':') {
        Some((path, tag)) if !tag.contains('/') => path,
        _ => path,
    };
    (named, path)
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
            let e = name_unreachable(e);
            eprintln!("[llmman] Hugging Face search failed, showing Docker Hub only: {e:#}");
            Ok(hits)
        }
        (Err(e), Ok(hits)) => {
            let e = name_unreachable(e);
            eprintln!("[llmman] Docker Hub search failed, showing Hugging Face only: {e:#}");
            Ok(hits)
        }
        (Err(docker), Err(hugging_face)) => Err(name_unreachable(
            docker
                .context(format!("Hugging Face: {hugging_face:#}"))
                .context("search failed on both registries"),
        )),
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
    Ok(docker_hub_hits(pages, query, limit))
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
/// stable, so ties keep Hub's order. An `owner/repo` query must prefix the
/// qualified name: Hub's fuzzy match returns unrelated repos.
fn docker_hub_hits(pages: Vec<HubSearchResponse>, query: &str, limit: u32) -> Vec<Hit> {
    let query = query.to_lowercase();
    let mut seen = std::collections::HashSet::new();
    let mut rows: Vec<HubResult> = pages
        .into_iter()
        .flat_map(|r| r.results)
        .filter(|r| !r.archived && r.is_modelpack())
        .filter(|r| seen.insert(r.name.clone()))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.raw_pull_count.unwrap_or(0)));
    let prefix = format!("docker.io/{query}");
    rows.into_iter()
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
        .filter(|h| !query.contains('/') || h.name.to_lowercase().starts_with(&prefix))
        .take(limit as usize)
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
    /// [`FitInfo::fit`] of `size`, only when looked up
    /// (`/llmman/search/model?fit=1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<u64>,
    /// What `pull` takes when no tag is given.
    pub default: bool,
    /// This computer cannot run it (an MLX build off Apple silicon).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unsupported: bool,
}

/// Whether `tag` names an MLX build (`4b-mlx`, `MLX-q4`), which only
/// Apple silicon runs.
fn is_mlx_tag(tag: &str) -> bool {
    tag.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|part| part.eq_ignore_ascii_case("mlx"))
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
            fit: None,
            default: true,
            unsupported: false,
        }]
    };
    if hf::api::is_diffusion_repo(files) {
        // Pull refuses a split diffusion transformer, or none at all.
        return match hf::api::select_diffusion_gguf(files, "") {
            Ok(picked) if picked.len() == 1 => only(None),
            _ => Vec::new(),
        };
    }
    let default = match hf::api::select_gguf(files, "") {
        Ok(picked) => picked,
        Err(e) if hf::api::can_fall_back_to_weights("", &e) => {
            let weights = hf::api::select_downloadable_hf_files(files);
            if weights.is_empty() {
                return Vec::new();
            }
            return only(Some(size(&weights)).filter(|&s| s > 0));
        }
        // A broken default split need not prevent pulling other quants by tag.
        Err(_) => Vec::new(),
    };
    // What a pull takes along whichever quant is chosen.
    let companions: u64 = [
        hf::api::select_mmproj(files),
        hf::api::select_bundled_draft(files, ""),
    ]
    .iter()
    .flatten()
    .map(|f| f.size.max(0) as u64)
    .sum();
    let mut seen = std::collections::HashSet::new();
    let mut variants: Vec<Variant> = files
        .iter()
        .filter_map(|f| gguf_quant_label(&f.path))
        .filter(|label| seen.insert(label.to_uppercase()))
        .filter_map(|label| {
            let picked = hf::api::select_gguf(files, &label).ok()?;
            // Only a label that selects its own file: `pull` takes the first
            // file with it, which may be another one (`M-Q8_0-mtp.gguf`).
            gguf_quant_label(&picked.first()?.path).filter(|l| l.eq_ignore_ascii_case(&label))?;
            Some(Variant {
                name: format!("{name}:{label}"),
                default: picked.first().map(|f| &f.path) == default.first().map(|f| &f.path),
                size: Some(size(&picked) + companions),
                fit: None,
                tag: label,
                unsupported: false,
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

/// `Q4_K_M` from `Model-Q4_K_M.gguf` or `Model-Q4_K_M-00001-of-00002.gguf`
/// (and `.gguf_v2` equivalents); `None` for a projector or importance matrix.
fn gguf_quant_label(path: &str) -> Option<String> {
    let base = path.rsplit('/').next().unwrap_or(path);
    let lower = base.to_lowercase();
    if lower.contains("mmproj") || lower.contains("imatrix") {
        return None;
    }
    let stem = crate::modelpack::strip_gguf_ext(base)?;
    let stem = crate::modelpack::split_gguf_stem(stem)
        .map(|(prefix, _, _)| prefix)
        .unwrap_or(stem);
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
                unsupported: is_mlx_tag(&t.name)
                    && !cfg!(all(target_os = "macos", target_arch = "aarch64")),
                size: t.full_size,
                fit: None,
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

/// Process-wide model memory for FIT percentages (GPU VRAM when present, else
/// system RAM). Probed once on first use (or seeded at `serve` startup when
/// aggregation peers already ran [`hostgpu::detect_with_vram`]) and cached —
/// including a timeout/error fallback to system RAM so a stalled probe never
/// retries or piles up.
static FIT_MEMORY: tokio::sync::OnceCell<u64> = tokio::sync::OnceCell::const_new();

/// Seeds the shared FIT memory cache from an already-completed startup probe.
pub(crate) fn seed_fit_memory(memory: u64) {
    let _ = FIT_MEMORY.set(memory);
}

/// Each hit's default download [`FitInfo`], in order; unknown or failed
/// lookups produce `None` (rendered as `-` in tables and `null` in JSON).
/// Shared between `llmman search` and `/llmman/search[/*]?fit=1`.
pub async fn fits(hits: &[Hit]) -> Vec<FitInfo> {
    if hits.is_empty() {
        return Vec::new();
    }
    let Ok(client) = hf::api_client() else {
        return vec![FitInfo::default(); hits.len()];
    };
    let endpoint = hf::hf_endpoint("hf.co");
    let token = hf::token();
    lookup_fits(
        &client,
        &endpoint,
        token.as_deref(),
        hits,
        FIT_BUDGET,
        fit_memory(),
    )
    .await
}

/// The model memory FIT percentages are of, from [`FIT_MEMORY`].
async fn fit_memory() -> u64 {
    *FIT_MEMORY
        .get_or_init(|| async {
            let vram = match tokio::time::timeout(
                FIT_BUDGET,
                tokio::task::spawn_blocking(hostgpu::detect_with_vram),
            )
            .await
            {
                Ok(Ok((_, vram))) => vram,
                _ => 0,
            };
            hostgpu::memory_bytes(vram)
        })
        .await
}

/// Sets each of a card's variants' `fit`, against the same memory as a
/// search row's.
pub async fn fit_variants(variants: &mut [Variant]) {
    attach_variant_fits(variants, fit_memory().await);
}

fn attach_variant_fits(variants: &mut [Variant], memory: u64) {
    for variant in variants {
        variant.fit = variant.size.and_then(|s| fit_percent(s, memory));
    }
}

async fn lookup_fits(
    client: &reqwest::Client,
    endpoint: &str,
    token: Option<&str>,
    hits: &[Hit],
    budget: Duration,
    resolve_memory: impl std::future::Future<Output = u64>,
) -> Vec<FitInfo> {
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
                let found = tokio::time::timeout_at(deadline, size).await.ok().flatten();
                (i, found)
            })
            .buffer_unordered(SIZE_LOOKUPS)
            .collect::<Vec<_>>()
            .await
    };
    // A subprocess on Linux/Windows, so it runs alongside the lookups.
    let (found, memory) = tokio::join!(size_lookups, resolve_memory);
    let mut sizes = vec![None; hits.len()];
    for (i, size) in found {
        sizes[i] = size;
    }
    sizes
        .into_iter()
        .map(|size| FitInfo {
            size,
            fit: size.and_then(|s| fit_percent(s, memory)),
        })
        .collect()
}

/// Attaches looked-up [`FitInfo`] rows onto `hits` in place so JSON output
/// includes `size` and `fit` on every row.
pub fn attach_fits(hits: &mut [Hit], fits: &[FitInfo]) {
    for (hit, info) in hits.iter_mut().zip(fits) {
        hit.fit = Some(*info);
    }
}

/// Bytes `pull` downloads for `name` with no tag: the default variant of
/// its web UI card. `None` on any error or when no default variant exists.
async fn default_size(
    client: &reqwest::Client,
    endpoint: &str,
    token: Option<&str>,
    name: &str,
) -> Option<u64> {
    if let Some(repo) = name.strip_prefix("hf.co/") {
        let (owner, repo_name) = repo.split_once('/')?;
        let url = hf::api::files_url(endpoint, owner, repo_name, "main");
        let files: Vec<hf::api::HfFile> = hf::api::get_json_quiet(client, &url, token).await?;
        hugging_face_variants(name, &files)
            .into_iter()
            .find(|v| v.default)
            .and_then(|v| v.size)
    } else {
        let (namespace, repo_name) = name.strip_prefix("docker.io/")?.split_once('/')?;
        let url = format!("{}/tags/latest", docker_hub_repo_url(namespace, repo_name));
        let tag: HubTag = hf::api::get_json_quiet(client, &url, None).await?;
        tag.full_size
            .filter(|_| tag.media_type == MODELPACK_MANIFEST)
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

    #[tokio::test]
    async fn a_search_without_a_network_starts_with_what_to_check() {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let refused = || async {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/", listener.local_addr().unwrap());
            drop(listener);
            let sent = client.get(url).send().await;
            Err(anyhow::Error::new(sent.unwrap_err()).context("Docker Hub model search"))
        };
        let err = format!("{:#}", both(refused().await, refused().await).unwrap_err());
        assert!(
            err.starts_with(
                "cannot reach 127.0.0.1; check the network: search failed on both registries: "
            ),
            "{err}"
        );
        assert!(err.contains("Docker Hub model search: "), "{err}");
    }

    #[test]
    fn mlx_tags_are_found_by_word() {
        for tag in ["4b-mlx", "MLX-q4", "4b_mlx_8bit"] {
            assert!(is_mlx_tag(tag), "{tag}");
        }
        for tag in ["latest", "4b-Q4_K_M", "xmlxy"] {
            assert!(!is_mlx_tag(tag), "{tag}");
        }
    }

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
        let hits = docker_hub_hits(vec![typed, untyped], "qwen", 4);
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
    fn pasted_references_name_their_registry() {
        use Registry::{Docker, Hf};
        let q = "Qwen/Qwen3.8-27B-FP8";
        for (query, want) in [
            ("hf://Qwen/Qwen3.8-27B-FP8", (Some(Hf), q)),
            (
                "huggingface://Qwen/Qwen3.8-27B-FP8@refs/pr/1",
                (Some(Hf), q),
            ),
            ("hf.co/Qwen/Qwen3.8-27B-FP8@main", (Some(Hf), q)),
            ("hf.co/Qwen/Qwen3.8-27B-FP8:Q4_K_M@sha256:ab", (Some(Hf), q)),
            (
                "HTTPS://HuggingFace.co/Qwen/Qwen3.8-27B-FP8/",
                (Some(Hf), q),
            ),
            (
                "https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/main",
                (Some(Hf), q),
            ),
            ("https://hf.co/Qwen/Qwen3.8-27B-FP8?x=1#y", (Some(Hf), q)),
            ("docker.io/ai/qwen4", (Some(Docker), "ai/qwen4")),
            (
                "https://docker.io/ai/qwen4:latest",
                (Some(Docker), "ai/qwen4"),
            ),
            ("hf.co/", (Some(Hf), "")),
            ("Qwen/Qwen3.8-27B-FP8:Q4_K_M", (None, q)),
            ("ai/qwen4", (None, "ai/qwen4")),
            ("qwen", (None, "qwen")),
            ("qwen:4b", (None, "qwen:4b")),
            ("https://example.com/a:b", (None, "https://example.com/a:b")),
            ("http://localhost:8080", (None, "http://localhost:8080")),
        ] {
            assert_eq!(split_reference(query), want, "{query}");
        }
    }

    /// Hub's fuzzy match answers `Qwen/Qwen3.8-27B-FP8` with unrelated
    /// `ai/` repos; an `owner/repo` query keeps only rows it prefixes.
    #[test]
    fn docker_hub_owner_repo_query_drops_unrelated_rows() {
        let page = r#"{"results": [
            {"name": "otherai/qwen", "raw_pull_count": 950,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]},
            {"name": "qwen-official", "raw_pull_count": 1,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]},
            {"name": "ai/qwen3", "raw_pull_count": 900,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]},
            {"name": "ai/qwen4", "raw_pull_count": 5,
             "media_types": ["application/vnd.cncf.model.manifest.v1+json"]}
        ]}"#;
        let hits = |query| {
            let page: HubSearchResponse = serde_json::from_str(page).unwrap();
            let hits = docker_hub_hits(vec![page], query, 10);
            hits.into_iter().map(|h| h.name).collect::<Vec<_>>()
        };
        assert!(hits("Qwen/Qwen3.8-27B-FP8").is_empty());
        assert_eq!(hits("AI/Qwen4"), ["docker.io/ai/qwen4"]);
        assert_eq!(hits("ai/qwen").len(), 2);
        assert_eq!(hits("library/qwen"), ["docker.io/library/qwen-official"]);
    }

    #[tokio::test]
    async fn explicit_registry_contradicting_a_prefix_matches_nothing() {
        for (query, registry) in [
            ("hf.co/a/b", Registry::Docker),
            ("https://docker.io/ai/qwen4", Registry::Hf),
        ] {
            assert!(search(query, 5, Some(registry)).await.unwrap().is_empty());
        }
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
        assert_eq!(
            gguf_quant_label("Qwen3.5-0.8B-Q4_K_M.gguf_v2").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            gguf_quant_label("Q8_0/Big-Model-Q8_0-00001-of-00003.gguf_v2").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(
            gguf_quant_label("Q8_0/Big-Model-Q8_0-00001-OF-00003.GGUF").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(
            gguf_quant_label("Q8_0/Big-Model-Q8_0-00001-Of-00003.GGUF_V2").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(
            gguf_quant_label("İ-Q8_0-00001-OF-00003.GGUF").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(gguf_quant_label("mmproj-F16.gguf"), None);
        assert_eq!(gguf_quant_label("mmproj-F16.gguf_v2"), None);
        assert_eq!(gguf_quant_label("README.md"), None);
    }

    fn file_of(path: &str, size: i64) -> hf::api::HfFile {
        hf::api::HfFile {
            path: path.into(),
            size,
            kind: "file".into(),
            lfs: None,
            xet_hash: None,
        }
    }

    fn variant_details(variants: &[Variant]) -> Vec<(&str, Option<u64>, bool)> {
        variants
            .iter()
            .map(|v| (v.name.as_str(), v.size, v.default))
            .collect()
    }

    #[test]
    fn an_invalid_default_split_keeps_other_quantizations_visible() {
        let files = [
            file_of("m-Q4_K_M-00001-of-00002.gguf", 10),
            file_of("m-Q4_K_M-00003-of-00002.gguf", 10),
            file_of("m-Q8_0.gguf", 40),
            file_of("model.safetensors", 80),
        ];
        let variants = hugging_face_variants("hf.co/o/M", &files);
        assert_eq!(variants.len(), 1);
        assert_eq!(variants[0].tag, "Q8_0");
        assert!(!variants[0].default);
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
        // Each with the projector `pull` adds to it.
        assert_eq!(
            variant_details(&variants),
            [
                ("hf.co/o/M:Q4_K_M", Some(590), true),
                ("hf.co/o/M:Q8_0", Some(890), false),
            ]
        );

        let upper_files = [
            file("M-Q8_0-00001-OF-00002.GGUF_V2", 400),
            file("M-Q8_0-00002-OF-00002.GGUF_V2", 400),
            file("mmproj-F16.GGUF_V2", 90),
        ];
        let upper_variants = hugging_face_variants("hf.co/o/U", &upper_files);
        assert_eq!(
            variant_details(&upper_variants),
            [("hf.co/o/U:Q8_0", Some(890), true)]
        );

        // `F16` pulls its own file, not the `BF16` listed before it.
        let floats = [file("M-BF16.gguf", 300), file("M-F16.gguf", 310)];
        assert_eq!(
            variant_details(&hugging_face_variants("hf.co/o/F", &floats)),
            [
                ("hf.co/o/F:BF16", Some(300), true),
                ("hf.co/o/F:F16", Some(310), false),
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

    #[test]
    fn hugging_face_variants_skip_over_limit_shards() {
        // Over-limit GGUF shards stay out of variants and do not fall back to safetensors,
        // matching `pull`.
        let over_limit_only = [
            file_of("M-Q4_K_M-1-of-100000.gguf", 10),
            file_of("model.safetensors", 80),
        ];
        assert!(hugging_face_variants("hf.co/o/O", &over_limit_only).is_empty());

        let with_usable_other = [
            file_of("M-Q4_K_M-1-of-100000.gguf", 10),
            file_of("M-Q8_0.gguf", 40),
            file_of("model.safetensors", 80),
        ];
        let other_variants = hugging_face_variants("hf.co/o/O", &with_usable_other);
        assert_eq!(
            variant_details(&other_variants),
            [("hf.co/o/O:Q8_0", Some(40), true)]
        );

        let with_usable_same = [
            file_of("M-Q4_K_M-1-OF-100000.GGUF_V2", 10),
            file_of("M-Q4_K_M.gguf", 40),
        ];
        let same_variants = hugging_face_variants("hf.co/o/O", &with_usable_same);
        assert_eq!(
            variant_details(&same_variants),
            [("hf.co/o/O:Q4_K_M", Some(40), true)]
        );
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
        FitInfo { size: None, fit }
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

    /// A card's variants are measured like search rows, and say nothing
    /// unless looked up.
    #[test]
    fn variant_fits_are_percents_of_memory_and_left_out_until_looked_up() {
        let variant = |size| Variant {
            name: "hf.co/o/r:Q4".into(),
            tag: "Q4".into(),
            size,
            fit: None,
            default: true,
            unsupported: false,
        };
        let mut variants = [variant(Some(61)), variant(None)];
        assert!(serde_json::to_value(&variants[0])
            .unwrap()
            .get("fit")
            .is_none());
        attach_variant_fits(&mut variants, 100);
        assert_eq!(variants[0].fit, Some(61));
        assert_eq!(variants[1].fit, None);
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
    fn render_json_includes_size_and_fit_when_attached() {
        let mut hits = vec![
            hit("docker.io/ai/qwen3", 614_283, 210),
            hit("hf.co/unsloth/Qwen3-8B-GGUF", 12_853_002, 989),
        ];
        // Without attach_fits, size and fit stay absent (default /llmman/search shape).
        let base: serde_json::Value = serde_json::from_str(&render_json(&hits).unwrap()).unwrap();
        assert!(base[0].get("size").is_none());
        assert!(base[0].get("fit").is_none());

        attach_fits(
            &mut hits,
            &[
                FitInfo {
                    size: Some(4_200_000_000),
                    fit: Some(27),
                },
                FitInfo::default(),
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
    async fn lookup_fits_returns_size_and_fit_or_null_on_failure_and_timeout() {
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
                "/api/models/org/broken/tree/main",
                get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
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
        let hits = vec![
            hit("hf.co/org/demo", 10, 2),
            hit("hf.co/org/missing", 8, 1),
            hit("hf.co/org/broken", 7, 1),
            hit("hf.co/org/slow", 4, 1),
        ];
        let got = lookup_fits(
            &client,
            &endpoint,
            None,
            &hits,
            Duration::from_millis(80),
            async { 1_000 },
        )
        .await;
        assert_eq!(
            got,
            vec![
                FitInfo {
                    size: Some(600),
                    fit: Some(60),
                },
                FitInfo::default(),
                FitInfo::default(),
                FitInfo::default(),
            ]
        );

        let no_mem = lookup_fits(
            &client,
            &endpoint,
            None,
            &hits[..1],
            Duration::from_secs(1),
            async { 0 },
        )
        .await;
        assert_eq!(
            no_mem,
            vec![FitInfo {
                size: Some(600),
                fit: None,
            }]
        );
        server.abort();
    }
}
