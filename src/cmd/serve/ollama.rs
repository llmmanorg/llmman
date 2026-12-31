//! Ollama's `/api/*` surface: the model-management routes (`tags`, `ps`,
//! `show`, `pull`, `push`, `copy`, `delete`, blobs and `create`) and the
//! generation routes (`chat`, `generate`, `embed`, `embeddings`).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex as StdMutex};

use anyhow::{anyhow, Context};
use axum::body::{Body, Bytes};
use axum::extract::{Path as UrlPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::time::{sleep, Duration, Instant};

use super::apierror::{Checked, Json};
use super::backend::*;
use super::hybrid::send_with_hybrid_fallback;
use super::mounted::{MountedModel, MountedModels};
use super::openai::{effort_budget_for, thinking_for};
use super::refresh::{pull_explicit, settle, PullOutcome};
use super::refusal::wire_refusal;
use super::sched::*;
use super::stream::*;
use super::types::*;
use super::{
    aggregation, backend_wire_model, ensure_model_for, forward_ollama, inference, model_lock,
    now_rfc3339, pull_failure, release_model_lock, remote_status, unload_everywhere, AppError,
    AppState, LoadOptions, Target, Task,
};
use crate::fsutil::HashingWriter;
use crate::hybrid::Reply;
use crate::metrics::{self, UnloadReason};
use crate::reasoning::{resolve_think, upstream_params, Facts, Request, Target as ReasoningTarget};
use crate::storage::OciStore;
use crate::wire::ollama as wire_ollama;

/// Ollama's GET /api/version, extended with this daemon's own identity —
/// executable path (canonicalized at startup) and pid — so a client can
/// tell a llmman daemon from another server such as Ollama.
pub(super) async fn handle_version(State(state): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "version": env!("LLMMAN_VERSION"),
        "exe": state.0.exe.as_ref().map(|p| p.to_string_lossy()),
        "pid": std::process::id(),
        // The engine settings this daemon was started with.
        "llama_cpp_version": state.0.llama_cpp_version.tag().unwrap_or("latest"),
        "vllm_version": state.0.vllm_version,
        "vllm_image": state.0.vllm_image,
        "sglang_version": state.0.sglang_version,
    }))
}

/// What `resolve_model` would serve `manifest` as, read off the manifest.
/// Empty rather than a guess when no layer is servable at all.
fn served_format(store: &OciStore, manifest: &crate::storage::oci::Manifest) -> String {
    crate::modelpack::stored_manifest_format(store, manifest)
        .map(crate::modelpack::ModelFormat::as_str)
        .unwrap_or_default()
        .to_string()
}

/// The `details` fields a GGUF header answers; empty without one.
#[derive(Debug, Clone, Default)]
struct HeaderDetails {
    family: String,
    parameter_size: String,
    quantization_level: String,
}

impl HeaderDetails {
    fn from_gguf(gguf: Option<&crate::gguf::Info>) -> Self {
        Self {
            family: gguf
                .and_then(|i| i.architecture())
                .unwrap_or_default()
                .to_string(),
            // The header's explicit figure, else the tensor element count
            // summed across all shards (zero when a split set is incomplete).
            parameter_size: gguf
                .and_then(crate::gguf::Info::reported_parameter_count)
                .map(crate::fmt::human_count)
                .unwrap_or_default(),
            // The declared file type keeps the mixed-quant variant (the
            // modal tensor type reads Q4_K for both Q4_K_M and Q4_K_S).
            quantization_level: gguf
                .and_then(|i| {
                    i.u64("general.file_type")
                        .and_then(crate::gguf::file_type_name)
                        .map(str::to_string)
                        .or_else(|| i.quantization.clone())
                })
                .unwrap_or_default(),
        }
    }

    fn details(self, format: String) -> OllamaModelDetails {
        OllamaModelDetails {
            parent_model: String::new(),
            format,
            families: if self.family.is_empty() {
                Vec::new()
            } else {
                vec![self.family.clone()]
            },
            family: self.family,
            parameter_size: self.parameter_size,
            quantization_level: self.quantization_level,
        }
    }
}

/// Whether a model of `size` bytes and `window` tokens of `kv` bytes fit in the
/// two thirds of a Mac's `memory` that Metal gives a process, less the 1 GiB
/// llama-server leaves free. True if `memory` is unknown (0).
fn surely_fits(size: u64, window: u32, kv: u64, memory: u64) -> bool {
    let needed = size.saturating_add(kv.saturating_mul(window.into()));
    memory == 0 || needed <= (memory / 3 * 2).saturating_sub(1 << 30)
}

/// What the model lists (`/api/tags`, `/v1/models`) report of a stored model
/// besides its name and size. A function of the manifest digest, so it is kept
/// per digest ([`listed_model_facts`]): a GGUF header is 30-50ms of reads and
/// clients list models constantly.
#[derive(Debug, Clone, Default)]
pub(super) struct ModelFacts {
    format: String,
    header: HeaderDetails,
    /// `{architecture}.context_length`: what the model was trained for.
    context_length: Option<u64>,
    /// See [`crate::gguf::Info::max_kv_bytes_per_token`].
    max_kv_bytes_per_token: Option<u64>,
    /// As `/api/show` lists them, minus what only the chat template says
    /// (`tools`, `thinking`).
    capabilities: Vec<String>,
    /// The GGUF's `general.architecture`, if it has one.
    architecture: Option<String>,
    /// What the projector takes in and gives out; `None` without a readable one.
    projector: Option<crate::gguf::ProjectorCaps>,
    /// A projector that generates audio on a model without one is text to
    /// speech only.
    has_chat_template: bool,
    /// The chat template renders a request's `tools`.
    tools: bool,
    /// The template's thinking choices (see
    /// [`crate::chat_template::ThinkingControls::choices`]); `None` without a template.
    thinking: Option<Vec<&'static str>>,
}

impl ModelFacts {
    /// The facts of a model from its headers: `base` capabilities (from
    /// [`crate::modelpack::capabilities`]) plus the projector's and the
    /// GGUF's, and from `template` what only the chat template says.
    fn from_headers(
        format: String,
        header: HeaderDetails,
        base: Vec<String>,
        gguf: Option<&crate::gguf::Info>,
        projector: Option<&crate::gguf::Info>,
        template: Option<&str>,
    ) -> Self {
        let caps = crate::modelpack::with_projector_caps(base, projector);
        let tools = crate::modelpack::model_capabilities(caps.clone(), gguf, template)
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_TOOLS);
        Self {
            tools,
            thinking: template.map(|t| crate::chat_template::thinking_controls(t).choices()),
            format,
            header,
            context_length: gguf.and_then(crate::gguf::Info::context_length),
            max_kv_bytes_per_token: gguf.and_then(crate::gguf::Info::max_kv_bytes_per_token),
            capabilities: crate::modelpack::model_capabilities(caps, gguf, None),
            architecture: gguf
                .and_then(|info| info.architecture())
                .map(str::to_string),
            projector: projector.map(crate::gguf::Info::projector_caps),
            has_chat_template: gguf
                .is_some_and(|info| info.str("tokenizer.chat_template").is_some()),
        }
    }

    /// A mounted model's facts, read off its directory, with its GGUF header
    /// and chat template. Blocking.
    fn mounted(dir: &Path) -> (Self, Option<crate::gguf::Info>, Option<String>) {
        let Ok(path) = crate::modelpack::resolve_model_dir(dir) else {
            return (Self::default(), None, None);
        };
        let (gguf, projector) = match &path {
            crate::modelpack::ModelPath::Gguf(_, projector) => (
                crate::modelpack::dir_gguf_info(dir),
                projector
                    .as_ref()
                    .and_then(|p| crate::gguf::read_info(p).ok()),
            ),
            _ => (None, None),
        };
        let template = match &gguf {
            Some(info) => info.str("tokenizer.chat_template").map(str::to_string),
            None => crate::modelpack::dir_chat_template(dir),
        };
        let kind = match &path {
            crate::modelpack::ModelPath::SafeTensors(d) if crate::modelpack::dir_is_decision(d) => {
                crate::modelpack::CAPABILITY_DECISION
            }
            _ => crate::modelpack::CAPABILITY_COMPLETION,
        };
        let mut base = vec![kind.to_string()];
        if path.mmproj().is_some() {
            base.push(crate::modelpack::CAPABILITY_VISION.to_string());
        }
        let facts = Self::from_headers(
            path.format().to_string(),
            HeaderDetails::from_gguf(gguf.as_ref()),
            base,
            gguf.as_ref(),
            projector.as_ref(),
            template.as_deref(),
        );
        (facts, gguf, template)
    }

    /// The `details` object both lists carry.
    fn details(&self) -> OllamaModelDetails {
        self.header.clone().details(self.format.clone())
    }

    /// Whether it generates text. An embedding, decision, speech, image or
    /// video model replaces `completion` in its capabilities.
    fn chats(&self) -> bool {
        self.capabilities
            .iter()
            .any(|c| c == crate::modelpack::CAPABILITY_COMPLETION)
    }

    /// The trained context, `meta.n_ctx_train` on `/v1/models`.
    pub(super) fn context_length(&self) -> Option<u64> {
        self.context_length
    }

    /// The `meta.n_ctx` a llama-server load would report: `ensure_model`'s
    /// starting context and slots, capped at the trained context as
    /// llama-server caps each slot and at what its last load fitted to
    /// memory. `None` without a trained context, for a default one that a first
    /// load of this image of `size` bytes may cut on a Mac, or for a model
    /// llama-server does not serve (media, or a GGUF `gguf_engine` sends to
    /// ds4-server). Assumes [`llama_sets_slot_context`] is false.
    pub(super) fn starting_context_window(
        &self,
        state: &AppState,
        gguf_engine: GgufEngine,
        digest: &str,
        size: u64,
    ) -> Option<u32> {
        let trained = super::config::trained_ctx(self.context_length)?;
        let has = |c: &str| self.capabilities.iter().any(|have| have == c);
        // `embedding` and `decision` replace `completion` in a model's capabilities.
        let embedding = has(crate::modelpack::CAPABILITY_EMBEDDING);
        let decision = has(crate::modelpack::CAPABILITY_DECISION);
        if !(has(crate::modelpack::CAPABILITY_COMPLETION) || embedding || decision) {
            return None;
        }
        if ds4_serves_gguf(
            gguf_engine,
            self.architecture.as_deref(),
            embedding,
            decision,
            ds4_server_on_path,
        ) {
            return None;
        }
        let (configured, explicit) = state.0.ctx_setting(embedding);
        let ctx_size = super::initial_ctx_size(configured, explicit, Some(trained), embedding);
        let num_parallel = super::effective_num_parallel(ctx_size, state.0.num_parallel, embedding);
        let window = super::loaded_context_window(
            super::Engine::LlamaServer,
            ctx_size,
            Some(trained),
            num_parallel,
            explicit,
        )?;
        let window = window.min(trained);
        if let Some(fitted) = state.0.fitted(digest) {
            return Some(window.min(fitted));
        }
        // Elsewhere `memory` may be the host's, not the GPU's.
        let may_be_cut = cfg!(target_os = "macos")
            && !(explicit || embedding || decision)
            && self
                .max_kv_bytes_per_token
                .is_some_and(|kv| !surely_fits(size, window, kv, state.0.memory));
        (!may_be_cut).then_some(window)
    }

    /// `architecture.input_modalities` as llama-server reports it before a
    /// load: `text`, plus `image` with vision and `audio` with an audio
    /// encoder (video is left to a loaded model). `None` for a model that does
    /// not generate text (embedding, media, decision).
    pub(super) fn input_modalities(&self) -> Option<Vec<&'static str>> {
        let has = |c: &str| self.capabilities.iter().any(|have| have == c);
        has(crate::modelpack::CAPABILITY_COMPLETION).then(|| {
            let mut modalities = vec!["text"];
            if has(crate::modelpack::CAPABILITY_VISION) {
                modalities.push("image");
            }
            if self.projector.is_some_and(|p| p.audio) {
                modalities.push("audio");
            }
            modalities
        })
    }

    /// `architecture.output_modalities`: `text`, plus `audio` when the projector
    /// generates speech; `audio` alone for text to speech without a chat
    /// template.
    pub(super) fn output_modalities(&self) -> Vec<&'static str> {
        let gen_audio = self.projector.is_some_and(|p| p.gen_audio);
        let mut modalities = Vec::new();
        if !gen_audio || self.has_chat_template {
            modalities.push("text");
        }
        if gen_audio {
            modalities.push("audio");
        }
        modalities
    }
}

/// The rows of a model list: the store's, less those a mounted model shadows,
/// then the mounted ones; with `only`, a resolved reference, that model's
/// alone. Blocking.
pub(super) fn listed_rows(
    store_path: &Path,
    cache_path: &Path,
    mounted: &MountedModels,
    only: Option<&str>,
) -> anyhow::Result<Vec<(crate::storage::oci::ImageSummary, Arc<ModelFacts>)>> {
    if let Some(mount) = only.and_then(|reference| mounted.find(reference)) {
        return Ok(vec![(mount.summary(), mounted_facts(mount))]);
    }

    let store = OciStore::open(store_path)?;
    let (mut list, mounts): (Vec<_>, Vec<&MountedModel>) = match only {
        Some(reference) => {
            let descriptor = match store.find(reference) {
                Ok(descriptor) => descriptor,
                Err(e) if e.is::<crate::storage::oci::NotFound>() => return Ok(Vec::new()),
                Err(e) => return Err(e),
            };
            (vec![store.summary(descriptor)], Vec::new())
        }
        None => (store.list()?, mounted.iter().collect()),
    };
    // A digest can resolve to a stored tag shadowed by a mount.
    list.retain(|img| mounted.find(&img.reference).is_none());
    let facts = listed_model_facts(&store, store_path, cache_path, &list, only.is_none());
    let mounts = mounts.into_iter().map(|m| (m.summary(), mounted_facts(m)));
    Ok(list.into_iter().zip(facts).chain(mounts).collect())
}

/// [`ModelFacts::mounted`], kept once read: a mounted directory is read-only.
fn mounted_facts(m: &MountedModel) -> Arc<ModelFacts> {
    static CACHE: LazyLock<StdMutex<HashMap<String, Arc<ModelFacts>>>> =
        LazyLock::new(|| StdMutex::new(HashMap::new()));
    let digest = m.digest();
    if let Some(facts) = CACHE.lock().unwrap().get(&digest) {
        return facts.clone();
    }
    let (facts, gguf, _) = ModelFacts::mounted(&m.dir);
    let facts = Arc::new(facts);
    if gguf.is_some() || facts.format == "safetensors" {
        CACHE.lock().unwrap().insert(digest, facts.clone());
    }
    facts
}

/// Refuses `action` on a mounted model, which only a stored one can take.
fn refuse_mounted(state: &AppState, reference: &str, action: &str) -> Result<(), AppError> {
    match state.0.mounted.refusal(reference, action) {
        Some(msg) => Err(AppError::status(StatusCode::BAD_REQUEST, msg)),
        None => Ok(()),
    }
}

/// [`ModelFacts`] by store and manifest digest. Only a header that was read
/// is kept: a compressed layer's GGUF is unreadable until first extracted.
static MODEL_FACTS: LazyLock<StdMutex<ModelFactsCache>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));

/// The cache's rows: `(store, manifest digest)` to the facts read for it.
type ModelFactsCache = HashMap<(PathBuf, String), Arc<ModelFacts>>;

/// The [`ModelFacts`] of each of `list`, cached where possible. When `list` is
/// the `whole_store`, models the store no longer lists are forgotten. Blocking.
pub(super) fn listed_model_facts(
    store: &OciStore,
    store_path: &Path,
    cache_path: &Path,
    list: &[crate::storage::oci::ImageSummary],
    whole_store: bool,
) -> Vec<Arc<ModelFacts>> {
    let key = |digest: &str| (store_path.to_path_buf(), digest.to_string());
    let facts = list
        .iter()
        .map(|img| {
            if let Some(facts) = MODEL_FACTS.lock().unwrap().get(&key(&img.digest)) {
                return facts.clone();
            }
            let Ok(manifest) = store.read_manifest(&img.digest) else {
                return Arc::default();
            };
            let (gguf, weights_pending) =
                crate::modelpack::gguf_info_checked(store_path, cache_path, &manifest);
            let projector = crate::modelpack::projector_info(store_path, cache_path, &manifest);
            let template = match &gguf {
                Some(info) => info.str("tokenizer.chat_template").map(str::to_string),
                None => crate::modelpack::chat_template(store, store_path, cache_path, &manifest),
            };
            let facts = Arc::new(ModelFacts::from_headers(
                served_format(store, &manifest),
                HeaderDetails::from_gguf(gguf.as_ref()),
                crate::modelpack::capabilities(store, &manifest),
                gguf.as_ref(),
                projector.as_ref(),
                template.as_deref(),
            ));
            // Not cached while a compressed weight shard or projector is unextracted.
            let projector_pending =
                projector.is_none() && crate::modelpack::has_projector_layer(&manifest);
            if gguf.is_some() && !weights_pending && !projector_pending {
                MODEL_FACTS
                    .lock()
                    .unwrap()
                    .insert(key(&img.digest), facts.clone());
            }
            facts
        })
        .collect();
    if whole_store {
        let listed: HashSet<&str> = list.iter().map(|img| img.digest.as_str()).collect();
        MODEL_FACTS
            .lock()
            .unwrap()
            .retain(|(store, digest), _| store != store_path || listed.contains(digest.as_str()));
    }
    facts
}

#[cfg(test)]
pub(super) fn cached_model_facts(store_path: &Path) -> usize {
    let cache = MODEL_FACTS.lock().unwrap();
    cache
        .keys()
        .filter(|(store, _)| store == store_path)
        .count()
}

pub(super) async fn handle_tags(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, AppError> {
    let (store_path, cache_path) = (state.0.store_path.clone(), state.0.cache_path.clone());
    let mounted = state.0.mounted.clone();
    // Off the worker: an uncached header is blocking reads.
    let mut models = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        Ok(listed_rows(&store_path, &cache_path, &mounted, None)?
            .into_iter()
            .map(|(img, facts)| OllamaModelInfo {
                modified_at: img
                    .modified_secs()
                    .and_then(|secs| chrono::DateTime::from_timestamp(secs as i64, 0))
                    .map(|dt| dt.to_rfc3339())
                    .unwrap_or_else(now_rfc3339),
                name: img.reference.clone(),
                model: img.reference,
                size: img.size,
                digest: img.digest,
                details: facts.details(),
            })
            .collect::<Vec<_>>())
    })
    .await
    .context("list models task panicked")??;
    // A peer's models are servable from here too, by forwarding.
    if aggregation::aggregates(&state, &headers) {
        for (_, peer) in aggregation::poll::<OllamaTagsResponse>(&state, "/api/tags").await {
            for m in peer.models {
                if !models.iter().any(|have| have.name == m.name) {
                    models.push(m);
                }
            }
        }
    }
    Ok(Json(OllamaTagsResponse { models }))
}

/// One stored model in `GET /llmman/models`: what an agent offered every
/// model needs to list it, without a request per model.
#[derive(Debug, Serialize)]
pub(super) struct LocalModelResponse {
    /// As `/api/tags` names it, which every route resolves.
    name: String,
    /// Whether it generates text.
    chat: bool,
    vision: bool,
    tools: bool,
    /// The window a load would serve, else the trained one.
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<u64>,
    /// The template's thinking choices; absent without a template.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Vec<&'static str>>,
    /// Whether it is loaded now. Absent when not, or when the daemon was
    /// busy loading another model and did not wait to find out.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    loaded: bool,
    /// When it was pulled or last re-pulled, in seconds since the epoch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pulled: Option<u64>,
}

/// Every stored model, as [`LocalModelResponse`]s. Loads nothing.
pub(super) async fn local_models(state: &AppState) -> Result<Vec<LocalModelResponse>, AppError> {
    let (store_path, cache_path) = (state.0.store_path.clone(), state.0.cache_path.clone());
    let rows = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let store = OciStore::open(&store_path)?;
        let list = store.list()?;
        let facts = listed_model_facts(&store, &store_path, &cache_path, &list, true);
        Ok(list.into_iter().zip(facts).collect::<Vec<_>>())
    })
    .await
    .context("list models task panicked")??;
    let user_sizes_slots = llama_sets_slot_context(&extra_args_from_env(LLAMA_ARGS_VAR), true);
    let gguf_engine = gguf_engine_from_env();
    // A load holds the manager for as long as it takes; a launch does not
    // wait for it to learn what is loaded.
    let loaded: HashSet<String> = state
        .0
        .manager
        .try_lock()
        .map(|mgr| mgr.running.values().map(|m| m.digest.clone()).collect())
        .unwrap_or_default();
    Ok(rows
        .into_iter()
        .map(|(img, facts)| LocalModelResponse {
            loaded: loaded.contains(&img.digest),
            pulled: img.modified_secs(),
            name: img.reference,
            chat: facts.chats(),
            vision: facts
                .capabilities
                .iter()
                .any(|c| c == crate::modelpack::CAPABILITY_VISION),
            tools: facts.tools,
            context: (!user_sizes_slots)
                .then(|| {
                    facts
                        .starting_context_window(state, gguf_engine, &img.digest, img.size)
                        .map(u64::from)
                })
                .flatten()
                .or(facts.context_length()),
            thinking: facts.thinking.clone(),
        })
        .collect())
}

/// The subset of a [`RunningModel`](super::RunningModel) `handle_ps` needs, cloned out while
/// holding `manager`'s lock (see `handle_ps`) so the per-model `/props`
/// round trips afterward don't hold that lock for the duration.
struct PsEntry {
    name: String,
    digest: String,
    size: u64,
    memory: Option<crate::metrics::ModelMemory>,
    port: u16,
    pid: Option<u32>,
    processor: String,
    started_at: String,
    expires_at: Option<chrono::DateTime<chrono::Utc>>,
    /// See `RunningModel::context_window` — the window this load was
    /// given, for a backend that reports none of its own.
    context_window: Option<u32>,
    in_flight: u32,
    slots: Option<u32>,
}

pub(super) async fn handle_ps(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let entries: Vec<PsEntry> = {
        let mgr = state.0.manager.lock().await;
        mgr.running
            .iter()
            .map(|(name, m)| PsEntry {
                name: name.clone(),
                digest: m.digest.clone(),
                size: m.size,
                memory: m.memory(),
                port: m.port,
                pid: m.pid(),
                processor: m.processor(),
                started_at: m.started_at.clone(),
                expires_at: m
                    .keep_alive
                    .and_then(|d| chrono::Duration::from_std(d).ok())
                    .map(|d| m.last_active_wall + d),
                context_window: m.context_window,
                in_flight: m.in_flight,
                slots: m.parallel_slots,
            })
            .collect()
    };

    let details = loaded_details(&state, &entries).await;
    let mut models = Vec::with_capacity(entries.len());
    for (entry, details) in entries.into_iter().zip(details) {
        // The live figure first; failing that, the window this daemon
        // gave the load. vLLM and MLX expose no `/props`, and a caller
        // reading this back (see `local_context_window` in cmd::launch)
        // would otherwise predict one from its own environment, not
        // the daemon's.
        let context_length = query_context_length(&state.0.client, entry.port)
            .await
            .or_else(|| entry.context_window.map(u64::from));
        models.push(OllamaRunningModelInfo {
            name: entry.name.clone(),
            model: entry.name,
            digest: entry.digest,
            size: entry.memory.map_or(entry.size, |memory| memory.total()),
            size_vram: entry.memory.map_or(0, |memory| memory.gpu),
            details,
            pid: entry.pid,
            port: entry.port,
            processor: entry.processor,
            context_length,
            started_at: entry.started_at,
            expires_at: entry
                .expires_at
                .map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
            node: None,
            in_flight: Some(entry.in_flight),
            slots: entry.slots,
        });
    }
    // Loaded on a peer is loaded for this node's callers too.
    if aggregation::aggregates(&state, &headers) {
        for (origin, peer) in aggregation::poll::<OllamaPsResponse>(&state, "/api/ps").await {
            models.extend(peer.models.into_iter().map(|m| OllamaRunningModelInfo {
                node: Some(origin.clone()),
                ..m
            }));
        }
    }
    Json(OllamaPsResponse { models })
}

/// The `details` of each loaded model, as `/api/tags` has them. By digest:
/// the tag may be gone or name other content since the load.
async fn loaded_details(state: &AppState, entries: &[PsEntry]) -> Vec<Option<OllamaModelDetails>> {
    let (store_path, cache_path) = (state.0.store_path.clone(), state.0.cache_path.clone());
    let mounted = state.0.mounted.clone();
    let loaded: Vec<_> = entries
        .iter()
        .map(|entry| crate::storage::oci::ImageSummary {
            reference: entry.name.clone(),
            digest: entry.digest.clone(),
            media_type: String::new(),
            size: entry.size,
            modified_at: None,
        })
        .collect();
    let count = loaded.len();
    // Off the worker: an uncached header is blocking reads.
    tokio::task::spawn_blocking(move || {
        let store = OciStore::open(&store_path).ok();
        let facts = |img: &crate::storage::oci::ImageSummary| match mounted.find(&img.reference) {
            Some(mount) => Some(mounted_facts(mount)),
            None => {
                let img = std::slice::from_ref(img);
                listed_model_facts(store.as_ref()?, &store_path, &cache_path, img, false).pop()
            }
        };
        loaded
            .iter()
            .map(|img| {
                let details = facts(img)?.details();
                (!details.format.is_empty()).then_some(details)
            })
            .collect()
    })
    .await
    .unwrap_or_else(|_| (0..count).map(|_| None).collect())
}

/// Best-effort live context-length lookup via the running llama-server's own
/// `/props` endpoint (`default_generation_settings.n_ctx`) — mirrors
/// Ollama's own preference for live runner data over anything cached (see
/// server.PsHandler's use of `v.llama.ContextLength()`). Returns `None` on
/// any failure (short timeout, connection error, unexpected shape, or a
/// vllm-backed model, which doesn't expose this endpoint at all) rather
/// than failing the whole `ps` response over one unreachable model.
async fn query_context_length(client: &Client, port: u16) -> Option<u64> {
    let body = backend_json(client, port, "/props", BACKEND_PROBE_TIMEOUT)
        .await
        .ok()?;
    body.get("default_generation_settings")?
        .get("n_ctx")?
        .as_u64()
}

/// The model a request names: `model` and its older spelling `name`, in the
/// order the route prefers them.
fn named<'a>(first: &'a str, second: &'a str) -> Result<&'a str, AppError> {
    [first, second]
        .into_iter()
        .find(|name| !name.is_empty())
        .ok_or_else(|| AppError::status(StatusCode::BAD_REQUEST, "model is required"))
}

pub(super) async fn handle_show(
    State(state): State<AppState>,
    Json(req): Json<OllamaShowRequest>,
) -> Result<impl IntoResponse, AppError> {
    // ollama sends either {"name":"..."} or {"model":"..."} depending on call site.
    let model_ref = named(req.name.as_deref().unwrap_or_default(), &req.model)?;
    // A provider-routed model is served by someone else and is never in
    // the local store, so the lookup below would report it missing and
    // send every caller that treats a 404 here as "needs pulling" — most
    // of all `daemon::ensure_model_pulled`, which `llmman launch` and
    // `llmman run` both call before their first request — off to pull a
    // reference that names no registry. Answer for it directly instead.
    if crate::providers::is_remote_ref(model_ref) {
        eprintln!("[llmman] /api/show model={model_ref:?} (provider-routed)");
        return Ok(Json(OllamaShowResponse {
            model_info: serde_json::json!({}),
            details: OllamaModelDetails {
                parent_model: String::new(),
                // Not "gguf": there are no local weights here at all, and
                // claiming a format llmman never inspected would be a
                // guess about someone else's serving stack.
                format: String::new(),
                family: String::new(),
                families: Vec::new(),
                parameter_size: String::new(),
                quantization_level: String::new(),
            },
            // Nothing local to inspect.
            capabilities: Vec::new(),
            template: None,
            thinking: None,
        }));
    }
    // Answered from its directory: a 404 here makes `run` and `launch` pull.
    if let Some(m) = state.0.mounted.find(model_ref) {
        eprintln!("[llmman] /api/show model={:?} (mounted)", m.name);
        let dir = m.dir.clone();
        let (facts, gguf, template) =
            tokio::task::spawn_blocking(move || ModelFacts::mounted(&dir))
                .await
                .context("reading the model directory")?;
        let capabilities = crate::modelpack::model_capabilities(
            facts.capabilities.clone(),
            gguf.as_ref(),
            template.as_deref(),
        );
        return Ok(Json(OllamaShowResponse {
            model_info: gguf
                .as_ref()
                .map_or_else(|| serde_json::json!({}), model_info_json),
            details: facts.details(),
            thinking: show_thinking(template.as_deref(), gguf.as_ref(), &capabilities),
            capabilities,
            template,
        }));
    }
    // Resolve the same way handle_pull stored it — otherwise a bare name
    // (e.g. "gemma4", pulled and stored as "docker.io/ai/gemma4") would
    // never be found by show/delete even though it's in the local store.
    let model_ref = crate::shortnames::resolve(model_ref).map_err(AppError::bad_request)?;
    let model_ref = model_ref.as_str();
    eprintln!("[llmman] /api/show model={model_ref:?}");
    let store = OciStore::open(&state.0.store_path)?;
    // 404 like ollama (`showOrPullModel` pulls only on not-found); a
    // broken store entry stays a 500.
    let desc = store.find(model_ref).map_err(|e| {
        if e.downcast_ref::<crate::storage::oci::NotFound>().is_some() {
            AppError::status(
                StatusCode::NOT_FOUND,
                format!("model not found: {model_ref}"),
            )
        } else {
            AppError::from(e)
        }
    })?;
    let manifest = store.read_manifest(&desc.digest)?;
    let capabilities = crate::modelpack::capabilities(&store, &manifest);
    // Off the worker: parsing a GGUF header is 30-50ms of blocking reads
    // on this host's models, and every /api/show pays it.
    let (gguf, projector) = {
        let (store_path, cache_path, manifest) = (
            state.0.store_path.clone(),
            state.0.cache_path.clone(),
            manifest.clone(),
        );
        tokio::task::spawn_blocking(move || {
            (
                crate::modelpack::gguf_info(&store_path, &cache_path, &manifest),
                crate::modelpack::projector_info(&store_path, &cache_path, &manifest),
            )
        })
        .await
        .map_err(|e| AppError::from(anyhow::anyhow!("reading GGUF metadata: {e}")))?
    };
    let capabilities = crate::modelpack::with_projector_caps(capabilities, projector.as_ref());
    // Read from the header already in hand rather than reading it twice;
    // a checkout-layout model has no header and takes the longer route.
    let template = match &gguf {
        Some(info) => info.str("tokenizer.chat_template").map(str::to_string),
        None => crate::modelpack::chat_template(
            &store,
            &state.0.store_path,
            &state.0.cache_path,
            &manifest,
        ),
    };
    let capabilities =
        crate::modelpack::model_capabilities(capabilities, gguf.as_ref(), template.as_deref());
    let thinking = show_thinking(template.as_deref(), gguf.as_ref(), &capabilities);
    Ok(Json(OllamaShowResponse {
        model_info: gguf
            .as_ref()
            .map_or_else(|| serde_json::json!({}), model_info_json),
        details: HeaderDetails::from_gguf(gguf.as_ref()).details(served_format(&store, &manifest)),
        capabilities,
        template,
        thinking,
    }))
}

/// `/api/show`'s `thinking`: only where `think` is resolved against the
/// template, llama-server's own.
fn show_thinking(
    template: Option<&str>,
    gguf: Option<&crate::gguf::Info>,
    capabilities: &[String],
) -> Option<crate::chat_template::Thinking> {
    template
        .zip(gguf)
        .filter(|(_, info)| {
            capabilities
                .iter()
                .any(|c| c == crate::modelpack::CAPABILITY_THINKING)
                && !ds4_serves_gguf(
                    gguf_engine_from_env(),
                    info.architecture(),
                    false,
                    false,
                    ds4_server_on_path,
                )
        })
        .and_then(|(template, _)| {
            let controls = crate::chat_template::thinking_controls(template);
            llama_thinking(&controls, &extra_args_from_env(LLAMA_ARGS_VAR), true).0
        })
}

/// Keys ollama's own `GetModelInfo` deletes before answering
/// (`server/routes.go`). The chat template already has its own field on
/// this response; carrying it here too made it 82% of the body on a
/// Qwen3.5 header.
const MODEL_INFO_OMITTED: [&str; 2] = ["general.name", "tokenizer.chat_template"];

/// The GGUF header as ollama's `/api/show` reports it: every metadata key
/// verbatim, minus [`MODEL_INFO_OMITTED`] and the bulk
/// [`crate::gguf::MAX_ARRAY_ELEMENTS`] cuts.
fn model_info_json(info: &crate::gguf::Info) -> serde_json::Value {
    info.metadata
        .iter()
        .filter(|(k, _)| !MODEL_INFO_OMITTED.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), metadata_cell(v)))
        .collect::<serde_json::Map<String, serde_json::Value>>()
        .into()
}

/// One metadata value as JSON — see [`model_info_json`].
///
/// An array past [`crate::gguf::MAX_ARRAY_ELEMENTS`] is `[]`, not `null`, as
/// Ollama's non-verbose `/api/show` has it.
fn metadata_cell(v: &crate::gguf::Value) -> serde_json::Value {
    use crate::gguf::Value;
    match v {
        Value::U8(n) => serde_json::Value::from(*n),
        Value::I8(n) => serde_json::Value::from(*n),
        Value::U16(n) => serde_json::Value::from(*n),
        Value::I16(n) => serde_json::Value::from(*n),
        Value::U32(n) => serde_json::Value::from(*n),
        Value::I32(n) => serde_json::Value::from(*n),
        Value::U64(n) => serde_json::Value::from(*n),
        Value::I64(n) => serde_json::Value::from(*n),
        Value::F32(f) => serde_json::Value::from(*f),
        Value::F64(f) => serde_json::Value::from(*f),
        Value::Bool(b) => serde_json::Value::from(*b),
        Value::String(s) => serde_json::Value::from(s.as_str()),
        Value::LargeArray(_) => serde_json::Value::Array(Vec::new()),
        Value::Array(a) if a.len() > crate::gguf::MAX_ARRAY_ELEMENTS => {
            serde_json::Value::Array(Vec::new())
        }
        // ollama holds a UINT8 array as Go's `[]byte`, which
        // `encoding/json` writes as a base64 string rather than a number
        // array, so that is the wire value for this element type. An
        // empty array carries no element type to go on and stays `[]`.
        Value::Array(a) if !a.is_empty() && a.iter().all(|v| matches!(v, Value::U8(_))) => {
            use base64::Engine as _;
            let bytes: Vec<u8> = a
                .iter()
                .filter_map(|v| match v {
                    Value::U8(n) => Some(*n),
                    _ => None,
                })
                .collect();
            serde_json::Value::from(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        Value::Array(a) => serde_json::Value::Array(a.iter().map(metadata_cell).collect()),
    }
}

// -- Ollama /api/pull ---------------------------------------------------------
// Mirrors `ollama.PullHandler`: streams newline-delimited JSON status objects
// (`{"status": "..."}`, matching api.ProgressResponse) ending in either
// `{"status": "success"}` or `{"error": "..."}`. Real Ollama also reports
// per-layer `digest`/`total`/`completed` fields for a byte-level progress
// bar; the Go shim's `llmman_pull` is a single opaque blocking call with no
// progress callback, so this reports coarse status only — every field is
// `omitempty` on the client side, so callers that only render `status` (as
// `llmman pull`'s own CLI progress text does) see accurate text throughout.

#[derive(Debug, Deserialize)]
pub(super) struct OllamaPullRequest {
    #[serde(default)]
    pub(super) model: String,
    // Real Ollama keeps `Name` as a deprecated fallback for `Model`
    // (server/routes.go's `cmp.Or(req.Model, req.Name)`) — some clients
    // only ever send `name`, which used to 422 outright since `model`
    // was required. Falls back below like handle_show/handle_delete
    // already do.
    #[serde(default)]
    pub(super) name: String,
    /// `false` asks for one object at the end; absent or null streams.
    #[serde(default)]
    pub(super) stream: Option<bool>,
    /// A Hugging Face token for this pull only, used before the daemon's own.
    #[serde(default)]
    pub(super) hf_token: Option<crate::hf::RequestToken>,
    /// Fail before the download when no engine here can run the model, as
    /// `llmman run` and `launch` ask.
    #[serde(default)]
    pub(super) for_run: bool,
}

pub(super) async fn handle_pull(
    State(state): State<AppState>,
    Json(req): Json<OllamaPullRequest>,
) -> Result<Response, AppError> {
    let model_ref = named(&req.model, &req.name)?;
    refuse_mounted(&state, model_ref, "pulled")?;
    let model = crate::shortnames::resolve(model_ref).map_err(AppError::bad_request)?;
    eprintln!("[llmman] /api/pull model={model:?}");
    let store_path = state.0.store_path.clone();

    // Everything, present or not, goes through pull_explicit. It
    // re-checks presence under the per-model lock (this request's own
    // check would have raced a concurrent pull anyway), asks the source of
    // a stored model whether it moved, and applies the signature policy to
    // a model that is *already* in the store. Being on disk is not being
    // trusted: it may have been pulled before a policy existed, or under
    // `warn`.
    let model_for_task = model.clone();
    let fetch = crate::sources::torrent::reference::Fetch::of(model_ref);
    let hf_token = req.hf_token;
    // Before the stream, so that the client shows the reason alone. A peer may
    // run what this node cannot.
    if req.for_run && state.0.peers.is_empty() {
        let token = hf_token.as_ref().map(|t| t.as_str());
        super::preflight::check(&state, &model, token).await?;
    }
    let pull_task = tokio::spawn(async move {
        let (mut outcome, model) = tokio::task::spawn_blocking(move || {
            let token = hf_token.as_ref().map(|t| t.as_str());
            pull_explicit(&store_path, &model_for_task, token, fetch)
                .map(|o| (o, model_for_task))
                .map_err(crate::hf::client::name_unreachable)
        })
        .await??;
        if let Some(replaced) = outcome.replaced.take() {
            settle(state, model, replaced).await;
        }
        Ok(outcome)
    });

    if req.stream == Some(false) {
        return transfer_outcome(&model, "pull", pull_task, |e| pull_failure(&model, e)).await;
    }
    Ok(stream_ffi_progress(
        model,
        "pull",
        "pulling manifest",
        pull_task,
    ))
}

// -- Ollama /api/push ---------------------------------------------------------
// Ollama's own /api/push has no equivalent in llmman's original design (the
// route didn't exist at all before), but it's the same shape as /api/pull —
// a streamed NDJSON status sequence — so `llmman push` becoming a thin
// client of this endpoint (like `llmman pull`) gets both operations onto
// the exact same Ollama-protocol wire format.

#[derive(Debug, Deserialize)]
pub(super) struct OllamaPushRequest {
    #[serde(default)]
    pub(super) model: String,
    // See OllamaPullRequest's `name` field doc comment: same deprecated
    // `Name`-falls-back-to-`Model` shape as real Ollama's PushRequest.
    #[serde(default)]
    pub(super) name: String,
    /// See `OllamaPullRequest::stream`.
    #[serde(default)]
    pub(super) stream: Option<bool>,
}

pub(super) async fn handle_push(
    State(state): State<AppState>,
    Json(req): Json<OllamaPushRequest>,
) -> Result<Response, AppError> {
    let model_ref = named(&req.model, &req.name)?;
    push_impl(state, model_ref, req.stream != Some(false)).await
}

/// The push both `/api/push` and `cmd::push` reach.
///
/// Deliberately takes no signing key. The daemon binds TCP loopback with
/// no authentication, and loopback is not user-scoped — so accepting a
/// caller-supplied key *path* would let any local user have this daemon
/// read a file only its own user can read, and sign with it using its
/// registry credentials. TCP carries no peer credentials, so there is no
/// way to tell that caller apart. Instead the digest that was pushed is
/// reported back and `cmd::push` signs it itself, which is also what
/// `cmd::transfer` already does. Nothing the daemon holds is delegable.
async fn push_impl(state: AppState, model_ref: &str, stream: bool) -> Result<Response, AppError> {
    refuse_mounted(&state, model_ref, "pushed")?;
    let model = crate::shortnames::resolve(model_ref).map_err(AppError::bad_request)?;
    eprintln!("[llmman] /api/push model={model:?}");
    let store_path = state.0.store_path.clone();

    // Unlike pull, there's nothing sensible to do if the model isn't
    // already in the local store: push has no "fetch it first" fallback.
    if OciStore::open(&store_path)
        .and_then(|s| s.find(&model))
        .is_err()
    {
        return Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("model not found: {model}"),
        ));
    }

    // See MODEL_LOCKS' doc comment: a push shares the same Go-side
    // progressState entry (keyed by this model reference) as a pull of
    // the same model, so they need the same per-model mutual exclusion —
    // but a push of one model no longer blocks a pull/push of another.
    let model_for_task = model.clone();
    let push_task = tokio::task::spawn_blocking(move || {
        let lock = model_lock(&model_for_task);
        let result = (|| {
            let _guard = lock.blocking_lock();
            let layout_dir = store_path
                .to_str()
                .ok_or_else(|| anyhow!("store path is not valid UTF-8"))?;
            crate::ffi::push(layout_dir, &model_for_task)?;
            // Read inside the lock, so this is the manifest this push
            // put there and not one a concurrent push retagged.
            let desc = OciStore::open(&store_path)?.find(&model_for_task)?;
            Ok(PushOutcome {
                digest: desc.digest,
            })
        })();
        drop(lock);
        release_model_lock(&model_for_task);
        result
    });

    if !stream {
        return transfer_outcome(&model, "push", push_task, AppError::from).await;
    }
    Ok(stream_ffi_progress(
        model,
        "push",
        "retrieving manifest",
        push_task,
    ))
}

/// What a completed push reports back, for `cmd::push --sign-key` to
/// sign. See `push_impl` for why the daemon does not sign it.
struct PushOutcome {
    digest: String,
}

/// Whatever a pull/push task needs to tell the client beyond "success",
/// as NDJSON objects emitted ahead of the terminal line — a pull's
/// verification notices, a push's digest. Both go out the one stream, so
/// `stream_ffi_progress` serves either.
trait StreamedOutcome {
    fn into_lines(self) -> Vec<serde_json::Value>;

    /// What the one object of a `"stream": false` reply says of it.
    fn into_reply(self) -> serde_json::Value;
}

/// Neither says a `result` for a model that was not stored before.
impl StreamedOutcome for PullOutcome {
    fn into_lines(self) -> Vec<serde_json::Value> {
        let result = self
            .result
            .describe()
            .map(|(result, status)| serde_json::json!({"status": status, "result": result}));
        let notices = self.notices.into_iter().map(notice_line);
        notices.chain(result).collect()
    }

    fn into_reply(self) -> serde_json::Value {
        let mut reply = serde_json::json!({"status": "success"});
        if let Some((result, _)) = self.result.describe() {
            reply["result"] = result.into();
        }
        if !self.notices.is_empty() {
            reply["notices"] = self.notices.into();
        }
        reply
    }
}

impl StreamedOutcome for PushOutcome {
    fn into_lines(self) -> Vec<serde_json::Value> {
        vec![serde_json::json!({"digest": self.digest})]
    }

    fn into_reply(self) -> serde_json::Value {
        serde_json::json!({"status": "success"})
    }
}

/// One poll's worth of NDJSON, or `None` to send nothing. `saw_bytes`
/// latches once real counts arrive: an empty snapshot after that means
/// the transfer ended while the task finishes up, and heartbeating
/// there printed a stray line under the finished bar.
fn progress_line(
    verb: &str,
    model: &str,
    snap: (String, i64, i64),
    saw_bytes: &mut bool,
) -> Option<serde_json::Value> {
    let (status, total, completed) = snap;
    if total > 0 {
        *saw_bytes = true;
        return Some(serde_json::json!({
            "status": if status.is_empty() { format!("{verb}ing {model}") } else { status },
            "total": total,
            "completed": completed.clamp(0, total),
        }));
    }
    if !status.is_empty() {
        return Some(serde_json::json!({"status": status}));
    }
    if *saw_bytes {
        return None;
    }
    Some(serde_json::json!({"status": format!("{verb}ing {model}")}))
}

fn notice_line(notice: String) -> serde_json::Value {
    serde_json::json!({"notice": notice})
}

/// NDJSON for `notices`, then `line` if any.
fn poll_output(notices: Vec<String>, line: Option<serde_json::Value>) -> String {
    notices
        .into_iter()
        .map(notice_line)
        .chain(line)
        .map(|l| l.to_string() + "\n")
        .collect()
}

/// The `"stream": false` reply to a pull or push: one object once `task` is
/// done, a failure with `failure`'s status.
async fn transfer_outcome<T: StreamedOutcome>(
    model: &str,
    verb: &str,
    task: tokio::task::JoinHandle<anyhow::Result<T>>,
    failure: impl FnOnce(anyhow::Error) -> AppError,
) -> Result<Response, AppError> {
    let result = task.await;
    // Only news of retries; undrained, the entry would stay behind.
    crate::hf::progress::take_notices(model);
    match result {
        Ok(Ok(outcome)) => Ok(Json(outcome.into_reply()).into_response()),
        Ok(Err(e)) => Err(failure(e)),
        Err(e) => Err(anyhow!("{verb} task panicked: {e}").into()),
    }
}

/// Runs `task` (a blocking FFI call already dispatched via spawn_blocking)
/// to completion, streaming an immediate `first_status` line, then polling
/// `ffi::progress(&model)` every 200ms (matching the Go shim's own mpb
/// refresh rate) until the task finishes, then a final `{"status": "success"}` or
/// `{"error": ...}` line. Shared by handle_pull and handle_push.
///
/// Each polled line includes real `total`/`completed` byte counts (mirroring
/// Ollama's own api.ProgressResponse fields) once the shim's shared
/// `progressState` (go-shim/progress_state.go) has learned a nonzero total
/// — before that, or if the FFI call is a kind that doesn't track
/// byte-level progress at all, only `status` text is included, exactly
/// like the old heartbeat-only version of this function. This is what
/// lets `llmman pull`/`llmman push` render a real progress bar instead of
/// just printing status text: the Go shim's own mpb bars
/// (go-shim/shared_oci.go) already draw real bars for these exact
/// numbers, but only reach an interactive terminal when the FFI call runs
/// in the foreground CLI process (e.g. `llmman transfer`) — here it runs
/// inside the daemon, whose stdio is redirected to a log file (see
/// daemon::ensure_server), so polling and relaying over this NDJSON
/// stream is the only way those numbers reach `llmman pull`/`llmman push`.
fn stream_ffi_progress<T: StreamedOutcome + Send + 'static>(
    model: String,
    verb: &'static str,
    first_status: &'static str,
    task: tokio::task::JoinHandle<anyhow::Result<T>>,
) -> Response {
    let first_line = serde_json::json!({"status": first_status}).to_string() + "\n";
    let stream = futures::stream::once(futures::future::ready(Bytes::from(first_line)))
        .chain(futures::stream::unfold((Some(task), false), move |state| {
            let (task, mut saw_bytes) = state;
            let model = model.clone();
            async move {
                let mut task = task?;
                tokio::select! {
                    result = &mut task => {
                        let mut out = poll_output(crate::hf::progress::take_notices(&model), None);
                        let line = match result {
                            Ok(Ok(outcome)) => {
                                for field in outcome.into_lines() {
                                    out.push_str(&field.to_string());
                                    out.push('\n');
                                }
                                serde_json::json!({"status": "success"}).to_string()
                            }
                            Ok(Err(e)) => serde_json::json!({"error": format!("{e:#}")}).to_string(),
                            Err(e) => serde_json::json!({"error": format!("{verb} task panicked: {e}")}).to_string(),
                        };
                        out.push_str(&line);
                        out.push('\n');
                        Some((Bytes::from(out), (None, saw_bytes)))
                    }
                    _ = sleep(Duration::from_millis(200)) => {
                        // A HuggingFace pull tracks its own progress natively
                        // (crate::hf::progress) rather than through the Go
                        // shim's — check that first, since only one of the
                        // two will ever actually be tracking `model` for a
                        // given task.
                        let rust_snap = crate::hf::progress::poll(&model);
                        let mut go_snap = (rust_snap.total == 0).then(|| crate::ffi::progress(&model).ok()).flatten();
                        let (status, total, completed) = if rust_snap.total > 0 {
                            (rust_snap.status, rust_snap.total, rust_snap.completed)
                        } else if !rust_snap.status.is_empty() {
                            (rust_snap.status, 0, 0)
                        } else if let Some(p) = &go_snap {
                            (p.status.clone(), p.total, p.completed)
                        } else {
                            (String::new(), 0, 0)
                        };
                        let line = progress_line(verb, &model, (status, total, completed), &mut saw_bytes);
                        let mut notices = crate::hf::progress::take_notices(&model);
                        notices.extend(go_snap.take().into_iter().flat_map(|p| p.notices));
                        let out = poll_output(notices, line);
                        Some((Bytes::from(out), (Some(task), saw_bytes)))
                    }
                }
            }
        }))
        .map(Ok::<_, std::convert::Infallible>);

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap()
}

pub(super) async fn handle_delete(
    State(state): State<AppState>,
    Json(req): Json<OllamaDeleteRequest>,
) -> Result<impl IntoResponse, AppError> {
    let requested = named(req.name.as_deref().unwrap_or_default(), &req.model)?;
    refuse_mounted(&state, requested, "removed")?;
    // See handle_show: resolve the same way handle_pull stored it.
    let model_ref = crate::shortnames::resolve(requested).map_err(AppError::bad_request)?;
    // As in `unload_model`: a load in flight registers its runner first, so
    // the eviction below sees it.
    let load_id =
        super::load_identity(&state.0.store_path, &model_ref).map_err(AppError::bad_request)?;
    let _guard = super::acquire_load_lock(&load_id).await;
    let store = OciStore::open(&state.0.store_path)?;
    match store.remove(&model_ref) {
        Ok(removed) => {
            // By the name that went: for a digest, that is its tag.
            evict_running(&state, &removed, |_| true).await;
            Ok(StatusCode::OK)
        }
        Err(e) if e.is::<crate::storage::oci::NotFound>() => Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("model '{requested}' not found"),
        )),
        Err(e) => Err(e.into()),
    }
}

// -- Ollama /api/copy ---------------------------------------------------------

/// Mirrors `ollama.CopyHandler`: `llmman cp` over the wire, with
/// ollama's 404 for a missing source.
pub(super) async fn handle_copy(
    State(state): State<AppState>,
    Json(req): Json<OllamaCopyRequest>,
) -> Result<impl IntoResponse, AppError> {
    if req.source.is_empty() || req.destination.is_empty() {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "source and destination are required",
        ));
    }
    refuse_mounted(&state, &req.source, "copied")?;
    refuse_mounted(&state, &req.destination, "replaced by a copy")?;
    // Both resolved the way handle_pull stores a model, so a bare
    // `mine:tag` destination is found by the /api/chat that follows.
    let source = crate::shortnames::resolve(&req.source).map_err(AppError::bad_request)?;
    let destination =
        crate::shortnames::resolve(&req.destination).map_err(AppError::bad_request)?;
    eprintln!("[llmman] /api/copy {source:?} -> {destination:?}");
    let store = OciStore::open(&state.0.store_path)?;
    if store.find(&source).is_err() {
        return Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.source),
        ));
    }
    let digest = copy_blocking(&state, source, destination.clone()).await?;
    evict_if_retagged(&state, &destination, &digest).await;
    Ok(StatusCode::OK)
}

/// [`crate::cmd::cp::copy`] off the request workers: replacing a tag sweeps
/// the store.
async fn copy_blocking(
    state: &AppState,
    source: String,
    destination: String,
) -> Result<String, AppError> {
    let (store_path, cache_path) = (state.0.store_path.clone(), state.0.cache_path.clone());
    tokio::task::spawn_blocking(move || {
        let store = OciStore::open(store_path)?;
        crate::cmd::cp::copy(&store, &cache_path, &source, &destination)
    })
    .await
    .context("copy task panicked")?
    .map_err(AppError::from)
}

/// Drops a loaded model whose tag `/api/copy` or `/api/create` just
/// pointed at other content, so the next request loads that content.
async fn evict_if_retagged(state: &AppState, reference: &str, digest: &str) {
    evict_running(state, reference, |m| m.digest != digest).await;
}

/// Stops the running model named `reference` if it is `stale`.
/// Keys are compared tag-defaulted, since a runner may be keyed `m:latest`
/// for a tag written as `m`. In-flight requests on it are cut, as an
/// explicit `keep_alive: 0` unload cuts them.
async fn evict_running(
    state: &AppState,
    reference: &str,
    stale: impl Fn(&super::RunningModel) -> bool,
) {
    let want = crate::storage::default_tag(reference);
    let mut mgr = state.0.manager.lock().await;
    let stale: Vec<String> = mgr
        .running
        .iter()
        .filter(|(k, m)| stale(m) && crate::storage::default_tag(k) == want)
        .map(|(k, _)| k.clone())
        .collect();
    let mut unloaded = Vec::new();
    for key in stale {
        unloaded.extend(super::take_reserved(state, &mut mgr, &key));
        metrics::record_model_unload(&key, UnloadReason::Requested);
    }
    drop(mgr);
    let _ = super::stop_all(state, unloaded).await;
}

// -- Ollama /api/blobs, /api/create --------------------------------------------
//
// Ollama's import flow: `POST /api/blobs/sha256:<digest>` uploads each raw
// file (after a `HEAD` to skip ones already present), then `POST
// /api/create` names them under `files`. Uploads land in a staging
// directory; `create` packages them with `OciStore::build`, the same path
// as `llmman build`, so the result is an ordinary store image.

/// Where uploads wait for a `create`. Kept afterwards, so one upload can
/// back several creates; `storage::gc::prune_cache` sweeps the directory
/// at the next startup once it has been idle for its grace period.
fn blob_staging_dir(state: &AppState) -> PathBuf {
    state.0.cache_path.join("blobs")
}

/// Per-process counter making concurrent requests' temp paths distinct
/// (see `OciStore::write_ref`).
static STAGING_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn staging_temp_name(prefix: &str) -> String {
    let n = STAGING_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}-{}-{n}", std::process::id())
}

/// The staging path for `digest`, or a 400 if it isn't `sha256:<64 hex>`
/// — which is also what keeps the path inside the staging directory.
fn staged_blob_path(state: &AppState, digest: &str) -> Result<PathBuf, AppError> {
    let hex = digest.strip_prefix("sha256:").unwrap_or_default();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!("invalid digest {digest:?}: expected sha256:<64 hex digits>"),
        ));
    }
    Ok(blob_staging_dir(state).join(hex.to_ascii_lowercase()))
}

/// `HEAD /api/blobs/:digest` — mirrors `ollama.HeadBlobHandler`.
pub(super) async fn handle_blob_head(
    State(state): State<AppState>,
    Checked(UrlPath(digest)): Checked<UrlPath<String>>,
) -> Result<StatusCode, AppError> {
    let path = staged_blob_path(&state, &digest)?;
    Ok(if path.is_file() {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    })
}

/// `POST /api/blobs/:digest` — streams the body to staging, kept only if
/// it hashes to `digest`. Mirrors `ollama.CreateBlobHandler`.
pub(super) async fn handle_blob_upload(
    State(state): State<AppState>,
    Checked(UrlPath(digest)): Checked<UrlPath<String>>,
    body: Body,
) -> Result<StatusCode, AppError> {
    use tokio::io::AsyncWriteExt as _;

    let dest = staged_blob_path(&state, &digest)?;
    if dest.is_file() {
        return Ok(StatusCode::OK);
    }
    let dir = blob_staging_dir(&state);
    tokio::fs::create_dir_all(&dir).await?;
    let tmp = dir.join(staging_temp_name("tmp"));
    let mut file = HashingWriter::new(tokio::fs::File::create(&tmp).await?);
    let mut stream = body.into_data_stream();
    let written = async {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("read upload body")?;
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        anyhow::Ok(())
    }
    .await;
    if let Err(e) = written {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(e.into());
    }
    let actual = format!("sha256:{}", file.finish().1);
    if !actual.eq_ignore_ascii_case(&digest) {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!("digest mismatch, expected {digest:?}, got {actual:?}"),
        ));
    }
    tokio::fs::rename(&tmp, &dest).await?;
    eprintln!("[llmman] /api/blobs stored {digest} ({})", dest.display());
    Ok(StatusCode::CREATED)
}

/// The two halves of `ollama.CreateHandler` an OCI artifact can express:
/// `from` (alias an existing model) and `files` (package uploaded blobs
/// via `OciStore::build`). Modelfile fields — `system`, `template`,
/// `parameters`, `quantize`, ... — have no counterpart here (the GGUF's
/// own chat template applies), so each is refused with a 400 naming it
/// rather than dropped: a caller that set a system prompt must not hear
/// "success". Answers like ollama: `{"status": ...}` lines ending in
/// `success`, or one object for `stream: false`.
pub(super) async fn handle_create(
    State(state): State<AppState>,
    Json(req): Json<OllamaCreateRequest>,
) -> Result<Response, AppError> {
    let model = named(&req.model, &req.name)?;
    let refused: Vec<&str> = req
        .unsupported
        .iter()
        .filter(|(_, v)| !is_empty_json(v))
        .map(|(k, _)| k.as_str())
        .collect();
    if !refused.is_empty() {
        let mut refused = refused;
        refused.sort_unstable();
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!(
                "/api/create: {} not supported by llmman — models are plain OCI artifacts \
                 whose GGUF carries its own chat template; only `from` (alias an existing \
                 model) and `files` (package uploaded blobs) are honoured",
                refused.join(", ")
            ),
        ));
    }
    refuse_mounted(&state, model, "replaced by a created model")?;
    // Resolved like handle_copy's destination. A `@digest` spelling names
    // content, which a created model doesn't have yet (see cp.rs).
    let model = &crate::shortnames::resolve(model).map_err(AppError::bad_request)?;
    if crate::storage::split_ref_digest(model).1.is_some() {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "/api/create: the model name can't be a digest reference",
        ));
    }
    let files = req.files.unwrap_or_default();
    let from = req.from.filter(|f| !f.is_empty());
    let statuses: Vec<String> = match (from, files.is_empty()) {
        (Some(_), false) => {
            return Err(AppError::status(
                StatusCode::BAD_REQUEST,
                "/api/create: `from` and `files` are mutually exclusive here",
            ))
        }
        (None, true) => {
            return Err(AppError::status(
                StatusCode::BAD_REQUEST,
                "/api/create: one of `from` or `files` is required",
            ))
        }
        (Some(from), true) => {
            refuse_mounted(&state, &from, "copied")?;
            let source = crate::shortnames::resolve(&from).map_err(AppError::bad_request)?;
            eprintln!("[llmman] /api/create {model:?} from {source:?}");
            let store = OciStore::open(&state.0.store_path)?;
            if store.find(&source).is_err() {
                return Err(AppError::status(
                    StatusCode::NOT_FOUND,
                    format!("model '{from}' not found"),
                ));
            }
            let digest = copy_blocking(&state, source.clone(), model.to_string()).await?;
            evict_if_retagged(&state, model, &digest).await;
            vec![format!("using existing layer {source}")]
        }
        (None, false) => {
            eprintln!(
                "[llmman] /api/create {model:?} from {} uploaded file(s)",
                files.len()
            );
            let staged = files
                .iter()
                .map(|(name, digest)| Ok((name.clone(), staged_file(&state, name, digest)?)))
                .collect::<Result<Vec<_>, AppError>>()?;
            let store_path = state.0.store_path.clone();
            let cache_path = state.0.cache_path.clone();
            let staging = blob_staging_dir(&state);
            let model_owned = model.to_string();
            let (digest, statuses) = tokio::task::spawn_blocking(move || {
                create_from_staged_blobs(&store_path, &cache_path, &staging, &model_owned, &staged)
            })
            .await
            .context("create task panicked")??;
            evict_if_retagged(&state, model, &digest).await;
            statuses
        }
    };
    let mut lines: Vec<serde_json::Value> = statuses
        .into_iter()
        .map(|s| serde_json::json!({"status": s}))
        .collect();
    lines.push(serde_json::json!({"status": "success"}));
    Ok(if req.stream {
        let body: String = lines.iter().map(|l| l.to_string() + "\n").collect();
        ([("content-type", "application/x-ndjson")], body).into_response()
    } else {
        Json(lines.pop().unwrap_or_default()).into_response()
    })
}

/// The placeholders a client sends for a Modelfile field it isn't using.
fn is_empty_json(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => true,
        serde_json::Value::String(s) => s.is_empty(),
        serde_json::Value::Object(m) => m.is_empty(),
        serde_json::Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

/// One `files` entry, checked: a bare file name (`../` would escape the
/// build directory), a well-formed digest, and an upload that has landed.
fn staged_file(state: &AppState, name: &str, digest: &str) -> Result<PathBuf, AppError> {
    let bare = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == name);
    if !bare {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!("files: {name:?} must be a bare file name"),
        ));
    }
    let src = staged_blob_path(state, digest)?;
    if !src.is_file() {
        return Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("files: {digest} for {name:?} was never uploaded to /api/blobs"),
        ));
    }
    Ok(src)
}

/// Hard-links (or copies) the staged uploads into a directory under the
/// caller's file names — `build` classifies layers by extension, so
/// `model.gguf` is what makes a servable model — and runs `OciStore::build`
/// on it as `llmman build <dir>` would.
fn create_from_staged_blobs(
    store_path: &Path,
    cache_path: &Path,
    staging: &Path,
    model: &str,
    files: &[(String, PathBuf)],
) -> anyhow::Result<(String, Vec<String>)> {
    // `create_dir`, not `create_dir_all`: a leftover directory from a
    // crashed daemon with a reused pid must not feed stale files to build.
    let tmp = (0..3)
        .map(|_| staging.join(staging_temp_name("create")))
        .find_map(|dir| std::fs::create_dir(&dir).ok().map(|()| dir))
        .ok_or_else(|| {
            anyhow!(
                "couldn't create a fresh build directory under {}",
                staging.display()
            )
        })?;
    let result = (|| {
        let mut statuses = Vec::new();
        for (name, src) in files {
            let dst = tmp.join(name);
            if std::fs::hard_link(src, &dst).is_err() {
                std::fs::copy(src, &dst)
                    .with_context(|| format!("stage {name} from {}", src.display()))?;
            }
            let digest = src.file_name().unwrap_or_default().to_string_lossy();
            statuses.push(format!("using sha256:{digest} as {name}"));
        }
        let store = OciStore::open(store_path)?;
        let desc = crate::storage::gc::after_retag(&store, cache_path, model, || {
            store.build(&tmp, model, &HashMap::new(), false)
        })?;
        statuses.push(format!("writing manifest {}", desc.digest));
        Ok((desc.digest, statuses))
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

// -- Ollama /api/chat ---------------------------------------------------------

/// The body ollama answers a message-less `/api/chat` with. `Default` for
/// the rest of `OllamaMessage`, not explicit `None`s: every other field is
/// `skip_serializing_if`, so this reaches the wire as the bare
/// `{"role":"assistant","content":""}` ollama 0.32.6 sends.
fn empty_chat_chunk(model: String, done_reason: &str) -> OllamaChatChunk {
    OllamaChatChunk {
        model,
        created_at: now_rfc3339(),
        message: OllamaMessage {
            role: "assistant".into(),
            ..Default::default()
        },
        done: true,
        done_reason: Some(done_reason.into()),
        logprobs: None,
        metrics: OllamaMetrics::default(),
    }
}

/// Ollama's 400 for a `think` that is neither a boolean nor a string.
fn check_think(think: &Option<serde_json::Value>) -> Result<(), AppError> {
    wire_ollama::check_think(think)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))
}

/// 400 for an option llmman reads that is sent with the wrong type.
fn check_options(options: &Option<serde_json::Value>) -> Result<(), AppError> {
    wire_ollama::check_options(options)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))
}

/// 400 for a `format` that is neither `"json"` nor a schema object.
fn check_format(format: &Option<serde_json::Value>) -> Result<(), AppError> {
    wire_ollama::check_format(format)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))
}

/// Ollama's 400 for a `top_logprobs` outside 0 to 20.
fn check_top_logprobs(top_logprobs: Option<i64>) -> Result<(), AppError> {
    wire_ollama::check_top_logprobs(top_logprobs)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))
}

pub(super) async fn handle_ollama_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OllamaChatRequest>,
) -> Result<Response, AppError> {
    eprintln!(
        "[llmman] /api/chat model={:?} messages={}",
        req.model,
        req.messages.len()
    );
    check_think(&req.think)?;
    check_format(&req.format)?;
    check_options(&req.options)?;
    check_top_logprobs(req.top_logprobs)?;
    if req.messages.is_empty() {
        inference::note_no_inference();
    }

    // Empty messages are ollama's unload request when paired with
    // `keep_alive: 0`, and its load-only request on their own — the same
    // two short-circuits `handle_ollama_generate` already implements for
    // an empty `prompt`, which cites ollama's own `server/routes.go` for
    // both; its `ChatHandler` carries the pair as well. Without them an
    // empty `messages` array reaches `stream_ollama`, which asks the
    // backend to continue from nothing: the caller gets a real, arbitrary
    // generation and `done_reason: "stop"` where ollama answers with an
    // empty message, and a `keep_alive: 0` never unloads anything.
    if req.messages.is_empty() && is_explicit_unload(&req.keep_alive) {
        unload_everywhere(&state, crate::hybrid::local_half(&req.model), &headers).await?;
        return Ok(Json(empty_chat_chunk(req.model, "unload")).into_response());
    }

    // The options blob still applies to a load-only request (the
    // empty-messages branch inside): a preload that names num_thread or
    // num_ctx should start the process with it, same as a generating
    // request would.
    let model_ref = req.model.clone();
    let started = Instant::now();
    let opening = req.messages.iter().find(|m| m.role != "system");
    let opts = LoadOptions {
        session: aggregation::session(&state, &headers, None, opening.map(|m| &m.content)),
        stays: req.messages.is_empty(),
        ..opt_load_options(&req.options)
    };
    send_with_hybrid_fallback(
        &state,
        &model_ref,
        Some(&headers),
        opts,
        Reply::asked(req.options.as_ref(), &["num_predict"]),
        |model, target, guard| {
            ollama_chat_to(&state, &headers, &req, model, target, guard, started)
        },
    )
    .await
}

/// [`handle_ollama_chat`] against one resolved target. `started` is when
/// the request arrived; the time to here is its `load_duration`.
#[allow(clippy::too_many_arguments)]
async fn ollama_chat_to(
    state: &AppState,
    headers: &HeaderMap,
    req: &OllamaChatRequest,
    model: String,
    target: Target,
    guard: ActivityGuard,
    started: Instant,
) -> Result<Response, AppError> {
    // A provider loads nothing; and the hosted half of a hybrid retry
    // must not be charged the failed local attempt.
    let load_duration = if target.is_remote() {
        Duration::ZERO
    } else {
        started.elapsed()
    };
    if matches!(target, Target::Peer(_)) {
        return forward_ollama(state, &target, "/api/chat", headers, req, &model, guard).await;
    }
    if req.messages.is_empty() {
        refresh_activity(guard, resolve_keep_alive(&req.keep_alive)).await;
        return Ok(Json(empty_chat_chunk(req.model.clone(), "load")).into_response());
    }

    let keep_alive = resolve_keep_alive(&req.keep_alive);
    let activity = begin_activity(guard, Some(keep_alive)).await;
    // See backend_wire_model's own doc comment — usually just `model`
    // itself, but a different value for an Engine::Mlx backend or a
    // remote provider. Only this one outgoing request field, never the
    // response chunk's own `model` field below (which must keep echoing
    // back `model` as-is).
    let wire_model = backend_wire_model(state, &target, &model).await;
    let think = resolve_think(&req.think, thinking_for(state, &target).await.as_ref());
    let mut oai = wire_ollama::chat_request(req, wire_model, &think);
    oai.repeat_last_n =
        wire_ollama::repeat_last_n(&req.options, loaded_window(state, &target, &model).await);
    apply_think_budget(state, &target, &think, &mut oai).await;
    let top_logprobs = req.top_logprobs;
    stream_ollama(
        req.stream,
        state.0.client.clone(),
        target,
        oai,
        activity,
        started,
        load_duration,
        move |delta| OllamaChatChunk {
            model: model.clone(),
            created_at: now_rfc3339(),
            message: OllamaMessage {
                role: "assistant".into(),
                content: delta.content,
                thinking: delta.thinking,
                tool_calls: delta.tool_calls,
                ..Default::default()
            },
            done: delta.done,
            done_reason: delta.done_reason,
            logprobs: wire_ollama::reply_logprobs(delta.logprobs, top_logprobs),
            metrics: delta.metrics,
        },
    )
    .await
}

/// Gives a `think` level the thinking budget `/v1/chat/completions` gives
/// `reasoning_effort` (see `openai::effort_budget_tokens`), sized from
/// `num_predict`. Unlike `apply_effort_budget`, nothing to leave alone:
/// Ollama has no budget fields, and a level always turns thinking on.
async fn apply_think_budget(
    state: &AppState,
    target: &Target,
    think: &Option<serde_json::Value>,
    oai: &mut OAIChatRequest,
) {
    let Some(think) = think.as_ref().filter(|t| t.is_string()) else {
        return;
    };
    let Some(message) = effort_budget_for(state, target).await else {
        return;
    };
    let facts = Facts {
        budget: Some(message),
        ..Facts::default()
    };
    let target = ReasoningTarget::local(&oai.model).with_max_tokens(oai.max_tokens.map(u64::from));
    let params = upstream_params(&Request::from_think(think), &target, &facts);
    oai.reasoning_budget_tokens = params.budget_tokens;
    oai.reasoning_budget_message = params.budget_message;
}

/// The per-request window `model` is loaded with here
/// ([`RunningModel::context_window`]); `None` off a local engine.
async fn loaded_window(state: &AppState, target: &Target, model: &str) -> Option<u32> {
    if !matches!(target, Target::Local(_)) {
        return None;
    }
    state
        .0
        .manager
        .lock()
        .await
        .running
        .get(model)
        .and_then(|m| m.context_window)
}

// -- Ollama /api/generate -----------------------------------------------------

pub(super) async fn handle_ollama_generate(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OllamaGenerateRequest>,
) -> Result<Response, AppError> {
    eprintln!(
        "[llmman] /api/generate model={:?} prompt_len={}",
        req.model,
        req.prompt.len()
    );
    check_think(&req.think)?;
    check_format(&req.format)?;
    check_options(&req.options)?;
    check_top_logprobs(req.top_logprobs)?;
    if req.prompt.is_empty() {
        inference::note_no_inference();
    }

    // Empty prompt + keep_alive:0 = unload request (ollama server/routes.go:354).
    // is_explicit_unload, not resolve_keep_alive: it still accepts every
    // zero form — the JSON number 0, but also "0"/"0s"/etc as a string —
    // without treating an absent field as one, which under
    // `LLMMAN_KEEP_ALIVE=0` turned a plain preload into an eviction.
    let is_unload = req.prompt.is_empty() && is_explicit_unload(&req.keep_alive);
    if is_unload {
        unload_everywhere(&state, crate::hybrid::local_half(&req.model), &headers).await?;
        return Ok(Json(OllamaGenerateChunk {
            model: req.model,
            created_at: now_rfc3339(),
            response: String::new(),
            thinking: None,
            done: true,
            done_reason: Some("unload".into()),
            logprobs: None,
            metrics: OllamaMetrics::default(),
        })
        .into_response());
    }

    // Ollama renders these itself; llmman leaves templating to the
    // backend and has nothing to render them with (see the fields' doc).
    if let Some(field) = wire_ollama::unsupported_generate_field(&req) {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!("llmman does not support the {field:?} field of /api/generate"),
        ));
    }

    let model_ref = req.model.clone();
    let started = Instant::now();
    let opts = LoadOptions {
        session: aggregation::session(&state, &headers, None, None::<()>),
        stays: req.prompt.is_empty(),
        ..opt_load_options(&req.options)
    };
    send_with_hybrid_fallback(
        &state,
        &model_ref,
        Some(&headers),
        opts,
        Reply::asked(req.options.as_ref(), &["num_predict"]),
        |model, target, guard| {
            ollama_generate_to(&state, &headers, &req, model, target, guard, started)
        },
    )
    .await
}

/// [`handle_ollama_generate`] against one resolved target; see
/// [`ollama_chat_to`] for `started`.
#[allow(clippy::too_many_arguments)]
async fn ollama_generate_to(
    state: &AppState,
    headers: &HeaderMap,
    req: &OllamaGenerateRequest,
    model: String,
    target: Target,
    guard: ActivityGuard,
    started: Instant,
) -> Result<Response, AppError> {
    // See ollama_chat_to.
    let load_duration = if target.is_remote() {
        Duration::ZERO
    } else {
        started.elapsed()
    };
    if matches!(target, Target::Peer(_)) {
        return forward_ollama(state, &target, "/api/generate", headers, req, &model, guard).await;
    }
    // Empty prompt = load-only request (mirrors ollama server/routes.go:429)
    // — including "preload with a custom keep_alive", so refresh it here
    // even though no generation is happening.
    if req.prompt.is_empty() {
        refresh_activity(guard, resolve_keep_alive(&req.keep_alive)).await;
        return Ok(Json(OllamaGenerateChunk {
            model: req.model.clone(),
            created_at: now_rfc3339(),
            response: String::new(),
            thinking: None,
            done: true,
            done_reason: Some("load".into()),
            logprobs: None,
            metrics: OllamaMetrics::default(),
        })
        .into_response());
    }

    let keep_alive = resolve_keep_alive(&req.keep_alive);
    let activity = begin_activity(guard, Some(keep_alive)).await;
    // See backend_wire_model's own doc comment.
    let wire_model = backend_wire_model(state, &target, &model).await;
    let think = resolve_think(&req.think, thinking_for(state, &target).await.as_ref());
    let mut oai = wire_ollama::generate_request(req, wire_model, &think);
    oai.repeat_last_n =
        wire_ollama::repeat_last_n(&req.options, loaded_window(state, &target, &model).await);
    apply_think_budget(state, &target, &think, &mut oai).await;
    let top_logprobs = req.top_logprobs;
    stream_ollama(
        req.stream,
        state.0.client.clone(),
        target,
        oai,
        activity,
        started,
        load_duration,
        move |delta| OllamaGenerateChunk {
            model: model.clone(),
            created_at: now_rfc3339(),
            response: delta.content,
            thinking: delta.thinking,
            done: delta.done,
            done_reason: delta.done_reason,
            logprobs: wire_ollama::reply_logprobs(delta.logprobs, top_logprobs),
            metrics: delta.metrics,
        },
    )
    .await
}

// -- Ollama /api/embed, /api/embeddings ---------------------------------------
//
// Both ride on the backend's `/v1/embeddings`, as /api/chat rides on
// /v1/chat/completions. llama-server is started with `--embeddings` for a
// pooling model (see `embedding_model_ctx`), so that route is live.

/// A string or an array of strings, as ollama accepts; an empty string or
/// `null` is the load-only request.
fn embed_inputs(input: &serde_json::Value) -> Result<Vec<String>, AppError> {
    let invalid = || AppError::status(StatusCode::BAD_REQUEST, "invalid input type");
    match input {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::String(s) if s.is_empty() => Ok(Vec::new()),
        serde_json::Value::String(s) => Ok(vec![s.clone()]),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|v| v.as_str().map(str::to_owned).ok_or_else(invalid))
            .collect(),
        _ => Err(invalid()),
    }
}

struct EmbeddingBackend {
    model: String,
    target: Target,
    guard: ActivityGuard,
    loaded: Duration,
    forward_options: bool,
}

impl EmbeddingBackend {
    async fn forward<T: Serialize>(
        self,
        state: &AppState,
        route: &str,
        headers: &HeaderMap,
        req: &T,
    ) -> Result<Response, AppError> {
        forward_ollama(
            state,
            &self.target,
            route,
            headers,
            req,
            &self.model,
            self.guard,
        )
        .await
    }
}

/// Selects the embedding backend and refuses engines that cannot embed.
async fn resolve_embedding_backend(
    state: &AppState,
    headers: &HeaderMap,
    model_ref: &str,
    options: &Option<serde_json::Value>,
    load_only: bool,
) -> Result<EmbeddingBackend, AppError> {
    let mlx_unsupported = |model: &str| {
        AppError::status(
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "{model} is served by mlx_lm.server, which llmman never starts with \
                 --embedding-model; use a GGUF or vllm-served model for embeddings"
            ),
        )
    };
    let task = if load_only {
        inference::note_no_inference();
        Task::Other
    } else {
        Task::Embed
    };
    // Before ensure_model, as proxy_openai_passthrough does, so a known
    // MLX model isn't loaded for a request that can't succeed.
    if !crate::providers::is_remote_ref(model_ref) {
        if let Some(canonical) = would_use_mlx(state, model_ref).await {
            return Err(mlx_unsupported(&canonical));
        }
    }
    let started = Instant::now();
    let opts = LoadOptions {
        stays: true,
        ..opt_load_options(options)
    };
    let (model, target, guard) =
        ensure_model_for(state, model_ref, Some(headers), opts, task).await?;
    let loaded = started.elapsed();
    if !target.is_remote() && would_use_mlx(state, &model).await.is_some() {
        return Err(mlx_unsupported(&model));
    }
    if let Some(refusal) = wire_refusal(&target, "/v1/embeddings") {
        return Err(AppError::status(StatusCode::NOT_IMPLEMENTED, refusal));
    }
    // The peer's OpenAI route has no per-request load options. Send
    // requests with either option to the peer's native Ollama handler.
    let forward_options =
        matches!(target, Target::Peer(_)) && (opts.ctx.is_some() || opts.threads.is_some());
    Ok(EmbeddingBackend {
        model,
        target,
        guard,
        loaded,
        forward_options,
    })
}

struct EmbedResult {
    embeddings: Vec<Vec<f32>>,
    tokens: Option<u64>,
    loaded: Duration,
    incomplete_usage: bool,
}

/// Returns vectors in input order and the prompt usage the engine reported.
async fn embed_via_backend(
    state: &AppState,
    backend: EmbeddingBackend,
    inputs: &[String],
    truncate: bool,
    keep_alive: &Option<serde_json::Value>,
) -> Result<EmbedResult, AppError> {
    let EmbeddingBackend {
        model,
        target,
        guard,
        loaded,
        ..
    } = backend;
    let keep_alive = resolve_keep_alive(keep_alive);
    if inputs.is_empty() {
        refresh_activity(guard, keep_alive).await;
        return Ok(EmbedResult {
            embeddings: Vec::new(),
            tokens: None,
            loaded,
            incomplete_usage: false,
        });
    }
    let _activity = begin_activity(guard, Some(keep_alive)).await;
    let wire_model = backend_wire_model(state, &target, &model).await;

    // One call per input (llama-server fails a whole batch if any member
    // overflows, and the retry needs to know which), a few at a time.
    use futures::TryStreamExt as _;
    let calls: Vec<_> = inputs
        .iter()
        .map(|text| embed_one(state, &target, &model, &wire_model, text, truncate))
        .collect();
    let results: Vec<_> = futures::stream::iter(calls)
        .buffered(EMBED_CONCURRENCY)
        .try_collect()
        .await?;
    let tokens = results.iter().filter_map(|(_, n)| *n).reduce(|a, b| a + b);
    let incomplete_usage = results.iter().any(|(_, tokens)| tokens.is_none());
    if incomplete_usage {
        inference::note_uncounted();
    }
    let embeddings = results
        .into_iter()
        .map(|(mut v, _)| {
            // Ollama normalises every result regardless of backend.
            normalize_in_place(&mut v)?;
            Ok(v)
        })
        .collect::<Result<_, AppError>>()?;
    Ok(EmbedResult {
        embeddings,
        tokens,
        loaded,
        incomplete_usage,
    })
}

/// Whether llama-server's error says an embeddings input is past its batch.
pub(super) fn is_embedding_overflow(error: &str) -> bool {
    error.contains("too large")
}

pub(super) fn not_embedding_model(model: &str) -> String {
    format!("{model} is not an embedding model; use one such as embeddinggemma or nomic-embed-text")
}

/// How many of one `/api/embed` request's inputs are in flight at once.
const EMBED_CONCURRENCY: usize = 8;

/// One `/v1/embeddings` round trip with ollama's truncation on top:
/// llama-server refuses an input longer than its batch (sized to the
/// context) rather than cutting it, so on that failure the text is cut
/// to the context via `/tokenize` + `/detokenize` and sent once more.
/// Only on failure, unlike ollama, so a normal input pays no extra trips.
async fn embed_one(
    state: &AppState,
    target: &Target,
    model: &str,
    wire_model: &str,
    text: &str,
    truncate: bool,
) -> Result<(Vec<f32>, Option<u64>), AppError> {
    let result = post_embeddings(&state.0.client, target, wire_model, text).await;
    // A 501 means the model cannot embed even a shorter input.
    let result = match (target, result) {
        (Target::Local(port), Err((status, body)))
            if truncate && status.is_server_error() && status != StatusCode::NOT_IMPLEMENTED =>
        {
            let limit = query_context_length(&state.0.client, *port)
                .await
                .ok_or_else(|| anyhow!("{} {status}: {body}", target.describe()))?;
            // Room for the model's own BOS/EOS (ollama's `adjustTokenLimit`).
            let limit = usize::try_from(limit)
                .unwrap_or(usize::MAX)
                .saturating_sub(2);
            let truncated = truncate_to_tokens(&state.0.client, *port, text, limit).await?;
            if truncated.len() >= text.len() {
                return Err(AppError(
                    anyhow!("{} {status}: {body}", target.describe()),
                    StatusCode::INTERNAL_SERVER_ERROR,
                ));
            }
            post_embeddings(&state.0.client, target, wire_model, &truncated).await
        }
        (_, other) => other,
    };
    match result {
        Ok(ok) => Ok(ok),
        Err((StatusCode::NOT_IMPLEMENTED, _)) if matches!(target, Target::Local(_)) => Err(
            AppError::status(StatusCode::BAD_REQUEST, not_embedding_model(model)),
        ),
        // Ollama's 400 for `truncate: false`; llama-server reports the
        // overflow as a 500.
        Err((status, body))
            if !truncate
                && !target.is_remote()
                && status.is_server_error()
                && is_embedding_overflow(&body) =>
        {
            Err(AppError(
                anyhow!("the input length exceeds the context length: {body}"),
                StatusCode::BAD_REQUEST,
            ))
        }
        Err((status, body)) => Err(AppError(
            anyhow!("{} {status}: {body}", target.describe()),
            remote_status(target, status),
        )),
    }
}

/// `POST /v1/embeddings` for one input; the error carries the upstream
/// status and body so `embed_one` can recognise an overflow.
async fn post_embeddings(
    client: &Client,
    target: &Target,
    wire_model: &str,
    text: &str,
) -> Result<(Vec<f32>, Option<u64>), (StatusCode, String)> {
    let resp = target
        .send(
            target.authorize(
                client
                    .post(target.url("/v1/embeddings"))
                    .timeout(EMBEDDINGS_TIMEOUT)
                    .json(&serde_json::json!({ "model": wire_model, "input": text })),
            ),
        )
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                format!("send to {}: {e}", target.describe()),
            )
        })?;
    let status = resp.status();
    let body = resp.bytes().await.unwrap_or_default();
    if !status.is_success() {
        return Err((status, String::from_utf8_lossy(&body).into_owned()));
    }
    let mut parsed: OAIEmbeddingsResponse = serde_json::from_slice(&body).map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            format!(
                "{} returned an unexpected embeddings body: {e}",
                target.describe()
            ),
        )
    })?;
    parsed.data.sort_by_key(|d| d.index);
    let vector = parsed
        .data
        .into_iter()
        .next()
        .map(|d| d.embedding)
        .ok_or_else(|| {
            (
                StatusCode::BAD_GATEWAY,
                format!("{} returned no embedding", target.describe()),
            )
        })?;
    Ok((vector, parsed.usage.prompt_tokens))
}

/// Bounds the two token-conversion calls in `truncate_to_tokens`: both
/// are cheap and local, so a stall is a wedged backend.
const TOKENIZE_TIMEOUT: Duration = Duration::from_secs(30);

/// Bounds one `/v1/embeddings` call; generous, since a context-length
/// input on CPU is legitimately slow.
const EMBEDDINGS_TIMEOUT: Duration = Duration::from_secs(600);

/// `text` cut to its first `limit` tokens via the backend's own
/// `/tokenize` and `/detokenize`, so the cut lands on model boundaries.
async fn truncate_to_tokens(
    client: &Client,
    port: u16,
    text: &str,
    limit: usize,
) -> anyhow::Result<String> {
    #[derive(Deserialize)]
    struct Tokens {
        tokens: Vec<i64>,
    }
    #[derive(Deserialize)]
    struct Content {
        content: String,
    }
    let base = format!("http://127.0.0.1:{port}");
    let Tokens { mut tokens } = client
        .post(format!("{base}/tokenize"))
        .timeout(TOKENIZE_TIMEOUT)
        .json(&serde_json::json!({ "content": text }))
        .send()
        .await
        .context("tokenize for truncation")?
        .error_for_status()?
        .json()
        .await?;
    if limit == 0 {
        anyhow::bail!("input after truncation exceeds maximum context length");
    }
    if tokens.len() <= limit {
        return Ok(text.to_string());
    }
    tokens.truncate(limit);
    let Content { content } = client
        .post(format!("{base}/detokenize"))
        .timeout(TOKENIZE_TIMEOUT)
        .json(&serde_json::json!({ "tokens": tokens }))
        .send()
        .await
        .context("detokenize for truncation")?
        .error_for_status()?
        .json()
        .await?;
    Ok(content)
}

/// Unit-length in place (a prefix of a unit vector isn't one); a zero
/// vector is left alone, a non-finite one is an error, as on ollama.
fn normalize_in_place(v: &mut [f32]) -> Result<(), AppError> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(AppError::status(
            StatusCode::BAD_GATEWAY,
            "embedding contains NaN or Inf values",
        ));
    }
    // f64: the sum can't overflow, and any nonzero f32 vector has a
    // positive norm.
    let norm = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    Ok(())
}

/// Cuts `v` to `dims` values and re-normalises it, as `dimensions` asks
/// of `/api/embed` and `/v1/embeddings`. A `dims` past its length is a no-op.
pub(super) fn truncate_embedding(v: &mut Vec<f32>, dims: usize) -> Result<(), AppError> {
    if dims < v.len() {
        v.truncate(dims);
        normalize_in_place(v)?;
    }
    Ok(())
}

/// An embedding batch can have a token count even when some inputs lack usage.
const PEER_EMBED_USAGE_INCOMPLETE: &str = "x-llmman-embed-usage-incomplete";

/// Mirrors `ollama.EmbedHandler`; durations are nanoseconds, as there.
pub(super) async fn handle_embed(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OllamaEmbedRequest>,
) -> Result<Response, AppError> {
    let started = Instant::now();
    let inputs = embed_inputs(&req.input)?;
    eprintln!(
        "[llmman] /api/embed model={:?} inputs={}",
        req.model,
        inputs.len()
    );
    let backend = resolve_embedding_backend(
        &state,
        &headers,
        &req.model,
        &req.options,
        inputs.is_empty(),
    )
    .await?;
    if backend.forward_options {
        let mut response = backend
            .forward(&state, "/api/embed", &headers, &req)
            .await?;
        let incomplete_usage = response
            .headers_mut()
            .remove(PEER_EMBED_USAGE_INCOMPLETE)
            .is_some();
        if incomplete_usage && response.status().is_success() {
            inference::note_uncounted();
        }
        return Ok(response);
    }
    let EmbedResult {
        mut embeddings,
        tokens,
        loaded,
        incomplete_usage,
    } = embed_via_backend(
        &state,
        backend,
        &inputs,
        req.truncate != Some(false),
        &req.keep_alive,
    )
    .await?;
    if let Some(dims) = req.dimensions.filter(|d| *d > 0) {
        for v in &mut embeddings {
            truncate_embedding(v, dims)?;
        }
    }
    let mut response = Json(OllamaEmbedResponse {
        model: req.model,
        embeddings,
        total_duration: started.elapsed().as_nanos() as u64,
        load_duration: loaded.as_nanos() as u64,
        prompt_eval_count: tokens.unwrap_or_default(),
    })
    .into_response();
    if incomplete_usage && headers.contains_key(aggregation::HOP) {
        response
            .headers_mut()
            .insert(PEER_EMBED_USAGE_INCOMPLETE, HeaderValue::from_static("1"));
    }
    Ok(response)
}

/// Carries prompt usage between peers alongside the legacy JSON reply.
const PEER_PROMPT_TOKENS: &str = "x-llmman-prompt-tokens";

/// Mirrors `ollama.EmbeddingsHandler`: one prompt, one `float64` vector.
pub(super) async fn handle_embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OllamaEmbeddingsRequest>,
) -> Result<Response, AppError> {
    eprintln!(
        "[llmman] /api/embeddings model={:?} prompt_len={}",
        req.model,
        req.prompt.len()
    );
    let backend = resolve_embedding_backend(
        &state,
        &headers,
        &req.model,
        &req.options,
        req.prompt.is_empty(),
    )
    .await?;
    if backend.forward_options {
        let mut response = backend
            .forward(&state, "/api/embeddings", &headers, &req)
            .await?;
        let tokens = response.headers_mut().remove(PEER_PROMPT_TOKENS);
        if let Some(tokens) = tokens
            .filter(|_| response.status().is_success())
            .and_then(|value| value.to_str().ok()?.parse().ok())
        {
            inference::note_prompt(tokens);
        }
        return Ok(response);
    }
    let inputs = if req.prompt.is_empty() {
        &[]
    } else {
        std::slice::from_ref(&req.prompt)
    };
    let EmbedResult {
        embeddings, tokens, ..
    } = embed_via_backend(&state, backend, inputs, true, &req.keep_alive).await?;
    inference::note_prompt(tokens.unwrap_or_default());
    let embedding = embeddings
        .into_iter()
        .next()
        .unwrap_or_default()
        .into_iter()
        .map(f64::from)
        .collect();
    let mut response = Json(OllamaEmbeddingsResponse { embedding }).into_response();
    if let Some(tokens) = tokens.filter(|_| headers.contains_key(aggregation::HOP)) {
        response
            .headers_mut()
            .insert(PEER_PROMPT_TOKENS, HeaderValue::from(tokens));
    }
    Ok(response)
}

// -- Ollama options blob -----------------------------------------------------

/// `num_thread` from the Ollama options blob: the per-request
/// `--threads <n>` for a fresh local llama-server load (see
/// `ensure_model`'s `request_threads` parameter for the full precedence
/// chain and the reuse/container caveats). Fractions are truncated toward
/// zero. Zero, negative, or above-u32 numbers are dropped, falling back
/// down that chain, the same way `parse_num_parallel` rejects zero for
/// `--parallel`.
fn opt_num_thread(opts: &Option<serde_json::Value>) -> Option<u32> {
    opt_positive_u32(opts, "num_thread")
}

/// `num_ctx` from the options blob (see [`LoadOptions::ctx`]), dropped like
/// `num_thread` when not a positive integer.
fn opt_num_ctx(opts: &Option<serde_json::Value>) -> Option<u32> {
    opt_positive_u32(opts, "num_ctx")
}

fn opt_load_options(opts: &Option<serde_json::Value>) -> LoadOptions {
    LoadOptions {
        threads: opt_num_thread(opts),
        ctx: opt_num_ctx(opts),
        ..LoadOptions::default()
    }
}

/// A positive integer option. Not built on [`opt_u32`], whose `as u32`
/// would turn 2^32+1 into 1.
fn opt_positive_u32(opts: &Option<serde_json::Value>, key: &str) -> Option<u32> {
    let n = wire_ollama::opt_u64(opts, key)?;
    u32::try_from(n).ok().filter(|&n| n != 0)
}

#[cfg(test)]
mod tests {
    use super::super::refresh::PullResult;
    use super::super::test_support::{remote_target, running_model_fixture, test_state};
    use super::*;

    fn facts_with(capabilities: &[&str]) -> ModelFacts {
        ModelFacts {
            capabilities: capabilities.iter().map(|c| c.to_string()).collect(),
            ..ModelFacts::default()
        }
    }

    fn speaking(projector: crate::gguf::ProjectorCaps, has_chat_template: bool) -> ModelFacts {
        ModelFacts {
            projector: Some(projector),
            has_chat_template,
            ..facts_with(&["completion"])
        }
    }

    /// What llama-server's router reports before a load, from the projector's
    /// header and the chat template.
    #[test]
    fn modalities_follow_the_projector_and_the_chat_template() {
        use crate::gguf::ProjectorCaps;
        let omni = ModelFacts {
            capabilities: vec!["completion".into(), "vision".into()],
            ..speaking(
                ProjectorCaps {
                    vision: true,
                    audio: true,
                    gen_audio: true,
                },
                true,
            )
        };
        assert_eq!(omni.input_modalities().unwrap(), ["text", "image", "audio"]);
        assert_eq!(omni.output_modalities(), ["text", "audio"]);

        let tts = speaking(
            ProjectorCaps {
                gen_audio: true,
                ..ProjectorCaps::default()
            },
            false,
        );
        assert_eq!(tts.input_modalities().unwrap(), ["text"]);
        assert_eq!(tts.output_modalities(), ["audio"]);

        // A text model, with or without a projector, only writes text.
        assert_eq!(facts_with(&["completion"]).output_modalities(), ["text"]);
        assert_eq!(
            speaking(ProjectorCaps::default(), true).output_modalities(),
            ["text"]
        );
        // No text in, none out: an embedding model lists neither.
        assert!(facts_with(&["embedding"]).input_modalities().is_none());
    }

    /// ds4-server picks its own window, so a GGUF sent there has none; an
    /// embedding model always stays on llama-server.
    #[test]
    fn a_gguf_sent_to_ds4_has_no_starting_context_window() {
        let state = test_state();
        let ds4 = |capability: &str| ModelFacts {
            context_length: Some(4096),
            architecture: Some("deepseek41".to_string()),
            ..facts_with(&[capability])
        };
        let text = ds4(crate::modelpack::CAPABILITY_COMPLETION);
        assert_eq!(
            text.starting_context_window(&state, GgufEngine::Ds4, "", 0),
            None
        );
        assert_eq!(
            text.starting_context_window(&state, GgufEngine::LlamaServer, "", 0),
            Some(4096)
        );
        let embedding = ds4(crate::modelpack::CAPABILITY_EMBEDDING);
        assert_eq!(
            embedding.starting_context_window(&state, GgufEngine::Ds4, "", 0),
            Some(4096)
        );
    }

    /// 3.2B parameters in 2 GB, 131072 tokens of 112 KiB: 14 GiB of cache.
    #[test]
    fn a_context_surely_fits_only_with_its_whole_cache_in_gpu_memory() {
        const GIB: u64 = 1 << 30;
        let fits = |window, gib| surely_fits(2 * GIB, window, 112 << 10, gib * GIB);
        assert!(!fits(131_072, 8));
        assert!(!fits(131_072, 16));
        assert!(fits(131_072, 32));
        assert!(fits(16_384, 8));
        assert!(!fits(32_768, 8));
        assert!(surely_fits(2 * GIB, 131_072, 112 << 10, 0), "unknown");
        assert!(!surely_fits(u64::MAX, u32::MAX, u64::MAX, GIB));
    }

    #[test]
    fn input_modalities_follow_the_vision_capability_of_a_text_model() {
        let modalities = |caps: &[&str]| facts_with(caps).input_modalities();
        assert_eq!(modalities(&["completion"]), Some(vec!["text"]));
        assert_eq!(
            modalities(&["completion", "vision"]),
            Some(vec!["text", "image"])
        );
        for not_text in [&["embedding"][..], &["decision"], &["image"], &[]] {
            assert_eq!(modalities(not_text), None, "{not_text:?}");
        }
    }

    #[test]
    fn header_details_list_the_family_only_when_there_is_one() {
        let details = |family: &str| {
            HeaderDetails {
                family: family.into(),
                parameter_size: "361.8M".into(),
                quantization_level: "Q4_K_M".into(),
            }
            .details("gguf".into())
        };
        let llama = details("llama");
        assert_eq!(
            (llama.family.as_str(), llama.families.as_slice()),
            ("llama", ["llama".to_string()].as_slice())
        );
        assert_eq!(llama.parameter_size, "361.8M");
        assert_eq!(llama.format, "gguf");
        let none = details("");
        assert_eq!((none.family.as_str(), none.families.len()), ("", 0));
    }

    /// The heartbeat must not come back once the bar is running: the
    /// shim drops its entry when the transfer ends, while the task still
    /// has its signature check to do, and a heartbeat there printed a
    /// stray line under the finished bar.
    #[test]
    fn progress_line_stops_heartbeating_once_byte_counts_have_been_seen() {
        let mut saw_bytes = false;
        // Nothing known yet: the heartbeat is all there is to send.
        assert_eq!(
            progress_line("pull", "m", (String::new(), 0, 0), &mut saw_bytes),
            Some(serde_json::json!({"status": "pulling m"}))
        );
        assert!(!saw_bytes);
        // Real counts latch the flag and drive the bar.
        assert_eq!(
            progress_line("pull", "m", ("pulling".into(), 100, 40), &mut saw_bytes),
            Some(serde_json::json!({"status": "pulling", "total": 100, "completed": 40}))
        );
        assert!(saw_bytes);
        // Entry dropped, task still finishing: say nothing.
        assert_eq!(
            progress_line("pull", "m", (String::new(), 0, 0), &mut saw_bytes),
            None
        );
    }

    /// A status-only snapshot still reports; a blank status names the
    /// model, and `completed` never exceeds `total`.
    #[test]
    fn progress_line_reports_status_only_snapshots_and_clamps_completed() {
        let mut saw_bytes = false;
        assert_eq!(
            progress_line("pull", "m", ("verifying".into(), 0, 0), &mut saw_bytes),
            Some(serde_json::json!({"status": "verifying"}))
        );
        assert!(!saw_bytes);
        assert_eq!(
            progress_line("push", "m", (String::new(), 100, 999), &mut saw_bytes),
            Some(serde_json::json!({"status": "pushing m", "total": 100, "completed": 100}))
        );
    }

    /// The outcome of a pull of a model that was not stored.
    fn pulled(notices: Vec<String>) -> PullOutcome {
        PullOutcome {
            result: PullResult::Pulled,
            notices,
            replaced: None,
        }
    }

    #[tokio::test]
    async fn a_pull_that_is_not_streamed_keeps_its_verification_notices() {
        for (notices, expected) in [
            (vec![], serde_json::json!({"status": "success"})),
            (
                vec!["unsigned".to_string()],
                serde_json::json!({"status": "success", "notices": ["unsigned"]}),
            ),
        ] {
            let task = tokio::spawn(async move { anyhow::Ok(pulled(notices)) });
            let reply = transfer_outcome("m", "pull", task, AppError::from).await;
            let body = reply
                .unwrap_or_else(IntoResponse::into_response)
                .into_body();
            let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body, expected);
        }
    }

    /// /api/push validates the client ref before resolving it: an invalid
    /// ref returns a 400, matching /api/pull's early rejection.
    #[tokio::test]
    async fn handle_push_rejects_an_invalid_ref_with_400() {
        let state = test_state();
        let req = OllamaPushRequest {
            model: "hf.co/../x".to_string(),
            name: String::new(),
            stream: None,
        };
        let resp = handle_push(State(state), Json(req)).await.into_response();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// /api/push has no "fetch it first" fallback: a valid ref that isn't
    /// already in the local store returns a 404 through AppError, not a
    /// hand-built body.
    #[tokio::test]
    async fn handle_push_returns_404_for_a_model_not_in_the_store() {
        let state = test_state();
        let req = OllamaPushRequest {
            model: "hf.co/does-not-exist/nowhere".to_string(),
            name: String::new(),
            stream: None,
        };
        let resp = handle_push(State(state), Json(req)).await.into_response();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    /// A pull's notices go out the same stream, so one helper serves
    /// both verbs.
    #[test]
    fn pull_notices_go_out_as_notice_lines() {
        let mut outcome = pulled(vec!["warning: unsigned".to_string()]);
        let notice = serde_json::json!({"notice": "warning: unsigned"});
        assert_eq!(
            pulled(outcome.notices.clone()).into_lines(),
            vec![notice.clone()]
        );
        // Then what became of a stored model.
        outcome.result = PullResult::Kept;
        let kept = serde_json::json!({"status": "kept the stored copy", "result": "kept"});
        assert_eq!(outcome.into_lines(), [notice, kept]);
    }

    #[test]
    fn queued_notices_precede_the_progress_line_of_a_poll() {
        let progress = serde_json::json!({"status": "pulling", "total": 10, "completed": 0});
        assert_eq!(
            poll_output(vec!["rate limited".into()], Some(progress.clone())),
            format!("{{\"notice\":\"rate limited\"}}\n{progress}\n")
        );
        assert_eq!(
            poll_output(Vec::new(), Some(progress.clone())),
            format!("{progress}\n")
        );
        assert_eq!(poll_output(Vec::new(), None), "");
        assert_eq!(
            poll_output(vec!["rate limited".into()], None),
            "{\"notice\":\"rate limited\"}\n"
        );
    }

    /// The pull's guard has dropped its progress entry before the stream sees the result.
    #[tokio::test]
    async fn notices_of_a_finished_pull_precede_its_terminal_line() {
        for (fails, terminal) in [(false, "status"), (true, "error")] {
            let key = format!("test::stream_notices_fails_{fails}");
            crate::hf::progress::reset(&key, "pulling");
            let task = tokio::spawn({
                let key = key.clone();
                async move {
                    crate::hf::progress::notify(&key, "rate limited".into());
                    crate::hf::progress::done(&key);
                    match fails {
                        true => Err(anyhow::anyhow!("boom")),
                        false => Ok(pulled(Vec::new())),
                    }
                }
            });
            let resp = stream_ffi_progress(key.clone(), "pull", "pulling", task);
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let lines: Vec<serde_json::Value> = String::from_utf8(body.to_vec())
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            assert_eq!(lines.len(), 3, "{lines:?}");
            assert_eq!(lines[1]["notice"], "rate limited");
            assert!(lines[2].get(terminal).is_some(), "{lines:?}");
            assert!(crate::hf::progress::take_notices(&key).is_empty());
        }
    }

    /// The Go shim's notices reach the client: a registry that breaks off a
    /// layer is retried, and the pull says so.
    #[cfg(feature = "docker")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_registry_pull_that_retries_tells_the_client() {
        use sha2::{Digest as _, Sha256};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let digest = |data: &[u8]| format!("sha256:{:x}", Sha256::digest(data));
        let blob = |data: &[u8]| serde_json::json!({"mediaType": "application/octet-stream", "digest": digest(data), "size": data.len()});
        let layer = b"the layer".as_slice();
        let layer_path = format!("/v2/org/m/blobs/{}", digest(layer));
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": blob(b"{}"),
            "layers": [blob(layer)],
        })
        .to_string();
        let gets = std::sync::Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
            let path = req.uri().path();
            let (kind, body) = if path.contains("/manifests/") {
                let kind = "application/vnd.oci.image.manifest.v1+json";
                (kind, Body::from(manifest.clone()))
            } else if path != layer_path {
                ("application/octet-stream", Body::from("{}"))
            // containerd itself asks again three times.
            } else if gets.fetch_add(1, Ordering::SeqCst) < 4 {
                let cut = futures::stream::iter([Ok("the "), Err(std::io::Error::other("cut"))])
                    .then(|chunk| async {
                        // So that the first bytes go out before the cut.
                        sleep(Duration::from_millis(20)).await;
                        chunk
                    });
                ("application/octet-stream", Body::from_stream(cut))
            } else {
                ("application/octet-stream", Body::from(layer))
            };
            async move { ([("content-type", kind)], body) }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let model = format!("{}/org/m:v1", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });

        let dir = tempfile::tempdir().unwrap();
        let (reference, layout) = (model.clone(), dir.path().to_str().unwrap().to_string());
        let task = tokio::task::spawn_blocking(move || {
            crate::ffi::pull(&reference, &layout).map(|()| pulled(Vec::new()))
        });
        let resp = stream_ffi_progress(model, "pull", "pulling manifest", task);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let out = String::from_utf8(body.to_vec()).unwrap();
        assert_eq!(out.matches("\"notice\"").count(), 1, "{out}");
        assert!(out.contains("(attempt 2 of 8)"), "{out}");
        assert!(out.ends_with("{\"status\":\"success\"}\n"), "{out}");
    }

    /// A push reports the digest it landed on, which is what
    /// `cmd::push --sign-key` signs — the daemon deliberately does not
    /// sign, so losing this line would silently disable signing.
    #[test]
    fn a_push_outcome_reports_its_digest_on_the_stream() {
        let lines = PushOutcome {
            digest: "sha256:abc".into(),
        }
        .into_lines();
        assert_eq!(lines, vec![serde_json::json!({"digest": "sha256:abc"})]);
    }

    /// An Ollama client's push body has no signing fields at all, and
    /// deserializing one must not require them.
    #[test]
    fn an_ollama_push_body_still_deserializes() {
        let req: OllamaPushRequest =
            serde_json::from_str(r#"{"model":"docker.io/org/model:v1"}"#).unwrap();
        assert_eq!(req.model, "docker.io/org/model:v1");
        // The deprecated `name` spelling real Ollama still accepts.
        let req: OllamaPushRequest = serde_json::from_str(r#"{"name":"x"}"#).unwrap();
        assert_eq!(req.name, "x");
    }

    /// Regression test for `OllamaPullRequest`'s `name` field: a body
    /// carrying only `{"name": "..."}` used to fail Axum's `Json`
    /// extraction outright — `model` was a required, non-default field —
    /// before this handler's own name-falls-back-to-model logic ever ran.
    #[test]
    fn ollama_pull_request_accepts_a_name_only_body() {
        let req: OllamaPullRequest =
            serde_json::from_value(serde_json::json!({"name": "docker.io/ai/gemma4:E2B"}))
                .expect("a name-only body must still deserialize");
        assert_eq!(req.model, "");
        assert_eq!(req.name, "docker.io/ai/gemma4:E2B");
    }

    #[test]
    fn ollama_pull_request_takes_an_optional_redacted_hf_token() {
        let req: OllamaPullRequest =
            serde_json::from_str(r#"{"model":"hf.co/o/r","hf_token":"hf_secret"}"#).unwrap();
        assert_eq!(req.hf_token.as_ref().unwrap().as_str(), "hf_secret");
        let shown = format!("{req:?}");
        assert!(
            !shown.contains("hf_secret") && shown.contains("<redacted>"),
            "{shown}"
        );
        let req: OllamaPullRequest = serde_json::from_str(r#"{"model":"hf.co/o/r"}"#).unwrap();
        assert!(req.hf_token.is_none());
    }

    #[test]
    fn ollama_pull_request_accepts_a_model_only_body() {
        let req: OllamaPullRequest =
            serde_json::from_value(serde_json::json!({"model": "docker.io/ai/gemma4:E2B"}))
                .expect("a model-only body must still deserialize");
        assert_eq!(req.model, "docker.io/ai/gemma4:E2B");
        assert_eq!(req.name, "");
    }

    #[test]
    fn ollama_push_request_accepts_a_name_only_body() {
        let req: OllamaPushRequest =
            serde_json::from_value(serde_json::json!({"name": "docker.io/ai/gemma4:E2B"}))
                .expect("a name-only body must still deserialize");
        assert_eq!(req.model, "");
        assert_eq!(req.name, "docker.io/ai/gemma4:E2B");
    }

    /// Pins the wire shape against ollama 0.32.6, which answers both
    /// message-less forms with exactly this body. The `message` object must
    /// carry `role` and `content` and nothing else — `thinking`, `images`,
    /// `tool_calls` and `tool_name` are all `skip_serializing_if`, and a
    /// client comparing against ollama's reply would see any extra key.
    #[test]
    fn empty_chat_chunk_matches_ollamas_message_less_reply() {
        let value = serde_json::to_value(empty_chat_chunk("m:latest".into(), "load")).unwrap();

        assert_eq!(value["model"], "m:latest");
        assert_eq!(value["done"], true);
        assert_eq!(value["done_reason"], "load");
        assert_eq!(value["message"]["role"], "assistant");
        assert_eq!(value["message"]["content"], "");
        assert_eq!(
            value["message"].as_object().unwrap().len(),
            2,
            "ollama's message-less reply carries only role and content"
        );
        assert!(value.get("created_at").is_some());
    }

    /// `/api/embed` takes a string or an array of strings, and nothing
    /// else; an empty string and `null` both mean "no inputs".
    #[test]
    fn embed_inputs_accepts_a_string_or_string_array_only() {
        assert_eq!(embed_inputs(&serde_json::json!("hi")).unwrap(), vec!["hi"]);
        assert_eq!(
            embed_inputs(&serde_json::json!(["a", "b"])).unwrap(),
            vec!["a", "b"]
        );
        assert!(embed_inputs(&serde_json::Value::Null).unwrap().is_empty());
        assert!(embed_inputs(&serde_json::json!("")).unwrap().is_empty());
        for bad in [
            serde_json::json!(1),
            serde_json::json!(["a", 1]),
            serde_json::json!({}),
        ] {
            let err = embed_inputs(&bad).unwrap_err();
            assert_eq!(err.1, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn normalize_in_place_yields_a_unit_vector_and_rejects_non_finite() {
        let mut v = vec![3.0f32, 4.0];
        normalize_in_place(&mut v).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut zero = vec![0.0f32, 0.0];
        normalize_in_place(&mut zero).unwrap();
        assert_eq!(zero, vec![0.0, 0.0]);
        assert!(normalize_in_place(&mut [1.0, f32::NAN]).is_err());
        assert!(normalize_in_place(&mut [f32::INFINITY]).is_err());
        let mut huge = vec![f32::MAX, f32::MAX];
        normalize_in_place(&mut huge).unwrap();
        assert!((huge[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        let mut tiny = vec![1e-20f32, 0.0];
        normalize_in_place(&mut tiny).unwrap();
        assert_eq!(tiny, vec![1.0, 0.0]);
    }

    #[test]
    fn opt_num_thread_accepts_a_positive_integer() {
        assert_eq!(
            opt_num_thread(&Some(serde_json::json!({"num_thread": 4}))),
            Some(4)
        );
        assert_eq!(
            opt_num_thread(&Some(serde_json::json!({"num_thread": 1}))),
            Some(1)
        );
    }

    #[test]
    fn opt_num_thread_rejects_zero_negative_and_non_numeric_values() {
        // (num_thread value in the options blob, why it must be dropped)
        let cases = [
            (
                serde_json::json!(0),
                "zero: llama-server rejects --threads 0",
            ),
            (serde_json::json!(-1), "negative"),
            (
                serde_json::json!(0.5),
                "fractional below one, truncated to zero",
            ),
            (serde_json::json!(-1.9), "negative fractional"),
            (serde_json::json!(4_294_967_296.5), "above u32 fractional"),
            (serde_json::json!("4"), "string, not a JSON number"),
            (
                serde_json::json!(u64::from(u32::MAX) + 1),
                "above u32: must not truncate to --threads 0",
            ),
        ];
        for (value, why) in cases {
            let opts = Some(serde_json::json!({ "num_thread": value }));
            assert_eq!(opt_num_thread(&opts), None, "{why}");
        }
        // Missing key, and no options blob at all.
        assert_eq!(opt_num_thread(&Some(serde_json::json!({}))), None);
        assert_eq!(opt_num_thread(&None), None);
    }

    #[test]
    fn opt_load_options_truncate_fractional_integers() {
        let load = opt_load_options(&Some(
            serde_json::json!({"num_thread": 10.5, "num_ctx": 4096.9}),
        ));
        assert_eq!(load.threads, Some(10));
        assert_eq!(load.ctx, Some(4096));
        let negative = opt_load_options(&Some(
            serde_json::json!({"num_thread": -1.9, "num_ctx": -1.9}),
        ));
        assert_eq!(negative, LoadOptions::default());
    }

    /// `num_ctx` and `num_thread` are read apart; the parser they share is
    /// covered by the `opt_num_thread` tests.
    #[test]
    fn opt_load_options_reads_threads_and_context_apart() {
        let load = |options: serde_json::Value| opt_load_options(&Some(options));
        let both = serde_json::json!({"num_thread": 4, "num_ctx": 8192, "temperature": 0.5});
        let expect = |threads, ctx| LoadOptions {
            threads,
            ctx,
            ..LoadOptions::default()
        };
        assert_eq!(load(both), expect(Some(4), Some(8192)));
        assert_eq!(
            load(serde_json::json!({"num_ctx": 8192})),
            expect(None, Some(8192))
        );
        assert_eq!(
            load(serde_json::json!({"num_ctx": 0})),
            LoadOptions::default()
        );
        assert_eq!(opt_load_options(&None), LoadOptions::default());
    }

    /// vLLM and MLX expose no `/props`, so there is no live `n_ctx` to
    /// report: `/api/ps` falls back to the window this daemon gave the
    /// load.
    #[tokio::test]
    async fn ps_reports_the_configured_window_when_the_backend_exposes_none() {
        let state = test_state();
        let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
        // Port 0 answers nothing, standing in for a backend with no /props.
        loaded.port = 0;
        loaded.context_window = Some(32_768);
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert("m:latest".into(), loaded);

        let resp = handle_ps(State(state.clone()), HeaderMap::new())
            .await
            .into_response();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let ps: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(ps["models"][0]["context_length"], 32_768);
    }

    /// The window `repeat_last_n` is fitted to: a local runner's own, and
    /// none for a model that is not loaded or for a provider.
    #[tokio::test]
    async fn loaded_window_is_the_local_runners_window() {
        let state = test_state();
        let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
        loaded.context_window = Some(8192);
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert("m:latest".into(), loaded);
        let local = Target::Local(0);
        assert_eq!(loaded_window(&state, &local, "m:latest").await, Some(8192));
        assert_eq!(loaded_window(&state, &local, "other:latest").await, None);
        let remote = remote_target("http://127.0.0.1:9/v1");
        assert_eq!(loaded_window(&state, &remote, "m:latest").await, None);
    }

    /// A loaded model whose tag now points at other content is dropped,
    /// whichever way the tag is spelled; one serving the same content stays.
    #[tokio::test]
    async fn evict_if_retagged_drops_only_a_runner_serving_stale_content() {
        let state = test_state();
        let key = "hf.co/o/m:latest";
        let mut fixture = running_model_fixture(None, Duration::ZERO, 0);
        fixture.digest = "sha256:old".into();
        state
            .0
            .manager
            .lock()
            .await
            .running
            .insert(key.into(), fixture);
        evict_if_retagged(&state, key, "sha256:old").await;
        assert!(state.0.manager.lock().await.running.contains_key(key));
        evict_if_retagged(&state, "hf.co/o/m", "sha256:new").await;
        assert!(!state.0.manager.lock().await.running.contains_key(key));
    }

    /// `files` keys name a file inside the build directory; anything else
    /// is refused before a link is made.
    #[test]
    fn staged_file_refuses_a_name_that_is_not_a_bare_file_name() {
        let state = test_state();
        let digest = format!("sha256:{}", "a".repeat(64));
        for name in ["../escape.gguf", "sub/dir.gguf", ".", ""] {
            let err = staged_file(&state, name, &digest).unwrap_err();
            assert_eq!(err.1, StatusCode::BAD_REQUEST, "{name:?}");
        }
    }

    /// A malformed digest is a 400, which also keeps a crafted path
    /// segment out of the filesystem.
    #[test]
    fn staged_blob_path_requires_a_well_formed_sha256_digest() {
        let state = test_state();
        let ok = staged_blob_path(&state, &format!("sha256:{}", "a".repeat(64))).unwrap();
        assert_eq!(ok, state.0.cache_path.join("blobs").join("a".repeat(64)));
        for bad in [
            "sha256:abc",
            "md5:0000",
            &format!("sha256:{}", "g".repeat(64)),
            "../x",
        ] {
            assert_eq!(
                staged_blob_path(&state, bad).unwrap_err().1,
                StatusCode::BAD_REQUEST
            );
        }
    }

    /// ollama sends every GGUF metadata key verbatim, drops two of them, and
    /// carries an array whole unless it is longer than its own ceiling.
    #[test]
    fn model_info_json_sends_scalars_and_short_arrays_verbatim() {
        use crate::gguf::Value;
        let mut info = crate::gguf::Info::default();
        for (k, v) in [
            ("general.architecture", Value::String("llama".into())),
            ("llama.context_length", Value::U32(4096)),
            ("tokenizer.ggml.add_eos_token", Value::Bool(false)),
            (
                "tokenizer.ggml.token_type",
                Value::Array(vec![Value::I32(1), Value::I32(3)]),
            ),
            (
                "tokenizer.ggml.precompiled_charsmap",
                Value::Array(vec![Value::U8(1), Value::U8(2), Value::U8(3)]),
            ),
            ("llama.vision.indexes", Value::Array(Vec::new())),
            ("general.name", Value::String("Qwen3.5 0.8B".into())),
            (
                "tokenizer.chat_template",
                Value::String("{{ bulk }}".into()),
            ),
        ] {
            info.metadata.insert(k.to_string(), v);
        }
        let json = model_info_json(&info);
        assert_eq!(json["general.architecture"], serde_json::json!("llama"));
        assert_eq!(json["llama.context_length"], serde_json::json!(4096));
        assert_eq!(
            json["tokenizer.ggml.add_eos_token"],
            serde_json::json!(false)
        );
        // A UINT8 array is Go's []byte, which encoding/json writes as a
        // base64 string — "AQID" is [1, 2, 3].
        assert_eq!(
            json["tokenizer.ggml.precompiled_charsmap"],
            serde_json::json!("AQID")
        );
        // A short array is the value itself, not a placeholder for one.
        assert_eq!(json["tokenizer.ggml.token_type"], serde_json::json!([1, 3]));
        assert_eq!(json["llama.vision.indexes"], serde_json::json!([]));
        // Both keys ollama's GetModelInfo deletes. The template has its own
        // field on this response.
        assert_eq!(json.get("general.name"), None);
        assert_eq!(json.get("tokenizer.chat_template"), None);
    }

    /// The ceiling is ollama's: an array of exactly 1024 elements is still
    /// sent, and a longer one is elided as `[]` rather than `null`, which a
    /// client would read as "this key has no value" instead of "not carried".
    #[test]
    fn model_info_json_elides_only_arrays_past_the_ceiling() {
        use crate::gguf::Value;
        let array = |n: usize| Value::Array(vec![Value::U32(7); n]);
        let mut info = crate::gguf::Info::default();
        info.metadata.insert("at.ceiling".into(), array(1024));
        info.metadata.insert("past.ceiling".into(), array(1025));
        let json = model_info_json(&info);
        assert_eq!(json["at.ceiling"].as_array().map(Vec::len), Some(1024));
        assert_eq!(json["past.ceiling"], serde_json::json!([]));
    }
}
