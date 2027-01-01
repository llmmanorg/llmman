//! `llmman serve` – HTTP server exposing Ollama, OpenAI (including the
//! Responses API), and Anthropic-compatible APIs backed by `llama-server`
//! sub-processes from llama.cpp.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex as StdMutex};

use anyhow::{anyhow, Context};
use base64::Engine as _;
// `HttpBody` is axum's re-export of the `http_body::Body` trait, in
// scope only for `size_hint` in `track_metrics`.
use axum::body::{Body, Bytes, HttpBody as _};
use axum::extract::{
    DefaultBodyLimit, FromRequest, MatchedPath, Path as UrlPath, Query, Request, State,
};
use axum::http::{header::RETRY_AFTER, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Extension, Router};
use clap::Args;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration, Instant};

use crate::default_store;
use crate::llama_release::LlamaPin;
use crate::mediagen::server::GENERATION_BODY_LIMIT_BYTES;
use crate::metrics::{self, UnloadReason};
use crate::modelpack::{resolve_model, ModelPath};
use crate::providers::Wire;
use crate::sources::torrent::reference::Fetch;
use crate::storage::OciStore;
use crate::wire::anthropic as upstream_anthropic;

mod aggregation;
mod anthropic;
mod apierror;
mod auth;
mod backend;
mod config;
mod connect;
mod gemini;
mod hybrid;
mod inference;
pub(crate) mod llama_log;
mod login;
mod managed;
mod media;
pub(crate) mod mounted;
mod ollama;
mod openai;
mod pair;
mod preflight;
mod realtime;
mod refresh;
mod refusal;
mod relay;
mod responses;
pub mod runtime;
mod sched;
pub(crate) use sched::parse_keep_alive_str;
mod search;
mod sessions;
mod shell;
mod spend;
mod stream;
pub(crate) mod tuned;
mod types;
mod usage;
mod websearch;
mod webui;

use crate::wire::gemini::gemini_method;
use apierror::{Checked, Json};
pub(crate) use backend::find_free_port;
pub(crate) use backend::llama_fit_floor;
use backend::{
    backend_json, ds4_context_length, failed_for_memory, gguf_arm, gguf_engine_from_env,
    gguf_goes_to_ds4, llama_total_slots, safetensors_engine_from_env, sglang_serve_args_from_env,
    sglang_served_model_name, spawn_ds4_server, spawn_llama_server, spawn_mlx_server,
    spawn_sglang_server, spawn_vllm_omni_server, spawn_vllm_server, tail_child_output,
    tail_llama_output, use_mlx_for_safetensors, use_mlx_for_safetensors_dir, vllm_family_args,
    vllm_max_model_len, vllm_omni_serve_args_from_env, vllm_serve_args_from_env, wait_for_ready,
    GgufArm, GgufEngine, OutputTail, SafetensorsEngine, POLL_INTERVAL,
};
pub use backend::{GPU_VISIBLE_DEVICE_VARS, LLAMA_CPP_ENV_PASSTHROUGH_VARS};
use config::{
    backend_ctx_size, container_cpu_limit, ctx_size_to_suggest, effective_num_parallel,
    embedding_context_length_from_env, embedding_model_ctx, flash_attention_from_env,
    gguf_trained_ctx, initial_ctx_size, kv_cache_type_from_env, max_loaded_models_from_env,
    max_queue_from_env, metrics_access_from_env, metrics_forced_from_env, next_ctx_size_after_oom,
    num_parallel_from_env, num_thread_oversubscription_warning, sched_spread_from_env,
    supports_context_shift, threads_from_env_or_host, tls_from_env, whole_prompt_batch,
    MetricsAccess, MAX_CTX_SHRINK_ATTEMPTS, MIN_CTX_SIZE_FOR_RETRY,
};
pub use config::{context_length_from_env, DEFAULT_CTX_SIZE};
use gemini::{handle_gemini, handle_pinned_gemini, routed_model};
use hybrid::resolve_hybrid_side;
use ollama::{
    handle_blob_head, handle_blob_upload, handle_copy, handle_create, handle_delete, handle_embed,
    handle_embeddings, handle_ollama_chat, handle_ollama_generate, handle_ps, handle_pull,
    handle_push, handle_show, handle_tags, handle_version,
};
use openai::{
    handle_infill, handle_openai_chat, handle_openai_completions, handle_openai_embeddings,
    handle_openai_images, handle_openai_model, handle_openai_models, handle_openai_rerank,
    handle_openai_speech, handle_openai_systemone, handle_openai_transcriptions,
    handle_openai_translations, handle_openai_video_get, handle_openai_videos, handle_tts,
    local_engine, TRANSCRIPTION_BODY_LIMIT_BYTES,
};
use relay::proxy;
pub use runtime::Runtime;
use runtime::Workload;
use sched::{
    begin_activity, default_keep_alive, reap_idle_models, refresh_activity, ActivityGuard,
};
use stream::bytes_to_lines;
use types::*;

// ---------------------------------------------------------------------------
// CLI args
// ---------------------------------------------------------------------------

/// `llmman serve --help`'s "Environment Variables:" section — mirrors
/// `ollama serve -h`'s equivalent section. Static text, not built from
/// live values like Ollama's (llmman's env vars mostly configure the
/// daemon, not the CLI process printing `--help`).
const SERVE_ENV_HELP: &str = "\
Environment Variables:
      LLMMAN_DEBUG                   Show additional debug information (e.g. LLMMAN_DEBUG=1)
      LLMMAN_HOST                    [scheme://][host][:port] to bind (default \"127.0.0.1:17434\"; https:// tells clients to expect TLS)
      LLMMAN_API_KEYS                Comma-separated API keys every request must present (overrides [auth] in llmman.conf; required off loopback)
      LLMMAN_AUTH                    off: serve without keys even on a bind the network can reach
      LLMMAN_PEER_API_KEY            The key presented to aggregation peers (default: the first of LLMMAN_API_KEYS)
      LLMMAN_TLS_CERT                PEM certificate chain to terminate TLS with (with LLMMAN_TLS_KEY)
      LLMMAN_TLS_KEY                 PEM private key for LLMMAN_TLS_CERT
      LLMMAN_TLS_CA                  PEM bundle of extra roots to trust beyond the OS store (peers, providers, downloads)
      LLMMAN_CONTEXT_LENGTH          Context size for llama-server/vLLM/SGLang when set (default 262144 for llama-server)
      LLMMAN_EMBEDDING_CONTEXT_LENGTH  Context size for embedding models, over LLMMAN_CONTEXT_LENGTH (0: trained context)
      LLMMAN_HYBRID_LOCAL_BYTES      Largest request a hybrid pair serves locally, in bytes (0 disables; default: from the context length)
      LLMMAN_HYBRID_QUEUE            Requests that may wait for a hybrid pair's local model before the next goes to the hosted one (default: off)
      LLMMAN_HYBRID_DAILY_USD        US dollars a day hybrid pairs may spend unasked on hosted models (default: no cap)
      LLMMAN_KEEP_ALIVE              The duration that models stay loaded in memory (default \"5m\")
      LLMMAN_MAX_LOADED_MODELS       Maximum number of loaded models (default: unbounded)
      LLMMAN_MAX_REPLICAS            Maximum number of aggregation nodes a busy model is loaded on (default 0: no cap; 1: never a second copy)
      LLMMAN_MAX_TRANSFER_STREAMS    Maximum parallel files/blobs in a pull, push or transfer (default 4; 0: one at a time)
      LLMMAN_RANGE_STREAMS           Connections used to download one large file over plain HTTP (default 4, at most 16; 0 or 1: one)
      LLMMAN_MAX_QUEUE               Maximum number of requests waiting for a model to load (default 512)
      LLMMAN_METRICS                 Serve a Prometheus scrape endpoint at /metrics: 1 or 0 (default: on a loopback bind or with API keys)
      LLMMAN_MODELS                  The path to the models directory
      LLMMAN_MODEL_DIRS              Comma-separated NAME=/absolute/directory models to serve where they are, without importing them
      LLMMAN_NUM_PARALLEL            Maximum number of parallel requests per model (GGUF only; default: llama-server's auto, one for embedding models)
      LLMMAN_MLX_LM_VERSION          Exact mlx-lm release to install on macOS (default: PyPI's current)
      LLMMAN_SAFETENSORS_ENGINE      Engine for safetensors models: vllm or sglang (default: mlx_lm.server on macOS, installed at the first load; else vllm)
      LLMMAN_VLLM_IMAGE              Container image to run vLLM from for safetensors models, e.g. dhi.io/vllm-openai:0.32 — same as --vllm-image
      LLMMAN_VLLM_ARGS               Extra whitespace-separated arguments ('quote' one to keep its spaces) appended to every `vllm serve`, before llmman's --port/--host (e.g. \"--dtype bfloat16 --tp 2\")
      LLMMAN_SGLANG_ARGS             Extra whitespace-separated arguments ('quote' one to keep its spaces) appended to every sglang launch, before llmman's --port/--host (e.g. \"--disable-cuda-graph\")
      LLMMAN_GGUF_ENGINE             Engine for GGUF generation models: ds4 or llama-server (default: ds4-server on PATH for DeepSeek V4.1, else llama-server)
      LLMMAN_DS4_ARGS                Extra whitespace-separated arguments ('quote' one to keep its spaces) appended to every ds4-server launch, before llmman's --port/--host (e.g. \"--ssd-streaming\")
      LLMMAN_LLAMA_ARGS              Extra whitespace-separated arguments ('quote' one to keep its spaces) appended to every llama-server launch; --port/--host are refused (e.g. \"--slot-prompt-similarity 0.5\")
      LLMMAN_NOHISTORY               Do not record prompts for `llmman log`; set for `llmman run`, keep no history of its prompt
      LLMMAN_PROFILES                off: serve every model with the engine's defaults, not the settings `llmman tune` saved for it
      LLMMAN_BUNDLED_DRAFT           on or off: serve a model with the draft model stored with it (default: on for llama.cpp, off for vLLM)
      LLMMAN_NOUSAGE                 Do not record token usage and cost for `llmman usage`
      LLMMAN_NOPRUNE                 Do not prune unused model blobs, on startup or after `llmman rm`, which then frees no disk space
      LLMMAN_ORIGINS                 A comma separated list of allowed CORS origins
      LLMMAN_PEERS                   A comma separated list of peer daemons ([scheme://]host[:port]) to pool hardware with (overrides [aggregation] in llmman.conf)
      LLMMAN_REGISTRY_MIRRORS        A comma separated list of Docker Hub mirrors ([scheme://]host[:port]) to try before docker.io (overrides [registries.\"docker.io\"] in llmman.conf)
      LLMMAN_PULL_PICKLE             allow or deny pickle weights (.bin, .pt, .pth) in a Hugging Face pull or transfer (default: allow; overrides [pull] in llmman.conf)
      LLMMAN_VERIFY                  Signature verification of models from a container registry: off, warn or enforce (overrides [verify] in llmman.conf, which still supplies the keys)
      LLMMAN_VERIFY_SOURCES          allow or deny sources without signatures, such as Hugging Face; deny refuses them only where LLMMAN_VERIFY or [verify] sets enforce (default: allow; overrides [verify] in llmman.conf)
      LLMMAN_VERIFY_LAYERS           Re-hash stored layers when a model loads: off, warn or enforce (overrides [verify] in llmman.conf)
      LLMMAN_TORRENT_LISTEN          Accept inbound torrent connections: off, on or a port (default: off; overrides [torrent] in llmman.conf)
      LLMMAN_TORRENT_SEED            Seconds to keep sharing after a torrent download (default 0; needs LLMMAN_TORRENT_LISTEN or [torrent] listen)
      LLMMAN_TORRENT_DHT             Find torrent peers through the DHT: on or off (default: on)
      LLMMAN_SEARCH_PROVIDER         Web search provider, or empty to turn search off (overrides [search] in llmman.conf)
      LLMMAN_SEARCH_FETCH            Who fetches a web page: direct (llmman itself), off or a search service that fetches pages, such as tavily (overrides [search] in llmman.conf)
      LLMMAN_SEARCH_<ID>_URL         Server or proxy for one search service, such as LLMMAN_SEARCH_SEARXNG_URL (overrides [search.<id>] in llmman.conf)
      LLMMAN_SCHED_SPREAD            Always schedule model across all GPUs
      LLMMAN_FLASH_ATTENTION         Enable flash attention
      LLMMAN_KV_CACHE_TYPE           Quantization type for the K/V cache (default: f16)
      LLMMAN_RUNTIME                 Where the inference engine comes from: auto (default), docker, podman, bin or path — same as --runtime
      LLMMAN_NO_HARDENED             Run the engine containers without the hardened flags (read-only rootfs, every capability dropped), same as --no-hardened
      LLMMAN_LLM_LIBRARY             Set backend (cpu/cuda/cuda13/rocm/opencl/vulkan/metal) to bypass GPU autodetection
      LLMMAN_IGPU_ENABLE             Enable integrated GPUs
      LLMMAN_LOAD_TIMEOUT            How long to allow model loads to stall before giving up (default \"20m\")
      LLMMAN_VLLM_OMNI_GUARDRAILS    Keep a Diffusers-layout model's vLLM-Omni safety guardrails on (default: off)
      LLMMAN_TMPDIR                  Staging directory for llama-server release downloads
      LLMMAN_LLAMA_CPP_REPO          GitHub <owner>/<repo> to download llama.cpp release assets from (default ggml-org/llama.cpp); a mirror tags build b12359 as llama.cpp-b12359 and has no `latest`
      GITHUB_TOKEN / GH_TOKEN        GitHub token for llama.cpp release lookups, sent to api.github.com only (raises its rate limit)
      LLMMAN_NO_AUTOSTART            Client commands never start a daemon: they fail when no server answers
      LLAMA_ARG_FIT                  Enable llama.cpp automatic fit of unset memory options (default \"on\")
      LLAMA_ARG_FIT_TARGET           Target free VRAM margin per device for llama.cpp fit (MiB)
      LLAMA_ARG_FIT_CTX              Smallest context that fit may cut the default one to (default 16384; on a Mac llama.cpp's 4096)
      LLAMA_ARG_THREADS              Thread count for llama-server (default: half the available CPUs above 8, else all of them)
      LLMMAN_SHELL                   The web UI's Shell: off to remove it, or a command to run ('quote' an argument to keep its spaces) (default: the login shell)
";

#[derive(Args, Debug)]
#[command(after_help = SERVE_ENV_HELP)]
pub struct ServeArgs {
    /// Model to pre-load immediately on startup (e.g. hf.co/unsloth/Qwen3.5-0.8B-GGUF:latest)
    #[arg(value_name = "MODEL")]
    pub model: Option<String>,

    /// Start the server in the background if needed, then return once it is listening.
    #[arg(long, conflicts_with_all = ["pull_only", "port"])]
    pub detach: bool,

    /// Where the inference engine comes from. `docker`/`podman` (Linux
    /// only) run the ghcr.io/ggml-org/llama.cpp server image for the
    /// host's GPU, and a vLLM image for safetensors models (an SGLang
    /// one under LLMMAN_SAFETENSORS_ENGINE=sglang). `bin`
    /// downloads llama.cpp's prebuilt `llama-server` for this
    /// OS/arch/GPU. `path` uses the `llama-server` on PATH and never
    /// downloads anything. `auto` tries docker, podman, bin, path in
    /// turn (off Linux: bin, path). The choice is fetched before the
    /// listener binds. On macOS `mlx_lm.server` follows the same rule;
    /// `vllm`/`sglang` come from PATH.
    #[arg(long, value_enum, default_value = "auto", env = "LLMMAN_RUNTIME")]
    pub runtime: Runtime,

    /// Run the engine containers without the hardened flags they get by
    /// default (`--runtime docker`/`podman` only): read-only rootfs with
    /// a tmpfs per engine scratch path, every capability dropped and no
    /// new privileges. Under `bin`/`path` there is no container, so this
    /// has no effect. `LLMMAN_NO_HARDENED` is the same switch as an
    /// environment variable, read once at startup.
    // See container::hardened_args and hardened_from.
    #[arg(long)]
    pub no_hardened: bool,

    /// The llama.cpp release to run, as a `b<N>` tag: the GitHub release
    /// `bin` downloads and the `-b<N>` image tag suffix the container
    /// runtimes pull. Defaults to the release llmman's CI tests against;
    /// `latest` takes upstream's floating latest. Ignored by `path`.
    #[arg(long, value_name = "TAG|latest")]
    pub llama_cpp_version: Option<String>,

    /// With a container runtime, run this vLLM release for safetensors
    /// models (e.g. `v0.35.0`, or `latest`) instead of the one llmman's
    /// CI tests against. The architecture suffix is added automatically;
    /// pick a release that has an image for this host's GPU.
    #[arg(long, value_name = "TAG")]
    pub vllm_version: Option<String>,

    /// With a container runtime, run this image for safetensors models
    /// instead of the host's vllm/vllm-openai, vllm/vllm-openai-rocm or
    /// vllm/vllm-openai-cpu one (e.g. `dhi.io/vllm-openai:0.32`). Used as
    /// given, so it must suit the host's CUDA version and architecture.
    /// Not used for Diffusers models (vllm-omni).
    #[arg(
        long,
        value_name = "IMAGE",
        env = "LLMMAN_VLLM_IMAGE",
        conflicts_with = "vllm_version"
    )]
    pub vllm_image: Option<String>,

    /// With a container runtime and LLMMAN_SAFETENSORS_ENGINE=sglang, pin
    /// the lmsysorg/sglang image tag (e.g. `v0.5.19`; `-cu129` is added
    /// for a CUDA 12 driver). For an AMD GPU the value is the whole tag
    /// (e.g. `v0.5.19-rocm700-mi30x`) and required: upstream has no
    /// floating one.
    #[arg(long, value_name = "TAG")]
    pub sglang_version: Option<String>,

    /// Fetch what `--runtime` needs (the container image or the
    /// `llama-server` release, plus `uv` and `mlx-lm` on macOS), with its
    /// progress on this terminal, then exit instead of serving.
    /// With a container runtime and an already-pulled safetensors MODEL,
    /// the vLLM (or SGLang) image is fetched too. A plain `serve` does the
    /// same fetch at startup, detached with its output in a log file; run
    /// this first and the daemon then starts instantly.
    #[arg(long)]
    pub pull_only: bool,

    /// Set the inference runtime up in the background once listening, not
    /// before binding. Used by `llmman pull` and `push`, which run no model.
    #[arg(long, hide = true, conflicts_with_all = ["pull_only", "detach", "port"])]
    pub defer_runtime: bool,

    /// Run as the backend for MODEL on this port, the way `llama-server
    /// --port` is for a GGUF: the media backend of a diffusion model or
    /// the worker of a speech GGUF (see `model_backend`).
    #[arg(long, hide = true, requires = "model")]
    pub port: Option<u16>,

    /// Bind address of that backend; `0.0.0.0` in a container.
    #[arg(long, hide = true, requires = "port", default_value = "127.0.0.1")]
    pub host: std::net::IpAddr,
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState(Arc<Inner>);

/// Whether the engine containers run hardened: on unless `--no-hardened`
/// (`no_hardened`) or `LLMMAN_NO_HARDENED` (`env`, its value, in the
/// spellings [`crate::parse_env_flag`] accepts) turns it off. `env` is
/// injected so the table test needs no process environment; the daemon
/// passes `LLMMAN_NO_HARDENED` once at startup, like
/// `promptlog::enabled_from_env` does for `LLMMAN_NOHISTORY`.
pub(crate) fn hardened_from(no_hardened: bool, env: Option<&str>) -> bool {
    !(no_hardened || crate::parse_env_flag(env))
}

struct Inner {
    manager: Mutex<ModelManager>,
    // This daemon's own executable path, canonicalized at startup (while
    // it still exists on disk). Reported by /api/version so clients — the
    // CLI, sbx — can tell a llmman daemon from another server.
    exe: Option<PathBuf>,
    // `--runtime`, settled with its llama.cpp fetched — at startup, or on
    // the first load that needs it if that failed.
    runtime: runtime::Lazy,
    // The llama.cpp pin, as `--llama-cpp-version` settled it.
    llama_cpp_version: LlamaPin,
    // --vllm-version; only meaningful with a container runtime.
    vllm_version: Option<String>,
    // --vllm-image.
    vllm_image: Option<String>,
    // --sglang-version; only meaningful with a container runtime and
    // LLMMAN_SAFETENSORS_ENGINE=sglang.
    sglang_version: Option<String>,
    // See context_length_from_env's doc comment — forwarded to
    // backends that expose a context-size flag.
    ctx_size: Option<u32>,
    // True if `ctx_size` came from an explicit LLMMAN_CONTEXT_LENGTH
    // rather than DEFAULT_CTX_SIZE. ensure_model only clamps and
    // auto-shrinks the latter (mirrors Ollama's numCtxAuto gate): a
    // user's explicit choice isn't silently overridden.
    ctx_size_explicit: bool,
    // Digest to the context llama-server cut a model to, see `note_fitted`.
    fitted_ctx: StdMutex<HashMap<String, u32>>,
    // See embedding_context_length_from_env's doc comment.
    embedding_ctx_size: Option<u32>,
    // Largest request a hybrid pair serves locally (see
    // crate::hybrid::local_budget_bytes). Resolved once at startup, so
    // it is only the fallback for a pair whose local half is not loaded
    // yet — see `local_budget` in the hybrid module.
    hybrid_local_bytes: Option<u64>,
    // True if `hybrid_local_bytes` came from an explicit
    // LLMMAN_HYBRID_LOCAL_BYTES rather than being derived from
    // `ctx_size`. A stated budget is the user's, so no loaded model's
    // own window replaces it (mirrors `ctx_size_explicit`).
    hybrid_local_bytes_explicit: bool,
    // `[hybrid]`: the queue rule and the daily spending cap.
    hybrid: hybrid::Hybrid,
    // See flash_attention_from_env's doc comment — forwarded verbatim to
    // every spawn_llama_server/container::spawn call, local or
    // containerized.
    flash_attention: Option<String>,
    // See kv_cache_type_from_env's doc comment — forwarded verbatim to
    // every spawn_llama_server/container::spawn call, local or
    // containerized.
    kv_cache_type: Option<String>,
    // See sched_spread_from_env's doc comment — this is only the
    // *initial* value passed to spawn_llama_server/container::spawn;
    // ensure_model's OOM retry loop may relax an explicit `"none"` to
    // `"layer"` for that one load if the restriction itself looks like
    // the cause.
    split_mode: Option<&'static str>,
    // See num_parallel_from_env's doc comment.
    num_parallel: Option<u32>,
    // See threads_from_env_or_host's doc comment. Resolved once at
    // startup and passed to every llama-server spawn.
    threads: Option<u32>,
    // See container_cpu_limit's doc comment: the backend container's
    // `--cpus`. Snapshotted with `threads` so a later cgroup change
    // cannot leave the two disagreeing.
    cpu_limit: Option<f64>,
    // On unless `--no-hardened`/`LLMMAN_NO_HARDENED`: passed to every
    // container spawn (see `container::hardened_args`); nothing under
    // `bin`/`path`.
    hardened: bool,
    // See max_queue_from_env's doc comment; enforced by try_admit.
    max_queue: usize,
    // See max_loaded_models_from_env's doc comment.
    max_loaded_models: usize,
    // Peer origins (`http://host:port`) — see the `aggregation` module.
    peers: Vec<String>,
    // What this node knows of them between requests, likewise.
    pool: aggregation::Pool,
    // See hostgpu::memory_bytes; what `aggregation` weighs this node by.
    memory: u64,
    store_path: PathBuf,
    profiles: crate::tune::Profiles,
    cache_path: PathBuf,
    // LLMMAN_MODEL_DIRS: model directories served in place.
    mounted: mounted::MountedModels,
    // `record_prompt`'s file; None under LLMMAN_NOHISTORY (and in tests).
    prompt_log: Option<PathBuf>,
    // `usage::record_usage`'s file; None under LLMMAN_NOUSAGE (and in tests).
    usage_log: Option<PathBuf>,
    // Who may open the web UI's terminal — see the `shell` module.
    shell: shell::Policy,
    // Who may call this daemon — see the `auth` module.
    auth: auth::Policy,
    // Paired devices and pairing codes — see the `pair` module.
    devices: pair::Devices,
    // Presented to peers — see `aggregation`; `None` sends the hop alone.
    peer_key: Option<String>,
    client: Client,
    // Held while an image or video model loads — see the `media` module.
    media_loads: tokio::sync::Mutex<()>,
    // Held while a worker hands its videos over (write) and while a video
    // GET looks for one (read) — see `media`.
    video_handover: tokio::sync::RwLock<()>,
    // Finished videos of workers unloaded for another — see `media`.
    stashed_videos: std::sync::Mutex<std::collections::VecDeque<media::StashedVideo>>,
    // `[search]`: see `websearch`. Off unless configured.
    web_search: Arc<crate::websearch::Search>,
    // Sign-ins in progress for `/llmman/providers/:id/login`, see `login`.
    logins: crate::logins::flows::Hub,
}

impl Inner {
    /// Keeps the context the model was cut to for memory, or forgets it.
    fn note_fitted(&self, digest: &str, context: Option<u32>) {
        let mut fitted = self.fitted_ctx.lock().unwrap_or_else(|e| e.into_inner());
        match context {
            Some(n) => fitted.insert(digest.to_string(), n),
            None => fitted.remove(digest),
        };
    }

    /// The context the model was last cut to for memory, if it was.
    fn fitted(&self, digest: &str) -> Option<u32> {
        let fitted = self.fitted_ctx.lock().unwrap_or_else(|e| e.into_inner());
        fitted.get(digest).copied()
    }

    /// The `(ctx_size, explicit)` a load without a `num_ctx` starts from.
    fn ctx_setting(&self, embedding: bool) -> (Option<u32>, bool) {
        match self.embedding_ctx_size.filter(|_| embedding) {
            Some(n) => (Some(n), true),
            None => (self.ctx_size, self.ctx_size_explicit),
        }
    }
}

struct ModelManager {
    running: HashMap<String, RunningModel>,
    // Loads admitted by `enforce_max_loaded_models` but not yet in
    // `running` (still pulling/spawning/waiting-for-ready, or already
    // failed and about to release their slot) — counted alongside
    // `running.len()` when checking `LLMMAN_MAX_LOADED_MODELS`, so two
    // concurrent loads of two *different* new models can't both pass
    // that check and overshoot the cap.
    pending_loads: usize,
}

/// Everything `handle_ps` (and, transitively, `llmman ps`) needs to know
/// about a running model — see cmd::ps for the CLI side of this.
struct RunningModel {
    /// What the engine printed, which says where it put the model.
    output: Option<OutputTail>,
    /// Tells this load from a later one under the same name; see
    /// `ActivityGuard::for_runner`.
    runner_id: u64,
    process: ModelProcess,
    port: u16,
    /// Full manifest digest (e.g. "sha256:abcd...") from the OCI store,
    /// captured at load time (see resolve_model's caller in ensure_model).
    digest: String,
    /// Sum of the model's layer sizes from its store manifest (every
    /// engine); 0 if that lookup failed.
    size: u64,
    started_at: String,
    /// Monotonic clock reading of this model's last activity (a request
    /// completing, or the model just finishing loading) — compared
    /// against `keep_alive` by `reap_idle_models`. A `tokio::time::Instant`
    /// rather than a wall-clock time so a system clock change (NTP step,
    /// suspend/resume) can't cause a premature or delayed unload.
    last_active: Instant,
    /// Wall-clock twin of `last_active`, kept only so `handle_ps` can
    /// report a real `expires_at` timestamp — `Instant` has no meaningful
    /// conversion to one.
    last_active_wall: chrono::DateTime<chrono::Utc>,
    /// How long after `last_active` this model should be automatically
    /// unloaded; `None` means "never" (Ollama's `keep_alive: -1`). Updated
    /// by `ActivityGuard` on every `/api/chat` and `/api/generate`
    /// request, and by `refresh_activity` for a load-only request that
    /// only wants to set/extend it.
    keep_alive: Option<Duration>,
    /// Count of requests currently being served by this model.
    /// `reap_idle_models` never unloads a model with `in_flight > 0`,
    /// however far past its `keep_alive` deadline `last_active` is — see
    /// `ActivityGuard`'s doc comment for why a generation slower than its
    /// own `keep_alive` must not be killed mid-stream.
    in_flight: u32,
    /// llama-server's slot count when llmman knows it, so `in_flight`
    /// beyond it is queued. `None` otherwise.
    parallel_slots: Option<u32>,
    /// The `"model"` field a request must carry to reach this model on
    /// its backend when that differs from the canonical reference — see
    /// `backend_wire_model`. `Some(<absolute model directory>)` for
    /// `Engine::Mlx` (no `--served-model-name` equivalent),
    /// `Some(sglang_served_model_name(..))` for `Engine::Sglang` (`:` is
    /// its LoRA separator), `None` otherwise.
    backend_model_path: Option<String>,
    /// The backend's `/v1/models` fields for this load. Empty if it gave
    /// none. Take only an Arc under the manager lock when listing.
    model_facts: Arc<serde_json::Map<String, serde_json::Value>>,
    /// The per-request context window this load ended up with — see
    /// [`loaded_context_window`], which resolves it per engine. `None`
    /// only where the backend was left to pick its own (`Engine::Mlx`,
    /// a vLLM with no explicit length, a GGUF whose header names no
    /// trained context). `Engine::Ds4` records the window ds4 reports.
    ///
    /// Read by `hybrid::local_budget`, which would otherwise budget a
    /// pair against the daemon-wide default — many times this window
    /// for a model whose trained context clamped the load.
    context_window: Option<u32>,
    /// A decision model: refuses what [`Task::refuse_decision`] says.
    decision: bool,
    /// `minimal` and `low` get a thinking budget (`openai::apply_effort_budget`):
    /// llama-server, the model's own template, which thinks without levels,
    /// and no `--reasoning-budget` of the user's.
    effort_budget: bool,
    /// Send llmman's budget message: the user set no `--reasoning-budget-message`.
    effort_budget_message: bool,
    /// What `/api/show` reports and `think` is resolved against; `None`
    /// off llama-server or with a user's template.
    thinking: Option<crate::chat_template::Thinking>,
    /// The GGUF header's trained context, if any: what `num_ctx` is cut to.
    trained_ctx: Option<u32>,
    /// Set while [`retire_for_context`] waits on this model: nothing new joins.
    retiring: Arc<std::sync::atomic::AtomicBool>,
    /// An image or video model in a mediagen worker ([`ModelPath::Diffusion`]).
    media: bool,
}

impl RunningModel {
    /// Whether a request's `num_ctx` (`want`) asks for a window other than
    /// the one this model is loaded with. Only a llama-server's window is
    /// ours to set; an unknown one counts as different, and the reload
    /// records it.
    fn needs_context(&self, want: Option<u32>) -> bool {
        match want {
            Some(want) if self.process.engine() == Engine::LlamaServer => {
                self.context_window != Some(effective_ctx(want, self.trained_ctx))
            }
            _ => false,
        }
    }

    /// The memory the engine said this model takes; `None` if it said nothing.
    fn memory(&self) -> Option<metrics::ModelMemory> {
        self.output
            .as_ref()?
            .memory()
            .filter(|memory| memory.total() > 0)
    }

    /// `llmman ps`'s PROCESSOR column: which engine serves the model, for a
    /// container which manager runs it, and the share of its memory that is
    /// on the GPU where the engine told.
    fn processor(&self) -> String {
        let engine = match &self.process {
            ModelProcess::Local(engine, _, _) => format!("{} (local)", engine.label()),
            ModelProcess::Container(ociman, engine, _) => {
                format!("{} (container/{})", engine.label(), ociman.binary())
            }
        };
        match self.memory() {
            Some(memory) => format!("{engine}, {}% GPU", memory.gpu_percent()),
            None => engine,
        }
    }

    fn pid(&self) -> Option<u32> {
        match &self.process {
            ModelProcess::Local(_, child, _) => child.id(),
            ModelProcess::Container(_, _, child) => child.id(),
        }
    }

    /// The `engine` label on `llmman_model_up`. Deliberately not
    /// [`RunningModel::processor`]: that is prose for `/api/ps`, and its
    /// container form carries the runtime binary, which would put
    /// `docker` and `podman` in a label for the same engine. A container
    /// reports as whichever engine it runs (llama-server via
    /// `container::spawn`, vllm/sglang via `container::spawn_engine`).
    fn engine_label(&self) -> &'static str {
        match &self.process {
            ModelProcess::Local(engine, _, _) | ModelProcess::Container(_, engine, _) => {
                engine.label()
            }
        }
    }
}

/// Which engine a [`ModelProcess`] is running — see
/// [`RunningModel::processor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Engine {
    LlamaServer,
    Vllm,
    /// `vllm serve --omni` (the vLLM-Omni plugin) for a [`ModelPath::Omni`]
    /// model. Killed like [`Engine::Vllm`]; its media routes speak a
    /// different dialect — see `omni_images` and `omni_videos`.
    VllmOmni,
    /// `sglang serve` (or the `lmsysorg/sglang` image) for a
    /// [`ModelPath::SafeTensors`] directory under
    /// `LLMMAN_SAFETENSORS_ENGINE=sglang` ([`SafetensorsEngine`]). Killed
    /// like [`Engine::Vllm`]; addressed like [`Engine::Mlx`]
    /// ([`RunningModel::backend_model_path`]).
    Sglang,
    /// `mlx_lm.server` (the `mlx-lm` PyPI package) — Apple Silicon's own
    /// Metal-accelerated alternative to `vllm` for a
    /// [`ModelPath::SafeTensors`] directory, picked instead of it when
    /// [`use_mlx_for_safetensors`] says so. See [`spawn_mlx_server`]'s
    /// doc comment for why this engine's requests need a different
    /// `"model"` field than every other one (handled by
    /// [`backend_wire_model`]), not anything here.
    Mlx,
    /// `ds4-server` ([antirez/ds4](https://github.com/antirez/ds4)) for a
    /// [`ModelPath::Gguf`] load [`gguf_goes_to_ds4`] accepts.
    Ds4,
    /// This binary's speech worker (`llmman serve MODEL --port PORT`,
    /// spawned by [`spawn_mediagen_backend`]) for a [`ModelPath::Gguf`]
    /// [`is_speech_model`] accepts. It serves `/v1/audio/transcriptions`
    /// only: [`Task::refuse_speech`] turns text and embeddings away
    /// before the worker is spawned or reached. One process, killed like
    /// [`Engine::LlamaServer`].
    Speech,
}

impl Engine {
    /// The engine's name as `llmman ps` and the `llmman_model_up`
    /// metric's `engine` label spell it.
    fn label(self) -> &'static str {
        match self {
            Engine::LlamaServer => "llama-server",
            Engine::Vllm => "vllm",
            Engine::VllmOmni => "vllm-omni",
            Engine::Sglang => "sglang",
            Engine::Mlx => "mlx",
            Engine::Ds4 => "ds4",
            Engine::Speech => "speech",
        }
    }

    /// The path `wait_for_ready` polls for a 2xx. ds4-server has no
    /// `/health`, but only listens once its model is loaded, so its
    /// `/v1/models` answering means ready.
    fn ready_path(self) -> &'static str {
        match self {
            Engine::Ds4 => "/v1/models",
            _ => "/health",
        }
    }

    /// The name prefixes of the metric families this engine serves on its own
    /// `/metrics`; empty for one that has no such route.
    fn metric_prefixes(self) -> &'static [&'static str] {
        match self {
            Engine::LlamaServer => &["llamacpp:"],
            Engine::Vllm => &["vllm:"],
            Engine::VllmOmni => &["vllm:", "vllm_omni:"],
            Engine::Sglang => &["sglang:"],
            Engine::Mlx | Engine::Ds4 | Engine::Speech => &[],
        }
    }
}

/// A running inference backend: either a local `llama-server`/`vllm`/
/// `sglang`/`mlx_lm.server` process (killed via `Child::kill_on_drop`,
/// except `Engine::Vllm`-like engines — see this Drop impl) or a
/// `crate::container::Container` running any containerised engine, which
/// stops and removes its container by name on drop, since killing the
/// attached `docker run` client leaves the container running.
enum ModelProcess {
    // `Option<u32>` is the pid captured right after spawn, not
    // `child.id()` at drop time: `is_alive`'s `try_wait` reaps the child
    // once it exits, after which `child.id()` returns `None` — losing the
    // only pid needed to SIGKILL an `Engine::Vllm` group in Drop below.
    // Only ever read there, so it is genuinely dead on Windows, which has
    // no process group to signal; carrying it on every platform beats
    // cfg-ing the variant's shape at all ten construction/match sites.
    Local(
        Engine,
        tokio::process::Child,
        #[cfg_attr(not(unix), allow(dead_code))] Option<u32>,
    ),
    Container(
        crate::container::ContainerManager,
        Engine,
        crate::container::Container,
    ),
}

impl Drop for ModelProcess {
    fn drop(&mut self) {
        match self {
            // The container stops itself, by name, as it drops; its
            // engine's whole process tree dies with it.
            ModelProcess::Container(..) => {}
            // vllm forks API-server/engine-core workers (sglang a
            // scheduler and detokenizer) that `kill_on_drop`'s single-pid
            // kill can't reach — SIGKILLing just the top pid orphans
            // them, still holding GPU memory. `grouped_command` puts the
            // child in its own process group so the whole group dies here.
            #[cfg(unix)]
            ModelProcess::Local(
                engine @ (Engine::Vllm | Engine::VllmOmni | Engine::Sglang),
                _,
                pid,
            ) => {
                if let Some(pid) = pid {
                    let result = unsafe { libc::kill(-(*pid as libc::pid_t), libc::SIGKILL) };
                    if result != 0 {
                        let err = std::io::Error::last_os_error();
                        eprintln!(
                            "[llmman] warning: SIGKILL to {} process group {pid} failed: {err}",
                            engine.label()
                        );
                    }
                }
            }
            #[cfg(not(unix))]
            ModelProcess::Local(Engine::Vllm | Engine::VllmOmni | Engine::Sglang, _, _) => {}
            // `mlx_lm.server` runs entirely as one process — a single
            // background generation thread plus a `ThreadingHTTPServer`,
            // no forked worker tree of its own the way vllm has above —
            // so the plain default `kill_on_drop` SIGKILL to just this
            // one pid is already sufficient; nothing extra to do here.
            ModelProcess::Local(Engine::Mlx, _, _) => {}
            // Single processes, like mlx_lm.server above.
            ModelProcess::Local(Engine::LlamaServer | Engine::Ds4 | Engine::Speech, _, _) => {}
        }
    }
}

impl ModelProcess {
    fn engine(&self) -> Engine {
        match self {
            ModelProcess::Local(engine, _, _) | ModelProcess::Container(_, engine, _) => *engine,
        }
    }

    /// True if the underlying child process hasn't exited on its own since
    /// this model was marked running. Nothing else ever tells `mgr.running`
    /// about a process exiting unexpectedly: every other removal is a
    /// deliberate one — the Ollama unload signal (`unload_model`, which
    /// both `handle_ollama_generate` and `handle_ollama_chat` route
    /// through); the idle reaper (`reap_idle_models_once`); and eviction
    /// under `LLMMAN_MAX_LOADED_MODELS` (`evict_other_models`) — and none
    /// of them fires on a crash. So a crash, an OOM kill, or anything else that
    /// takes `llama-server`/vllm down on its own would otherwise keep
    /// handing out that now-dead port forever, indistinguishable from a
    /// real live one until whichever caller's request to it fails with a
    /// bare connection error; `check_running` and `check_running_by_digest`
    /// are what drop the entry, the moment this returns false. `try_wait`
    /// is non-blocking either way:
    /// `Ok(None)` (still running) is the overwhelmingly common case this
    /// needs to stay cheap for.
    fn is_alive(&mut self) -> bool {
        matches!(self.child_mut().try_wait(), Ok(None))
    }

    /// A container whose stop could not be confirmed: its client has
    /// ended, but it is not a crashed backend, and still needs stopping.
    fn cleanup_unconfirmed(&self) -> bool {
        matches!(self, ModelProcess::Container(_, _, c) if c.cleanup_unconfirmed())
    }

    /// How the child exited, if it has. tokio caches the status, so this
    /// still works after [`Self::is_alive`] has reaped it.
    fn exit_status(&mut self) -> Option<std::process::ExitStatus> {
        self.child_mut().try_wait().ok().flatten()
    }

    fn child_mut(&mut self) -> &mut tokio::process::Child {
        match self {
            ModelProcess::Local(_, child, _) => child,
            ModelProcess::Container(_, _, container) => container,
        }
    }

    /// Stops this process and waits for it to actually exit, unlike this
    /// same cleanup on `Drop` above: `kill_on_drop`/a bare SIGTERM signal
    /// is fire-and-forget and doesn't wait for the OS to reap the
    /// process (a container is waited for until it is gone, so its memory
    /// is free when this returns). Used by `ensure_model`'s OOM retry loop before spawning a
    /// replacement, so a still-exiting old server can't linger and race
    /// the new one (each retry also gets its own fresh port as a second
    /// safety net — see that loop's own comment).
    ///
    /// Fails when a container cannot be confirmed gone.
    async fn stop_and_wait(&mut self) -> anyhow::Result<()> {
        match self {
            ModelProcess::Container(_, _, container) => {
                return container.stop().await;
            }
            #[cfg(unix)]
            ModelProcess::Local(Engine::Vllm | Engine::VllmOmni | Engine::Sglang, _, pid) => {
                if let Some(pid) = pid {
                    unsafe { libc::kill(-(*pid as libc::pid_t), libc::SIGKILL) };
                }
            }
            ModelProcess::Local(_, _, _) => {}
        }
        // `Child::kill` sends SIGKILL and awaits the exit itself — after
        // an already-successful graceful stop above, this is a no-op
        // beyond confirming the process is actually gone.
        let _ = self.child_mut().kill().await;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct AppError(anyhow::Error, StatusCode);

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        Self(e.into(), StatusCode::INTERNAL_SERVER_ERROR)
    }
}

impl AppError {
    /// Builds an `AppError` with its own status code, instead of the
    /// plain 500 every `?`/`From` conversion above produces — used by
    /// `ensure_model`'s admission-control checks (`LLMMAN_MAX_QUEUE`/
    /// `LLMMAN_MAX_LOADED_MODELS`), which need `503`.
    fn status(status: StatusCode, message: impl Into<String>) -> Self {
        Self(anyhow!(message.into()), status)
    }

    /// Wraps a rejected model reference as a 400: the reference is client
    /// input, so the client error is built right where the reference is
    /// rejected, via `.map_err(AppError::bad_request)` at each resolve
    /// site. A constructor rather than a `From<InvalidReference>` impl
    /// because the blanket `From` above already covers every
    /// `Into<anyhow::Error>` type (it would produce a 500 through `?`),
    /// and a specific impl would overlap with it.
    fn bad_request(e: crate::shortnames::InvalidReference) -> Self {
        Self(e.into(), StatusCode::BAD_REQUEST)
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let message = format!("{:#}", self.0);
        let body = Json(serde_json::json!({ "error": message }));
        // `apierror::shape` rewrites the body where another API is served.
        let mut response = (self.1, Extension(apierror::Own(message)), body).into_response();
        if self.1 == StatusCode::SERVICE_UNAVAILABLE {
            response.headers_mut().insert(
                RETRY_AFTER,
                HeaderValue::from_static(crate::speech::server::RETRY_AFTER_SECONDS),
            );
        }
        response
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Per-model registry of locks serializing every call into the Go shim's
/// `llmman_pull`/`llmman_push` (see `crate::ffi::pull`/`push`) for a given
/// model reference — replacing what used to be one `PULL_LOCK` mutex
/// shared by every model in the process.
///
/// go-shim/progress_state.go's `progressState` used to track only one
/// transfer at a time process-wide; it's now keyed per model reference
/// (see that file's own doc comment), so two *different* models pulling
/// or pushing at once no longer interleave or corrupt each other's
/// progress numbers the way they would have under the old global lock —
/// only concurrent operations on the *same* model reference still need to
/// be serialized. Three call sites can independently decide "not in
/// store, pull it" for the same model at once (this fallback in
/// `ensure_model`, `handle_pull`, and — since `launch` started calling
/// `daemon::ensure_model_pulled` itself — a concurrent client's own
/// explicit `/api/pull`), and without a per-model lock, two such calls
/// racing for the *same* model still means a redundant full download of
/// the same multi-GB blob. See also go-shim's `blobFetchGroup`
/// (shared_oci.go), which separately deduplicates two *different* models'
/// concurrent pulls that happen to share an underlying blob — a case this
/// per-model registry can't catch on its own since it only locks by
/// reference, not by content digest.
static MODEL_LOCKS: LazyLock<StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));

/// Separate from `MODEL_LOCKS`: `ensure_model` holds a load lock across a
/// call that itself takes a `MODEL_LOCKS` lock (`pull_serialized`), so
/// sharing one map would re-enter the same non-reentrant mutex and deadlock.
static LOAD_LOCKS: LazyLock<StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));

fn keyed_lock(
    registry: &StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    key: &str,
) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = registry.lock().unwrap();
    locks
        .entry(key.to_owned())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

/// Removes `key` once nothing but `registry` itself still holds a clone —
/// call after dropping your own clone.
fn release_keyed_lock(
    registry: &StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    key: &str,
) {
    let mut locks = registry.lock().unwrap();
    if let Some(arc) = locks.get(key) {
        if Arc::strong_count(arc) <= 1 {
            locks.remove(key);
        }
    }
}

/// Returns (creating if absent) the lock serializing pull/push calls for
/// `model`. See `keyed_lock`.
fn model_lock(model: &str) -> Arc<tokio::sync::Mutex<()>> {
    keyed_lock(&MODEL_LOCKS, model)
}

/// See `release_keyed_lock`.
fn release_model_lock(model: &str) {
    release_keyed_lock(&MODEL_LOCKS, model)
}

/// Serializes `ensure_model`'s load phase (pull-if-missing, spawn,
/// wait-until-ready) per model, instead of `state.0.manager`.
fn load_lock(model: &str) -> Arc<tokio::sync::Mutex<()>> {
    keyed_lock(&LOAD_LOCKS, model)
}

/// See `release_keyed_lock`.
fn release_load_lock(model: &str) {
    release_keyed_lock(&LOAD_LOCKS, model)
}

/// RAII handle for `load_lock`: releases the mutex and the registry entry
/// in `Drop`, so cleanup still runs if the holding task is cancelled
/// (e.g. an axum request future dropped mid-`.await`) rather than only on
/// a normal return — code placed after an `.await` doesn't run when the
/// future holding it is dropped instead of polled to completion.
struct LoadLockGuard {
    model: String,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl Drop for LoadLockGuard {
    fn drop(&mut self) {
        self.guard.take(); // drop the Mutex guard (and its Arc clone) first
        release_load_lock(&self.model);
    }
}

async fn acquire_load_lock(model: &str) -> LoadLockGuard {
    let guard = load_lock(model).lock_owned().await;
    LoadLockGuard {
        model: model.to_owned(),
        guard: Some(guard),
    }
}

/// The reference an OCI-registry pull hands `ffi::pull`: the string
/// `stream_ffi_progress` polls progress under, never the `:latest`-
/// defaulted `classified`. The shim keys byte progress on what it is
/// given and defaults the tag itself, so `classified` files the counts
/// where nothing reads them — which cost every tagless pull its bar.
fn ffi_pull_ref<'a>(progress_key: &'a str, classified: &str) -> &'a str {
    debug_assert!(
        classified == progress_key || classified.strip_prefix(progress_key) == Some(":latest"),
        "classify should differ from the progress key only by a defaulted tag",
    );
    progress_key
}

/// Pulls `model` into the store if it is missing there, without asking the
/// source about a stored one: `ensure_model`'s fallback. An explicit pull
/// takes [`refresh::pull_explicit`].
///
/// Must be called from a blocking context (`spawn_blocking`): blocks the
/// current thread on model's lock, not just this async task.
///
/// A HuggingFace reference pulls entirely in Rust (`crate::hf::pull`,
/// see its own doc comment for why) straight into the local OCI layout,
/// as do the `ms://`/`ngc://`/`s3://`/`gs://`/local-path sources
/// (`crate::sources`); only an actual OCI registry still goes through
/// the Go shim.
///
/// Signature policy (`crate::verify`) checks a signature only in that last
/// case. The other sources have no signature to find (HuggingFace and the
/// object stores publish nothing in cosign's format), so they are pulled
/// unchecked unless `[verify] sources = "deny"` refuses them, through
/// `crate::verify::check_source` (here, and for a model already stored).
/// `llmman transfer --sign-key` is the supported way to bring one of those
/// into a registry as something signed; see `cmd::transfer`.
fn pull_serialized(
    store_path: &std::path::Path,
    model: &str,
    hf_token: Option<&str>,
    fetch: Option<Fetch>,
) -> anyhow::Result<Vec<String>> {
    // Ahead of the lock, which an update of this model holds for as long as
    // it downloads.
    if let Some((store, desc)) = stored(store_path, model) {
        return check_usable(store_path, model, &store, &desc)
            .map_err(|e| crate::shortnames::explain_missing(model, e));
    }
    with_model_lock(model, fetch, pull_checked(store_path, model, hf_token))
}

/// Runs `pull` under `model`'s lock, so that concurrent pulls of it take
/// turns and the later one finds what the first stored.
fn with_model_lock<T>(
    model: &str,
    fetch: Option<Fetch>,
    pull: impl std::future::Future<Output = T>,
) -> T {
    let lock = model_lock(model);
    let result = {
        let _guard = lock.blocking_lock();
        // Safe from a spawn_blocking'd OS thread: this reuses the
        // current (already-running) tokio runtime rather than trying to
        // start a second, nested one.
        tokio::runtime::Handle::current().block_on(Fetch::scope(fetch, pull))
    };
    drop(lock);
    release_model_lock(model);
    result
}

/// [`pull_serialized`] without the in-process lock, so `llmman resolve`
/// enforces `[verify]` as `llmman pull` does. Returns the verdicts' notices.
pub(crate) async fn pull_checked(
    store_path: &std::path::Path,
    model: &str,
    hf_token: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    pull_unexplained(store_path, model, hf_token)
        .await
        .map_err(|e| crate::shortnames::explain_missing(model, e))
}

/// [`pull_checked`] with the source's own words for a miss.
async fn pull_unexplained(
    store_path: &std::path::Path,
    model: &str,
    hf_token: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    if let Some((store, desc)) = stored(store_path, model) {
        return check_usable(store_path, model, &store, &desc);
    }
    let source = crate::hf::classify(model).await;
    fetch_model(store_path, model, &source, hf_token, None).await
}

/// `model` as the store holds it, unless it has to be pulled again: a stale
/// Hugging Face model (skipped GGUF as primary) is not served.
fn stored(
    store_path: &std::path::Path,
    model: &str,
) -> Option<(OciStore, crate::storage::oci::Descriptor)> {
    let store = OciStore::open(store_path).ok()?;
    let desc = store.find(model).ok()?;
    let stale = crate::hf::pull::is_stale_stored_model(store_path, model, &desc.digest);
    (!stale).then_some((store, desc))
}

/// Checks a model already in the store, which is not the same as trusted or
/// valid: it may predate the policy, have come in under `warn`, or have been
/// stored before import-time split GGUF validation existed. An in-memory
/// policy lookup when nothing is configured.
fn check_usable(
    store_path: &std::path::Path,
    model: &str,
    store: &OciStore,
    desc: &crate::storage::oci::Descriptor,
) -> anyhow::Result<Vec<String>> {
    let notices = check_stored(store_path, model, &desc.digest)?;
    // A failure here never removes the reference: it may be a locally
    // built/imported copy or fail on a transient I/O error (matching
    // `verify_layers_found`).
    validate_pulled_gguf_splits(store, store_path, desc)?;
    Ok(notices)
}

/// Pulls `model` from `source`, its [`crate::hf::classify`]. `replaces` is the
/// digest of the stored version this is an update of. The reference is written
/// last, so a pull that fails or is refused leaves it as it was.
async fn fetch_model(
    store_path: &std::path::Path,
    model: &str,
    source: &crate::hf::ClassifiedRef,
    hf_token: Option<&str>,
    replaces: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    match source {
        crate::hf::ClassifiedRef::Hf(reference) => {
            // classify routes by a live /v2/ probe, which fails
            // *open* into this branch — and this branch applies
            // no policy. So a reference the policy covers must
            // not be pulled here just because the probe could
            // not reach the registry.
            if crate::verify::is_registry_reference(model) && crate::verify::is_enabled_for(model)?
            {
                return Err(anyhow!(concat!(
                    "is covered by a signature policy but could not be confirmed ",
                    "to be an OCI registry (the /v2/ probe failed); refusing to ",
                    "pull it as a HuggingFace repository unchecked",
                ))
                .context(model.to_string()));
            }
            checked_source_pull(
                model,
                crate::hf::pull::pull(reference, store_path, model, hf_token, replaces),
            )
            .await
        }
        crate::hf::ClassifiedRef::Source(reference) => {
            checked_source_pull(
                model,
                crate::sources::pull(reference, store_path, model, replaces),
            )
            .await
        }
        crate::hf::ClassifiedRef::Other(normalized) => {
            pull_registry(store_path, model, normalized, replaces)
        }
    }
}

/// [`fetch_model`] of a registry's `normalized` reference.
fn pull_registry(
    store_path: &std::path::Path,
    model: &str,
    normalized: &str,
    replaces: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    let layout_dir = store_path
        .to_str()
        .ok_or_else(|| anyhow!("store path is not valid UTF-8"))?;
    // Checked before a single layer is fetched, so a model the policy will
    // reject costs one manifest lookup instead of a multi-gigabyte download...
    let guard = crate::verify::PullGuard::check(normalized)?;
    let fetched = crate::ffi::fetch(ffi_pull_ref(model, normalized), layout_dir)?;
    // ...and confirmed afterwards against what actually landed, so a tag
    // repointed mid-pull can't slip past the check that just passed. The
    // notices are relayed to the client rather than logged here: this runs in
    // the daemon, whose stderr is a log file nobody is watching.
    let notices = guard.confirm(&fetched.digest)?;
    let store = OciStore::open(store_path)?;
    validate_pulled_gguf_splits(&store, store_path, &fetched)?;
    match replaces {
        Some(replaces) => store.tag_update(fetched, normalized, replaces)?,
        None => store.tag(fetched, normalized)?,
    }
    Ok(notices)
}

/// Runs `pull` of a source with no signature once `[verify] sources` has
/// allowed it. The notices go back to the caller.
async fn checked_source_pull(
    model: &str,
    pull: impl std::future::Future<Output = anyhow::Result<()>>,
) -> anyhow::Result<Vec<String>> {
    let notices = crate::verify::check_source(model)?;
    pull.await?;
    Ok(notices)
}

/// Validates split GGUF shards for a stored or freshly pulled OCI image
/// manifest, while skipping multi-manifest OCI indexes and Docker manifest
/// lists that carry no `config`/`layers` (stored as-is by
/// `go-shim/backend_docker.go`).
fn validate_pulled_gguf_splits(
    store: &OciStore,
    store_path: &std::path::Path,
    stored: &crate::storage::oci::Descriptor,
) -> anyhow::Result<()> {
    if stored.is_manifest_index() {
        return Ok(());
    }
    let manifest = store.read_manifest(&stored.digest)?;
    crate::modelpack::validate_stored_gguf_splits(store_path, &manifest)
}

/// A failed on-demand pull as the caller sees it: a 404 when the source says
/// the model does not exist (not an outage, and not worth retrying), with the
/// source's words after the name since a registry cannot tell a missing
/// repository from a private one; any other failure is a 500.
fn pull_failure(requested: &str, e: anyhow::Error) -> AppError {
    if crate::storage::oci::is_source_not_found(&e) {
        // Already `shortnames::explain_missing`'s message.
        if format!("{e}").starts_with(crate::shortnames::NOT_FOUND_PREFIX) {
            return AppError(e, StatusCode::NOT_FOUND);
        }
        return AppError(
            anyhow!("model '{requested}' not found: {e:#}"),
            StatusCode::NOT_FOUND,
        );
    }
    AppError::from(e.context("pull failed"))
}

/// Applies `[verify]` as it is now to a model already in the store: to its
/// source, or to the signature of a registry's.
fn check_stored(
    store_path: &std::path::Path,
    model: &str,
    digest: &str,
) -> anyhow::Result<Vec<String>> {
    if !crate::verify::is_registry_reference(model) {
        crate::verify::check_source(model)
    } else if crate::verify::is_enabled_for(model)? {
        verify_stored(store_path, model, digest)
    } else {
        Ok(Vec::new())
    }
}

/// Re-checks an already-stored model against the current policy, using
/// the digest held rather than re-resolving the tag. Callers must have
/// established `is_registry_reference` first.
fn verify_stored(
    store_path: &std::path::Path,
    model: &str,
    digest: &str,
) -> anyhow::Result<Vec<String>> {
    debug_assert!(crate::verify::is_registry_reference(model));
    match crate::verify::check(model, Some(digest)) {
        Ok(verdict) => Ok(verdict.notices),
        // Only a verdict *against* this copy removes it. An unreachable
        // registry is not that: refusing to serve is right, deleting a
        // model that may well be correctly signed because the network
        // blinked is not — least of all for an air-gapped deployment,
        // which is who runs `enforce` in the first place.
        Err(e) if crate::verify::is_indeterminate(&e) => Err(e),
        Err(e) => Err(reject_stored(store_path, model, digest, e)),
    }
}

/// Re-hashes the stored manifest, config and layer blobs of `desc`,
/// the descriptor the caller resolved for `reference`, under the
/// `[verify] layers` mode (see `verify::verify_layers`). The caller
/// does the one `OciStore::find`; this function never finds again, so
/// the manifest checked here is the manifest the load then opens. The
/// mode is resolved first, so every caller, `llmman resolve` of a
/// cached HF model included, loads the policy here and an unparsable
/// `LLMMAN_VERIFY` or `LLMMAN_VERIFY_LAYERS` fails there as it does in
/// the daemon. Blocking: it reads every stored blob of the model, so
/// run it off the async executor. Unlike `verify_stored`, a mismatch
/// never removes the reference: the blob may be the operator's only copy.
///
/// Returns the reference the caller must load alongside the notices:
/// `reference` pinned to `desc`'s digest (see `verify::pinned_reference`),
/// under `off` as well, so the load cannot resolve a tag repointed since
/// the find. An absolute path or a URI cannot carry a digest
/// (`split_ref_digest`), so it comes back as given and is loaded by
/// name: a pointer rewritten between the find and the load is not
/// caught for that reference class. `modelpack::resolve_model` and
/// `resolve_model_tree` use their reference only for `OciStore::find`
/// and error text, so the pinned spelling changes which manifest they
/// load and nothing else.
pub(crate) fn verify_layers_found(
    store_path: &std::path::Path,
    reference: &str,
    desc: &crate::storage::oci::Descriptor,
) -> anyhow::Result<(String, Vec<String>)> {
    let mode = crate::verify::layers_mode()?;
    let notices = if mode == crate::verify::Mode::Off {
        Vec::new()
    } else {
        let store = OciStore::open(store_path)?;
        crate::verify::verify_layers(mode, &store, reference, desc)?
    };
    Ok((crate::verify::pinned_reference(reference, desc), notices))
}

/// Drops a reference the policy or validation refused only if it still names
/// `expected_digest`, so a later pull cannot find the rejected manifest
/// present while a concurrent retag/copy to a different digest is preserved;
/// blobs are left to the GC sweep. A failed removal is reported alongside the
/// rejection rather than swallowed — the store then holds something this
/// daemon won't serve.
fn reject_stored(
    store_path: &std::path::Path,
    reference: &str,
    expected_digest: &str,
    cause: anyhow::Error,
) -> anyhow::Error {
    match OciStore::open(store_path).and_then(|s| s.remove_if_digest(reference, expected_digest)) {
        Ok(_) => cause,
        Err(e) => cause.context(format!(
            "could not remove the rejected model {reference} from the store ({e:#}); \
             it will keep being refused, but `llmman rm {reference}` is needed to clear it"
        )),
    }
}

/// Resolve a user-supplied model ref to the canonical reference stored in
/// the OCI index (e.g. "hf.co/repo" → "hf.co/repo:latest"). No-ops before
/// the model is pulled — `ensure_model` also runs `default_tag` up front
/// to cover that gap.
fn canonical_ref(store_path: &std::path::Path, model_ref: &str) -> String {
    let Ok(store) = crate::storage::OciStore::open(store_path) else {
        return model_ref.to_owned();
    };
    let Ok(desc) = store.find(model_ref) else {
        return model_ref.to_owned();
    };
    desc.annotations
        .as_ref()
        .and_then(|a| a.get("org.opencontainers.image.ref.name"))
        .cloned()
        .unwrap_or_else(|| model_ref.to_owned())
}

/// The key `running` holds `model_ref` under, resolved the way
/// [`ensure_model`] resolves one before its own `running.insert`. For
/// reading an already-loaded model's entry; starting one goes through
/// [`ensure_model`] and its load lock.
///
/// Best-effort: a spelling that does not resolve is returned unchanged,
/// so the lookup finds nothing rather than the wrong model.
fn running_key(state: &AppState, model_ref: &str) -> String {
    if let Some(m) = state.0.mounted.find(model_ref) {
        return m.name.clone();
    }
    let resolved = crate::shortnames::resolve(model_ref).unwrap_or_else(|_| model_ref.to_string());
    canonical_ref(&state.0.store_path, &crate::storage::default_tag(&resolved))
}

/// The load-lock key for `model`: one string for every spelling of the
/// same model, independent of what the store holds. `ensure_model` and
/// `unload_model` both lock on it, so an unload arriving during a first
/// load waits for that load rather than passing it.
///
/// Deliberately stops short of `canonical_ref`. That step reads the store,
/// and the store changes underneath a first load: before the pull it has
/// nothing and returns the tagged spelling, after it it returns whatever
/// reference the pull recorded. A lock key that moved with it would let a
/// caller resolving in that window take a different lock from the loader
/// still holding the old one. `default_tag` alone is stable, and already
/// folds the tagless and `:latest` spellings together.
///
/// A `@digest` suffix is dropped from the key, and only from the key: the
/// reference the store is asked about keeps it, so `find` can match it by
/// content. `default_tag` sees the `:` inside `sha256:…` as a tag and
/// leaves such a reference alone, so `m@sha256:…` and `m:latest` for one
/// stored model took two locks and could both load. Which tag the content
/// sits under is the store's to say, so for a digest reference the store
/// is read once here, before the lock (`stored_tag_for_digest`): content
/// stored as `m:v9` locks as `m:v9`, alongside a load of that tag, and
/// content the store lacks, or holds only under a digest-named entry of
/// its own, folds onto `:latest`. That is the one read of the store this
/// key allows itself, and a pull by digest does not move it: what such a
/// pull writes is a digest-named entry, which folds the same way as the
/// nothing there before. A pull by tag landing the same content while a
/// load of its digest is in flight does move it; the load that then
/// takes the other lock pulls the same bytes again and, on finding the
/// process the first started (`check_running_by_digest`), uses that.
///
/// A provider-routed reference comes back untouched, as `ensure_model`
/// returns it before any of this applies. Nothing observable depends on
/// that today, since a remote target never enters `running`.
fn load_identity(
    store_path: &std::path::Path,
    model: &str,
) -> Result<String, crate::shortnames::InvalidReference> {
    if crate::providers::is_remote_ref(model) {
        return Ok(model.to_string());
    }
    let resolved = crate::shortnames::resolve(model)?;
    let (without_digest, digest) = crate::storage::split_ref_digest(&resolved);
    if digest.is_some() {
        if let Some(tag) = stored_tag_for_digest(store_path, &resolved) {
            return Ok(tag);
        }
    }
    Ok(crate::storage::default_tag(without_digest))
}

/// The tag the store holds `reference`'s content under, for a reference
/// carrying a digest: `m:v9` for `m@sha256:…` stored as `m:v9`. `None`
/// otherwise: no digest, nothing stored, or stored only as the
/// digest-named entry a pull by digest records. See `load_identity` for
/// what the distinction is for.
fn stored_tag_for_digest(store_path: &std::path::Path, reference: &str) -> Option<String> {
    crate::storage::split_ref_digest(reference).1?;
    let desc = OciStore::open(store_path).ok()?.find(reference).ok()?;
    let stored = desc
        .annotations
        .as_ref()?
        .get("org.opencontainers.image.ref.name")?;
    crate::storage::split_ref_digest(stored)
        .1
        .is_none()
        .then(|| crate::storage::default_tag(stored))
}

/// Drops `model` from `running`, or reports a 404 when llmman has no such
/// model at all.
///
/// Ollama answers an unload with a plain success for a model it holds but
/// has not loaded, and 404s only for one it has never pulled (checked
/// against ollama 0.32.6). The local store is what separates those two
/// cases here. A model removed from the store while still loaded stays
/// unloadable, since the `running` entry is authoritative and is consulted
/// first: by its key, and by the digest it records when the key cannot be
/// had from the store any more.
async fn unload_model(state: &AppState, model: &str) -> Result<(), AppError> {
    let mounted = state.0.mounted.find(model);
    let lock_key = match mounted {
        Some(m) => m.name.clone(),
        None => load_identity(&state.0.store_path, model).map_err(AppError::bad_request)?,
    };
    let _guard = acquire_load_lock(&lock_key).await;
    // Only now, with any load of this model excluded: the running key is
    // the store's spelling, which a load in flight may just have changed.
    // Resolved from the reference with its `@digest` kept, the two steps
    // `ensure_model` takes before its own `canonical_ref`, and not from
    // the lock key: that has folded the digest onto `:latest`, which is
    // not where the store holds a model tagged otherwise.
    let canonical = if mounted.is_some() || crate::providers::is_remote_ref(model) {
        lock_key
    } else {
        let resolved = crate::shortnames::resolve(model).map_err(AppError::bad_request)?;
        canonical_ref(&state.0.store_path, &crate::storage::default_tag(&resolved))
    };
    let unloaded = {
        let mut mgr = state.0.manager.lock().await;
        take_reserved(state, &mut mgr, &canonical)
    };
    if let Some(unloaded) = unloaded {
        metrics::record_model_unload(&canonical, UnloadReason::Requested);
        stop_all(state, vec![unloaded]).await?;
        return Ok(());
    }
    // Nothing was loaded under that key. A provider-routed model never is,
    // and is absent from the store by definition, so naming one is not the
    // 404 case. Nor is a mounted directory.
    if mounted.is_some() || crate::providers::is_remote_ref(model) {
        return Ok(());
    }
    // The key may not be the one the content runs under. The store may
    // have lost the tag since the load (`rm` on a loaded model), so that
    // `canonical_ref` handed the reference back as given, digest and all;
    // or the content may run under the digest-named key a load by digest
    // registered (see `check_running_by_digest`) while this spelling is
    // the tag. Either way the digest names the content, from the
    // reference itself or from the store's entry for it, and each
    // `running` entry records its own, so the one with that digest in
    // the same repository is it, the spelled tag first when several hold
    // it.
    let stored = OciStore::open(&state.0.store_path)?.find(&canonical).ok();
    let (base, digest) = crate::storage::split_ref_digest(&canonical);
    let digest = digest
        .map(str::to_owned)
        .or_else(|| stored.as_ref().map(|d| d.digest.clone()));
    if let Some(digest) = digest {
        let spelled = crate::storage::default_tag(base);
        let mut mgr = state.0.manager.lock().await;
        let key = mgr
            .running
            .iter()
            .filter(|(key, m)| {
                m.digest.eq_ignore_ascii_case(&digest)
                    && crate::storage::repo_name(key) == crate::storage::repo_name(base)
            })
            .map(|(key, _)| key.clone())
            .min_by_key(|key| *key != spelled);
        if let Some(unloaded) = key.and_then(|key| take_reserved(state, &mut mgr, &key)) {
            drop(mgr);
            stop_all(state, vec![unloaded]).await?;
            return Ok(());
        }
    }
    if stored.is_none() {
        return Err(AppError(
            anyhow!("model '{model}' not found"),
            StatusCode::NOT_FOUND,
        ));
    }
    Ok(())
}

/// Forwards an Ollama request to a peer as-is, so `keep_alive` and a
/// load-only request apply where the model runs.
///
/// A hybrid pair goes as the half already chosen here (`model`), so the
/// peer serves it rather than routing the pair again without the pin.
async fn forward_ollama<T: Serialize>(
    state: &AppState,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    req: &T,
    model: &str,
    guard: ActivityGuard,
) -> Result<Response, AppError> {
    let mut req = serde_json::to_value(req).context("re-serialize Ollama request")?;
    if req["model"]
        .as_str()
        .is_some_and(crate::hybrid::is_hybrid_ref)
    {
        req["model"] = serde_json::Value::String(model.to_string());
    }
    let body = Bytes::from(serde_json::to_vec(&req).context("re-serialize Ollama request")?);
    let activity = begin_activity(guard, None).await;
    proxy(&state.0.client, target, route, headers, body, activity).await
}

/// [`unload_model`] here and on every peer. A peer that had it makes
/// the local answer moot, including a 404 for a model never pulled here.
async fn unload_everywhere(
    state: &AppState,
    model: &str,
    headers: &HeaderMap,
) -> Result<(), AppError> {
    state.0.pool.cancel_start(&running_key(state, model));
    let local = unload_model(state, model).await;
    if aggregation::unload(state, model, headers).await {
        return Ok(());
    }
    local
}

/// Is `model_ref` already running and alive? See `ModelProcess::is_alive`.
/// If so, claims it (`in_flight += 1`, under the same lock as the
/// liveness check) and returns the same [`ActivityGuard`] `ensure_model`
/// itself would, so eviction can never see this model as idle, and the
/// claim always has an owner, from this moment until the caller's own
/// `begin_activity`/`refresh_activity` takes over.
async fn check_running(state: &AppState, model_ref: &str) -> Option<(u16, ActivityGuard)> {
    check_running_for(state, model_ref, None, &mut None).await
}

/// [`check_running`] for a request with a `num_ctx`: a model loaded with
/// another window, or being retired, is not reused (see
/// [`retire_for_context`]). A claim ends `waiting` under the same lock, so the
/// queue rule never counts the request twice.
async fn check_running_for(
    state: &AppState,
    model_ref: &str,
    ctx: Option<u32>,
    waiting: &mut Option<hybrid::Waiting>,
) -> Option<(u16, ActivityGuard)> {
    let mut mgr = state.0.manager.lock().await;
    if let Some(m) = mgr.running.get_mut(model_ref) {
        if m.process.is_alive() {
            if m.needs_context(ctx) || m.retiring.load(std::sync::atomic::Ordering::SeqCst) {
                return None;
            }
            m.in_flight += 1;
            drop(waiting.take());
            return Some((
                m.port,
                ActivityGuard::for_runner(state, model_ref, m.runner_id),
            ));
        }
        if m.process.cleanup_unconfirmed() {
            return None;
        }
        eprintln!(
            "[llmman] {model_ref} was marked running on port {} but its process has exited — reloading",
            m.port
        );
        mgr.running.remove(model_ref);
        metrics::record_model_unload(model_ref, UnloadReason::Crashed);
    }
    None
}

/// The running entry in `model_ref`'s repository with manifest `digest`: how
/// a tag finds a model loaded by digest. See [`check_running_by_digest`].
fn running_by_digest<'a>(
    running: &'a HashMap<String, RunningModel>,
    model_ref: &str,
    digest: &str,
) -> Option<(&'a String, &'a RunningModel)> {
    let repo = crate::storage::repo_name(model_ref);
    running.iter().find(|(key, m)| {
        !digest.is_empty()
            && crate::storage::repo_name(key) == repo
            && m.digest.eq_ignore_ascii_case(digest)
    })
}

/// Refuses a load while `model_ref`'s earlier container could not be
/// confirmed gone: replacing its entry would orphan it.
async fn refuse_unconfirmed(
    state: &AppState,
    model_ref: &str,
    digest: &str,
) -> Result<(), AppError> {
    let mgr = state.0.manager.lock().await;
    let stuck = mgr
        .running
        .get(model_ref)
        .or_else(|| running_by_digest(&mgr.running, model_ref, digest).map(|(_, m)| m))
        .is_some_and(|m| m.process.cleanup_unconfirmed());
    if stuck {
        return Err(AppError::status(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("the previous {model_ref} container could not be stopped yet"),
        ));
    }
    Ok(())
}

/// `check_running` by content rather than by key: the entry in
/// `model_ref`'s repository whose manifest digest is `digest`, claimed
/// the same way, with its own key returned so the caller answers under
/// the name the process is registered by.
///
/// The order this is for: from an empty store, a load by digest takes
/// the shared lock first (see `load_identity`), pulls, and registers
/// under the digest-named reference that pull records; the load by tag
/// waiting on the lock then wakes with its own key, finds nothing under
/// it, pulls the same manifest again under the tag, and without this
/// would start a second server for content already served. The other
/// order, tag first, is what `load_identity` settles by reading the
/// store before the lock.
async fn check_running_by_digest(
    state: &AppState,
    model_ref: &str,
    digest: &str,
    ctx: Option<u32>,
    waiting: &mut Option<hybrid::Waiting>,
) -> Option<(String, u16, ActivityGuard)> {
    let (mut mgr, key) = loop {
        let mgr = state.0.manager.lock().await;
        let (key, m) = running_by_digest(&mgr.running, model_ref, digest)?;
        let key = key.clone();
        // Its own tag has moved on, and requests for that one wait until this
        // runner is idle and gone (`refresh::retire_replaced`): so does this.
        let replaced = m.retiring.load(std::sync::atomic::Ordering::SeqCst)
            && OciStore::open(&state.0.store_path)
                .and_then(|s| s.find(&key))
                .is_ok_and(|d| !d.digest.eq_ignore_ascii_case(digest));
        if !replaced {
            break (mgr, key);
        }
        drop(mgr);
        sleep(Duration::from_millis(100)).await;
    };
    let m = mgr.running.get_mut(&key)?;
    if !m.process.is_alive() {
        if m.process.cleanup_unconfirmed() {
            return None;
        }
        eprintln!(
            "[llmman] {key} was marked running on port {} but its process has exited — reloading",
            m.port
        );
        mgr.running.remove(&key);
        return None;
    }
    // Joins any other retiring model: this name does not hold the retirer's
    // lock, and declining would load a second copy beside it.
    if m.needs_context(ctx) {
        return None;
    }
    m.in_flight += 1;
    drop(waiting.take());
    let port = m.port;
    let guard = ActivityGuard::for_runner(state, &key, m.runner_id);
    Some((key, port, guard))
}

/// A model taken out of `running`, with its slot reserved until its
/// backend has stopped.
type Unloaded = (String, RunningModel, PendingLoadGuard);

/// Removes `key` from `running` and reserves its slot under the same lock,
/// so a concurrent load cannot count the slot as free while the backend
/// still holds its memory.
fn take_reserved(state: &AppState, mgr: &mut ModelManager, key: &str) -> Option<Unloaded> {
    let running = mgr.running.remove(key)?;
    let slot = PendingLoadGuard::reserve(state, mgr);
    Some((key.to_owned(), running, slot))
}

/// Stops `running`'s backend. If it cannot be confirmed gone, the model
/// goes back into `running`, so its slot stays taken and a later unload,
/// eviction or the daemon's exit stops it again.
async fn stop_or_restore(
    state: &AppState,
    key: String,
    mut running: RunningModel,
) -> anyhow::Result<()> {
    let stopped = running.process.stop_and_wait().await;
    if let Err(e) = &stopped {
        eprintln!("[llmman] {key}: {e:#}");
        state
            .0
            .manager
            .lock()
            .await
            .running
            .entry(key)
            .or_insert(running);
    }
    stopped
}

/// Stops each of `models`' backends at once and waits until every one is
/// gone, so a model that has left `running` is not still holding memory
/// when its unloader returns. Fails if any could not be stopped.
async fn stop_all(state: &AppState, models: Vec<Unloaded>) -> Result<(), AppError> {
    let results =
        futures::future::join_all(models.into_iter().map(|(key, running, slot)| async move {
            let _slot = slot;
            let stopped = stop_or_restore(state, key.clone(), running).await;
            stopped.map_err(|e| anyhow!("{key}: {e:#}"))
        }))
        .await;
    match results.into_iter().find_map(Result::err) {
        Some(e) => Err(AppError::status(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("could not stop {e:#}"),
        )),
        None => Ok(()),
    }
}

/// Evicts every currently-running model other than `model_ref` that
/// isn't actively serving a request, waiting for each to fully exit (see
/// `ModelProcess::stop_and_wait`'s own doc comment) so its VRAM is
/// actually freed before returning — mirrors Ollama's own OOM fallback of
/// evicting every other loaded model and retrying once
/// (`server/sched.go`). Skips any model with `in_flight > 0`, same as
/// `reap_idle_models_once`'s own safety check — freeing memory for a new
/// load should never mean killing a request that had already begun.
/// Returns `true` if anything was evicted, so a caller only gained by
/// this knows whether retrying is actually worth it.
async fn evict_other_models(state: &AppState, model_ref: &str) -> bool {
    let (evicted, _) = take_idle(state, model_ref, |_| true, UnloadReason::Oom, false).await;
    let mut any = false;
    for (name, running) in evicted {
        eprintln!("[llmman] evicting {name} to free memory before retrying {model_ref}");
        any |= stop_or_restore(state, name, running).await.is_ok();
    }
    any
}

/// Removes from `running` every model but `model_ref` that `pick` selects
/// and no request is using, recording each unload as `reason`. The caller
/// stops them (see `ModelProcess::stop_and_wait`) to free their memory.
/// With `reserve`, a slot freed this way is reserved for `model_ref`'s load
/// under the same lock, as `retire_for_context` does.
async fn take_idle(
    state: &AppState,
    model_ref: &str,
    pick: impl Fn(&RunningModel) -> bool,
    reason: UnloadReason,
    reserve: bool,
) -> (Vec<(String, RunningModel)>, Option<PendingLoadGuard>) {
    let mut mgr = state.0.manager.lock().await;
    let keys: Vec<String> = mgr
        .running
        .iter()
        .filter(|(k, m)| k.as_str() != model_ref && m.in_flight == 0 && pick(m))
        .map(|(k, _)| k.clone())
        .collect();
    let mut taken = Vec::with_capacity(keys.len());
    for key in keys {
        if let Some(running) = mgr.running.remove(&key) {
            metrics::record_model_unload(&key, reason);
            taken.push((key, running));
        }
    }
    let slot = (reserve && !taken.is_empty()).then(|| PendingLoadGuard::reserve(state, &mut mgr));
    (taken, slot)
}

/// Marks a model as retiring while it lives, and clears the mark on drop, so
/// a request that gives up waiting does not leave the model turned away.
struct RetireMark(Arc<std::sync::atomic::AtomicBool>);

impl RetireMark {
    fn new(flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(flag)
    }
}

impl Drop for RetireMark {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Unloads `model_ref` if it is loaded with a window other than `ctx` (a
/// request's `num_ctx`), once the requests it is serving finish, as Ollama's
/// scheduler does. While waiting the model is marked and takes no new
/// requests, which wait for the load behind the caller's lock; otherwise
/// steady traffic could keep it busy forever. The wait is unbounded but
/// cancel-safe: the lock, queue slot and mark are all RAII.
///
/// Only the entry under `model_ref` is retired, as that name's load lock is
/// the one held; the same content under another name is left running.
///
/// Returns the freed slot, reserved for the replacement under the lock that
/// removes the model (as eviction does), so another model's load cannot
/// take it while the old backend stops. `None` when nothing was unloaded.
async fn retire_for_context(
    state: &AppState,
    model_ref: &str,
    ctx: Option<u32>,
) -> Option<PendingLoadGuard> {
    let want = ctx?;
    let mut mark = None;
    loop {
        let mut mgr = state.0.manager.lock().await;
        let model = mgr.running.get(model_ref)?;
        if !model.needs_context(ctx) {
            return None;
        }
        if model.in_flight > 0 {
            mark.get_or_insert_with(|| RetireMark::new(model.retiring.clone()));
            drop(mgr);
            sleep(Duration::from_millis(100)).await;
            continue;
        }
        let mut retired = mgr.running.remove(model_ref)?;
        let reserved = PendingLoadGuard::reserve(state, &mut mgr);
        metrics::record_model_unload(model_ref, UnloadReason::Reloaded);
        drop(mgr);
        eprintln!(
            "[llmman] {model_ref} is loaded with a context of {}; unloading it to load it with {}",
            retired
                .context_window
                .map_or_else(|| "an unknown size".to_string(), |n| n.to_string()),
            effective_ctx(want, retired.trained_ctx),
        );
        let _ = retired.process.stop_and_wait().await;
        return Some(reserved);
    }
}

/// Releases a `pending_loads` reservation on drop — see
/// [`enforce_max_loaded_models`]. Mirrors [`ActivityGuard`]'s
/// Drop-can't-be-async workaround.
///
/// Prefer [`PendingLoadGuard::release_into`] on the path that succeeds.
/// Drop can only spawn the decrement, so between a load's
/// `running.insert` and that task running, the model is in `running`
/// *and* still reserved — a window `llmman_models_loading` would report
/// as a load still in progress. Releasing under the same lock as the
/// insert closes it; Drop stays as the release for every path that never
/// inserts.
struct PendingLoadGuard {
    state: AppState,
    armed: bool,
}

impl PendingLoadGuard {
    /// Takes a slot under the manager lock the caller holds.
    fn reserve(state: &AppState, mgr: &mut ModelManager) -> Self {
        mgr.pending_loads += 1;
        Self {
            state: state.clone(),
            armed: true,
        }
    }

    /// Releases the reservation immediately, under a lock the caller
    /// already holds, and disarms so `Drop` doesn't release it twice.
    fn release_into(&mut self, mgr: &mut ModelManager) {
        if !std::mem::take(&mut self.armed) {
            return;
        }
        mgr.pending_loads = mgr.pending_loads.saturating_sub(1);
    }
}

impl std::fmt::Debug for PendingLoadGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingLoadGuard")
            .field("armed", &self.armed)
            .finish()
    }
}

impl Drop for PendingLoadGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let state = self.state.clone();
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        handle.spawn(async move {
            let mut mgr = state.0.manager.lock().await;
            mgr.pending_loads = mgr.pending_loads.saturating_sub(1);
        });
    }
}

/// A loaded-model slot if one is free under `max_loaded` (`0` = unbounded).
/// Taken even then: it is what `llmman_models_loading` counts.
fn reserve_free_slot(
    state: &AppState,
    mgr: &mut ModelManager,
    max_loaded: usize,
) -> Option<PendingLoadGuard> {
    let free = max_loaded == 0 || mgr.running.len() + mgr.pending_loads < max_loaded;
    free.then(|| PendingLoadGuard::reserve(state, mgr))
}

/// What a client reads when `model_ref` cannot load because each of the
/// `busy` models is serving a request. Sorted, so the text does not change
/// with the map's order.
fn every_model_busy_error<'a>(
    model_ref: &str,
    max_loaded: usize,
    busy: impl Iterator<Item = &'a String>,
) -> String {
    let mut busy: Vec<&str> = busy.map(String::as_str).collect();
    busy.sort_unstable();
    let (are, done) = match busy.len() {
        1 => ("is", "it is"),
        _ => ("are", "one of them is"),
    };
    format!(
        "cannot load {model_ref} now: LLMMAN_MAX_LOADED_MODELS is {max_loaded} and {} {are} busy. \
         Try again when {done} done, or raise the limit.",
        busy.join(", ")
    )
}

/// Reserves a loaded-model slot for a brand-new load, enforcing
/// `LLMMAN_MAX_LOADED_MODELS` (`0` = unbounded). Counts
/// `running.len() + pending_loads`, holding the reservation until the
/// caller's load finishes — closes a race where two concurrent loads of
/// different models could both pass a plain `running.len()` check.
///
/// At the cap, evicts the least-recently-active idle model — reserving
/// this caller's own slot in the same locked step as removing it, so a
/// concurrent caller can't steal that room while the eviction's
/// `stop_and_wait` is still in flight. If the cap is only exceeded by
/// other reservations (not real running models), waits for one to
/// resolve instead of evicting a fine model. Returns 503 if nothing can
/// be freed.
async fn enforce_max_loaded_models(
    state: &AppState,
    model_ref: &str,
    max_loaded: usize,
) -> Result<PendingLoadGuard, AppError> {
    loop {
        let mut mgr = state.0.manager.lock().await;
        if let Some(slot) = reserve_free_slot(state, &mut mgr, max_loaded) {
            return Ok(slot);
        }
        if mgr.running.len() < max_loaded {
            // Capacity is only used up by other loads' reservations,
            // not real running models — wait for one to resolve rather
            // than evicting a model that's still fine.
            drop(mgr);
            sleep(POLL_INTERVAL).await;
            continue;
        }
        let victim = mgr
            .running
            .iter()
            .filter(|(_, m)| m.in_flight == 0)
            .min_by_key(|(_, m)| m.last_active)
            .map(|(k, _)| k.clone());
        let Some(victim) = victim else {
            return Err(AppError::status(
                StatusCode::SERVICE_UNAVAILABLE,
                every_model_busy_error(model_ref, max_loaded, mgr.running.keys()),
            ));
        };
        // Reserve this caller's own slot atomically with removing the
        // victim, under the same lock — otherwise a concurrent caller
        // could see the room this eviction is about to free and steal
        // it while `stop_and_wait` below is still in flight, briefly
        // running one backend over the configured cap.
        let reserved = PendingLoadGuard::reserve(state, &mut mgr);
        let running = mgr
            .running
            .remove(&victim)
            .expect("victim key was just looked up under this same lock");
        metrics::record_model_unload(&victim, UnloadReason::Evicted);
        drop(mgr); // release the lock before the (possibly slow) stop below
        eprintln!(
            "[llmman] evicting {victim} to free a loaded-model slot (LLMMAN_MAX_LOADED_MODELS={max_loaded})"
        );
        if stop_or_restore(state, victim.clone(), running)
            .await
            .is_err()
        {
            return Err(AppError::status(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("could not stop {victim} to free a loaded-model slot — try again"),
            ));
        }
        return Ok(reserved);
    }
}

/// Ollama's own `ErrMaxQueue` message text (`server/sched.go`), reused
/// verbatim so clients matching on it see the same thing from llmman.
const MAX_QUEUE_ERROR: &str = "server busy, please try again.  maximum pending requests exceeded";

/// How many callers are currently past `ensure_model`'s own already-
/// loaded fast path at once — admission control for `LLMMAN_MAX_QUEUE`,
/// mirroring Ollama's `pendingReqCh`. Released the moment `ensure_model`
/// returns (same point Ollama's own channel slot frees, not once
/// generation finishes).
static PENDING_REQUESTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// RAII admission guard for whichever counter admitted it (real callers
/// always get [`PENDING_REQUESTS`] via [`try_admit`]; tests can use
/// their own dedicated `static`, via [`try_admit_against`], to stay
/// isolated from other parallel tests).
struct QueueGuard(&'static std::sync::atomic::AtomicUsize);

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Admits one more caller past `max_queue` against `counter`, or rejects
/// with a 503 carrying [`MAX_QUEUE_ERROR`]. `0` is treated as `1`: it
/// matches Ollama's own `make(chan T, 0)` unbuffered `pendingReqCh`,
/// which still hands a request directly to its always-listening
/// consumer goroutine rather than rejecting every single one outright
/// — a one-in-flight-at-a-time cap is the closest llmman gets to that
/// same direct handoff, having no consumer-goroutine equivalent of its
/// own. Not "unbounded" either way. `try_update` (not a plain
/// increment-then-check) so rejected callers never inflate the counter.
fn try_admit_against(
    counter: &'static std::sync::atomic::AtomicUsize,
    max_queue: usize,
) -> Result<QueueGuard, AppError> {
    let cap = max_queue.max(1);
    let admitted = counter
        .try_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |n| (n < cap).then_some(n + 1),
        )
        .is_ok();
    if admitted {
        Ok(QueueGuard(counter))
    } else {
        Err(AppError::status(
            StatusCode::SERVICE_UNAVAILABLE,
            MAX_QUEUE_ERROR,
        ))
    }
}

fn try_admit(max_queue: usize) -> Result<QueueGuard, AppError> {
    // Counted here rather than in `try_admit_against`, which the tests
    // drive against a counter of their own — a rejection there is a test
    // fixture, not a saturated daemon.
    let admitted = try_admit_against(&PENDING_REQUESTS, max_queue);
    if admitted.is_err() {
        metrics::record_scheduling_rejection();
        inference::note_rejected();
    }
    admitted
}

// ---------------------------------------------------------------------------
// Request target: a local backend, a peer daemon, or a remote provider
// ---------------------------------------------------------------------------

/// Where a resolved request is actually sent.
///
/// Until provider routing existed this was a bare `u16`: every backend
/// was a `llama-server`/vllm/mlx child on loopback, so a port was the
/// whole of "where does this go". [`Target::Remote`] is the same idea for
/// a request that leaves the machine — see [`crate::providers`] for which
/// providers qualify — and [`Target::Peer`] for another `llmman serve`.
///
/// Requests are *routed* through, never redirected away from, this
/// daemon: a provider-backed integration still talks to `llmman serve`
/// exactly as a locally-served one does, and every surface, keep-alive
/// guard and model-name rewrite below behaves the same either way.
#[derive(Clone, Debug)]
enum Target {
    /// A locally spawned backend listening on loopback.
    Local(u16),
    /// Another `llmman serve`; speaks our dialect, so not `is_remote`.
    Peer(Arc<PeerTarget>),
    /// A remote provider's API, in whichever [`Wire`] it speaks.
    Remote(Arc<RemoteTarget>),
}

/// A peer daemon and the key to present to it (`Inner::peer_key`).
/// `Debug` is hand-written for the same reason as [`RemoteTarget`]'s.
struct PeerTarget {
    origin: String,
    api_key: Option<String>,
}

impl std::fmt::Debug for PeerTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerTarget")
            .field("origin", &self.origin)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Everything needed to forward one request to a remote provider,
/// resolved once by [`resolve_remote_target`].
///
/// `Debug` is hand-written rather than derived so that the key cannot
/// reach a log line or an `anyhow` context chain by someone later
/// formatting a `Target`.
struct RemoteTarget {
    /// models.dev provider id, for diagnostics.
    provider: String,
    /// Base URL the wire's route is appended to, without a trailing slash.
    base_url: String,
    /// What is spoken at `base_url`: route, credential header, and
    /// whether a chat completion is translated (see `anthropic`).
    wire: Wire,
    /// The model id as the *provider* knows it — i.e. the incoming
    /// reference with its [`crate::providers::REMOTE_PREFIX`] and
    /// provider segment stripped back off.
    model: String,
    /// The catalog's output ceiling, for a wire that requires
    /// `max_tokens` (see [`upstream_anthropic::DEFAULT_MAX_TOKENS`]).
    max_output: Option<u32>,
    /// The catalog's price, for the usage ledger.
    cost: Option<crate::providers::Cost>,
    /// The credential for this request, or `None` for a provider that
    /// takes none (see `Provider::key_optional`). See
    /// [`resolve_remote_target`] for where it comes from.
    credential: Option<crate::credentials::Resolved>,
    /// How it is attached, and what else the provider wants sent
    /// ([`crate::authscheme`]).
    auth: crate::authscheme::Auth,
    /// The caller's own `x-opencode-session` if it sent one. Populated only
    /// for an opencode-go target (via [`RemoteTarget::adopt_session`]) and
    /// `None` otherwise. When `None` for opencode-go, a stable daemon-wide
    /// id stands in for it in `authorize`.
    session: Option<String>,
}

impl RemoteTarget {
    /// Cohere's compatibility API rejects `stream_options`.
    fn refuses_stream_options(&self) -> bool {
        self.provider == "cohere"
    }

    /// opencode's gateway 5xxs `/v1/responses` for every non-OpenAI model
    /// rather than 404ing it, so a 5xx there means "no such route".
    fn server_errors_on_responses(&self) -> bool {
        self.provider == "opencode"
    }

    /// opencode's Go gateway answers 400 MissingSessionID to a request
    /// without `x-opencode-session`, and asks for an identifying
    /// User-Agent.
    fn sends_opencode_session(&self) -> bool {
        self.provider == "opencode-go"
    }

    /// Takes the caller's `x-opencode-session` for an opencode-go target
    /// only; every other provider keeps `session` as `None`.
    fn adopt_session(&mut self, headers: Option<&HeaderMap>) {
        if self.sends_opencode_session() {
            self.session = client_opencode_session(headers);
        }
    }
}

impl std::fmt::Debug for RemoteTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteTarget")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("wire", &self.wire)
            .field("model", &self.model)
            .field("credential", &self.credential)
            .field("session", &self.session.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl Target {
    /// The absolute URL an OpenAI route maps to for this target.
    ///
    /// `route` is llmman's own internal path (`/v1/chat/completions`);
    /// [`crate::providers::rebase_url`] re-bases it onto a remote
    /// provider's own published version segment, which is not always
    /// `/v1`.
    fn url(&self, route: &str) -> String {
        match self {
            Self::Local(port) => format!("http://127.0.0.1:{port}{route}"),
            Self::Peer(peer) => format!("{}{route}", peer.origin),
            Self::Remote(remote) => crate::providers::rebase_url(&remote.base_url, route),
        }
    }

    /// Attaches this target's credentials to an outgoing request, or for
    /// a peer the hop marker and the peer key: `Authorization: Bearer`
    /// for OpenAI, `x-api-key` plus the API version for Anthropic.
    ///
    /// A no-op for [`Target::Local`]: a loopback `llama-server` has no
    /// auth, which is why nothing below ever forwarded the client's own
    /// `Authorization` header upstream — and must keep not forwarding it,
    /// so a key meant for one provider can never be relayed to another.
    /// A keyless remote target gets no credential header either.
    fn authorize(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            Self::Local(_) => req,
            Self::Peer(peer) => aggregation::hop(req, peer.api_key.as_deref()),
            Self::Remote(remote) => {
                let req = match remote.wire {
                    Wire::OpenAi => req,
                    Wire::Anthropic => req.header("anthropic-version", upstream_anthropic::VERSION),
                };
                let req = remote
                    .auth
                    .apply(remote.wire, req, remote.credential.as_ref());
                if remote.sends_opencode_session() {
                    req.header(
                        OPENCODE_SESSION_HEADER,
                        remote.session.as_deref().unwrap_or(DAEMON_SESSION.as_str()),
                    )
                    .header(reqwest::header::USER_AGENT, UPSTREAM_USER_AGENT)
                } else {
                    req
                }
            }
        }
    }

    /// Sends `req`, which [`Target::authorize`] was applied to. A credential
    /// that signs its requests (AWS SigV4) signs this one here, once its
    /// URL, headers and body are final, because the signature covers
    /// exactly the bytes that go out; every other target sends as before.
    /// What a provider does with it is noted for the hybrid spending cap.
    async fn send(&self, req: reqwest::RequestBuilder) -> anyhow::Result<reqwest::Response> {
        let signer = match self {
            Self::Remote(remote) => remote.credential.as_ref().and_then(|c| c.signer.clone()),
            _ => None,
        };
        let sent = crate::authscheme::send(req, signer.as_deref());
        if !self.is_remote() {
            return sent.await;
        }
        usage::note_sent();
        let answer = sent.await;
        usage::note_answer(&answer);
        answer
    }

    fn is_remote(&self) -> bool {
        matches!(self, Self::Remote(_))
    }

    /// The wire a remote target speaks; `None` for a local backend or a
    /// peer, which speak llmman's own OpenAI dialect.
    fn wire(&self) -> Option<Wire> {
        match self {
            Self::Remote(remote) => Some(remote.wire),
            _ => None,
        }
    }

    /// Whether a chat completion here is translated to the Messages API.
    fn is_anthropic(&self) -> bool {
        self.wire() == Some(Wire::Anthropic)
    }

    /// Names this target for an error message. "inference backend" is
    /// what every failure here said before providers existed, and is
    /// still right for a local one; naming the provider is the whole
    /// difference between "something failed" and "your OpenRouter key is
    /// wrong". Never includes the key.
    fn describe(&self) -> String {
        match self {
            Self::Local(_) => "inference backend".to_string(),
            Self::Peer(peer) => format!("peer {}", peer.origin),
            Self::Remote(remote) => format!("provider {}", remote.provider),
        }
    }
}

/// The one route every typed request in this daemon is sent to: the
/// Ollama and Anthropic surfaces are both translated into an OpenAI chat
/// completion first (see `stream_ollama` / `handle_anthropic_messages`),
/// so `post_chat` never needs any other. A [`Wire::Anthropic`] target
/// gets that completion translated once more in [`send_chat_completion`],
/// the only place the wire is consulted for generation.
const CHAT_COMPLETIONS_ROUTE: &str = "/v1/chat/completions";

const CHAT_INPUT_TOKENS_ROUTE: &str = "/v1/chat/completions/input_tokens";

/// The header opencode's Go gateway routes a conversation by.
const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// The caller's own [`OPENCODE_SESSION_HEADER`], trimmed; `None` when it is
/// absent or empty.
fn client_opencode_session(headers: Option<&HeaderMap>) -> Option<String> {
    headers
        .and_then(|h| h.get(OPENCODE_SESSION_HEADER))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Stands in for a caller's session id: one per daemon run, so the gateway
/// sees a stable id across requests.
static DAEMON_SESSION: LazyLock<String> = LazyLock::new(|| format!("llmman-{}", types::gen_id()));

/// The `User-Agent` llmman identifies itself with to a gateway that asks for one.
const UPSTREAM_USER_AGENT: &str = concat!("llmman/", env!("CARGO_PKG_VERSION"));

/// Extracts the caller's own API key from a request, in either spelling
/// the surfaces below accept: `Authorization: Bearer <key>` (OpenAI) or
/// `x-api-key: <key>` (Anthropic), or `x-goog-api-key: <key>` (Gemini).
///
/// This is what lets provider routing work against a daemon that is
/// *already running* — the common case, since `daemon::ensure_server`
/// reuses a live one, and a daemon started before the user had a provider
/// key exported would otherwise never see one. The key travels per
/// request, from the integration `llmman launch` configured, and is never
/// persisted.
fn client_api_key(headers: Option<&HeaderMap>) -> Option<String> {
    let headers = headers?;
    let usable = |k: &str| {
        let k = k.trim();
        (!k.is_empty() && !crate::providers::is_placeholder_key(k)).then(|| k.to_string())
    };
    let bearer = auth::bearer(headers).and_then(usable);
    // Each candidate is filtered before the choice between them, not
    // after: a client that sends both a placeholder `Authorization` and a
    // real `x-api-key` still has a real key.
    bearer
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .and_then(usable)
        })
        .or_else(|| {
            headers
                .get("x-goog-api-key")
                .and_then(|v| v.to_str().ok())
                .and_then(usable)
        })
}

/// Whether a request was made by a browser on some other site's behalf.
///
/// `cors_layer` keeps such a page from *reading* a response, but not from
/// sending the request: a "simple" POST (`text/plain`, a form encoding)
/// skips the preflight entirely, and these handlers parse the body
/// without consulting `Content-Type`. Any page a user visits could
/// therefore make a loopback daemon spend the provider key in its
/// environment, and never need to see the reply to have cost them money.
///
/// `Sec-Fetch-Site` is what distinguishes them: browsers attach it to
/// every request, `same-origin`/`none` for llmman's own web UI and the
/// address bar, `cross-site`/`same-site` for another page's fetch. A CLI
/// integration sends no such header at all, so this only ever withholds
/// the daemon's own credentials from a browser acting for someone else —
/// a caller that presents its own key is unaffected.
fn is_cross_site(headers: Option<&HeaderMap>) -> bool {
    headers
        .and_then(|h| h.get("sec-fetch-site"))
        .and_then(|v| v.to_str().ok())
        .is_some_and(|site| {
            let site = site.trim();
            site.eq_ignore_ascii_case("cross-site") || site.eq_ignore_ascii_case("same-site")
        })
}

/// Whether this daemon spends its own provider key for this request: the
/// caller authenticated (every request reaching a handler under an
/// enforced `auth::Policy` did), or only the operator can reach the
/// daemon and this is not a browser acting for another site.
fn daemon_key_spendable(state: &AppState, headers: Option<&HeaderMap>) -> bool {
    state.0.auth.enforced() || (crate::daemon::reachable_only_locally() && !is_cross_site(headers))
}

/// The models.dev catalog, as everything in this module reaches it: off
/// the runtime, since the first call fetches (and caches) it while every
/// later one is memoized, and a 502 when that fetch fails — the failure
/// is upstream's, not the caller's.
async fn provider_catalog() -> Result<Arc<crate::providers::Catalog>, AppError> {
    catalog_blocking(crate::providers::catalog).await
}

/// [`provider_catalog`], re-fetched first if `provider` does not list
/// `model` (see [`crate::providers::catalog_listing`]).
async fn provider_catalog_listing(
    provider: &str,
    model: &str,
) -> Result<Arc<crate::providers::Catalog>, AppError> {
    let (provider, model) = (provider.to_string(), model.to_string());
    catalog_blocking(move || crate::providers::catalog_listing(&provider, &model)).await
}

/// Runs a blocking catalog `load` off the runtime.
async fn catalog_blocking(
    load: impl FnOnce() -> anyhow::Result<Arc<crate::providers::Catalog>> + Send + 'static,
) -> Result<Arc<crate::providers::Catalog>, AppError> {
    tokio::task::spawn_blocking(load)
        .await
        .context("provider catalog task panicked")?
        .map_err(|e| AppError(e, StatusCode::BAD_GATEWAY))
}

/// The credential the daemon itself would spend on `provider`, resolved
/// off the runtime: an OAuth login may be refreshed and a key command run.
/// A login that can no longer be used is a 401 saying to log in again;
/// anything else a 500, since the cause is this daemon's own setup.
async fn provider_credential(
    provider: &crate::providers::Provider,
) -> Result<Option<crate::credentials::Resolved>, AppError> {
    let provider = provider.clone();
    tokio::task::spawn_blocking(move || provider.credential())
        .await
        .context("credential task panicked")?
        .map_err(|e| {
            let status = if e.is::<crate::credentials::ReloginRequired>() {
                StatusCode::UNAUTHORIZED
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            AppError(e, status)
        })
}

/// Resolves a [`crate::providers::REMOTE_PREFIX`] reference into a
/// [`Target::Remote`], or `None` for any ordinary local reference.
///
/// The credential is the caller's own key (see [`client_api_key`]) when it
/// sent one, else this daemon's own ([`crate::providers::Provider::credential`]:
/// the provider's variable, a stored login, `llmman.conf`) — so both
/// `llmman launch --provider`, which puts the real key in the integration's
/// requests, and a daemon started with the key already exported or logged
/// in work.
async fn resolve_remote_target(
    state: &AppState,
    model_ref: &str,
    headers: Option<&HeaderMap>,
) -> Result<Option<Target>, AppError> {
    let Some((provider_id, model)) = crate::providers::split_remote_ref(model_ref) else {
        return Ok(None);
    };
    let (provider_id, model) = (provider_id.to_string(), model.to_string());

    let catalog = provider_catalog().await?;

    let provider = catalog.get(&provider_id).ok_or_else(|| {
        AppError(
            crate::providers::unknown_provider_error(&provider_id, &catalog),
            StatusCode::BAD_REQUEST,
        )
    })?;

    // An authenticated caller is the operator. Without keys the daemon's
    // own key is withheld where the caller plainly is not: a bind the
    // network can reach, or a browser acting for another site. That is a
    // blast-radius bound, not authentication — see `daemon_key_spendable`.
    let trusted = daemon_key_spendable(state, headers);
    // A launched agent presents a session token, not a key, because it can
    // switch provider: the key is the one the session registered for this
    // provider, and the token itself is never forwarded (see `sessions`).
    let presented = client_api_key(headers);
    let session = presented.as_deref().filter(|k| sessions::is_token(k));
    let credential = match (presented.as_deref(), session) {
        (Some(_), Some(token)) => sessions::key_for(token, &provider_id)
            .map(|key| crate::credentials::Resolved::from_key(key, "session")),
        (Some(key), None) => Some(crate::credentials::Resolved::from_key(
            key.to_string(),
            "request",
        )),
        (None, _) => None,
    };
    let credential = match credential {
        Some(credential) => Some(credential),
        None if trusted => provider_credential(provider).await?,
        None => None,
    };
    let credential = match credential {
        Some(credential) => Some(credential),
        // A configured provider that takes no key goes up bare.
        None if provider.key_optional => None,
        None => {
            return Err(AppError(
                anyhow!(
                    "no API key for provider {provider_id:?} — {}{}",
                    if session.is_some() {
                        format!(
                            "this llmman launch session holds none for it: {} where you ran \
                             llmman launch, and launch again{}",
                            crate::providers::key_hint(&provider.id, provider.key_env.as_deref()),
                            if crate::daemon::reachable_only_locally() {
                                String::new()
                            } else {
                                format!(
                                    " (a launch registers only the key of the provider it starts \
                                     on with a daemon the network can reach: start it with \
                                     --provider {provider_id})"
                                )
                            }
                        )
                    } else {
                        "send it as an Authorization header".to_string()
                    },
                    if is_cross_site(headers) && !state.0.auth.enforced() {
                        ". This request came from another site, so llmman serve's own \
                         environment is deliberately not used"
                            .to_string()
                    } else if trusted {
                        format!(
                            ", or give llmman serve a key of its own: {}{}",
                            crate::providers::key_hint(&provider.id, provider.key_env.as_deref()),
                            // A provider with no variable already got it from
                            // `key_hint`.
                            crate::providers::login_hint(&provider.id)
                                .filter(|_| provider.key_env.is_some())
                                .map(|h| format!(", or {h}"))
                                .unwrap_or_default()
                        )
                    } else {
                        ". llmman serve is not bound to loopback, so its own environment is \
                         deliberately not used"
                            .to_string()
                    }
                ),
                // Not 401, which claude takes for a key that may yet be refreshed
                // and retries ten times: this one is fixed only by the caller
                // setting a key, so an agent should show it at once.
                StatusCode::FORBIDDEN,
            ));
        }
    };

    let listed = provider.models.iter().find(|m| m.id == model);
    inference::note_listed(listed.is_some());
    let mut target = RemoteTarget {
        provider: provider_id,
        base_url: credential
            .as_ref()
            .map_or_else(|| provider.base_url.clone(), |c| provider.base_url_for(c)),
        wire: provider.wire,
        max_output: listed.and_then(|m| m.max_output),
        cost: listed.and_then(|m| m.cost.clone()),
        model: provider.wire_model(&model),
        credential,
        auth: if trusted {
            provider.auth.clone()
        } else {
            provider.auth.scheme_only()
        },
        session: None,
    };
    target.adopt_session(headers);
    // Only the kind of credential on this line: the credential is the one
    // piece of a remote target that must never reach a log file.
    eprintln!(
        "[llmman] routing {} to provider {} ({}, {} wire, credential: {})",
        target.model,
        target.provider,
        target.base_url,
        target.wire.as_str(),
        target.credential.as_ref().map_or("none", |c| c.kind)
    );
    Ok(Some(Target::Remote(Arc::new(target))))
}

/// Ensures `model_ref` is loaded and returns `(canonical_ref, port,
/// guard)`. The canonical name is what it's actually registered under
/// with its backend (`--served-model-name`), which can differ from a
/// tagless `model_ref` (e.g. `hf.co/owner/repo` canonicalizes to
/// `...:latest`). Callers must forward this canonical name, not their
/// own input, as the "model" field sent to the backend — vllm validates
/// it strictly and 404s otherwise (llama-server doesn't, so this went
/// unnoticed for GGUF models).
///
/// `guard` is an already-claimed [`ActivityGuard`] — every successful
/// return (a cache hit via [`check_running`], or a fresh load's own
/// insert below) claims one `in_flight` unit first, so a concurrent
/// `LLMMAN_MAX_LOADED_MODELS` eviction can never see this model as
/// idle. Pass `guard` on to [`begin_activity`]/[`refresh_activity`],
/// which take over the claim rather than adding a second one; dropping
/// it any other way (including the whole task being cancelled) still
/// releases it correctly.
///
/// `headers` are the incoming request's, used to pick up a caller-
/// supplied provider API key (see [`resolve_remote_target`]) and, for a
/// hybrid pair, which half to use (see [`hybrid::resolve_hybrid_side`]); `None`
/// from a surface that has none to offer, which keeps a pair local.
///
/// `request_threads` is the caller's Ollama `options.num_thread` (see
/// [`ollama::opt_num_thread`]); `None` from every surface without an Ollama
/// options blob (OpenAI-compat, Anthropic, preload).
/// Precedence for the thread count a local llama-server ends up with:
/// request option > `LLAMA_ARG_THREADS` > the derived `state.threads`
/// (see [`threads_from_env_or_host`]) > llama-server's own
/// autodetection. The request option is forwarded as `--threads` (logging a
/// warning if it exceeds the daemon's CPU limit), and
/// llama.cpp applies env before CLI, so that flag wins over
/// `LLAMA_ARG_THREADS`; when the option is absent, `state.threads` is
/// already `None` whenever `LLAMA_ARG_THREADS` is set, so no
/// `--threads` is emitted and the env choice stands untouched. Like a
/// per-request ctx change, the option only takes effect on a fresh
/// load: the `check_running` short-circuits below reuse an
/// already-running instance as-is, never reloading it for a different
/// thread count. A backend container gets the same `--threads`, plus
/// the daemon's CPU limit as `--cpus`; see `container::run_args`.
async fn ensure_model(
    state: &AppState,
    model_ref: &str,
    headers: Option<&HeaderMap>,
    request_threads: Option<u32>,
) -> Result<(String, Target, ActivityGuard), AppError> {
    let opts = LoadOptions {
        threads: request_threads,
        ..LoadOptions::default()
    };
    ensure_model_for(state, model_ref, headers, opts, Task::Other).await
}

/// What a request's Ollama `options` ask of the load that serves it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LoadOptions {
    /// `num_thread`, for a fresh load only. See [`ensure_model`].
    threads: Option<u32>,
    /// `num_ctx`: the window to load with, over `LLMMAN_CONTEXT_LENGTH`. A
    /// model loaded with another is reloaded (see [`retire_for_context`]);
    /// none uses whichever is loaded. See [`ctx_for_load`] for what takes it.
    ctx: Option<u32>,
    /// The conversation it belongs to, if known ([`aggregation::session`]).
    session: Option<u64>,
    /// Stays with a copy loaded here however busy: it only loads the model or
    /// sets its `keep_alive`, or needs this node's truncation (`/api/embed`).
    stays: bool,
    /// `/v1/completions`, which a hosted half may have no equivalent of
    /// ([`refusal::wire_refusal`]).
    completion: bool,
}

/// What a request does with its model, so a decision model (see
/// `Info::is_decision`) can turn away what it can't do with a 400, as
/// ollama's capability check does, instead of llama-server's 500.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    /// Chat, completions, responses, messages: anything that generates text.
    Generate,
    /// `/infill`, which only llama-server serves: any other engine is
    /// turned away before a load ([`openai::infill_unsupported`]).
    Infill,
    Embed,
    /// A route forwarded as it came, for the backend to judge:
    /// `/v1/systemone`, images, videos, speech synthesis, token counts.
    Forward,
    /// A plain load (`ensure_model`): a preload, or a transcription, the
    /// one route the speech worker serves.
    Other,
}

impl Task {
    /// The 400 for sending this task to the decision model `model`.
    fn refuse_decision(self, model: &str) -> Option<AppError> {
        let message = match self {
            Self::Generate | Self::Infill => format!(
                "{model} is a decision model: it answers questions through /v1/systemone \
                 (llmman run {model} --ask ...) and does not generate text"
            ),
            Self::Embed => {
                format!("{model} is a decision model, which does not support embeddings")
            }
            Self::Forward | Self::Other => return None,
        };
        Some(AppError::status(StatusCode::BAD_REQUEST, message))
    }

    /// The 400 for sending this task to the speech model `model`, which
    /// transcribes audio and nothing else ([`Engine::Speech`]).
    fn refuse_speech(self, model: &str) -> Option<AppError> {
        let what = match self {
            Self::Infill => return Some(openai::infill_unsupported(model)),
            Self::Generate => "does not generate text",
            Self::Embed => "does not support embeddings",
            Self::Forward => "serves no other route",
            Self::Other => return None,
        };
        Some(AppError::status(
            StatusCode::BAD_REQUEST,
            format!(
                "{model} is a speech model: it transcribes audio through \
                 /v1/audio/transcriptions and {what}"
            ),
        ))
    }
}

/// Canary and Whisper use the CPU runtime. Speech-LM and streaming ASR
/// workers use the GPU when there is one.
fn speech_workload(gpu: bool) -> Workload {
    if gpu {
        Workload::General
    } else {
        Workload::CpuOnly
    }
}

/// Whether `info` runs in the speech worker ([`Engine::Speech`]), not llama-server or ds4.
fn is_speech_model(info: &crate::gguf::Info) -> bool {
    info.is_speech()
}

/// [`ensure_model`] for a request that says what it will do with the model.
async fn ensure_model_for(
    state: &AppState,
    model_ref: &str,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
    task: Task,
) -> Result<(String, Target, ActivityGuard), AppError> {
    // Another node's further copy is loaded whatever it will be asked.
    let task = match aggregation::is_replica(headers) {
        true => Task::Other,
        false => task,
    };
    let mut loading = None;
    let resolved = resolve_target(state, model_ref, headers, opts, task, &mut loading).await;
    let (model, target, guard) = resolved.inspect_err(|e| {
        // Not one refused, for the request's sake, for want of room, or
        // because no engine here serves what the request asks of it.
        let refused = !e.1.is_server_error()
            || matches!(
                e.1,
                StatusCode::SERVICE_UNAVAILABLE | StatusCode::NOT_IMPLEMENTED
            );
        if let Some(model) = loading.filter(|_| !refused) {
            metrics::record_load_failure(&model);
        }
    })?;
    // A cold load was refused in resolve_target; this is a model already
    // loaded: a decision model, or a speech worker another request loaded.
    // A peer or provider judges for itself.
    if task != Task::Other && matches!(target, Target::Local(_)) {
        let (decision, speech) = {
            let mgr = state.0.manager.lock().await;
            let running = mgr.running.get(&model);
            (
                running.is_some_and(|m| m.decision),
                running.is_some_and(|m| m.process.engine() == Engine::Speech),
            )
        };
        let refusal = decision
            .then(|| task.refuse_decision(&model))
            .flatten()
            .or_else(|| speech.then(|| task.refuse_speech(&model)).flatten());
        if let Some(refusal) = refusal {
            guard.release_idle();
            return Err(refusal);
        }
    }
    // Every surface resolves here, so the usage ledger learns the target
    // here; a hybrid retry's overwrites the first.
    usage::note_target(&model, &target);
    Ok((model, target, guard))
}

/// What [`resolve_target`] answers for a request a peer will serve.
fn forwarded(
    state: &AppState,
    model_ref: &str,
    forward: aggregation::Forward,
) -> (String, Target, ActivityGuard) {
    (
        model_ref.to_string(),
        aggregation::target(state, forward.origin),
        ActivityGuard::for_peer(state, model_ref, forward.claim),
    )
}

/// [`ensure_model_for`], before the usage ledger is told the outcome.
/// `loading` names a load that was begun, for the metrics.
async fn resolve_target(
    state: &AppState,
    model_ref: &str,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
    task: Task,
    loading: &mut Option<String>,
) -> Result<(String, Target, ActivityGuard), AppError> {
    // First, so everything below sees one half rather than the pair. A
    // half is never itself a pair, so this cannot recurse.
    let (hybrid_side, waiting) = match crate::hybrid::split_ref(model_ref) {
        Some(pair) => {
            let chosen = resolve_hybrid_side(state, &pair, headers, opts, task).await?;
            (Some(chosen.model), chosen.waiting)
        }
        None => (None, None),
    };
    let model_ref = hybrid_side.as_deref().unwrap_or(model_ref);

    // Before `resolve`, deliberately: a provider-routed
    // reference names a model on someone else's servers, so none of the
    // shortname aliasing, tag defaulting, store lookup, or pull below
    // applies to it, and `resolve` would rewrite it into a
    // registry path it is not.
    //
    // The guard is a real one even though nothing is running: every
    // `ActivityGuard` operation looks the model up in `running` and is a
    // no-op when absent (see its `Drop` impl and `begin_activity`), so a
    // remote target needs no separate no-op path.
    if let Some(target) = resolve_remote_target(state, model_ref, headers).await? {
        return Ok((
            model_ref.to_string(),
            target,
            ActivityGuard::new(state, model_ref),
        ));
    }

    // The key the load lock below is taken on, fixed before `canonical_ref`
    // reads the store: it has to be the same string for the whole of a
    // load even though the pull below changes what `canonical_ref`
    // returns. See `load_identity`, which `unload_model` locks on for the
    // same reason; the two have to agree, or an unload by one spelling
    // passes a load by another.
    //
    // A mounted directory is keyed by its name and skips the store's steps:
    // the pull, the signature policy and the layer check.
    let mounted = state.0.mounted.find(model_ref);
    if let Some(m) = mounted {
        m.scan().await;
    }
    let load_id = match mounted {
        Some(m) => m.name.clone(),
        None => load_identity(&state.0.store_path, model_ref).map_err(AppError::bad_request)?,
    };
    // Until the request has a claim on the model.
    let mut waiting = waiting.or_else(|| hybrid::Waiting::enter(state, &load_id));
    let requested = model_ref;
    let model_ref = match mounted {
        Some(m) => m.name.clone(),
        None => {
            let resolved = crate::shortnames::resolve(model_ref).map_err(AppError::bad_request)?;
            // Default the tag before the store lookups: otherwise "gemma4" and
            // "gemma4:latest" reach the store, and the pull, as two spellings. A
            // `@digest` stays on, unlike in the lock key, so `find` can resolve
            // it to whatever tag holds that content.
            canonical_ref(&state.0.store_path, &crate::storage::default_tag(&resolved))
        }
    };
    let model_ref = model_ref.as_str();

    // Already loaded and reusable — bypasses LLMMAN_MAX_QUEUE entirely,
    // same as Ollama's own GetRunner bypassing pendingReqCh for a
    // reusable runner (server/sched.go): only a request that actually
    // needs scheduling work (waiting on a concurrent load, or starting
    // a fresh one) below counts against the cap.
    if let Some((port, guard)) = check_running_for(state, model_ref, opts.ctx, &mut waiting).await {
        // Already loaded, so no pull and no re-check: a policy tightened
        // since the load takes effect on the next load, not mid-flight.
        //
        // Busy, and a peer may have a less busy copy. Not for a hybrid pair,
        // whose hosted half stands in for a local refusal only
        // (`with_hybrid_fallback`), nor, as below, a mounted directory.
        if mounted.is_none() && hybrid_side.is_none() {
            if let Some(forward) = aggregation::spill(state, model_ref, headers, opts).await {
                guard.release_idle();
                return Ok(forwarded(state, model_ref, forward));
            }
        }
        return Ok((model_ref.to_string(), Target::Local(port), guard));
    }

    // Not loaded here: a peer may have it, or more room for it. A mounted
    // directory is never routed to a peer.
    if mounted.is_none() {
        if let Some(forward) = aggregation::route(state, model_ref, headers, opts).await {
            return Ok(forwarded(state, model_ref, forward));
        }
    }

    // The cold-start clock. It starts here rather than at the spawn
    // because everything from here on is time the caller waits for a
    // model it hasn't got: admission, the load lock, the pull, an
    // eviction, the spawn and `wait_for_ready`. Only the path that
    // reaches the `running.insert` below records, so this pairs exactly
    // with `llmman_model_loads_total`.
    let load_started = Instant::now();
    inference::note_local(model_ref, false);

    // See try_admit's doc comment — held for the rest of this function.
    let _queue_guard = try_admit(state.0.max_queue)?;

    let _guard = acquire_load_lock(&load_id).await;

    // Someone else may have finished loading this model while we
    // waited for the lock above.
    if let Some((port, guard)) = check_running_for(state, model_ref, opts.ctx, &mut waiting).await {
        return Ok((model_ref.to_string(), Target::Local(port), guard));
    }

    // Refused rather than pull or evict for it, here and below.
    let replica = aggregation::is_replica(headers);
    if replica {
        aggregation::admit_replica(state, model_ref).await?;
    }
    // Any name can be asked for, so not a label until the store has it.
    *loading = Some(metrics::inference::OTHER.to_string());

    // Pull if missing — and run pull_serialized even when present, so a
    // model already on disk is still subject to the signature policy
    // (it returns immediately when no policy applies). See verify_stored.
    if mounted.is_none() {
        let present = crate::storage::OciStore::open(&state.0.store_path)
            .and_then(|s| s.find(model_ref))
            .is_ok();
        if !present {
            preflight::check(state, model_ref, None).await?;
            eprintln!("[llmman] {model_ref} not in store — pulling");
        }
        let store_path = state.0.store_path.clone();
        let model_ref_owned = model_ref.to_owned();
        let fetch = Fetch::of(requested).or_else(|| Fetch::carried(requested));
        let notices = tokio::task::spawn_blocking(move || {
            pull_serialized(&store_path, &model_ref_owned, None, fetch)
        })
        .await
        .context("pull task panicked")?
        .map_err(|e| pull_failure(requested, e))?;
        // No progress stream to relay over on this path — an inference
        // request triggered it, not `llmman pull` — so the daemon log is
        // the only place left. Better there than nowhere.
        for notice in notices {
            eprintln!("[llmman] {notice}");
        }
    }

    // Re-canonicalise after the pull: default_tag already fixed the lock
    // key, so this only refines to a more specific stored form.
    let model_ref = match mounted {
        Some(_) => model_ref.to_owned(),
        None => canonical_ref(&state.0.store_path, model_ref),
    };
    let model_ref = model_ref.as_str();

    // Re-check in case that stored form differs from the key above.
    if let Some((port, guard)) = check_running_for(state, model_ref, opts.ctx, &mut waiting).await {
        return Ok((model_ref.to_string(), Target::Local(port), guard));
    }

    // The one resolution of this load. The descriptor feeds the
    // running-digest check, `llmman ps`'s ID/SIZE columns, the layer
    // check and, through `load_ref`, `resolve_model` and the worker
    // spawns, so a tag repointed by a concurrent pull or `rm` between
    // any two of them cannot hand the load a manifest nobody checked.
    // A failed find fails the load: `resolve_model` finds by the same
    // reference and would have failed with "model not found in store".
    let desc = match mounted {
        Some(m) => m.descriptor(),
        None => OciStore::open(&state.0.store_path)?
            .find(model_ref)
            .with_context(|| format!("model not found in store: {model_ref}"))?,
    };
    // The content may be running already under a key this spelling does
    // not resolve to; see `check_running_by_digest`'s doc comment for the
    // order that produces one.
    if let Some((key, port, guard)) =
        check_running_by_digest(state, model_ref, &desc.digest, opts.ctx, &mut waiting).await
    {
        return Ok((key, Target::Local(port), guard));
    }
    refuse_unconfirmed(state, model_ref, &desc.digest).await?;
    metrics::expect_model(model_ref);
    inference::note_local(model_ref, true);
    *loading = Some(model_ref.to_string());
    // Layer digests, once per cold load: after every running-process
    // reuse check above (a tag for content already loaded by digest
    // must not re-hash the model) and ahead of every format arm below,
    // so GGUF, safetensors trees, diffusion and Omni all pass through
    // it. Off by default; an enforce mismatch fails the load with the
    // reference and digests in the error. It checks `desc`, found once
    // above, and `resolve_model` loads that same manifest through
    // `load_ref`; `model_ref` stays the spelling for the running-process
    // keys and logs.
    let load_ref = if mounted.is_some() {
        model_ref.to_owned()
    } else {
        let store_path = state.0.store_path.clone();
        let model_ref_owned = model_ref.to_owned();
        let desc = desc.clone();
        let (load_ref, notices) = tokio::task::spawn_blocking(move || {
            verify_layers_found(&store_path, &model_ref_owned, &desc)
        })
        .await
        .context("layer verification task panicked")?
        .with_context(|| format!("verify layers of {model_ref}"))?;
        for notice in notices {
            eprintln!("[llmman] {notice}");
        }
        load_ref
    };
    // Read the manifest for the size only now: `total_size` is a plain
    // read, so before the layer check a FIFO or a link to `/dev/zero`
    // at the manifest's blob path would stall the load instead of
    // being reported as a mismatch.
    let (size, draft_size) = match mounted {
        Some(m) => (m.size(), 0),
        None => {
            let store = OciStore::open(&state.0.store_path)?;
            let draft = store
                .read_manifest(&desc.digest)
                .map_or(0, |m| crate::modelpack::bundled_draft_size(&m));
            (store.total_size(&desc).saturating_sub(draft), draft)
        }
    };
    let digest = desc.digest;

    if mounted.is_none() {
        let store_path = state.0.store_path.clone();
        let load_ref_owned = load_ref.clone();
        let stored_fmt = tokio::task::spawn_blocking(move || {
            crate::modelpack::stored_format(&store_path, &load_ref_owned)
        })
        .await
        .context("format probe task panicked")?;
        if matches!(stored_fmt, Ok(crate::modelpack::ModelFormat::OpenVino)) {
            return Err(openvino_refusal(task, model_ref));
        }
    }
    let model_path = match mounted {
        Some(m) => m.resolve()?,
        None => resolve_model(&state.0.store_path, &state.0.cache_path, &load_ref)
            .with_context(|| format!("resolve model {model_ref}"))?,
    };
    if let ModelPath::OpenVino(_) = &model_path {
        return Err(openvino_refusal(task, model_ref));
    }
    // Only llama-server serves `/infill`, and only a GGUF goes to it.
    if task == Task::Infill && !matches!(model_path, ModelPath::Gguf(..)) {
        return Err(openai::infill_unsupported(model_ref));
    }
    // Before anything is evicted or spawned.
    backend::check_safetensors_layout(model_ref, &model_path, safetensors_engine_from_env())
        .map_err(|e| AppError::status(StatusCode::BAD_REQUEST, e.to_string()))?;
    let context_shift = supports_context_shift(model_ref);
    // One header read feeds initial_ctx_size, embedding_model_ctx and
    // is_decision; unreadable means "generation model, unknown trained
    // context" and llama-server reports the real problem.
    let gguf_info = match &model_path {
        ModelPath::Gguf(path, _) => crate::gguf::read_info(path).ok(),
        _ => None,
    };
    let trained_ctx = gguf_info.as_ref().and_then(gguf_trained_ctx);
    // `Some` marks an embedding model; see embedding_model_ctx.
    let embedding_ctx = gguf_info.as_ref().and_then(embedding_model_ctx);
    let reranker = gguf_info.as_ref().is_some_and(|info| info.is_reranker());
    // Both refused before anything is evicted or spawned.
    let decision = match &model_path {
        ModelPath::SafeTensors(dir) => crate::modelpack::dir_is_decision(dir),
        _ => gguf_info.as_ref().is_some_and(|info| info.is_decision()),
    };
    // a speech-LM decoder (Nemotron Transcribe) is only known by the audio encoder stored beside it
    let speech_lm = match (&model_path, mounted) {
        (ModelPath::Gguf(..), None) => crate::modelpack::resolve_audio_encoder(
            &state.0.store_path,
            &state.0.cache_path,
            &load_ref,
        )
        .with_context(|| format!("resolve model {model_ref}"))?
        .is_some(),
        _ => false,
    };
    let speech = speech_lm || gguf_info.as_ref().is_some_and(is_speech_model);
    // these workers need the GPU the Canary CPU image lacks
    let speech_gpu = speech_lm || gguf_info.as_ref().is_some_and(|i| i.is_streaming_asr());
    let thinking_controls = gguf_info
        .as_ref()
        .and_then(|info| info.str("tokenizer.chat_template"))
        .map(crate::chat_template::thinking_controls);
    if gguf_info
        .as_ref()
        .is_some_and(|i| i.is_foreign_asr_layout())
    {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!(
                "{model_ref} is a Nemotron ASR GGUF in another runtime's layout (architecture \
                 `nemotron`), which llmman does not read; pull NVIDIA's own GGUF, \
                 nvidia/nemotron-3.5-asr-streaming-0.6b or nvidia/nemotron-speech-streaming-en-0.6b"
            ),
        ));
    }
    if decision {
        if let Some(refusal) = task.refuse_decision(model_ref) {
            return Err(refusal);
        }
    }
    if speech {
        if let Some(refusal) = task.refuse_speech(model_ref) {
            return Err(refusal);
        }
    }
    // Without an architecture we can't look up {arch}.pooling_type.
    let architecture = gguf_info.as_ref().and_then(|info| info.architecture());
    if task == Task::Embed && architecture.is_some() && embedding_ctx.is_none() {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            ollama::not_embedding_model(model_ref),
        ));
    }
    // A speech model is the speech worker's whatever LLMMAN_GGUF_ENGINE says.
    let ds4 = !speech
        && gguf_goes_to_ds4(
            gguf_engine_from_env(),
            &model_path,
            architecture,
            embedding_ctx.is_some(),
            decision,
            backend::ds4_server_on_path,
        );
    // Before anything is evicted or spawned; a speech model was refused above.
    if task == Task::Infill && ds4 {
        return Err(openai::infill_unsupported(model_ref));
    }
    let load_ctx = ctx_for_load(opts.ctx, &model_path, ds4);
    // One image or video model at a time (see the `media` module): held
    // until this load's worker is running, so concurrent loads see it, and
    // before the slot below, which an unloaded one may free.
    let (_media_load, media_slot) = match model_path {
        ModelPath::Diffusion(_) => {
            let lock = state.0.media_loads.lock().await;
            let slot = media::evict_idle_media_models(state, model_ref).await;
            (Some(lock), slot)
        }
        _ => (None, None),
    };
    // A model loaded with another window goes first, and its slot is this
    // load's, as is one an unloaded image model freed. See
    // enforce_max_loaded_models: held for the rest of this function.
    let mut pending_load_guard = match retire_for_context(state, model_ref, load_ctx).await {
        Some(reserved) => reserved,
        None => match media_slot {
            Some(reserved) => reserved,
            None if replica => {
                let mut mgr = state.0.manager.lock().await;
                reserve_free_slot(state, &mut mgr, state.0.max_loaded_models)
                    .ok_or_else(|| aggregation::refuse_replica(model_ref))?
            }
            None => enforce_max_loaded_models(state, model_ref, state.0.max_loaded_models).await?,
        },
    };
    // OOM retry loop — on a llama-server load that fails with a
    // memory-allocation-looking error, tries progressively more invasive
    // fallbacks before giving up (see each branch's own comment for which
    // Ollama behavior it mirrors). Never mutates state.0.ctx_size, so a
    // later reload starts fresh. A fresh `port` is picked for every
    // attempt, not just the first — otherwise a retry's replacement
    // process could try to bind the same port the previous (failed,
    // possibly not-yet-fully-exited) one was still holding.
    // A request's `num_ctx` is explicit, so never auto-shrunk below.
    let (ctx_configured, ctx_explicit) = match load_ctx {
        Some(num_ctx) => (Some(effective_ctx(num_ctx, trained_ctx)), true),
        None => state.0.ctx_setting(embedding_ctx.is_some()),
    };
    let mut ctx_size = initial_ctx_size(
        ctx_configured,
        ctx_explicit,
        trained_ctx,
        embedding_ctx.is_some(),
    );
    let mut split_mode = state.0.split_mode;
    // A `None` ctx_size has nothing to scale — an unscaled --parallel
    // would divide the trained context across slots. Decided once so the
    // retries below can't start multiplying by it partway through.
    let num_parallel =
        effective_num_parallel(ctx_size, state.0.num_parallel, embedding_ctx.is_some());
    // A safetensors engine never takes it: see num_parallel_note.
    let takes_parallel = !matches!(&model_path, ModelPath::SafeTensors(_));
    if takes_parallel && state.0.num_parallel.is_some() && num_parallel != state.0.num_parallel {
        eprintln!(
            "[llmman] {model_ref}: no explicit ctx-size to scale, ignoring LLMMAN_NUM_PARALLEL for this load"
        );
    }
    if matches!(&model_path, ModelPath::Gguf(..)) && !ds4 && !speech {
        if let Some(requested) = opts.threads {
            if let Some(warning) =
                num_thread_oversubscription_warning(model_ref, requested, state.0.cpu_limit)
            {
                eprintln!("{warning}");
            }
        }
    }
    let mut shrink_attempts = 0u32;
    let mut evicted_others = replica;
    let mut split_mode_relaxed = false;
    let mut process;
    // Every piped child gets an output tail, for crash reasons and for
    // what it says of its memory; only llama-server ones join the OOM
    // retry loop below, whose fallbacks are llama-server flags.
    let mut stderr_tail: Option<OutputTail>;
    let mut port = find_free_port()?;
    let user_llama_args = backend::llama_extra_args_from_env();
    let mut llama_extra_args;
    let tunable = !(ds4 || speech || decision || embedding_ctx.is_some());
    // A container does not get llmman's environment.
    let inherits_env = !tunable || state.0.runtime.ociman().await?.is_none();
    // Not with several slots of their own: they would split what it finds.
    let mut engine_may_fit = tunable
        && !ctx_explicit
        && num_parallel.is_none_or(|n| n == 1)
        && !backend::llama_sets_context(&user_llama_args, inherits_env);
    // An unreadable header may hide a sliding window: not shared.
    let (share_prompts, sliding_window) = match &gguf_info {
        Some(info) if tunable => (
            backend::llama_shares_prompts(num_parallel, &user_llama_args, inherits_env),
            backend::has_sliding_window(info),
        ),
        _ => (false, false),
    };
    let mut full_window = share_prompts && sliding_window;
    let mut attempt = tuned::Attempt {
        profile: true,
        bundled_draft: true,
    };
    let mut tuned = match tunable {
        true => tuned::resolve(state, model_ref, &digest, &model_path, attempt).await?,
        false => None,
    };
    // Without --ctx-size, llama-server takes the trained context, or what of it
    // memory holds: if that is the default, no first start to find out. The
    // extras below go before any context does.
    let mut engine_fits = engine_may_fit
        && ctx_size.is_some()
        && ctx_size == trained_ctx
        && !full_window
        && !tuned.as_ref().is_some_and(|t| t.is_draft_by_default());
    loop {
        // Before the user's own, which therefore win.
        let tuned_args = tuned.as_ref().map_or(&[][..], |t| &t.args);
        llama_extra_args = [tuned_args, &user_llama_args].concat();
        if full_window {
            llama_extra_args.insert(0, "--swa-full".into());
        }
        eprintln!("[llmman] loading {model_ref} on port {port}");
        // See backend_ctx_size's doc comment — the value actually
        // forwarded as --ctx-size, scaled up for num_parallel.
        // Without one, llama-server cuts the context to what memory holds;
        // with one, it moves layers to the CPU.
        let scaled_ctx_size = backend_ctx_size(ctx_size, num_parallel).filter(|_| !engine_fits);
        // Resolved once here, then forwarded verbatim to whichever of
        // the two llama-server spawners this load ends up using — see
        // container::LlamaOptions.
        let llama_opts = crate::container::LlamaOptions {
            port,
            ctx_size: scaled_ctx_size,
            flash_attention: state.0.flash_attention.as_deref(),
            kv_cache_type: state.0.kv_cache_type.as_deref(),
            // Slots that share a prompt cannot shift it.
            context_shift: context_shift && !(share_prompts && full_window == sliding_window),
            split_mode,
            num_parallel,
            embeddings: embedding_ctx.is_some(),
            reranking: reranker,
            batch_size: whole_prompt_batch(
                embedding_ctx.is_some(),
                decision,
                ctx_size,
                ctx_explicit,
                trained_ctx,
            ),
            // See ensure_model's `request_threads` doc comment for the
            // full precedence chain this `.or` implements.
            threads: opts.threads.or(state.0.threads),
            cpus: state.0.cpu_limit,
            hardened: state.0.hardened,
            draft: tuned.as_ref().and_then(|t| t.draft()),
            extra_args: &llama_extra_args,
        };
        stderr_tail = None;
        let mut oom_retryable = false;
        let max_model_len = vllm_max_model_len(ctx_size, ctx_explicit);
        // Per load, like use_mlx_for_safetensors, which it gates.
        let safetensors_engine = match &tuned {
            Some(t) if t.is_sglang() => SafetensorsEngine::Sglang,
            _ => safetensors_engine_from_env(),
        };
        // May fetch llama.cpp if startup could not (runtime::Lazy).
        // Skipped for ds4, which uses neither llama.cpp nor a container.
        // A speech model has its own answer: its container needs no GPU,
        // so under `auto` it can run in one where llama-server cannot.
        let ociman = if ds4 {
            None
        } else if speech {
            state
                .0
                .runtime
                .ociman_for(speech_workload(speech_gpu))
                .await?
        } else {
            state.0.runtime.ociman().await?
        };
        if ociman.is_some() {
            if let Some(m) = state.0.mounted.find(model_ref) {
                m.ensure_visible_to_container()?;
            }
        }
        process = match (&model_path, ociman) {
            // The GGUF arms, in gguf_arm's order.
            (ModelPath::Gguf(path, mmproj), ociman) => {
                match (gguf_arm(ds4, speech, ociman.is_some()), ociman) {
                    // ds4 has no container image, so it runs from PATH
                    // under any runtime. Not OOM-retryable: those
                    // fallbacks are llama-server flags.
                    (GgufArm::Ds4, _) => {
                        let (child, tail) =
                            spawn_ds4_server(path, mmproj.as_deref(), port, max_model_len).await?;
                        stderr_tail = Some(tail);
                        ModelProcess::Local(Engine::Ds4, child, None)
                    }
                    // A speech GGUF runs in this binary's worker,
                    // spawned the way the media backend is but from the
                    // CPU image for Canary and Whisper. Not OOM-retryable
                    // either. The worker re-resolves its reference, so it
                    // gets `load_ref`, the manifest verified above.
                    (GgufArm::Speech { container: true }, Some(ociman)) => {
                        let mut child = crate::container::spawn_mediagen(
                            ociman,
                            if speech_gpu {
                                crate::container::detect_backend()
                            } else {
                                crate::container::SPEECH_BACKEND
                            },
                            &load_ref,
                            &state.0.store_path,
                            &state.0.cache_path,
                            &state.0.llama_cpp_version,
                            port,
                            state.0.cpu_limit,
                            state.0.hardened,
                        )?;
                        stderr_tail = Some(tail_child_output(&mut child));
                        ModelProcess::Container(ociman, Engine::Speech, child)
                    }
                    (GgufArm::Speech { .. }, _) => {
                        let (child, tail) = spawn_mediagen_backend(
                            &load_ref,
                            None,
                            port,
                            state,
                            speech_workload(speech_gpu),
                        )
                        .await?;
                        stderr_tail = Some(tail);
                        ModelProcess::Local(Engine::Speech, child, None)
                    }
                    (GgufArm::LlamaServer { container: true }, Some(ociman)) => {
                        let mut child = crate::container::spawn(
                            ociman,
                            path,
                            mmproj.as_deref(),
                            &state.0.llama_cpp_version,
                            llama_opts,
                        )?;
                        let raised = llama_log::raises_level(&llama_extra_args, false);
                        stderr_tail = Some(tail_llama_output(&mut child, raised));
                        oom_retryable = true;
                        ModelProcess::Container(ociman, Engine::LlamaServer, child)
                    }
                    (GgufArm::LlamaServer { .. }, _) => {
                        let bin = state.0.runtime.local_llama_server_bin().await?;
                        let (child, tail) =
                            spawn_llama_server(&bin, path, mmproj.as_deref(), llama_opts).await?;
                        stderr_tail = Some(tail);
                        oom_retryable = true;
                        ModelProcess::Local(Engine::LlamaServer, child, None)
                    }
                }
            }
            // diffusion models run in this binary (see mediagen_backend).
            // The worker re-resolves its reference, so it gets `load_ref`:
            // the manifest verified above, not a tag that may have moved.
            (ModelPath::Diffusion(_), Some(ociman)) => {
                let mut child = crate::container::spawn_mediagen(
                    ociman,
                    crate::container::detect_backend(),
                    &load_ref,
                    &state.0.store_path,
                    &state.0.cache_path,
                    &state.0.llama_cpp_version,
                    port,
                    state.0.cpu_limit,
                    state.0.hardened,
                )?;
                stderr_tail = Some(tail_child_output(&mut child));
                oom_retryable = true;
                ModelProcess::Container(ociman, Engine::LlamaServer, child)
            }
            (ModelPath::Diffusion(paths), None) => {
                let (child, tail) = spawn_mediagen_backend(
                    &load_ref,
                    Some(&paths.model),
                    port,
                    state,
                    Workload::General,
                )
                .await?;
                stderr_tail = Some(tail);
                oom_retryable = true;
                ModelProcess::Local(Engine::LlamaServer, child, None)
            }
            // Container runtimes are Linux-only and mlx macOS-only, so
            // this never competes with the mlx arm. vllm unless
            // LLMMAN_SAFETENSORS_ENGINE=sglang.
            (ModelPath::SafeTensors(dir), Some(ociman)) => {
                let sglang = safetensors_engine == SafetensorsEngine::Sglang;
                let (engine, container_engine, version) = if sglang {
                    (
                        Engine::Sglang,
                        crate::container::ContainerEngine::Sglang,
                        state.0.sglang_version.as_deref(),
                    )
                } else {
                    (
                        Engine::Vllm,
                        crate::container::ContainerEngine::Vllm,
                        state.0.vllm_version.as_deref(),
                    )
                };
                let mut child = crate::container::spawn_engine(
                    ociman,
                    container_engine,
                    dir,
                    tuned.as_ref().and_then(|t| t.draft()),
                    version,
                    state.0.vllm_image.as_deref(),
                    port,
                    state.0.cpu_limit,
                    state.0.hardened,
                    |model_dir, host| {
                        if sglang {
                            sglang_serve_args_from_env(
                                model_dir,
                                host,
                                port,
                                model_ref,
                                max_model_len,
                                tuned_args,
                            )
                        } else {
                            vllm_serve_args_from_env(
                                model_dir,
                                host,
                                port,
                                model_ref,
                                max_model_len,
                                &[&vllm_family_args(dir), tuned_args].concat(),
                            )
                        }
                    },
                )?;
                stderr_tail = Some(tail_child_output(&mut child));
                ModelProcess::Container(ociman, engine, child)
            }
            // Diffusers-layout models go to vLLM-Omni (`vllm serve --omni`),
            // never to plain vllm or mlx, which cannot load one.
            (ModelPath::Omni(dir), Some(ociman)) => {
                let mut child = crate::container::spawn_engine(
                    ociman,
                    crate::container::ContainerEngine::VllmOmni,
                    dir,
                    None,
                    state.0.vllm_version.as_deref(),
                    None,
                    port,
                    state.0.cpu_limit,
                    state.0.hardened,
                    |model_dir, host| {
                        vllm_omni_serve_args_from_env(model_dir, host, port, model_ref)
                    },
                )?;
                stderr_tail = Some(tail_child_output(&mut child));
                ModelProcess::Container(ociman, Engine::VllmOmni, child)
            }
            (ModelPath::Omni(dir), None) => {
                let (child, tail) = spawn_vllm_omni_server(dir, port, model_ref).await?;
                stderr_tail = Some(tail);
                let pid = child.id();
                ModelProcess::Local(Engine::VllmOmni, child, pid)
            }
            // An explicit engine choice also disables the mlx preference
            // (see use_mlx_for_safetensors).
            (ModelPath::SafeTensors(dir), None)
                if safetensors_engine == SafetensorsEngine::Sglang =>
            {
                let (child, tail) =
                    spawn_sglang_server(dir, port, model_ref, max_model_len, tuned_args).await?;
                stderr_tail = Some(tail);
                let pid = child.id();
                ModelProcess::Local(Engine::Sglang, child, pid)
            }
            (ModelPath::SafeTensors(dir), None) if use_mlx_for_safetensors_dir(dir) => {
                let child = spawn_mlx_server(state, port).await?;
                let pid = child.id();
                ModelProcess::Local(Engine::Mlx, child, pid)
            }
            (ModelPath::SafeTensors(dir), None) => {
                let family = [&vllm_family_args(dir), tuned_args].concat();
                let (child, tail) =
                    spawn_vllm_server(dir, port, model_ref, max_model_len, &family).await?;
                stderr_tail = Some(tail);
                let pid = child.id();
                ModelProcess::Local(Engine::Vllm, child, pid)
            }
            (ModelPath::OpenVino(_), _) => {
                return Err(openvino_unsupported_error(model_ref).into());
            }
        };

        let tail = stderr_tail.as_ref();
        let default_draft = tuned.as_ref().is_some_and(|t| t.is_draft_by_default());
        let mut short = false;
        let ready = tokio::select! {
            biased;
            // The model would be slower or have less context than without them,
            // and slower with a context nobody asked for.
            () = async { tail.unwrap().short_of_memory().await }, if (full_window || default_draft || (engine_may_fit && !engine_fits)) && tail.is_some() => {
                short = true;
                // In words looks_like_oom knows.
                Err(anyhow!("not enough memory for all of it"))
            }
            ready = wait_for_ready(&state.0.client, port, &mut process, tail) => ready,
        };
        match ready {
            Ok(()) => {
                if engine_fits {
                    let facts =
                        openai::backend_model_facts(&state.0.client, process.engine(), port).await;
                    let context = facts.as_ref().and_then(reported_context);
                    let enough = trained_ctx
                        .map_or(MIN_CTX_SIZE_FOR_RETRY, |n| n.min(MIN_CTX_SIZE_FOR_RETRY));
                    let too_small = context.is_some_and(|n| n < u64::from(enough));
                    // One from before `--fit` takes 4096, whatever is free, and
                    // does not say that it cut anything.
                    if too_small
                        && llama_log::raises_level(&llama_extra_args, inherits_env)
                        && !tail.is_some_and(|t| t.was_short_of_memory())
                    {
                        let _ = process.stop_and_wait().await;
                        (engine_may_fit, engine_fits) = (false, false);
                        port = find_free_port()?;
                        continue;
                    }
                    // Other models may hold the memory it lacks.
                    if too_small && !evicted_others {
                        evicted_others = true;
                        if evict_other_models(state, model_ref).await {
                            metrics::record_oom_retry(model_ref, metrics::OomRetry::EvictOthers);
                            let _ = process.stop_and_wait().await;
                            port = find_free_port()?;
                            continue;
                        }
                    }
                }
                break;
            }
            // Only prompts that arrive together need it: the first to go.
            Err(e) if full_window && failed_for_memory(&e) => {
                let _ = process.stop_and_wait().await;
                eprintln!("[llmman] {model_ref}: loading it without --swa-full: {e:#}");
                full_window = false;
                port = find_free_port()?;
            }
            // The engine may be too old for this kind of draft model. An error
            // on the model itself would only come again, unless it is memory.
            Err(e)
                if default_draft
                    && (failed_for_memory(&e) || !tail.is_some_and(|t| t.model_failed())) =>
            {
                let _ = process.stop_and_wait().await;
                eprintln!(
                    "[llmman] {model_ref}: loading it without the draft model stored with it: {e:#}"
                );
                attempt.bundled_draft = false;
                tuned = tuned::resolve(state, model_ref, &digest, &model_path, attempt).await?;
                port = find_free_port()?;
            }
            Err(_) if engine_may_fit && !engine_fits && short => {
                let _ = process.stop_and_wait().await;
                metrics::record_oom_retry(model_ref, metrics::OomRetry::CtxShrink);
                engine_fits = true;
                port = find_free_port()?;
            }
            // The engine's defaults may load where a profile's settings do not.
            Err(e) if tuned.as_ref().is_some_and(|t| t.from_profile) => {
                let _ = process.stop_and_wait().await;
                eprintln!(
                    "[llmman] {model_ref} failed to load with its tuning profile, retrying without it: {e:#}"
                );
                attempt.profile = false;
                tuned = tuned::resolve(state, model_ref, &digest, &model_path, attempt).await?;
                port = find_free_port()?;
            }
            Err(e) if tuned.as_ref().is_some_and(|t| t.is_candidate()) => {
                let _ = process.stop_and_wait().await;
                return Err(e.into());
            }
            Err(e) => {
                let looks_oom = oom_retryable && failed_for_memory(&e);
                if !looks_oom {
                    // A container that only fails hardened (a store
                    // written with umask 077 behind `--cap-drop all`)
                    // must name the flags and `--no-hardened`, or the
                    // crash reads as the engine's own.
                    if let (true, ModelProcess::Container(ociman, engine, _)) = (
                        state.0.hardened && !e.is::<backend::UnknownArchitecture>(),
                        &process,
                    ) {
                        use crate::container::HardenedSpawn;
                        let spawn = match engine {
                            Engine::Vllm | Engine::VllmOmni => HardenedSpawn::Vllm,
                            Engine::Sglang => HardenedSpawn::Sglang,
                            Engine::Speech => HardenedSpawn::Speech,
                            _ => HardenedSpawn::LlamaServer,
                        };
                        // The directory each spawn mounted and resolved
                        // its `--user` against: the GGUF's parent for
                        // llama-server, the extracted model directory
                        // for an engine, the store for a mediagen worker.
                        let mounted: &std::path::Path = match &model_path {
                            ModelPath::Gguf(path, _) if spawn != HardenedSpawn::Speech => {
                                path.parent().unwrap_or(&state.0.store_path)
                            }
                            ModelPath::SafeTensors(dir)
                            | ModelPath::Omni(dir)
                            | ModelPath::OpenVino(dir) => dir,
                            ModelPath::Gguf(..) | ModelPath::Diffusion(_) => &state.0.store_path,
                        };
                        let note = crate::container::spawn_hardened_note(spawn, *ociman, mounted);
                        return Err(anyhow!("{e:#}; {note}").into());
                    }
                    return Err(e.into());
                }
                // See ModelProcess::stop_and_wait's own doc comment.
                let _ = process.stop_and_wait().await;

                // Cheapest fallback first: free memory without changing
                // anything about how this model itself gets loaded, by
                // evicting every other idle-but-loaded model (mirrors
                // Ollama's own "evict all other models and retry once").
                if !evicted_others {
                    evicted_others = true;
                    if evict_other_models(state, model_ref).await {
                        metrics::record_oom_retry(model_ref, metrics::OomRetry::EvictOthers);
                        eprintln!(
                            "[llmman] {model_ref} failed to load on port {port}, which looks like an out-of-memory error — evicted other loaded models and retrying: {:#}",
                            e
                        );
                        port = find_free_port()?;
                        continue;
                    }
                }

                // A hard LLMMAN_SCHED_SPREAD=0 (--split-mode none)
                // restriction can itself be why this looks OOM — the
                // model simply doesn't fit on one GPU at all, which no
                // amount of ctx-size shrinking below would fix. Lift it
                // before falling back to shrinking.
                if !split_mode_relaxed && split_mode == Some("none") {
                    split_mode_relaxed = true;
                    split_mode = Some("layer");
                    metrics::record_oom_retry(model_ref, metrics::OomRetry::SplitMode);
                    eprintln!(
                        "[llmman] {model_ref} failed to load on port {port} with --split-mode none, which looks like an out-of-memory error — retrying with --split-mode layer (spread across every GPU) instead of failing outright: {:#}",
                        e
                    );
                    port = find_free_port()?;
                    continue;
                }

                // Only auto-shrink a ctx-size this daemon picked itself —
                // silently overriding an explicit LLMMAN_CONTEXT_LENGTH
                // would ignore the user's own stated choice (mirrors
                // Ollama's own numCtxAuto gate on
                // reduceAutoNumCtxForLoadOOM).
                // An image model's worker takes no context.
                let takes_ctx = matches!(model_path, ModelPath::Gguf(..));
                // LLMMAN_LLAMA_ARGS wins over any --ctx-size tried here.
                let ctx_in_args = backend::llama_sets_context(&user_llama_args, false);
                let can_shrink = takes_ctx
                    && !ctx_explicit
                    && !ctx_in_args
                    && shrink_attempts < MAX_CTX_SHRINK_ATTEMPTS;
                // Half the default may be more than llama-server had cut it to.
                let was_cut = engine_fits && tail.is_some_and(|t| t.was_short_of_memory());
                let smaller = |n: u32| match was_cut {
                    true => (n > MIN_CTX_SIZE_FOR_RETRY).then_some(MIN_CTX_SIZE_FOR_RETRY),
                    false => next_ctx_size_after_oom(n),
                };
                let Some(next) = can_shrink.then(|| ctx_size.and_then(smaller)).flatten() else {
                    // 0 and none are the trained context.
                    let ctx = ctx_size.filter(|n| *n > 0).or(trained_ctx);
                    let suggested = ctx.filter(|_| takes_ctx).and_then(ctx_size_to_suggest);
                    let Some(n) = suggested else {
                        return Err(e.into());
                    };
                    let setting = if ctx_in_args {
                        "start llmman serve with a smaller --ctx-size in LLMMAN_LLAMA_ARGS".into()
                    } else if load_ctx.is_some() {
                        format!("send a smaller num_ctx, such as {n}")
                    } else if embedding_ctx.is_some() {
                        format!("start llmman serve with LLMMAN_EMBEDDING_CONTEXT_LENGTH={n}")
                    } else {
                        format!("start llmman serve with LLMMAN_CONTEXT_LENGTH={n}")
                    };
                    return Err(anyhow!(
                        "{e:#}. This looks like too little memory; a smaller context needs less: \
                         {setting}"
                    )
                    .into());
                };
                eprintln!(
                    "[llmman] {model_ref} failed to load on port {port}, which looks like an out-of-memory error — retrying with --ctx-size {next} (was {}): {:#}",
                    ctx_size
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "model default".to_string()),
                    e
                );
                ctx_size = Some(next);
                (engine_may_fit, engine_fits) = (false, false);
                shrink_attempts += 1;
                metrics::record_oom_retry(model_ref, metrics::OomRetry::CtxShrink);
                port = find_free_port()?;
            }
        }
    }

    // See RunningModel::backend_model_path.
    let backend_model_path = match process.engine() {
        Engine::Mlx => model_path.path().to_str().map(|s| s.to_string()),
        Engine::Sglang => Some(sglang_served_model_name(model_ref)),
        Engine::LlamaServer | Engine::Vllm | Engine::VllmOmni | Engine::Ds4 | Engine::Speech => {
            None
        }
    };
    // `ctx_size` carries any shrink the retry loop above applied.
    let configured_window = loaded_context_window(
        process.engine(),
        ctx_size,
        trained_ctx,
        num_parallel,
        ctx_explicit,
    );
    // A container gets LLMMAN_LLAMA_ARGS but not this environment.
    let inherits_env = matches!(process, ModelProcess::Local(..));
    let (thinking, budgeted) = match (&thinking_controls, process.engine()) {
        (Some(controls), Engine::LlamaServer) => {
            backend::llama_thinking(controls, &llama_extra_args, inherits_env)
        }
        _ => (None, false),
    };
    let effort_budget = budgeted
        && thinking_controls
            .as_ref()
            .is_some_and(|c| c.thinks_without_levels());
    let effort_budget_message = !backend::llama_sets(
        &llama_extra_args,
        "--reasoning-budget-message",
        inherits_env.then_some("LLAMA_ARG_THINK_BUDGET_MESSAGE"),
    );

    let is_diffusion = matches!(model_path, ModelPath::Diffusion(_));
    // Both probes are best effort. Overlap them before taking the manager lock.
    let (parallel_slots, (context_window, model_facts)) = tokio::join!(
        resolve_parallel_slots(
            &state.0.client,
            process.engine(),
            is_diffusion,
            num_parallel,
            backend::llama_sets_parallel(&llama_extra_args, inherits_env),
            port,
        ),
        resolve_model_facts(
            &state.0.client,
            process.engine(),
            is_diffusion,
            port,
            configured_window
        ),
    );
    let context_window = match engine_fits {
        true => reported_context(&model_facts).and_then(|n| u32::try_from(n).ok()),
        false => context_window,
    };
    if let (true, Some(wanted), Some(got)) = (engine_fits, ctx_size, context_window) {
        if got < wanted {
            eprintln!(
                "[llmman] {model_ref}: a context of {wanted} does not fit in memory, llama-server cut it to {got}"
            );
        }
    }
    let cut = engine_fits || shrink_attempts > 0;
    state.0.note_fitted(&digest, context_window.filter(|_| cut));
    eprintln!(
        "[llmman] {}",
        ready_line(
            model_ref,
            port,
            parallel_slots,
            reported_context(&model_facts)
        )
    );
    if let Some(n) = state.0.num_parallel {
        let note = backend::num_parallel_note(process.engine(), n, backend::extra_args_from_env);
        if let Some(note) = note {
            eprintln!("[llmman] {model_ref}: {note}");
        }
    }
    let mut mgr = state.0.manager.lock().await;
    let runner_id = sched::next_runner_id();
    mgr.running.insert(
        model_ref.to_string(),
        RunningModel {
            runner_id,
            process,
            port,
            digest,
            size: match &tuned {
                Some(t) if t.bundled_draft => size + draft_size,
                _ => size,
            },
            started_at: now_rfc3339(),
            last_active: Instant::now(),
            last_active_wall: chrono::Utc::now(),
            backend_model_path,
            model_facts: Arc::new(model_facts),
            context_window,
            keep_alive: default_keep_alive(),
            // 1, not 0 — see this function's own doc comment.
            in_flight: 1,
            parallel_slots,
            decision,
            effort_budget,
            effort_budget_message,
            thinking,
            trained_ctx,
            retiring: Default::default(),
            media: is_diffusion,
            output: stderr_tail,
        },
    );
    // Same locked step as the insert, so this load is never both in
    // `running` and still reserved — see `PendingLoadGuard::release_into`.
    pending_load_guard.release_into(&mut mgr);
    drop(waiting.take());
    drop(mgr);
    metrics::record_model_load(model_ref, load_started.elapsed());
    Ok((
        model_ref.to_string(),
        Target::Local(port),
        ActivityGuard::for_runner(state, model_ref, runner_id),
    ))
}

/// The context each request gets, as the backend reported it in `facts`
/// ([`resolve_model_facts`]). Not the configured window: the user's own
/// backend arguments can override that one.
fn reported_context(facts: &serde_json::Map<String, serde_json::Value>) -> Option<u64> {
    facts
        .get("context_length")
        .or_else(|| facts.get("meta")?.get("n_ctx"))?
        .as_u64()
        .filter(|n| *n > 0)
}

/// The log line for a finished load: how many requests the model serves at
/// once and the context each of them gets, leaving out what is not known.
fn ready_line(model_ref: &str, port: u16, slots: Option<u32>, context: Option<u64>) -> String {
    let slots = slots.map(|n| format!("{n} slot{}", if n == 1 { "" } else { "s" }));
    let context = context.map(|n| format!("context {n}"));
    let known: Vec<String> = slots.into_iter().chain(context).collect();
    let line = format!("{model_ref} ready on port {port}");
    if known.is_empty() {
        return line;
    }
    format!("{line} ({})", known.join(", "))
}

/// The window for local budgeting and the fields to show in `/v1/models`.
/// Only ds4 uses the same reported window for both. Its configured fallback
/// is for budgeting alone, never a claim about what the backend reported.
async fn resolve_model_facts(
    client: &Client,
    engine: Engine,
    is_diffusion: bool,
    port: u16,
    configured_window: Option<u32>,
) -> (Option<u32>, serde_json::Map<String, serde_json::Value>) {
    if engine == Engine::Ds4 {
        let reported = ds4_context_length(client, port).await;
        let mut facts = serde_json::Map::new();
        if let Some(window) = reported {
            facts.insert("context_length".to_string(), window.into());
        }
        return (reported.or(configured_window), facts);
    }
    let facts =
        if !is_diffusion && matches!(engine, Engine::LlamaServer | Engine::Vllm | Engine::Sglang) {
            openai::backend_model_facts(client, engine, port)
                .await
                .unwrap_or_default()
        } else {
            serde_json::Map::new()
        };
    (configured_window, facts)
}

/// Slot count for [`RunningModel::parallel_slots`]: llmman's own
/// `--parallel` when it passed one, otherwise `total_slots` from the
/// running llama-server's `GET /props` (`None` for diffusion models,
/// non-`LlamaServer` engines, or backends that report no positive slot count).
async fn resolve_parallel_slots(
    client: &reqwest::Client,
    engine: Engine,
    is_diffusion: bool,
    num_parallel: Option<u32>,
    user_sets_parallel: bool,
    port: u16,
) -> Option<u32> {
    if engine != Engine::LlamaServer || is_diffusion {
        return None;
    }
    if let Some(n) = num_parallel.filter(|_| !user_sets_parallel) {
        return Some(n);
    }
    llama_total_slots(client, port).await
}

/// The request's `num_ctx` if this load takes one: llama-server's, GGUF or
/// diffusion. Not a safetensors engine's (vLLM refuses a `--max-model-len`
/// past the model's, and there is no GGUF header to cut it by), nor ds4's,
/// which is never reloaded, so the first client's would stick.
fn ctx_for_load(request: Option<u32>, model: &ModelPath, ds4: bool) -> Option<u32> {
    request.filter(|_| match model {
        ModelPath::Gguf(..) => !ds4,
        ModelPath::Diffusion(_) => true,
        ModelPath::SafeTensors(_) | ModelPath::Omni(_) | ModelPath::OpenVino(_) => false,
    })
}

/// A request's `num_ctx` as Ollama applies it: at least 4, and cut to the
/// trained context if known.
fn effective_ctx(num_ctx: u32, trained: Option<u32>) -> u32 {
    let num_ctx = num_ctx.max(4);
    trained
        .filter(|t| *t > 0)
        .map_or(num_ctx, |t| num_ctx.min(t))
}

/// The per-request context window a finished load ended up serving, for
/// [`RunningModel::context_window`]: whichever window this engine was
/// actually given, `None` where it was left to pick its own.
///
/// `ctx_size` is the value the load settled on, after any clamp to
/// `trained_ctx` and any OOM shrink. A zero is not "no window": it is
/// `LLMMAN_CONTEXT_LENGTH=0` asking llama.cpp for the model's trained
/// context, which `backend_ctx_size` cannot scale up, so llama-server
/// splits that one across the `--parallel` slots.
fn loaded_context_window(
    engine: Engine,
    ctx_size: Option<u32>,
    trained_ctx: Option<u32>,
    num_parallel: Option<u32>,
    ctx_size_explicit: bool,
) -> Option<u32> {
    match engine {
        Engine::LlamaServer if ctx_size == Some(0) => {
            trained_ctx.map(|trained| trained / num_parallel.unwrap_or(1))
        }
        Engine::LlamaServer => ctx_size,
        Engine::Vllm | Engine::Sglang | Engine::Ds4 => {
            vllm_max_model_len(ctx_size, ctx_size_explicit)
        }
        // `vllm_omni_serve_args` passes no `--max-model-len` at all, so
        // the Omni engine's window is its own, like MLX's. A speech
        // worker has no context window.
        Engine::VllmOmni | Engine::Mlx | Engine::Speech => None,
    }
    .filter(|n| *n > 0)
}

/// The `"model"` value to actually put in the JSON request body sent to
/// `canonical_model`'s backend process — `canonical_model` itself
/// (`ensure_model`'s return value, already the exact name every other
/// engine needs — see its own doc comment) unless the running backend
/// registered it differently (`RunningModel::backend_model_path`: an
/// `Engine::Mlx` directory path, an `Engine::Sglang` colon-free name).
///
/// Every caller must apply this only to the request forwarded to the
/// backend — client-facing response bodies (an Ollama chunk's `model`
/// field, an Anthropic message's `model` field, ...) must keep echoing
/// back `canonical_model` or the client's own original input unchanged;
/// a client asking for "gemma4:latest" should never see
/// "/Users/.../cache/.../abcd1234" reflected back at it just because
/// that happens to be how this one engine addresses it internally.
async fn backend_wire_model(state: &AppState, target: &Target, canonical_model: &str) -> String {
    // A remote provider knows the model by its own id, not by the
    // prefixed reference llmman routes on — see `providers::REMOTE_PREFIX`
    // for why that reference has to be namespaced in the first place.
    if let Target::Remote(remote) = target {
        return remote.model.clone();
    }
    // Nor is a peer's name for it that of a copy loaded here.
    if let Target::Peer(_) = target {
        return canonical_model.to_string();
    }
    state
        .0
        .manager
        .lock()
        .await
        .running
        .get(canonical_model)
        .and_then(|r| r.backend_model_path.clone())
        .unwrap_or_else(|| canonical_model.to_string())
}

// ---------------------------------------------------------------------------
// Shared "POST an OpenAI chat request, fail on non-2xx" helper
// ---------------------------------------------------------------------------

/// Sets `repeat_penalty` to `DEFAULT_REPEAT_PENALTY` on `oai_req` unless a
/// construction site already resolved one from the caller's own request.
/// `post_chat` is the *only* place this is called — and, in turn, the only
/// function any typed request (`/api/chat`, `/api/generate`, the Anthropic
/// Messages API) actually goes through to reach llama-server (see its own
/// doc comment) — so none of those three construction sites need to
/// remember to apply this default themselves the way they used to.
fn apply_default_repeat_penalty_typed(oai_req: &mut OAIChatRequest) {
    if oai_req.repeat_penalty.is_none() {
        oai_req.repeat_penalty = Some(DEFAULT_REPEAT_PENALTY);
    }
}

/// Whether a request bound for `target` may carry `repeat_penalty`.
///
/// It is a llama.cpp extension, not an OpenAI field. Sending it to a
/// local backend is the whole point of [`DEFAULT_REPEAT_PENALTY`];
/// sending it to a provider is at best ignored and at worst a 400, since
/// OpenAI rejects unrecognized arguments outright. A caller that asked
/// for one explicitly is in the same position, so a remote request drops
/// the field either way.
fn repeat_penalty_applies(target: &Target) -> bool {
    !target.is_remote()
}

/// Makes a chat completion acceptable to the provider it is bound for; the
/// work is [`crate::wire::openai::provider_compat`], which `remote` and what
/// is known of its model ([`Facts::for_provider`]) say how to do.
fn provider_compat(remote: &RemoteTarget, req: &mut serde_json::Value) {
    crate::wire::openai::provider_compat(
        req,
        &crate::wire::openai::Upstream {
            provider: &remote.provider,
            model: &remote.model,
            wire: remote.wire,
            refuses_stream_options: remote.refuses_stream_options(),
        },
        &crate::reasoning::Facts::for_provider(&remote.provider, &remote.model),
    );
}

/// A chat completion's body from any target: OpenAI-shaped bytes,
/// whatever the provider spoke.
type ChatBody = futures::stream::BoxStream<'static, reqwest::Result<Bytes>>;

/// A chat completion's answer from upstream, before anything reads it.
/// Always OpenAI-shaped: a [`Wire::Anthropic`] reply has already been
/// translated (see [`send_chat_completion`]), so every consumer reads
/// one dialect.
struct ChatUpstream {
    status: StatusCode,
    /// The provider's response headers (`request-id`, rate limits,
    /// `Retry-After`), minus any describing a body since replaced.
    headers: HeaderMap,
    body: ChatBody,
}

impl ChatUpstream {
    /// Wraps a provider's answer unchanged.
    fn relay(resp: reqwest::Response) -> Self {
        Self {
            status: resp.status(),
            headers: resp.headers().clone(),
            body: resp.bytes_stream().boxed(),
        }
    }

    /// The provider's headers with a translated body of `content_type`
    /// in place of the one they described.
    fn translated(resp: &reqwest::Response, content_type: &'static str) -> HeaderMap {
        let mut headers = resp.headers().clone();
        headers.remove(reqwest::header::CONTENT_LENGTH);
        headers.remove(reqwest::header::TRANSFER_ENCODING);
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static(content_type),
        );
        headers
    }

    /// Reads the whole body; a read error ends it early.
    async fn text(self) -> String {
        String::from_utf8_lossy(&collect_body(self.body).await).into_owned()
    }
}

/// Everything a body stream yields until it ends or fails.
async fn collect_body(mut body: ChatBody) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(Ok(chunk)) = body.next().await {
        out.extend_from_slice(&chunk);
    }
    out
}

/// POSTs one OpenAI chat-completion request to `target` in the wire it
/// speaks and returns the answer OpenAI-shaped.
///
/// An OpenAI target, local backend or peer gets `req` as-is on
/// [`CHAT_COMPLETIONS_ROUTE`]. An Anthropic target gets it translated by
/// [`upstream_anthropic::from_chat_request`] onto [`upstream_anthropic::MESSAGES_ROUTE`]
/// and the reply translated back by [`upstream_anthropic::StreamConverter`]:
/// streamed when the caller streams, folded into one object otherwise.
/// `response_model` is the name that translation echoes back.
///
/// A non-2xx is returned as-is so a caller can relay the provider's own
/// error. Only a request the Messages API cannot carry fails here (400).
async fn send_chat_completion<T: Serialize + ?Sized>(
    client: &Client,
    target: &Target,
    req: &T,
    response_model: &str,
) -> Result<ChatUpstream, AppError> {
    let upstream = send_chat_to(client, target, req, response_model).await?;
    Ok(inference::watch_chat(upstream))
}

/// [`send_chat_completion`], before the metrics watch the answer.
async fn send_chat_to<T: Serialize + ?Sized>(
    client: &Client,
    target: &Target,
    req: &T,
    response_model: &str,
) -> Result<ChatUpstream, AppError> {
    let Target::Remote(remote) = target else {
        let resp = target
            .send(target.authorize(client.post(target.url(CHAT_COMPLETIONS_ROUTE)).json(req)))
            .await
            .with_context(|| format!("send to {}", target.describe()))?;
        let upstream = ChatUpstream::relay(resp);
        if matches!(target, Target::Local(_)) && upstream.status == StatusCode::BAD_REQUEST {
            return retry_merging_roles(client, target, req, upstream).await;
        }
        return Ok(upstream);
    };

    let mut req = serde_json::to_value(req).context("serialize chat request")?;
    provider_compat(remote, &mut req);
    if remote.wire == Wire::OpenAi {
        let resp = target
            .send(target.authorize(client.post(target.url(CHAT_COMPLETIONS_ROUTE)).json(&req)))
            .await
            .with_context(|| format!("send to {}", target.describe()))?;
        let mut upstream = ChatUpstream::relay(resp);
        upstream.body = usage::read_reply(
            &remote.provider,
            crate::usage::Dialect::OpenAi,
            &upstream.headers,
            upstream.body,
        );
        return Ok(upstream);
    }

    let messages_req = upstream_anthropic::upstream_request(&req, remote.max_output)
        .map_err(|e| AppError(e, StatusCode::BAD_REQUEST))?;
    let streaming = messages_req.streaming;
    let mut upstream =
        target.authorize(client.post(target.url(upstream_anthropic::MESSAGES_ROUTE)));
    if let Some(beta) = messages_req.beta {
        upstream = upstream.header("anthropic-beta", beta);
    }
    let resp = target
        .send(upstream.json(&messages_req.body))
        .await
        .with_context(|| format!("send to {}", target.describe()))?;
    if !resp.status().is_success() {
        return Ok(ChatUpstream::relay(resp));
    }

    let mut converter = messages_req.converter(response_model);
    let content_type = if streaming {
        "text/event-stream"
    } else {
        "application/json"
    };
    let headers = ChatUpstream::translated(&resp, content_type);
    let body = usage::read_reply(
        &remote.provider,
        crate::usage::Dialect::Anthropic,
        &resp.headers().clone(),
        resp.bytes_stream().boxed(),
    );
    if !streaming {
        let lines: Vec<String> = bytes_to_lines(body).collect().await;
        for line in &lines {
            converter.line(line);
        }
        converter.finish();
        // A 200 whose stream errored or ended early is a gateway failure,
        // not a truncated success.
        let (status, body) = match converter.error() {
            Some(error) => (
                StatusCode::BAD_GATEWAY,
                serde_json::json!({ "error": error }),
            ),
            None if !converter.finished() => (
                StatusCode::BAD_GATEWAY,
                serde_json::json!({ "error": {
                    "message": format!("{} closed the stream before finishing", target.describe()),
                    "type": "server_error",
                } }),
            ),
            None => (StatusCode::OK, converter.completion()),
        };
        let body = Bytes::from(serde_json::to_vec(&body).unwrap_or_default());
        return Ok(ChatUpstream {
            status,
            headers,
            body: futures::stream::once(futures::future::ready(Ok(body))).boxed(),
        });
    }

    // A trailing `None` lets the converter close a stream the provider
    // ended without `message_stop`.
    let body = bytes_to_lines(body)
        .map(Some)
        .chain(futures::stream::once(futures::future::ready(None)))
        .map(move |line| {
            let out = match line {
                Some(line) => converter.line(&line),
                None => converter.finish(),
            };
            Ok(Bytes::from(out))
        })
        .boxed();
    Ok(ChatUpstream {
        status: StatusCode::OK,
        headers,
        body,
    })
}

/// `refused`, a local backend's 400 for `req`: if its chat template refused
/// adjacent same-role messages, `req` sent again with them merged, else
/// `refused` as it came.
async fn retry_merging_roles<T: Serialize + ?Sized>(
    client: &Client,
    target: &Target,
    req: &T,
    refused: ChatUpstream,
) -> Result<ChatUpstream, AppError> {
    let ChatUpstream {
        status,
        headers,
        body,
    } = refused;
    let reply = Bytes::from(collect_body(body).await);
    let sent = serde_json::to_vec(req).context("serialize chat request")?;
    if let Some(merged) = openai::merged_after_refusal(target, status, &reply, &sent) {
        let resp = target
            .send(
                target
                    .authorize(client.post(target.url(CHAT_COMPLETIONS_ROUTE)))
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(merged),
            )
            .await
            .with_context(|| format!("send to {}", target.describe()))?;
        return Ok(ChatUpstream::relay(resp));
    }
    Ok(ChatUpstream {
        status,
        headers,
        body: futures::stream::once(futures::future::ready(Ok(reply))).boxed(),
    })
}

/// POSTs oai_req to url and returns the still-streaming, OpenAI-shaped
/// body, converting a non-2xx status into an AppError carrying the
/// backend's error body.
/// The *only* function that actually sends an `OAIChatRequest` to
/// llama-server — every caller (`collect_completion` and `stream_ollama`)
/// goes through this one function, which is what lets
/// `apply_default_repeat_penalty_typed` above resolve `repeat_penalty`
/// exactly once instead of at every construction site.
async fn post_chat(
    client: &Client,
    target: &Target,
    oai_req: &mut OAIChatRequest,
) -> Result<ChatBody, AppError> {
    if repeat_penalty_applies(target) {
        apply_default_repeat_penalty_typed(oai_req);
    } else {
        oai_req.repeat_penalty = None;
    }
    if target.is_remote() {
        crate::wire::openai::ask_for_json(oai_req);
    }
    // Typed callers build their own chunks and never read the model.
    let upstream = send_chat_completion(client, target, &*oai_req, &oai_req.model).await?;
    chat_body(target, upstream).await
}

/// A successful chat completion's still-streaming body, or the backend's
/// refusal as the client's error.
async fn chat_body(target: &Target, upstream: ChatUpstream) -> Result<ChatBody, AppError> {
    if !upstream.status.is_success() {
        let status = upstream.status;
        let body = upstream.text().await;
        let message = format!("{} {status}: {body}", target.describe());
        // Same message either way; the marker lets a hybrid pair retry
        // on its hosted half (see send_with_hybrid_fallback).
        let (error, status) = match target {
            // A prompt past the context can never succeed: a 400, as
            // `/v1/chat/completions` relays it, not a 500 clients retry.
            Target::Local(_) => match context_overflow_message(status, &body) {
                Some(refusal) => (
                    anyhow::Error::new(ContextOverflow { message, refusal }),
                    StatusCode::BAD_REQUEST,
                ),
                None => (anyhow!("{message}"), remote_status(target, status)),
            },
            _ => (anyhow!("{message}"), remote_status(target, status)),
        };
        // A provider's own 4xx is the actionable answer (a bad key must
        // reach the user as 401), as is a local 400; any other local
        // failure stays a 500.
        return Err(AppError(error, status));
    }
    Ok(upstream.body)
}

/// A local backend's refusal of a request as larger than its context,
/// as [`post_chat`] reports it. Displays as the plain error would.
#[derive(Debug)]
struct ContextOverflow {
    message: String,
    /// The backend's own wording, for the fallback log line.
    refusal: String,
}

impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ContextOverflow {}

/// The backend's own message if an unsuccessful response is a prompt
/// that did not fit its context: llama-server's
/// `exceed_context_size_error`, or the wording llama-server and vLLM
/// use for it. `body` may carry a prefix before the JSON, as
/// [`post_chat`]'s message does.
fn context_overflow_message(status: StatusCode, body: &str) -> Option<String> {
    if status != StatusCode::BAD_REQUEST {
        return None;
    }
    let json = &body[body.find('{')?..];
    let value: serde_json::Value = serde_json::from_str(json).ok()?;
    let error = &value["error"];
    let message = error["message"]
        .as_str()
        .or_else(|| value["message"].as_str())
        .unwrap_or("");
    let overflow = error["type"] == "exceed_context_size_error"
        || message.contains("exceeds the available context size")
        || message.contains("maximum context length is");
    overflow.then(|| message.to_string())
}

/// The status llmman reports for an unsuccessful upstream response.
///
/// A [`Target::Local`] backend failing is llmman's own problem, so it
/// stays a 500 (bar a prompt past the context: see `chat_body`), except
/// the 400 llama-server answers a request it will not serve with: that is
/// the caller's to fix, and a 5xx would be retried. A provider's 4xx is
/// about the caller's request or credentials, so it is passed through;
/// anything else from a provider is a bad gateway. A peer already applied
/// this mapping, so its status stands.
fn remote_status(target: &Target, upstream: StatusCode) -> StatusCode {
    match target {
        Target::Local(_) if upstream == StatusCode::BAD_REQUEST => upstream,
        Target::Local(_) => StatusCode::INTERNAL_SERVER_ERROR,
        Target::Peer(_) => upstream,
        Target::Remote(_) if upstream.is_client_error() => upstream,
        Target::Remote(_) => StatusCode::BAD_GATEWAY,
    }
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------

/// The query of `GET /props`, as llama-server's router mode reads it.
#[derive(Deserialize)]
struct PropsQuery {
    /// Whose props to answer with; without it, the router's own.
    #[serde(default)]
    model: Option<String>,
}

/// How long a loaded llama-server has to answer `/props`.
const PROPS_TIMEOUT: Duration = Duration::from_secs(5);

/// `GET /props`: the router's own, or with `?model=` that model's
/// llama-server's (real context window, slots, modalities, chat template).
/// A model that is not a loaded llama-server is a 404, so the client falls
/// back to its own defaults. Unlike llama-server's router this never loads
/// one (`autoload` is ignored): a GET that starts a model is one any web
/// page could send.
async fn handle_props(
    State(state): State<AppState>,
    Checked(Query(query)): Checked<Query<PropsQuery>>,
) -> Result<Response, AppError> {
    let Some(model) = query
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    else {
        return Ok(Json(router_props()).into_response());
    };
    let claimed = if crate::providers::is_remote_ref(model) {
        None
    } else {
        claim_llama_server(&state, &running_key(&state, model)).await
    };
    let (port, guard) = claimed.ok_or_else(|| {
        AppError::status(
            StatusCode::NOT_FOUND,
            format!("no props for '{model}': it is not a loaded llama-server model"),
        )
    })?;
    let props = backend_json(&state.0.client, port, "/props", PROPS_TIMEOUT).await;
    guard.release_idle();
    let props = props.map_err(|e| {
        AppError::status(
            StatusCode::BAD_GATEWAY,
            format!("inference backend /props: {e}"),
        )
    })?;
    Ok(Json(props).into_response())
}

/// `key`'s model, claimed so an eviction or the idle reaper leaves it alone
/// meanwhile, if it is a loaded llama-server. Release the claim with
/// `release_idle`: asking is not using.
async fn claim_llama_server(state: &AppState, key: &str) -> Option<(u16, ActivityGuard)> {
    let (port, guard) = match check_running(state, key).await {
        Some(claimed) => claimed,
        None => {
            // Loaded by digest, which a tag reaches as `ensure_model` does.
            let digest = OciStore::open(&state.0.store_path)
                .and_then(|store| store.find(key))
                .ok()?
                .digest;
            let (_, port, guard) =
                check_running_by_digest(state, key, &digest, None, &mut None).await?;
            (port, guard)
        }
    };
    if local_engine(state, &Target::Local(port)).await == Some(Engine::LlamaServer) {
        return Some((port, guard));
    }
    guard.release_idle();
    None
}

/// A minimal llama.cpp-compatible /props reply in ROUTER mode, for
/// clients that probe it to learn they are talking to a multi-model
/// server. llmman's own web UI does not use it.
fn router_props() -> serde_json::Value {
    serde_json::json!({
        "role": "router",
        "total_slots": 0,
        "model_path": "",
        "chat_template": "",
        "bos_token": "",
        "eos_token": "",
        "build_info": env!("LLMMAN_VERSION"),
        "modalities": { "vision": false, "audio": false },
        "default_generation_settings": {
            "id": 0,
            "id_task": 0,
            "n_ctx": 4096,
            "speculative": false,
            "is_processing": false,
            "params": {
                "n_predict": -1,
                "seed": 0,
                "temperature": 0.8,
                "dynatemp_range": 0.0,
                "dynatemp_exponent": 1.0,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.05,
                "top_n_sigma": 0.0,
                "xtc_probability": 0.0,
                "xtc_threshold": 0.1,
                "typ_p": 1.0,
                "repeat_last_n": 64,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "dry_multiplier": 0.0,
                "dry_base": 1.75,
                "dry_allowed_length": 2,
                "dry_penalty_last_n": -1,
                "dry_sequence_breakers": [],
                "mirostat": 0,
                "mirostat_tau": 5.0,
                "mirostat_eta": 0.1,
                "stop": [],
                "max_tokens": -1,
                "n_keep": 0,
                "n_discard": 0,
                "ignore_eos": false,
                "stream": true,
                "logit_bias": [],
                "n_probs": 0,
                "min_keep": 0,
                "grammar": "",
                "grammar_lazy": false,
                "grammar_triggers": [],
                "preserved_tokens": [],
                "chat_format": "",
                "reasoning_format": "",
                "reasoning_in_content": false,
                "generation_prompt": "",
                "samplers": ["top_k", "top_p", "min_p", "temperature"],
                "backend_sampling": false,
                "speculative.n_max": 16,
                "speculative.n_min": 5,
                "speculative.p_min": 0.9,
                "timings_per_token": false,
                "post_sampling_probs": false,
                "lora": []
            },
            "prompt": "",
            "next_token": {
                "has_next_token": false,
                "has_new_line": false,
                "n_remain": 0,
                "n_decoded": 0,
                "stopping_word": ""
            }
        }
    })
}

// -- llmman's own API --------------------------------------------------------
//
// `/llmman` is llmman's own, not a compatibility surface: no upstream API
// has a notion of a models.dev provider. `llmman providers`, `run
// --provider`, `list --provider` and `launch --provider` are all clients
// of the two routes below (see `cmd::providers`, and `crate::daemon` for
// the wire types), so the catalog lives in one process: the one that
// needs it to route upstream anyway, and whose key is spent for a request
// that presents none (see `resolve_remote_target`).

/// One entry in `GET /llmman/providers`.
///
/// A count, not the model ids: those are megabytes across the catalog,
/// and a caller wanting one provider's asks for it (`ProviderResponse`).
#[derive(Serialize)]
struct ProviderSummary {
    id: String,
    name: String,
    base_url: String,
    /// Absent for a configured provider that names no variable.
    #[serde(skip_serializing_if = "Option::is_none")]
    key_env: Option<String>,
    /// What is spoken at `base_url`: `openai` or `anthropic` (see
    /// [`crate::providers::Wire`]).
    wire: &'static str,
    /// Whether this daemon holds a credential for it: a key in its
    /// environment or `llmman.conf`, a stored login, or a key command or
    /// file.
    key_set: bool,
    /// Whether it would actually spend it for a request that presents no
    /// key of its own — `key_set` plus this daemon's own bind check, which
    /// only it can make (see `resolve_remote_target`). A client asking
    /// "will my keyless request work" has to read this, not `key_set`:
    /// its own `LLMMAN_HOST` says nothing about how the daemon is bound.
    key_usable: bool,
    /// Whether a keyless request is forwarded anyway (see
    /// `Provider::key_optional`).
    key_optional: bool,
    /// What the daemon would spend and whether it works; absent when it
    /// holds none. No secret, ever.
    #[serde(skip_serializing_if = "Option::is_none")]
    credential: Option<crate::credentials::Report>,
    /// How a credential is attached: `default` (the wire's own), `bearer`,
    /// `x-api-key`, `header` or `query`.
    auth: &'static str,
    models: usize,
}

impl ProviderSummary {
    fn new(state: &AppState, p: &crate::providers::Provider) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            base_url: p.base_url.clone(),
            key_env: p.key_env.clone(),
            wire: p.wire.as_str(),
            key_set: p.has_credential(),
            key_usable: daemon_key_usable(state, p),
            key_optional: p.key_optional,
            credential: p.credential_report(),
            auth: p.auth.scheme.as_str(),
            models: p.models.len(),
        }
    }
}

/// Whether this daemon would spend its own key for a request that
/// presents none — the same conditions `resolve_remote_target` applies
/// (see `daemon_key_spendable`), minus the per-request cross-site check
/// no CLI can trip.
fn daemon_key_usable(state: &AppState, provider: &crate::providers::Provider) -> bool {
    provider.has_credential() && daemon_key_spendable(state, None)
}

/// `GET /llmman/providers`.
#[derive(Serialize)]
struct ProvidersResponse {
    providers: Vec<ProviderSummary>,
}

/// `GET /llmman/providers/:id` — one provider, with its models.
#[derive(Serialize)]
struct ProviderResponse {
    id: String,
    name: String,
    base_url: String,
    /// See [`ProviderSummary::key_env`].
    #[serde(skip_serializing_if = "Option::is_none")]
    key_env: Option<String>,
    /// See [`ProviderSummary::wire`].
    wire: &'static str,
    key_set: bool,
    /// See [`ProviderSummary::key_usable`].
    key_usable: bool,
    /// See [`ProviderSummary::key_optional`].
    key_optional: bool,
    /// See [`ProviderSummary::credential`].
    #[serde(skip_serializing_if = "Option::is_none")]
    credential: Option<crate::credentials::Report>,
    /// See [`ProviderSummary::auth`].
    auth: &'static str,
    models: Vec<ProviderModelResponse>,
}

/// One model in a [`ProviderResponse`].
#[derive(Serialize)]
struct ProviderModelResponse {
    id: String,
    /// Absent, not zero, where models.dev publishes no price: printing
    /// "unknown" as "free" lies about someone's bill.
    #[serde(skip_serializing_if = "Option::is_none")]
    cost: Option<ProviderCostResponse>,
    /// See [`crate::providers::Model::thinking`]; absent is not empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Vec<String>>,
    /// See [`crate::providers::Model::max_context`]; absent where the
    /// catalog names no window.
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<u64>,
    /// See [`crate::providers::Model::max_output`]; absent where the
    /// catalog names no ceiling.
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<u32>,
    /// See [`crate::providers::Caps`]: whether it answers chat, takes
    /// images in, and calls tools.
    chat: bool,
    vision: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<bool>,
    /// See [`crate::providers::Model::released`].
    #[serde(skip_serializing_if = "Option::is_none")]
    released: Option<String>,
}

impl ProviderModelResponse {
    /// A model of a provider defined in `llmman.conf`, known by its id alone.
    fn bare(id: String) -> Self {
        let caps = crate::providers::Caps::of_id(&id);
        Self::of(id, None, None, None, caps)
    }

    fn of(
        id: String,
        thinking: Option<Vec<String>>,
        context: Option<u64>,
        output: Option<u32>,
        caps: crate::providers::Caps,
    ) -> Self {
        Self {
            id,
            cost: None,
            thinking,
            context,
            output,
            chat: caps.chat,
            vision: caps.vision,
            tools: caps.tools,
            released: None,
        }
    }
}

/// US dollars per million tokens, models.dev's own unit (see
/// [`crate::providers::Cost`]).
#[derive(Serialize)]
struct ProviderCostResponse {
    input: f64,
    output: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_read: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_write: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<f64>,
}

impl ProviderResponse {
    fn new(state: &AppState, p: &crate::providers::Provider) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            base_url: p.base_url.clone(),
            key_env: p.key_env.clone(),
            wire: p.wire.as_str(),
            key_set: p.has_credential(),
            key_usable: daemon_key_usable(state, p),
            key_optional: p.key_optional,
            credential: p.credential_report(),
            auth: p.auth.scheme.as_str(),
            models: p
                .models
                .iter()
                .map(|m| ProviderModelResponse {
                    cost: m.cost.as_ref().map(|c| ProviderCostResponse {
                        input: c.input,
                        output: c.output,
                        cache_read: c.cache_read,
                        cache_write: c.cache_write,
                        reasoning: c.reasoning,
                    }),
                    released: m.released.clone(),
                    ..ProviderModelResponse::of(
                        m.id.clone(),
                        m.thinking.clone(),
                        m.max_context,
                        m.max_output,
                        m.caps,
                    )
                })
                .collect(),
        }
    }
}

/// The query of `GET /llmman/providers/:id`.
#[derive(Deserialize)]
struct ProviderQuery {
    /// The model the caller is about to use. Not a filter: it makes a
    /// catalog that lacks it be re-fetched before it is reported.
    #[serde(default)]
    model: Option<String>,
}

impl ProviderQuery {
    /// The hint, unless blank: a blank one would spend a download on nothing.
    fn model(&self) -> Option<&str> {
        self.model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
    }
}

/// `GET /llmman/providers` — every provider `--provider` accepts.
async fn handle_llmman_providers(
    State(state): State<AppState>,
) -> Result<impl IntoResponse, AppError> {
    let catalog = provider_catalog().await?;
    Ok(Json(ProvidersResponse {
        providers: catalog
            .iter()
            .map(|p| ProviderSummary::new(&state, p))
            .collect(),
    }))
}

/// `GET /llmman/providers/:id` — one provider, or a 404 naming
/// near-matches (see [`crate::providers::unknown_provider_error`]).
///
/// A configured provider's models come from its endpoint instead
/// ([`configured_provider_models`]).
async fn handle_llmman_provider(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    Checked(Query(query)): Checked<Query<ProviderQuery>>,
) -> Result<impl IntoResponse, AppError> {
    let catalog = match query.model() {
        Some(model) => provider_catalog_listing(&id, model).await?,
        None => provider_catalog().await?,
    };
    let provider = catalog.get(&id).ok_or_else(|| {
        AppError(
            crate::providers::unknown_provider_error(&id, &catalog),
            StatusCode::NOT_FOUND,
        )
    })?;
    let mut response = ProviderResponse::new(&state, provider);
    if provider.key_optional && provider.models.is_empty() {
        // A provider defined in llmman.conf: its models come from the
        // endpoint's own /v1/models, which names no window and no output
        // ceiling.
        response.models = configured_provider_models(&state, provider)
            .await
            .into_iter()
            .map(ProviderModelResponse::bare)
            .collect();
    }
    Ok(Json(response))
}

/// `GET /llmman/models`: every model `llmman launch` can offer, in one answer: each stored model,
/// and each provider with its models. Loads nothing; a configured provider's list is asked for only
/// when not asked lately ([`configured_models_cached`]).
#[derive(Serialize)]
struct ModelsResponse {
    local: Vec<ollama::LocalModelResponse>,
    providers: Vec<ProviderResponse>,
}

async fn handle_llmman_models(
    State(state): State<AppState>,
) -> Result<impl IntoResponse, AppError> {
    models_answer(&state, provider_catalog().await).await
}

/// [`handle_llmman_models`] for `catalog`, which may have failed: a machine with no catalog, no
/// configured provider and no route out is answered with its stored models and no provider.
async fn models_answer(
    state: &AppState,
    catalog: Result<Arc<crate::providers::Catalog>, AppError>,
) -> Result<Json<ModelsResponse>, AppError> {
    let catalog = catalog.unwrap_or_else(|e| {
        eprintln!("[llmman] no provider catalog for the model list: {:#}", e.0);
        Arc::default()
    });
    let local = ollama::local_models(state).await?;
    let mut providers: Vec<ProviderResponse> = catalog
        .iter()
        .map(|p| ProviderResponse::new(state, p))
        .collect();
    // `providers` follows the catalog's order, row for row.
    let configured: Vec<(usize, &crate::providers::Provider)> = catalog
        .iter()
        .enumerate()
        .filter(|(_, p)| p.key_optional && p.models.is_empty())
        .collect();
    let listed = futures::future::join_all(
        configured
            .iter()
            .map(|(_, provider)| configured_models_cached(state, provider)),
    )
    .await;
    for ((i, _), ids) in configured.into_iter().zip(listed) {
        providers[i].models = ids.into_iter().map(ProviderModelResponse::bare).collect();
    }
    Ok(Json(ModelsResponse { local, providers }))
}

/// How long a configured provider's model list is reused: a launch should
/// not wait on an endpoint that was just asked.
const CONFIGURED_MODELS_TTL: Duration = Duration::from_secs(300);
/// An endpoint that did not answer is left alone for less.
const CONFIGURED_MODELS_RETRY: Duration = Duration::from_secs(60);

/// What [`configured_provider_models`] last found for each provider, and when.
static CONFIGURED_MODELS: LazyLock<StdMutex<ConfiguredModels>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));

/// The ids found for each provider, and when.
type ConfiguredModels = HashMap<String, (Instant, Vec<String>)>;

/// [`configured_provider_models`], not asked again within
/// [`CONFIGURED_MODELS_TTL`] (an empty answer, [`CONFIGURED_MODELS_RETRY`]).
async fn configured_models_cached(
    state: &AppState,
    provider: &crate::providers::Provider,
) -> Vec<String> {
    let fresh = |at: Instant, ids: &[String]| {
        let ttl = if ids.is_empty() {
            CONFIGURED_MODELS_RETRY
        } else {
            CONFIGURED_MODELS_TTL
        };
        at.elapsed() < ttl
    };
    if let Some((at, ids)) = CONFIGURED_MODELS.lock().unwrap().get(&provider.id) {
        if fresh(*at, ids) {
            return ids.clone();
        }
    }
    let asked = Instant::now();
    let ids = configured_provider_models(state, provider).await;
    remember_configured_models(&provider.id, asked, &ids);
    ids
}

/// Keeps `ids`, found by a fetch begun at `asked`, unless a fetch begun
/// later already stored its own: a slower, older one must not replace it.
fn remember_configured_models(provider: &str, asked: Instant, ids: &[String]) {
    let mut held = CONFIGURED_MODELS.lock().unwrap();
    if held.get(provider).is_none_or(|(at, _)| *at < asked) {
        held.insert(provider.to_string(), (asked, ids.to_vec()));
    }
}

/// `POST /llmman/sessions`: the keys of one `llmman launch`, by provider id.
#[derive(Deserialize)]
struct OpenSessionBody {
    keys: HashMap<String, String>,
}

/// What opening a session answers: the token the agent sends instead of a key.
#[derive(Debug, Serialize)]
struct OpenSessionResponse {
    token: String,
}

/// `POST /llmman/sessions` (see [`sessions`]). Refused from another site's
/// page, which could otherwise churn out the sessions of real launches.
async fn handle_open_session(
    headers: HeaderMap,
    Json(body): Json<OpenSessionBody>,
) -> Result<(StatusCode, Json<OpenSessionResponse>), AppError> {
    if is_cross_site(Some(&headers)) {
        return Err(AppError(
            anyhow!("sessions cannot be opened from another site's page"),
            StatusCode::FORBIDDEN,
        ));
    }
    let token = sessions::open(body.keys).map_err(|e| {
        let status = if e.is::<sessions::Full>() {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::BAD_REQUEST
        };
        AppError(e, status)
    })?;
    Ok((StatusCode::CREATED, Json(OpenSessionResponse { token })))
}

/// `DELETE /llmman/sessions`: closes the session whose token is the bearer.
async fn handle_close_session(headers: HeaderMap) -> StatusCode {
    match client_api_key(Some(&headers)) {
        Some(token) if sessions::close(&token) => StatusCode::NO_CONTENT,
        _ => StatusCode::NOT_FOUND,
    }
}

/// `PUT /llmman/providers/:id/key`.
#[derive(Deserialize)]
struct ProviderKeyBody {
    api_key: String,
}

/// What `PUT|DELETE /llmman/providers/:id/key` answer: never the key.
#[derive(Serialize)]
struct ProviderKeyResponse {
    id: String,
    /// See [`ProviderSummary::key_usable`].
    key_usable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_env: Option<String>,
    /// The provider's environment variable is set in the daemon's
    /// environment: it wins over the stored key (see
    /// `crate::providers::key_for`).
    env_override: bool,
}

/// `PUT /llmman/providers/:id/key`: stores the key in the per-user
/// llmman.conf, as `llmman config set providers.<id>.api_key` does, and
/// spends it from the next request on.
async fn handle_set_provider_key(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    headers: HeaderMap,
    Json(body): Json<ProviderKeyBody>,
) -> Result<Json<ProviderKeyResponse>, AppError> {
    let key = body.api_key.trim();
    if key.is_empty() || key.contains(['\n', '\r']) {
        return Err(AppError(
            anyhow!("api_key must be one non-blank line"),
            StatusCode::BAD_REQUEST,
        ));
    }
    store_provider_key(state, headers, id, Some(key.to_string())).await
}

/// `DELETE /llmman/providers/:id/key`: removes the per-user llmman.conf's
/// key. One in `/etc/llmman/llmman.conf` or the environment still applies,
/// which `key_usable` shows.
async fn handle_delete_provider_key(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    headers: HeaderMap,
) -> Result<Json<ProviderKeyResponse>, AppError> {
    store_provider_key(state, headers, id, None).await
}

async fn store_provider_key(
    state: AppState,
    headers: HeaderMap,
    id: String,
    key: Option<String>,
) -> Result<Json<ProviderKeyResponse>, AppError> {
    if let Some(reason) = provider_key_write_refusal(&state, &headers) {
        return Err(AppError(anyhow!(reason), StatusCode::FORBIDDEN));
    }
    let catalog = provider_catalog().await?;
    if catalog.get(&id).is_none() {
        return Err(AppError(
            crate::providers::unknown_provider_error(&id, &catalog),
            StatusCode::NOT_FOUND,
        ));
    }
    let path = crate::config::provider_key_file()
        .ok_or_else(|| anyhow!("no home directory to hold llmman.conf"))?;
    let provider_id = id.clone();
    let written = tokio::task::spawn_blocking(move || {
        crate::cmd::config::write_provider_key(&path, &provider_id, key.as_deref())
    })
    .await
    .map_err(|e| anyhow!("writing llmman.conf: {e}"))?;
    // A parse error quotes the offending line, which may be an
    // `api_key = …`: the detail is for the daemon's log only.
    if let Err(e) = written {
        eprintln!("[llmman] provider key for {id} not updated: {e:#}");
        return Err(AppError(
            anyhow!(
                "could not update the provider key in llmman.conf; \
                 llmman serve's log says why"
            ),
            StatusCode::INTERNAL_SERVER_ERROR,
        ));
    }
    let provider = catalog.get(&id).expect("looked up above");
    let key_env = provider.key_env.clone();
    let env_override = key_env
        .as_deref()
        .and_then(crate::providers::key_from_env)
        .is_some();
    Ok(Json(ProviderKeyResponse {
        key_usable: daemon_key_usable(&state, provider),
        id,
        key_env,
        env_override,
    }))
}

/// Why this request may not set a provider key, or `None` when it may:
/// the same condition as spending one ([`daemon_key_spendable`]). A
/// daemon others can reach without a key of its own must not let them
/// plant one, nor may a page on another site acting through the
/// operator's browser.
fn provider_key_write_refusal(state: &AppState, headers: &HeaderMap) -> Option<&'static str> {
    if daemon_key_spendable(state, Some(headers)) {
        None
    } else if is_cross_site(Some(headers)) {
        Some("provider keys cannot be set from another site's page")
    } else {
        Some(
            "llmman serve is reachable beyond loopback without LLMMAN_API_KEYS, \
             so provider keys cannot be set over HTTP; use `llmman config set` on that computer",
        )
    }
}

/// How long a configured provider gets to answer `GET /models`. Short:
/// this sits in front of `llmman launch`, and a box that is down should
/// cost a moment, not a hang.
const CONFIGURED_MODELS_TIMEOUT: Duration = Duration::from_secs(5);

/// The model ids an OpenAI-wire configured provider reports at
/// `GET {base_url}/models`, or none when it cannot or does not: the
/// listing is a convenience, and an endpoint without it still takes
/// requests. The daemon's own key is sent under the same bind rule as
/// for a request (`daemon_key_usable`).
async fn configured_provider_models(
    state: &AppState,
    provider: &crate::providers::Provider,
) -> Vec<String> {
    #[derive(Deserialize)]
    struct ModelsResponse {
        #[serde(default)]
        data: Vec<ModelEntry>,
    }
    #[derive(Deserialize)]
    struct ModelEntry {
        id: String,
    }

    if provider.wire != Wire::OpenAi {
        return Vec::new();
    }
    let url = provider.url("/v1/models");
    let req = state.0.client.get(&url).timeout(CONFIGURED_MODELS_TIMEOUT);
    // A credential that cannot be resolved is a listing without one.
    let credential = if daemon_key_usable(state, provider) {
        provider_credential(provider).await.ok().flatten()
    } else {
        None
    };
    let auth = if daemon_key_spendable(state, None) {
        provider.auth.clone()
    } else {
        provider.auth.scheme_only()
    };
    let req = auth.apply(provider.wire, req, credential.as_ref());
    let signer = credential.as_ref().and_then(|c| c.signer.clone());
    let listed: anyhow::Result<ModelsResponse> = async {
        let resp = crate::authscheme::send(req, signer.as_deref())
            .await?
            .error_for_status()
            .map_err(reqwest::Error::without_url)?;
        Ok(resp.json::<ModelsResponse>().await?)
    }
    .await;
    match listed {
        Ok(models) => {
            let mut ids: Vec<String> = models.data.into_iter().map(|m| m.id).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        Err(e) => {
            crate::debug_log!("provider {}: GET {url} failed: {e}", provider.id);
            Vec::new()
        }
    }
}

// ---------------------------------------------------------------------------
// CORS — mirrors Ollama's gin-contrib/cors setup (AllowWildcard +
// AllowOrigins). `origin_matches` is this crate's own stand-in for its
// wildcard matching (tower-http has no glob support built in).
// ---------------------------------------------------------------------------

/// Default CORS origin patterns, matching Ollama's own hardcoded
/// localhost/127.0.0.1/0.0.0.0 set (minus its desktop-app-only schemes —
/// llmman has no desktop app).
fn default_allowed_origins() -> Vec<String> {
    let mut origins = Vec::new();
    for host in ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"] {
        for scheme in ["http", "https"] {
            origins.push(format!("{scheme}://{host}"));
            origins.push(format!("{scheme}://{host}:*"));
        }
    }
    origins
}

/// `LLMMAN_ORIGINS` (comma-separated, mirrors `OLLAMA_ORIGINS`) plus
/// [`default_allowed_origins`]'s fixed set, always.
fn allowed_origins_from_env() -> Vec<String> {
    let mut origins: Vec<String> = std::env::var("LLMMAN_ORIGINS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    origins.extend(default_allowed_origins());
    origins
}

/// A single `*` anywhere in `pattern` matches any substring there (e.g.
/// `https://*.example.com`, or a bare `*` for "allow everything") —
/// matches `gin-contrib/cors`'s own `AllowWildcard`, which Ollama's CORS
/// setup enables. A second `*` never matches (single-wildcard only, same
/// as that library). No `*` at all requires a byte-for-byte match.
fn origin_matches(origin: &str, pattern: &str) -> bool {
    match pattern.split_once('*') {
        Some((prefix, suffix)) if !suffix.contains('*') => {
            origin.len() >= prefix.len() + suffix.len()
                && origin.starts_with(prefix)
                && origin.ends_with(suffix)
        }
        Some(_) => false,
        None => origin == pattern,
    }
}

/// This daemon's CORS layer: any method/header, but `Origin` must match
/// [`allowed_origins_from_env`].
fn cors_layer() -> tower_http::cors::CorsLayer {
    let patterns = allowed_origins_from_env();
    tower_http::cors::CorsLayer::new()
        .allow_methods(tower_http::cors::AllowMethods::any())
        .allow_headers(tower_http::cors::AllowHeaders::any())
        .allow_origin(tower_http::cors::AllowOrigin::predicate(
            move |origin, _parts| {
                origin
                    .to_str()
                    .is_ok_and(|origin| patterns.iter().any(|p| origin_matches(origin, p)))
            },
        ))
}

// ---------------------------------------------------------------------------
// llama-server binary resolution
// ---------------------------------------------------------------------------

/// `crate::mediagen` debugging knobs and the ASR worker's CPU switch, forwarded to the spawned backend.
pub const MEDIAGEN_ENV_PASSTHROUGH_VARS: &[&str] =
    &["MEDIAGEN_DUMP", "MEDIAGEN_VAE_TILE", "LLMMAN_ASR_CPU"];

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// Records every response this router produces into [`crate::metrics`].
///
/// The route label is axum's `MatchedPath` — the route template
/// (`/llmman/providers/:id`), never the path the client asked for. That
/// is what bounds the label set to the router below instead of to
/// traffic. An unmatched request carries no `MatchedPath` and is not
/// counted: there is no route to attribute it to, and labelling by the
/// requested path is how a metrics endpoint acquires unbounded
/// cardinality. A flood of 404s to unknown paths is therefore invisible
/// here.
///
/// Two clocks, because on the streaming routes (`/api/chat`,
/// `/v1/chat/completions`, ...) they measure different things and only
/// one of them is latency. `llmman_http_request_ttfb_seconds` stops when
/// the response *headers* are ready — that is what moves when a load
/// stalls or the queue backs up. `llmman_http_request_duration_seconds`
/// stops when the body ends, which mostly tracks how many tokens were
/// asked for; graphing that as latency would make every long completion
/// look like a regression, and graphing only TTFB would hide a stream
/// that stalls after its first byte.
///
/// The body outlives this function, so the second clock is stopped by a
/// guard moved into the stream — the same idiom `proxy` already uses to
/// hold an `ActivityGuard` until a completion finishes. A client that
/// disconnects early drops the stream, so that records too: the request
/// did end. Only a body of unknown length is wrapped that way; see the
/// comment on the size-hint branch for what wrapping the rest would cost.
///
/// The scrape route is instrumented like any other, so
/// `route="/metrics"` reports what a scrape costs. Exclude that
/// label when the question is application latency.
async fn track_metrics(req: Request, next: Next) -> Response {
    // Cloned, not copied into a `String`: `MatchedPath` is a handle around
    // an `Arc<str>`, and `record_request` only takes ownership of a route
    // the first time it sees one. The clone is needed at all because
    // `next.run` consumes the request.
    let route = req.extensions().get::<MatchedPath>().cloned();
    let started = Instant::now();
    let response = next.run(req).await;
    let Some(route) = route else {
        return response;
    };
    metrics::record_request(
        route.as_str(),
        response.status().as_u16(),
        started.elapsed(),
    );

    let (parts, body) = response.into_parts();
    if body.size_hint().exact().is_some() {
        // A body already in memory when the headers go out has no
        // generation left to time, so the second clock would read the
        // same as the first — and wrapping it would cost the response
        // its `Content-Length`, which hyper derives from the size hint a
        // wrapped stream no longer has. Every JSON reply on the daemon
        // would become chunked to measure nothing. The bodies with no
        // exact size are the streaming ones, already chunked either way.
        metrics::record_response_body(route.as_str(), started.elapsed());
        return Response::from_parts(parts, body);
    }

    let timer = ResponseBodyTimer {
        route: route.as_str().to_string(),
        started,
    };
    let body = Body::from_stream(body.into_data_stream().map(move |chunk| {
        // Borrowed, not used: this is what moves `timer` into the stream
        // so it drops with the body rather than at the end of this
        // function. Same trick as `proxy`'s `ActivityGuard`.
        let _timer = &timer;
        chunk
    }));
    Response::from_parts(parts, body)
}

/// Appends each generation request's prompt to the log `llmman log`
/// reads (`crate::promptlog`). The body goes through the same `Bytes`
/// extractor the handlers use, so the size limit and its 413 are
/// unchanged; the handler then reads it back from memory.
async fn record_prompt(State(state): State<AppState>, req: Request, next: Next) -> Response {
    use axum::extract::FromRequestParts;

    let Some(log) = state.0.prompt_log.as_deref() else {
        return next.run(req).await;
    };
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_string())
        .filter(|r| crate::promptlog::is_generation_route(r));
    // Not a prompt: another method (a 405 ahead), or the forged cross-site
    // request that `refuse_cross_site`, which runs after this layer, refuses.
    let Some(route) = route
        .filter(|_| req.method() == axum::http::Method::POST && !forged_cross_site(req.headers()))
    else {
        return next.run(req).await;
    };
    let (mut parts, body) = req.into_parts();
    let selected_model = if route == "/gemini/:model/*gemini_path" {
        let model = UrlPath::<(String, String)>::from_request_parts(&mut parts, &())
            .await
            .ok()
            .and_then(|UrlPath((encoded_model, path))| {
                let (path_model, method) = gemini_method(&path)?;
                if !method.generates() {
                    return None;
                }
                let pinned = base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .decode(encoded_model)
                    .ok()
                    .and_then(|bytes| String::from_utf8(bytes).ok())?;
                Some(routed_model(pinned, path_model))
            });
        let Some(model) = model else {
            return next.run(Request::from_parts(parts, body)).await;
        };
        Some(model)
    } else if route == "/v1beta/models/*path" {
        let path = UrlPath::<String>::from_request_parts(&mut parts, &()).await;
        let model = path.ok().and_then(|UrlPath(path)| {
            let (model, method) = gemini_method(&path)?;
            method.generates().then(|| model.to_string())
        });
        let Some(model) = model else {
            return next.run(Request::from_parts(parts, body)).await;
        };
        Some(model)
    } else {
        None
    };
    let body = match Bytes::from_request(Request::from_parts(parts.clone(), body), &()).await {
        Ok(body) => body,
        Err(rejection) => return apierror::rejected(rejection).await.into_response(),
    };
    let client = parts
        .headers
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok());
    if let Some(mut entry) = crate::promptlog::entry(&route, &body, client, now_rfc3339()) {
        if let Some(model) = selected_model {
            entry.model = model;
        }
        crate::promptlog::append_later("prompt log", log, &entry);
        parts
            .extensions
            .insert(crate::promptlog::PromptId(entry.id));
    }
    next.run(Request::from_parts(parts, Body::from(body))).await
}

/// Lets the Ollama routes take a JSON body under any `Content-Type`, as
/// ollama does (gin's `ShouldBindJSON` ignores the header): `curl -d`
/// sends a form type, a browser `fetch` sends `text/plain`, some SDKs
/// send none, and axum's `Json` 415s all of them. Rewriting the header
/// before extraction closes that; a non-JSON body still gets the 400.
///
/// A non-JSON POST carrying an `Origin` that `cors_layer` wouldn't allow
/// is a browser's "simple" request that skipped preflight; it is refused
/// outright, since `/api/blobs` reads a raw body and `/api/pull` or
/// `/api/create` would otherwise be drivable from any page.
async fn accept_any_content_type(mut req: Request, next: Next) -> Response {
    if forged_cross_site(req.headers()) {
        return cross_site_refused().into_response();
    }
    if !has_json_content_type(req.headers()) {
        req.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
    }
    next.run(req).await
}

/// The 403 for a request from a page `cors_layer` wouldn't allow.
fn cross_site_refused() -> AppError {
    AppError::status(StatusCode::FORBIDDEN, "cross-site request refused")
}

/// A POST route that takes an upload (up to [`TRANSCRIPTION_BODY_LIMIT_BYTES`]).
/// A forged cross-site request is refused before its body is buffered.
fn upload_route<H, T>(handler: H) -> axum::routing::MethodRouter<AppState>
where
    H: axum::handler::Handler<T, AppState>,
    T: 'static,
{
    post(handler)
        .layer(DefaultBodyLimit::max(TRANSCRIPTION_BODY_LIMIT_BYTES))
        .layer(middleware::from_fn(refuse_cross_site))
}

/// Refuses a forged cross-site request (see [`forged_cross_site`]) before
/// its handler runs: CORS keeps the page from reading the reply, not the
/// handler from pulling or loading a model.
async fn refuse_cross_site(req: Request, next: Next) -> Response {
    if forged_cross_site(req.headers()) {
        return cross_site_refused().into_response();
    }
    next.run(req).await
}

fn has_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(is_json_content_type)
}

/// A browser "simple" request from a page `cors_layer` wouldn't allow —
/// what `accept_any_content_type` refuses.
fn forged_cross_site(headers: &HeaderMap) -> bool {
    !has_json_content_type(headers) && foreign_origin(headers)
}

/// Whether the request carries an `Origin` that `cors_layer` wouldn't
/// allow. No `Origin` (a CLI, an SDK) is not foreign.
fn foreign_origin(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|origin| {
            !allowed_origins_from_env()
                .iter()
                .any(|pattern| origin_matches(origin, pattern))
        })
}

/// `application/json` or `application/*+json`, parameters and case aside.
fn is_json_content_type(value: &str) -> bool {
    let essence = value
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    essence == "application/json"
        || (essence.starts_with("application/") && essence.ends_with("+json"))
}

/// Stops [`track_metrics`]'s second clock when a response body ends —
/// see that function's own doc comment. Drop rather than the end of the
/// stream, so a client that disconnects mid-completion is recorded too.
struct ResponseBodyTimer {
    route: String,
    started: Instant,
}

impl Drop for ResponseBodyTimer {
    fn drop(&mut self) {
        metrics::record_response_body(&self.route, self.started.elapsed());
    }
}

/// Prometheus scrape target. See `crate::metrics`'s module doc comment
/// for what this exposes. The loaded engine's own families follow llmman's
/// while exactly one model is loaded: engines do not all label a series with
/// its model, so two would repeat each other's, and an endpoint picker reads
/// one model per pod.
async fn handle_metrics(State(state): State<AppState>) -> impl IntoResponse {
    let (models_loaded, models_loading, models, only) = {
        let mut mgr = state.0.manager.lock().await;
        let only = match mgr.running.values().collect::<Vec<_>>()[..] {
            [m] => Some((m.process.engine(), m.port)),
            _ => None,
        };
        let models = mgr
            .running
            .iter_mut()
            .map(|(model, m)| metrics::ModelState {
                model: model.clone(),
                engine: m.engine_label(),
                // The one thing no other metric here can show: llmman
                // only notices a dead backend when a request arrives for
                // that model, so `models_loaded` counts it until then.
                up: m.process.is_alive(),
                requests_in_flight: u64::from(m.in_flight),
                requests_queued: m
                    .parallel_slots
                    .map(|slots| u64::from(m.in_flight.saturating_sub(slots))),
                memory: m.memory(),
            })
            .collect();
        (
            mgr.running.len() as u64,
            mgr.pending_loads as u64,
            models,
            only,
        )
    };
    let snapshot = metrics::Snapshot {
        version: env!("LLMMAN_VERSION").to_string(),
        start_time_seconds: metrics::process_start_seconds(),
        scheduling_requests_in_flight: PENDING_REQUESTS.load(std::sync::atomic::Ordering::SeqCst)
            as u64,
        // `.max(1)` rather than the raw setting: see the field's own doc.
        scheduling_capacity: state.0.max_queue.max(1) as u64,
        models_loaded,
        models_loading,
        models,
    };
    let mut body = metrics::render(&snapshot);
    if let Some((engine, port)) = only {
        body.push_str(&engine_metrics(&state.0.client, engine, port).await);
    }
    (
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
}

/// How long an engine has to answer its `/metrics`: under Prometheus' default
/// scrape timeout, so a hung engine costs a scrape its families, not llmman's.
const ENGINE_METRICS_TIMEOUT: Duration = Duration::from_secs(5);

/// Largest engine `/metrics` body read.
const ENGINE_METRICS_LIMIT: usize = 8 << 20;

/// `engine`'s own metric families, read from its `/metrics` on `port`; empty
/// if it has none or does not answer.
async fn engine_metrics(client: &Client, engine: Engine, port: u16) -> String {
    let prefixes = engine.metric_prefixes();
    if prefixes.is_empty() {
        return String::new();
    }
    let read = async {
        let mut response = client
            .get(Target::Local(port).url("/metrics"))
            .timeout(ENGINE_METRICS_TIMEOUT)
            .send()
            .await?
            .error_for_status()?;
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            anyhow::ensure!(
                body.len() + chunk.len() <= ENGINE_METRICS_LIMIT,
                "larger than {ENGINE_METRICS_LIMIT} bytes"
            );
            body.extend_from_slice(&chunk);
        }
        anyhow::Ok(String::from_utf8(body)?)
    };
    match read.await {
        Ok(body) => metrics::engine_families(prefixes, &body),
        Err(e) => {
            crate::debug_log!("{} /metrics: {e:#}", engine.label());
            String::new()
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub fn run(args: &ServeArgs) -> anyhow::Result<()> {
    if args.detach {
        if crate::daemon::server_alive() {
            crate::daemon::check_server_identity()?;
        }
        crate::daemon::ensure_server_with_args(
            args.model.as_deref().unwrap_or(""),
            &args.detached_child_args(),
        )?;
        return crate::daemon::check_server_identity();
    }
    if let (Some(port), Some(model)) = (args.port, &args.model) {
        return tokio::runtime::Runtime::new()?.block_on(model_backend(model, port, args));
    }
    let runtime = tokio::runtime::Runtime::new()?;
    let served = runtime.block_on(serve_async(args));
    // Ending the runtime drops what its tasks still hold, a loaded model
    // among it. Container stops run on threads of their own: wait for them
    // here, so none is cut off by the process exiting.
    runtime.shutdown_timeout(BLOCKING_LIMIT);
    // After the tasks: a reply cut off by the stop still logs its usage.
    crate::promptlog::flush();
    crate::container::wait_for_stops(CONTAINER_STOP_WAIT);
    served
}

/// How long the daemon waits at exit for blocking work, which cannot be
/// cancelled: a pull can take hours, and the next one goes on where it ended.
const BLOCKING_LIMIT: Duration = Duration::from_secs(2);

/// How long the daemon waits at exit for its containers to be stopped:
/// the runtime's own grace period plus its removal, inside what a parent
/// gives a stopping daemon ([`crate::childproc::STOP_BUDGET`]).
const CONTAINER_STOP_WAIT: Duration = crate::container::CLEANUP_BUDGET;

impl ServeArgs {
    /// The child is an ordinary foreground `serve`, never another `--detach`.
    pub(crate) fn detached_child_args(&self) -> Vec<&str> {
        let mut args = vec!["--runtime", self.runtime.as_str()];
        if self.no_hardened {
            args.push("--no-hardened");
        }
        for (flag, value) in [
            ("--llama-cpp-version", self.llama_cpp_version.as_deref()),
            ("--vllm-version", self.vllm_version.as_deref()),
            ("--vllm-image", self.vllm_image.as_deref()),
            ("--sglang-version", self.sglang_version.as_deref()),
        ] {
            if let Some(value) = value {
                args.extend([flag, value]);
            }
        }
        args
    }
}

/// The ggml/llama libraries of the `llama-server` we would run locally
/// under `runtime` (see `runtime::resolve_local`), pinned to
/// `pinned_version` for `bin`, with which source (`Bin` or `Path`) they
/// came from.
pub fn llama_libs(
    runtime: Runtime,
    pinned_version: &LlamaPin,
) -> anyhow::Result<(Runtime, PathBuf)> {
    let (source, bin) = runtime::resolve_local(runtime, pinned_version)?;
    let dir = crate::mediagen::ffi::lib_dir_of(&bin).ok_or_else(|| {
        anyhow!(
            "no ggml/llama shared libraries next to {}; media generation needs a llama.cpp release or installed build",
            bin.display()
        )
    })?;
    Ok((source, dir))
}

/// `llmman serve MODEL --port PORT`: the backend the daemon spawns in
/// this binary (see [`spawn_mediagen_backend`]), with the same `/health`
/// as llama-server. A diffusion model runs [`mediagen_backend`], a GGUF
/// [`is_speech_model`] accepts runs [`speech_backend`]; anything else
/// is llama-server's or another engine's and fails here.
async fn model_backend(model_ref: &str, port: u16, args: &ServeArgs) -> anyhow::Result<()> {
    let store_path = default_store()?;
    let cache_path = crate::default_cache()?;
    match resolve_model(&store_path, &cache_path, model_ref)? {
        ModelPath::Diffusion(paths) => mediagen_backend(model_ref, paths, port, args).await,
        ModelPath::Gguf(path, _) => {
            if let Some(encoder) =
                crate::modelpack::resolve_audio_encoder(&store_path, &cache_path, model_ref)?
            {
                let draft = crate::modelpack::resolve_speculative_draft(
                    &store_path,
                    &cache_path,
                    model_ref,
                )?;
                return salm_backend(model_ref, &path, &encoder, draft, port, args).await;
            }
            let info = crate::gguf::read_info(&path)?;
            if !is_speech_model(&info) {
                anyhow::bail!(
                    "{model_ref} is a GGUF for llama-server, not a Canary, Whisper, Nemotron streaming \
                     ASR or Nemotron Transcribe GGUF; `llmman serve MODEL --port PORT` runs \
                     only a diffusion model, a Canary, Whisper or streaming ASR GGUF or a speech-LM \
                     decoder with its audio encoder"
                );
            }
            if info.is_streaming_asr() {
                return asr_backend(model_ref, &path, port, args).await;
            }
            speech_backend(model_ref, &path, info, port, args).await
        }
        other => anyhow::bail!(
            "{model_ref} is a {} model; `llmman serve MODEL --port PORT` runs only \
             a diffusion model, a speech GGUF or a speech-LM decoder",
            other.format()
        ),
    }
}

/// The ggml API of the llama.cpp build `args` selects, leaked because
/// the graph builders hold `&'static Api`, with its library directory
/// for error messages.
async fn load_ggml_api(
    args: &ServeArgs,
) -> anyhow::Result<(&'static crate::mediagen::ffi::Api, PathBuf)> {
    let pinned = runtime::llama_cpp_pin(args.llama_cpp_version.as_deref());
    let runtime = args.runtime;
    let lib_dir = tokio::task::spawn_blocking(move || {
        llama_libs(runtime, &pinned).map(|(_, lib_dir)| lib_dir)
    })
    .await??;
    let api = Box::leak(Box::new(crate::mediagen::ffi::Api::load(&lib_dir)?));
    Ok((api, lib_dir))
}

/// The compute thread count of an in-process ggml backend:
/// `LLAMA_ARG_THREADS`, then the daemon's own rule
/// ([`threads_from_env_or_host`]), then every CPU.
fn backend_threads() -> i32 {
    std::env::var("LLAMA_ARG_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .or_else(|| threads_from_env_or_host().map(|n| n as i32))
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() as i32))
}

/// Restarts this process with the [`crate::mediagen::backend_env`] `model`
/// needs when it lacks it (`llmman serve MODEL` run directly; the daemon
/// sets it on the workers it spawns): ggml reads it from threads already up.
fn reexec_with_backend_env(model: &std::path::Path) -> anyhow::Result<()> {
    let missing: Vec<_> = crate::mediagen::backend_env(model)
        .iter()
        .filter(|(var, val)| std::env::var(var).as_deref() != Ok(*val))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let exe = std::env::current_exe().context("locating the llmman binary")?;
        let err = std::process::Command::new(&exe)
            .args(std::env::args_os().skip(1))
            .envs(missing.iter().map(|&&(var, val)| (var, val)))
            .exec();
        Err(err).with_context(|| format!("restarting {} with {missing:?}", exe.display()))
    }
    #[cfg(not(unix))]
    {
        // backend_env is macOS-only
        Ok(())
    }
}

/// The media backend of a diffusion model, resolved to `paths` by
/// [`model_backend`].
async fn mediagen_backend(
    model_ref: &str,
    paths: crate::modelpack::DiffusionPaths,
    port: u16,
    args: &ServeArgs,
) -> anyhow::Result<()> {
    if paths.text_encoder.is_none() && crate::mediagen::needs_text_encoder(&paths.model) {
        anyhow::bail!("{model_ref}: no text encoder in the model pack");
    }
    reexec_with_backend_env(&paths.model)?;
    let (api, lib_dir) = load_ggml_api(args).await?;
    let params = crate::mediagen::ContextParams {
        model: paths.model.clone(),
        vae: paths.vae.clone(),
        audio_vae: paths.audio_vae.clone(),
        text_proj: paths.text_proj.clone(),
        text_model: paths.text_encoder.clone(),
        vision_model: paths.vision_encoder.clone(),
        files: paths.files.clone(),
        use_gpu: true,
        // llama.cpp's own env var for -ngl
        text_gpu_layers: std::env::var("LLAMA_ARG_N_GPU_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(999),
        n_threads: backend_threads(),
        flash_attn: flash_attention_from_env().as_deref() != Some("off"),
    };
    let ctx = tokio::task::spawn_blocking(move || crate::mediagen::Context::init(api, &params))
        .await?
        .with_context(|| {
            format!(
                "loading the model with the llama.cpp libraries in {} (an old build? \
                 remove it from PATH or pass --llama-cpp-version to use a release)",
                lib_dir.display()
            )
        })?;
    let router = crate::mediagen::server::router(
        ctx,
        model_ref.to_string(),
        paths.model.to_string_lossy().into_owned(),
    );
    crate::mediagen::http::serve("mediagen", router, (args.host, port).into()).await
}

/// The speech worker of a Canary or Whisper GGUF at `path` ([`Engine::Speech`]):
/// the model loads once onto the CPU backend, then
/// the worker answers `/v1/audio/transcriptions` on `port`.
async fn speech_backend(
    model_ref: &str,
    path: &Path,
    info: crate::gguf::Info,
    port: u16,
    args: &ServeArgs,
) -> anyhow::Result<()> {
    let (api, lib_dir) = load_ggml_api(args).await?;
    let n_threads = backend_threads();
    let model_path = path.to_path_buf();
    let name = model_ref.to_owned();
    let display = path.to_string_lossy().into_owned();
    let router = tokio::task::spawn_blocking(move || {
        // The scheduler must hold the largest graph the model builds; an
        // undersized one aborts the process inside ggml.
        if info.architecture() == Some("whisper") {
            let worker = crate::speech::whisper::Worker::load(&model_path, api, n_threads)?;
            return Ok::<_, anyhow::Error>(crate::speech::whisper::router(worker, name, display));
        }
        let hp = crate::speech::model::CanaryHParams::from_info(&info)?;
        let max_nodes = crate::speech::graph_nodes(hp.enc_n_layers.max(hp.dec_n_layers) as usize);
        let be = crate::mediagen::backend::Backend::new(api, false, n_threads, max_nodes)?;
        let model = crate::speech::model::load(&model_path, &be)?;
        let worker = crate::speech::server::Worker::new(be, model)?;
        Ok(crate::speech::server::router(worker, name, display))
    })
    .await?
    .with_context(|| {
        format!(
            "loading {} with the llama.cpp libraries in {}",
            path.display(),
            lib_dir.display()
        )
    })?;
    crate::mediagen::http::serve("speech", router, (args.host, port).into()).await
}

/// The [`Engine::Speech`] worker of a Nemotron streaming ASR GGUF: serves
/// `/v1/audio/transcriptions` and `/v1/realtime` on `port`.
async fn asr_backend(
    model_ref: &str,
    path: &Path,
    port: u16,
    args: &ServeArgs,
) -> anyhow::Result<()> {
    let (api, lib_dir) = load_ggml_api(args).await?;
    let n_threads = backend_threads();
    let model_path = path.to_path_buf();
    let worker = tokio::task::spawn_blocking(move || {
        let info = crate::gguf::read_info(&model_path)?;
        let hp = crate::speech::asr::AsrHParams::from_info(&info)
            .with_context(|| model_path.display().to_string())?;
        // the scheduler must hold the largest encoder graph or ggml aborts
        let max_nodes = crate::speech::asr_encoder::graph_nodes(hp.n_layers);
        // LLMMAN_ASR_CPU=1 keeps the model off the GPU
        let gpu = std::env::var_os("LLMMAN_ASR_CPU").is_none_or(|v| v.is_empty() || v == "0");
        let be = crate::mediagen::backend::Backend::new(api, gpu, n_threads, max_nodes)?;
        let model = crate::speech::asr::load(&model_path, &be)?;
        Ok::<_, anyhow::Error>(crate::speech::asr_server::AsrWorker::new(be, model))
    })
    .await?
    .with_context(|| {
        format!(
            "loading {} with the llama.cpp libraries in {}",
            path.display(),
            lib_dir.display()
        )
    })?;
    let router = crate::speech::asr_server::router(
        worker,
        model_ref.to_string(),
        path.to_string_lossy().into_owned(),
    );
    crate::mediagen::http::serve("asr", router, (args.host, port).into()).await
}

/// The [`Engine::Speech`] worker of a Nemotron Transcribe decoder and its audio encoder:
/// serves `/v1/audio/transcriptions` on `port`.
async fn salm_backend(
    model_ref: &str,
    decoder: &Path,
    encoder: &Path,
    draft: Option<PathBuf>,
    port: u16,
    args: &ServeArgs,
) -> anyhow::Result<()> {
    let (api, lib_dir) = load_ggml_api(args).await?;
    let n_threads = backend_threads();
    let (decoder_path, encoder_path) = (decoder.to_path_buf(), encoder.to_path_buf());
    let worker = tokio::task::spawn_blocking(move || {
        let info = crate::gguf::read_info(&encoder_path)?;
        let hp = crate::speech::pee::PeeHParams::from_info(&info)
            .with_context(|| encoder_path.display().to_string())?;
        // the scheduler must hold the largest encoder graph or ggml aborts
        let max_nodes = crate::speech::ctc::scheduler_nodes(&info, &hp);
        let be = crate::mediagen::backend::Backend::new(api, true, n_threads, max_nodes)?;
        let pee = crate::speech::pee::Pee::load(&encoder_path, &be)?;
        let dec = crate::speech::salm::Decoder::load(
            api,
            &decoder_path,
            draft.as_deref(),
            !be.gpu.is_null(),
            n_threads,
        )?;
        crate::speech::salm_server::SalmWorker::new(be, pee, dec, encoder_path)
    })
    .await?
    .with_context(|| {
        format!(
            "loading {} and {} with the llama.cpp libraries in {}",
            decoder.display(),
            encoder.display(),
            lib_dir.display()
        )
    })?;
    let router = crate::speech::salm_server::router(
        worker,
        model_ref.to_string(),
        decoder.to_string_lossy().into_owned(),
    );
    crate::mediagen::http::serve("salm", router, (args.host, port).into()).await
}

/// The `serve MODEL --port PORT` head of a worker's argv. `model_ref`
/// is passed through verbatim: the child resolves it on its own, so
/// the caller hands it the digest-pinned spelling `verify_layers_found`
/// returned and the worker loads the manifest that was verified.
fn mediagen_backend_args(model_ref: &str, port: u16) -> [String; 4] {
    [
        "serve".into(),
        model_ref.into(),
        "--port".into(),
        port.to_string(),
    ]
}

/// Spawns this binary as `model_ref`'s backend, `llmman serve MODEL --port
/// PORT` (see `run`): the media backend of a diffusion model, the speech
/// worker of a speech GGUF. `workload` is whose runtime answer the child
/// inherits (see `runtime::Workload`).
/// `model` (a diffusion model's file) adds the environment it needs
/// ([`crate::mediagen::backend_env`]).
async fn spawn_mediagen_backend(
    model_ref: &str,
    model: Option<&std::path::Path>,
    port: u16,
    state: &AppState,
    workload: Workload,
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let exe = std::env::current_exe().context("locating the llmman binary")?;
    let mut cmd = tokio::process::Command::new(&exe);
    cmd.args(mediagen_backend_args(model_ref, port));
    // Explicit, so the child lands on the same build as this daemon
    // rather than re-resolving `auto`/LLMMAN_RUNTIME. The llama.cpp pin
    // is forwarded as given: the child is this same binary, so an omitted
    // flag settles on the same default (and its digest).
    let runtime = state.0.runtime.resolve_for(workload).await?.runtime();
    cmd.args(["--runtime", runtime.as_str()]);
    match &state.0.llama_cpp_version {
        LlamaPin::Default => {}
        LlamaPin::Explicit(tag) => {
            cmd.args(["--llama-cpp-version", tag]);
        }
        LlamaPin::Latest => {
            cmd.args(["--llama-cpp-version", "latest"]);
        }
    }
    for var in GPU_VISIBLE_DEVICE_VARS
        .iter()
        .chain(LLAMA_CPP_ENV_PASSTHROUGH_VARS)
        .chain(MEDIAGEN_ENV_PASSTHROUGH_VARS)
    {
        if let Ok(val) = std::env::var(var) {
            cmd.env(var, val);
        }
    }
    if let Some(model) = model {
        for (var, val) in crate::mediagen::backend_env(model) {
            cmd.env(var, val);
        }
    }
    crate::debug_log!("spawning {}: {:?}", exe.display(), cmd);
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    let mut child = crate::childproc::spawn_backend(&mut cmd)
        .with_context(|| format!("spawn media generation backend from {}", exe.display()))?;
    let tail = tail_child_output(&mut child);
    Ok((child, tail))
}

/// The daemon's routes and the layers over them, split out of
/// [`serve_async`] so `the_scrape_endpoint_is_outside_the_cors_layer` can
/// assert against the real router instead of a copy of this layering.
fn build_router(app_state: AppState, metrics: impl Into<MetricsAccess>) -> Router {
    let metrics = metrics.into();
    let metrics_enabled = metrics != MetricsAccess::Off;
    let app = Router::new()
        // Web UI — see the `webui` module
        .route("/", get(webui::handle_root))
        .route("/ui/*path", get(webui::handle_asset))
        .fallback(webui::handle_page)
        // Liveness for load balancers and uptime tools; needs no key
        .route("/health", get(handle_health))
        .route("/v1/health", get(handle_health))
        // llama.cpp-compatible props endpoint (router mode)
        .route("/props", get(handle_props))
        // llmman's own API — see handle_llmman_providers
        .route("/llmman/providers", get(handle_llmman_providers))
        .route("/llmman/providers/:id", get(handle_llmman_provider))
        .route("/llmman/models", get(handle_llmman_models))
        .route(
            "/llmman/sessions",
            post(handle_open_session)
                .layer(DefaultBodyLimit::max(sessions::BODY_LIMIT_BYTES))
                .delete(handle_close_session),
        )
        .route(
            "/llmman/providers/:id/key",
            put(handle_set_provider_key).delete(handle_delete_provider_key),
        )
        .route(
            "/llmman/providers/:id/login",
            get(login::handle_methods)
                .post(login::handle_start)
                .delete(login::handle_logout),
        )
        .route(
            "/llmman/logins/:flow",
            get(login::handle_flow).delete(login::handle_cancel),
        )
        .route("/llmman/node", get(aggregation::handle_node))
        .route("/llmman/connect", get(connect::handle_connect))
        .route("/llmman/pair", post(pair::handle_redeem))
        .route("/llmman/pair/codes", post(pair::handle_mint))
        .route("/llmman/pair/codes/:code", delete(pair::handle_void))
        .route("/llmman/devices", get(pair::handle_list))
        .route("/llmman/devices/:id", delete(pair::handle_revoke))
        .route("/llmman/search", get(search::handle_search))
        .route("/llmman/search/popular", get(search::handle_popular))
        .route("/llmman/search/model", get(search::handle_model))
        .route("/llmman/search/avatar", get(search::handle_avatar))
        .route("/llmman/shell", get(shell::handle_shell))
        .route("/llmman/web-search", get(websearch::handle_services))
        // Ollama API
        .merge(ollama_router())
        // OpenAI API
        .route("/v1/models", get(handle_openai_models))
        .route("/v1/models/*model", get(handle_openai_model))
        .route("/v1/embeddings", post(handle_openai_embeddings))
        .route("/v1/rerank", post(handle_openai_rerank))
        .route(
            "/v1/systemone",
            post(handle_openai_systemone).layer(DefaultBodyLimit::max(GENERATION_BODY_LIMIT_BYTES)),
        )
        .route(
            "/v1/audio/transcriptions",
            upload_route(handle_openai_transcriptions),
        )
        .route(
            "/audio/transcriptions",
            upload_route(handle_openai_transcriptions),
        )
        .route(
            "/v1/audio/translations",
            upload_route(handle_openai_translations),
        )
        .route(
            "/audio/translations",
            upload_route(handle_openai_translations),
        )
        // OpenAI media generation (crate::mediagen::server)
        // reference images / conditioning video arrive as base64 in the body
        .route(
            "/v1/images/generations",
            post(handle_openai_images).layer(DefaultBodyLimit::max(GENERATION_BODY_LIMIT_BYTES)),
        )
        .route(
            "/v1/videos",
            post(handle_openai_videos).layer(DefaultBodyLimit::max(GENERATION_BODY_LIMIT_BYTES)),
        )
        .route("/v1/videos/:id", get(handle_openai_video_get))
        .route("/v1/videos/:id/content", get(handle_openai_video_get))
        .route("/v1/audio/speech", post(handle_openai_speech))
        // llama-server's own text to speech: voices, voice cloning from a
        // reference clip, raw PCM, streaming (a clip arrives as multipart)
        .route("/tts", upload_route(handle_tts))
        // Live transcription and spoken conversation, over a WebSocket
        .route(realtime::REALTIME_ROUTE, get(realtime::handle_realtime));

    // Applied only when metrics are served. Nothing can read
    // the store while the endpoint is absent — enabling it needs a
    // restart — so instrumenting a disabled daemon would buy a registry
    // lock and a map write on every request, and a `model` label set that
    // grows for the life of the process, in exchange for numbers no one
    // can scrape. Off means off, not hidden.
    //
    // Innermost of the two, so what it times is the handler rather than
    // the CORS layer's own header work. CORS therefore answers a
    // preflight OPTIONS before this layer runs, so preflights are not
    // counted — they are the browser's negotiation, not a request the
    // daemon did any work for.
    // Innermost, so `track_metrics` times its body read as the handler's
    // and CORS answers preflights before it.
    // `record_usage` inside `record_prompt`, to read the prompt's id.
    let log_requests = |router: Router<AppState>| {
        router
            .layer(middleware::from_fn_with_state(
                (app_state.clone(), metrics_enabled),
                usage::record_usage,
            ))
            .layer(middleware::from_fn_with_state(
                app_state.clone(),
                record_prompt,
            ))
    };
    let generation = Router::new()
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/completions", post(handle_openai_completions))
        .route("/infill", post(handle_infill))
        .route("/v1/messages", post(anthropic::handle_anthropic_messages))
        .route("/v1/responses", post(responses::handle_openai_responses))
        .route(
            "/v1/responses/input_tokens",
            post(responses::handle_openai_responses_input_tokens),
        )
        // Native Gemini compatibility. The public route accepts a model in
        // Gemini's normal API path; the AGY route pins AGY's auxiliary calls
        // to the model chosen by `llmman launch agy`.
        .route("/v1beta/models/*path", post(handle_gemini))
        .route("/gemini/:model/*gemini_path", post(handle_pinned_gemini))
        .merge(
            Router::new()
                .route("/api/chat", post(handle_ollama_chat))
                .route("/api/generate", post(handle_ollama_generate))
                .layer(middleware::from_fn(accept_any_content_type)),
        )
        // Every one of these can pull and load a model.
        .layer(middleware::from_fn(refuse_cross_site));
    // Before the layers, which then count and check it like any other reply.
    let app = app.method_not_allowed_fallback(method_not_allowed);
    let generation = generation.method_not_allowed_fallback(method_not_allowed);
    // Outside logging: record_prompt reads the body before the handler.
    let app = log_requests(app)
        .merge(log_requests(generation).layer(DefaultBodyLimit::max(GENERATION_BODY_LIMIT_BYTES)));

    let app = if metrics_enabled {
        app.layer(middleware::from_fn(track_metrics))
    } else {
        app
    };

    // Outside metrics (a refused request is not counted against a route it
    // never reached), inside CORS (a preflight carries no credential). The
    // scrape router is merged outside CORS, so it gets its own copy.
    let require_key = || middleware::from_fn_with_state(app_state.clone(), auth::require_key);
    app.layer(require_key())
        // Outside the key check, whose 401 it shapes too.
        .layer(middleware::from_fn(apierror::shape))
        .layer(cors_layer())
        .merge(metrics_router(metrics).layer(require_key()))
        .with_state(app_state)
}

/// `GET /health`: the daemon answers. Open to anyone (`auth::require_key`), so
/// it says nothing else about the server, and it loads no model.
async fn handle_health() -> impl IntoResponse {
    Json(serde_json::json!({"status": "ok"}))
}

async fn method_not_allowed() -> AppError {
    AppError::status(StatusCode::METHOD_NOT_ALLOWED, "method not allowed")
}

/// The Ollama-compatible surface; its own router so
/// [`accept_any_content_type`] applies to exactly these routes.
fn ollama_router() -> Router<AppState> {
    Router::new()
        .route("/api/version", get(handle_version))
        .route("/api/tags", get(handle_tags))
        .route("/api/ps", get(handle_ps))
        .route("/api/show", post(handle_show))
        .route("/api/pull", post(handle_pull))
        .route("/api/push", post(handle_push))
        .route("/api/delete", delete(handle_delete))
        .route("/api/copy", post(handle_copy))
        .route("/api/create", post(handle_create))
        .route(
            "/api/blobs/:digest",
            axum::routing::head(handle_blob_head)
                .post(handle_blob_upload)
                .layer(DefaultBodyLimit::disable()),
        )
        .route("/api/embed", post(handle_embed))
        .route("/api/embeddings", post(handle_embeddings))
        .route("/api/web_search", post(websearch::handle_web_search))
        .route("/api/web_fetch", post(websearch::handle_web_fetch))
        // Where a local Ollama serves them, and its own client asks.
        .route(
            "/api/experimental/web_search",
            post(websearch::handle_web_search),
        )
        .route(
            "/api/experimental/web_fetch",
            post(websearch::handle_web_fetch),
        )
        .layer(middleware::from_fn(accept_any_content_type))
}

/// `GET /metrics`, or nothing at all when it is off — see
/// [`MetricsAccess`]. Absent means a 404, the same answer
/// as any other path this daemon does not serve, so a disabled endpoint
/// is not distinguishable from a build without one.
///
/// Merged into [`build_router`] after `.layer(cors_layer())` rather than
/// routed above it, so the scrape endpoint answers without an
/// Access-Control-Allow-Origin header. `default_allowed_origins` is
/// appended unconditionally, so any page on any localhost port is an
/// allowed origin — one could otherwise read version, route mix, model
/// names and model churn out of every daemon it can reach. Nothing in a
/// browser scrapes a metrics endpoint, so it gives up nothing to leave
/// the layer out. A page whose own host name was pointed at this machine
/// is the same origin to its browser, which [`local_host_only`] is for.
/// Taking the parameter rather than reading the
/// environment here is what lets both answers be tested against a real
/// router.
fn metrics_router(access: MetricsAccess) -> Router<AppState> {
    let router = Router::new().route("/metrics", get(handle_metrics));
    let router = match access {
        MetricsAccess::Off => return Router::new(),
        MetricsAccess::Local => router.layer(middleware::from_fn(local_host_only)),
        MetricsAccess::On => router,
    };
    router.layer(middleware::from_fn(track_metrics))
}

/// Refuses a request that names this daemon by anything but a loopback
/// address, or that a page of another site sent.
async fn local_host_only(req: Request, next: Next) -> Response {
    use axum::http::uri::Authority;
    let local = match req.headers().get(axum::http::header::HOST) {
        Some(host) => Authority::try_from(host.as_bytes())
            .is_ok_and(|host| crate::is_loopback_host(host.host())),
        // HTTP/2 has it in the URI.
        None => req.uri().host().is_none_or(crate::is_loopback_host),
    };
    if local && !foreign_origin(req.headers()) {
        return next.run(req).await;
    }
    AppError::status(
        StatusCode::FORBIDDEN,
        "/metrics answers only to a loopback address unless LLMMAN_METRICS=1 is set or API keys \
         are configured",
    )
    .into_response()
}

/// What `--pull-only` still has to do once the runtime resolved: nothing
/// for a local llama.cpp, whatever the model is; for a container engine,
/// `classify` the model (its error, such as a model not yet in the store,
/// surfaces here and nowhere earlier) and then pull that engine's image,
/// or run the CPU-only resolution for Canary or Whisper, which pulls the CPU
/// image. The matrix of runtimes and stored or unstored models is tested
/// on this function.
#[derive(Debug, PartialEq, Eq)]
enum PullOnlyStep {
    Done,
    ResolveCpuOnly,
    PullEngine(crate::container::ContainerEngine),
}

fn pull_only_step(
    resolved: &runtime::Resolved,
    classify: impl FnOnce() -> anyhow::Result<crate::container::ContainerEngine>,
) -> anyhow::Result<PullOnlyStep> {
    if resolved.ociman().is_none() {
        return Ok(PullOnlyStep::Done);
    }
    Ok(match classify()? {
        crate::container::ContainerEngine::Speech => PullOnlyStep::ResolveCpuOnly,
        crate::container::ContainerEngine::LlamaServer => PullOnlyStep::Done,
        engine => PullOnlyStep::PullEngine(engine),
    })
}

/// Local OCI reference for `--pull-only`, or `None` when no model is named or
/// it is purely provider-routed (a hybrid pair warms its local half).
fn pull_only_local_ref(model: Option<&str>) -> anyhow::Result<Option<String>> {
    let Some(model) = model
        .map(crate::hybrid::local_half)
        .filter(|m| !crate::providers::is_remote_ref(m))
    else {
        return Ok(None);
    };
    Ok(Some(crate::shortnames::resolve(model)?))
}

/// Which image `--pull-only` warms up under a container runtime: the one
/// `ensure_model` would run for `model` (read off its stored manifest),
/// or llama-server's when no model is named — pulling both would cost a
/// GGUF-only host the vLLM image's several GB for nothing.
fn pull_only_engine(model: Option<&str>) -> anyhow::Result<crate::container::ContainerEngine> {
    let Some(model_ref) = pull_only_local_ref(model)? else {
        return Ok(crate::container::ContainerEngine::LlamaServer);
    };
    let store_path = default_store()?;
    let format = crate::modelpack::stored_format(&store_path, &model_ref).with_context(|| {
        format!("--pull-only: pull {model_ref} first to learn which backend it needs")
    })?;
    Ok(match format {
        crate::modelpack::ModelFormat::SafeTensors
            if safetensors_engine_from_env() == SafetensorsEngine::Sglang =>
        {
            if crate::modelpack::stored_is_mistral_native(&store_path, &model_ref) {
                return Err(backend::mistral_native_unsupported(&model_ref, "sglang"));
            }
            crate::container::ContainerEngine::Sglang
        }
        crate::modelpack::ModelFormat::SafeTensors => crate::container::ContainerEngine::Vllm,
        crate::modelpack::ModelFormat::Omni => crate::container::ContainerEngine::VllmOmni,
        // Canary and Whisper use the speech worker's CPU image, whatever
        // the host's GPU; every other GGUF in llama-server's.
        crate::modelpack::ModelFormat::Gguf => {
            let speech = match resolve_model(&store_path, &crate::default_cache()?, &model_ref)? {
                // streaming ASR needs the GPU, not the CPU image
                ModelPath::Gguf(path, _) => crate::gguf::read_info(&path)
                    .is_ok_and(|info| is_speech_model(&info) && !info.is_streaming_asr()),
                _ => false,
            };
            if speech {
                crate::container::ContainerEngine::Speech
            } else {
                crate::container::ContainerEngine::LlamaServer
            }
        }
        crate::modelpack::ModelFormat::Diffusion => crate::container::ContainerEngine::LlamaServer,
        crate::modelpack::ModelFormat::OpenVino => {
            return Err(openvino_unsupported_error(&model_ref))
        }
    })
}

/// The refusal for an OpenVINO IR model in [`resolve_target`]: `/infill`'s
/// 501, or the 500 every other route gives.
fn openvino_refusal(task: Task, model_ref: &str) -> AppError {
    if task == Task::Infill {
        openai::infill_unsupported(model_ref)
    } else {
        openvino_unsupported_error(model_ref).into()
    }
}

fn openvino_unsupported_error(model_ref: &str) -> anyhow::Error {
    anyhow!(
        "{model_ref} is an OpenVINO IR model, which llmman serve does not run yet; \
         use `llmman resolve {model_ref}` to extract it for an OpenVINO runtime"
    )
}

/// Rejects an already-stored OpenVINO IR model on `--pull-only` across both
/// native (`--runtime bin`, or `auto` picking local llama.cpp) and container
/// runtimes. Unstored references and missing stores return `Ok(())` so existing
/// `--pull-only` behavior for unstored models is unchanged.
fn reject_stored_openvino_for_pull_only(
    store_path: &Path,
    model: Option<&str>,
) -> anyhow::Result<()> {
    if !store_path.join("oci-layout").exists() {
        return Ok(());
    }
    let Ok(Some(model_ref)) = pull_only_local_ref(model) else {
        return Ok(());
    };
    if matches!(
        crate::modelpack::stored_format(store_path, &model_ref),
        Ok(crate::modelpack::ModelFormat::OpenVino)
    ) {
        return Err(openvino_unsupported_error(&model_ref));
    }
    Ok(())
}

/// The stop signal, subscribed once at startup. Until [`graceful`](StopWatch::graceful)
/// a stop ends the setup's children and the daemon; after, it is handed to the
/// graceful shutdown.
struct StopWatch {
    stopped: tokio::sync::watch::Receiver<bool>,
    serving: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl StopWatch {
    fn start(pull_only: bool) -> Self {
        crate::childproc::isolate_children();
        // Registered here, not when the task first runs: setup children start next.
        let signal = shutdown_signal();
        let (tx, stopped) = tokio::sync::watch::channel(false);
        let serving = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        tokio::spawn({
            let serving = serving.clone();
            async move {
                signal.await;
                let _ = tx.send(true);
                if !serving.load(std::sync::atomic::Ordering::SeqCst) {
                    let _ = tokio::task::spawn_blocking(crate::childproc::terminate_all).await;
                    // An interrupted --pull-only did not finish its pull.
                    std::process::exit(i32::from(pull_only));
                }
            }
        });
        StopWatch { stopped, serving }
    }

    /// From here shutdown is graceful: resolves when a stop is signalled.
    fn graceful(mut self) -> impl std::future::Future<Output = ()> + Send + 'static {
        self.serving
            .store(true, std::sync::atomic::Ordering::SeqCst);
        async move {
            if self.stopped.wait_for(|stopped| *stopped).await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }
}

async fn serve_async(_args: &ServeArgs) -> anyhow::Result<()> {
    let startup = StopWatch::start(_args.pull_only);
    let requested = _args.runtime;
    // On macOS, mlx_lm.server is sourced the way llama-server is: own
    // install under `bin`/`auto` (the latter with a PATH fallback), PATH
    // alone under `path`. Container runtimes never reach mlx.
    let installs_mlx = match backend::mlx_source(requested) {
        Some(fallback) if use_mlx_for_safetensors() && requested.ociman().is_none() => {
            Some(fallback)
        }
        _ => None,
    };
    if requested == Runtime::Path && _args.pull_only {
        anyhow::bail!("--pull-only: --runtime path runs what is on PATH; nothing to pull");
    }
    // Before the store is touched, so a bad value has no side effects.
    backend::check_extra_args_env()?;
    let tls = tls_from_env()?;
    // Before the downloads too, not only at the bind.
    if !_args.pull_only && !crate::daemon::os_picks_port() {
        let taken = tokio::task::spawn_blocking(crate::daemon::server_alive);
        if taken.await.unwrap_or(false) {
            return Err(port_in_use(tls.is_some()).await);
        }
    }
    // Reject already-stored OpenVINO IR models before warming llama.cpp or
    // container images so native runtimes (`--runtime bin`, `auto` → native)
    // surface the same error as container runtimes without altering unstored
    // reference behavior.
    if _args.pull_only {
        let store_path = default_store()?;
        let model = _args.model.clone();
        tokio::task::spawn_blocking(move || {
            reject_stored_openvino_for_pull_only(&store_path, model.as_deref())
        })
        .await
        .context("format probe task panicked")??;
    }
    let shell_token = shell::token_for(&crate::daemon::bind_addr())?;
    let shell = shell::Policy::from_env(&shell_token)?;
    let llama_cpp_version = runtime::llama_cpp_pin(_args.llama_cpp_version.as_deref());

    // Settle `--runtime` and fetch its llama.cpp before anything binds,
    // so the first request is never stuck behind a silent download (this
    // process is normally detached with its stdio in a log file).
    // `--pull-only` is this step alone. A failure is fatal only there:
    // otherwise the daemon starts and the first load that needs llama.cpp
    // retries (runtime::Lazy).
    let hardened = hardened_from(
        _args.no_hardened,
        std::env::var("LLMMAN_NO_HARDENED").ok().as_deref(),
    );
    let resolved = if _args.defer_runtime {
        None
    } else {
        let resolved = {
            let pin = llama_cpp_version.clone();
            tokio::task::spawn_blocking(move || runtime::resolve(requested, &pin, hardened))
                .await
                .context("resolve runtime task panicked")?
        };
        match resolved {
            Ok(resolved) => Some(resolved),
            Err(e) if _args.pull_only => return Err(e),
            Err(e) => {
                eprintln!(
                    "[llmman] warning: could not set up the llama.cpp runtime at startup ({e:#}); \
                     the first model load that needs it will retry"
                );
                None
            }
        }
    };
    let runtime = runtime::Lazy::new(
        requested,
        llama_cpp_version.clone(),
        hardened,
        resolved.clone(),
    );

    // Not for a daemon: most models never need uv and mlx-lm, so the first
    // safetensors load installs them.
    if let Some(fallback) = installs_mlx.filter(|_| _args.pull_only) {
        tokio::task::spawn_blocking(move || crate::mlx_release::ensure_mlx_server(fallback))
            .await
            .context("ensure mlx_lm.server task panicked")?
            .context("install mlx-lm")?;
    }

    // The watcher exits once the children are gone; returning would not wait.
    if crate::childproc::stopping() {
        std::future::pending::<()>().await;
    }

    if _args.pull_only {
        // Resolved for certain: a failure returned above. resolve() pulled
        // the llama-server image when it picked a container engine; what
        // is left depends on the model, see `pull_only_step`.
        let resolved = resolved
            .as_ref()
            .expect("a pull-only failure returned above");
        match pull_only_step(resolved, || pull_only_engine(_args.model.as_deref()))? {
            PullOnlyStep::Done => {}
            PullOnlyStep::ResolveCpuOnly => {
                let pin = llama_cpp_version.clone();
                tokio::task::spawn_blocking(move || {
                    runtime::resolve_for(Workload::CpuOnly, requested, &pin, hardened)
                })
                .await
                .context("resolve runtime task panicked")??;
            }
            PullOnlyStep::PullEngine(engine) => {
                let ociman = resolved.ociman().expect("a container engine was picked");
                let version = match engine {
                    crate::container::ContainerEngine::Sglang => _args.sglang_version.as_deref(),
                    _ => _args.vllm_version.as_deref(),
                };
                crate::container::pull_image(
                    ociman,
                    engine,
                    &llama_cpp_version,
                    version,
                    _args.vllm_image.as_deref(),
                )?;
            }
        }
        return Ok(());
    }
    let store_path = default_store()?;
    let cache_path = crate::default_cache()?;
    std::fs::create_dir_all(&cache_path)?;
    // See storage::repair's own doc comment — matches Ollama's own
    // unconditional `fixBlobs(blobsDir)` at the top of `server.Serve`,
    // before it starts listening.
    crate::storage::repair::repair_store(&store_path)?;

    // Catch-all GC sweep, right after repair: removes blobs/cache orphaned
    // by anything other than `rm` (a crash mid-pull past the grace window,
    // manual store surgery, an old build's leftover cache after a format
    // change). Grace-gated (unlike `rm`, which frees immediately) so a blob
    // written moments before its tag during a concurrent pull survives.
    // Gated by the same LLMMAN_NOPRUNE escape hatch as `rm`.
    if !crate::storage::gc::noprune_from_env() {
        if let Ok(store) = OciStore::open(&store_path) {
            if let Err(e) = crate::storage::gc::sweep(&store, &cache_path) {
                eprintln!("[llmman] GC sweep failed: {e:#}");
            }
        }
    }

    // See the `aggregation` module.
    let peers: Vec<String> = crate::config::peers()
        .iter()
        .map(|p| crate::daemon::peer_url(p))
        .collect();
    let max_replicas = crate::config::max_replicas().map_err(anyhow::Error::msg)?;

    // The accelerator probe only weighs this node in aggregation, so
    // it's skipped without peers. spawn_blocking: it spawns a subprocess.
    let ctx_size_explicit = context_length_from_env();
    let vram = if !peers.is_empty() {
        tokio::task::spawn_blocking(crate::hostgpu::detect_with_vram)
            .await
            .context("hostgpu probe task panicked")?
            .1
    } else {
        0
    };
    let ctx_size = ctx_size_explicit.or(Some(DEFAULT_CTX_SIZE));
    // Read once so the budget and the flag below cannot disagree about
    // what the environment said.
    let hybrid_local_bytes_env = std::env::var("LLMMAN_HYBRID_LOCAL_BYTES").ok();
    let memory = crate::hostgpu::memory_bytes(vram);
    if !peers.is_empty() {
        crate::cmd::search::seed_fit_memory(memory);
        eprintln!(
            "[llmman] aggregation peers: {} (this node: {} of model memory)",
            peers.join(", "),
            crate::fmt::human_size(memory)
        );
    }

    // Resolved once and logged, so a surprising thread count or
    // container limit is explainable from the startup output.
    let cpu_limit = container_cpu_limit();
    let threads = threads_from_env_or_host();
    if let Some(n) = threads {
        eprintln!("[llmman] llama-server gets --threads {n} (an Apple silicon Mac's performance cores, elsewhere half the available CPUs above 8, else all of them)");
    } else if std::env::var_os("LLAMA_ARG_THREADS").is_some() {
        eprintln!("[llmman] LLAMA_ARG_THREADS set: leaving llama-server thread count to it");
    }
    if let (Some(n), Some(_)) = (cpu_limit, runtime.known().and_then(|r| r.ociman())) {
        eprintln!("[llmman] backend container gets --cpus {n} (this daemon's own CPU limit)");
    }
    // Reported against the resolved runtime: `auto` may have settled on
    // `bin`/`path`, where there is no container to harden, so a
    // `--no-hardened` there is noise worth a warning while the default
    // needs none.
    if let Some(resolved) = runtime.known() {
        match (resolved.ociman(), hardened) {
            (Some(_), true) => eprintln!(
                "[llmman] backend containers run hardened (read-only rootfs except behind --gpus, all capabilities dropped, no new privileges)"
            ),
            (Some(_), false) => eprintln!(
                "[llmman] warning: backend containers run without the hardened flags (--no-hardened)"
            ),
            (None, true) => {}
            (None, false) => eprintln!(
                "[llmman] warning: --no-hardened has no effect under --runtime {}: the engine runs on the host, not in a container",
                resolved.runtime().as_str()
            ),
        }
    }

    // Logged at startup so a typo is reported before the first request.
    for warning in config::setting_warnings(|name| std::env::var_os(name)) {
        eprintln!("{warning}");
    }
    let chosen = match safetensors_engine_from_env() {
        SafetensorsEngine::Auto => None,
        SafetensorsEngine::Vllm => Some("vllm"),
        SafetensorsEngine::Sglang => Some("sglang"),
    };
    if let Some(engine) = chosen {
        eprintln!(
            "[llmman] safetensors models go to {engine} ({})",
            backend::SAFETENSORS_ENGINE_VAR
        );
    }
    match gguf_engine_from_env() {
        GgufEngine::Ds4 => eprintln!(
            "[llmman] GGUF models go to ds4-server ({})",
            backend::GGUF_ENGINE_VAR
        ),
        GgufEngine::LlamaServer => eprintln!(
            "[llmman] GGUF models go to llama-server ({})",
            backend::GGUF_ENGINE_VAR
        ),
        GgufEngine::Auto if backend::ds4_server_on_path() => {
            eprintln!("[llmman] DeepSeek V4.1 GGUFs go to ds4-server (on PATH)")
        }
        GgufEngine::Auto => {}
    }

    // Before anything binds, so a misconfiguration fails at exec.
    let mounted = mounted::MountedModels::from_env()?;
    for m in mounted.iter() {
        match crate::modelpack::resolve_model_dir(&m.dir) {
            Ok(path) => eprintln!(
                "[llmman] serving {} from {} as {} ({})",
                m.name,
                m.dir.display(),
                path.format(),
                mounted::VAR
            ),
            Err(e) => eprintln!("[llmman] warning: {} cannot be loaded: {e:#}", m.name),
        }
    }
    let auth = auth::Policy::from_env()?;
    let devices = pair::Devices::load(pair::Devices::path_for(&crate::daemon::bind_addr())?)?;
    if auth.enforced() {
        eprintln!("[llmman] API key required on every request (LLMMAN_API_KEYS)");
    } else if !crate::daemon::reachable_only_locally() {
        eprintln!(
            "[llmman] warning: LLMMAN_AUTH=off — serving everyone who can reach {} without a key",
            crate::daemon::bind_addr()
        );
    }
    let metrics_access =
        metrics_access_from_env(auth.enforced(), crate::daemon::reachable_only_locally());
    let managed_config = crate::config::managed().map_err(anyhow::Error::msg)?;
    if managed_config.enabled {
        if let Some((_, key)) = &tls {
            crate::config::owner_readable_only(key)
                .map_err(anyhow::Error::msg)
                .context("managed TLS private key permissions")?;
        }
    }
    let managed_routes = managed::routes(managed_config, auth.clone(), tls.is_some())?;
    anyhow::ensure!(
        tls.is_some() == crate::daemon::tls_scheme(),
        "LLMMAN_HOST and LLMMAN_TLS_CERT/LLMMAN_TLS_KEY disagree: an https:// host needs the \
         certificate and key, and they need an https:// host, so clients in this \
         environment connect the way the daemon listens"
    );

    // Outbound: peers and providers. `LLMMAN_TLS_CA` is trusted for both.
    let client = crate::auth::trusted_client()?
        .redirect(crate::authscheme::same_origin_redirects())
        .build()
        .context("build http client")?;

    let usage_log = crate::usage::enabled_from_env()
        .then(crate::usage::path)
        .transpose()?;
    let hybrid = hybrid::Hybrid::from_config(usage_log.as_deref())?;

    let state = AppState(Arc::new(Inner {
        manager: Mutex::new(ModelManager {
            running: HashMap::new(),
            pending_loads: 0,
        }),
        // Canonicalized now, while the file certainly still exists —
        // resolving later (in the handler) could fail once the install is
        // deleted, exactly the situation /api/version exists to expose.
        exe: std::env::current_exe()
            .ok()
            .map(|p| dunce::canonicalize(&p).unwrap_or(p)),
        runtime,
        llama_cpp_version,
        vllm_version: _args.vllm_version.clone(),
        vllm_image: _args.vllm_image.clone(),
        sglang_version: _args.sglang_version.clone(),
        ctx_size,
        ctx_size_explicit: ctx_size_explicit.is_some(),
        fitted_ctx: Default::default(),
        embedding_ctx_size: embedding_context_length_from_env(),
        hybrid_local_bytes: crate::hybrid::local_budget_bytes(
            ctx_size,
            hybrid_local_bytes_env.as_deref(),
        ),
        hybrid_local_bytes_explicit: crate::hybrid::local_budget_override(
            hybrid_local_bytes_env.as_deref(),
        )
        .is_some(),
        hybrid,
        flash_attention: flash_attention_from_env(),
        kv_cache_type: kv_cache_type_from_env(),
        split_mode: sched_spread_from_env(),
        num_parallel: num_parallel_from_env(),
        threads,
        cpu_limit,
        hardened,
        max_queue: max_queue_from_env(),
        max_loaded_models: max_loaded_models_from_env(),
        peers,
        pool: aggregation::Pool::new(max_replicas),
        memory,
        store_path,
        profiles: crate::tune::Profiles::open()?,
        cache_path,
        mounted,
        prompt_log: crate::promptlog::enabled_from_env()
            .then(crate::promptlog::path)
            .transpose()?,
        usage_log,
        shell,
        auth,
        devices,
        peer_key: crate::auth::peer_key(),
        client,
        media_loads: Default::default(),
        video_handover: Default::default(),
        stashed_videos: Default::default(),
        web_search: Arc::new(crate::websearch::Search::from_config()?),
        logins: crate::logins::flows::Hub::live(),
    }));

    // Managed routes have their own mandatory auth and bypass prompt logging
    // and the usage ledger.
    let app = build_router(state.clone(), metrics_access).merge(managed_routes);

    // Before the listener binds, so uptime counts from the daemon coming
    // up rather than from whenever something first scraped it.
    metrics::mark_process_start();

    // Before the listener: a malformed llmman.conf or LLMMAN_VERIFY is
    // fatal, and failing at exec is far better than booting cleanly and
    // then failing every pull with a config error.
    crate::verify::Policy::load().context("signature trust policy")?;

    // Before the bind, so a second daemon for the same port-0 LLMMAN_HOST
    // stops here, as a second one for a configured port stops at the bind.
    let port_lock = crate::daemon::PortLock::acquire()?;
    let addr = crate::daemon::bind_addr();
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(listener) => listener,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            return Err(anyhow::Error::new(e).context(port_in_use(tls.is_some()).await));
        }
        Err(e) => return Err(e).with_context(|| format!("bind {addr}")),
    };
    let port = listener.local_addr().context("listener address")?.port();
    let port_record = port_lock
        .as_ref()
        .map(|lock| lock.publish(port))
        .transpose()?;
    let addr = crate::daemon::bound_addr(port);
    connect::set_listener(tls.is_some(), port);
    eprintln!(
        "llmman serve listening on http{}://{addr}",
        if tls.is_some() { "s" } else { "" }
    );
    // After the bind: a second daemon that fails it leaves the first's token alone.
    shell::announce(&state.0.shell, &shell_token, tls.is_some(), &addr);

    // Background idle-unload reaper — see reap_idle_models's doc comment.
    tokio::spawn(reap_idle_models(state.clone()));

    // `--defer-runtime`: the skipped setup. Runtime::Lazy runs one setup at
    // a time, so a model load arriving meanwhile waits for this one.
    if _args.defer_runtime {
        let state = state.clone();
        tokio::spawn(async move {
            if let Err(e) = state.0.runtime.resolve().await {
                eprintln!(
                    "[llmman] warning: could not set up the llama.cpp runtime ({e:#}); \
                     the first model load that needs it will retry"
                );
            }
        });
    }

    // If a model was given on the command line, start loading it immediately
    // so the first request finds it already warm.
    // A provider-routed model has nothing to pre-load — there is no local
    // weight to warm, and `resolve` below would rewrite its
    // reference into a registry path it isn't. `cmd::launch` already
    // declines to pass one; this is the daemon's own guard for anyone
    // running `llmman serve <ref>` by hand. A hybrid pair warms its
    // local half, the only one that loads.
    if let Some(model) = _args
        .model
        .as_deref()
        .map(crate::hybrid::local_half)
        .filter(|m| !crate::providers::is_remote_ref(m))
    {
        match crate::shortnames::resolve(model) {
            Ok(resolved) => {
                let state_clone = state.clone();
                // `resolved` drops a metainfo URL's credentials; the pull needs them.
                let fetch = Fetch::of(model);
                tokio::spawn(Fetch::scope(fetch, async move {
                    match ensure_model(&state_clone, &resolved, None, None).await {
                        // ensure_model's own keep_alive (the daemon default, 5
                        // minutes) would otherwise start counting down the
                        // moment this finishes loading, with no request traffic
                        // to reset it — the idle reaper could unload a model
                        // asked for on the command line before it's ever
                        // actually used, defeating the whole point of
                        // pre-loading it. Pin it ("never unload") instead — a
                        // model named explicitly at startup is meant to stay
                        // warm for the daemon's lifetime, not just its first 5
                        // idle minutes.
                        Ok((_, _, guard)) => refresh_activity(guard, None).await,
                        Err(e) => eprintln!("[llmman] pre-load failed: {:#}", e.0),
                    }
                }));
            }
            Err(e) => eprintln!("[llmman] pre-load failed: {e}"),
        }
    }

    let stop = startup.graceful();
    // Owns the port record, so clients stop using the port as soon as
    // shutdown begins, before the listener closes.
    #[allow(clippy::async_yields_async)] // `serve_until` awaits it
    let shutdown = async move {
        stop.await;
        // Subscribed first, so a second stop during the cleanup below counts.
        let again = stop_signal();
        drop(port_record);
        // Before the drain: a request waiting on a pull would hold it.
        let _ = tokio::task::spawn_blocking(crate::childproc::terminate_all).await;
        again
    };
    serve_until(listener.into_std()?, tls, app, shutdown, DRAIN_LIMIT).await?;

    // Unload every running inference backend before exiting — the same
    // explicit unload `ollama serve` does when it traps SIGINT/SIGTERM
    // (server/routes.go's signal handler calling sched.unloadAllRunners).
    // Dropping each RunningModel kills local llama-server/vllm children
    // (kill_on_drop) and stops and removes container ones by name
    // (`container::Container`'s drop, which `run` waits for before the
    // process exits), so nothing is left orphaned with a model still
    // loaded in memory.
    state.0.manager.lock().await.running.clear();
    Ok(())
}

/// How long a stop waits for running replies.
const DRAIN_LIMIT: Duration = Duration::from_secs(30);

/// Serves `app` until `shutdown` resolves, then waits for running replies: at
/// most `limit`, or until the future `shutdown` returned resolves.
async fn serve_until<Again: std::future::Future<Output = ()>>(
    listener: std::net::TcpListener,
    tls: Option<(PathBuf, PathBuf)>,
    app: Router,
    shutdown: impl std::future::Future<Output = Again>,
    limit: Duration,
) -> anyhow::Result<()> {
    let app = app.into_make_service_with_connect_info::<std::net::SocketAddr>();
    let handle = axum_server::Handle::new();
    let serve = async {
        match tls {
            None => {
                axum_server::from_tcp(listener)
                    .handle(handle.clone())
                    .serve(app)
                    .await?
            }
            Some((cert, key)) => {
                // Both rustls providers are compiled in (reqwest's, the AWS
                // SDK's), so none is the default until one is installed.
                let _ = rustls::crypto::ring::default_provider().install_default();
                let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(&cert, &key)
                    .await
                    .with_context(|| {
                        format!(
                            "load TLS certificate {} and key {}",
                            cert.display(),
                            key.display()
                        )
                    })?;
                axum_server::from_tcp_rustls(listener, config)
                    .handle(handle.clone())
                    .serve(app)
                    .await?
            }
        }
        anyhow::Ok(())
    };
    let cut_off = async {
        let again = shutdown.await;
        handle.graceful_shutdown(None);
        if handle.connection_count() > 0 {
            eprintln!(
                "[llmman] waiting up to {}s for running replies; stop again to end them now",
                limit.as_secs()
            );
        }
        tokio::select! {
            _ = sleep(limit) => {}
            _ = again => {}
        }
        handle.shutdown();
    };
    tokio::select! {
        served = serve => served,
        _ = cut_off => Ok(()),
    }
}

/// Resolves when the daemon is asked to shut down: SIGINT (Ctrl-C) on all
/// platforms, plus SIGTERM on Unix — the same pair `ollama serve` traps
/// (see server/routes.go) and the graceful signal every supervisor sends
/// first (Ollama's app on darwin, sbx). Trapping it means an in-flight
/// request gets a chance to finish (axum stops accepting and drains) and
/// loaded models are unloaded deliberately, instead of the whole process
/// group being torn down mid-write. The handlers are installed on the call,
/// not when the future is first polled.
pub(crate) fn stop_signal() -> impl std::future::Future<Output = ()> + Send + 'static {
    // Installing a handler can fail: that arm then never resolves, rather
    // than shutting down immediately for no reason.
    #[cfg(unix)]
    let (mut ctrl_c, mut terminate) = {
        use tokio::signal::unix::{signal, SignalKind};
        (
            signal(SignalKind::interrupt()).ok(),
            signal(SignalKind::terminate()).ok(),
        )
    };
    #[cfg(unix)]
    async fn recv(sig: &mut Option<tokio::signal::unix::Signal>) {
        match sig {
            Some(sig) => {
                sig.recv().await;
            }
            None => std::future::pending().await,
        }
    }
    #[cfg(not(unix))]
    let mut ctrl_c = tokio::signal::windows::ctrl_c().ok();
    #[cfg(not(unix))]
    async fn recv(sig: &mut Option<tokio::signal::windows::CtrlC>) {
        match sig {
            Some(sig) => {
                sig.recv().await;
            }
            None => std::future::pending().await,
        }
    }
    async move {
        #[cfg(unix)]
        tokio::select! {
            _ = recv(&mut ctrl_c) => {}
            _ = recv(&mut terminate) => {}
        }
        #[cfg(not(unix))]
        recv(&mut ctrl_c).await;
    }
}

/// [`stop_signal`], said in the log.
fn shutdown_signal() -> impl std::future::Future<Output = ()> + Send + 'static {
    let stop = stop_signal();
    let tuner_gone = tuned::tuner_gone();
    async move {
        tokio::select! {
            _ = stop => {}
            _ = tuner_gone => {}
        }
        eprintln!("llmman serve shutting down");
    }
}

/// The error for a `LLMMAN_HOST` something already listens at.
async fn port_in_use(tls: bool) -> anyhow::Error {
    let holder = tokio::task::spawn_blocking(crate::daemon::identify_server)
        .await
        .ok()
        .flatten();
    anyhow!(port_in_use_message(
        &crate::daemon::bind_addr(),
        tls,
        holder.as_ref()
    ))
}

/// Explains why `TcpListener::bind(&addr)` hit `AddrInUse`, given what
/// [`crate::daemon::identify_server`] says of whatever holds the port.
fn port_in_use_message(
    addr: &str,
    tls: bool,
    holder: Option<&(crate::daemon::DaemonIdentity, bool)>,
) -> String {
    let scheme = if tls { "https" } else { "http" };
    let host = addr.rsplit_once(':').map_or(addr, |(h, _)| h);
    let host_env = if tls {
        format!("https://{host}:<port>")
    } else {
        format!("{host}:<port>")
    };
    match holder {
        Some((id, true)) => {
            let details = match (id.version(), id.pid()) {
                (Some(version), Some(pid)) => format!(" (version {version}, pid {pid})"),
                (Some(version), None) => format!(" (version {version})"),
                (None, Some(pid)) => format!(" (pid {pid})"),
                (None, None) => String::new(),
            };
            format!("llmman is already running at {scheme}://{addr}{details}")
        }
        Some((_, false)) => format!(
            "{addr} is used by another program; stop it, or choose another port with \
             LLMMAN_HOST={host_env}"
        ),
        None => format!(
            "{addr} is already in use; stop whatever is listening there, or choose another port \
             with LLMMAN_HOST={host_env}"
        ),
    }
}

#[cfg(test)]
mod credential_tests;
#[cfg(test)]
mod error_tests;
#[cfg(test)]
mod hybrid_tests;

#[cfg(test)]
mod inference_tests;
#[cfg(test)]
mod refresh_tests;
#[cfg(test)]
mod test_support;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod usage_tests;
