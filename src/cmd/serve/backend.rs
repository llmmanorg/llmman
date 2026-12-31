//! The backends `ensure_model` spawns: llama-server (local or in a
//! container), vLLM and vLLM-Omni, SGLang, `mlx_lm.server`, and
//! `ds4-server`. Spawning,
//! the stderr tail that turns a failed load into an error message,
//! readiness polling, and where the `llama-server` binary itself comes
//! from.

use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};

use anyhow::{anyhow, Context};
use reqwest::Client;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::time::{sleep, Duration, Instant};

use super::sched::parse_keep_alive_str;
use super::{canonical_ref, llama_log, AppState, Engine, ModelProcess, Target};
use crate::metrics::ModelMemory;
use crate::modelpack::{resolve_model, ModelPath};

/// `LLMMAN_SAFETENSORS_ENGINE`: which engine serves a
/// [`ModelPath::SafeTensors`] directory, the one format more than one
/// engine can. `Auto` (unset) is the pre-existing rule in
/// [`use_mlx_for_safetensors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SafetensorsEngine {
    Auto,
    /// `vllm`, even where `mlx_lm.server` would otherwise be preferred.
    Vllm,
    /// `sglang` — see [`spawn_sglang_server`].
    Sglang,
}

pub(super) const SAFETENSORS_ENGINE_VAR: &str = "LLMMAN_SAFETENSORS_ENGINE";

/// `vllm`/`sglang` (any case); unset or empty is `Auto`; anything else
/// `None`, for the caller to warn about.
pub(super) fn parse_safetensors_engine(value: Option<&str>) -> Option<SafetensorsEngine> {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() {
        return Some(SafetensorsEngine::Auto);
    }
    match value.to_ascii_lowercase().as_str() {
        "vllm" => Some(SafetensorsEngine::Vllm),
        "sglang" => Some(SafetensorsEngine::Sglang),
        _ => None,
    }
}

/// [`parse_safetensors_engine`] on the environment; an unrecognized value
/// is reported once and treated as `Auto`.
pub(super) fn safetensors_engine_from_env() -> SafetensorsEngine {
    static WARNED: std::sync::Once = std::sync::Once::new();
    engine_from_env(
        SAFETENSORS_ENGINE_VAR,
        "one of vllm/sglang",
        &WARNED,
        parse_safetensors_engine,
        SafetensorsEngine::Auto,
    )
}

/// `LLMMAN_GGUF_ENGINE`: which engine serves a [`ModelPath::Gguf`] load
/// (see [`gguf_goes_to_ds4`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GgufEngine {
    /// `ds4-server` for a [`DS4_ARCHITECTURES`] model when `ds4-server`
    /// is on `PATH`, llama-server otherwise.
    Auto,
    /// `ds4-server` for every generation GGUF — see [`spawn_ds4_server`].
    Ds4,
    LlamaServer,
}

pub(super) const GGUF_ENGINE_VAR: &str = "LLMMAN_GGUF_ENGINE";

/// `ds4` or `llama-server` (any case); unset or empty is `Auto`; anything
/// else `None`, for the caller to warn about.
pub(super) fn parse_gguf_engine(value: Option<&str>) -> Option<GgufEngine> {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() {
        return Some(GgufEngine::Auto);
    }
    match value.to_ascii_lowercase().as_str() {
        "ds4" => Some(GgufEngine::Ds4),
        "llama-server" => Some(GgufEngine::LlamaServer),
        _ => None,
    }
}

/// [`parse_gguf_engine`] on the environment; an unrecognized value is
/// reported once and treated as `Auto`.
pub(super) fn gguf_engine_from_env() -> GgufEngine {
    static WARNED: std::sync::Once = std::sync::Once::new();
    engine_from_env(
        GGUF_ENGINE_VAR,
        "one of ds4/llama-server",
        &WARNED,
        parse_gguf_engine,
        GgufEngine::Auto,
    )
}

/// The `general.architecture`s [`GgufEngine::Auto`] sends to ds4-server.
/// Not `deepseek4`: llama.cpp loads its own V4 GGUFs, which ds4 rejects.
pub(super) const DS4_ARCHITECTURES: &[&str] = &["deepseek41"];

pub(super) fn ds4_server_on_path() -> bool {
    crate::find_on_path("ds4-server").is_some()
}

/// Whether `model`, of GGUF architecture `arch`, goes to `ds4-server`
/// under `engine`: only a [`ModelPath::Gguf`], so every other format
/// keeps its own engine and runtime. Embedding and decision models stay
/// on llama-server: ds4 has no `/v1/embeddings` or `/v1/systemone`.
/// `ds4_on_path` is called only for an `Auto` [`DS4_ARCHITECTURES`] model.
pub(super) fn gguf_goes_to_ds4(
    engine: GgufEngine,
    model: &ModelPath,
    arch: Option<&str>,
    embedding: bool,
    decision: bool,
    ds4_on_path: impl FnOnce() -> bool,
) -> bool {
    matches!(model, ModelPath::Gguf(..))
        && ds4_serves_gguf(engine, arch, embedding, decision, ds4_on_path)
}

/// How a [`ModelPath::Gguf`] is served once `ensure_model` has decided
/// `ds4` and `speech` (see `resolve_target`): ds4 first, since it runs
/// from PATH under any runtime; then the speech worker; then llama-server.
/// `container` is whether a container runtime resolved, which the speech
/// and llama-server arms honour and ds4 ignores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GgufArm {
    Ds4,
    Speech { container: bool },
    LlamaServer { container: bool },
}

pub(super) fn gguf_arm(ds4: bool, speech: bool, container: bool) -> GgufArm {
    if ds4 {
        GgufArm::Ds4
    } else if speech {
        GgufArm::Speech { container }
    } else {
        GgufArm::LlamaServer { container }
    }
}

/// [`gguf_goes_to_ds4`] for a model already known to be a GGUF.
pub(super) fn ds4_serves_gguf(
    engine: GgufEngine,
    arch: Option<&str>,
    embedding: bool,
    decision: bool,
    ds4_on_path: impl FnOnce() -> bool,
) -> bool {
    if embedding || decision {
        return false;
    }
    match engine {
        GgufEngine::Ds4 => true,
        GgufEngine::LlamaServer => false,
        GgufEngine::Auto => {
            arch.is_some_and(|arch| DS4_ARCHITECTURES.contains(&arch)) && ds4_on_path()
        }
    }
}

/// `parse` on the environment variable `var`, warning once through
/// `warned` and falling back to `auto` when it returns `None`.
fn engine_from_env<T>(
    var: &str,
    choices: &str,
    warned: &std::sync::Once,
    parse: fn(Option<&str>) -> Option<T>,
    auto: T,
) -> T {
    let raw = std::env::var(var).ok();
    parse(raw.as_deref()).unwrap_or_else(|| {
        warned.call_once(|| {
            eprintln!(
                "[llmman] warning: {var}={:?} is not {choices}; ignoring it",
                raw.unwrap_or_default()
            );
        });
        auto
    })
}

/// Which local engine backs a resolved `ModelPath::SafeTensors`
/// directory when `LLMMAN_SAFETENSORS_ENGINE` is unset: `mlx_lm.server`
/// (see `spawn_mlx_server`) on macOS, `vllm` elsewhere. Every Mac is
/// taken to have Metal; `LLMMAN_SAFETENSORS_ENGINE=vllm` opts out.
///
/// Plain `vllm` (no plugin) has no Metal backend of its own at all — its
/// upstream-published macOS wheel is CPU-only. There *is* a way to make
/// `vllm serve` itself Metal-accelerated on Apple Silicon —
/// [vllm-metal](https://github.com/vllm-project/vllm-metal), an
/// installed-alongside `vllm.platform_plugins` plugin that overrides its
/// `CpuPlatform` autodetection with a real `MetalPlatform` (itself
/// implemented on top of MLX — see the `e2e` CI job's own "Install vLLM
/// (e2e)" step) — but it only supports a narrower set of model
/// families than `mlx_lm.server` does directly, and pulls in vLLM's own
/// full dependency footprint for a user who may not want any of the rest
/// of it. `mlx_lm.server` here is a separate, no-vLLM-at-all option: a
/// Mac gets real Metal acceleration through it without needing
/// vllm-metal (or vllm) at all.
pub(super) fn use_mlx_for_safetensors() -> bool {
    cfg!(target_os = "macos") && safetensors_engine_from_env() == SafetensorsEngine::Auto
}

/// [`use_mlx_for_safetensors`] for `dir`: a Mistral native layout, which
/// `mlx_lm.server` cannot load, and a decision model, for which it has no
/// `/v1/systemone`, go to vllm instead.
pub(super) fn use_mlx_for_safetensors_dir(dir: &Path) -> bool {
    use_mlx_for_safetensors()
        && !crate::modelpack::mistral::dir_is_native_layout(dir)
        && !crate::modelpack::dir_is_decision(dir)
}

/// A free port, never one of the last [`RECENT_PORTS`] handed out: the
/// listener is dropped before the backend binds, so concurrent loads could
/// otherwise share one.
pub(crate) fn find_free_port() -> anyhow::Result<u16> {
    static RECENT: StdMutex<VecDeque<u16>> = StdMutex::new(VecDeque::new());
    for _ in 0..1024 {
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        if claim_port(&mut RECENT.lock().unwrap_or_else(|e| e.into_inner()), port) {
            return Ok(port);
        }
    }
    anyhow::bail!("no free port that was not just handed out")
}

const RECENT_PORTS: usize = 256;

fn claim_port(recent: &mut VecDeque<u16>, port: u16) -> bool {
    if recent.contains(&port) {
        return false;
    }
    if recent.len() == RECENT_PORTS {
        recent.pop_front();
    }
    recent.push_back(port);
    true
}

/// Shared handle onto the last few lines a spawned inference backend wrote
/// to stdout/stderr — see `spawn_tail_relay`'s own doc comment for why
/// this exists and `wait_for_ready`'s use of it.
pub(super) type OutputTail = Arc<Tail>;

#[derive(Default)]
pub(super) struct Tail {
    lines: StdMutex<VecDeque<String>>,
    /// The line being written to stdout and the one to stderr: SGLang ends its
    /// progress bar only when it is full.
    unfinished: StdMutex<[String; 2]>,
    memory: StdMutex<MemoryReport>,
    /// The version in vLLM's startup banner.
    vllm_version: std::sync::OnceLock<String>,
    relays: StdMutex<Vec<tokio::task::JoinHandle<()>>>,
    /// Told when llama-server says that not everything fits in memory.
    short_of_memory: tokio::sync::Notify,
}

/// Starts what llama-server logs before it moves layers to the CPU or cuts
/// the context, with `of … MiB` or `s on all devices` after it.
const LLAMA_DOES_NOT_FIT: &str = "cannot meet free memory target";

/// llama-server's error on the model itself. A draft model is loaded later
/// and has its own.
const LLAMA_MODEL_FAILED: &str = "failed to load model, '";

/// `0.33.0` of the banner vLLM starts with, in colour: ` █▄█▀ █  version 0.33.0`.
fn banner_version(line: &str) -> Option<String> {
    let line = crate::tk::text::strip_ansi(line);
    let (_, version) = line.split_once("█  version ")?;
    version.split_whitespace().next().map(str::to_string)
}

impl Tail {
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, VecDeque<String>>> {
        self.lines.lock()
    }

    /// Takes in one line of the engine's output.
    pub(super) fn push(&self, line: String) {
        self.read_memory(&line);
        if let Some(version) = banner_version(&line) {
            let _ = self.vllm_version.set(version);
        }
        if let Ok(mut buf) = self.lock() {
            if buf.len() >= TAIL_LINES {
                buf.pop_front();
            }
            buf.push_back(line);
        }
    }

    fn set_unfinished(&self, to_stderr: bool, line: &str) {
        let mut unfinished = self.unfinished.lock().unwrap_or_else(|e| e.into_inner());
        line.clone_into(&mut unfinished[usize::from(to_stderr)]);
    }

    fn read_memory(&self, line: &str) {
        if line.contains(LLAMA_DOES_NOT_FIT) {
            self.short_of_memory.notify_one();
        }
        if MemoryReport::reads(line) {
            let mut report = self.memory.lock().unwrap_or_else(|e| e.into_inner());
            report.read(line);
        }
    }

    /// The memory the engine said it took, if it said so.
    pub(super) fn memory(&self) -> Option<ModelMemory> {
        let report = self.memory.lock().unwrap_or_else(|e| e.into_inner());
        report.total()
    }

    /// Returns once llama-server has said that what it was given does not all
    /// fit in memory, which it does before it loads anything.
    pub(super) async fn short_of_memory(&self) {
        self.short_of_memory.notified().await;
    }

    /// Whether it has said so.
    pub(super) fn was_short_of_memory(&self) -> bool {
        use futures::FutureExt;
        self.short_of_memory().now_or_never().is_some()
    }

    /// Whether llama-server failed on the model itself, not its draft model.
    pub(super) fn model_failed(&self) -> bool {
        self.lock()
            .is_ok_and(|lines| lines.iter().any(|l| l.contains(LLAMA_MODEL_FAILED)))
    }

    /// Waits up to [`TAIL_DRAIN`] for the relays to reach the end of their pipes.
    async fn drained(&self) {
        let relays = std::mem::take(&mut *self.relays.lock().unwrap_or_else(|e| e.into_inner()));
        let _ = tokio::time::timeout(TAIL_DRAIN, futures::future::join_all(relays)).await;
    }
}

/// In the configuration vLLM logs before it loads the model.
const VLLM_ON_CPU: &str = " device_config=cpu,";

/// Starts each load of llama-server, which loads again after a sleep.
const LLAMA_LOAD: &str = "load_model: loading model '";

/// llama-server's lines on a multimodal projector: the size of its file,
/// once for each modality in it, then the device it is on.
const PROJECTOR_SIZE: &str = "load_hparams: model size: ";
const PROJECTOR_DEVICE: &str = "mtmd_backends: using ";

/// What an engine's log says of the memory its model takes: the only place
/// llama-server (see [`llama_log`]) and vLLM report it.
#[derive(Default)]
struct MemoryReport {
    seen: bool,
    /// vLLM runs on the CPU, where it words its lines as on a GPU.
    vllm_on_cpu: bool,
    fixed: ModelMemory,
    /// The llama-server contexts so far: the model's, then a draft model's.
    contexts: u32,
    /// llama-server's scratch buffers by context, function and device. It
    /// sizes them more than once, and the largest is the one kept.
    compute: HashMap<String, (bool, u64)>,
    projector: u64,
    projector_on_cpu: Option<bool>,
}

impl MemoryReport {
    /// Whether `line` may matter; the cheap test every line gets.
    fn reads(line: &str) -> bool {
        line.contains(" buffer size = ")
            || line.contains("Model loading took ")
            || line.contains("Available KV cache memory: ")
            || line.contains(VLLM_ON_CPU)
            || line.contains(LLAMA_LOAD)
            || line.contains(PROJECTOR_SIZE)
            || line.contains(PROJECTOR_DEVICE)
    }

    fn read(&mut self, line: &str) {
        if line.contains(LLAMA_LOAD) {
            *self = Self::default();
            return;
        }
        if line.contains(VLLM_ON_CPU) {
            self.vllm_on_cpu = true;
            return;
        }
        for vllm in ["Model loading took ", "Available KV cache memory: "] {
            if let Some((_, rest)) = line.split_once(vllm) {
                if let Some(bytes) = parse_memory(rest) {
                    if self.vllm_on_cpu {
                        self.fixed.cpu += bytes;
                    } else {
                        self.fixed.gpu += bytes;
                    }
                    self.seen = true;
                }
                return;
            }
        }
        if let Some((_, size)) = line.split_once(PROJECTOR_SIZE) {
            self.projector = parse_memory(size).unwrap_or_default();
            return;
        }
        if let Some((_, device)) = line.split_once(PROJECTOR_DEVICE) {
            // `RPC` is another machine's memory.
            let local = !device.starts_with("RPC");
            self.projector_on_cpu = local.then(|| device.starts_with("CPU"));
            return;
        }
        // `load_tensors:   CUDA0 model buffer size =  762.81 MiB`
        let Some((what, amount)) = line.split_once(" buffer size = ") else {
            return;
        };
        let Some((function, buffer)) = what.rsplit_once(": ") else {
            return;
        };
        let function = function.split_whitespace().last().unwrap_or_default();
        let mut words = buffer.split_whitespace();
        let (Some(device), Some(kind)) = (words.next(), words.next_back()) else {
            return;
        };
        // Another machine's memory.
        if device.starts_with("RPC") {
            return;
        }
        let Some(bytes) = parse_memory(amount) else {
            return;
        };
        self.seen = true;
        // `AMX` is the CPU's matrix unit.
        let host = device.starts_with("CPU") || device.contains("_Host") || device == "AMX";
        // The first buffer a context reports.
        if function == "llama_context" && kind == "output" {
            self.contexts += 1;
        }
        if kind == "compute" {
            let key = format!("{} {function} {device}", self.contexts);
            let largest = self.compute.entry(key).or_insert((host, 0));
            largest.1 = largest.1.max(bytes);
        } else if host {
            self.fixed.cpu += bytes;
        } else {
            self.fixed.gpu += bytes;
        }
    }

    fn total(&self) -> Option<ModelMemory> {
        let mut total = self.fixed;
        let projector = self.projector_on_cpu.map(|host| (host, self.projector));
        for (host, bytes) in self.compute.values().copied().chain(projector) {
            if host {
                total.cpu += bytes;
            } else {
                total.gpu += bytes;
            }
        }
        self.seen.then_some(total)
    }
}

/// The bytes of a leading `762.81 MiB` or `0.75 GiB`.
fn parse_memory(text: &str) -> Option<u64> {
    let mut words = text.split_whitespace();
    let number: f64 = words.next()?.parse().ok()?;
    let unit = match words.next()?.trim_end_matches(',') {
        "MiB" => 1u64 << 20,
        "GiB" => 1 << 30,
        _ => return None,
    };
    (number.is_finite() && number >= 0.0).then_some((number * unit as f64) as u64)
}

/// How many trailing output lines `OutputTail` keeps — enough to catch a
/// one-or-two-line startup failure (a dynamic-linker error, "no such
/// file", an out-of-memory abort, ...) without holding onto an unbounded
/// amount of a chatty child's output.
const TAIL_LINES: usize = 20;

/// Relays a spawned child's piped stdout/stderr line-by-line to this
/// process's own stdout/stderr — preserving exactly what an inherited
/// (the previous default) stdio handle would have shown up as in
/// `llmman serve`'s own log (see daemon.rs's redirection of that to
/// serve.log) — while also appending each line to `tail` (bounded to the
/// last `TAIL_LINES`), so a caller that only learns of a crash after the
/// fact (see `wait_for_ready`) can still report *why*, instead of just
/// "the process exited" with the actual reason sitting only in a log file
/// the caller (an HTTP client, ultimately a chat UI) never sees.
///
/// Of a line `filter` hides, only the memory it reports is kept.
fn spawn_tail_relay(
    reader: impl AsyncRead + Unpin + Send + 'static,
    tail: OutputTail,
    to_stderr: bool,
    mut filter: Option<llama_log::Filter>,
) {
    let owner = tail.clone();
    let relay = tokio::spawn(async move {
        let mut reader = BufReader::new(reader);
        let mut bytes = Vec::new();
        // Not `lines()`, which stops at invalid UTF-8: llama-server cuts
        // the model metadata it logs in the middle of a character.
        loop {
            let (read, ended) = match reader.fill_buf().await {
                Ok([]) | Err(_) if bytes.is_empty() => break,
                Ok([]) | Err(_) => (0, true),
                Ok(new) => {
                    let end = new.iter().position(|b| *b == b'\n');
                    bytes.extend_from_slice(&new[..end.unwrap_or(new.len())]);
                    (end.map_or(new.len(), |end| end + 1), end.is_some())
                }
            };
            reader.consume(read);
            if !ended {
                if filter.is_none() {
                    let state = bytes.strip_suffix(b"\r").unwrap_or(&bytes);
                    let state = state.rsplit(|b| *b == b'\r').next().unwrap_or(state);
                    tail.set_unfinished(to_stderr, &String::from_utf8_lossy(state));
                }
                continue;
            }
            tail.set_unfinished(to_stderr, "");
            let line = bytes.strip_suffix(b"\r").unwrap_or(&bytes);
            let line = String::from_utf8_lossy(line).into_owned();
            bytes.clear();
            if filter.as_mut().is_some_and(|f| f.hides(&line)) {
                tail.read_memory(&line);
                continue;
            }
            if to_stderr {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
            tail.push(line);
        }
    });
    owner
        .relays
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(relay);
}

pub(super) async fn spawn_llama_server(
    bin: &Path,
    model: &Path,
    mmproj: Option<&Path>,
    opts: crate::container::LlamaOptions<'_>,
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let crate::container::LlamaOptions {
        port,
        ctx_size,
        flash_attention,
        kv_cache_type,
        context_shift,
        split_mode,
        num_parallel,
        embeddings,
        reranking,
        batch_size,
        threads,
        // A local child shares the daemon's cgroup already, and
        // `hardened` is a container `run` flag.
        cpus: _,
        hardened: _,
        draft,
        extra_args,
    } = opts;
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args([
        "--model",
        model.to_str().context("non-UTF-8 model path")?,
        "--port",
        &port.to_string(),
        "--host",
        "127.0.0.1",
    ]);
    // See ModelPath::mmproj's doc comment — enables llama-server to
    // actually act on `images` (vision) and serve
    // `/v1/audio/transcriptions` (audio) instead of silently ignoring
    // both.
    if let Some(mmproj) = mmproj {
        cmd.args([
            "--mmproj",
            mmproj.to_str().context("non-UTF-8 mmproj path")?,
        ]);
    }
    if let Some(draft) = draft {
        cmd.args([
            "--model-draft",
            draft.to_str().context("non-UTF-8 draft model path")?,
        ]);
    }
    // `ctx_size` is already the effective value (see
    // context_length_from_env); `None` leaves --ctx-size unset, falling
    // back to n_ctx_train.
    if let Some(n) = ctx_size {
        cmd.args(["--ctx-size", &n.to_string()]);
    }
    // See flash_attention_from_env's doc comment; `None` leaves
    // --flash-attn unset, falling back to llama-server's own `auto`.
    if let Some(mode) = flash_attention {
        cmd.args(["--flash-attn", mode]);
    }
    // See kv_cache_type_from_env's doc comment; `None` leaves
    // --cache-type-k/-v unset, falling back to llama-server's own `f16`.
    if let Some(t) = kv_cache_type {
        cmd.args(["--cache-type-k", t, "--cache-type-v", t]);
    }
    // See supports_context_shift's doc comment.
    cmd.arg(if context_shift {
        "--context-shift"
    } else {
        "--no-context-shift"
    });
    // See sched_spread_from_env's doc comment; `None` leaves
    // --split-mode unset, falling back to llama-server's own `layer`.
    if let Some(mode) = split_mode {
        cmd.args(["--split-mode", mode]);
    }
    // See num_parallel_from_env's doc comment.
    if let Some(n) = num_parallel {
        cmd.args(["--parallel", &n.to_string()]);
    }
    // See threads_from_env_or_host's doc comment; `None` leaves
    // --threads unset, falling back to llama-server's own autodetection.
    if let Some(n) = threads {
        cmd.args(["--threads", &n.to_string()]);
    }
    // See LlamaOptions::embeddings, ::reranking and ::batch_size.
    if let Some(flag) = crate::container::pooling_flag(embeddings, reranking) {
        cmd.arg(flag);
    }
    if let Some(n) = batch_size {
        let n = n.to_string();
        cmd.args(["-b", &n, "-ub", &n]);
    }
    cmd.args(extra_args);
    let raised_log_level = raise_log_level(&mut cmd, extra_args);
    // See GPU_VISIBLE_DEVICE_VARS's own doc comment — already inherited
    // by default, forwarded explicitly here for clarity.
    for var in GPU_VISIBLE_DEVICE_VARS {
        if let Ok(val) = std::env::var(var) {
            cmd.env(var, val);
        }
    }
    // See LLAMA_CPP_ENV_PASSTHROUGH_VARS's doc comment.
    for var in LLAMA_CPP_ENV_PASSTHROUGH_VARS {
        if let Ok(val) = std::env::var(var) {
            cmd.env(var, val);
        }
    }
    cmd.envs(llama_fit_floor());
    // llama.cpp's Android release is a 7 KiB `llama-server` launcher whose
    // real code is in sibling `libllama-server-impl.so`/`libggml*.so`, none
    // of which carry a RUNPATH (the Ubuntu, macOS and Windows builds embed
    // one, or are static). Bionic's linker only searches LD_LIBRARY_PATH
    // and system dirs, so name the binary's own directory — after
    // resolving a symlink, which is how the Android app exposes it on PATH.
    #[cfg(target_os = "android")]
    {
        let lib_dir = std::fs::canonicalize(bin)
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .or_else(|| bin.parent().map(Path::to_path_buf));
        if let Some(lib_dir) = lib_dir {
            let mut value = lib_dir.into_os_string();
            if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
                if !existing.is_empty() {
                    value.push(":");
                    value.push(existing);
                }
            }
            cmd.env("LD_LIBRARY_PATH", value);
        }
    }
    crate::debug_log!("spawning {}: {:?}", bin.display(), cmd);
    // Piped (not inherited) so a startup crash's own explanation — e.g. a
    // dynamic linker's "error while loading shared libraries" — can be
    // captured into `tail` and surfaced by `wait_for_ready`, not just
    // dropped into a log file nobody making the request ever sees. See
    // `spawn_tail_relay`'s own doc comment for how this keeps showing up
    // in that log too.
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    let mut child = crate::childproc::spawn_backend(&mut cmd)
        .with_context(|| format!("spawn llama-server from {}", bin.display()))?;
    let tail = tail_llama_output(&mut child, raised_log_level);
    Ok((child, tail))
}

/// Sets [`llama_log::RAISED_LEVEL`] on a local llama-server, unless the user
/// has set log options.
fn raise_log_level(cmd: &mut tokio::process::Command, extra_args: &[String]) -> bool {
    let raise = llama_log::raises_level(extra_args, true);
    if raise {
        let (var, level) = llama_log::RAISED_LEVEL;
        cmd.env(var, level);
    }
    raise
}

/// Takes `child`'s piped stdout/stderr and relays both through
/// [`spawn_tail_relay`], returning the shared tail.
pub(super) fn tail_child_output(child: &mut tokio::process::Child) -> OutputTail {
    tail_llama_output(child, false)
}

/// [`tail_child_output`] for llama-server, without the lines that are there
/// only because llmman raised its log level.
pub(super) fn tail_llama_output(
    child: &mut tokio::process::Child,
    raised_log_level: bool,
) -> OutputTail {
    let tail = OutputTail::default();
    let filter = || raised_log_level.then(llama_log::Filter::default);
    if let Some(stdout) = child.stdout.take() {
        spawn_tail_relay(stdout, tail.clone(), false, filter());
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_tail_relay(stderr, tail.clone(), true, filter());
    }
    tail
}

/// vLLM should only override its model-derived default for explicit
/// positive user input. This deliberately skips backend_ctx_size's
/// num_parallel scaling because vLLM's limit is per request, not split
/// across llama-server-style request slots.
pub(super) fn vllm_max_model_len(ctx_size: Option<u32>, ctx_size_explicit: bool) -> Option<u32> {
    ctx_size.filter(|n| ctx_size_explicit && *n > 0)
}

/// Extra argv appended to every `vllm serve` (plain and `--omni`, local
/// or in a container): the engine's own knobs, `--dtype bfloat16 --tp 2`.
pub(super) const VLLM_ARGS_VAR: &str = "LLMMAN_VLLM_ARGS";

/// The same for `sglang serve` / `sglang.launch_server`.
pub(super) const SGLANG_ARGS_VAR: &str = "LLMMAN_SGLANG_ARGS";

/// The same for `ds4-server`.
pub(super) const DS4_ARGS_VAR: &str = "LLMMAN_DS4_ARGS";

/// The same for `llama-server`, without `--port`/`--host`
/// ([`check_extra_args_env`]): llama-server deprecates repeating a flag.
pub(super) const LLAMA_ARGS_VAR: &str = "LLMMAN_LLAMA_ARGS";

/// Splits an `LLMMAN_*_ARGS` or `LLMMAN_SHELL` value on whitespace. An
/// argument that starts with `'` or `"` runs to the matching quote, so it
/// can hold a space, and loses the quotes; any other quote, backslash or
/// `#` is literal. `LLMMAN_*_ARGS` is appended after llmman's own flags, so
/// a repeated flag wins on an argparse engine, except `--port` and
/// `--host` (see [`append_extra_args`]).
pub(super) fn split_quoted_args(value: Option<&str>) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut chars = value.unwrap_or_default().chars().enumerate().peekable();
    loop {
        while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {}
        let Some(&(at, first)) = chars.peek() else {
            return Ok(args);
        };
        let mut arg = String::new();
        if first == '\'' || first == '"' {
            chars.next();
            loop {
                match chars.next() {
                    Some((_, c)) if c == first => break,
                    Some((_, c)) => arg.push(c),
                    // The position, not the argument: it may be a secret.
                    None => {
                        return Err(format!(
                            "missing closing quote for the {first} at character {}",
                            at + 1
                        ))
                    }
                }
            }
        }
        while let Some((_, c)) = chars.next_if(|(_, c)| !c.is_whitespace()) {
            arg.push(c);
        }
        args.push(arg);
    }
}

/// [`split_quoted_args`] on the environment variable `var`; empty if it
/// does not split, which [`check_extra_args_env`] refuses at startup.
pub(super) fn extra_args_from_env(var: &str) -> Vec<String> {
    split_quoted_args(std::env::var(var).ok().as_deref()).unwrap_or_default()
}

/// `LLMMAN_LLAMA_ARGS`, and `--metrics` under `LLMMAN_METRICS=1`: off unless
/// asked for, unlike vLLM's.
pub(super) fn llama_extra_args_from_env() -> Vec<String> {
    let mut args = extra_args_from_env(LLAMA_ARGS_VAR);
    if super::metrics_forced_from_env() && !llama_sets(&args, "--metrics", None) {
        args.push("--metrics".into());
    }
    args
}

/// Whether the user set llama-server's `flag`: in `extra` (a split
/// `LLMMAN_LLAMA_ARGS`), or as `env` when llama-server inherits it.
pub(super) fn llama_sets(extra: &[String], flag: &str, env: Option<&str>) -> bool {
    extra.iter().any(|a| {
        a.strip_prefix(flag)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
    }) || env.is_some_and(|env| std::env::var_os(env).is_some())
}

/// The `think` values llama-server takes for `controls`, and whether
/// `minimal` and `low` get a budget (not with the user's `--reasoning-budget`
/// in `extra` or, if `inherits_env`, the environment). A user's own
/// template replaces the one `controls` read: no values.
pub(super) fn llama_thinking(
    controls: &crate::chat_template::ThinkingControls,
    extra: &[String],
    inherits_env: bool,
) -> (Option<crate::chat_template::Thinking>, bool) {
    let inherited = |var| inherits_env.then_some(var);
    let user_template = ["--chat-template", "--chat-template-file"]
        .iter()
        .zip(["LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE"])
        .any(|(flag, env)| llama_sets(extra, flag, inherited(env)));
    if user_template {
        return (None, false);
    }
    let budgeted = !llama_sets(
        extra,
        "--reasoning-budget",
        inherited("LLAMA_ARG_THINK_BUDGET"),
    );
    (controls.thinking(budgeted), budgeted)
}

/// llama-server's flags that size each slot's context, with their env vars.
const LLAMA_SLOT_CONTEXT_FLAGS: &[(&str, &str)] = &[
    ("-c", "LLAMA_ARG_CTX_SIZE"),
    ("--ctx-size", "LLAMA_ARG_CTX_SIZE"),
    ("-np", "LLAMA_ARG_N_PARALLEL"),
    ("--parallel", "LLAMA_ARG_N_PARALLEL"),
    ("-kvu", "LLAMA_ARG_KV_UNIFIED"),
    ("--kv-unified", "LLAMA_ARG_KV_UNIFIED"),
    ("-no-kvu", "LLAMA_ARG_KV_UNIFIED"),
    ("--no-kv-unified", "LLAMA_ARG_KV_UNIFIED"),
    ("--kv-unified-per-slot", "LLAMA_ARG_KV_UNIFIED_PER_SLOT"),
];

/// Whether `extra` (a split `LLMMAN_LLAMA_ARGS`, which overrides llmman's
/// flags) or, if `inherits_env`, the environment sets one of
/// [`LLAMA_SLOT_CONTEXT_FLAGS`].
pub(super) fn llama_sets_slot_context(extra: &[String], inherits_env: bool) -> bool {
    LLAMA_SLOT_CONTEXT_FLAGS
        .iter()
        .any(|(flag, env)| llama_sets(extra, flag, inherits_env.then_some(*env)))
}

/// Whether `extra` or, if `inherits_env`, the environment sets llama-server's
/// context, which is then not the engine's to choose.
pub(super) fn llama_sets_context(extra: &[String], inherits_env: bool) -> bool {
    let env = inherits_env.then_some("LLAMA_ARG_CTX_SIZE");
    ["-c", "--ctx-size"]
        .iter()
        .any(|flag| llama_sets(extra, flag, env))
}

/// Whether the model has layers with a sliding attention window. Its slots
/// share the start of a prompt only with `--swa-full`, which keeps the whole
/// context in memory for them.
pub(super) fn has_sliding_window(info: &crate::gguf::Info) -> bool {
    info.architecture()
        .and_then(|arch| info.u64(&format!("{arch}.attention.sliding_window")))
        .is_some_and(|tokens| tokens > 0)
}

/// Whether llama-server's slots are to share the start of a prompt that
/// arrives in several requests at once. They need one KV cache, which the
/// engine's own slot count brings, and neither context shifting nor
/// `--cache-reuse`.
pub(super) fn llama_shares_prompts(
    num_parallel: Option<u32>,
    extra: &[String],
    inherits_env: bool,
) -> bool {
    num_parallel.is_none()
        && !llama_sets_slot_context(extra, inherits_env)
        && ![
            ("--swa-full", "LLAMA_ARG_SWA_FULL"),
            ("--context-shift", "LLAMA_ARG_CONTEXT_SHIFT"),
            ("--cache-reuse", "LLAMA_ARG_CACHE_REUSE"),
        ]
        .iter()
        .any(|(flag, env)| llama_sets(extra, flag, inherits_env.then_some(*env)))
}

/// Fails on the first `LLMMAN_*_ARGS` that [`split_quoted_args`] rejects,
/// naming the variable and the quote's position but not the value, or on
/// `--port`/`--host` in `LLMMAN_LLAMA_ARGS`.
pub(super) fn check_extra_args_env() -> anyhow::Result<()> {
    for var in [VLLM_ARGS_VAR, SGLANG_ARGS_VAR, DS4_ARGS_VAR, LLAMA_ARGS_VAR] {
        if let Ok(value) = std::env::var(var) {
            let args = split_quoted_args(Some(&value)).map_err(|e| anyhow!("{var}: {e}"))?;
            if var == LLAMA_ARGS_VAR {
                if let Some(flag) = args.iter().find(|a| *a == "--port" || *a == "--host") {
                    anyhow::bail!("{var}: llmman sets {flag} itself");
                }
            }
        }
    }
    Ok(())
}

/// Whether `extra` or, if `inherits_env`, the environment sets llama-server's
/// slot count, overriding llmman's `--parallel`.
pub(super) fn llama_sets_parallel(extra: &[String], inherits_env: bool) -> bool {
    let env = inherits_env.then_some("LLAMA_ARG_N_PARALLEL");
    ["-np", "--parallel"]
        .iter()
        .any(|flag| llama_sets(extra, flag, env))
}

/// What to say when `LLMMAN_NUM_PARALLEL` is `n` and a safetensors model was
/// loaded on `engine`, which does not take it: the engine's own limit, unless
/// the variable for its arguments, split by `extra_args`, already sets that.
pub(super) fn num_parallel_note(
    engine: Engine,
    n: u32,
    extra_args: impl Fn(&str) -> Vec<String>,
) -> Option<String> {
    let note = "LLMMAN_NUM_PARALLEL is for llama-server only";
    let (name, var, flag) = match engine {
        Engine::Vllm => ("vLLM", VLLM_ARGS_VAR, "--max-num-seqs"),
        Engine::Sglang => ("SGLang", SGLANG_ARGS_VAR, "--max-running-requests"),
        Engine::Mlx => return Some(note.to_string()),
        Engine::LlamaServer | Engine::VllmOmni | Engine::Ds4 | Engine::Speech => return None,
    };
    (!super::tuned::sets_any(&extra_args(var), &[flag]))
        .then(|| format!("{note}; for {name} use {var}='{flag} {n}'"))
}

/// Appends `extra` (a split `LLMMAN_*_ARGS`), then `--port port --host
/// host`. vllm, sglang and ds4-server keep each flag's last value, so
/// llmman's win however `extra` spells them (argparse takes abbreviations).
fn append_extra_args(args: &mut Vec<String>, extra: Vec<String>, host: &str, port: u16) {
    args.extend(extra);
    args.extend([
        "--port".into(),
        port.to_string(),
        "--host".into(),
        host.into(),
    ]);
}

/// argv after the `vllm` binary, without `--port`/`--host` (see
/// [`vllm_serve_args_from_env`]). Kept separate so context forwarding is
/// testable.
pub(super) fn vllm_serve_args(
    model_dir: &str,
    model_name: &str,
    max_model_len: Option<u32>,
) -> Vec<String> {
    let mut args = vec![
        "serve".into(),
        model_dir.into(),
        // Register the model under the same name used in API requests so
        // {"model": "<ref>"} is accepted by vllm's OpenAI-compatible API.
        "--served-model-name".into(),
        model_name.into(),
    ];
    if let Some(n) = max_model_len {
        args.push("--max-model-len".into());
        args.push(n.to_string());
    }
    args
}

/// The arguments vllm needs for the model directory `model_dir` (a host
/// path): the parsers for its `config.json` `model_type` (agents send
/// `tool_choice: "auto"`, which vllm rejects with a 400 without them), whole
/// prompts per step for a model that is not causal, or, in Mistral's native
/// layout, [`mistral_native_args`]. They come before `LLMMAN_VLLM_ARGS`, so a
/// flag set there wins.
pub(super) fn vllm_family_args(model_dir: &Path) -> Vec<String> {
    if crate::modelpack::mistral::dir_is_native_layout(model_dir) {
        return mistral_native_args(model_dir);
    }
    let config = std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .unwrap_or_default();
    if config["is_causal"] == false {
        // vLLM turns chunked prefill off for such a model itself, but only
        // after sizing a step for it, and then refuses the longer context.
        return vec!["--no-enable-chunked-prefill".into()];
    }
    let (tool_calls, reasoning) = match config["model_type"].as_str() {
        Some("qwen3_5" | "qwen3_5_moe") => ("qwen3_coder", "qwen3"),
        // Only 1.5 has this key, and only 1.0 uses the `muse_glimmer` parsers.
        Some("muse_glimmer") if config["vision_config"]["use_ij_pos_encoding"] == true => {
            ("muse", "muse")
        }
        Some("muse_glimmer") => ("muse_glimmer", "muse_glimmer"),
        _ => return Vec::new(),
    };
    [
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_calls,
        "--reasoning-parser",
        reasoning,
    ]
    .map(String::from)
    .to_vec()
}

const MISTRAL_FORMAT_ARGS: [&str; 6] = [
    "--tokenizer-mode",
    "mistral",
    "--config-format",
    "mistral",
    "--load-format",
    "mistral",
];

/// What vllm needs to load Mistral's native layout: the three format flags,
/// and `--speculative-config` (method `mtp`, depth from `params.json`) when
/// the model has an MTP head. The context length is the usual
/// `LLMMAN_CONTEXT_LENGTH` rule.
///
/// The tool-call and reasoning parsers are not passed: on vllm 0.33.0 with
/// `mistral_common` 1.13.0, which the default image can be, they make every
/// chat request fail with a 400, and the versions in an image cannot be
/// known before it starts. `LLMMAN_VLLM_ARGS` turns them on.
fn mistral_native_args(model_dir: &Path) -> Vec<String> {
    let mut args = MISTRAL_FORMAT_ARGS.map(String::from).to_vec();
    if let Some(depth) = crate::modelpack::mistral::dir_mtp_depth(model_dir) {
        args.push("--speculative-config".into());
        args.push(
            serde_json::json!({"method": "mtp", "num_speculative_tokens": depth}).to_string(),
        );
    }
    args
}

/// The refusal for a Mistral native layout asked of `engine`, which cannot
/// load it.
pub(super) fn mistral_native_unsupported(model_ref: &str, engine: &str) -> anyhow::Error {
    anyhow!(
        "{model_ref} is in Mistral's native checkpoint layout (params.json and consolidated \
         safetensors weights, no config.json), which {engine} cannot load; only vllm runs it, \
         so unset {SAFETENSORS_ENGINE_VAR} or set it to vllm"
    )
}

/// Refuses a Mistral native layout when `engine` is SGLang. `Auto` is not
/// refused: [`use_mlx_for_safetensors_dir`] keeps it off `mlx_lm.server`.
pub(super) fn check_safetensors_layout(
    model_ref: &str,
    model: &ModelPath,
    engine: SafetensorsEngine,
) -> anyhow::Result<()> {
    match engine {
        SafetensorsEngine::Sglang if model.is_mistral_native() => {
            Err(mistral_native_unsupported(model_ref, "sglang"))
        }
        _ => Ok(()),
    }
}

/// [`vllm_serve_args`], then `family` (see [`vllm_family_args`], and a tuning
/// profile's flags), then
/// `LLMMAN_VLLM_ARGS`, `--port` and `--host` (see [`append_extra_args`]).
/// Shared with `container::spawn_engine`, which passes its `/models` mount
/// and `0.0.0.0`.
pub(super) fn vllm_serve_args_from_env(
    model_dir: &str,
    host: &str,
    port: u16,
    model_name: &str,
    max_model_len: Option<u32>,
    family: &[String],
) -> Vec<String> {
    let mut args = vllm_serve_args(model_dir, model_name, max_model_len);
    args.extend(family.iter().cloned());
    append_extra_args(&mut args, extra_args_from_env(VLLM_ARGS_VAR), host, port);
    args
}

/// `<bin> <args>` in its own process group, so [`ModelProcess`]'s Drop can
/// kill the engine's whole worker tree (not just this pid) without
/// killing us. vllm and sglang both fork workers.
fn grouped_command(bin: &Path, args: Vec<String>) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(args).kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd
}

pub(super) async fn spawn_vllm_server(
    model_dir: &Path,
    port: u16,
    model_name: &str,
    max_model_len: Option<u32>,
    family: &[String],
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let vllm = which_binary("vllm")?;
    spawn_vllm_binary(&vllm, model_dir, port, model_name, max_model_len, family)
}

fn spawn_vllm_binary(
    vllm: &Path,
    model_dir: &Path,
    port: u16,
    model_name: &str,
    max_model_len: Option<u32>,
    family: &[String],
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let args = vllm_serve_args_from_env(
        model_dir.to_str().context("non-UTF-8 model path")?,
        "127.0.0.1",
        port,
        model_name,
        max_model_len,
        family,
    );
    spawn_piped(grouped_command(vllm, args), vllm, "vllm")
}

/// Set (`1`/`true`/...) to keep Cosmos3's safety guardrails on under
/// vLLM-Omni; see [`vllm_omni_serve_args`].
const VLLM_OMNI_GUARDRAILS_VAR: &str = "LLMMAN_VLLM_OMNI_GUARDRAILS";

/// argv after `vllm` for a [`ModelPath::Omni`] model: [`vllm_serve_args`]
/// plus `--omni` (the vLLM-Omni plugin picks the pipeline from
/// `model_index.json`), no `--max-model-len` (no context window).
///
/// `--no-guardrails` unless `LLMMAN_VLLM_OMNI_GUARDRAILS` is set: Cosmos3's
/// guardrails need the `cosmos-guardrail` package and a runtime download of
/// the gated `nvidia/Cosmos-1.0-Guardrail`, and vLLM-Omni refuses to start
/// without them — a model served from llmman's store has neither.
/// `--init-timeout` mirrors llmman's load deadline so vLLM-Omni's own
/// (10 minutes) does not give up first.
fn vllm_omni_serve_args(
    model_dir: &str,
    model_name: &str,
    guardrails: bool,
    init_timeout: Duration,
) -> Vec<String> {
    let mut args = vllm_serve_args(model_dir, model_name, None);
    args.push("--omni".into());
    if !guardrails {
        args.push("--no-guardrails".into());
    }
    args.push("--init-timeout".into());
    args.push(init_timeout.as_secs().max(1).to_string());
    args
}

/// [`vllm_omni_serve_args`] from the environment, plus `LLMMAN_VLLM_ARGS`,
/// `--port` and `--host` (see [`append_extra_args`]); an unbounded
/// `LLMMAN_LOAD_TIMEOUT` becomes a day.
pub(super) fn vllm_omni_serve_args_from_env(
    model_dir: &str,
    host: &str,
    port: u16,
    model_name: &str,
) -> Vec<String> {
    let guardrails = crate::env_flag_set(VLLM_OMNI_GUARDRAILS_VAR);
    let init_timeout = load_timeout_from_env().unwrap_or(Duration::from_secs(24 * 3600));
    let mut args = vllm_omni_serve_args(model_dir, model_name, guardrails, init_timeout);
    append_extra_args(&mut args, extra_args_from_env(VLLM_ARGS_VAR), host, port);
    args
}

/// `vllm serve --omni` from the `vllm` on `PATH`.
pub(super) async fn spawn_vllm_omni_server(
    model_dir: &Path,
    port: u16,
    model_name: &str,
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let vllm = which_binary("vllm")?;
    if !vllm_has_omni_plugin(&vllm).await {
        anyhow::bail!(
            "{} has no vllm-omni plugin, which a Diffusers-layout model needs \
             (`uv pip install vllm-omni` into the same environment, or serve it \
             with --runtime docker to use the vllm/vllm-omni image)",
            vllm.display()
        );
    }
    let args = vllm_omni_serve_args_from_env(
        model_dir.to_str().context("non-UTF-8 model path")?,
        "127.0.0.1",
        port,
        model_name,
    );
    spawn_piped(grouped_command(&vllm, args), &vllm, "vllm --omni")
}

/// Spawns `cmd` with stdio piped, like a llama-server's, so a startup
/// failure's reason reaches `wait_for_ready` through the returned tail.
fn spawn_piped(
    mut cmd: tokio::process::Command,
    bin: &Path,
    what: &str,
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    crate::debug_log!("spawning {}: {:?}", bin.display(), cmd);
    let mut child = crate::childproc::spawn_backend(&mut cmd)
        .with_context(|| format!("spawn {what} from {}", bin.display()))?;
    let tail = tail_child_output(&mut child);
    Ok((child, tail))
}

/// The name SGLang registers `model_ref` under. SGLang reads `:` in
/// `--served-model-name` and in a request's `model` as its
/// `model:lora-adapter` separator, so a reference's `:tag` becomes `-tag`;
/// `backend_wire_model` rewrites requests to match.
pub(super) fn sglang_served_model_name(model_ref: &str) -> String {
    model_ref.replace(':', "-")
}

/// argv after SGLang's launcher (`sglang serve` locally, `python3 -m
/// sglang.launch_server` in the `lmsysorg/sglang` image): the same shape
/// as [`vllm_serve_args`] in SGLang's spelling (no `--port`/`--host`), with
/// `--context-length` fed by the [`vllm_max_model_len`] rule.
pub(super) fn sglang_serve_args(
    model_dir: &str,
    model_name: &str,
    context_length: Option<u32>,
) -> Vec<String> {
    let mut args = vec![
        "--model-path".into(),
        model_dir.into(),
        "--served-model-name".into(),
        sglang_served_model_name(model_name),
    ];
    if let Some(n) = context_length {
        args.push("--context-length".into());
        args.push(n.to_string());
    }
    args
}

/// [`sglang_serve_args`] plus `--enable-metrics` under `LLMMAN_METRICS=1`,
/// `tuned` (a tuning profile's flags), `LLMMAN_SGLANG_ARGS`, `--port` and
/// `--host` (see [`append_extra_args`]).
pub(super) fn sglang_serve_args_from_env(
    model_dir: &str,
    host: &str,
    port: u16,
    model_name: &str,
    context_length: Option<u32>,
    tuned: &[String],
) -> Vec<String> {
    let mut args = sglang_serve_args(model_dir, model_name, context_length);
    if super::metrics_forced_from_env() {
        args.push("--enable-metrics".into());
    }
    args.extend(tuned.iter().cloned());
    append_extra_args(&mut args, extra_args_from_env(SGLANG_ARGS_VAR), host, port);
    args
}

/// `sglang serve <args>` from the `sglang` console script on `PATH`, in
/// its own process group like vllm (it forks a scheduler and detokenizer).
pub(super) async fn spawn_sglang_server(
    model_dir: &Path,
    port: u16,
    model_name: &str,
    context_length: Option<u32>,
    tuned: &[String],
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let sglang = which_binary("sglang").map_err(|e| {
        anyhow!(
            "{e} (`uv pip install sglang` puts it there, or drop {SAFETENSORS_ENGINE_VAR}=sglang \
             to serve this model with vllm)"
        )
    })?;
    let mut args = vec!["serve".to_string()];
    args.extend(sglang_serve_args_from_env(
        model_dir.to_str().context("non-UTF-8 model path")?,
        "127.0.0.1",
        port,
        model_name,
        context_length,
        tuned,
    ));
    spawn_piped(grouped_command(&sglang, args), &sglang, "sglang")
}

/// argv after `ds4-server`, without `--port`/`--host` (see
/// [`ds4_server_args_from_env`]). ds4 resolves its `metal/*.metal` kernel
/// sources against the working directory, which `--chdir` sets.
/// `--vision` takes the encoder GGUF llama-server calls `--mmproj`.
/// `ctx` is [`vllm_max_model_len`]'s value; `None` leaves ds4's default.
pub(super) fn ds4_server_args(
    model: &str,
    vision: Option<&str>,
    chdir: &str,
    ctx: Option<u32>,
) -> Vec<String> {
    let mut args = vec!["-m".into(), model.into(), "--chdir".into(), chdir.into()];
    if let Some(vision) = vision {
        args.push("--vision".into());
        args.push(vision.into());
    }
    if let Some(n) = ctx {
        args.push("--ctx".into());
        args.push(n.to_string());
    }
    args
}

/// [`ds4_server_args`] plus `LLMMAN_DS4_ARGS`, `--port` and `--host
/// 127.0.0.1` (see [`append_extra_args`]).
pub(super) fn ds4_server_args_from_env(
    model: &str,
    vision: Option<&str>,
    chdir: &str,
    port: u16,
    ctx: Option<u32>,
) -> Vec<String> {
    let mut args = ds4_server_args(model, vision, chdir, ctx);
    append_extra_args(
        &mut args,
        extra_args_from_env(DS4_ARGS_VAR),
        "127.0.0.1",
        port,
    );
    args
}

/// Spawns the `ds4-server` on `PATH` with `--chdir` set to the directory
/// of the binary it resolves to, so a symlink into a ds4 checkout finds
/// its kernels. The model paths are made absolute, since ds4 opens them
/// after that `chdir`. A single process, so `kill_on_drop` alone stops it.
pub(super) async fn spawn_ds4_server(
    model: &Path,
    vision: Option<&Path>,
    port: u16,
    ctx: Option<u32>,
) -> anyhow::Result<(tokio::process::Child, OutputTail)> {
    let ds4 = which_binary("ds4-server").map_err(|e| {
        anyhow!(
            "{e} (build it from https://github.com/antirez/ds4 with `make` and put ds4-server \
             on PATH, or unset {GGUF_ENGINE_VAR} to serve this model with llama-server)"
        )
    })?;
    let resolved =
        std::fs::canonicalize(&ds4).with_context(|| format!("resolve {}", ds4.display()))?;
    let dir = resolved
        .parent()
        .with_context(|| format!("{} has no parent directory", resolved.display()))?;
    let absolute =
        |p: &Path| std::fs::canonicalize(p).with_context(|| format!("resolve {}", p.display()));
    let model = absolute(model)?;
    let vision = vision.map(absolute).transpose()?;
    let args = ds4_server_args_from_env(
        model.to_str().context("non-UTF-8 model path")?,
        vision
            .as_deref()
            .map(|p| p.to_str().context("non-UTF-8 mmproj path"))
            .transpose()?,
        dir.to_str().context("non-UTF-8 ds4-server path")?,
        port,
        ctx,
    );
    let mut cmd = tokio::process::Command::new(&resolved);
    cmd.args(args).kill_on_drop(true);
    spawn_piped(cmd, &resolved, "ds4-server")
}

/// Timeout for the short context and slot probes on a running backend.
pub(super) const BACKEND_PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// `GET path` on the loopback backend at `port`, as JSON.
pub(super) async fn backend_json(
    client: &Client,
    port: u16,
    path: &str,
    timeout: Duration,
) -> reqwest::Result<serde_json::Value> {
    client
        .get(Target::Local(port).url(path))
        .timeout(timeout)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
}

/// The context window a running ds4-server reports in `GET /v1/models`:
/// its `--ctx`, or its default.
pub(super) async fn ds4_context_length(client: &Client, port: u16) -> Option<u32> {
    let body = backend_json(client, port, "/v1/models", BACKEND_PROBE_TIMEOUT)
        .await
        .ok()?;
    ds4_models_context_length(&body)
}

/// `data[0].context_length` of a ds4 `/v1/models` body, if positive.
/// Every entry is an alias of the one loaded model, so they share it.
pub(super) fn ds4_models_context_length(body: &serde_json::Value) -> Option<u32> {
    let n = body.get("data")?.get(0)?.get("context_length")?.as_u64()?;
    u32::try_from(n).ok().filter(|n| *n > 0)
}

/// The parallel slot count a running llama-server reports in `GET /props`
/// (`total_slots`), if positive. Used when llmman did not pass `--parallel`
/// itself (`LLMMAN_NUM_PARALLEL` unset or dropped for lack of `--ctx-size`,
/// or the caller passed `--parallel` via `LLMMAN_LLAMA_ARGS` / `LLAMA_ARG_N_PARALLEL`).
pub(super) async fn llama_total_slots(client: &Client, port: u16) -> Option<u32> {
    let body = backend_json(client, port, "/props", BACKEND_PROBE_TIMEOUT)
        .await
        .ok()?;
    props_total_slots(&body)
}

/// `total_slots` of a llama-server `/props` body, if positive.
fn props_total_slots(body: &serde_json::Value) -> Option<u32> {
    let n = body.get("total_slots")?.as_u64()?;
    u32::try_from(n).ok().filter(|n| *n > 0)
}

/// Longest [`vllm_has_omni_plugin`] waits before assuming yes.
const OMNI_PLUGIN_PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Whether the Python behind the `vllm` console script can `import
/// vllm_omni` — a clear error up front instead of vLLM's "unrecognized
/// arguments: --omni" after importing torch. When the launcher is not a
/// `#!/path/to/python` script, or the probe fails or stalls, the answer
/// is yes and vLLM itself reports.
async fn vllm_has_omni_plugin(vllm: &Path) -> bool {
    let Some(python) = console_script_interpreter(vllm) else {
        return true;
    };
    let probe = tokio::process::Command::new(&python)
        .args(["-c", "import vllm_omni"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .status();
    match tokio::time::timeout(OMNI_PLUGIN_PROBE_TIMEOUT, probe).await {
        Ok(Ok(status)) => status.success(),
        Ok(Err(_)) | Err(_) => true,
    }
}

/// The interpreter of a `#!/path/to/python` script (not `#!/usr/bin/env`).
fn console_script_interpreter(script: &Path) -> Option<PathBuf> {
    let mut head = [0u8; 512];
    let n = std::fs::File::open(script)
        .and_then(|mut f| std::io::Read::read(&mut f, &mut head))
        .ok()?;
    let first = std::str::from_utf8(&head[..n]).ok()?.lines().next()?;
    let interp = first.strip_prefix("#!")?.split_whitespace().next()?;
    (!interp.ends_with("/env") && interp.contains("python")).then(|| PathBuf::from(interp))
}

/// Spawns `mlx_lm.server` (<https://github.com/ml-explore/mlx-lm>) —
/// Apple Silicon's own Metal-accelerated alternative to `vllm` for a
/// [`ModelPath::SafeTensors`] directory, picked instead of it by
/// [`use_mlx_for_safetensors`]. The binary is chosen the way `--runtime`
/// chooses `llama-server` (see [`mlx_source`]) and installed here on the
/// first use.
///
/// Deliberately does *not* pass `mlx_lm.server`'s own `--model` flag,
/// even though that's its documented way to preload one: confirmed
/// against its own `server.py` that doing so loads the model in a
/// background thread (`ResponseGenerator.__init__`'s
/// `Thread(target=self._generate)`) with no `try`/`except` anywhere
/// around that particular load — a bad model directory would silently
/// kill only that one thread, not this process, while its
/// `ThreadingHTTPServer` (started right alongside it, not after) keeps
/// right on reporting `/health` as ready regardless. `wait_for_ready`
/// would then report this backend ready, and every real request queued
/// behind that dead thread would hang forever instead of ever seeing an
/// error.
///
/// Loading instead happens on the *first real request* — every caller
/// sends this model's actual absolute directory path (not its
/// human-readable reference) as that request's own `"model"` field, via
/// [`backend_wire_model`](super::backend_wire_model) — which goes through `ModelProvider.load`'s
/// own `try`/`except` in the request-handling path instead, and so does
/// report a real error back to that request on a bad model directory.
pub(super) async fn spawn_mlx_server(
    state: &AppState,
    port: u16,
) -> anyhow::Result<tokio::process::Child> {
    let mlx =
        match mlx_source(state.0.runtime.requested()) {
            None => which_binary("mlx_lm.server").context("--runtime path")?,
            Some(fallback) => tokio::task::spawn_blocking(move || {
                crate::mlx_release::ensure_mlx_server(fallback)
            })
            .await
            .context("ensure mlx_lm.server task panicked")?
            .map_err(|e| {
                anyhow!("{e:#} (set {SAFETENSORS_ENGINE_VAR}=vllm to serve this model with vllm)")
            })?,
        };
    let mut cmd = tokio::process::Command::new(&mlx);
    cmd.args(["--port", &port.to_string(), "--host", "127.0.0.1"]);
    cmd.kill_on_drop(true);
    crate::childproc::spawn_backend(&mut cmd)
        .with_context(|| format!("spawn mlx_lm.server from {}", mlx.display()))
}

/// How `runtime` sources `mlx_lm.server`, mirroring `llama-server`:
/// `None` is `PATH` only (`path`); otherwise llmman's own install, with
/// or without a `PATH` fallback (`auto` and `bin`). Container runtimes
/// never reach mlx (Linux only) and get `bin`'s answer.
pub(super) fn mlx_source(runtime: super::runtime::Runtime) -> Option<crate::mlx_release::Fallback> {
    use super::runtime::Runtime;
    use crate::mlx_release::Fallback;
    match runtime {
        Runtime::Path => None,
        Runtime::Auto => Some(Fallback::Path),
        Runtime::Bin | Runtime::Docker | Runtime::Podman => Some(Fallback::None),
    }
}

pub(super) fn which_binary(name: &str) -> anyhow::Result<PathBuf> {
    crate::find_on_path(name).ok_or_else(|| anyhow::anyhow!("{name} not found on PATH"))
}

/// [`wait_for_ready`]'s default deadline — four times Ollama's own 5m
/// default, since vllm can take many minutes to load a large model: a
/// cold start of Qwen 3.8 27B (NVFP4) on a DGX Spark spends about ten
/// minutes in `torch.compile` and FlashInfer's JIT before it serves, which
/// the previous 10 minutes did not outlast. Overridable via
/// `LLMMAN_LOAD_TIMEOUT`.
const DEFAULT_LOAD_TIMEOUT: Duration = Duration::from_secs(1200);

/// `None` = wait forever, from an `LLMMAN_LOAD_TIMEOUT` of 0 or
/// negative (mirrors Ollama's `OLLAMA_LOAD_TIMEOUT`).
pub(super) fn load_timeout_from_env() -> Option<Duration> {
    match std::env::var("LLMMAN_LOAD_TIMEOUT") {
        Ok(v) => parse_load_timeout(&v).unwrap_or(Some(DEFAULT_LOAD_TIMEOUT)),
        Err(_) => Some(DEFAULT_LOAD_TIMEOUT),
    }
}

/// Load timeouts use keep-alive syntax, except zero also means "forever".
/// A negative number of seconds must still have a representable magnitude
/// here, so e.g. `-inf` does not silently disable the timeout.
pub(super) fn parse_load_timeout(value: &str) -> Option<Option<Duration>> {
    let trimmed = value.trim();
    if let Some(magnitude) = trimmed.strip_prefix('-') {
        if magnitude.starts_with(['+', '-']) || magnitude.starts_with(char::is_whitespace) {
            return None;
        }
        return parse_keep_alive_str(magnitude).map(|_| None);
    }
    Some(match parse_keep_alive_str(trimmed)? {
        Some(d) if d.is_zero() => None,
        other => other,
    })
}

/// The longest interval between readiness checks in [`wait_for_ready`].
pub(super) const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// The interval between readiness checks `waited` into a load: a 20th of it, so
/// a small model that loads in a second does not wait half of one more.
fn ready_poll_interval(waited: Duration) -> Duration {
    (waited / 20).clamp(Duration::from_millis(10), POLL_INTERVAL)
}

/// How long one readiness request in [`wait_for_ready`] may take. Longer
/// than [`POLL_INTERVAL`]: SGLang's `/health` runs a one-token generation,
/// which on CPU takes about as long as the interval — bounded by it, every
/// poll timed out and the load never became ready (seen in CI).
const HEALTH_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a dead child's output gets to reach its tail; a descendant that
/// holds the pipe open would keep the relay waiting.
const TAIL_DRAIN: Duration = Duration::from_secs(1);

/// The architecture a failed load's output says the engine does not know.
fn unknown_architecture(detail: &str) -> Option<String> {
    // llama.cpp; vLLM and SGLang, whose name is one of a Python list; and
    // Transformers, which both ask for the config.
    [
        ("unknown model architecture: '", "'"),
        ("Model architectures [", "] are not supported for now"),
        (
            "has model type `",
            "` but Transformers does not recognize this architecture",
        ),
    ]
    .iter()
    .find_map(|(before, after)| {
        let (_, rest) = detail.split_once(before)?;
        let (arch, _) = rest.split_once(after)?;
        Some(arch.replace('\'', ""))
    })
}

/// A load the engine refused because it does not know the architecture.
#[derive(Debug)]
pub(super) struct UnknownArchitecture(String);

impl std::fmt::Display for UnknownArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UnknownArchitecture {}

impl UnknownArchitecture {
    fn new(arch: &str, process: &ModelProcess, tail: Option<&OutputTail>) -> Self {
        let engine = process.engine();
        let (name, option) = match engine {
            Engine::Vllm | Engine::VllmOmni => ("vLLM", "--vllm-version"),
            Engine::Sglang => ("SGLang", "--sglang-version"),
            _ => {
                return Self(format!(
                    "the inference server did not recognise the model architecture '{arch}' \
                     and exited while loading"
                ));
            }
        };
        let version = tail.and_then(|t| t.vllm_version.get());
        let release = version.map_or(name.to_string(), |v| format!("{name} {v}"));
        Self(match process {
            ModelProcess::Container(_, _, container) => format!(
                "{release} (image {}) does not support the model's architecture '{arch}'; \
                 `llmman serve {option}` chooses a release that does",
                container.image().unwrap_or("unknown"),
            ),
            ModelProcess::Local(..) => format!(
                "the installed {release} does not support the model's architecture '{arch}'; \
                 install a release that does"
            ),
        })
    }
}

/// The projector named by llama.cpp's `unknown projector type: resampler` in
/// a failed load's output, where the lines are joined with ` | `.
fn unknown_projector(detail: &str) -> Option<&str> {
    let (_, rest) = detail.split_once("unknown projector type: ")?;
    rest.split_whitespace().next()
}

/// How many of the engine's last lines a load timeout quotes.
const TIMEOUT_TAIL_LINES: usize = 3;

/// A load that ran into `LLMMAN_LOAD_TIMEOUT`. Its own type because it quotes
/// the engine's output: a line there that reads like a failed allocation must
/// not get a load that was only slow retried (see [`failed_for_memory`]).
#[derive(Debug)]
struct LoadTimedOut(String);

impl std::fmt::Display for LoadTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoadTimedOut {}

impl LoadTimedOut {
    fn new(port: u16, limit: Duration, last_output: Option<&str>) -> Self {
        let secs = limit.as_secs();
        let limit = match limit.subsec_nanos() {
            0 if secs > 0 && secs.is_multiple_of(3600) => format!("{}h", secs / 3600),
            0 if secs > 0 && secs.is_multiple_of(60) => format!("{}m", secs / 60),
            _ => format!("{limit:?}"),
        };
        let mut message = format!(
            "inference server on port {port} did not become ready within {limit}. \
             Set LLMMAN_LOAD_TIMEOUT (for example 1h) on llmman serve to wait longer."
        );
        if let Some(output) = last_output {
            message.push_str(" Last output: ");
            message.push_str(output);
        }
        Self(message)
    }
}

/// A load whose engine got a SIGKILL: most likely the kernel's OOM killer,
/// after which the engine's output says nothing of memory.
#[derive(Debug)]
struct LoadKilled(String);

impl std::fmt::Display for LoadKilled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoadKilled {}

/// Whether a load failed because memory ran out, going by its error.
pub(super) fn failed_for_memory(e: &anyhow::Error) -> bool {
    e.is::<LoadKilled>()
        || (!e.is::<LoadTimedOut>() && super::config::looks_like_oom(&e.to_string()))
}

/// The last `max` lines of `tail` on one line, `None` when there are none.
fn last_output(tail: Option<&OutputTail>, max: usize) -> Option<String> {
    let tail = tail?;
    let lines = tail.lock().ok()?;
    let unfinished = tail.unfinished.lock().ok()?;
    // A progress bar starts each of its states with a carriage return, which
    // in a terminal would write over the start of our message.
    let shown = |line: &String| {
        let line = line.trim_end().rsplit('\r').next().unwrap_or_default();
        (!line.is_empty()).then(|| line.to_string())
    };
    let mut last: Vec<_> = unfinished
        .iter()
        .rev()
        .chain(lines.iter().rev())
        .filter_map(shown)
        .take(max)
        .collect();
    last.reverse();
    (!last.is_empty()).then(|| last.join(" | "))
}

/// Polls `process`'s readiness endpoint ([`Engine::ready_path`]) until
/// ready, bailing out early if `process` itself exits first (so a
/// crash-on-startup doesn't hang the caller for the whole deadline).
/// `stderr_tail`, when given (every piped child — see `ensure_model`),
/// includes the crash reason in the error.
pub(super) async fn wait_for_ready(
    client: &Client,
    port: u16,
    process: &mut ModelProcess,
    stderr_tail: Option<&OutputTail>,
) -> anyhow::Result<()> {
    let url = format!("http://127.0.0.1:{port}{}", process.engine().ready_path());
    // `None` = wait forever (LLMMAN_LOAD_TIMEOUT of 0 or negative, or a
    // value so large that adding it to `Instant::now()` would overflow
    // — `checked_add`, not `+`, so a huge-but-validly-parsed timeout
    // can't panic the request task).
    let load_timeout = load_timeout_from_env();
    let began = Instant::now();
    let deadline = load_timeout.and_then(|d| began.checked_add(d));
    loop {
        let remaining = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        if remaining.is_some_and(|r| r.is_zero()) {
            // Still running, so its output has no end to wait for.
            let output = last_output(stderr_tail, TIMEOUT_TAIL_LINES);
            return Err(LoadTimedOut::new(
                port,
                load_timeout.unwrap_or_default(),
                output.as_deref(),
            )
            .into());
        }
        if !process.is_alive() {
            if let Some(tail) = stderr_tail {
                tail.drained().await;
            }
            let detail = last_output(stderr_tail, TAIL_LINES);
            let exit = process.exit_status();
            // Not llmman's own: it stops a loading engine only after this returns.
            let killed = exit.as_ref().is_some_and(crate::exit_status::was_sigkilled);
            let status = exit.map(|s| crate::exit_status::describe(&s));
            // Logged too: a client of the daemon only sees the error.
            if let Some(status) = &status {
                eprintln!("[llmman] inference server on port {port} exited: {status}");
            }
            if let Some(arch) = detail.as_deref().and_then(unknown_architecture) {
                return Err(UnknownArchitecture::new(&arch, process, stderr_tail).into());
            }
            if let Some(projector) = detail.as_deref().and_then(unknown_projector) {
                return Err(anyhow!(
                    "the inference server did not recognise the model's image or audio projector \
                     '{projector}' and exited while loading; `llmman serve --llama-cpp-version` \
                     chooses another llama.cpp build"
                ));
            }
            let status = status.map(|s| format!(" ({s})")).unwrap_or_default();
            let detail = detail.map(|d| format!(": {d}")).unwrap_or_default();
            let message = format!(
                "inference server on port {port} exited before becoming ready{status}{detail}"
            );
            return Err(if killed {
                LoadKilled(message).into()
            } else {
                anyhow!(message)
            });
        }
        // Bound the request by HEALTH_TIMEOUT, not the full remaining
        // deadline — otherwise a probe that connects but then stalls
        // could occupy up to the whole deadline (or forever, if unset)
        // without rechecking process liveness or the deadline.
        let bound = remaining.map_or(HEALTH_TIMEOUT, |r| r.min(HEALTH_TIMEOUT));
        let attempt_start = Instant::now();
        if let Ok(resp) = client.get(&url).timeout(bound).send().await {
            // llama-server/vllm: 200 once loaded. ds4-server only
            // listens once loaded. mlx_lm.server: 200 as
            // soon as its listener is up, not once a model is loaded
            // (see spawn_mlx_server) — an accepted, documented gap for
            // that one engine only.
            if resp.status().is_success() {
                return Ok(());
            }
        }
        // Only the unused remainder of one interval — not another
        // full one on top of whatever the attempt above already took —
        // so a consistently-stalling probe still gets rechecked every
        // interval, not every 2x that. Still never past the
        // overall deadline either.
        let interval = ready_poll_interval(attempt_start.duration_since(began));
        let sleep_for = interval.saturating_sub(attempt_start.elapsed());
        let remaining = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        sleep(remaining.map_or(sleep_for, |r| sleep_for.min(r))).await;
    }
}

/// The smallest context a llama-server left to choose may cut the model's to;
/// below it, layers move to the CPU. Its own 4096 is too few for an agent. In
/// the environment, as one from before `--fit` exits on the flag. `None` on a
/// Mac, where the CPU has no memory but the GPU's, and with the user's own.
pub(crate) fn llama_fit_floor() -> Option<(&'static str, String)> {
    const VAR: &str = "LLAMA_ARG_FIT_CTX";
    let ours = !cfg!(target_os = "macos") && std::env::var_os(VAR).is_none();
    ours.then(|| (VAR, super::config::MIN_CTX_SIZE_FOR_RETRY.to_string()))
}

/// GPU device-selection vars Ollama documents. A local `llama-server`
/// child inherits these for free; forwarded explicitly here so
/// `crate::container::spawn`'s `docker run`/`podman run` (which does
/// *not* inherit the host env) can reuse the same list.
pub const GPU_VISIBLE_DEVICE_VARS: &[&str] = &[
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GGML_VK_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "HSA_OVERRIDE_GFX_VERSION",
];

/// llama.cpp's own env-configurable arguments (`common/arg.cpp`'s
/// `set_env`), forwarded the same way as [`GPU_VISIBLE_DEVICE_VARS`] —
/// llama-server reads these itself, llmman just makes sure they reach it.
pub const LLAMA_CPP_ENV_PASSTHROUGH_VARS: &[&str] = &[
    "LLAMA_ARG_FIT",
    "LLAMA_ARG_FIT_TARGET",
    "LLAMA_ARG_FIT_CTX",
    "LLAMA_ARG_THREADS",
    "LLAMA_ARG_N_GPU_LAYERS",
    "LLAMA_ARG_SPEC_DRAFT_N_MAX",
];

/// If `model_ref` would be served by `Engine::Mlx` were it loaded right
/// now, returns its canonical name (see `ensure_model`'s own doc
/// comment on why that can differ from the caller's own input) —
/// *without* spawning any backend process or loading any weights.
/// Checks the already-running case first (a cheap map lookup); if it
/// isn't running, resolves it to a `ModelPath` — extracting/locating
/// its files on disk if it's already in the local store, but never
/// spawning a process — and applies the exact same
/// `ModelPath::SafeTensors` + `use_mlx_for_safetensors()` rule
/// `ensure_model` itself uses to pick an engine.
///
/// Returns `None` — "don't reject early", not "definitely not mlx" —
/// for a model that isn't in the local store at all yet (nothing to
/// resolve without also pulling it first, which this deliberately
/// never does) or that fails to resolve for any other reason:
/// `ensure_model` is still the right place to actually pull, load, and
/// (if it turns out to be `Engine::Mlx` after all) reject that one
/// first real request — this is only a cheap pre-check for the
/// overwhelmingly common repeat-request case, not a full substitute
/// for it.
///
/// Used only by `proxy_openai_passthrough`'s own `/v1/embeddings`
/// guard, so an already-pulled (or already-loaded) MLX-served model
/// doesn't pay for a full `mlx_lm.server` spawn and weights load on
/// every single embeddings request that could never succeed there
/// anyway — only ever the very first one, against a model that isn't
/// locally resolvable at all yet.
pub(super) async fn would_use_mlx(state: &AppState, model_ref: &str) -> Option<String> {
    let mounted = state.0.mounted.find(model_ref);
    // An invalid reference is never locally resolvable, so treat it like any
    // other unresolvable case: return None and let ensure_model reject it.
    let model_ref = match mounted {
        Some(m) => m.name.clone(),
        None => {
            let resolved = crate::shortnames::resolve(model_ref).ok()?;
            canonical_ref(&state.0.store_path, &crate::storage::default_tag(&resolved))
        }
    };

    {
        let mgr = state.0.manager.lock().await;
        if let Some(running) = mgr.running.get(&model_ref) {
            return matches!(running.process, ModelProcess::Local(Engine::Mlx, _, _))
                .then(|| model_ref.clone());
        }
    }

    if !use_mlx_for_safetensors() {
        return None;
    }
    let store_path = state.0.store_path.clone();
    let cache_path = state.0.cache_path.clone();
    let lookup_ref = model_ref.clone();
    let dir = mounted.map(|m| m.dir.clone());
    let is_safetensors = tokio::task::spawn_blocking(move || {
        match dir {
            Some(dir) => crate::modelpack::resolve_model_dir(&dir),
            None => resolve_model(&store_path, &cache_path, &lookup_ref),
        }
        .map(|p| matches!(&p, ModelPath::SafeTensors(dir) if use_mlx_for_safetensors_dir(dir)))
        .unwrap_or(false)
    })
    .await
    .unwrap_or(false);
    is_safetensors.then_some(model_ref)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::PoisonError;

    #[test]
    fn a_load_log_says_what_memory_the_model_takes() {
        const MIB: u64 = 1 << 20;
        let read = |log: &str| {
            let mut report = MemoryReport::default();
            for line in log.lines().filter(|line| MemoryReport::reads(line)) {
                report.read(line);
            }
            report.total()
        };
        let llama = "\
load_tensors: offloaded 25/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   137.00 MiB
load_tensors:        CUDA0 model buffer size =   500.00 MiB
load_tensors: RPC0[10.0.0.2:50052] model buffer size =   900.00 MiB
load_tensors:          CPU layer input buffer size =     2.00 MiB (3 layers)
llama_context:  CUDA_Host  output buffer size =     1.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs)
0.03.873.706 I sched_reserve:      CUDA0 compute buffer size =   200.00 MiB
sched_reserve:  CUDA_Host compute buffer size =     8.00 MiB
sched_reserve:      CUDA0 compute buffer size =   300.00 MiB";
        assert_eq!(
            read(llama),
            Some(ModelMemory {
                gpu: 848 * MIB,
                cpu: 148 * MIB
            })
        );
        // A draft model has scratch buffers of its own.
        let draft = "\
load_tensors:        CUDA0 model buffer size =    50.00 MiB
llama_context:  CUDA_Host  output buffer size =     1.00 MiB
sched_reserve:      CUDA0 compute buffer size =    20.00 MiB
sched_reserve:  CUDA_Host compute buffer size =     8.00 MiB
sched_reserve:      CUDA0 compute buffer size =    20.00 MiB";
        assert_eq!(
            read(&format!("{llama}\n{draft}")),
            Some(ModelMemory {
                gpu: 918 * MIB,
                cpu: 157 * MIB
            })
        );
        let log = "\
0.01.543.455 I srv    load_model: loading model '/models/model.gguf'
0.06.239.267 I load_tensors:        CUDA0 model buffer size =   500.00 MiB
0.07.707.804 I load_hparams: model size:         195.00 MiB
0.07.807.804 I load_hparams: model size:         195.00 MiB
0.08.152.296 I mtmd_backends: using CUDA0 backend
0.08.189.530 I mtmd_context:      CUDA0 compute buffer size =   100.00 MiB";
        assert_eq!(
            read(log),
            Some(ModelMemory {
                gpu: 795 * MIB,
                cpu: 0
            })
        );
        assert_eq!(
            read(&log.replace("using CUDA0", "using CPU")),
            Some(ModelMemory {
                gpu: 600 * MIB,
                cpu: 195 * MIB
            })
        );
        assert_eq!(
            read(&log.replace("using CUDA0", "using RPC0")),
            Some(ModelMemory {
                gpu: 600 * MIB,
                cpu: 0
            })
        );
        // Loaded again after a sleep.
        assert_eq!(read(&format!("{log}\n{log}")), read(log));
        let vllm = "\
(EngineCore pid=272) INFO [model_runner.py:428] Model loading took 0.75 GiB memory and 1.27 seconds
(EngineCore pid=272) INFO [gpu_worker.py:772] Available KV cache memory: 2.0 GiB";
        assert_eq!(
            read(vllm),
            Some(ModelMemory {
                gpu: 2816 * MIB,
                cpu: 0
            })
        );
        let vllm_cpu = "\
(EngineCore pid=7) INFO [core.py:123] Initializing a V1 LLM engine (v0.30.0) with config: model='/models', kv_cache_dtype=auto, device_config=cpu, seed=0
(EngineCore pid=7) INFO [model_runner.py:428] Model loading took 0.75 GiB memory and 1.27 seconds";
        assert_eq!(
            read(vllm_cpu),
            Some(ModelMemory {
                gpu: 0,
                cpu: 768 * MIB
            })
        );
        assert_eq!(
            read("load_tensors:          AMX model buffer size =   500.00 MiB"),
            Some(ModelMemory {
                gpu: 0,
                cpu: 500 * MIB
            })
        );
        assert_eq!(read("server is listening\nx buffer size = lots"), None);
    }

    #[test]
    fn a_port_just_handed_out_is_refused_until_it_ages_out() {
        let mut recent = VecDeque::new();
        assert!(claim_port(&mut recent, 4000));
        assert!(!claim_port(&mut recent, 4000));
        for port in 5000..5000 + RECENT_PORTS as u16 {
            assert!(claim_port(&mut recent, port));
        }
        assert!(claim_port(&mut recent, 4000));
    }

    /// Held by every test that sets or reads an `LLMMAN_*_ARGS` variable,
    /// since the environment is process-wide.
    static EXTRA_ARGS_ENV_LOCK: StdMutex<()> = StdMutex::new(());

    /// Sets `var` for its lifetime, restoring the previous value on drop.
    struct EnvVar {
        var: String,
        previous: Option<String>,
    }

    impl EnvVar {
        fn set(var: &str, value: &str) -> Self {
            let previous = std::env::var(var).ok();
            std::env::set_var(var, value);
            let var = var.to_string();
            Self { var, previous }
        }

        fn unset(var: &str) -> Self {
            let previous = std::env::var(var).ok();
            std::env::remove_var(var);
            let var = var.to_string();
            Self { var, previous }
        }
    }

    impl Drop for EnvVar {
        fn drop(&mut self) {
            match &self.previous {
                Some(value) => std::env::set_var(&self.var, value),
                None => std::env::remove_var(&self.var),
            }
        }
    }

    #[tokio::test]
    async fn wait_for_ready_reports_the_exit_status_of_a_child_that_died() {
        let (shell, flag) = if cfg!(windows) {
            ("cmd", "/C")
        } else {
            ("sh", "-c")
        };
        let child = tokio::process::Command::new(shell)
            .args([flag, "exit 3"])
            .spawn()
            .unwrap();
        let mut process = ModelProcess::Local(Engine::LlamaServer, child, None);
        let err = wait_for_ready(&Client::new(), 1, &mut process, None)
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "inference server on port 1 exited before becoming ready (exit code 3)"
        );
    }

    #[test]
    fn a_load_timeout_names_the_setting_and_the_last_output() {
        let message =
            |secs, output| LoadTimedOut::new(40123, Duration::from_secs(secs), output).to_string();
        assert_eq!(
            message(1200, Some("Loading safetensors checkpoint shards: 60%")),
            "inference server on port 40123 did not become ready within 20m. \
             Set LLMMAN_LOAD_TIMEOUT (for example 1h) on llmman serve to wait longer. \
             Last output: Loading safetensors checkpoint shards: 60%"
        );
        assert_eq!(
            message(90, None),
            "inference server on port 40123 did not become ready within 90s. \
             Set LLMMAN_LOAD_TIMEOUT (for example 1h) on llmman serve to wait longer."
        );
        assert!(message(7200, None).contains("within 2h."));
    }

    #[test]
    fn only_the_last_lines_are_quoted() {
        let tail = OutputTail::default();
        assert_eq!(last_output(None, 3), None);
        assert_eq!(last_output(Some(&tail), 3), None);
        for line in ["a", "b", "c", "d"] {
            tail.lock().unwrap().push_back(line.into());
        }
        assert_eq!(last_output(Some(&tail), 3).as_deref(), Some("b | c | d"));
        assert_eq!(
            last_output(Some(&tail), TAIL_LINES).as_deref(),
            Some("a | b | c | d")
        );
    }

    #[tokio::test]
    async fn a_progress_bar_is_quoted_as_it_stands() {
        use tokio::io::AsyncWriteExt as _;
        let tail = OutputTail::default();
        let [mut stdout, mut stderr] = [false, true].map(|to_stderr| {
            let (pipe, output) = tokio::io::duplex(256);
            spawn_tail_relay(output, tail.clone(), to_stderr, None);
            pipe
        });
        for (to_stderr, written, quoted) in [
            // vLLM ends each state, SGLang only the last one.
            (true, "\rvLLM:  50%\n", "vLLM:  50%"),
            (true, "\rvLLM: 100%\n\n", "vLLM:  50% | vLLM: 100%"),
            (
                true,
                "\rSGLang:   0%",
                "vLLM:  50% | vLLM: 100% | SGLang:   0%",
            ),
            (false, "a", "vLLM: 100% | a | SGLang:   0%"),
            (true, "\rSGLang:  60%", "vLLM: 100% | a | SGLang:  60%"),
            (false, "b\n", "vLLM: 100% | ab | SGLang:  60%"),
            (true, "\rSGLang: 100%\n", "vLLM: 100% | ab | SGLang: 100%"),
        ] {
            let pipe = if to_stderr { &mut stderr } else { &mut stdout };
            pipe.write_all(written.as_bytes()).await.unwrap();
            let shown = async {
                while last_output(Some(&tail), 3).as_deref() != Some(quoted) {
                    sleep(Duration::from_millis(1)).await;
                }
            };
            let shown = tokio::time::timeout(Duration::from_secs(10), shown).await;
            assert!(shown.is_ok(), "{:?}", last_output(Some(&tail), 3));
        }
    }

    #[test]
    fn a_slow_load_is_not_taken_for_one_out_of_memory() {
        let line = "failed to allocate CUDA0 buffer";
        assert!(failed_for_memory(&anyhow!(line)));
        let slow = LoadTimedOut::new(1, Duration::from_secs(1200), Some(line));
        assert!(!failed_for_memory(&slow.into()));
    }

    /// Its output says nothing of memory, and the message no more than it did.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_engine_killed_while_it_loads_counts_as_out_of_memory() {
        for (script, for_memory) in [
            ("kill -9 $$", true),
            // As a container client passes it on.
            ("exit 137", true),
            ("kill -11 $$", false),
            ("exit 1", false),
        ] {
            let mut child = tokio::process::Command::new("sh")
                .args(["-c", script])
                .spawn()
                .unwrap();
            child.wait().await.unwrap();
            let mut process = ModelProcess::Local(Engine::LlamaServer, child, None);
            let err = wait_for_ready(&Client::new(), 1, &mut process, None)
                .await
                .unwrap_err();
            assert_eq!(failed_for_memory(&err), for_memory, "{script}: {err}");
        }
    }

    #[test]
    fn an_architecture_llama_cpp_does_not_know_is_named() {
        let log = "0.00.522.126 E llama_model_load: error loading model: unknown model \
                   architecture: 'asr' | 0.00.522.140 E llama_model_load_from_file_impl: failed";
        assert_eq!(unknown_architecture(log).as_deref(), Some("asr"));
        assert_eq!(
            unknown_architecture("error loading model: missing tensor"),
            None
        );
        assert_eq!(
            unknown_architecture("unknown model architecture: 'unterminated"),
            None
        );
    }

    #[tokio::test]
    async fn an_architecture_vllm_does_not_know_is_named_with_the_version_and_the_next_step() {
        for (line, arch) in [
            (
                "  Value error, Model architectures ['NemotronForDecision'] are not supported for \
                 now. Supported architectures: dict_keys(['AfmoeForCausalLM'])",
                "NemotronForDecision",
            ),
            (
                "  Value error, The checkpoint you are trying to load has model type `mystery` \
                 but Transformers does not recognize this architecture. This could be",
                "mystery",
            ),
        ] {
            let tail = OutputTail::default();
            tail.push(
                "(APIServer pid=1) INFO [startup.py:38]  ▄▄ ▄█ █  \x1b[1m█ ▀▄▀ █\x1b[0m  version \x1b[1m0.33.0\x1b[0m"
                    .into(),
            );
            for _ in 0..TAIL_LINES {
                tail.push("  File \"entry.py\", line 82".into());
            }
            tail.push(line.into());
            let mut process = exited_process().await;
            if let ModelProcess::Local(engine, ..) = &mut process {
                *engine = Engine::Vllm;
            }
            let err = wait_for_ready(&Client::new(), 1, &mut process, Some(&tail))
                .await
                .unwrap_err();
            assert!(err.is::<UnknownArchitecture>());
            assert_eq!(
                err.to_string(),
                format!(
                    "the installed vLLM 0.33.0 does not support the model's architecture \
                     '{arch}'; install a release that does"
                )
            );
        }
    }

    #[tokio::test]
    async fn a_load_that_dies_on_an_unknown_projector_names_it_and_the_option() {
        let tail = OutputTail::default();
        for line in [
            "load_model: unknown projector type: muse-glimmer-1.5",
            "",
            "srv load_model: failed to load multimodal model",
        ] {
            tail.lock().unwrap().push_back(line.into());
        }
        let mut process = exited_process().await;
        let err = wait_for_ready(&Client::new(), 1, &mut process, Some(&tail))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("projector 'muse-glimmer-1.5'"), "{err}");
        assert!(err.contains("--llama-cpp-version"), "{err}");
        assert!(
            !err.contains("srv load_model"),
            "raw log text leaked: {err}"
        );
        assert!(!super::super::config::looks_like_oom(&err));
    }

    async fn exited_process() -> ModelProcess {
        let (shell, flag) = if cfg!(windows) {
            ("cmd", "/C")
        } else {
            ("sh", "-c")
        };
        let mut child = tokio::process::Command::new(shell)
            .args([flag, "exit 1"])
            .spawn()
            .unwrap();
        child.wait().await.unwrap();
        ModelProcess::Local(Engine::LlamaServer, child, None)
    }

    #[tokio::test]
    async fn a_load_that_dies_on_an_unknown_architecture_names_it_and_claims_no_cause() {
        let tail = OutputTail::default();
        tail.lock().unwrap().push_back(
            "llama_model_load: error loading model: unknown model architecture: 'asr'".into(),
        );
        let mut process = exited_process().await;
        let err = wait_for_ready(&Client::new(), 1, &mut process, Some(&tail))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("architecture 'asr'"), "{err}");
        assert!(!err.contains("newer"), "a cause was claimed: {err}");
        assert!(!err.contains("update"), "update advice was given: {err}");
        assert!(
            !err.contains("llama_model_load"),
            "raw log text leaked: {err}"
        );
        // not mistaken for a memory failure, which is retried
        assert!(!super::super::config::looks_like_oom(&err));
    }

    #[test]
    fn a_short_load_is_polled_more_often_than_a_long_one() {
        let ms = Duration::from_millis;
        assert_eq!(ready_poll_interval(ms(0)), ms(10));
        assert_eq!(ready_poll_interval(ms(1_000)), ms(50));
        assert_eq!(ready_poll_interval(ms(600_000)), POLL_INTERVAL);
    }

    #[tokio::test(start_paused = true)]
    async fn output_that_lands_just_after_the_exit_is_still_reported() {
        use tokio::io::AsyncWriteExt as _;
        let mut process = exited_process().await;
        let tail = OutputTail::default();
        let (mut pipe, output) = tokio::io::duplex(256);
        spawn_tail_relay(output, tail.clone(), true, None);
        tokio::spawn(async move {
            sleep(TAIL_DRAIN / 2).await;
            pipe.write_all(
                b"llama_model_load: error loading model: unknown model architecture: 'asr'\n",
            )
            .await
            .unwrap();
        });
        let err = wait_for_ready(&Client::new(), 1, &mut process, Some(&tail))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("architecture 'asr'"), "{err}");
    }

    #[tokio::test]
    async fn a_raised_log_level_is_read_for_memory_and_kept_out_of_the_tail() {
        let log = include_str!("../../testdata/llama-server-level-4.log");
        // The load fails with its buffers sized; more is logged after that.
        let (sized, _) = log.split_at(log.find("0.07.325.225 ").unwrap());
        let error = "0.07.325.226 E llama_model_load: error loading model: out of memory";
        let freed = "0.07.325.227 I ~llama_context: freed\n".repeat(2 * TAIL_LINES);
        // Metadata cut in the middle of a character.
        let cut = b"0.04.342.400 I llama_model_loader: - kv 9: a.b str = \xe4\xbd...\r\n";
        let output = [
            cut,
            sized.as_bytes(),
            error.as_bytes(),
            b"\n",
            freed.as_bytes(),
        ]
        .concat();

        let mut process = exited_process().await;
        let tail = OutputTail::default();
        let filter = Some(llama_log::Filter::default());
        spawn_tail_relay(std::io::Cursor::new(output), tail.clone(), true, filter);
        let err = wait_for_ready(&Client::new(), 1, &mut process, Some(&tail))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("initializing ..."), "{err}");
        assert!(err.contains(error), "{err}");
        assert!(!err.contains("freed"), "{err}");
        assert!(!err.contains("buffer size"), "{err}");

        let mib = |n: f64| (n * 1048576.0) as u64;
        assert_eq!(
            tail.memory(),
            Some(ModelMemory {
                gpu: mib(497.40) + mib(48.0) + mib(77.06) + mib(48.36),
                cpu: mib(198.93) + mib(3.79) + mib(12.09),
            })
        );
    }

    #[test]
    fn a_local_llama_server_logs_its_memory_unless_the_user_set_the_log() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (var, level) = llama_log::RAISED_LEVEL;
        let _inherited: Vec<_> = std::env::vars_os()
            .filter_map(|(name, _)| name.into_string().ok())
            .filter(|name| llama_log::is_log_var(name))
            .map(|name| EnvVar::unset(&name))
            .collect();
        let set = |extra: &[&str]| {
            let extra: Vec<_> = extra.iter().map(|a| a.to_string()).collect();
            let mut cmd = tokio::process::Command::new("llama-server");
            let raised = raise_log_level(&mut cmd, &extra);
            let env = cmd.as_std().get_envs().next().map(|(k, v)| {
                let text = |s: &std::ffi::OsStr| s.to_string_lossy().into_owned();
                (text(k), v.map(text))
            });
            assert_eq!(raised, env.is_some());
            env
        };
        let ours = Some((var.to_string(), Some(level.to_string())));
        assert_eq!(set(&[]), ours);
        assert_eq!(set(&["--n-gpu-layers", "10"]), ours);
        assert_eq!(set(&["--log-verbosity", "3"]), None);
        let _user = EnvVar::set(var, "2");
        assert_eq!(set(&[]), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_relay_whose_pipe_stays_open_is_waited_for_only_so_long() {
        let tail = OutputTail::default();
        let (_pipe, output) = tokio::io::duplex(256);
        spawn_tail_relay(output, tail.clone(), true, None);
        let start = Instant::now();
        tail.drained().await;
        assert_eq!(start.elapsed(), TAIL_DRAIN);
    }

    #[test]
    fn parse_load_timeout_accepts_the_same_duration_syntax_as_keep_alive() {
        assert_eq!(
            parse_load_timeout("300"),
            Some(Some(Duration::from_secs(300)))
        );
        assert_eq!(
            parse_load_timeout("10m"),
            Some(Some(Duration::from_secs(600)))
        );
        assert_eq!(parse_load_timeout("garbage"), None);
    }

    #[test]
    fn the_default_load_timeout_is_twenty_minutes() {
        assert_eq!(DEFAULT_LOAD_TIMEOUT, Duration::from_secs(20 * 60));
    }

    #[test]
    fn parse_load_timeout_treats_zero_or_negative_as_infinite() {
        // Unlike keep_alive (where 0 means "unload immediately"),
        // OLLAMA_LOAD_TIMEOUT documents 0 as meaning "wait forever", same
        // as any negative value.
        assert_eq!(parse_load_timeout("0"), Some(None));
        assert_eq!(parse_load_timeout("-0"), Some(None));
        assert_eq!(parse_load_timeout("-1"), Some(None));
        assert_eq!(parse_load_timeout("-10m"), Some(None));
    }

    #[test]
    fn parse_load_timeout_rejects_a_dash_prefixed_non_duration_instead_of_disabling_forever() {
        // A bare "starts with '-'" isn't enough — the magnitude must
        // actually parse as a duration, or this must fall through to
        // the default (via load_timeout_from_env's own unwrap_or), not
        // silently disable the timeout forever.
        assert_eq!(parse_load_timeout("-garbage"), None);
        assert_eq!(parse_load_timeout("-"), None);
        assert_eq!(parse_load_timeout("--1"), None);
        assert_eq!(parse_load_timeout("--bad"), None);
        assert_eq!(parse_load_timeout("-+1"), None);
        assert_eq!(parse_load_timeout("- 5m"), None);
        assert_eq!(parse_load_timeout("-inf"), None);
    }

    #[test]
    fn vllm_max_model_len_uses_only_explicit_ctx_size() {
        assert_eq!(vllm_max_model_len(Some(4096), true), Some(4096));
        assert_eq!(vllm_max_model_len(Some(0), true), None);
        assert_eq!(vllm_max_model_len(Some(65536), false), None);
        assert_eq!(vllm_max_model_len(None, true), None);
        assert_eq!(vllm_max_model_len(None, false), None);
    }

    #[test]
    fn vllm_serve_args_handles_max_model_len() {
        for (max_model_len, expected) in [
            (Some(256), Some("256")),
            (Some(1024), Some("1024")),
            (Some(4096), Some("4096")),
            (None, None),
        ] {
            let args = vllm_serve_args("/models/qwen", "qwen3.5:0.8b", max_model_len);
            let pos = args.iter().position(|arg| arg == "--max-model-len");

            match expected {
                Some(value) => {
                    let i = pos.expect("--max-model-len should be present");
                    assert_eq!(args.get(i + 1).map(String::as_str), Some(value));
                }
                None => assert!(pos.is_none()),
            }
        }
    }

    #[test]
    fn vllm_gets_the_parsers_a_family_needs_before_the_users_args() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let family_of = |config: &str| {
            std::fs::write(dir.path().join("config.json"), config).unwrap();
            vllm_family_args(dir.path())
        };
        let qwen = family_of(r#"{"model_type": "qwen3_5"}"#);
        assert_eq!(
            qwen,
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_coder",
                "--reasoning-parser",
                "qwen3"
            ]
        );
        assert_eq!(family_of(r#"{"model_type": "qwen3_5_moe"}"#), qwen);
        for (config, parser) in [
            (r#"{"model_type": "muse_glimmer"}"#, "muse_glimmer"),
            (
                r#"{"model_type": "muse_glimmer", "vision_config": {"use_ij_pos_encoding": true}}"#,
                "muse",
            ),
        ] {
            assert_eq!(
                family_of(config),
                [
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    parser,
                    "--reasoning-parser",
                    parser
                ]
            );
        }
        assert_eq!(
            family_of(r#"{"model_type": "ministral3", "is_causal": false}"#),
            ["--no-enable-chunked-prefill"]
        );
        // Other families, and a model with no readable config, are left alone.
        assert!(family_of(r#"{"model_type": "llama", "is_causal": true}"#).is_empty());
        assert!(family_of(r#"{"model_type": "llama"}"#).is_empty());
        assert!(family_of("not json").is_empty());
        std::fs::remove_file(dir.path().join("config.json")).unwrap();
        assert!(vllm_family_args(dir.path()).is_empty());

        // After the model and before whatever LLMMAN_VLLM_ARGS holds, which
        // vllm lets win by keeping each flag's last value.
        let args = vllm_serve_args_from_env("/m", "0.0.0.0", 8000, "m", None, &qwen);
        assert_eq!(&args[4..9], qwen.as_slice());
        assert_eq!(
            &args[args.len() - 4..],
            ["--port", "8000", "--host", "0.0.0.0"]
        );
    }

    fn strs(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    fn argv(dir: &Path, host: &str, max_model_len: Option<u32>) -> Vec<String> {
        vllm_serve_args_from_env(
            "/models",
            host,
            8000,
            "example-model",
            max_model_len,
            &vllm_family_args(dir),
        )
    }

    #[test]
    fn a_pack_in_the_mistral_native_layout_gets_the_whole_argument_list() {
        use crate::modelpack::mistral::testing::Imported;
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _vars = EnvVar::set(VLLM_ARGS_VAR, "");
        let pack = Imported::new(&crate::modelpack::mistral::testing::files());
        let dir = pack.dir();
        let speculative = r#"{"method":"mtp","num_speculative_tokens":3}"#;
        assert_eq!(
            argv(&dir, "0.0.0.0", None),
            [
                strs(&["serve", "/models", "--served-model-name", "example-model"]),
                strs(&[
                    "--tokenizer-mode",
                    "mistral",
                    "--config-format",
                    "mistral",
                    "--load-format",
                    "mistral",
                    "--speculative-config",
                    speculative,
                    "--port",
                    "8000",
                    "--host",
                    "0.0.0.0",
                ]),
            ]
            .concat()
        );
        let with_context = argv(&dir, "0.0.0.0", Some(65536));
        assert_eq!(
            &with_context[4..6],
            ["--max-model-len", "65536"],
            "{with_context:?}"
        );
        let local = argv(&dir, "127.0.0.1", None);
        let container = argv(&dir, "0.0.0.0", None);
        assert_eq!(local[..local.len() - 1], container[..container.len() - 1]);
        // Whatever the user passes comes last and so wins.
        let _user = EnvVar::set(
            VLLM_ARGS_VAR,
            "--speculative-config '{\"method\":\"ngram\"}'",
        );
        let args = argv(&dir, "0.0.0.0", None);
        let first = args
            .iter()
            .position(|a| a == "--speculative-config")
            .unwrap();
        let last = args
            .iter()
            .rposition(|a| a == "--speculative-config")
            .unwrap();
        assert!(
            first < last && args[last + 1] == r#"{"method":"ngram"}"#,
            "{args:?}"
        );
    }

    #[test]
    fn only_the_speculative_depth_is_derived_from_the_files_of_the_mistral_native_layout() {
        use crate::modelpack::mistral::testing::{self, Imported};
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let format = strs(&MISTRAL_FORMAT_ARGS);
        let family_of = |params: &str, tokenizer: Option<&str>| {
            let mut files: Vec<(&str, Vec<u8>)> = testing::files()
                .into_iter()
                .filter(|(n, _)| *n != "params.json" && *n != "tekken.json")
                .collect();
            files.push(("params.json", params.as_bytes().to_vec()));
            if let Some(tokenizer) = tokenizer {
                files.push(("tekken.json", tokenizer.as_bytes().to_vec()));
            }
            vllm_family_args(&Imported::new(&files).dir())
        };
        // no tokenizer file, no MTP head: the format arguments alone
        assert_eq!(family_of("{}", None), format);
        // No parsers even when the tokenizer defines their tokens (see
        // `mistral_native_args`).
        let tokens = r#"{"special_tokens": [{"token_str": "[TOOL_CALLS]"},
            {"token_str": "[THINK]"}, {"token_str": "[/THINK]"}]}"#;
        assert_eq!(family_of("{}", Some(tokens)), format);
        let mut mtp = format.clone();
        mtp.extend(strs(&[
            "--speculative-config",
            r#"{"method":"mtp","num_speculative_tokens":5}"#,
        ]));
        assert_eq!(family_of(r#"{"mtp": {"depth": 5}}"#, None), mtp);
        assert_eq!(family_of(r#"{"mtp": {"n_layers": 1}}"#, None), format);
    }

    #[test]
    fn an_ordinary_safetensors_model_keeps_its_argument_list_byte_for_byte() {
        use crate::modelpack::mistral::testing;
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _vars = EnvVar::set(VLLM_ARGS_VAR, "");
        let plain = |max_len: Option<&str>| {
            let mut args = strs(&["serve", "/models", "--served-model-name", "example-model"]);
            if let Some(n) = max_len {
                args.extend(strs(&["--max-model-len", n]));
            }
            args.extend(strs(&["--port", "8000", "--host", "0.0.0.0"]));
            args
        };
        let llama = testing::dir(&[
            ("config.json", br#"{"model_type": "llama"}"#.to_vec()),
            ("model.safetensors", b"w".to_vec()),
        ]);
        assert_eq!(argv(llama.path(), "0.0.0.0", None), plain(None));
        assert_eq!(
            argv(llama.path(), "0.0.0.0", Some(4096)),
            plain(Some("4096"))
        );
        // no config.json at all, no consolidated weights: nothing added
        let bare = testing::dir(&[("model.safetensors", b"w".to_vec())]);
        assert_eq!(argv(bare.path(), "0.0.0.0", None), plain(None));
        // a model that ships both layouts' files is the transformers one
        let both = {
            let mut files = testing::files();
            files.push(("config.json", br#"{"model_type": "llama"}"#.to_vec()));
            testing::dir(&files)
        };
        assert_eq!(argv(both.path(), "0.0.0.0", None), plain(None));
        let both_qwen = {
            let mut files = testing::files();
            files.push(("config.json", br#"{"model_type": "qwen3_5"}"#.to_vec()));
            testing::dir(&files)
        };
        let mut qwen = plain(None);
        let at = qwen.len() - 4;
        qwen.splice(
            at..at,
            strs(&[
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_coder",
                "--reasoning-parser",
                "qwen3",
            ]),
        );
        assert_eq!(argv(both_qwen.path(), "0.0.0.0", None), qwen);
        // params.json beside ordinary weights is no reason to change anything
        let params_only = testing::dir(&[
            ("params.json", testing::PARAMS.as_bytes().to_vec()),
            ("model.safetensors", b"w".to_vec()),
        ]);
        assert_eq!(argv(params_only.path(), "0.0.0.0", None), plain(None));
    }

    #[test]
    fn backends_that_cannot_load_the_mistral_native_layout_refuse_it_in_one_sentence() {
        use crate::modelpack::mistral::testing::{self, Imported};
        let pack = Imported::new(&testing::files());
        let native = pack.resolve();
        let ordinary = ModelPath::SafeTensors(PathBuf::from("/m/ordinary"));
        let err = check_safetensors_layout("example-model", &native, SafetensorsEngine::Sglang)
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "example-model is in Mistral's native checkpoint layout (params.json and consolidated \
             safetensors weights, no config.json), which sglang cannot load; only vllm runs it, \
             so unset LLMMAN_SAFETENSORS_ENGINE or set it to vllm"
        );
        assert_eq!(err.matches(". ").count(), 0, "one sentence: {err}");
        for ok in [SafetensorsEngine::Auto, SafetensorsEngine::Vllm] {
            check_safetensors_layout("example-model", &native, ok).unwrap();
        }
        for engine in [
            SafetensorsEngine::Auto,
            SafetensorsEngine::Vllm,
            SafetensorsEngine::Sglang,
        ] {
            check_safetensors_layout("example-model", &ordinary, engine).unwrap();
        }
        // mlx_lm.server cannot load it either, so it is never picked for it
        assert!(!use_mlx_for_safetensors_dir(native.path()));
        assert_eq!(
            use_mlx_for_safetensors_dir(Path::new("/m/ordinary")),
            use_mlx_for_safetensors()
        );
    }

    /// `mlx_lm.server` has no `/v1/systemone`.
    #[test]
    fn mlx_is_not_picked_for_a_decision_model() {
        let dir = tempfile::tempdir().unwrap();
        for (architecture, mlx) in [
            ("NemotronForDecision", false),
            ("NemotronForCausalLM", use_mlx_for_safetensors()),
        ] {
            let config = format!(r#"{{"architectures": ["{architecture}"]}}"#);
            std::fs::write(dir.path().join("config.json"), config).unwrap();
            assert_eq!(use_mlx_for_safetensors_dir(dir.path()), mlx);
        }
    }

    /// Whatever `LLMMAN_*_ARGS` holds, every builder ends with llmman's
    /// `--port` and `--host`.
    #[test]
    fn every_builder_ends_with_llmmans_port_and_host() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let tail = |args: Vec<String>| args[args.len() - 4..].to_vec();
        fn expect(host: &str) -> Vec<&str> {
            vec!["--port", "41234", "--host", host]
        }
        for host in ["127.0.0.1", "0.0.0.0"] {
            assert_eq!(
                tail(vllm_serve_args_from_env(
                    "/m",
                    host,
                    41234,
                    "m",
                    Some(4096),
                    &[]
                )),
                expect(host)
            );
            assert_eq!(
                tail(vllm_omni_serve_args_from_env("/m", host, 41234, "m")),
                expect(host)
            );
            assert_eq!(
                tail(sglang_serve_args_from_env(
                    "/m",
                    host,
                    41234,
                    "m",
                    Some(4096),
                    &[],
                )),
                expect(host)
            );
        }
        assert_eq!(
            tail(ds4_server_args_from_env(
                "/m.gguf", None, "/opt/ds4", 41234, None
            )),
            expect("127.0.0.1")
        );
    }

    /// Local and container argv differ only in the model dir and the final
    /// `--host`.
    #[test]
    fn local_and_container_argv_differ_only_in_dir_and_host() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        fn without_dir_and_host(mut args: Vec<String>) -> Vec<String> {
            args.remove(1);
            args.pop();
            args
        }
        let pair = |build: &dyn Fn(&str, &str) -> Vec<String>| {
            let local = build("/cache/abc/model", "127.0.0.1");
            let container = build("/models", "0.0.0.0");
            assert_eq!(
                (local[1].as_str(), container[1].as_str()),
                ("/cache/abc/model", "/models")
            );
            assert_eq!(without_dir_and_host(local), without_dir_and_host(container));
        };
        pair(&|dir, host| vllm_serve_args_from_env(dir, host, 8000, "m", Some(4096), &[]));
        pair(&|dir, host| vllm_omni_serve_args_from_env(dir, host, 8000, "m"));
        pair(&|dir, host| sglang_serve_args_from_env(dir, host, 30000, "m", Some(4096), &[]));
    }

    /// Each builder puts its `LLMMAN_*_ARGS` before llmman's `--port` and
    /// `--host`, so an extra-args `--port` is overridden.
    #[test]
    fn every_builder_puts_its_extra_args_before_llmmans_port_and_host() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _vars = [VLLM_ARGS_VAR, SGLANG_ARGS_VAR, DS4_ARGS_VAR]
            .map(|var| EnvVar::set(var, "--port 1 --tp 2"));
        let tail = |args: Vec<String>| args[args.len() - 8..].to_vec();
        let expected = [
            "--port",
            "1",
            "--tp",
            "2",
            "--port",
            "41234",
            "--host",
            "127.0.0.1",
        ];
        assert_eq!(
            tail(vllm_serve_args_from_env(
                "/m",
                "127.0.0.1",
                41234,
                "m",
                None,
                &[]
            )),
            expected
        );
        assert_eq!(
            tail(vllm_omni_serve_args_from_env("/m", "127.0.0.1", 41234, "m")),
            expected
        );
        assert_eq!(
            tail(sglang_serve_args_from_env(
                "/m",
                "127.0.0.1",
                41234,
                "m",
                None,
                &[],
            )),
            expected
        );
        assert_eq!(
            tail(ds4_server_args_from_env(
                "/m.gguf", None, "/opt/ds4", 41234, None
            )),
            expected
        );
    }

    /// Once each, and only when asked for: an endpoint that is on by default
    /// changes no engine's command line.
    #[test]
    fn llama_server_and_sglang_report_metrics_when_llmman_is_told_to() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let sglang = || sglang_serve_args_from_env("/m", "127.0.0.1", 41234, "m", None, &[]);
        let count = |args: Vec<String>, flag: &str| args.iter().filter(|a| *a == flag).count();
        for (enabled, llama_args, expected) in [
            ("", "--cache-ram 1", 0),
            ("0", "--cache-ram 1", 0),
            ("1", "--cache-ram 1", 1),
            ("1", "--metrics", 1),
        ] {
            let _metrics = EnvVar::set("LLMMAN_METRICS", enabled);
            let _llama = EnvVar::set(LLAMA_ARGS_VAR, llama_args);
            assert_eq!(count(llama_extra_args_from_env(), "--metrics"), expected);
            let sglang_expected = usize::from(enabled == "1");
            assert_eq!(count(sglang(), "--enable-metrics"), sglang_expected);
        }
    }

    #[test]
    fn llmmans_port_and_host_follow_the_extra_args() {
        let mut args = Vec::new();
        append_extra_args(
            &mut args,
            split_quoted_args(Some("--por 1 --hos 127.0.0.1 --tp 2")).unwrap(),
            "0.0.0.0",
            41234,
        );
        assert_eq!(
            args,
            [
                "--por",
                "1",
                "--hos",
                "127.0.0.1",
                "--tp",
                "2",
                "--port",
                "41234",
                "--host",
                "0.0.0.0"
            ]
        );
    }

    #[test]
    fn vllm_omni_serve_args_add_omni_and_disable_guardrails_by_default() {
        let args = vllm_omni_serve_args(
            "/models",
            "nvidia/Cosmos3-Edge",
            false,
            Duration::from_secs(600),
        );
        // vllm-omni's own recipe: `vllm serve <model> --omni`
        assert_eq!(args[0], "serve");
        assert_eq!(args[1], "/models");
        assert!(args.contains(&"--omni".to_string()));
        assert!(args.contains(&"--no-guardrails".to_string()));
        let i = args.iter().position(|a| a == "--init-timeout").unwrap();
        assert_eq!(args[i + 1], "600");
        let i = args
            .iter()
            .position(|a| a == "--served-model-name")
            .unwrap();
        assert_eq!(args[i + 1], "nvidia/Cosmos3-Edge");
        // a diffusion pipeline has no context window
        assert!(!args.contains(&"--max-model-len".to_string()));
    }

    #[test]
    fn vllm_omni_serve_args_keep_guardrails_when_asked() {
        let args = vllm_omni_serve_args("/m", "m", true, Duration::from_secs(1));
        assert!(args.contains(&"--omni".to_string()));
        assert!(!args.contains(&"--no-guardrails".to_string()));
    }

    #[test]
    fn parse_safetensors_engine_accepts_vllm_sglang_or_nothing() {
        assert_eq!(
            parse_safetensors_engine(None),
            Some(SafetensorsEngine::Auto)
        );
        assert_eq!(
            parse_safetensors_engine(Some("")),
            Some(SafetensorsEngine::Auto)
        );
        assert_eq!(
            parse_safetensors_engine(Some("  ")),
            Some(SafetensorsEngine::Auto)
        );
        assert_eq!(
            parse_safetensors_engine(Some("vllm")),
            Some(SafetensorsEngine::Vllm)
        );
        assert_eq!(
            parse_safetensors_engine(Some("SGLang")),
            Some(SafetensorsEngine::Sglang)
        );
        assert_eq!(
            parse_safetensors_engine(Some(" sglang ")),
            Some(SafetensorsEngine::Sglang)
        );
        // Unknown names are reported by the caller, not silently mapped.
        assert_eq!(parse_safetensors_engine(Some("mlx")), None);
        assert_eq!(parse_safetensors_engine(Some("tgi")), None);
    }

    #[test]
    fn parse_gguf_engine_accepts_ds4_llama_server_or_nothing() {
        assert_eq!(parse_gguf_engine(None), Some(GgufEngine::Auto));
        assert_eq!(parse_gguf_engine(Some("")), Some(GgufEngine::Auto));
        assert_eq!(parse_gguf_engine(Some("  ")), Some(GgufEngine::Auto));
        assert_eq!(parse_gguf_engine(Some("ds4")), Some(GgufEngine::Ds4));
        assert_eq!(parse_gguf_engine(Some(" DS4 ")), Some(GgufEngine::Ds4));
        assert_eq!(
            parse_gguf_engine(Some("Llama-Server")),
            Some(GgufEngine::LlamaServer)
        );
        // Unknown names are reported by the caller, not silently mapped.
        assert_eq!(parse_gguf_engine(Some("llama")), None);
        assert_eq!(parse_gguf_engine(Some("ds4-server")), None);
    }

    /// A flag counts `=`-joined or not; one that only starts like it does not.
    #[test]
    fn llama_sets_slot_context_names_the_flags_that_size_a_slot() {
        let sets = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            llama_sets_slot_context(&args, false)
        };
        for args in [
            &["-c", "8192"][..],
            &["--ctx-size=8192"],
            &["-np", "2"],
            &["--parallel", "2"],
            &["-kvu"],
            &["--no-kv-unified"],
            &["--kv-unified-per-slot", "8192"],
            &["--jinja", "--ctx-size", "8192"],
        ] {
            assert!(sets(args), "{args:?}");
        }
        for args in [
            &[][..],
            &["--jinja"],
            &["--cache-reuse", "64"],
            &["-cb"],
            &["--ctx-size-draft", "8192"],
        ] {
            assert!(!sets(args), "{args:?}");
        }
    }

    #[test]
    fn a_context_of_the_users_is_seen_in_either_spelling() {
        let sets = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            llama_sets_context(&args, false)
        };
        assert!(sets(&["-c", "8192"]));
        assert!(sets(&["--ctx-size=8192"]));
        assert!(!sets(&["--fit-ctx", "8192", "-np", "2"]));
    }

    #[test]
    fn slots_share_prompts_unless_the_user_decides_what_that_needs() {
        let info = |keys: &[(&str, u32)]| {
            crate::gguf::read_info_bytes(&crate::gguf::test_gguf_bytes_with(keys)).unwrap()
        };
        assert!(has_sliding_window(&info(&[(
            "llama.attention.sliding_window",
            2048
        )])));
        assert!(!has_sliding_window(&info(&[])));
        let zero = info(&[("llama.attention.sliding_window", 0)]);
        assert!(!has_sliding_window(&zero));
        assert!(!has_sliding_window(&Default::default()), "unreadable");

        let shares = |parallel, args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            llama_shares_prompts(parallel, &args, false)
        };
        assert!(shares(None, &[]));
        assert!(shares(None, &["--jinja"]));
        // Slots with a cache each cannot share, and the user's word stands.
        assert!(!shares(Some(8), &[]));
        for args in [
            &["-np", "1"][..],
            &["--no-kv-unified"],
            &["--ctx-size", "8192"],
            &["--swa-full"],
            &["--context-shift"],
            &["--cache-reuse=256"],
        ] {
            assert!(!shares(None, args), "{args:?}");
        }
    }

    #[test]
    fn llama_sets_parallel_sees_either_spelling() {
        let sets = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            llama_sets_parallel(&args, false)
        };
        assert!(sets(&["-np", "1"]));
        assert!(sets(&["--parallel=1"]));
        assert!(!sets(&["--jinja", "--ctx-size", "8192"]));
    }

    #[test]
    fn only_generation_ggufs_go_to_ds4() {
        let gguf = ModelPath::Gguf(PathBuf::from("/m/ds4.gguf"), None);
        let goes = |engine, model: &ModelPath, embedding, decision| {
            gguf_goes_to_ds4(
                engine,
                model,
                Some("deepseek41"),
                embedding,
                decision,
                || true,
            )
        };
        for engine in [GgufEngine::Ds4, GgufEngine::Auto] {
            assert!(goes(engine, &gguf, false, false));
            assert!(!goes(engine, &gguf, true, false));
            assert!(!goes(engine, &gguf, false, true));
            // Other formats keep their own engine and container runtime.
            for other in [
                ModelPath::SafeTensors(PathBuf::from("/m/st")),
                ModelPath::Omni(PathBuf::from("/m/omni")),
            ] {
                assert!(!goes(engine, &other, false, false));
            }
        }
        assert!(!goes(GgufEngine::LlamaServer, &gguf, false, false));
    }

    #[test]
    fn auto_sends_only_deepseek_v41_ggufs_to_a_ds4_server_on_path() {
        let gguf = ModelPath::Gguf(PathBuf::from("/m/model.gguf"), None);
        let auto = |arch, on_path| {
            gguf_goes_to_ds4(GgufEngine::Auto, &gguf, arch, false, false, || on_path)
        };
        assert!(auto(Some("deepseek41"), true));
        assert!(!auto(Some("deepseek41"), false));
        for arch in [
            Some("deepseek4"),
            Some("deepseek2"),
            Some("glm-dsa"),
            Some("llama"),
            None,
        ] {
            assert!(!auto(arch, true), "{arch:?}");
        }
        // `ds4` sends any architecture; neither call checks PATH.
        assert!(gguf_goes_to_ds4(
            GgufEngine::Ds4,
            &gguf,
            Some("llama"),
            false,
            false,
            || unreachable!()
        ));
        assert!(!gguf_goes_to_ds4(
            GgufEngine::Auto,
            &gguf,
            Some("llama"),
            false,
            false,
            || unreachable!()
        ));
    }

    #[test]
    fn ds4_server_args_load_the_gguf_from_the_ds4_checkout() {
        let args = ds4_server_args("/m/ds4.gguf", None, "/opt/ds4", None);
        assert_eq!(args, ["-m", "/m/ds4.gguf", "--chdir", "/opt/ds4"]);
    }

    #[test]
    fn ds4_server_args_pass_the_mmproj_as_vision_and_an_explicit_ctx() {
        let args = ds4_server_args(
            "/m/ds4.gguf",
            Some("/m/encoder.gguf"),
            "/opt/ds4",
            Some(65_536),
        );
        assert_eq!(
            &args[4..],
            ["--vision", "/m/encoder.gguf", "--ctx", "65536"]
        );
    }

    #[test]
    fn ds4_models_context_length_reads_the_first_alias() {
        let body = serde_json::json!({"object": "list", "data": [
            {"id": "deepseek-v4-flash", "context_length": 32768},
            {"id": "deepseek-v4-pro", "context_length": 32768},
        ]});
        assert_eq!(ds4_models_context_length(&body), Some(32_768));
        assert_eq!(
            ds4_models_context_length(&serde_json::json!({"data": []})),
            None
        );
        assert_eq!(
            ds4_models_context_length(&serde_json::json!({"data": [{"context_length": 0}]})),
            None
        );
    }

    #[test]
    fn props_total_slots_reads_positive_slot_counts() {
        assert_eq!(
            props_total_slots(&serde_json::json!({"total_slots": 4})),
            Some(4)
        );
        assert_eq!(
            props_total_slots(&serde_json::json!({"total_slots": 0})),
            None
        );
        assert_eq!(props_total_slots(&serde_json::json!({})), None);
        assert_eq!(
            props_total_slots(&serde_json::json!({"total_slots": -1})),
            None
        );
    }

    #[test]
    fn split_quoted_args_splits_on_whitespace_and_leading_quotes() {
        fn split(value: Option<&str>) -> Vec<String> {
            split_quoted_args(value).unwrap()
        }
        assert_eq!(split(None), Vec::<String>::new());
        assert_eq!(split(Some("")), Vec::<String>::new());
        assert_eq!(split(Some("   \t ")), Vec::<String>::new());
        assert_eq!(
            split(Some("  --dtype bfloat16\t--enforce-eager\n--tp 2 ")),
            ["--dtype", "bfloat16", "--enforce-eager", "--tp", "2"]
        );
        for quoted in ["'a b'", "\"a b\""] {
            assert_eq!(
                split(Some(&format!("--chat-template {quoted}"))),
                ["--chat-template", "a b"]
            );
        }
        assert_eq!(
            split(Some(r#"--hf-overrides '{"a": 1}'"#)),
            ["--hf-overrides", r#"{"a": 1}"#]
        );
        // Anything else passes as it did before quoting.
        assert_eq!(
            split(Some(
                r#"--speculative-config {"method":"ngram"} C:\models #n --x="a b""#
            )),
            [
                "--speculative-config",
                r#"{"method":"ngram"}"#,
                r"C:\models",
                "#n",
                "--x=\"a",
                "b\""
            ]
        );
        assert_eq!(
            split_quoted_args(Some("--api-key 'sk-secret")),
            Err("missing closing quote for the ' at character 11".into())
        );
    }

    #[test]
    fn llama_args_may_not_set_the_port_or_host() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (value, refused) in [
            ("--slot-prompt-similarity 0.5", None),
            ("--threads 2 --host 0.0.0.0", Some("--host")),
            ("--port 1", Some("--port")),
        ] {
            let _var = EnvVar::set(LLAMA_ARGS_VAR, value);
            assert_eq!(
                check_extra_args_env().map_err(|e| e.to_string()),
                refused.map_or(Ok(()), |flag| Err(format!(
                    "{LLAMA_ARGS_VAR}: llmman sets {flag} itself"
                ))),
                "{value}"
            );
        }
    }

    #[test]
    fn a_llama_flag_is_set_in_llama_args_or_the_environment() {
        let _env = EXTRA_ARGS_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        const ENV: &str = "LLMMAN_TEST_LLAMA_SETS";
        let sets = |value: &str| {
            let args = split_quoted_args(Some(value)).unwrap();
            llama_sets(&args, "--reasoning-budget", Some(ENV))
        };
        assert!(sets("--reasoning-budget 64"));
        assert!(sets("--threads 2 --reasoning-budget=64"));
        assert!(!sets("--reasoning-budget-message 'done' --threads 2"));
        assert!(!sets(""));
        let _var = EnvVar::set(ENV, "64");
        assert!(sets(""));
        // A llama-server that does not inherit the environment.
        assert!(!llama_sets(&[], "--reasoning-budget", None));
    }

    #[test]
    fn num_parallel_names_the_limit_of_an_engine_that_does_not_take_it() {
        // The other engine's variable must not count, so only `var` is set.
        let note = |engine, var: &str, args: &str| {
            num_parallel_note(engine, 8, |asked| match asked == var {
                true => split_quoted_args(Some(args)).unwrap(),
                false => Vec::new(),
            })
        };
        let vllm = "LLMMAN_NUM_PARALLEL is for llama-server only; \
                    for vLLM use LLMMAN_VLLM_ARGS='--max-num-seqs 8'";
        let sglang = "LLMMAN_NUM_PARALLEL is for llama-server only; \
                      for SGLang use LLMMAN_SGLANG_ARGS='--max-running-requests 8'";
        for (engine, var, args, want) in [
            (Engine::Vllm, VLLM_ARGS_VAR, "", Some(vllm)),
            (Engine::Vllm, VLLM_ARGS_VAR, "--tp 2", Some(vllm)),
            (Engine::Vllm, VLLM_ARGS_VAR, "--max-num-seqs 4", None),
            (Engine::Vllm, VLLM_ARGS_VAR, "--max_num_seqs=4", None),
            (
                Engine::Vllm,
                SGLANG_ARGS_VAR,
                "--max-num-seqs 4",
                Some(vllm),
            ),
            (Engine::Sglang, SGLANG_ARGS_VAR, "", Some(sglang)),
            (
                Engine::Sglang,
                SGLANG_ARGS_VAR,
                "--max-running-requests 4",
                None,
            ),
            (
                Engine::Mlx,
                VLLM_ARGS_VAR,
                "",
                Some("LLMMAN_NUM_PARALLEL is for llama-server only"),
            ),
            (Engine::LlamaServer, VLLM_ARGS_VAR, "", None),
        ] {
            let got = note(engine, var, args);
            assert_eq!(got.as_deref(), want, "{engine:?} {var}={args}");
        }
    }

    #[test]
    fn sglang_serve_args_speak_sglangs_flag_names() {
        let args = sglang_serve_args("/models", "qwen3.5:0.8b", Some(4096));
        // SGLang's own recipe: `--model-path <dir>`, no
        // positional model and no `serve` subcommand here (the launcher
        // prefix differs between a local `sglang serve` and the image's
        // `python3 -m sglang.launch_server`).
        assert_eq!(&args[..2], &["--model-path", "/models"]);
        assert!(!args.contains(&"serve".to_string()));
        let value = |flag: &str| {
            let i = args.iter().position(|a| a == flag).unwrap();
            args[i + 1].clone()
        };
        // `:` is SGLang's LoRA-adapter separator (see sglang_served_model_name).
        assert_eq!(value("--served-model-name"), "qwen3.5-0.8b");
        assert_eq!(value("--context-length"), "4096");
        assert!(!args.contains(&"--max-model-len".to_string()));
    }

    #[test]
    fn sglang_served_model_name_drops_the_colon_sglang_reserves() {
        assert_eq!(
            sglang_served_model_name("docker.io/ai/qwen3.5:0.8b-safetensors"),
            "docker.io/ai/qwen3.5-0.8b-safetensors"
        );
        assert_eq!(
            sglang_served_model_name("hf.co/HuggingFaceTB/SmolLM2-135M-Instruct:latest"),
            "hf.co/HuggingFaceTB/SmolLM2-135M-Instruct-latest"
        );
    }

    #[test]
    fn sglang_serve_args_leave_context_length_to_the_model_when_unset() {
        let args = sglang_serve_args("/models", "m", None);
        assert!(!args.contains(&"--context-length".to_string()));
    }

    #[test]
    fn console_script_interpreter_reads_a_python_shebang_only() {
        let dir = std::env::temp_dir().join(format!("llmman-shebang-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("vllm");
        std::fs::write(
            &script,
            "#!/opt/venv/bin/python3\n# -*- coding: utf-8 -*-\n",
        )
        .unwrap();
        assert_eq!(
            console_script_interpreter(&script),
            Some(PathBuf::from("/opt/venv/bin/python3"))
        );
        std::fs::write(&script, "#!/usr/bin/env python3\nimport sys\n").unwrap();
        assert_eq!(console_script_interpreter(&script), None);
        std::fs::write(&script, "#!/bin/sh\nexec vllm \"$@\"\n").unwrap();
        assert_eq!(console_script_interpreter(&script), None);
        std::fs::write(&script, b"\x7fELF\x02\x01\x01").unwrap();
        assert_eq!(console_script_interpreter(&script), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ds4 wins, then the speech worker, then llama-server; the two
    /// latter follow the runtime, ds4 runs from PATH either way.
    #[test]
    fn gguf_arm_picks_ds4_then_speech_then_llama_server_by_runtime() {
        assert_eq!(gguf_arm(true, false, true), GgufArm::Ds4);
        assert_eq!(gguf_arm(true, true, false), GgufArm::Ds4);
        assert_eq!(
            gguf_arm(false, true, true),
            GgufArm::Speech { container: true }
        );
        assert_eq!(
            gguf_arm(false, true, false),
            GgufArm::Speech { container: false }
        );
        assert_eq!(
            gguf_arm(false, false, true),
            GgufArm::LlamaServer { container: true }
        );
        assert_eq!(
            gguf_arm(false, false, false),
            GgufArm::LlamaServer { container: false }
        );
    }

    #[tokio::test]
    async fn spawn_vllm_binary_reports_stderr_when_vllm_exits_early() {
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        #[cfg(unix)]
        let script = {
            let p = dir.path().join("vllm");
            crate::testscript::write_executable(
                &p,
                "#!/bin/sh\n\
                 echo 'ValueError: Model architectures [UnsupportedForCausalLM] are not supported' >&2\n\
                 exit 1\n",
            );
            p
        };
        #[cfg(windows)]
        let script = {
            let p = dir.path().join("vllm.cmd");
            std::fs::write(
                &p,
                "@echo off\r\n\
                 echo ValueError: Model architectures [UnsupportedForCausalLM] are not supported 1>&2\r\n\
                 exit /b 1\r\n",
            )
            .unwrap();
            p
        };

        let (child, tail) =
            spawn_vllm_binary(&script, &model_dir, 40123, "Qwen/Qwen3-0.6B", None, &[]).unwrap();
        let pid = child.id();
        let mut process = ModelProcess::Local(Engine::Vllm, child, pid);
        let err = wait_for_ready(&Client::new(), 40123, &mut process, Some(&tail))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exited before becoming ready (exit code 1)"),
            "{err}"
        );
        assert!(
            err.contains(
                "ValueError: Model architectures [UnsupportedForCausalLM] are not supported"
            ),
            "{err}"
        );
    }
}
