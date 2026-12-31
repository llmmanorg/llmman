//! What a load adds to an engine's own defaults: the settings of a matching
//! tuning profile (`crate::tune`), or under `llmman tune` those of the
//! candidate it measures, as that engine's flags. Whatever the user set
//! through a flag, a variable or llmman.conf stays theirs.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context};

use super::backend::{self, SafetensorsEngine};
use super::AppState;
use crate::container::{ContainerEngine, ContainerManager, ENGINE_DRAFT_DIR};
use crate::llama_release::LlamaPin;
use crate::modelpack::ModelPath;
use crate::tune::{self, Candidate, Engine, Key, Profile, Profiles, Settings, Speculative};

/// `on` or `off`: the user's own word on using the draft model stored with a
/// model.
const BUNDLED_DRAFT_VAR: &str = "LLMMAN_BUNDLED_DRAFT";

fn bundled_draft_var() -> Option<bool> {
    bundled_draft_choice(std::env::var(BUNDLED_DRAFT_VAR).ok().as_deref())
}

fn bundled_draft_choice(value: Option<&str>) -> Option<bool> {
    value
        .filter(|v| !v.trim().is_empty())
        .map(|v| tune::enabled(Some(v)))
}

/// Whether `engine` is given a model's bundled draft model when no tuning
/// profile decides.
pub(crate) fn uses_bundled_draft(engine: Engine) -> bool {
    bundled_draft_default(engine, bundled_draft_var())
}

/// By default only where it was measured to be faster.
fn bundled_draft_default(engine: Engine, user: Option<bool>) -> bool {
    match engine {
        Engine::LlamaServer => user.unwrap_or(true),
        Engine::Vllm => user.unwrap_or(false),
        Engine::Sglang => false,
    }
}

/// A load as far as its settings depend on it.
pub(super) struct Load {
    pub model_ref: String,
    pub digest: String,
    pub model: ModelPath,
    pub store_path: PathBuf,
    pub profiles: Profiles,
    pub cache_path: PathBuf,
    pub ociman: Option<ContainerManager>,
    /// The local binary, when no container runs llama-server.
    pub llama_server: Option<PathBuf>,
    pub llama_pin: LlamaPin,
    pub vllm_version: Option<String>,
    pub vllm_image: Option<String>,
    pub sglang_version: Option<String>,
    /// `LLMMAN_NUM_PARALLEL` and `LLMMAN_KV_CACHE_TYPE` are set.
    pub user_parallel: bool,
    pub user_kv_cache_type: bool,
}

/// What a load adds to the engine's defaults.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Tuned {
    engine: Engine,
    settings: Settings,
    /// The draft model's GGUF file or directory.
    draft: Option<PathBuf>,
    /// The engine's flags. llama-server's for the draft model goes with
    /// `LlamaOptions::draft`.
    pub args: Vec<String>,
    /// More to say about it in the log.
    note: String,
    /// Whether a load that fails may do without it.
    pub from_profile: bool,
    /// `draft` is the one stored with the model.
    pub bundled_draft: bool,
}

/// What a load may still use; one that failed is tried again with less.
#[derive(Debug, Clone, Copy)]
pub(super) struct Attempt {
    pub profile: bool,
    pub bundled_draft: bool,
}

impl Tuned {
    pub fn draft(&self) -> Option<&Path> {
        self.draft.as_deref()
    }

    pub fn is_sglang(&self) -> bool {
        self.engine == Engine::Sglang
    }

    /// Whether the draft model is there only because it came with the model.
    pub fn is_draft_by_default(&self) -> bool {
        self.bundled_draft && self.settings.speculative.is_none()
    }

    /// A candidate of `llmman tune`'s that must load as it is or not at all.
    /// The defaults may still be made to fit, as for any load.
    pub fn is_candidate(&self) -> bool {
        !self.from_profile && tuning_dir().is_some() && !self.settings.is_default()
    }
}

fn tuning_dir() -> Option<PathBuf> {
    std::env::var_os(tune::TUNE_DIR_VAR).map(PathBuf::from)
}

/// Resolves when the `llmman tune` this server is private to has ended, even
/// killed: standard input is a pipe it holds open. Never for another server.
pub(super) fn tuner_gone() -> impl std::future::Future<Output = ()> + Send + 'static {
    closed(tuning_dir().map(|_| std::io::stdin()))
}

/// Resolves at the end of `input`; never without one.
fn closed(
    input: Option<impl std::io::Read + Send + 'static>,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let (gone, ended) = tokio::sync::oneshot::channel();
    if let Some(mut input) = input {
        // A thread of its own: the runtime would wait for a read to return.
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut input, &mut std::io::sink());
            let _ = gone.send(());
        });
    }
    async move {
        if ended.await.is_err() {
            std::future::pending().await
        }
    }
}

/// The settings for a load of a GGUF model on llama-server or a safetensors
/// one; `None` leaves the engine as it was. Fails only for `llmman tune`: a
/// profile that cannot be used is logged and left out.
pub(super) async fn resolve(
    state: &AppState,
    model_ref: &str,
    digest: &str,
    model: &ModelPath,
    attempt: Attempt,
) -> anyhow::Result<Option<Tuned>> {
    let ociman = state.0.runtime.ociman().await?;
    let llama_server = match model {
        ModelPath::Gguf(..) if ociman.is_none() => {
            Some(state.0.runtime.local_llama_server_bin().await?)
        }
        _ => None,
    };
    let load = Load {
        model_ref: model_ref.into(),
        digest: digest.into(),
        model: model.clone(),
        store_path: state.0.store_path.clone(),
        profiles: state.0.profiles.clone(),
        cache_path: state.0.cache_path.clone(),
        ociman,
        llama_server,
        llama_pin: state.0.llama_cpp_version.clone(),
        vllm_version: state.0.vllm_version.clone(),
        vllm_image: state.0.vllm_image.clone(),
        sglang_version: state.0.sglang_version.clone(),
        user_parallel: state.0.num_parallel.is_some(),
        user_kv_cache_type: state.0.kv_cache_type.is_some(),
    };
    tokio::task::spawn_blocking(move || load.settings(attempt))
        .await
        .context("tuning profile task panicked")?
}

impl Load {
    fn settings(&self, attempt: Attempt) -> anyhow::Result<Option<Tuned>> {
        let Some(engine) = default_engine(&self.model, self.ociman.is_some()) else {
            return Ok(None);
        };
        if let Some(dir) = tuning_dir() {
            return self.candidate(&dir, attempt).map(Some);
        }
        if attempt.profile && tune::profiles_enabled() {
            match self.profile(engine, attempt) {
                Ok(None) => {}
                Ok(tuned) => return Ok(tuned),
                Err(e) => eprintln!(
                    "[llmman] {}: tuning profile not applied: {e:#}",
                    self.model_ref
                ),
            }
        }
        let tuned = self.tuned(engine, Settings::default(), false, attempt)?;
        // A draft model of a kind not known here comes without a flag in `args`.
        Ok((tuned.draft.is_some() || !tuned.args.is_empty()).then_some(tuned))
    }

    fn profile(&self, default_engine: Engine, attempt: Attempt) -> anyhow::Result<Option<Tuned>> {
        let Some(stored) = self
            .profiles
            .find(&self.digest, || tune::Hardware::detect().clone())?
        else {
            return Ok(None);
        };
        let Profile {
            key,
            settings,
            measured,
            ..
        } = stored.profile;
        self.check_engine(key.engine)?;
        let version = self.engine_version(key.engine)?;
        if key.version != version {
            bail!(
                "it was measured on {}, and this is {version}; run `llmman tune {}` again",
                key.version,
                self.model_ref
            );
        }
        let kept = self.without_user_set(key.engine, &settings);
        if kept.is_default() && key.engine == default_engine {
            bail!("your own settings replace all of it");
        }
        let gain = if kept == settings {
            format!(" ({:+.0}% when measured)", measured.gain_percent)
        } else {
            " (the rest is set by you)".into()
        };
        let from = stored
            .pulled_from
            .map(|from| format!(" from {from}"))
            .unwrap_or_default();
        let tuned = self.tuned(key.engine, kept, true, attempt)?;
        eprintln!(
            "[llmman] {}: applied tuning profile{from}: {}: {}{gain}{}",
            self.model_ref, tuned.engine, tuned.settings, tuned.note
        );
        Ok(Some(tuned))
    }

    /// `llmman tune`'s side: loads its candidate and reports what became of it.
    fn candidate(&self, dir: &Path, attempt: Attempt) -> anyhow::Result<Tuned> {
        let bytes = std::fs::read(dir.join(tune::CANDIDATE_FILE)).context("read the candidate")?;
        let Candidate { engine, settings } =
            serde_json::from_slice(&bytes).context("parse the candidate")?;
        settings.validate(engine)?;
        self.check_engine(engine)?;
        if self.without_user_set(engine, &settings) != settings {
            bail!("your own settings decide this one");
        }
        let tuned = self.tuned(engine, settings, false, attempt)?;
        // Another engine is tried only where it is installed.
        if default_engine(&self.model, self.ociman.is_some()) == Some(engine) {
            self.pull_missing_image(engine)?;
        }
        let key = Key {
            model: self.digest.clone(),
            engine,
            version: self.engine_version(engine)?,
            hardware: tune::Hardware::detect().clone(),
        };
        crate::fsutil::write_atomic(
            &dir.join(tune::LOADED_FILE),
            &serde_json::to_vec_pretty(&key)?,
        )
        .context("report the loaded candidate")?;
        Ok(tuned)
    }

    /// `settings`, and the bundled draft model by default, as flags.
    fn tuned(
        &self,
        engine: Engine,
        settings: Settings,
        from_profile: bool,
        attempt: Attempt,
    ) -> anyhow::Result<Tuned> {
        let mut draft = self.draft(&settings)?;
        let mut bundled_draft = matches!(
            &settings.speculative,
            Some(Speculative::Draft { digest, .. }) if *digest == self.digest
        );
        let by_default = settings.speculative.is_none() && attempt.bundled_draft;
        if by_default {
            draft = self.default_draft(engine);
            bundled_draft = draft.is_some();
        }
        let mut note = String::new();
        let args = match engine {
            Engine::LlamaServer => {
                let mut length = None;
                let kind = draft.as_deref().and_then(|path| {
                    let info = crate::gguf::read_info(path).unwrap_or_default();
                    let kind = llama_draft_type(&info);
                    if kind.is_some() {
                        length = tune::plan::default_draft_tokens(&info)
                            .filter(|_| !user_sets_draft_length());
                    } else {
                        let arch = info.architecture().unwrap_or_default();
                        note = format!("; draft model of unknown kind {arch:?}, left to {engine}");
                    }
                    kind
                });
                llama_args(&settings, kind, length)
            }
            Engine::Vllm => {
                let draft_dir = draft.as_ref();
                let draft = match draft_dir {
                    Some(dir) => {
                        let path = match self.ociman {
                            Some(_) => ENGINE_DRAFT_DIR,
                            None => dir.to_str().context("non-UTF-8 draft model path")?,
                        };
                        Some((path, vllm_draft_method(&model_config(dir))))
                    }
                    None => None,
                };
                let block = match (&settings.speculative, draft_dir) {
                    (None, Some(dir)) => {
                        tune::plan::draft_max_tokens(&ModelPath::SafeTensors(dir.clone()))
                    }
                    _ => None,
                };
                vllm_args(&settings, draft, block)
            }
            Engine::Sglang => settings
                .tensor_parallel
                .map(|n| vec!["--tp-size".into(), n.to_string()])
                .unwrap_or_default(),
        };
        if by_default && bundled_draft {
            eprintln!(
                "[llmman] {}: using the draft model stored with it{note}; \
                 {BUNDLED_DRAFT_VAR}=off turns that off",
                self.model_ref
            );
        }
        Ok(Tuned {
            engine,
            settings,
            draft,
            args,
            note,
            from_profile,
            bundled_draft,
        })
    }

    /// Whether `engine`, chosen by a profile, may serve this model.
    fn check_engine(&self, engine: Engine) -> anyhow::Result<()> {
        let default = default_engine(&self.model, self.ociman.is_some());
        if default == Some(engine) {
            return Ok(());
        }
        if default == Some(Engine::LlamaServer) || engine == Engine::LlamaServer {
            bail!("{engine} does not serve this model's format");
        }
        if backend::safetensors_engine_from_env() != SafetensorsEngine::Auto {
            bail!(
                "it is for {engine}, and {} chooses another engine",
                backend::SAFETENSORS_ENGINE_VAR
            );
        }
        // Another engine would not get them.
        if let Some(var) = default.map(args_var) {
            if !backend::extra_args_from_env(var).is_empty() {
                bail!("it is for {engine}, and {var} is set for another engine");
            }
        }
        let choice = match engine {
            Engine::Sglang => SafetensorsEngine::Sglang,
            _ => SafetensorsEngine::Vllm,
        };
        backend::check_safetensors_layout(&self.model_ref, &self.model, choice)
    }

    /// Exactly which build of `engine` this load runs.
    fn engine_version(&self, engine: Engine) -> anyhow::Result<String> {
        let Some(ociman) = self.ociman else {
            return match (engine, &self.llama_server) {
                (Engine::LlamaServer, Some(bin)) => reported_version(bin, "--version"),
                (Engine::LlamaServer, None) => bail!("no llama-server"),
                (Engine::Vllm, _) => reported_version(&backend::which_binary("vllm")?, "--version"),
                (Engine::Sglang, _) => {
                    reported_version(&backend::which_binary("sglang")?, "version")
                }
            };
        };
        let (container_engine, version) = self.container_engine(engine);
        crate::container::image_identity(
            ociman,
            container_engine,
            &self.llama_pin,
            version,
            self.vllm_image.as_deref(),
        )
    }

    /// What `engine` is in a container, and the version the user chose.
    fn container_engine(&self, engine: Engine) -> (ContainerEngine, Option<&str>) {
        match engine {
            Engine::LlamaServer => (ContainerEngine::LlamaServer, None),
            Engine::Vllm => (ContainerEngine::Vllm, self.vllm_version.as_deref()),
            Engine::Sglang => (ContainerEngine::Sglang, self.sglang_version.as_deref()),
        }
    }

    fn pull_missing_image(&self, engine: Engine) -> anyhow::Result<()> {
        let Some(ociman) = self.ociman else {
            return Ok(());
        };
        let (container_engine, version) = self.container_engine(engine);
        crate::container::pull_missing_image(
            ociman,
            container_engine,
            &self.llama_pin,
            version,
            self.vllm_image.as_deref(),
        )
    }

    fn without_user_set(&self, engine: Engine, settings: &Settings) -> Settings {
        let (args, env) = user_flags(engine);
        let mut kept = without_user_flags(settings, &args, env);
        if self.user_parallel {
            kept.parallel = None;
        }
        if self.user_kv_cache_type {
            kept.kv_cache_type = None;
        }
        if bundled_draft_var() == Some(false)
            && matches!(&kept.speculative, Some(Speculative::Draft { digest, .. }) if *digest == self.digest)
        {
            kept.speculative = None;
        }
        kept
    }

    /// The draft model stored with the model, unless the user chose otherwise.
    /// One that is left out for that, or cannot be used, is logged.
    fn default_draft(&self, engine: Engine) -> Option<PathBuf> {
        let choice = if uses_bundled_draft(engine) {
            let (args, env) = user_flags(engine);
            speculation_choice(&args, env)
        } else if engine != Engine::Sglang && bundled_draft_var() == Some(false) {
            Some(format!("{BUNDLED_DRAFT_VAR}=off"))
        } else {
            return None;
        };
        if let Some(choice) = choice {
            if self.has_stored_draft() {
                eprintln!(
                    "[llmman] {}: the draft model stored with it is left out because of {choice}",
                    self.model_ref
                );
            }
            return None;
        }
        match self.stored_draft() {
            Ok(path) => path,
            Err(e) => {
                eprintln!(
                    "[llmman] {}: the draft model stored with it is not used: {e:#}",
                    self.model_ref
                );
                None
            }
        }
    }

    fn has_stored_draft(&self) -> bool {
        crate::storage::OciStore::open(&self.store_path)
            .and_then(|store| store.read_manifest(&self.digest))
            .is_ok_and(|m| crate::modelpack::bundled_draft_size(&m) > 0)
    }

    fn stored_draft(&self) -> anyhow::Result<Option<PathBuf>> {
        let Some(path) = crate::modelpack::resolve_bundled_draft(
            &self.store_path,
            &self.cache_path,
            &self.digest,
        )?
        else {
            return Ok(None);
        };
        if path.is_dir() != matches!(self.model, ModelPath::SafeTensors(_)) {
            bail!("it is in another format than the model");
        }
        Ok(Some(path))
    }

    /// The draft model's file or directory, from the store only and checked
    /// like the model itself.
    fn draft(&self, settings: &Settings) -> anyhow::Result<Option<PathBuf>> {
        let Some(Speculative::Draft {
            reference, digest, ..
        }) = &settings.speculative
        else {
            return Ok(None);
        };
        if *digest == self.digest {
            return self
                .stored_draft()?
                .map(Some)
                .context("the model has no draft model stored with it");
        }
        let desc = crate::storage::OciStore::open(&self.store_path)?
            .find(reference)
            .ok()
            .with_context(|| {
                format!("its draft model is not here; `llmman pull {reference}` gets it")
            })?;
        if desc.digest != *digest {
            bail!(
                "it was measured with draft model {reference} at {digest}, and the one here is {}",
                desc.digest
            );
        }
        let mut notices = super::check_stored(&self.store_path, reference, &desc.digest)
            .with_context(|| format!("check draft model {reference}"))?;
        let (load_ref, more) = super::verify_layers_found(&self.store_path, reference, &desc)
            .with_context(|| format!("verify layers of {reference}"))?;
        notices.extend(more);
        for notice in notices {
            eprintln!("[llmman] {notice}");
        }
        let draft = crate::modelpack::resolve_model(&self.store_path, &self.cache_path, &load_ref)
            .with_context(|| format!("resolve draft model {reference}"))?;
        match (&self.model, draft) {
            (ModelPath::Gguf(..), ModelPath::Gguf(path, _))
            | (ModelPath::SafeTensors(_), ModelPath::SafeTensors(path)) => Ok(Some(path)),
            _ => bail!("draft model {reference} is in another format than the model"),
        }
    }
}

/// The engine that serves `model` without a profile; `None` for one that has
/// nothing to tune.
pub(crate) fn default_engine(model: &ModelPath, contained: bool) -> Option<Engine> {
    match model {
        ModelPath::Gguf(..) => Some(Engine::LlamaServer),
        ModelPath::SafeTensors(dir) if !contained && backend::use_mlx_for_safetensors_dir(dir) => {
            None
        }
        ModelPath::SafeTensors(_) => Some(match backend::safetensors_engine_from_env() {
            SafetensorsEngine::Sglang => Engine::Sglang,
            SafetensorsEngine::Auto | SafetensorsEngine::Vllm => Engine::Vllm,
        }),
        _ => None,
    }
}

/// The variable with the user's own arguments for `engine`.
fn args_var(engine: Engine) -> &'static str {
    match engine {
        Engine::LlamaServer => backend::LLAMA_ARGS_VAR,
        Engine::Vllm => backend::VLLM_ARGS_VAR,
        Engine::Sglang => backend::SGLANG_ARGS_VAR,
    }
}

/// The ways to split a model with `heads` attention heads over `gpus` GPUs.
pub(crate) fn tensor_parallel_sizes(gpus: usize, heads: u64) -> Vec<u32> {
    [2u32, 4, 8]
        .into_iter()
        .filter(|n| *n as usize <= gpus && heads > 0 && heads.is_multiple_of(u64::from(*n)))
        .collect()
}

/// `config.json` of a safetensors directory; null if there is none.
pub(crate) fn model_config(dir: &Path) -> serde_json::Value {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

pub(crate) fn attention_heads(config: &serde_json::Value) -> Option<u64> {
    ["/num_attention_heads", "/text_config/num_attention_heads"]
        .iter()
        .find_map(|key| config.pointer(key)?.as_u64())
}

/// What a local engine says it is, on whichever stream, one line.
fn reported_version(bin: &Path, arg: &str) -> anyhow::Result<String> {
    let output = crate::childproc::output(std::process::Command::new(bin).arg(arg))
        .with_context(|| format!("run {} {arg}", bin.display()))?;
    let text = [output.stdout, output.stderr]
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .join("\n");
    version_line(&text).with_context(|| format!("{} {arg} reports no version", bin.display()))
}

/// llama-server prints `version: 1.2.0 (abcdef)` between other lines, vllm
/// only the number, after any warnings.
fn version_line(text: &str) -> Option<String> {
    let lines = || text.lines().map(str::trim).filter(|l| !l.is_empty());
    lines()
        .find(|l| l.contains("version: "))
        .or_else(|| lines().rfind(|l| l.starts_with(|c: char| c.is_ascii_digit())))
        .map(str::to_owned)
}

/// The user's own arguments for `engine`, and whether it inherits a variable.
fn user_flags(engine: Engine) -> (Vec<String>, fn(&str) -> bool) {
    let env: fn(&str) -> bool = match engine {
        Engine::LlamaServer => |v| std::env::var_os(v).is_some(),
        Engine::Vllm | Engine::Sglang => |_| false,
    };
    (backend::extra_args_from_env(args_var(engine)), env)
}

/// Whether the user sets llama-server's draft length, by any name a build of it
/// has had.
fn user_sets_draft_length() -> bool {
    let (args, env) = user_flags(Engine::LlamaServer);
    env("LLAMA_ARG_SPEC_DRAFT_N_MAX")
        || sets_any(
            &args,
            &["--spec-draft-n-max", "--draft", "--draft-n", "--draft-max"],
        )
}

const TENSOR_PARALLEL_FLAGS: &[&str] = &["--tensor-parallel-size", "-tp", "--tp-size", "--tp"];

/// The flag in `--flag`, `--flag=value` or, as the engines allow, `--flag_name`.
fn flag_name(arg: &str) -> String {
    arg.split('=').next().unwrap_or(arg).replace('_', "-")
}

/// Whether `args` holds one of `flags`, as `--flag`, `--flag=value` or, as
/// the engines allow, `--flag_name`.
pub(super) fn sets_any(args: &[String], flags: &[&str]) -> bool {
    args.iter()
        .any(|arg| flags.contains(&flag_name(arg).as_str()))
}

/// llama-server's short flags for how a draft model is used.
const SHORT_DRAFT_USE_FLAGS: &[&str] = &[
    "-td", "-tbd", "-Cd", "-Crd", "-Cbd", "-Crbd", "-ctkd", "-ctvd", "-otd", "-cmoed", "-ncmoed",
    "-devd", "-ngld",
];

/// Whether `flag` only says how a draft model is used: its length, threshold,
/// device and the like.
fn is_draft_use(flag: &str) -> bool {
    SHORT_DRAFT_USE_FLAGS.contains(&flag)
        || (flag.starts_with("--")
            && flag.contains("draft")
            // vLLM's and SGLang's, where one flag sets up all of it.
            && !flag.starts_with("--speculative")
            && !["model", "hf"].iter().any(|part| flag.contains(part)))
}

/// The user's flag or variable that chooses the draft model or the kind of
/// speculation, or switches it off.
fn speculation_choice(args: &[String], env: fn(&str) -> bool) -> Option<String> {
    let chooses = |flag: &String| {
        ["--config", "-md", "-hfd", "-hfrd", "-sc"].contains(&flag.as_str())
            || ((flag.starts_with("--spec") || (flag.starts_with("--") && flag.contains("draft")))
                && !is_draft_use(flag))
    };
    let vars = [
        "LLAMA_ARG_SPEC_TYPE",
        "LLAMA_ARG_SPEC_DRAFT_MODEL",
        "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
    ];
    args.iter()
        .map(|arg| flag_name(arg))
        .find(chooses)
        .or_else(|| vars.into_iter().find(|v| env(v)).map(String::from))
}

/// `settings` without what the user's own `args`, or variables `env` knows,
/// decide.
fn without_user_flags(settings: &Settings, args: &[String], env: fn(&str) -> bool) -> Settings {
    // vLLM's and SGLang's file of flags, which any flag here would override.
    if sets_any(args, &["--config"]) {
        return Settings::default();
    }
    let mut kept = settings.clone();
    let user = |flags: &[&str], vars: &[&str]| sets_any(args, flags) || vars.iter().any(|v| env(v));
    // The slots share the context, so a context or slot flag of the user's
    // decides both.
    if backend::llama_sets_slot_context(args, false)
        || user(
            &[],
            &[
                "LLAMA_ARG_CTX_SIZE",
                "LLAMA_ARG_N_PARALLEL",
                "LLAMA_ARG_KV_UNIFIED",
                "LLAMA_ARG_KV_UNIFIED_PER_SLOT",
            ],
        )
    {
        kept.parallel = None;
    }
    if user(&["-b", "--batch-size"], &["LLAMA_ARG_BATCH"]) {
        kept.batch = None;
    }
    if user(&["-ub", "--ubatch-size"], &["LLAMA_ARG_UBATCH"]) {
        kept.ubatch = None;
    }
    if user(
        &["-ctk", "--cache-type-k", "-ctv", "--cache-type-v"],
        &["LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"],
    ) {
        kept.kv_cache_type = None;
    }
    if user(TENSOR_PARALLEL_FLAGS, &[]) {
        kept.tensor_parallel = None;
    }
    // Half of a user's setup and half of a profile's is neither. A draft length
    // does not turn on what the profile found slower, though.
    let uses_draft = || {
        args.iter().any(|arg| is_draft_use(&flag_name(arg))) || env("LLAMA_ARG_SPEC_DRAFT_N_MAX")
    };
    if speculation_choice(args, env).is_some()
        || (kept.speculative != Some(Speculative::Off) && uses_draft())
    {
        kept.speculative = None;
    }
    kept
}

/// `length` is for a draft model that is there but not in `settings`; without
/// one the engine's own applies.
fn llama_args(settings: &Settings, draft_type: Option<&str>, length: Option<u32>) -> Vec<String> {
    let mut args = Vec::new();
    let mut set = |flag: &str, value: String| args.extend([flag.to_string(), value]);
    if let Some(n) = settings.batch {
        set("--batch-size", n.to_string());
    }
    if let Some(n) = settings.ubatch {
        set("--ubatch-size", n.to_string());
    }
    if let Some(kv) = settings.kv_cache_type {
        set("--cache-type-k", kv.as_str().into());
        set("--cache-type-v", kv.as_str().into());
    }
    let (kind, tokens) = match &settings.speculative {
        Some(Speculative::Off) => (None, None),
        Some(Speculative::Mtp { tokens }) => (Some("draft-mtp"), Some(*tokens)),
        Some(Speculative::Draft { tokens, .. }) => (draft_type, Some(*tokens)),
        // The bundled draft model.
        None => (draft_type, length),
    };
    if let Some(kind) = kind {
        set("--spec-type", kind.into());
    }
    if let Some(tokens) = tokens {
        set("--spec-draft-n-max", tokens.to_string());
    }
    if let Some(n) = settings.parallel {
        set("--parallel", n.to_string());
        // As with llama-server's own slot count, one agent may use the whole
        // context while the others are idle.
        args.push("--kv-unified".into());
    }
    args
}

/// `--spec-type` for a draft GGUF, from its header. `None` for a kind not
/// known here: without the flag llama-server decides from the file itself.
fn llama_draft_type(info: &crate::gguf::Info) -> Option<&'static str> {
    let has = |part: &str| info.tensor_names.iter().any(|name| name.contains(part));
    Some(match info.architecture() {
        Some("dflash") if info.u64("dflash.selector_rank").is_some() => "draft-dflash2",
        Some("dflash") => "draft-dflash",
        Some("dspark") => "draft-dspark",
        Some("eagle3") => "draft-eagle3",
        // A language model of its own. llama-server would load it and not
        // use it unless told to.
        _ if has("token_embd.") && !has(".nextn.") => "draft-simple",
        _ => return None,
    })
}

/// `block`, what the draft model predicts at once, is used where `settings`
/// say nothing of a draft model that is there: vLLM wants a number.
fn vllm_args(
    settings: &Settings,
    draft: Option<(&str, Option<&str>)>,
    block: Option<u32>,
) -> Vec<String> {
    let mut args = Vec::new();
    let mut set = |flag: &str, value: String| args.extend([flag.to_string(), value]);
    if let Some(n) = settings.tensor_parallel {
        set("--tensor-parallel-size", n.to_string());
    }
    let mut config = serde_json::json!({});
    let tokens = settings.speculative.as_ref().map(Speculative::tokens);
    if let Some(n) = tokens.or(block) {
        config["num_speculative_tokens"] = n.into();
    }
    match (&settings.speculative, draft) {
        (Some(Speculative::Mtp { .. }), _) => config["method"] = "mtp".into(),
        (Some(Speculative::Draft { .. }) | None, Some((path, method))) => {
            config["model"] = path.into();
            if let Some(method) = method {
                config["method"] = method.into();
            }
        }
        (Some(Speculative::Off | Speculative::Draft { .. }) | None, _) => return args,
    }
    set("--speculative-config", config.to_string());
    args
}

/// vLLM's name for a draft model's method where it would otherwise guess it
/// from the path; `None` where it reads it from the draft's config.
fn vllm_draft_method(config: &serde_json::Value) -> Option<&'static str> {
    config.get("dflash_config").map(|_| "dflash")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::KvCacheType;

    fn all() -> Settings {
        Settings {
            parallel: Some(8),
            batch: Some(4096),
            ubatch: Some(4096),
            kv_cache_type: Some(KvCacheType::Q8),
            speculative: Some(Speculative::Mtp { tokens: 2 }),
            tensor_parallel: Some(2),
        }
    }

    fn draft() -> Settings {
        Settings {
            speculative: Some(Speculative::Draft {
                reference: "hf.co/org/repo:dflash".into(),
                digest: crate::tune::tests::digest('b'),
                tokens: 6,
            }),
            ..Settings::default()
        }
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    #[test]
    fn settings_become_the_engines_own_flags() {
        assert_eq!(
            llama_args(&all(), None, Some(5)).join(" "),
            "--batch-size 4096 --ubatch-size 4096 --cache-type-k q8_0 --cache-type-v q8_0 \
             --spec-type draft-mtp --spec-draft-n-max 2 --parallel 8 --kv-unified"
        );
        assert_eq!(
            llama_args(&draft(), Some("draft-dflash2"), Some(5)).join(" "),
            "--spec-type draft-dflash2 --spec-draft-n-max 6"
        );
        assert_eq!(
            vllm_args(&all(), None, None).join(" "),
            "--tensor-parallel-size 2 \
             --speculative-config {\"num_speculative_tokens\":2,\"method\":\"mtp\"}"
        );
        assert_eq!(
            llama_args(&draft(), None, None).join(" "),
            "--spec-draft-n-max 6",
            "the engine chooses the kind"
        );
        assert!(llama_args(&Settings::default(), None, None).is_empty());
        assert!(vllm_args(&Settings::default(), None, None).is_empty());
    }

    #[test]
    fn a_draft_of_unknown_kind_is_left_to_the_engine() {
        let kind = |arch: &str, keys: &[(&str, u32)], tensors: &[&str]| {
            let strings = [("general.architecture", arch)];
            let bytes = crate::gguf::test_gguf_bytes_raw(keys, &strings, &[], tensors);
            llama_draft_type(&crate::gguf::read_info_bytes(&bytes).unwrap())
        };
        let head = &["blk.0.attn_q.weight"][..];
        let model = &["token_embd.weight", "blk.0.attn_q.weight"][..];
        let mtp = &["token_embd.weight", "blk.9.nextn.eh_proj.weight"][..];
        assert_eq!(kind("dflash", &[], head), Some("draft-dflash"));
        let ranked = [("dflash.selector_rank", 8)];
        assert_eq!(kind("dflash", &ranked, head), Some("draft-dflash2"));
        assert_eq!(kind("eagle3", &[], model), Some("draft-eagle3"));
        assert_eq!(kind("llama", &[], model), Some("draft-simple"));
        assert_eq!(kind("something-new", &[], head), None);
        assert_eq!(kind("llama", &[], mtp), None);
        assert_eq!(llama_draft_type(&Default::default()), None, "unreadable");
    }

    #[test]
    fn a_vllm_draft_names_its_directory_and_method() {
        let config = |method| {
            let args = vllm_args(&draft(), Some(("/draft", method)), None);
            serde_json::from_str::<serde_json::Value>(&args[1]).unwrap()
        };
        assert_eq!(
            config(Some("dflash")),
            serde_json::json!({"model": "/draft", "method": "dflash", "num_speculative_tokens": 6})
        );
        assert_eq!(
            config(None),
            serde_json::json!({"model": "/draft", "num_speculative_tokens": 6})
        );
        let method = |config| vllm_draft_method(&config);
        assert_eq!(
            method(serde_json::json!({"dflash_config": {"block_size": 16}})),
            Some("dflash")
        );
        assert_eq!(method(serde_json::json!({"model_type": "llama"})), None);
    }

    #[test]
    fn a_bundled_draft_gets_a_length_only_where_its_file_gives_one() {
        let default = Settings::default();
        assert_eq!(
            llama_args(&default, Some("draft-dflash"), Some(4)).join(" "),
            "--spec-type draft-dflash --spec-draft-n-max 4"
        );
        assert_eq!(
            llama_args(&default, Some("draft-eagle3"), None).join(" "),
            "--spec-type draft-eagle3"
        );
        let vllm = |block| {
            let args = vllm_args(&default, Some(("/draft", Some("dflash"))), block);
            assert_eq!(args[0], "--speculative-config");
            serde_json::from_str::<serde_json::Value>(&args[1]).unwrap()
        };
        assert_eq!(
            vllm(Some(15)),
            serde_json::json!({"model": "/draft", "method": "dflash", "num_speculative_tokens": 15})
        );
        assert_eq!(
            vllm(None),
            serde_json::json!({"model": "/draft", "method": "dflash"})
        );
        let off = Settings {
            speculative: Some(Speculative::Off),
            ..Settings::default()
        };
        off.validate(Engine::LlamaServer).unwrap();
        off.validate(Engine::Vllm).unwrap();
        assert!(llama_args(&off, None, None).is_empty());
        assert!(vllm_args(&off, None, None).is_empty());
    }

    #[test]
    fn the_users_word_on_bundled_drafts_is_on_off_or_nothing() {
        assert_eq!(bundled_draft_choice(None), None);
        assert_eq!(bundled_draft_choice(Some(" ")), None);
        assert_eq!(bundled_draft_choice(Some("off")), Some(false));
        assert_eq!(bundled_draft_choice(Some("on")), Some(true));
        let default = |user| {
            [Engine::LlamaServer, Engine::Vllm, Engine::Sglang]
                .map(|engine| bundled_draft_default(engine, user))
        };
        assert_eq!(default(None), [true, false, false]);
        assert_eq!(default(Some(true)), [true, true, false]);
        assert_eq!(default(Some(false)), [false; 3]);
    }

    /// Passes with `LLMMAN_BUNDLED_DRAFT` set, too.
    #[test]
    fn a_load_uses_the_bundled_draft_unless_it_failed_or_a_setting_says_no() {
        let length = |n| strings(&["--spec-draft-n-max", n]);
        for (arch, block, flag) in [
            ("dflash", Some(16), &["--spec-type", "draft-dflash"][..]),
            ("dflash", None, &["--spec-type", "draft-dflash"]),
            ("new", Some(16), &[]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let store = crate::storage::OciStore::open(dir.path().join("store")).unwrap();
            let context = dir.path().join("m");
            std::fs::create_dir(&context).unwrap();
            let gguf = crate::gguf::test_gguf_bytes_with(&[]);
            std::fs::write(context.join("m.gguf"), gguf).unwrap();
            let strings_of = [("general.architecture", arch)];
            let key = format!("{arch}.block_size");
            let keys: Vec<_> = block.iter().map(|n| (key.as_str(), *n)).collect();
            let draft =
                crate::gguf::test_gguf_bytes_raw(&keys, &strings_of, &[], &["blk.0.weight"]);
            std::fs::write(context.join("dflash-m.gguf"), draft).unwrap();
            let name = "example.invalid/m:v1";
            store
                .build(&context, name, &Default::default(), true)
                .unwrap();
            let digest = store.find(name).unwrap().digest;
            let load = Load {
                model_ref: name.into(),
                digest: digest.clone(),
                model: ModelPath::Gguf(context.join("m.gguf"), None),
                store_path: store.root().to_path_buf(),
                profiles: Profiles::at(dir.path().join("profiles")),
                cache_path: dir.path().join("cache"),
                ociman: None,
                llama_server: None,
                llama_pin: LlamaPin::Default,
                vllm_version: None,
                vllm_image: None,
                sglang_version: None,
                user_parallel: false,
                user_kv_cache_type: false,
            };
            let attempt = |bundled_draft| Attempt {
                profile: true,
                bundled_draft,
            };
            let tuned = |speculative, bundled_draft| {
                let settings = Settings {
                    speculative: Some(speculative),
                    ..Settings::default()
                };
                load.tuned(Engine::LlamaServer, settings, false, attempt(bundled_draft))
                    .unwrap()
            };
            let default = load.settings(attempt(true)).unwrap();
            assert_eq!(default.is_some(), uses_bundled_draft(Engine::LlamaServer));
            if let Some(default) = default {
                assert!(default.is_draft_by_default() && default.draft().is_some());
                let mut expected = strings(flag);
                // The engine decides on a kind that is not known here.
                if arch == "dflash" && block.is_some() {
                    expected.extend(length("4"));
                }
                assert_eq!(default.args, expected, "{arch} {block:?}");
            }
            assert_eq!(load.settings(attempt(false)).unwrap(), None);
            let off = tuned(Speculative::Off, true);
            assert!(off.draft().is_none() && !off.bundled_draft && off.args.is_empty());
            // A profile that names it has it even in a load that gave up on the default.
            let named = Speculative::Draft {
                reference: name.into(),
                digest,
                tokens: 6,
            };
            let named = tuned(named, false);
            assert!(named.bundled_draft && !named.is_draft_by_default());
            assert_eq!(named.args, [strings(flag), length("6")].concat());
        }
    }

    #[test]
    fn a_users_flag_or_variable_beats_the_profile() {
        let none = |_: &str| false;
        assert_eq!(without_user_flags(&all(), &[], none), all());
        type Drop = fn(&mut Settings);
        let cases: &[(&[&str], Drop)] = &[
            (&["-np", "2"], |s| s.parallel = None),
            (&["--ctx-size=8192"], |s| s.parallel = None),
            (&["-b", "512"], |s| s.batch = None),
            (&["--ubatch-size", "512"], |s| s.ubatch = None),
            (&["-ctk", "f16"], |s| s.kv_cache_type = None),
            (&["--spec-type", "none"], |s| s.speculative = None),
            (&["-sc", "{}"], |s| s.speculative = None),
            (&["--hf-repo-draft", "a/b"], |s| s.speculative = None),
            (&["--spec-draft-n-max", "6"], |s| s.speculative = None),
            (&["--gpu-layers-draft=0"], |s| s.speculative = None),
            (&["-ctkd", "q8_0"], |s| s.speculative = None),
            (&["--config", "mine.yaml"], |s| *s = Settings::default()),
            (&["--alias=--draft", "draft"], |_| {}),
            (&["--speculative-config.method", "mtp"], |s| {
                s.speculative = None
            }),
            (&["--tensor_parallel_size=4"], |s| s.tensor_parallel = None),
            (&["--tp", "4"], |s| s.tensor_parallel = None),
            (&["--temp", "0"], |_| {}),
        ];
        for (args, change) in cases {
            let mut expected = all();
            change(&mut expected);
            assert_eq!(
                without_user_flags(&all(), &strings(args), none),
                expected,
                "{args:?}"
            );
        }
        let kept = without_user_flags(&all(), &[], |v| {
            v == "LLAMA_ARG_UBATCH" || v == "LLAMA_ARG_SPEC_TYPE"
        });
        assert_eq!((kept.ubatch, kept.speculative), (None, None));
        assert_eq!(kept.batch, Some(4096));
    }

    #[test]
    fn only_a_choice_of_draft_or_kind_replaces_the_bundled_draft() {
        let none = |_: &str| false;
        let off = Settings {
            speculative: Some(Speculative::Off),
            ..Settings::default()
        };
        for (args, choice) in [
            (&[][..], None),
            (&["--spec-draft-n-max", "6"], None),
            (&["--spec_draft_n_max=6"], None),
            (&["--spec-draft-n-min", "2", "--draft-p-min", "0.5"], None),
            (&["--spec-draft-p-split", "0.2"], None),
            (&["--no-spec-draft-backend-sampling"], None),
            (&["-ngld", "0", "-devd", "none"], None),
            (&["--gpu-layers-draft=0", "-ctkd", "q8_0"], None),
            (&["--alias=--spec-type", "draft"], None),
            (&["-md", "d.gguf"], Some("-md")),
            (&["--model-draft", "d.gguf"], Some("--model-draft")),
            (&["--spec_draft_model=d"], Some("--spec-draft-model")),
            (&["-hfd", "a/b"], Some("-hfd")),
            (&["--spec-draft-hf", "a/b"], Some("--spec-draft-hf")),
            (&["--hf-repo-draft", "a/b"], Some("--hf-repo-draft")),
            (
                &["--spec-draft-n-max", "6", "--spec-type", "none"],
                Some("--spec-type"),
            ),
            (&["--spec-default"], Some("--spec-default")),
            (
                &["--spec-ngram-mod-n-max", "64"],
                Some("--spec-ngram-mod-n-max"),
            ),
            (&["-sc", "{}"], Some("-sc")),
            (
                &["--speculative-config.draft_tensor_parallel_size", "1"],
                Some("--speculative-config.draft-tensor-parallel-size"),
            ),
            (&["--config", "mine.yaml"], Some("--config")),
        ] {
            let args = strings(args);
            assert_eq!(
                speculation_choice(&args, none).as_deref(),
                choice,
                "{args:?}"
            );
            // A profile without speculative decoding stays so, too.
            let kept = without_user_flags(&off, &args, none).speculative;
            assert_eq!(kept.is_some(), choice.is_none(), "{args:?}");
        }
        assert_eq!(
            speculation_choice(&[], |v| v == "LLAMA_ARG_SPEC_TYPE").as_deref(),
            Some("LLAMA_ARG_SPEC_TYPE")
        );
        let length: fn(&str) -> bool = |v| v == "LLAMA_ARG_SPEC_DRAFT_N_MAX";
        assert_eq!(speculation_choice(&[], length), None);
        // Containers get it too.
        assert!(backend::LLAMA_CPP_ENV_PASSTHROUGH_VARS.contains(&"LLAMA_ARG_SPEC_DRAFT_N_MAX"));
        assert_eq!(without_user_flags(&off, &[], length), off);
        assert_eq!(without_user_flags(&all(), &[], length).speculative, None);
    }

    #[tokio::test]
    async fn a_private_server_ends_with_the_pipe_and_no_other_does() {
        use futures::FutureExt;
        closed(Some(std::io::empty())).await;
        assert!(closed(None::<std::io::Empty>).now_or_never().is_none());
    }

    #[test]
    fn versions_are_read_from_any_of_the_engines_outputs() {
        assert_eq!(
            version_line("\nload_backend: loaded CPU\nversion: 1.2.0 (abc1234)\nbuilt with cc\n")
                .as_deref(),
            Some("version: 1.2.0 (abc1234)")
        );
        assert_eq!(
            version_line("WARNING something\n0.33.0\n").as_deref(),
            Some("0.33.0")
        );
        assert_eq!(
            version_line("sglang version: 0.5.19\n").as_deref(),
            Some("sglang version: 0.5.19")
        );
        assert_eq!(version_line("usage: engine\n"), None);
    }

    #[test]
    fn heads_are_found_in_a_multimodal_config_too() {
        let heads = |config| attention_heads(&config);
        assert_eq!(
            heads(serde_json::json!({"num_attention_heads": 32})),
            Some(32)
        );
        assert_eq!(
            heads(serde_json::json!({"text_config": {"num_attention_heads": 16}})),
            Some(16)
        );
        assert_eq!(heads(serde_json::Value::Null), None);
        assert_eq!(tensor_parallel_sizes(5, 32), [2, 4]);
        assert!(tensor_parallel_sizes(1, 32).is_empty());
    }
}
