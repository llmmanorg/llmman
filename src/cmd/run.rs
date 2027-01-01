//! `llmman run` — interactive chat or one-shot prompt.
//!
//! The interactive prompt is in `prompt`, its history in `history` and what
//! the flags and `/set` share in `settings`.
//!
//! Streamed responses are ported from ollama's `cmd/cmd.go`
//! (`generate`/`chat`, `displayResponse`, `thinkingOutputOpeningText`/
//! `...ClosingText`): word-wrapped at the terminal width, "Thinking..."
//! in dim grey/bold ANSI, sent over an async reqwest client racing
//! `tokio::signal::ctrl_c()` so Ctrl-C cancels only the in-flight turn
//! (mirrors ollama's `context.WithCancel` + `signal.Notify`) instead of
//! killing the process. The terminal is in raw mode only while a line is
//! edited, so Ctrl-C during a response is a real SIGINT.
//!
//! Image attachments are ported from ollama's `cmd/interactive.go`: when
//! `/api/show` reports `vision`, image/audio paths in the prompt are
//! read, base64-encoded onto the message's `images`, and removed from
//! the text.

use std::io::{self, IsTerminal, Read, Seek, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::Context;
use base64::Engine as _;
use clap::Args;
use futures::TryStreamExt;
use indicatif::ProgressBar;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncBufReadExt;

use crate::daemon;
use crate::wire::types::OllamaMetrics;

mod decide;
mod history;
mod piped;
mod prompt;
mod settings;

use settings::Settings;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Model to chat with, such as `qwen3.5:0.8b`,
    /// `hf.co/unsloth/Qwen3.5-0.8B-GGUF:latest`, an absolute local model
    /// directory, or a provider's model id under `--provider`.
    #[arg(value_name = "MODEL")]
    pub model: String,
    #[command(flatten)]
    pub hf_token: super::hf_token::HfTokenArgs,
    /// Chat with MODEL at this hosted provider (openai, anthropic,
    /// openrouter, …) instead of locally. The request still goes through
    /// `llmman serve`, which forwards it upstream; MODEL is the
    /// provider's own model id. See `llmman providers`.
    #[arg(long, short = 'p', value_name = "PROVIDER")]
    pub provider: Option<String>,
    /// Send requests too large for the local MODEL to this provider
    /// instead (openai, anthropic, openrouter, ...). Needs
    /// --overflow-model; not combinable with --provider.
    #[arg(long, value_name = "PROVIDER")]
    pub overflow_provider: Option<String>,
    /// The --overflow-provider model that serves requests too large for
    /// the local MODEL. Everything that fits stays on this machine.
    #[arg(long, value_name = "MODEL")]
    pub overflow_model: Option<String>,
    /// Turn a reasoning model's thinking on (`--think true`) or off
    /// (`--think false`). The model decides by default.
    // Sent as Ollama's top-level `think` field; see
    // cmd::serve::types::think_to_chat_template_kwargs.
    #[arg(long)]
    pub think: Option<bool>,
    /// Model variant, as opencode's `run --variant`: `none`, `thinking`
    /// or a level (see `llmman show`). Sent as `think`.
    #[arg(long, value_name = "VARIANT", conflicts_with = "think", value_parser = variant_parser())]
    pub variant: Option<String>,
    /// Stop each reply after this many tokens. No limit by default.
    // Sent as `options.num_predict`, Ollama's name for llama-server's
    // `max_tokens` (see opt_u32 in cmd::serve::ollama). It also ends a reply
    // that loops without a stop token, which qwen3.5:0.8b did even with
    // `--think false` and a repeat_penalty.
    #[arg(long)]
    pub num_predict: Option<u32>,
    /// Do not wrap long lines at the width of the terminal.
    #[arg(long)]
    pub nowordwrap: bool,
    /// Image generation models only (see `crate::imagegen`): output
    /// width in pixels. Hidden, like ollama's own image flags.
    #[arg(long, hide = true, default_value_t = 0)]
    pub width: u32,
    /// Image generation models only: output height in pixels.
    #[arg(long, hide = true, default_value_t = 0)]
    pub height: u32,
    /// Image generation models only: denoising steps (0 = model default).
    #[arg(long, hide = true, default_value_t = 0)]
    pub steps: u32,
    /// Image generation models only: random seed.
    #[arg(long, hide = true)]
    pub seed: Option<u32>,
    /// Image generation models only: guidance scale (>1 enables --negative).
    #[arg(long, hide = true, default_value_t = 0.0)]
    pub cfg_scale: f32,
    /// Image generation models only: negative prompt.
    #[arg(long, hide = true, default_value = "")]
    pub negative: String,
    /// Media generation models only: generate a video (mp4) instead of
    /// an image.
    #[arg(long, hide = true, conflicts_with = "audio")]
    pub video: bool,
    /// Media generation models only: generate audio (wav) instead of an
    /// image.
    #[arg(long, hide = true)]
    pub audio: bool,
    /// Media generation models only: length of a --video / --audio clip.
    #[arg(long, hide = true, default_value_t = 0.0)]
    pub seconds: f32,
    /// Media generation models only: a reference image (PNG/JPEG) for an
    /// image edit (repeat for several), or the conditioning image of
    /// image-to-video or an action run's first frame.
    #[arg(long, hide = true, value_name = "PATH")]
    pub image: Vec<std::path::PathBuf>,
    /// Media generation models only: the conditioning video of a
    /// video-to-video or action run.
    #[arg(long, hide = true, value_name = "PATH")]
    pub input_video: Option<std::path::PathBuf>,
    /// Video-to-video: latent frames kept from --input-video (default 0,1).
    #[arg(long, hide = true, value_name = "IDX,IDX", default_value = "")]
    pub condition_frames: String,
    /// Video-to-video: take the conditioning frames from the end of the clip.
    #[arg(long, hide = true)]
    pub condition_keep_last: bool,
    /// Cosmos3 action run: forward_dynamics, inverse_dynamics or policy.
    #[arg(long, hide = true, value_name = "MODE")]
    pub action_mode: Option<String>,
    /// Cosmos3 action run: embodiment domain (bridge_orig_lerobot, av, ...).
    #[arg(long, hide = true, default_value = "")]
    pub action_domain: String,
    /// Cosmos3 action run: JSON file with the [T][D] actions (forward dynamics).
    #[arg(long, hide = true, value_name = "PATH")]
    pub actions: Option<std::path::PathBuf>,
    /// Cosmos3 action run: action transitions in the chunk.
    #[arg(long, hide = true, default_value_t = 0)]
    pub action_chunk: u32,
    /// Cosmos3 action run: conditioning canvas tier (256, 480, 704, 720).
    #[arg(long, hide = true, default_value_t = 480)]
    pub action_tier: u32,
    /// Cosmos3 action run: camera viewpoint (ego_view, third_person_view, ...).
    #[arg(long, hide = true, default_value = "ego_view")]
    pub action_view: String,
    /// Media generation models only: frames per second of the clip.
    #[arg(long, hide = true, default_value_t = 0.0)]
    pub fps: f32,
    /// Cosmos3: scheduler flow shift (the reference action runs use 10).
    #[arg(long, hide = true)]
    pub flow_shift: Option<f32>,
    /// How long the model stays loaded after the last request, as a
    /// duration (`5m`) or seconds: `0` unloads it at once, a negative value
    /// keeps it loaded. Defaults to the daemon's `LLMMAN_KEEP_ALIVE`.
    #[arg(long, value_name = "DURATION", allow_hyphen_values = true)]
    pub keepalive: Option<String>,
    /// Decision models only: `--ask`, with `--choice` and `--level`.
    #[command(flatten)]
    pub ask: decide::Asked,
    /// The format of the reply: `json`, or a JSON schema it must match.
    /// Sent as `format`. For a decision model, `json` prints the whole
    /// response.
    #[arg(long, value_name = "json|SCHEMA", value_parser = settings::parse_format)]
    pub format: Option<serde_json::Value>,
    /// Print the timings the reply carries to stderr.
    #[arg(long)]
    pub verbose: bool,
    /// Do not print the model's thinking; it still thinks (see --think).
    #[arg(long)]
    pub hidethinking: bool,
    #[arg(
        value_name = "PROMPT",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    pub prompt: Vec<String>,
}

/// Every word `--variant` takes, here and on `launch`.
pub(crate) fn variants() -> impl Iterator<Item = &'static str> {
    let levels = crate::chat_template::EFFORT_LEVELS.iter().copied();
    ["none", "thinking"].into_iter().chain(levels)
}

/// Every `--variant`, here and on `launch`.
pub(crate) fn variant_parser() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(variants())
}

/// Ollama's `think`: a switch or a reasoning level.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
enum Think {
    Switch(bool),
    Level(String),
}

impl Think {
    /// `--variant`, else `--think`; clap rejects both.
    fn from_args(args: &RunArgs) -> Option<Self> {
        match args.variant.as_deref() {
            Some(variant) => Some(Self::from_variant(variant)),
            None => args.think.map(Think::Switch),
        }
    }

    /// One of [`variants`].
    fn from_variant(variant: &str) -> Self {
        match variant {
            "none" => Think::Switch(false),
            "thinking" => Think::Switch(true),
            level => Think::Level(level.to_string()),
        }
    }
}

/// What every request of a run is sent and shown with.
#[derive(Debug, Clone)]
struct ChatOptions<'a> {
    /// What `/set` can change.
    settings: Settings,
    /// `--hidethinking`.
    hide_thinking: bool,
    /// Inverse of `RunArgs::nowordwrap`, matching ollama's
    /// `runOptions.WordWrap` (defaults `true`).
    word_wrap: bool,
    /// Provider key to send with every request under `--provider` (see
    /// `provider_model`), `None` for a local model. Applied as a default
    /// header, not a body field — see `chat_client`.
    api_key: Option<&'a str>,
    /// Ollama's `runOptions.MultiModal`, from `/api/show`'s capabilities:
    /// only then is a prompt scanned for image paths.
    multimodal: bool,
    /// `--keepalive`.
    keep_alive: Option<&'a str>,
}

pub fn run(args: &RunArgs) -> anyhow::Result<()> {
    let provider = crate::providers::provider_flag(args.provider.as_deref())?;
    let overflow = crate::hybrid::overflow_flags(
        args.overflow_provider.as_deref(),
        args.overflow_model.as_deref(),
        provider,
    )?;
    let prompt = args.prompt.join(" ");
    check_keepalive(args.keepalive.as_deref())?;

    // The daemon resolves this again for each /api/chat request, a no-op.
    //
    // Not applied under `--provider`: that MODEL names a model on someone
    // else's servers, so no shortname aliasing, tag defaulting, store
    // lookup or pull applies — the same call ensure_model makes
    // server-side. Resolved before the daemon starts, so a malformed
    // local reference still fails without one.
    let route = match provider {
        Some(provider) => Route::Provider(provider),
        None => Route::Local(crate::cmd::local_model(&args.model)?),
    };

    // Starts `llmman serve` detached, left running indefinitely, if one
    // isn't already reachable — the same shared helper pull/push/launch
    // use (see daemon::ensure_server's doc comment for why stdio is
    // redirected there: without it, this command would hang forever
    // waiting for the (never-exiting) daemon's inherited stdout/stderr
    // pipes to close). No preload model is passed: the resulting daemon
    // is a plain `llmman serve` with no model argument, so it's shared
    // cleanly across every future `run`/`pull`/`push`/`launch` in this
    // session rather than looking like it's dedicated to whatever model
    // happened to start it first.
    //
    // A provider-routed model has nothing to preload or pull, but needs
    // the daemon sooner still: it owns the catalog `provider_model`
    // validates against, and it forwards the chat upstream.
    crate::daemon::ensure_server("")?;

    // Mirrors ollama's RunHandler: interactive needs *both* ends of the
    // terminal, not just stdin — otherwise a redirected stdout still gets
    // raw-moded and starts emitting ANSI escapes into it.
    let interactive = prompt.is_empty() && io::stdin().is_terminal() && io::stdout().is_terminal();

    let (model, api_key, multimodal) = match route {
        Route::Provider(provider) => {
            decide::reject_questions(args)?;
            // No pull takes the token here, and it must not become the chat.
            args.hf_token
                .consume_piped_stdin(io::stdin(), io::stdin().is_terminal())?;
            let (model, key) = provider_model(provider, &args.model)?;
            // /api/show has no capabilities for a provider-routed model.
            (model, key, false)
        }
        Route::Local(model) => {
            // Only llmman resolves a bare name to a registry reference; an
            // Ollama knows the name as typed.
            let model = if crate::daemon::server_is_foreign() {
                args.model.clone()
            } else {
                model
            };
            // Fail fast on a bad/unresolvable reference — mirrors ollama's
            // RunHandler, which resolves (Show, falling back to Pull) the
            // model before ever showing its interactive prompt. Without
            // this, an error like an invalid `hf.co/...` reference wouldn't
            // surface until the first message was submitted to /api/chat,
            // well after the `> ` prompt had already been shown and read
            // from. The same Show also answers ollama's `opts.MultiModal`.
            let info = args.hf_token.ensure_pulled(&model, overflow.is_some())?;
            // A decision model answers questions instead of chatting.
            if info.decision() {
                return decide::run(&model, args, info.multimodal(), interactive);
            }
            decide::reject_questions(args)?;
            // An image generation model has no chat at all: every prompt
            // is a picture (ollama's `CapabilityImage` branch of
            // RunHandler, before it dropped image generation).
            if info.image() {
                anyhow::ensure!(
                    args.format.is_none() && !args.verbose,
                    "{} generates images, so --format and --verbose don't apply to it",
                    args.model
                );
                let opts = crate::imagegen::ImageOptions {
                    media: if args.video {
                        crate::imagegen::Media::Video
                    } else if args.audio {
                        crate::imagegen::Media::Audio
                    } else {
                        crate::imagegen::Media::Image
                    },
                    width: args.width,
                    height: args.height,
                    steps: args.steps,
                    seed: args.seed,
                    cfg_scale: args.cfg_scale,
                    negative: args.negative.clone(),
                    seconds: args.seconds,
                    fps: args.fps,
                    flow_shift: args.flow_shift,
                    images: args.image.clone(),
                    input_video: args.input_video.clone(),
                    condition_frames: args.condition_frames.clone(),
                    condition_keep_last: args.condition_keep_last,
                    action: args
                        .action_mode
                        .as_ref()
                        .map(|mode| crate::imagegen::ActionOptions {
                            mode: mode.clone(),
                            domain: args.action_domain.clone(),
                            actions: args.actions.clone(),
                            chunk: args.action_chunk,
                            tier: args.action_tier,
                            view: args.action_view.clone(),
                        }),
                };
                let prompt = if interactive {
                    prompt
                } else {
                    let piped = piped::text(!prompt.is_empty())?;
                    piped::join(&piped, prompt)
                };
                return crate::imagegen::run(&model, &prompt, interactive, opts);
            }
            let multimodal = info.multimodal();
            match overflow {
                // The hosted half is validated and keyed as a bare
                // --provider model is, then paired with the local model.
                Some((provider, hosted)) => {
                    let (remote, key) = provider_model(provider, hosted)?;
                    (
                        crate::hybrid::pair_with_local(&model, &remote)?,
                        key,
                        multimodal,
                    )
                }
                None => (model, None, multimodal),
            }
        }
    };

    let opts = ChatOptions {
        settings: Settings::from_args(args),
        hide_thinking: args.hidethinking,
        word_wrap: !args.nowordwrap,
        api_key: api_key.as_deref(),
        multimodal,
        keep_alive: args.keepalive.as_deref(),
    };

    if interactive {
        prompt::run(&model, &mut Chat::new(&model, opts)?)
    } else {
        let piped = piped::text(!prompt.is_empty())?;
        // Without a prompt, what is piped is the prompt.
        let (piped, prompt) = if prompt.is_empty() {
            (String::new(), piped)
        } else {
            (piped, prompt)
        };
        if !prompt.is_empty() {
            // One-shot "conversation" over /api/chat, same helper as
            // interactive mode. A fresh tokio runtime, not
            // reqwest::blocking, so Ctrl-C can race the response via
            // `tokio::select!` in `chat_submit` — see that fn's doc comment.
            let rt = tokio::runtime::Runtime::new().context("start tokio runtime")?;
            let client = chat_client(opts.api_key)?;
            chat_submit(&rt, &client, &model, &mut Vec::new(), &piped, prompt, &opts)?;
        }
        Ok(())
    }
}

/// Fails on a `--keepalive` the daemon could not read; it would quietly
/// take its default.
fn check_keepalive(keepalive: Option<&str>) -> anyhow::Result<()> {
    if let Some(keepalive) = keepalive {
        anyhow::ensure!(
            crate::cmd::serve::parse_keep_alive_str(keepalive).is_some(),
            "invalid --keepalive {keepalive:?}: want a duration such as 5m, or seconds"
        );
    }
    Ok(())
}

/// Where this chat goes: a local reference, already resolved (see `run`),
/// or a provider id `provider_model` still has to validate.
enum Route<'a> {
    Local(String),
    Provider(&'a str),
}

/// Validates `--provider`/MODEL against the daemon's catalog, returning
/// the reference the daemon routes on (see
/// [`crate::providers::REMOTE_PREFIX`]) and the key to send with each
/// request, if this shell has one.
///
/// Mirrors `cmd::launch`'s `resolve_provider_model` minus the
/// integrations: the key travels per request in an `Authorization` header
/// (see `client_api_key` in cmd::serve), never to disk.
fn provider_model(provider: &str, model: &str) -> anyhow::Result<(String, Option<String>)> {
    // Same rule as `launch --provider` (see check_provider_supported in
    // cmd::launch): a key sent to a daemon elsewhere on the network over
    // plain http would cross it in cleartext. A wildcard bind is fine —
    // that hop is still loopback — and so is an `https://` LLMMAN_HOST.
    anyhow::ensure!(
        crate::daemon::connects_securely(),
        "--provider needs a local llmman serve, or one over TLS: LLMMAN_HOST points at {}, \
         and the provider key would cross the network in cleartext.\n\
         Export the key where that daemon runs, and run llmman there.",
        crate::daemon::server()
    );

    let model = model.trim();
    let entry = daemon::provider(provider, Some(model).filter(|m| !m.is_empty()))?;
    anyhow::ensure!(
        !model.is_empty(),
        "--provider {provider} also needs a model\n\n{}",
        crate::providers::example_models(&entry.name, &entry.model_ids())
    );

    entry.warn_unlisted(model);

    // Naming where the missing key goes beats a 401 mid-conversation —
    // unless the daemon has one of its own, or the provider takes none.
    let key = entry.client_key();
    anyhow::ensure!(
        key.is_some() || entry.daemon_key_usable() || entry.key_optional,
        "no API key for {} — {}",
        entry.name,
        entry.key_hint()
    );
    Ok((crate::providers::format_remote_ref(provider, model), key))
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Msg {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
    /// Ollama's `api.Message.Images`: standard base64, one per image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    images: Option<Vec<String>>,
}

impl Msg {
    fn text(role: &str, content: String) -> Self {
        Self {
            role: role.into(),
            content,
            thinking: None,
            images: None,
        }
    }
}

/// Async, not `reqwest::blocking`, so a chat turn's response can be raced
/// against `tokio::signal::ctrl_c()` in `chat_submit` — no `.timeout()`
/// needed either, unlike the blocking client's own 30s default.
///
/// A `--provider` key rides along as a default header for `client_api_key`
/// in cmd::serve to read: `Authorization: Bearer`, or `x-api-key` when
/// the daemon's own key already occupies the bearer, so both arrive.
fn chat_client(api_key: Option<&str>) -> anyhow::Result<Client> {
    let mut headers = crate::auth::client_headers()?;
    if let Some(key) = api_key {
        if headers.contains_key(reqwest::header::AUTHORIZATION) {
            let mut value = reqwest::header::HeaderValue::from_str(key)
                .context("provider API key is not a valid HTTP header value")?;
            value.set_sensitive(true);
            headers.insert("x-api-key", value);
        } else {
            headers.insert(reqwest::header::AUTHORIZATION, crate::auth::bearer(key)?);
        }
    }
    // No redirects: reqwest drops `Authorization` across origins but not
    // `x-api-key`, and the daemon never redirects anyway.
    crate::daemon::async_client_builder()?
        .default_headers(headers)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .context("build http client")
}

#[derive(Serialize)]
struct ChatReq<'a> {
    model: &'a str,
    messages: Vec<&'a Msg>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<&'a Think>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    options: &'a serde_json::Map<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<Msg>,
    #[serde(default)]
    done: bool,
}

// ---------------------------------------------------------------------------
// Image attachments — ported from ollama's cmd/interactive.go
// ---------------------------------------------------------------------------

/// Ollama's `normalizeFilePath`: undoes shell escaping from a drag-and-drop
/// (`My\ Photo.jpg` → `My Photo.jpg`). Same table and order as its
/// `strings.NewReplacer`.
fn normalize_file_path(fp: &str) -> String {
    const PAIRS: &[(&str, &str)] = &[
        ("\\ ", " "),
        ("\\(", "("),
        ("\\)", ")"),
        ("\\[", "["),
        ("\\]", "]"),
        ("\\{", "{"),
        ("\\}", "}"),
        ("\\$", "$"),
        ("\\&", "&"),
        ("\\;", ";"),
        ("\\'", "'"),
        ("\\\\", "\\"),
        ("\\*", "*"),
        ("\\?", "?"),
        ("\\~", "~"),
    ];
    let mut out = String::with_capacity(fp.len());
    let mut rest = fp;
    'outer: while !rest.is_empty() {
        for (from, to) in PAIRS {
            if let Some(tail) = rest.strip_prefix(from) {
                out.push_str(to);
                rest = tail;
                continue 'outer;
            }
        }
        let ch = rest.chars().next().expect("non-empty");
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    out
}

/// Ollama's `extractFileNames`, regex verbatim. Over-matches on purpose;
/// `extract_file_data` drops anything that isn't a real file.
fn extract_file_names(input: &str) -> Vec<&str> {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(r"(?:[a-zA-Z]:)?(?:\./|/|\\)[\S\\ ]+?\.(?i:jpg|jpeg|png|webp|wav)\b")
            .expect("valid regex")
    });
    re.find_iter(input).map(|m| m.as_str()).collect()
}

/// Ollama's `extractFileData`: base64-encodes every existing image/audio
/// file named in `input` and strips the paths (and surrounding single
/// quotes) from the text. A missing path is left in place; an existing
/// file of an unsupported type is an error.
fn extract_file_data(input: &str) -> anyhow::Result<(String, Vec<String>)> {
    let (text, files) = extract_files(input)?;
    let engine = base64::engine::general_purpose::STANDARD;
    Ok((text, files.iter().map(|f| engine.encode(&f.data)).collect()))
}

/// A file [`extract_files`] read: its sniffed MIME type and bytes.
struct MediaFile {
    content_type: &'static str,
    data: Vec<u8>,
}

/// [`extract_file_data`] before the encoding: a decision model also wants
/// the type, for a data URL.
fn extract_files(input: &str) -> anyhow::Result<(String, Vec<MediaFile>)> {
    let mut out = input.to_string();
    let mut files = Vec::new();

    for fp in extract_file_names(input) {
        let nfp = normalize_file_path(fp);
        let data = match get_image_data(&nfp) {
            Ok(data) => data,
            // The last two: text that cannot be a path, such as a long line
            // of a piped page.
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound
                        | io::ErrorKind::NotADirectory
                        | io::ErrorKind::InvalidFilename
                ) =>
            {
                continue
            }
            Err(e) => {
                eprintln!("Couldn't process file: {:?}", e.to_string());
                return Err(e.into());
            }
        };
        let ext = Path::new(&nfp)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "wav" => eprintln!("Added audio '{nfp}'"),
            _ => eprintln!("Added image '{nfp}'"),
        }
        out = out.replace(&format!("'{nfp}'"), "");
        out = out.replace(&format!("'{fp}'"), "");
        out = out.replace(fp, "");
        files.push(MediaFile {
            content_type: detect_content_type(&data),
            data,
        });
    }
    Ok((out.trim().to_string(), files))
}

/// Ollama's `getImageData`: sniff the first 512 bytes, cap at 100MB, then
/// read exactly the stat'd size (its `io.ReadFull` into a sized buffer).
fn get_image_data(file_path: &str) -> io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(file_path)?;

    let mut buf = [0u8; 512];
    if file.read(&mut buf)? == 0 {
        // Go's Read on an empty file is io.EOF: an error, not a skip.
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF"));
    }

    let content_type = detect_content_type(&buf);
    const ALLOWED: &[&str] = &[
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "audio/wave",
    ];
    if !ALLOWED.contains(&content_type) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid file type: {content_type}"),
        ));
    }

    let size = file.metadata()?.len();
    const MAX_SIZE: u64 = 100 * 1024 * 1024;
    if size > MAX_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file size exceeds maximum limit (100MB)",
        ));
    }

    let mut data = Vec::with_capacity(size as usize);
    file.seek(io::SeekFrom::Start(0))?;
    file.take(size).read_to_end(&mut data)?;
    if data.len() as u64 != size {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "unexpected EOF",
        ));
    }
    Ok(data)
}

/// The cases of Go's `http.DetectContentType` that `get_image_data` can
/// accept; everything else is the sniffer's `application/octet-stream`.
fn detect_content_type(data: &[u8]) -> &'static str {
    fn masked(data: &[u8], mask: &[u8], pat: &[u8]) -> bool {
        data.len() >= pat.len()
            && data
                .iter()
                .zip(mask)
                .zip(pat)
                .all(|((d, m), p)| d & m == *p)
    }
    if data.starts_with(b"\xFF\xD8\xFF") {
        "image/jpeg"
    } else if data.starts_with(b"\x89PNG\x0D\x0A\x1A\x0A") {
        "image/png"
    } else if masked(
        data,
        b"\xFF\xFF\xFF\xFF\x00\x00\x00\x00\xFF\xFF\xFF\xFF\xFF\xFF",
        b"RIFF\x00\x00\x00\x00WEBPVP",
    ) {
        "image/webp"
    } else if masked(
        data,
        b"\xFF\xFF\xFF\xFF\x00\x00\x00\x00\xFF\xFF\xFF\xFF",
        b"RIFF\x00\x00\x00\x00WAVE",
    ) {
        "audio/wave"
    } else {
        "application/octet-stream"
    }
}

// ---------------------------------------------------------------------------
// Terminal rendering — ported from ollama's cmd.go (displayResponse,
// thinkingOutputOpeningText/ClosingText): the "Thinking..." block is the
// one place `ollama run` colors anything.
// ---------------------------------------------------------------------------

/// ollama's readline.ColorGrey/ColorBold/ColorDefault (readline/types.go).
const COLOR_GREY: &str = "\x1b[38;5;245m";
const COLOR_BOLD: &str = "\x1b[1m";
const COLOR_DEFAULT: &str = "\x1b[0m";

/// Mirrors ollama's `thinkingOutputOpeningText`. Ends re-applying grey
/// (not a full reset) so the streamed thinking text after it can rely on
/// that still-active SGR state instead of coloring itself.
fn thinking_opening_text(plain: bool) -> String {
    let text = "Thinking...\n";
    if plain {
        text.to_string()
    } else {
        format!("{COLOR_GREY}{COLOR_BOLD}{text}{COLOR_DEFAULT}{COLOR_GREY}")
    }
}

/// Mirrors ollama's `thinkingOutputClosingText` — a full reset this time.
fn thinking_closing_text(plain: bool) -> String {
    let text = "...done thinking.\n\n";
    if plain {
        text.to_string()
    } else {
        format!("{COLOR_GREY}{COLOR_BOLD}{text}{COLOR_DEFAULT}")
    }
}

/// Mirrors ollama's `displayResponseState`.
#[derive(Default)]
struct WrapState {
    line_length: usize,
    word_buffer: String,
}

/// Terminal width, falling back to 80 like ollama's `displayResponse`
/// does when `term.GetSize` fails (e.g. not a real terminal).
fn term_width() -> usize {
    crate::fmt::terminal_cols(1).map_or(80, usize::from)
}

/// Pure computation half of `wrap_write`, split out so it's testable
/// without a real terminal. Direct port of ollama's `displayResponse`:
/// track the current word, and once a line would overflow, backtrack to
/// its start, clear to end of line, and continue on the next one. Every
/// char counts as one column (no `runewidth`-style CJK width handling).
fn wrap_chunk(content: &str, wrap: bool, width: usize, state: &mut WrapState) -> String {
    let mut out = String::new();
    if wrap && width >= 10 {
        for ch in content.chars() {
            if state.line_length + 1 > width - 5 {
                if state.word_buffer.chars().count() > width - 10 {
                    out.push_str(&state.word_buffer);
                    out.push(ch);
                    state.word_buffer.clear();
                    state.line_length = 0;
                    continue;
                }
                let a = state.word_buffer.chars().count();
                if a > 0 {
                    out.push_str(&format!("\x1b[{a}D"));
                }
                out.push_str("\x1b[K\n");
                out.push_str(&state.word_buffer);
                out.push(ch);
                state.line_length = state.word_buffer.chars().count() + 1;
            } else {
                out.push(ch);
                state.line_length += 1;
                match ch {
                    ' ' | '\t' => state.word_buffer.clear(),
                    '\n' | '\r' => {
                        state.line_length = 0;
                        state.word_buffer.clear();
                    }
                    _ => state.word_buffer.push(ch),
                }
            }
        }
    } else {
        out.push_str(&state.word_buffer);
        out.push_str(content);
        state.word_buffer.clear();
    }
    out
}

/// Streams `content` to stdout, word-wrapped via `wrap_chunk` above.
fn wrap_write(content: &str, wrap: bool, state: &mut WrapState) {
    let out = wrap_chunk(content, wrap, term_width(), state);
    print!("{out}");
    io::stdout().flush().ok();
}

/// `--verbose`: a line for each metric the reply carried, none for the rest.
fn timing_text(metrics: &OllamaMetrics) -> String {
    let time = |ns: Option<u64>| ns.map(|ns| format!("{:?}", Duration::from_nanos(ns)));
    let count = |n: Option<u64>| n.map(|n| format!("{n} token(s)"));
    let rate = |n: Option<u64>, ns: Option<u64>| {
        let (n, ns) = (n?, ns.filter(|&ns| ns > 0)?);
        Some(format!("{:.2} tokens/s", n as f64 * 1e9 / ns as f64))
    };
    let cached = metrics.prompt_eval_cached_count;
    // Cached tokens are in the count, but took none of the time.
    let evaluated = metrics
        .prompt_eval_count
        .map(|n| n.saturating_sub(cached.unwrap_or(0)));
    [
        ("total duration:", time(metrics.total_duration)),
        ("load duration:", time(metrics.load_duration)),
        ("prompt eval count:", count(metrics.prompt_eval_count)),
        ("prompt cached count:", count(cached)),
        ("prompt eval duration:", time(metrics.prompt_eval_duration)),
        (
            "prompt eval rate:",
            rate(evaluated, metrics.prompt_eval_duration),
        ),
        ("eval count:", count(metrics.eval_count)),
        ("eval duration:", time(metrics.eval_duration)),
        (
            "eval rate:",
            rate(metrics.eval_count, metrics.eval_duration),
        ),
    ]
    .into_iter()
    .filter_map(|(name, value)| Some(format!("{name:<22}{}\n", value?)))
    .collect()
}

/// Mirrors ollama's `progress.NewSpinner("")` (`chat`/`generate` in
/// cmd.go): a braille spinner shown until the first streamed response
/// object arrives, same glyphs and 100ms tick. Unlike ollama, only shown
/// when stderr is a real terminal, so a piped stderr doesn't get raw
/// escape sequences dumped into it.
fn start_spinner() -> Option<ProgressBar> {
    if !io::stderr().is_terminal() {
        return None;
    }
    let spinner = crate::fmt::braille_spinner("{spinner} {msg}");
    // A first load may still wait for its engine's download.
    if crate::daemon::host_is_local() {
        let spinner = spinner.clone();
        std::thread::spawn(move || {
            while !spinner.is_finished() {
                spinner.set_message(
                    crate::llama_release::download_status()
                        .map(|status| crate::daemon::fetch_message(&status))
                        .unwrap_or_default(),
                );
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    }
    Some(spinner)
}

/// RAII wrapper around `start_spinner`'s result — mirrors ollama's own
/// `defer p.StopAndClear()`: whichever of `chat_submit_async`'s
/// early-return paths fires, this clears any still-running spinner
/// exactly once.
struct SpinnerGuard(Option<ProgressBar>);

impl SpinnerGuard {
    /// Called on Ctrl-C or once the first response object is decoded —
    /// a no-op after the first call, like ollama's own `Spinner.Stop`.
    fn stop(&mut self) {
        if let Some(sp) = self.0.take() {
            sp.finish_and_clear();
        }
    }
}

impl Drop for SpinnerGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Interactive
// ---------------------------------------------------------------------------

/// What the interactive loop does with what is typed: a chat turn, or for a
/// decision model (see [`decide`]) a text or questions about it. The loop
/// ([`prompt::run`]) owns reading, `"""` blocks and `/` commands.
trait Turns {
    /// Whether an image path is a file to attach, not an unknown `/` command.
    fn multimodal(&self) -> bool;
    /// One submitted message. An error is of this turn, not the end of the
    /// session.
    fn submit(&mut self, content: String) -> anyhow::Result<()>;
    /// `/clear`.
    fn clear(&mut self);
    /// What `/set` changes, or `None` if there is nothing to set.
    fn settings(&mut self) -> Option<&mut Settings>;
}

/// A conversation with a chat model over `/api/chat`.
struct Chat<'a> {
    // One runtime for every turn; see `chat_submit`.
    rt: tokio::runtime::Runtime,
    client: Client,
    model: &'a str,
    messages: Vec<Msg>,
    opts: ChatOptions<'a>,
}

impl<'a> Chat<'a> {
    fn new(model: &'a str, opts: ChatOptions<'a>) -> anyhow::Result<Self> {
        Ok(Self {
            rt: tokio::runtime::Runtime::new().context("start tokio runtime")?,
            client: chat_client(opts.api_key)?,
            model,
            messages: Vec::new(),
            opts,
        })
    }
}

impl Turns for Chat<'_> {
    fn multimodal(&self) -> bool {
        self.opts.multimodal
    }

    fn submit(&mut self, content: String) -> anyhow::Result<()> {
        let before = self.messages.len();
        let result = chat_submit(
            &self.rt,
            &self.client,
            self.model,
            &mut self.messages,
            "",
            content,
            &self.opts,
        );
        if result.is_err() {
            // What the server refused must not go out with the next turn.
            self.messages.truncate(before);
        }
        result
    }

    fn clear(&mut self) {
        self.messages.clear();
        eprintln!("Conversation cleared.");
    }

    fn settings(&mut self) -> Option<&mut Settings> {
        Some(&mut self.opts.settings)
    }
}

/// Sends one chat turn and streams the response, racing it against
/// Ctrl-C — mirrors ollama's per-turn `context.WithCancel` +
/// `signal.Notify(SIGINT)`: Ctrl-C stops just this turn's response
/// without killing the process. An interrupted turn's partial reply is
/// *not* added to `messages`, matching cmd.go's `chat` returning `nil`
/// on `context.Canceled`.
///
/// Async, not `reqwest::blocking`, so the stream can be raced against
/// `tokio::signal::ctrl_c()` via `tokio::select!` below.
fn chat_submit(
    rt: &tokio::runtime::Runtime,
    client: &Client,
    model: &str,
    messages: &mut Vec<Msg>,
    piped: &str,
    content: String,
    opts: &ChatOptions<'_>,
) -> anyhow::Result<()> {
    let user = user_message(piped, content, opts.multimodal)?;
    rt.block_on(chat_submit_async(client, model, messages, user, opts))
}

/// The user's turn: `piped` text, then `content`. Only `content` is scanned
/// for image paths; a path in a piped log or page is data, not a request.
fn user_message(piped: &str, content: String, multimodal: bool) -> anyhow::Result<Msg> {
    // Ollama: `if opts.MultiModal { ... extractFileData(opts.Prompt) }`.
    // A non-vision model gets the path as plain text, as there.
    let mut user = Msg::text("user", content);
    if multimodal {
        let (text, images) = extract_file_data(&user.content)?;
        user.content = text;
        if !images.is_empty() {
            user.images = Some(images);
        }
    }
    user.content = piped::join(piped, user.content);
    Ok(user)
}

async fn chat_submit_async(
    client: &Client,
    model: &str,
    messages: &mut Vec<Msg>,
    user: Msg,
    opts: &ChatOptions<'_>,
) -> anyhow::Result<()> {
    messages.push(user);
    let settings = &opts.settings;
    let system = settings
        .system
        .clone()
        .map(|text| Msg::text("system", text));

    // Mirrors ollama's `progress.NewSpinner("")`: ticks on stderr until
    // the first token/thinking chunk arrives, so `llmman run` doesn't sit
    // silently while a cold model loads server-side.
    let mut spinner = SpinnerGuard(start_spinner());

    // One listener for this whole turn, mirroring ollama's own
    // `signal.Notify(sigChan, syscall.SIGINT)` called once per turn (not
    // per streamed chunk). Recreating `tokio::signal::ctrl_c()` on every
    // loop iteration would subscribe a fresh listener each time, and a
    // SIGINT delivered in the gap between the old one dropping and the
    // new one subscribing could be missed — pinning it once and reusing
    // it via `&mut` closes that gap.
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    // Only this conversation's first turn can be the model's first load. A
    // script's run sends nothing but the chat.
    let first_load = spinner.0.is_some()
        && messages.len() == 1
        && daemon::running_model_async(client, model).await.is_none();

    let send = client
        .post(format!("{}/api/chat", daemon::server()))
        .json(&ChatReq {
            model,
            messages: system.iter().chain(messages.iter()).collect(),
            stream: true,
            keep_alive: opts.keep_alive,
            think: settings.think.as_ref(),
            format: settings.format.as_ref(),
            options: &settings.options,
        })
        .send();

    let resp = tokio::select! {
        r = send => r.context("connect to llmman serve")?,
        // Nothing printed yet, so just stop — `spinner`'s Drop clears it.
        _ = &mut ctrl_c => return Ok(()),
    };

    if !resp.status().is_success() {
        spinner.stop();
        let body = resp.text().await.unwrap_or_default();
        // The daemon's own message, not the JSON envelope around it: a
        // provider's 401 naming the key it rejected is the whole of what
        // is needed here.
        anyhow::bail!("{}", daemon::api_error(&body).unwrap_or(body));
    }
    if let Some(spinner) = spinner.0.as_ref().filter(|_| first_load) {
        let loaded = daemon::running_model_async(client, model).await;
        if let Some(note) = loaded.as_ref().and_then(daemon::no_gpu_note) {
            spinner.suspend(|| eprintln!("{note}"));
        }
    }

    // Stream NDJSON lines as they arrive, async so each read can be
    // `tokio::select!`ed against Ctrl-C below.
    let byte_stream = resp.bytes_stream().map_err(io::Error::other);
    let mut lines =
        tokio::io::BufReader::new(tokio_util::io::StreamReader::new(byte_stream)).lines();

    // Mirrors ollama's `plainText`: no ANSI codes when stdout is redirected.
    let plain_text = !io::stdout().is_terminal();
    let mut full = String::new();
    let mut thinking_content = String::new();
    let mut thinking_open = false;
    let mut thinking_closed = false;
    let mut wrap = WrapState::default();
    let mut interrupted = false;
    let mut timing = String::new();

    loop {
        let line = tokio::select! {
            l = lines.next_line() => l.context("read response stream")?,
            // Same pinned listener as above, see its comment for why.
            _ = &mut ctrl_c => { interrupted = true; break; }
        };
        let Some(line) = line else { break };
        if line.is_empty() {
            continue;
        }
        let Ok(mut chunk) = serde_json::from_str::<ChatChunk>(&line) else {
            continue;
        };
        if let Some(msg) = chunk.message.as_mut().filter(|_| opts.hide_thinking) {
            msg.thinking = None;
            // The spinner goes on until there is something to show.
            if msg.content.is_empty() && !chunk.done {
                continue;
            }
        }
        // Cleared on the first decoded response object, like ollama's
        // own `fn` callback.
        spinner.stop();
        if let Some(ref msg) = chunk.message {
            if let Some(ref t) = msg.thinking {
                if !t.is_empty() {
                    if !thinking_open {
                        print!("{}", thinking_opening_text(plain_text));
                        thinking_open = true;
                        thinking_closed = false;
                    }
                    thinking_content.push_str(t);
                    wrap_write(t, opts.word_wrap, &mut wrap);
                }
            }
            if thinking_open && !thinking_closed && !msg.content.is_empty() {
                if !thinking_content.ends_with('\n') {
                    println!();
                }
                print!("{}", thinking_closing_text(plain_text));
                thinking_open = false;
                thinking_closed = true;
                wrap = WrapState::default();
            }
            if !msg.content.is_empty() {
                // A line break in a JSON string would make it invalid.
                let word_wrap = opts.word_wrap && settings.format.is_none();
                wrap_write(&msg.content, word_wrap, &mut wrap);
                full.push_str(&msg.content);
            }
        }
        if chunk.done {
            if settings.verbose {
                // Apart from the chunk, so that an odd metric costs no reply.
                timing = serde_json::from_str(&line)
                    .map(|metrics| timing_text(&metrics))
                    .unwrap_or_default();
            }
            break;
        }
    }

    if interrupted {
        // The next prompt needs a line of its own, and its colour back.
        if !plain_text {
            println!("{COLOR_DEFAULT}");
        }
        return Ok(());
    }

    println!("\n");
    eprint!("{timing}");
    messages.push(Msg::text("assistant", full));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<RunArgs, clap::Error> {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: RunArgs,
        }
        let argv = ["run", "m"].iter().chain(argv);
        <Cli as clap::Parser>::try_parse_from(argv).map(|c| c.args)
    }

    fn think_json(argv: &[&str]) -> serde_json::Value {
        serde_json::to_value(Think::from_args(&parse(argv).unwrap())).unwrap()
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "entered by the test below, not a test of its own"]
    fn two_turns_child() {
        let opts = ChatOptions {
            settings: Settings::from_args(&parse(&[]).unwrap()),
            hide_thinking: false,
            word_wrap: false,
            api_key: None,
            multimodal: false,
            keep_alive: None,
        };
        let mut chat = Chat::new("ai/m", opts).unwrap();
        for turn in ["one", "two"] {
            chat.submit(turn.into()).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_first_load_without_a_gpu_is_said_on_the_first_turn_only() {
        let daemon = crate::testserver::server();
        let row = serde_json::json!({ "name": "ai/m:latest", "processor": "llama-server, 0% GPU" });
        daemon.fake.on(
            "/api/ps",
            vec![
                (200, serde_json::json!({ "models": [] })),
                (200, serde_json::json!({ "models": [row] })),
            ],
        );
        let reply = serde_json::json!({
            "message": { "role": "assistant", "content": "hi" }, "done": true,
        });
        daemon.fake.on("/api/chat", vec![(200, reply)]);
        let module = module_path!().split_once("::").unwrap().1;
        let (mut screen, terminal) = crate::testserver::terminal();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "--nocapture"])
            .arg(format!("{module}::two_turns_child"))
            .env("LLMMAN_HOST", &daemon.origin)
            .stderr(terminal)
            .spawn()
            .unwrap();
        let stderr = screen.rest();
        assert!(child.wait().unwrap().success(), "{stderr}");
        assert_eq!(stderr.matches("runs on the CPU").count(), 1, "{stderr}");
        assert_eq!(daemon.fake.hits("/api/chat").len(), 2);
    }

    /// The help is for users, who cannot look up a name in the source.
    #[test]
    fn run_help_names_no_code() {
        let mut cmd = RunArgs::augment_args(clap::Command::new("run"));
        let help = cmd.render_long_help().to_string();
        assert!(!help.contains("::"), "{help}");
    }

    #[test]
    fn variant_is_sent_as_ollamas_think() {
        assert_eq!(think_json(&[]), serde_json::Value::Null);
        assert_eq!(think_json(&["--variant", "none"]), false);
        assert_eq!(think_json(&["--variant", "thinking"]), true);
        assert_eq!(think_json(&["--variant", "xhigh"]), "xhigh");
        assert_eq!(think_json(&["--think", "false"]), false);
    }

    /// For clap the prompt takes everything from its first word on, flags
    /// included; a decision model re-parses it (see `decide::reparse`).
    #[test]
    fn ask_flags_come_before_the_prompt() {
        let args = parse(&[
            "--ask",
            "Is it spam?",
            "--format",
            "json",
            "Win",
            "a",
            "cruise",
        ])
        .unwrap();
        assert!(!args.ask.is_empty());
        assert_eq!(args.format, Some("json".into()));
        assert_eq!(args.prompt, ["Win", "a", "cruise"]);

        let args = parse(&["Win a cruise", "--ask", "Is it spam?"]).unwrap();
        assert!(args.ask.is_empty());
        assert_eq!(args.prompt, ["Win a cruise", "--ask", "Is it spam?"]);

        assert!(parse(&["--format", "xml"]).is_err());
    }

    /// `--keepalive` rides on the chat request, and takes negative values.
    #[test]
    fn keepalive_rides_on_the_chat_request() {
        let options = serde_json::Map::new();
        let body = |keep_alive| {
            serde_json::to_value(ChatReq {
                model: "m",
                messages: Vec::new(),
                stream: true,
                keep_alive,
                think: None,
                format: None,
                options: &options,
            })
            .unwrap()
        };
        assert_eq!(body(Some("5m"))["keep_alive"], "5m");
        assert!(body(None).get("keep_alive").is_none());
        for value in ["1h30m", "-1", "-5m"] {
            let args = parse(&["--keepalive", value]).unwrap();
            assert_eq!(args.keepalive.as_deref(), Some(value));
        }
    }

    /// Only what the reply carried; cached tokens are not in the rate.
    #[test]
    fn timing_has_a_line_for_each_metric_there_is() {
        let text = |json: &str| timing_text(&serde_json::from_str(json).unwrap());
        assert_eq!(text(r#"{"done": true}"#), "");
        assert_eq!(
            text(r#"{"eval_count": 7, "eval_duration": 0}"#),
            "eval count:           7 token(s)\neval duration:        0ns\n"
        );
        assert_eq!(
            text(
                r#"{"total_duration": 1500000000, "prompt_eval_count": 30,
                "prompt_eval_cached_count": 10, "prompt_eval_duration": 500000000,
                "eval_count": 5, "eval_duration": 1000000000}"#
            ),
            "total duration:       1.5s\n\
             prompt eval count:    30 token(s)\n\
             prompt cached count:  10 token(s)\n\
             prompt eval duration: 500ms\n\
             prompt eval rate:     40.00 tokens/s\n\
             eval count:           5 token(s)\n\
             eval duration:        1s\n\
             eval rate:            5.00 tokens/s\n"
        );
    }

    #[test]
    fn variant_rejects_unknown_names_and_think() {
        assert!(parse(&["--variant", "turbo"]).is_err());
        assert!(parse(&["--variant", "high", "--think", "true"]).is_err());
    }

    // -- image attachments: ports of ollama's cmd/interactive_test.go ------

    /// Ollama's `TestExtractFilenames`, unix-style half.
    #[test]
    fn extract_file_names_unix_style_paths() {
        let input = " some preamble \n \
./relative\\ path/one.png inbetween1 ./not a valid two.jpg inbetween2 ./1.svg\n\
/unescaped space /three.jpeg inbetween3 /valid\\ path/dir/four.png \"./quoted with spaces/five.JPG\n\
/unescaped space /six.webp inbetween6 /valid\\ path/dir/seven.WEBP";
        let res = extract_file_names(input);
        assert_eq!(res.len(), 7, "{res:?}");
        assert!(res[0].contains("one.png"));
        assert!(res[1].contains("two.jpg"));
        assert!(res[2].contains("three.jpeg"));
        assert!(res[3].contains("four.png"));
        assert!(res[4].contains("five.JPG"));
        assert!(res[5].contains("six.webp"));
        assert!(res[6].contains("seven.WEBP"));
        assert!(!res[4].contains('"'));
        assert!(!res.contains(&"inbetween1"));
        assert!(!res.contains(&"./1.svg"));
    }

    /// Ollama's `TestExtractFilenames`, windows-style half.
    #[test]
    fn extract_file_names_windows_style_paths() {
        let input = " some preamble\n \
c:/users/jdoe/one.png inbetween1 c:/program files/someplace/two.jpg inbetween2 \n \
/absolute/nospace/three.jpeg inbetween3 /absolute/with space/four.png inbetween4\n\
./relative\\ path/five.JPG inbetween5 \"./relative with/spaces/six.png inbetween6\n\
d:\\path with\\spaces\\seven.JPEG inbetween7 c:\\users\\jdoe\\eight.png inbetween8 \n \
d:\\program files\\someplace\\nine.png inbetween9 \"E:\\program files\\someplace\\ten.PNG\n\
c:/users/jdoe/eleven.webp inbetween11 c:/program files/someplace/twelve.WebP inbetween12\n\
d:\\path with\\spaces\\thirteen.WEBP some ending\n";
        let res = extract_file_names(input);
        assert_eq!(res.len(), 13, "{res:?}");
        assert!(!res.contains(&"inbetween2"));
        assert!(res[0].contains("one.png") && res[0].contains("c:"));
        assert!(res[1].contains("two.jpg") && res[1].contains("c:"));
        assert!(res[2].contains("three.jpeg"));
        assert!(res[3].contains("four.png"));
        assert!(res[4].contains("five.JPG"));
        assert!(res[5].contains("six.png"));
        assert!(res[6].contains("seven.JPEG") && res[6].contains("d:"));
        assert!(res[7].contains("eight.png") && res[7].contains("c:"));
        assert!(res[8].contains("nine.png") && res[8].contains("d:"));
        assert!(res[9].contains("ten.PNG") && res[9].contains("E:"));
        assert!(res[10].contains("eleven.webp") && res[10].contains("c:"));
        assert!(res[11].contains("twelve.WebP") && res[11].contains("c:"));
        assert!(res[12].contains("thirteen.WEBP") && res[12].contains("d:"));
    }

    #[test]
    fn normalize_file_path_undoes_shell_escapes() {
        assert_eq!(
            normalize_file_path("/My\\ Photos/a\\(1\\)\\[x\\]\\{y\\}\\$\\&\\;\\'\\*\\?\\~.png"),
            "/My Photos/a(1)[x]{y}$&;'*?~.png"
        );
        assert_eq!(normalize_file_path("a\\\\b"), "a\\b");
        assert_eq!(normalize_file_path("/plain/path.jpg"), "/plain/path.jpg");
    }

    #[test]
    fn detect_content_type_matches_gos_sniffer_for_the_allowed_types() {
        assert_eq!(
            detect_content_type(b"\xFF\xD8\xFF\xE0\x00\x10JFIF"),
            "image/jpeg"
        );
        assert_eq!(
            detect_content_type(b"\x89PNG\x0D\x0A\x1A\x0A\x00\x00\x00\x0DIHDR"),
            "image/png"
        );
        assert_eq!(
            detect_content_type(b"RIFF\x24\x00\x00\x00WEBPVP8 "),
            "image/webp"
        );
        assert_eq!(
            detect_content_type(b"RIFF\x58\x02\x00\x00WAVEfmt "),
            "audio/wave"
        );
        assert_eq!(detect_content_type(b"GIF89a"), "application/octet-stream");
        assert_eq!(detect_content_type(b"hello"), "application/octet-stream");
        assert_eq!(detect_content_type(b"RIFF"), "application/octet-stream");
    }

    fn temp_file(name: &str, data: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "llmman-run-img-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join(name);
        std::fs::write(&fp, data).unwrap();
        fp
    }

    fn jpeg_bytes() -> Vec<u8> {
        let mut data = vec![0u8; 600];
        data[..22].copy_from_slice(&[
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xd9,
        ]);
        data
    }

    /// Ollama's `TestExtractFileDataRemovesQuotedFilepath`.
    #[test]
    fn extract_file_data_removes_quoted_filepath() {
        let fp = temp_file("img.jpg", &jpeg_bytes());
        let input = format!("before '{}' after", fp.display());
        let (cleaned, imgs) = extract_file_data(&input).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(cleaned, "before  after");
    }

    /// Ollama's `TestExtractFileDataWAV`.
    #[test]
    fn extract_file_data_wav() {
        let mut data = vec![0u8; 600];
        data[..44].copy_from_slice(&[
            b'R', b'I', b'F', b'F', //
            0x58, 0x02, 0x00, 0x00, // file size - 8
            b'W', b'A', b'V', b'E', //
            b'f', b'm', b't', b' ', //
            0x10, 0x00, 0x00, 0x00, // fmt chunk size
            0x01, 0x00, // PCM
            0x01, 0x00, // mono
            0x80, 0x3e, 0x00, 0x00, // 16000 Hz
            0x00, 0x7d, 0x00, 0x00, // byte rate
            0x02, 0x00, // block align
            0x10, 0x00, // 16-bit
            b'd', b'a', b't', b'a', //
            0x34, 0x02, 0x00, 0x00, // data size
        ]);
        let fp = temp_file("sample.wav", &data);
        let input = format!("before {} after", fp.display());
        let (cleaned, imgs) = extract_file_data(&input).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(cleaned, "before  after");
    }

    #[test]
    fn extract_file_data_encodes_the_file_as_standard_base64() {
        let bytes = jpeg_bytes();
        let fp = temp_file("img.jpg", &bytes);
        let (_, imgs) = extract_file_data(&format!("look: {}", fp.display())).unwrap();
        assert_eq!(
            imgs,
            vec![base64::engine::general_purpose::STANDARD.encode(&bytes)]
        );
    }

    #[test]
    fn extract_file_data_leaves_a_nonexistent_path_in_the_prompt() {
        let input = "what is in /definitely/not/here.png then";
        let (cleaned, imgs) = extract_file_data(input).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(cleaned, input);
    }

    #[test]
    fn extract_file_data_leaves_text_that_cannot_be_a_path() {
        let too_long = format!("<a href=/x>{}.png", "long ".repeat(2000));
        // Characters Windows forbids in a name.
        for input in [too_long.as_str(), r#"<img src=/no-such"?*|<x>.png"#] {
            let (cleaned, imgs) = extract_file_data(input).unwrap();
            assert!(imgs.is_empty());
            assert_eq!(cleaned, input);
        }
    }

    #[test]
    fn images_come_from_the_prompt_and_not_from_piped_text() {
        let path = temp_file("img.jpg", &jpeg_bytes());
        let (log, prompt) = (format!("GET {0}\n{0}", path.display()), path.display());
        let msg = user_message(&log, format!("compare {prompt}"), true).unwrap();
        assert_eq!(msg.content, format!("{log}\ncompare"));
        assert_eq!(msg.images.unwrap().len(), 1);
    }

    #[test]
    fn extract_file_data_rejects_an_existing_file_of_the_wrong_type() {
        let fp = temp_file("fake.png", b"this is not a png at all, just text");
        let err = extract_file_data(&format!("see {}", fp.display())).unwrap_err();
        assert!(err.to_string().contains("invalid file type"), "{err:#}");
    }

    #[test]
    fn msg_images_is_omitted_from_json_when_none() {
        let json = serde_json::to_string(&Msg::text("user", "hi".into())).unwrap();
        assert_eq!(json, r#"{"role":"user","content":"hi"}"#);
        let mut with = Msg::text("user", "hi".into());
        with.images = Some(vec!["QUJD".into()]);
        let json = serde_json::to_string(&with).unwrap();
        assert_eq!(json, r#"{"role":"user","content":"hi","images":["QUJD"]}"#);
    }

    #[test]
    fn thinking_opening_text_plain_has_no_ansi_codes() {
        assert_eq!(thinking_opening_text(true), "Thinking...\n");
    }

    #[test]
    fn thinking_opening_text_colored_wraps_in_grey_bold_then_grey_again() {
        let text = thinking_opening_text(false);
        assert!(text.starts_with(&format!("{COLOR_GREY}{COLOR_BOLD}")));
        assert!(text.contains("Thinking...\n"));
        // Re-applies grey rather than a full reset.
        assert!(text.ends_with(&format!("{COLOR_DEFAULT}{COLOR_GREY}")));
    }

    #[test]
    fn thinking_closing_text_plain_has_no_ansi_codes() {
        assert_eq!(thinking_closing_text(true), "...done thinking.\n\n");
    }

    #[test]
    fn thinking_closing_text_colored_ends_in_a_full_reset() {
        let text = thinking_closing_text(false);
        assert!(text.starts_with(&format!("{COLOR_GREY}{COLOR_BOLD}")));
        assert!(text.contains("...done thinking.\n\n"));
        assert!(text.ends_with(COLOR_DEFAULT));
        assert!(!text.ends_with(&format!("{COLOR_DEFAULT}{COLOR_GREY}")));
    }

    #[test]
    fn wrap_chunk_disabled_passes_content_through_unchanged() {
        let mut state = WrapState::default();
        let out = wrap_chunk(
            "hello there, this line is not wrapped at all",
            false,
            20,
            &mut state,
        );
        assert_eq!(out, "hello there, this line is not wrapped at all");
    }

    #[test]
    fn wrap_chunk_too_narrow_terminal_passes_content_through_unchanged() {
        // Mirrors ollama's `wordWrap && termWidth >= 10` guard.
        let mut state = WrapState::default();
        let out = wrap_chunk("hello there", true, 9, &mut state);
        assert_eq!(out, "hello there");
    }

    #[test]
    fn wrap_chunk_breaks_before_a_word_that_would_overflow_the_line() {
        let mut state = WrapState::default();
        // width=20: overflow threshold is line_length+1 > width-5 (>15).
        let out = wrap_chunk("one two three four five", true, 20, &mut state);
        // "four" gets backtracked onto a new line instead of splitting.
        assert!(out.contains("\x1b[K\n"));
        let after_break = out.split("\x1b[K\n").nth(1).unwrap();
        assert!(after_break.starts_with("four"));
    }

    #[test]
    fn wrap_chunk_state_persists_across_calls_like_a_single_stream() {
        // Several small calls (one per streamed token) must wrap the
        // same as one big call, carried via WrapState between them.
        let mut state_streamed = WrapState::default();
        let mut streamed = String::new();
        for word in ["one ", "two ", "three ", "four ", "five"] {
            streamed.push_str(&wrap_chunk(word, true, 20, &mut state_streamed));
        }

        let mut state_whole = WrapState::default();
        let whole = wrap_chunk("one two three four five", true, 20, &mut state_whole);

        assert_eq!(streamed, whole);
    }

    #[test]
    fn wrap_chunk_an_unbroken_word_longer_than_the_line_flushes_without_backtracking() {
        // A word too long to ever fit its own line skips the backtrack
        // and just flushes the buffered prefix again — faithfully
        // mirroring ollama's own `fmt.Printf("%s%c", wordBuffer, ch)`
        // here, the buffered prefix really does appear twice in the
        // output for this rare edge case.
        let mut state = WrapState::default();
        let out = wrap_chunk("supercalifragilisticexpialidocious", true, 20, &mut state);
        assert_eq!(
            out,
            "supercalifragilsupercalifragilisticexpialidocisticexpialidocious"
        );
    }
}
