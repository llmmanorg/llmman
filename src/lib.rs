//! llmman runs and serves models, and its translation layer is a library: the
//! provider catalog, translators between client dialects and upstream wires,
//! the mapping of a thinking request to upstream parameters, and token and
//! cost accounting. A gateway for the OpenAI, Anthropic, Gemini, Responses
//! and Ollama dialects is built from those parts alone, with no Go toolchain,
//! container backend, web UI or cloud SDK.
//!
//! # Features
//!
//! | Feature | What it builds |
//! |---|---|
//! | `daemon` (default, with `docker`) | Everything: the binaries, container backends, llama.cpp and MLX runtimes, web UI, Go shim (`build.rs` needs Go), S3 source, AWS SDK chain, Xet downloads. Includes the rest. |
//! | `gateway` | The library layer below: bytes and `serde_json`, no HTTP client, server or runtime. |
//! | `client` | `reqwest`, for the request types of [`authscheme`] and [`credentials`]. |
//! | `sigv4` | The `sigv4` module: AWS SigV4 signing for a program that calls an AWS service itself. |
//! | `podman`, `fuzzing` | Variants of `daemon`. |
//!
//! ```toml
//! llmman = { version = "0.1", default-features = false, features = ["gateway"] }
//! ```
//!
//! # Modules of the library layer
//!
//! - [`wire`]: a request from any client dialect to the wire an upstream
//!   speaks, and the reply back as the client's dialect ([`wire::translate_request`],
//!   [`wire::Transcoder`]).
//!   [`wire::milestones`] times the first generated token of a client's event
//!   stream, [`wire::relabel`] puts the model name a client asked for into a
//!   provider's reply, [`wire::fields`] reads the `model` and `stream` of a
//!   native request and [`wire::agents`] names the coding agent that sent it
//!   and its conversation.
//!   [`wire::history`] reads the conversation in one: its opening and last
//!   user message, tool results, and whether tools are offered.
//! - [`reasoning`]: a thinking request to the parameters a provider and model
//!   take, from [`reasoning::Facts`] (a caller adds its own with [`reasoning::Overrides`]).
//! - [`providers`]: the catalog of providers (base URL, wire, auth scheme) and
//!   models (window, ceiling, levels, prices), built in layers from a
//!   models.dev document the caller supplies and providers of its own.
//! - [`usage`]: token counts off a reply of any dialect ([`usage::Decoder`]),
//!   which counters it reported and whether they are final ([`usage::Evidence`]),
//!   and their price ([`usage::Rate`]).
//! - [`credentials`] and [`authscheme`]: the types a request is authenticated
//!   with, where a credential goes on it and the header that presents it.
//!   Stored credentials, logins and cloud chains are the daemon's.
//! - [`endpoints`]: Bedrock and Vertex base URLs from a region or project.
//! - [`publicaddr`]: whether an IP address is on the public internet, so that
//!   a server may connect to it for an untrusted caller.
//!
//! [`thinking`], [`harmony`], [`chat_template`] and [`ordered`] are helpers
//! the translators and the daemon share.
//!
//! # Example
//!
//! A provider and a model priced by hand, a client's Anthropic Messages
//! request translated for it, and a reply read for tokens and cost:
//!
//! ```
//! use llmman::authscheme::Auth;
//! use llmman::providers::{Catalog, ConfiguredProvider, Cost, ModelFacts, Wire};
//! use llmman::reasoning::Facts;
//! use llmman::usage::{Decoder, Rate};
//! use llmman::wire::{translate_request, Dialect, Target};
//!
//! let acme = ConfiguredProvider {
//!     id: "acme".into(),
//!     name: "acme".into(),
//!     base_url: "https://llm.acme.test/v1".into(),
//!     wire: Wire::OpenAi,
//!     key_env: Some("ACME_API_KEY".into()),
//! };
//! let catalog = Catalog::from_configured_using(&[acme], &|_| Auth::default())
//!     .with_model_facts(
//!         "acme",
//!         "large",
//!         ModelFacts { cost: Some(Cost::flat(1.0, 4.0)), ..ModelFacts::default() },
//!     )
//!     .unwrap();
//! let provider = catalog.get("acme").unwrap();
//! let model = catalog.model("acme", "large").unwrap();
//!
//! let request = serde_json::json!({
//!     "model": "large", "max_tokens": 64,
//!     "messages": [{ "role": "user", "content": "Say hi." }],
//! });
//! let target = Target::new("large")
//!     .provider("acme")
//!     .facts(Facts::from_model("acme", model));
//! let t = translate_request(Dialect::Anthropic, provider.wire, &request, &target).unwrap();
//! assert_eq!(provider.url(t.route), "https://llm.acme.test/v1/chat/completions");
//!
//! let reply = llmman::wire::SAMPLE_CHAT_STREAM.as_bytes();
//! let tokens = Decoder::stream(Dialect::OpenAi).read_all(reply).unwrap();
//! let cost = Rate::of(model.cost.as_ref().unwrap(), tokens.input).cost(&tokens);
//! assert!(cost > 0.0);
//! ```
//!
//! # Further reading
//!
//! [docs/library.md](https://github.com/llmmanorg/llmman/blob/main/docs/library.md)
//! covers the architecture, the extension points and how to add a dialect or a
//! wire. Two runnable servers, `provider_gateway` and `ollama_api_server`
//! (`gateway` and `client` features), are in `examples/`.
#![recursion_limit = "256"]

#[cfg(feature = "daemon")]
pub mod auth;
pub mod authscheme;
#[cfg(feature = "daemon")]
pub mod aws;
#[cfg(feature = "daemon")]
pub mod azure;
#[cfg(feature = "daemon")]
pub mod bench;
#[cfg(feature = "daemon")]
pub mod chains;
pub mod chat_template;
#[cfg(feature = "daemon")]
pub(crate) mod childproc;
#[cfg(feature = "daemon")]
pub mod cmd;
#[cfg(feature = "daemon")]
pub mod config;
#[cfg(feature = "daemon")]
pub mod container;
pub mod credentials;
#[cfg(feature = "daemon")]
pub mod daemon;
pub mod endpoints;
#[cfg(feature = "daemon")]
pub(crate) mod exit_status;
#[cfg(feature = "daemon")]
pub mod ffi;
#[cfg(feature = "daemon")]
pub mod fmt;
#[cfg(feature = "daemon")]
pub mod fsutil;
#[cfg(feature = "daemon")]
pub mod gcp;
#[cfg(feature = "daemon")]
pub mod gguf;
pub mod harmony;
#[cfg(feature = "daemon")]
pub mod hf;
#[cfg(feature = "daemon")]
pub mod hostgpu;
#[cfg(all(feature = "daemon", feature = "hub"))]
pub mod hub;
#[cfg(feature = "daemon")]
pub mod hybrid;
#[cfg(feature = "daemon")]
pub mod imagegen;
#[cfg(feature = "daemon")]
pub mod jwt;
#[cfg(feature = "daemon")]
pub mod llama_release;
#[cfg(feature = "daemon")]
pub mod logins;
#[cfg(feature = "daemon")]
pub(crate) mod managed;
#[cfg(feature = "daemon")]
pub mod mediagen;
#[cfg(feature = "daemon")]
pub mod metrics;
#[cfg(feature = "daemon")]
pub mod mlx_release;
#[cfg(feature = "daemon")]
pub mod modelpack;
#[cfg(feature = "daemon")]
pub mod oauth;
pub mod ordered;
#[cfg(feature = "daemon")]
pub(crate) mod pager;
#[cfg(feature = "daemon")]
pub mod promptlog;
pub mod providers;
pub mod publicaddr;
pub mod reasoning;
#[cfg(feature = "daemon")]
pub mod scan;
#[cfg(feature = "daemon")]
pub mod shortnames;
#[cfg(feature = "daemon")]
pub(crate) mod signals;
#[cfg(feature = "sigv4")]
pub mod sigv4;
#[cfg(feature = "daemon")]
pub mod sources;
#[cfg(feature = "daemon")]
pub mod speech;
#[cfg(feature = "daemon")]
pub mod storage;
#[cfg(all(test, unix, feature = "daemon"))]
pub(crate) mod testscript;
#[cfg(all(test, feature = "daemon"))]
pub(crate) mod testserver;
pub mod thinking;
#[cfg(feature = "daemon")]
pub mod tk;
#[cfg(feature = "daemon")]
pub mod tokensvc;
#[cfg(feature = "daemon")]
pub mod tune;
pub mod usage;
#[cfg(feature = "daemon")]
pub mod verify;
#[cfg(feature = "daemon")]
pub mod websearch;
#[cfg(feature = "daemon")]
pub mod webui;
pub mod wire;
#[cfg(feature = "daemon")]
pub mod xet_fetch;

use std::path::PathBuf;

/// Path to the local OCI store, from `LLMMAN_MODELS` (mirrors Ollama's
/// `OLLAMA_MODELS`) or else `~/.local/share/llmman/store`
/// (`%LOCALAPPDATA%\llmman\store` on Windows).
#[cfg(feature = "daemon")]
pub fn default_store() -> anyhow::Result<PathBuf> {
    if let Some(dir) = models_dir_from_env() {
        return Ok(dir);
    }
    Ok(data_root()?.join("store"))
}

/// `$XDG_DATA_HOME/llmman` on every system when that is an absolute path,
/// else `~/.local/share/llmman` (`%LOCALAPPDATA%\llmman` on Windows): the
/// parent of the default store and of everything else llmman keeps on
/// disk for itself — the `llama.cpp` release (`llama_release`), the
/// `uv` binary and `mlx-lm` environment (`mlx_release`), each in the
/// shape `managed` describes. Not affected by `LLMMAN_MODELS`, which
/// relocates only the store.
#[cfg(feature = "daemon")]
pub fn data_root() -> anyhow::Result<PathBuf> {
    data_root_from(cfg!(windows), known_dir(), |name| std::env::var_os(name))
}

/// The OS-reported home (Unix) or Local AppData folder (Windows).
#[cfg(feature = "daemon")]
fn known_dir() -> Option<PathBuf> {
    #[cfg(not(target_os = "windows"))]
    let known = dirs::home_dir();
    #[cfg(target_os = "windows")]
    let known = dirs::data_local_dir();
    known
}

/// [`moved_data_root_note_from`] for this system and environment.
#[cfg(feature = "daemon")]
pub fn moved_data_root_note() -> Option<String> {
    moved_data_root_note_from(
        cfg!(windows),
        known_dir(),
        |name| std::env::var_os(name),
        |dir| dir.exists(),
    )
}

/// The note for a Windows user whose absolute `XDG_DATA_HOME` moved the
/// data root to a `llmman` folder that does not exist, while the folder it
/// would be without it does. `exists` tells whether a folder does. Ask
/// before anything creates the new folder.
#[cfg(feature = "daemon")]
fn moved_data_root_note_from(
    windows: bool,
    known: Option<PathBuf>,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    exists: impl Fn(&std::path::Path) -> bool,
) -> Option<String> {
    if !windows {
        return None;
    }
    let new = data_root_from(true, known.clone(), &env).ok()?;
    let old = data_root_from(true, known, |name| {
        if name == "XDG_DATA_HOME" {
            None
        } else {
            env(name)
        }
    })
    .ok()?;
    // Without a usable `XDG_DATA_HOME`, `new` is `old`: one of these holds.
    if exists(&new) || !exists(&old) {
        return None;
    }
    Some(format!(
        "XDG_DATA_HOME is set, so llmman keeps its data in {new} and finds nothing there yet. \
         The data in {old} (models, logins, llama.cpp) is no longer read. To keep using it, \
         move {old} to {new}, or unset XDG_DATA_HOME.",
        new = new.display(),
        old = old.display(),
    ))
}

/// [`data_root`] with the platform and environment injected. `known` is the
/// OS-reported home (Unix) or Local AppData folder (Windows). An absolute
/// `XDG_DATA_HOME` comes first on both. Without it Windows tries `known`,
/// then `LOCALAPPDATA`, then `USERPROFILE\AppData\Local`; Unix tries
/// `<known>/.local/share`.
#[cfg(feature = "daemon")]
fn data_root_from(
    windows: bool,
    known: Option<PathBuf>,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> anyhow::Result<PathBuf> {
    let absolute = |name: &str| env_dir_from(&env, name).filter(|p| p.is_absolute());
    let base = absolute("XDG_DATA_HOME").or_else(|| {
        if windows {
            known
                .or_else(|| absolute("LOCALAPPDATA"))
                .or_else(|| absolute("USERPROFILE").map(|home| home.join("AppData").join("Local")))
        } else {
            known.map(|home| home.join(".local").join("share"))
        }
    });
    let base = base.ok_or_else(|| {
        let names = if windows {
            "XDG_DATA_HOME, LOCALAPPDATA or USERPROFILE"
        } else {
            "HOME or XDG_DATA_HOME"
        };
        anyhow::anyhow!("could not determine local data directory: set {names}")
    })?;
    Ok(base.join("llmman"))
}

#[cfg(feature = "daemon")]
fn models_dir_from_env() -> Option<PathBuf> {
    parse_env_path(std::env::var("LLMMAN_MODELS").ok().as_deref())
}

/// Path to the extracted-model cache — a sibling of the store
/// (`<store>/../cache`), matching what `llmman serve` (the long-running
/// server that extracts most models) uses. The single canonical answer for
/// "where is the cache", so extraction and the GC sweep agree on it rather
/// than one command writing to `<store>/cache` and another cleaning
/// `<store>/../cache`.
#[cfg(feature = "daemon")]
pub fn default_cache() -> anyhow::Result<PathBuf> {
    let store = default_store()?;
    Ok(store.parent().unwrap_or(&store).join("cache"))
}

/// Whether verbose diagnostic logging is enabled, from `LLMMAN_DEBUG`
/// (mirrors Ollama's `OLLAMA_DEBUG`). llmman has only one verbosity
/// tier, so any truthy value or non-zero integer enables it (Ollama's
/// `OLLAMA_DEBUG=2` TRACE spelling also works, just maps to the same
/// tier).
pub fn debug_enabled() -> bool {
    parse_debug_enabled(std::env::var("LLMMAN_DEBUG").ok().as_deref())
}

fn parse_debug_enabled(value: Option<&str>) -> bool {
    let v = match value.map(str::trim) {
        Some(v) if !v.is_empty() => v,
        _ => return false,
    };
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        other => other.parse::<i64>().map(|n| n != 0).unwrap_or(false),
    }
}

/// Prints a `[llmman] [debug] ...` line to stderr, only when
/// [`debug_enabled`]. A macro (not a plain function) so the `format!`
/// args aren't even evaluated when debug logging is off.
#[macro_export]
macro_rules! debug_log {
    ($($arg:tt)*) => {
        if $crate::debug_enabled() {
            eprintln!("[llmman] [debug] {}", format!($($arg)*));
        }
    };
}

/// Split out from [`models_dir_from_env`] for testing without touching
/// the real environment. Blank values count as unset.
#[cfg(feature = "daemon")]
fn parse_env_path(value: Option<&str>) -> Option<PathBuf> {
    let trimmed = value?.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

/// Whether an opt-out variable (`LLMMAN_NOPRUNE`, `LLMMAN_NOHISTORY`) is
/// set: anything but unset, blank, or `0`/`false`/`no`/`off`.
pub fn env_flag_set(name: &str) -> bool {
    parse_env_flag(std::env::var(name).ok().as_deref())
}

pub(crate) fn parse_env_flag(value: Option<&str>) -> bool {
    let Some(v) = value else { return false };
    let v = v.trim();
    if v.is_empty() {
        return false;
    }
    !matches!(
        v.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// `key` looked up in `env` as a path, an empty value counting as unset.
/// `env` is injected so a caller's fallback order can be tested without
/// touching the process environment; `cmd::launch::env_dir` and
/// `hf::token_path` pass `std::env::var_os`.
#[cfg(feature = "daemon")]
pub(crate) fn env_dir_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    key: &str,
) -> Option<PathBuf> {
    env(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Whether `host` is a loopback address: `localhost` (case-insensitive) or a
/// loopback IP literal (`127.0.0.0/8`, `::1`, `::ffff:127.0.0.1`), accepting
/// either bare or bracketed IPv6 spellings (such as `url::Url::host_str`
/// returns). No other IPv4-mapped address counts: `NO_PROXY` does not list
/// them, so a proxy could see what is sent there (`daemon::LOOPBACK_NO_PROXY`).
#[cfg(feature = "daemon")]
pub(crate) fn is_loopback_host(host: &str) -> bool {
    use std::net::{Ipv4Addr, Ipv6Addr};
    let v6_loopback = |ip: Ipv6Addr| ip.is_loopback() || ip == Ipv4Addr::LOCALHOST.to_ipv6_mapped();
    if let Some(v6) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        return v6.parse().is_ok_and(v6_loopback);
    }
    host.eq_ignore_ascii_case("localhost")
        || host.parse().is_ok_and(|ip: Ipv4Addr| ip.is_loopback())
        || host.parse().is_ok_and(v6_loopback)
}

/// The first `name` (`name.exe` on Windows) that is a file in a `PATH`
/// directory.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let file = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };
    std::env::split_paths(&path_var)
        .map(|dir| dir.join(&file))
        .find(|candidate| candidate.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "daemon")]
    #[test]
    fn env_dir_from_treats_unset_and_empty_alike() {
        let env = |key: &str| match key {
            "SET" => Some(std::ffi::OsString::from("/d")),
            "EMPTY" => Some(std::ffi::OsString::new()),
            _ => None,
        };
        assert_eq!(env_dir_from(env, "SET"), Some(PathBuf::from("/d")));
        assert_eq!(env_dir_from(env, "EMPTY"), None);
        assert_eq!(env_dir_from(env, "UNSET"), None);
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn data_root_follows_the_environment_in_order() {
        let abs = host_abs;
        let root = |windows, known: Option<&str>, vars: &[(&str, &str)]| {
            data_root_from(windows, known.map(abs), test_env(vars))
        };
        let llmman = |p: &str| abs(p).join("llmman");
        let from_home = abs("/h").join(".local").join("share").join("llmman");
        let from_profile = abs("/up").join("AppData").join("Local").join("llmman");

        assert_eq!(root(false, Some("/h"), &[]).unwrap(), from_home);
        assert_eq!(
            root(false, Some("/h"), &[("XDG_DATA_HOME", "/x")]).unwrap(),
            llmman("/x")
        );
        assert_eq!(
            root(false, Some("/h"), &[("XDG_DATA_HOME", "rel")]).unwrap(),
            from_home
        );
        assert_eq!(
            root(false, None, &[("XDG_DATA_HOME", "/x")]).unwrap(),
            llmman("/x")
        );
        assert!(root(false, None, &[("XDG_DATA_HOME", "rel")]).is_err());

        assert_eq!(
            root(true, Some("/local"), &[("LOCALAPPDATA", "/env")]).unwrap(),
            llmman("/local")
        );
        assert_eq!(root(true, Some("/local"), &[]).unwrap(), llmman("/local"));
        assert_eq!(
            root(false, Some("/h"), &[("LOCALAPPDATA", "/la")]).unwrap(),
            from_home
        );

        // One setting moves the data root on every system.
        for windows in [false, true] {
            let xdg = |known: Option<&str>, vars: &[(&str, &str)]| {
                let mut all = vec![("XDG_DATA_HOME", "/x")];
                all.extend_from_slice(vars);
                root(windows, known, &all).unwrap()
            };
            assert_eq!(xdg(Some("/known"), &[]), llmman("/x"), "windows={windows}");
            assert_eq!(xdg(None, &[]), llmman("/x"), "windows={windows}");
            assert_eq!(
                xdg(
                    Some("/known"),
                    &[("LOCALAPPDATA", "/la"), ("USERPROFILE", "/up")]
                ),
                llmman("/x"),
                "windows={windows}"
            );
        }
        let ignored = [("XDG_DATA_HOME", "rel"), ("LOCALAPPDATA", "/la")];
        assert_eq!(
            root(true, Some("/local"), &ignored).unwrap(),
            llmman("/local")
        );
        assert_eq!(root(true, None, &ignored).unwrap(), llmman("/la"));
        assert_eq!(
            root(true, Some("/local"), &[("XDG_DATA_HOME", "")]).unwrap(),
            llmman("/local")
        );
        let both = [("LOCALAPPDATA", "/la"), ("USERPROFILE", "/up")];
        assert_eq!(root(true, None, &both).unwrap(), llmman("/la"));
        assert_eq!(
            root(true, None, &[("LOCALAPPDATA", ""), ("USERPROFILE", "/up")]).unwrap(),
            from_profile
        );

        let win = root(true, None, &[]).unwrap_err().to_string();
        assert!(
            win.contains("XDG_DATA_HOME")
                && win.contains("LOCALAPPDATA")
                && win.contains("USERPROFILE"),
            "{win}"
        );
        let unix = root(false, None, &[]).unwrap_err().to_string();
        assert!(
            unix.contains("HOME") && unix.contains("XDG_DATA_HOME"),
            "{unix}"
        );
    }

    /// A path without a drive is not absolute on Windows.
    #[cfg(feature = "daemon")]
    fn host_abs(p: &str) -> PathBuf {
        PathBuf::from(if cfg!(windows) && p.starts_with('/') {
            format!("C:{p}")
        } else {
            p.into()
        })
    }

    /// An environment of `vars`, their `/` paths made [`host_abs`].
    #[cfg(feature = "daemon")]
    fn test_env(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<std::ffi::OsString> {
        let vars: Vec<(String, std::ffi::OsString)> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), host_abs(v).into()))
            .collect();
        move |key| vars.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    /// The note for `vars` on a system with `windows` and `known` as its
    /// Local AppData folder, where only the folders in `existing` exist.
    #[cfg(feature = "daemon")]
    fn moved_note(
        windows: bool,
        known: Option<&str>,
        vars: &[(&str, &str)],
        existing: &[&str],
    ) -> Option<String> {
        let existing: Vec<PathBuf> = existing.iter().map(|p| host_abs(p)).collect();
        moved_data_root_note_from(windows, known.map(host_abs), test_env(vars), |dir| {
            existing.iter().any(|p| p == dir)
        })
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn a_moved_data_root_is_noted_on_windows_when_the_old_one_holds_data() {
        let xdg = [("XDG_DATA_HOME", "/x")];
        let note = moved_note(true, Some("/local"), &xdg, &["/local/llmman"]).expect("a note");
        let new = host_abs("/x").join("llmman");
        let old = host_abs("/local").join("llmman");
        assert!(note.contains(&new.display().to_string()), "{note}");
        assert!(note.contains(&old.display().to_string()), "{note}");
        assert!(note.contains("no longer read"), "{note}");
        assert!(note.contains("move "), "{note}");
        assert!(note.contains("unset XDG_DATA_HOME"), "{note}");
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn the_old_folder_is_found_the_way_the_data_root_finds_it_without_xdg_data_home() {
        let with = |vars: &[(&str, &str)], existing: &str| {
            let mut all = vec![("XDG_DATA_HOME", "/x")];
            all.extend_from_slice(vars);
            moved_note(true, None, &all, &[existing])
        };
        assert!(with(&[("LOCALAPPDATA", "/la")], "/la/llmman").is_some());
        assert!(with(&[("USERPROFILE", "/up")], "/up/AppData/Local/llmman").is_some());
        assert!(with(&[("LOCALAPPDATA", "/la")], "/up/AppData/Local/llmman").is_none());
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn a_moved_data_root_is_not_noted_when_it_is_not_a_surprise() {
        let old = ["/local/llmman"];
        let note = |windows, vars: &[(&str, &str)], existing: &[&str]| {
            moved_note(windows, Some("/local"), vars, existing)
        };
        let xdg = [("XDG_DATA_HOME", "/x")];
        // The case of the note, for the cases below to differ from.
        assert!(note(true, &xdg, &old).is_some());
        // Not Windows.
        assert_eq!(note(false, &xdg, &old), None);
        // No XDG_DATA_HOME, an empty one, a relative one.
        assert_eq!(note(true, &[], &old), None);
        assert_eq!(note(true, &[("XDG_DATA_HOME", "")], &old), None);
        assert_eq!(note(true, &[("XDG_DATA_HOME", "rel")], &old), None);
        // The new folder exists already.
        assert_eq!(note(true, &xdg, &["/local/llmman", "/x/llmman"]), None);
        // The old folder does not.
        assert_eq!(note(true, &xdg, &[]), None);
        assert_eq!(note(true, &xdg, &["/x"]), None);
        // XDG_DATA_HOME names the folder the data root is without it.
        assert_eq!(note(true, &[("XDG_DATA_HOME", "/local")], &old), None);
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn parse_env_path_returns_none_when_unset_or_blank() {
        assert_eq!(parse_env_path(None), None);
        assert_eq!(parse_env_path(Some("")), None);
        assert_eq!(parse_env_path(Some("   ")), None);
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn parse_env_path_trims_and_returns_the_given_path() {
        assert_eq!(
            parse_env_path(Some("  /custom/store  ")),
            Some(PathBuf::from("/custom/store"))
        );
    }

    #[test]
    fn parse_debug_enabled_recognizes_boolean_spellings() {
        assert!(!parse_debug_enabled(None));
        assert!(!parse_debug_enabled(Some("")));
        assert!(!parse_debug_enabled(Some("0")));
        assert!(!parse_debug_enabled(Some("false")));
        assert!(!parse_debug_enabled(Some("no")));
        assert!(!parse_debug_enabled(Some("off")));
        assert!(parse_debug_enabled(Some("1")));
        assert!(parse_debug_enabled(Some("true")));
        assert!(parse_debug_enabled(Some("YES")));
        assert!(parse_debug_enabled(Some("on")));
    }

    #[test]
    fn parse_debug_enabled_treats_any_nonzero_integer_as_enabled() {
        assert!(parse_debug_enabled(Some("2")));
        assert!(parse_debug_enabled(Some("-1")));
        assert!(!parse_debug_enabled(Some("not-a-number")));
    }

    #[test]
    fn parse_env_flag_is_false_when_unset_blank_or_explicitly_falsy() {
        assert!(!parse_env_flag(None));
        assert!(!parse_env_flag(Some("")));
        assert!(!parse_env_flag(Some("   ")));
        for falsy in ["0", "false", "no", "off", "FALSE", "Off", "  no  "] {
            assert!(!parse_env_flag(Some(falsy)), "{falsy:?} should be falsy");
        }
    }

    #[test]
    fn parse_env_flag_is_true_for_any_other_value() {
        for truthy in ["1", "true", "yes", "on", "anything"] {
            assert!(parse_env_flag(Some(truthy)), "{truthy:?} should be truthy");
        }
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn is_loopback_host_accepts_only_localhost_and_loopback_ips() {
        for local in [
            "localhost",
            "LOCALHOST",
            "127.0.0.1",
            "127.0.0.2",
            "::1",
            "[::1]",
            "0:0:0:0:0:0:0:1",
            "[0:0:0:0:0:0:0:1]",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
            "[::ffff:7f00:1]",
        ] {
            assert!(is_loopback_host(local), "{local:?} should be loopback");
        }
        for remote in [
            "",
            "hub.localhost",
            ".localhost",
            "localhost.",
            r"registry.example\.LOCALHOST",
            "0.0.0.0",
            "::",
            "[127.0.0.1]",
            "[localhost]",
            "[::1",
            "192.168.1.1",
            "example.com",
            "[2001:db8::1]",
            "::ffff:127.0.0.2",
            "[::ffff:127.0.0.2]",
            "[::ffff:192.168.1.1]",
            "[::127.0.0.1]",
        ] {
            assert!(!is_loopback_host(remote), "{remote:?} must not be loopback");
        }
    }
}
