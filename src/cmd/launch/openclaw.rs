//! `llmman launch openclaw`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Context;

use super::models::{remember_rows, rows_written, ModelEntry, ModelList};
use super::pi::provider_with_models;
use super::sandbox::State;
use super::{common, exec_with_env, find_on_path, run_with_env, server};
use crate::chat_template::EFFORT_LEVELS;

/// `$key` as openclaw reads a path: trimmed, `~` expanded, blank as unset.
fn env_path(env: impl Fn(&str) -> Option<String>, key: &str, home: &Path) -> Option<PathBuf> {
    let value = env(key)?;
    let value = value.trim();
    (!value.is_empty()).then(|| common::expand_tilde(value, home))
}

/// Where openclaw's config may be. A set variable is the only place openclaw
/// looks, so a file elsewhere is not its config even when that one is missing.
/// `.clawdbot` is openclaw's name before its rename.
fn config_paths(env: impl Fn(&str) -> Option<String>, home: &Path) -> Vec<PathBuf> {
    if let Some(path) = env_path(&env, "OPENCLAW_CONFIG_PATH", home) {
        return vec![path];
    }
    if let Some(dir) = env_path(&env, "OPENCLAW_STATE_DIR", home) {
        return vec![dir.join("openclaw.json")];
    }
    vec![
        home.join(".openclaw").join("openclaw.json"),
        home.join(".clawdbot").join("clawdbot.json"),
    ]
}

/// openclaw's state directory, that first, and its config. Of a config
/// elsewhere only the file: what is beside it is not openclaw's.
pub(super) fn state(env: impl Fn(&str) -> Option<String>, home: &Path) -> Vec<State> {
    let dir = env_path(&env, "OPENCLAW_STATE_DIR", home);
    let dir = dir.unwrap_or_else(|| home.join(".openclaw"));
    let legacy = home.join(".clawdbot");
    let mut state = vec![State::Dir(dir.clone())];
    // One of the two may be relative.
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.into());
    for path in config_paths(env, home) {
        if absolute(&path).starts_with(absolute(&dir)) {
            continue;
        }
        if !path.starts_with(&legacy) {
            state.push(State::Files(path));
        } else if legacy.is_dir() {
            state.push(State::Dir(legacy.clone()));
        }
    }
    state
}

/// Refuses a config that the active `--sandbox` does not give openclaw: a
/// container or VM only gets directories.
pub(super) fn check_sandbox(state: &[State]) -> anyhow::Result<()> {
    let config = state.iter().find_map(|state| match state {
        State::Files(config) => Some(config),
        State::Dir(_) => None,
    });
    if let Some(config) = config.filter(|_| super::sandbox::runs_from_image()) {
        anyhow::bail!(
            "this --sandbox only receives openclaw's state directory, and {} is outside it: \
             move it there or unset OPENCLAW_CONFIG_PATH",
            config.display()
        );
    }
    Ok(())
}

/// openclaw is node, so its home is the one `os.homedir()` reads,
/// `%USERPROFILE%` on Windows, which `dirs::home_dir` ignores: with that, the
/// config it wrote was never found and neither the primary model nor the
/// context window was set there.
fn onboarded_config() -> Option<PathBuf> {
    config_paths(|key| std::env::var(key).ok(), &crate::config::home_dir()?)
        .into_iter()
        .find(|path| path.exists())
}

/// What first-run onboarding is given: config, gateway and workspace, and no
/// model provider. Any other `--auth-choice` verifies a model against its
/// endpoint and may pull one itself (a multi-GB download for a hosted
/// launch); `skip` contacts nothing. [`with_models`] writes the provider on
/// every launch.
fn onboarding_args() -> Vec<String> {
    [
        "onboard",
        "--non-interactive",
        "--accept-risk",
        "--auth-choice",
        "skip",
        "--skip-health",
        "--skip-channels",
        "--skip-skills",
    ]
    .map(String::from)
    .to_vec()
}

/// The provider id openclaw bundles for llmman. An openclaw without it takes
/// the entry as a custom provider, which only needs an `apiKey`.
const OPENCLAW_PROVIDER: &str = "llmman";

/// The provider id used instead when the user's [`OPENCLAW_PROVIDER`] is for
/// another server ([`provider_for`]).
const OPENCLAW_SECOND_PROVIDER: &str = "llmman-launch";

/// The key openclaw documents for a daemon that needs none.
const OPENCLAW_API_KEY: &str = "llmman-local";

/// What openclaw is told a model costs, in US dollars per million tokens as
/// the catalog has it: nothing for a stored model, and for one whose price
/// the catalog does not publish.
fn openclaw_cost(cost: Option<crate::daemon::ModelCost>) -> serde_json::Value {
    let cost = cost.unwrap_or(crate::daemon::ModelCost {
        input: 0.0,
        output: 0.0,
        cache_read: None,
        cache_write: None,
        reasoning: None,
    });
    serde_json::json!({
        "input": cost.input,
        "output": cost.output,
        "cacheRead": cost.cache_read.unwrap_or(0.0),
        "cacheWrite": cost.cache_write.unwrap_or(0.0),
    })
}

/// One row as an openclaw model: the routed name as its id, the shown name as its name, and only
/// what is known (an absent key is left to openclaw). The window is both what it holds and
/// `contextTokens`, which openclaw otherwise caps at 32k for a local model.
fn openclaw_model(entry: &ModelEntry) -> serde_json::Value {
    let mut model = serde_json::json!({
        "id": entry.reference,
        "name": entry.shown(),
        "input": if entry.vision { vec!["text", "image"] } else { vec!["text"] },
        "cost": openclaw_cost(entry.cost),
    });
    if let Some(window) = entry.context_window {
        model["contextWindow"] = window.into();
        model["contextTokens"] = window.into();
    }
    if let Some(output) = entry.max_output {
        model["maxTokens"] = output.into();
    }
    if let Some(thinking) = &entry.thinking {
        model["reasoning"] = (!thinking.is_empty()).into();
    } else if hosted_levels_unknown(entry) {
        model["reasoning"] = true.into();
    }
    if let Some(tools) = entry.tools {
        model["compat"] = serde_json::json!({ "supportsTools": tools });
    }
    if let Some(levels) = thinking_level_map(entry) {
        model["thinkingLevelMap"] = levels;
    }
    model
}

/// Whether the row is a provider's model that the catalog says nothing about
/// the thinking levels of.
fn hosted_levels_unknown(entry: &ModelEntry) -> bool {
    entry.thinking.is_none() && entry.provider.is_some()
}

/// The `thinkingLevelMap` that makes openclaw's `/think` offer exactly the
/// levels llmman knows (and `off`): each is sent as spelled and the others are
/// `null`, which hides them. `off` is sent as `none` where the model has it,
/// as openclaw otherwise sends nothing and the model thinks. A switch-only
/// template's `thinking` is `medium`. `None` for a model that does not think
/// and for a local one whose levels nobody knows, which stays openclaw's to
/// guess. A hosted model whose levels nobody knows gets
/// [`crate::reasoning::PORTABLE_VARIANTS`], as pi does.
fn thinking_level_map(entry: &ModelEntry) -> Option<serde_json::Value> {
    if entry.thinking.as_ref().is_none_or(Vec::is_empty) && !hosted_levels_unknown(entry) {
        return None;
    }
    let variants = entry.variants();
    let offered = |level: &str| {
        variants
            .iter()
            .any(|v| v == level || (v == "thinking" && level == "medium"))
    };
    let mut map: serde_json::Map<String, serde_json::Value> = EFFORT_LEVELS
        .iter()
        .map(|level| {
            let sent = offered(level).then(|| serde_json::Value::from(*level));
            (level.to_string(), sent.unwrap_or(serde_json::Value::Null))
        })
        .collect();
    if offered("none") {
        map.insert("off".into(), "none".into());
    }
    Some(map.into())
}

/// Every model of the list as an openclaw model.
fn openclaw_rows(models: &ModelList) -> Vec<serde_json::Value> {
    models.entries().iter().map(openclaw_model).collect()
}

/// The `baseUrl` of the [`OPENCLAW_PROVIDER`] in `config`.
fn llmman_server(config: &serde_json::Value) -> Option<&str> {
    config["models"]["providers"][OPENCLAW_PROVIDER]["baseUrl"].as_str()
}

/// The provider id for `server` in `config`: [`OPENCLAW_PROVIDER`], unless
/// that one is for another server. On this machine it is not if a launch wrote
/// it, as it holds rows of `stale`: only the daemon's port has changed.
fn provider_for(config: &serde_json::Value, server: &str, stale: &HashSet<String>) -> &'static str {
    let parse = |url: &str| reqwest::Url::parse(url).ok();
    let (Some(entry), Some(server)) = (llmman_server(config).and_then(parse), parse(server)) else {
        return OPENCLAW_PROVIDER;
    };
    let local = |url: &reqwest::Url| url.host_str().is_some_and(crate::is_loopback_host);
    let both_local = local(&entry) && local(&server);
    let written = || {
        let rows = &config["models"]["providers"][OPENCLAW_PROVIDER]["models"];
        let mut ids = rows.as_array().into_iter().flatten();
        ids.any(|row| row["id"].as_str().is_some_and(|id| stale.contains(id)))
    };
    let same = (both_local || entry.host() == server.host())
        && entry.port_or_known_default() == server.port_or_known_default();
    if same || (both_local && written()) {
        OPENCLAW_PROVIDER
    } else {
        OPENCLAW_SECOND_PROVIDER
    }
}

/// `config` with `provider` ([`provider_for`]) holding every model of the list at `server` and the
/// first one as primary, on every launch rather than only the onboarding one, so `/model` offers
/// the rest. The rest of the config is kept: other providers, a key the user gave this one, and
/// its models that no launch wrote (`stale` names those one did).
fn with_models(
    config: &serde_json::Value,
    provider: &str,
    server: &str,
    models: &ModelList,
    stale: &HashSet<String>,
) -> serde_json::Value {
    use serde_json::{json, Value};
    let mut config = config.clone();
    let (Some(start), Some(root)) = (models.start(), config.as_object_mut()) else {
        return config;
    };
    let section = Value::Object(std::mem::take(common::object_under(root, "models")));
    let rows = openclaw_rows(models);
    let section = provider_with_models(&section, provider, &rows, false, stale, |provider| {
        provider.insert("baseUrl".into(), format!("{server}/v1").into());
        provider.insert("api".into(), "openai-completions".into());
        provider
            .entry("apiKey")
            .or_insert_with(|| OPENCLAW_API_KEY.into());
    });
    root.insert("models".into(), section);
    let primary = format!("{provider}/{}", start.reference);
    let defaults = common::object_under(common::object_under(root, "agents"), "defaults");
    match defaults.get_mut("model") {
        Some(Value::Object(m)) => {
            m.insert("primary".into(), primary.into());
        }
        // The older spelling, `"model": "llmman/..."`.
        Some(m @ Value::String(_)) => *m = primary.into(),
        _ => {
            defaults.insert("model".into(), json!({ "primary": primary }));
        }
    }
    config
}

/// The primary model of `config`, with its provider prefix.
fn primary_model(config: &serde_json::Value) -> Option<&str> {
    let model = config.pointer("/agents/defaults/model")?;
    model.as_str().or_else(|| model["primary"].as_str())
}

/// A line for each setting of the user's that differs between the configs:
/// the primary model, and the server an `llmman` provider pointed at; and one
/// if that provider was left to another server.
fn replaced(before: &serde_json::Value, after: &serde_json::Value) -> Vec<String> {
    let second = primary_model(after).and_then(|m| m.strip_prefix(OPENCLAW_SECOND_PROVIDER));
    let kept = second.and(llmman_server(after)).map(|url| {
        format!("llmman provider still at {url}, the models of this launch are under {OPENCLAW_SECOND_PROVIDER}")
    });
    [
        ("primary model", primary_model(before), primary_model(after)),
        (
            "llmman provider",
            llmman_server(before),
            llmman_server(after),
        ),
    ]
    .into_iter()
    .filter_map(|(what, old, new)| {
        let (old, new) = (old?, new?);
        (old != new).then(|| format!("{what} changed from {old} to {new}"))
    })
    .chain(kept)
    .collect()
}

/// `primary` without the prefix of a provider of llmman's, or the `ollama/`
/// that earlier versions of llmman wrote.
fn without_provider(primary: &str) -> &str {
    match primary.split_once('/') {
        Some((OPENCLAW_PROVIDER | OPENCLAW_SECOND_PROVIDER | "ollama", model)) => model,
        _ => primary,
    }
}

/// The model openclaw last ran: its primary model, without the provider
/// prefix.
pub(super) fn remembered_model() -> Option<String> {
    let text = std::fs::read_to_string(onboarded_config()?).ok()?;
    let config: serde_json::Value = serde_json::from_str(&text).ok()?;
    primary_model(&config).map(|primary| without_provider(primary).to_string())
}

/// Writes the model list into the config at `path`, an error if there is none;
/// returns what to tell the user ([`replaced`]).
fn write_models(
    path: Option<&Path>,
    server: &str,
    models: &ModelList,
) -> anyhow::Result<Vec<String>> {
    let path = path.context("no openclaw config found")?;
    let dir = path.parent().unwrap_or(Path::new(""));
    // A record for each config and provider: a row of the user's in one may
    // have the id of a row llmman wrote into another.
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let record = |provider: &str| format!("{name}-{provider}");
    let mut lines = Vec::new();
    let mut written = None;
    common::write_json_merged(path, "openclaw", |existing| {
        let stale = rows_written(dir, &record(OPENCLAW_PROVIDER));
        let provider = provider_for(existing, server, &stale);
        let stale = rows_written(dir, &record(provider));
        let updated = with_models(existing, provider, server, models, &stale);
        lines = replaced(existing, &updated);
        written = Some(provider);
        updated
    })?;
    // `None`: the config could not be read, and was left alone.
    if let Some(provider) = written {
        remember_rows(dir, &record(provider), &openclaw_rows(models))?;
    }
    Ok(lines)
}

/// The port openclaw's gateway listens on unless its environment or config
/// says otherwise.
const DEFAULT_GATEWAY_PORT: u16 = 18789;

/// Where openclaw's own UI looks for its gateway on this machine; `None` when
/// the config names a gateway elsewhere.
fn local_gateway_port(config: &serde_json::Value, env: Option<&str>) -> Option<u16> {
    if config.pointer("/gateway/mode").and_then(|m| m.as_str()) == Some("remote") {
        return None;
    }
    let configured = config.pointer("/gateway/port").and_then(|p| p.as_u64());
    env.and_then(|port| port.trim().parse().ok())
        .or_else(|| configured.and_then(|port| u16::try_from(port).ok()))
        .or(Some(DEFAULT_GATEWAY_PORT))
}

/// Whether openclaw's gateway answers, or is another machine's to run.
fn gateway_answers() -> bool {
    let config = onboarded_config()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    let env = std::env::var("OPENCLAW_GATEWAY_PORT").ok();
    local_gateway_port(&config, env.as_deref()).is_none_or(|port| {
        let addr = std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port));
        std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(2)).is_ok()
    })
}

/// The caller's arguments, or `chat` for a launch without any while no gateway
/// answers: bare `openclaw` opens a UI that can only talk to a gateway, which
/// onboarding does not start, and `chat` is the same UI without one.
fn openclaw_args(extra_args: &[String], gateway_answers: impl FnOnce() -> bool) -> Vec<String> {
    if extra_args.is_empty() && !gateway_answers() {
        vec!["chat".to_string()]
    } else {
        extra_args.to_vec()
    }
}

/// openclaw: runs its non-interactive onboarding once ([`onboarding_args`]),
/// then on every launch writes a provider holding the model list
/// ([`ModelList::for_slow_start`]) with the starting model as primary, and
/// hands off to it, in its local UI when no gateway runs ([`openclaw_args`]).
/// The gateway and channel setup are left to openclaw's own defaults.
pub(super) fn launch_openclaw(
    model: &str,
    models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_on_path("openclaw").ok_or_else(|| super::not_installed("openclaw"))?;

    if onboarded_config().is_none() {
        // Through run_with_env so a --sandbox onboards the copy it runs.
        let code = run_with_env(&bin, &onboarding_args(), &[])?;
        anyhow::ensure!(code == 0, "openclaw onboarding failed");
    }
    if !model.is_empty() {
        let models = &models.for_slow_start("openclaw");
        let lines = write_models(onboarded_config().as_deref(), &server(), models)
            .unwrap_or_else(|e| vec![format!("models not set: {e:#}")]);
        for line in lines {
            eprintln!("[llmman] openclaw: {line}");
        }
    }

    exec_with_env(&bin, &openclaw_args(extra_args, gateway_answers), &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_launch_without_a_gateway_opens_the_local_ui() {
        assert_eq!(openclaw_args(&[], || false), ["chat"]);
        assert!(openclaw_args(&[], || true).is_empty());
        let asked = ["agent".to_string(), "--local".to_string()];
        assert_eq!(
            openclaw_args(&asked, || panic!("nothing to look up")),
            asked
        );
    }

    #[test]
    fn the_gateway_is_looked_for_where_openclaw_looks() {
        let port = |config: serde_json::Value, env| local_gateway_port(&config, env);
        let configured = serde_json::json!({ "gateway": { "mode": "local", "port": 19000 } });
        assert_eq!(port(serde_json::json!({}), None), Some(18789));
        assert_eq!(port(configured.clone(), None), Some(19000));
        assert_eq!(port(configured, Some("19100")), Some(19100));
        let remote = serde_json::json!({ "gateway": { "mode": "remote", "port": 19000 } });
        assert_eq!(port(remote, None), None);
    }

    /// Onboarding with `--auth-choice ollama` and no `--custom-model-id` had
    /// openclaw pick gemma4 and pull it (over 5 GB) before the launch went on.
    /// `skip` registers no provider and so verifies and pulls nothing.
    #[test]
    fn onboarding_registers_no_model_provider_and_so_pulls_nothing() {
        let args = onboarding_args();
        assert_eq!(args[0], "onboard");
        let value_of = |flag: &str| {
            let at = args.iter().position(|a| a == flag).expect(flag);
            args[at + 1].as_str()
        };
        assert_eq!(value_of("--auth-choice"), "skip");
        for flag in ["--non-interactive", "--accept-risk", "--skip-health"] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        for flag in [
            "--custom-base-url",
            "--custom-model-id",
            "--custom-provider-id",
            "--install-daemon",
        ] {
            assert!(!args.iter().any(|a| a == flag), "{flag}");
        }
    }

    const SERVER: &str = "http://127.0.0.1:17434";

    /// A hosted row carries the catalog's prices; a stored one, and one with
    /// no price published, none.
    #[test]
    fn a_hosted_row_carries_the_catalogs_prices_and_others_none() {
        let priced = ModelEntry {
            cost: Some(crate::daemon::ModelCost {
                input: 3.0,
                output: 15.0,
                cache_read: Some(0.3),
                cache_write: None,
                reasoning: None,
            }),
            ..ModelEntry::unlisted("llmman.provider/alpha/agent")
        };
        assert_eq!(
            openclaw_model(&priced)["cost"],
            serde_json::json!({ "input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 0.0 })
        );
        assert_eq!(
            openclaw_model(&ModelEntry::unlisted("qwen3.5:0.8b"))["cost"],
            serde_json::json!({ "input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0 })
        );
    }

    fn row(reference: &str, window: Option<u64>) -> ModelEntry {
        ModelEntry {
            context_window: window,
            vision: reference.contains("vision"),
            thinking: Some(vec!["none".into(), "high".into()]),
            tools: Some(true),
            ..ModelEntry::unlisted(reference)
        }
    }

    fn list() -> ModelList {
        ModelList::of(vec![
            row("llmman.provider/anthropic/claude-x", Some(200_000)),
            row("qwen3.5:0.8b", Some(32768)),
            row("docker.io/ai/vision-model", None),
        ])
    }

    fn merged(config: &serde_json::Value, models: &ModelList) -> serde_json::Value {
        with_models(config, OPENCLAW_PROVIDER, SERVER, models, &HashSet::new())
    }

    #[test]
    fn the_provider_holds_every_model_and_the_first_is_primary() {
        let onboarded = serde_json::json!({
            "gateway": { "auth": { "token": "kept" } },
            "agents": { "defaults": {
                "workspace": "/w",
                "model": { "primary": "llmman/old", "fallbacks": ["openai/x"] },
            } },
        });
        let updated = merged(&onboarded, &list());
        let provider = &updated["models"]["providers"]["llmman"];
        assert_eq!(provider["baseUrl"], "http://127.0.0.1:17434/v1");
        assert_eq!(provider["api"], "openai-completions");
        assert_eq!(provider["apiKey"], "llmman-local");
        let rows = provider["models"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["id"], "llmman.provider/anthropic/claude-x");
        assert_eq!(rows[0]["name"], "hosted: anthropic/claude-x");
        assert_eq!(rows[0]["contextWindow"], 200_000);
        assert_eq!(rows[0]["contextTokens"], 200_000);
        assert_eq!(rows[1]["name"], "qwen3.5:0.8b");
        assert_eq!(rows[2]["input"], serde_json::json!(["text", "image"]));
        assert!(rows[2].get("contextWindow").is_none());
        assert_eq!(rows[0]["compat"]["supportsTools"], true);
        // Everything else stays.
        let defaults = &updated["agents"]["defaults"];
        assert_eq!(
            defaults["model"],
            serde_json::json!({
                "primary": "llmman/llmman.provider/anthropic/claude-x", "fallbacks": ["openai/x"]
            })
        );
        assert_eq!(defaults["workspace"], "/w");
        assert_eq!(updated["gateway"]["auth"]["token"], "kept");
    }

    /// An `ollama` provider was once overwritten at every launch.
    #[test]
    fn an_ollama_provider_of_the_users_is_unchanged() {
        let ollama = serde_json::json!({
            "baseUrl": "http://gpu-box:11434", "apiKey": "ollama-local", "api": "ollama",
            "models": [{ "id": "llama3.2", "name": "mine" }],
        });
        let config = serde_json::json!({
            "models": { "mode": "merge", "providers": { "ollama": ollama } },
            "agents": { "defaults": { "model": { "primary": "ollama/llama3.2" } } },
        });
        let updated = merged(&config, &list());
        assert_eq!(updated["models"]["providers"]["ollama"], ollama);
        assert_eq!(updated["models"]["mode"], "merge");
        assert!(updated["models"]["providers"]["llmman"].is_object());
    }

    /// The user's `llmman` provider for another server is theirs; one a launch
    /// wrote follows the daemon to its new port.
    #[test]
    fn a_llmman_provider_of_another_server_is_kept() {
        let launch = |config: &serde_json::Value, server: &str, stale: &HashSet<String>| {
            let provider = provider_for(config, server, stale);
            with_models(config, provider, server, &list(), stale)
        };
        let launched = launch(&serde_json::json!({}), SERVER, &HashSet::new());
        let stale: HashSet<String> = ["qwen3.5:0.8b".to_string()].into();
        let id = |config: &serde_json::Value, server: &str, stale: &HashSet<String>| {
            let updated = launch(config, server, stale);
            primary_model(&updated)
                .unwrap()
                .split_once('/')
                .unwrap()
                .0
                .to_string()
        };
        let moved = "http://127.0.0.1:17435";
        assert_eq!(id(&launched, moved, &stale), "llmman");
        assert_eq!(id(&launched, moved, &HashSet::new()), "llmman-launch");
        assert_eq!(
            id(&launched, "http://localhost:17434", &HashSet::new()),
            "llmman"
        );
        assert_eq!(
            id(&launched, "http://gpu-box:17434", &stale),
            "llmman-launch"
        );
        let no_url = serde_json::json!({ "models": { "providers": { "llmman": {} } } });
        assert_eq!(id(&no_url, SERVER, &stale), "llmman");

        let theirs = serde_json::json!({
            "baseUrl": "http://gpu-box:17434/v1", "apiKey": "k", "models": [{ "id": "qwen3.5:0.8b" }],
        });
        let config = serde_json::json!({
            "models": { "providers": { "llmman": theirs } },
            "agents": { "defaults": { "model": { "primary": "llmman/qwen3.5:0.8b" } } },
        });
        let updated = launch(&config, SERVER, &stale);
        let providers = &updated["models"]["providers"];
        assert_eq!(providers["llmman"], theirs);
        assert_eq!(
            providers["llmman-launch"]["baseUrl"],
            "http://127.0.0.1:17434/v1"
        );
        assert_eq!(
            providers["llmman-launch"]["models"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            replaced(&config, &updated),
            [
                "primary model changed from llmman/qwen3.5:0.8b \
                 to llmman-launch/llmman.provider/anthropic/claude-x",
                "llmman provider still at http://gpu-box:17434/v1, \
                 the models of this launch are under llmman-launch",
            ]
        );
        // From that server it is the launch's own again.
        assert_eq!(id(&config, "http://gpu-box:17434", &stale), "llmman");
    }

    /// Through the file: the user's key and model of the `llmman` provider
    /// stay, and the models of the previous launch go.
    #[test]
    fn a_later_launch_replaces_only_what_llmman_wrote() {
        let dir = super::super::test_temp_dir("openclaw-relaunch");
        let path = dir.join("openclaw.json");
        let config = serde_json::json!({ "models": { "providers": { "llmman": {
            "baseUrl": "http://localhost:17434/v1", "apiKey": "${LLMMAN_API_KEY}",
            "timeoutSeconds": 300, "models": [{ "id": "mine" }],
        } } } });
        std::fs::write(&path, config.to_string()).unwrap();
        let first = write_models(Some(&path), SERVER, &list()).unwrap();
        assert_eq!(
            first,
            ["llmman provider changed from http://localhost:17434/v1 to http://127.0.0.1:17434/v1"]
        );
        let next = ModelList::of(vec![row("qwen3.5:0.8b", Some(32768))]);
        let second = write_models(Some(&path), SERVER, &next).unwrap();
        assert_eq!(
            second,
            [
                "primary model changed from llmman/llmman.provider/anthropic/claude-x \
              to llmman/qwen3.5:0.8b"
            ]
        );
        assert!(write_models(Some(&path), SERVER, &next).unwrap().is_empty());
        let text = std::fs::read_to_string(&path).unwrap();
        let updated: serde_json::Value = serde_json::from_str(&text).unwrap();
        let provider = &updated["models"]["providers"]["llmman"];
        assert_eq!(provider["apiKey"], "${LLMMAN_API_KEY}");
        assert_eq!(provider["timeoutSeconds"], 300);
        let rows = provider["models"].as_array().unwrap();
        let ids: Vec<_> = rows.iter().map(|m| &m["id"]).collect();
        assert_eq!(ids, ["mine", "qwen3.5:0.8b"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// What one provider's launch wrote does not make the user's row of the
    /// same id in the other one llmman's, nor does a config left alone.
    #[test]
    fn a_row_is_llmmans_only_in_the_config_and_provider_it_wrote_it_to() {
        let dir = super::super::test_temp_dir("openclaw-rows");
        let path = dir.join("openclaw.json");
        let gpu = "http://gpu-box:17434";
        let config = serde_json::json!({ "models": { "providers": { "llmman": {
            "baseUrl": format!("{gpu}/v1"), "models": [{ "id": "mine" }],
        } } } });
        let with = |id: &str| ModelList::of(vec![row(id, Some(32768))]);
        let ids = |provider: &str| {
            let text = std::fs::read_to_string(&path).unwrap();
            let config: serde_json::Value = serde_json::from_str(&text).unwrap();
            let rows = config["models"]["providers"][provider]["models"].clone();
            let rows = rows.as_array().unwrap().iter();
            rows.map(|row| row["id"].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };
        std::fs::write(&path, config.to_string()).unwrap();
        write_models(Some(&path), SERVER, &with("mine")).unwrap();
        write_models(Some(&path), gpu, &with("other")).unwrap();
        assert_eq!(ids("llmman"), ["mine", "other"]);
        assert_eq!(ids("llmman-launch"), ["mine"]);

        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        write_models(Some(&path), gpu, &with("mine")).unwrap();
        std::fs::write(&path, text).unwrap();
        write_models(Some(&path), gpu, &with("new")).unwrap();
        assert_eq!(ids("llmman"), ["mine", "new"]);

        // Another config of the user's in the same directory.
        let other = dir.join("other.json");
        write_models(Some(&path), gpu, &with("mine")).unwrap();
        std::fs::write(&other, config.to_string()).unwrap();
        write_models(Some(&other), gpu, &with("new")).unwrap();
        let text = std::fs::read_to_string(&other).unwrap();
        assert!(text.contains("\"mine\""), "{text}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_launch_that_finds_no_config_says_so() {
        let err = write_models(None, SERVER, &list()).unwrap_err();
        assert_eq!(err.to_string(), "no openclaw config found");
    }

    #[test]
    fn the_last_model_is_read_under_both_provider_names() {
        assert_eq!(without_provider("llmman/qwen3.5:0.8b"), "qwen3.5:0.8b");
        assert_eq!(without_provider("ollama/qwen3.5:0.8b"), "qwen3.5:0.8b");
        assert_eq!(without_provider("llmman-launch/a/b"), "a/b");
        assert_eq!(
            without_provider("llmman/llmman.provider/openai/x"),
            "llmman.provider/openai/x"
        );
        assert_eq!(without_provider("openai/x"), "openai/x");
    }

    #[test]
    fn the_config_is_looked_for_where_openclaw_looks() {
        let home = Path::new("/home/me");
        let env = |set: &'static [(&str, &str)]| {
            move |key: &str| {
                let found = set.iter().find(|(name, _)| *name == key);
                found.map(|(_, value)| value.to_string())
            }
        };
        let paths = |set| config_paths(env(set), home);
        let state_of = |set| state(env(set), home);
        let default = [
            home.join(".openclaw").join("openclaw.json"),
            home.join(".clawdbot").join("clawdbot.json"),
        ];
        assert_eq!(paths(&[]), default);
        assert_eq!(paths(&[("OPENCLAW_STATE_DIR", " ")]), default);
        assert_eq!(state_of(&[]), [State::Dir(home.join(".openclaw"))]);

        let moved = &[("OPENCLAW_STATE_DIR", "~/state")];
        assert_eq!(paths(moved), [home.join("state").join("openclaw.json")]);
        assert_eq!(state_of(moved), [State::Dir(home.join("state"))]);

        let relative = &[
            ("OPENCLAW_STATE_DIR", "state"),
            ("OPENCLAW_CONFIG_PATH", "./state/my.json"),
        ];
        assert_eq!(state_of(relative), [State::Dir("state".into())]);

        let both = &[
            ("OPENCLAW_STATE_DIR", "/state"),
            ("OPENCLAW_CONFIG_PATH", "/etc/claw/my.json"),
        ];
        assert_eq!(paths(both), [PathBuf::from("/etc/claw/my.json")]);
        assert_eq!(
            state_of(both),
            [
                State::Dir("/state".into()),
                State::Files("/etc/claw/my.json".into())
            ]
        );
    }

    #[test]
    fn the_older_spelling_of_the_model_and_a_bare_config_are_handled() {
        let older = serde_json::json!({ "agents": { "defaults": { "model": "ollama/old" } } });
        assert_eq!(
            merged(&older, &list())["agents"]["defaults"]["model"],
            "llmman/llmman.provider/anthropic/claude-x"
        );
        let bare = merged(&serde_json::json!({}), &list());
        assert_eq!(
            bare["agents"]["defaults"]["model"]["primary"],
            "llmman/llmman.provider/anthropic/claude-x"
        );
        // A launch with no model changes nothing.
        let config = serde_json::json!({ "a": 1 });
        assert_eq!(merged(&config, &ModelList::default()), config);
    }

    #[test]
    fn the_config_holds_no_credential_of_a_provider() {
        let text = merged(&serde_json::json!({}), &list()).to_string();
        assert!(!text.contains("session") && !text.contains("sk-"));
    }

    /// openclaw's `/think` offers the levels the row's map leaves.
    #[test]
    fn a_thinking_row_maps_exactly_the_levels_llmman_knows_for_openclaws_think() {
        let with = |thinking: Option<&[&str]>| ModelEntry {
            thinking: thinking.map(|t| t.iter().map(|l| l.to_string()).collect()),
            ..ModelEntry::unlisted("llmman.provider/alpha/m")
        };
        let map = |entry: &ModelEntry| openclaw_model(entry)["thinkingLevelMap"].clone();
        // Sent as spelled; a level llmman does not know is hidden; `off` is
        // always there, and sent as `none` where the model has that.
        assert_eq!(
            map(&with(Some(&[
                "none", "low", "medium", "high", "xhigh", "max"
            ]))),
            serde_json::json!({
                "off": "none", "minimal": null, "low": "low", "medium": "medium",
                "high": "high", "xhigh": "xhigh", "max": "max"
            })
        );
        assert_eq!(
            map(&with(Some(&["low", "medium", "xhigh"]))),
            serde_json::json!({
                "minimal": null, "low": "low", "medium": "medium",
                "high": null, "xhigh": "xhigh", "max": null
            })
        );
        // A switch-only template's `thinking` is `medium`.
        assert_eq!(
            map(&with(Some(&["none", "thinking"]))),
            serde_json::json!({
                "off": "none", "minimal": null, "low": null, "medium": "medium",
                "high": null, "xhigh": null, "max": null
            })
        );
        // Not for a model that does not think, nor a local one nobody knows
        // the levels of: openclaw's own choice for it stands.
        let local = ModelEntry {
            provider: None,
            ..with(None)
        };
        for unmapped in [with(Some(&[])), local] {
            assert!(openclaw_model(&unmapped).get("thinkingLevelMap").is_none());
        }
        assert_eq!(openclaw_model(&with(Some(&[])))["reasoning"], false);
        // A provider's model with no reasoning data gets the ladder pi gets.
        let row = openclaw_model(&with(None));
        assert_eq!(row["reasoning"], true);
        assert_eq!(
            row["thinkingLevelMap"],
            serde_json::json!({
                "off": "none", "minimal": null, "low": "low", "medium": "medium",
                "high": "high", "xhigh": null, "max": null
            })
        );
        // Beside what else the row says.
        let mut tools = with(Some(&["low"]));
        tools.tools = Some(true);
        let row = openclaw_model(&tools);
        assert_eq!(row["compat"]["supportsTools"], true);
        assert_eq!(row["reasoning"], true);
        assert_eq!(row["thinkingLevelMap"]["low"], "low");
    }
}
