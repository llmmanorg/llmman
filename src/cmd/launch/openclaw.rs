//! `llmman launch openclaw`.

use std::path::PathBuf;

use super::models::{ModelEntry, ModelList};
use super::{common, exec_with_env, find_on_path, run_with_env, server};
use crate::chat_template::EFFORT_LEVELS;
use crate::providers;

/// `.clawdbot` is openclaw's name before its rename. openclaw is node, so its
/// home is the one `os.homedir()` reads, `%USERPROFILE%` on Windows, which
/// `dirs::home_dir` ignores: with that, the config it wrote was never found
/// and neither the primary model nor the context window was set there.
fn onboarded_config() -> Option<PathBuf> {
    let home = crate::config::home_dir()?;
    [
        home.join(".openclaw").join("openclaw.json"),
        home.join(".clawdbot").join("clawdbot.json"),
    ]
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

/// The provider's `baseUrl` is the daemon's address without the `/v1`.
fn base_url(url: &str) -> &str {
    let url = url.trim_end_matches('/');
    url.strip_suffix("/v1").unwrap_or(url)
}

/// The provider onboarding writes, and the one openclaw signs in to without
/// a credential of its own (a provider of another name is refused as
/// unauthenticated). Every launch points it at the daemon.
const OPENCLAW_PROVIDER: &str = "ollama";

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
/// `null`, which hides them (`compat.supportedReasoningEfforts` is not read
/// for `api: ollama`). A switch-only template's `thinking` is `medium`. `None`
/// for a model that does not think and for a local one whose levels nobody
/// knows, which stays openclaw's to guess. A hosted model whose levels nobody
/// knows gets [`crate::reasoning::PORTABLE_VARIANTS`], as pi does.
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
    let map: serde_json::Map<String, serde_json::Value> = EFFORT_LEVELS
        .iter()
        .map(|level| {
            let sent = offered(level).then(|| serde_json::Value::from(*level));
            (level.to_string(), sent.unwrap_or(serde_json::Value::Null))
        })
        .collect();
    Some(map.into())
}

/// `config` with the `ollama` provider holding every model of the list at `server` and the first
/// one as primary, on every launch rather than only the onboarding one, so `/model` offers the
/// rest. The rest of the config is kept.
fn with_models(config: &serde_json::Value, server: &str, models: &ModelList) -> serde_json::Value {
    use serde_json::{json, Map, Value};
    fn child<'a>(map: &'a mut Map<String, Value>, key: &str) -> Option<&'a mut Map<String, Value>> {
        map.entry(key).or_insert_with(|| json!({})).as_object_mut()
    }
    let mut config = config.clone();
    let Some(start) = models.start() else {
        return config;
    };
    let rows: Vec<Value> = models.entries().iter().map(openclaw_model).collect();
    let providers = config
        .as_object_mut()
        .and_then(|c| child(c, "models"))
        .and_then(|m| child(m, "providers"));
    if let Some(providers) = providers {
        let provider = providers
            .entry(OPENCLAW_PROVIDER)
            .or_insert_with(|| json!({}));
        if let Some(provider) = provider.as_object_mut() {
            // What every integration holds for a model llmman serves. The
            // `ollama-local` marker onboarding writes would be taken for
            // a provider's key and forwarded to it.
            provider.insert("apiKey".into(), providers::PLACEHOLDER_API_KEY.into());
            provider.insert("baseUrl".into(), base_url(server).into());
            provider.insert("api".into(), "ollama".into());
            provider.insert("models".into(), rows.into());
        }
    }
    let primary = format!("{OPENCLAW_PROVIDER}/{}", start.reference);
    let defaults = config
        .as_object_mut()
        .and_then(|c| child(c, "agents"))
        .and_then(|a| child(a, "defaults"));
    if let Some(defaults) = defaults {
        match defaults.get_mut("model") {
            Some(Value::Object(m)) => {
                m.insert("primary".into(), primary.into());
            }
            // The older spelling, `"model": "ollama/..."`.
            Some(m @ Value::String(_)) => *m = primary.into(),
            _ => {
                defaults.insert("model".into(), json!({ "primary": primary }));
            }
        }
    }
    config
}

/// The model openclaw last ran: its primary model, without the provider
/// prefix.
pub(super) fn remembered_model() -> Option<String> {
    let text = std::fs::read_to_string(onboarded_config()?).ok()?;
    let config: serde_json::Value = serde_json::from_str(&text).ok()?;
    let model = config.pointer("/agents/defaults/model")?;
    let primary = model.as_str().or_else(|| model["primary"].as_str())?;
    let provider_prefix = format!("{OPENCLAW_PROVIDER}/");
    Some(
        primary
            .strip_prefix(provider_prefix.as_str())
            .unwrap_or(primary)
            .to_string(),
    )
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
    let bin =
        find_on_path("openclaw").ok_or_else(|| anyhow::anyhow!("openclaw is not installed"))?;

    if onboarded_config().is_none() {
        // Through run_with_env so a --sandbox onboards the copy it runs.
        let code = run_with_env(&bin, &onboarding_args(), &[])?;
        anyhow::ensure!(code == 0, "openclaw onboarding failed");
    }
    if let (false, Some(config)) = (model.is_empty(), onboarded_config()) {
        let server = server();
        let models = &models.for_slow_start("openclaw");
        if let Err(e) = common::write_json_merged(&config, "openclaw", |existing| {
            with_models(existing, &server, models)
        }) {
            eprintln!("[llmman] openclaw: models not set: {e:#}");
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

    #[test]
    fn the_provider_holds_every_model_and_the_first_is_primary() {
        let onboarded = serde_json::json!({
            "gateway": { "auth": { "token": "kept" } },
            "models": { "providers": { "ollama": { "baseUrl": "http://elsewhere:11434", "apiKey": "ollama-local" } } },
            "agents": { "defaults": { "workspace": "/w", "model": { "primary": "ollama/old" } } },
        });
        let updated = with_models(&onboarded, &format!("{SERVER}/v1"), &list());
        let provider = &updated["models"]["providers"]["ollama"];
        assert_eq!(provider["baseUrl"], SERVER);
        assert_eq!(provider["api"], "ollama");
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
        assert_eq!(
            updated["agents"]["defaults"]["model"]["primary"],
            "ollama/llmman.provider/anthropic/claude-x"
        );
        // Everything else stays, the provider's own credential included.
        assert_eq!(updated["agents"]["defaults"]["workspace"], "/w");
        assert_eq!(updated["gateway"]["auth"]["token"], "kept");
        assert_eq!(provider["apiKey"], "llmman");
        // A second launch on another model replaces the list and the primary.
        let again = with_models(
            &updated,
            SERVER,
            &ModelList::of(vec![row("qwen3.5:0.8b", Some(32768))]),
        );
        assert_eq!(
            again["models"]["providers"]["ollama"]["models"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            again["agents"]["defaults"]["model"]["primary"],
            "ollama/qwen3.5:0.8b"
        );
    }

    #[test]
    fn the_older_spelling_of_the_model_and_a_bare_config_are_handled() {
        let mut older = serde_json::json!({ "agents": { "defaults": { "model": "ollama/old" } } });
        older = with_models(&older, SERVER, &list());
        assert_eq!(
            older["agents"]["defaults"]["model"],
            "ollama/llmman.provider/anthropic/claude-x"
        );
        let bare = with_models(&serde_json::json!({}), SERVER, &list());
        assert_eq!(
            bare["agents"]["defaults"]["model"]["primary"],
            "ollama/llmman.provider/anthropic/claude-x"
        );
        // A launch with no model changes nothing.
        let config = serde_json::json!({ "a": 1 });
        assert_eq!(with_models(&config, SERVER, &ModelList::default()), config);
    }

    #[test]
    fn the_config_holds_no_credential_of_a_provider() {
        let text =
            serde_json::to_string(&with_models(&serde_json::json!({}), SERVER, &list())).unwrap();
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
        // Sent as spelled; a level llmman does not know is hidden; `none` is
        // `off`, which is always there.
        assert_eq!(
            map(&with(Some(&[
                "none", "low", "medium", "high", "xhigh", "max"
            ]))),
            serde_json::json!({
                "minimal": null, "low": "low", "medium": "medium",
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
                "minimal": null, "low": null, "medium": "medium",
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
                "minimal": null, "low": "low", "medium": "medium",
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
