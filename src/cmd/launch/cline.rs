//! `llmman launch cline`.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Context;

use super::models::{ModelEntry, ModelList};
use super::{accepts_prompt, env_dir, exec_with_env, find_on_path, node_user_profile, server};

const CLINE_NPM_INSTALL_ARGS: &[&str] = &["install", "-g", "cline@latest"];
const CLINE_INSTALL_PROMPT: &str = "Cline is not installed. Install with npm? [y/N] ";
const CLINE_INSTALL_CANCELLED: &str = "cline installation cancelled";

/// Offers the official npm install when Cline is missing. This runs before
/// the daemon starts, so declining or lacking npm has no model-pull side
/// effects. Re-resolving from PATH after npm exits also catches a global npm
/// prefix that the current shell does not yet know about.
pub(super) fn ensure_cline_installed() -> anyhow::Result<()> {
    use std::io::{BufRead, IsTerminal, Write};

    if find_on_path("cline").is_some() {
        return Ok(());
    }
    let npm = find_on_path("npm").ok_or_else(|| {
        anyhow::anyhow!(
            "cline is not installed and npm is not on PATH\n\n\
             Install Node.js from https://nodejs.org/, then re-run:\n  \
             llmman launch cline"
        )
    })?;
    anyhow::ensure!(
        std::io::stdin().is_terminal() && std::io::stderr().is_terminal(),
        "cline is not installed\n\nInstall it with:\n  npm install -g cline@latest\n\n\
         Then re-run:\n  llmman launch cline"
    );

    eprint!("{CLINE_INSTALL_PROMPT}");
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().lock().read_line(&mut answer)?;
    anyhow::ensure!(accepts_prompt(&answer), CLINE_INSTALL_CANCELLED);

    eprintln!("\nInstalling Cline...");
    let status = Command::new(&npm)
        .args(CLINE_NPM_INSTALL_ARGS)
        .status()
        .with_context(|| format!("failed to run {}", npm.display()))?;
    anyhow::ensure!(status.success(), "failed to install cline: {status}");
    let cline = find_on_path("cline").ok_or_else(|| {
        anyhow::anyhow!(
            "cline was installed but the binary was not found on PATH\n\n\
         You may need to restart your shell"
        )
    })?;
    let version = Command::new(&cline)
        .arg("--version")
        .status()
        .with_context(|| format!("failed to run {} --version", cline.display()))?;
    anyhow::ensure!(
        version.success(),
        "cline was installed but failed to start ({version})"
    );
    eprintln!("Cline installed successfully\n");
    Ok(())
}

/// cline: merge llmman's Ollama route into Cline's own settings, then pass
/// through exactly the arguments supplied after `--`. Cline reads both the
/// current provider store and legacy global-state fields, so keep them in
/// sync while preserving unrelated user settings in each file.
///
/// Every model of `models` is registered for that route in Cline's
/// `models.json`, so its `/model` picker offers them; Cline sends the entry's
/// `id`, the reference, as the model name. The stored key stays absent: Cline
/// reaches the daemon without one, and a hosted model is served from the key
/// the daemon holds.
pub(super) fn launch_cline(
    model: &str,
    models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_on_path("cline").ok_or_else(|| anyhow::anyhow!("cline is not installed"))?;
    write_cline_settings(model, models)?;
    exec_with_env(&bin, extra_args, &[])
}

/// Cline's own resolution: `CLINE_DIR || path.join(os.homedir(), ".cline")`.
/// Node's `os.homedir()` reads `USERPROFILE` on Windows, which
/// `dirs::home_dir` ignores; disagreeing with Cline there means it
/// never sees the settings and exits "Not authenticated".
pub(super) fn cline_dir() -> anyhow::Result<PathBuf> {
    resolve_cline_dir(env_dir("CLINE_DIR"), node_user_profile(), || {
        dirs::home_dir().context("no home directory")
    })
}

fn resolve_cline_dir(
    cline_dir: Option<PathBuf>,
    user_profile: Option<PathBuf>,
    home: impl FnOnce() -> anyhow::Result<PathBuf>,
) -> anyhow::Result<PathBuf> {
    if let Some(dir) = cline_dir {
        return Ok(dir);
    }
    Ok(match user_profile {
        Some(profile) => profile,
        None => home()?,
    }
    .join(".cline"))
}

pub(super) fn cline_data_dir() -> anyhow::Result<PathBuf> {
    Ok(cline_dir()?.join("data"))
}

fn write_cline_settings(model: &str, models: &ModelList) -> anyhow::Result<()> {
    let server = server();
    let now = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    write_cline_at(&cline_data_dir()?, model, &server, &now, models)
}

/// The route and the list it leads to: the list first, so that a write
/// that fails leaves no route to a model Cline has not been told of.
fn write_cline_at(
    data_dir: &Path,
    model: &str,
    server: &str,
    now: &str,
    models: &ModelList,
) -> anyhow::Result<()> {
    write_cline_models_at(data_dir, models)?;
    write_cline_settings_at(data_dir, model, server, now)
}

/// How long Cline's Ollama provider waits for a response to *start*, in
/// ms. Through llmman it also has to cover llama-server prefilling
/// Cline's ~12k-token system prompt, since no bytes are sent before the
/// first token: on CPU that takes minutes (a 4-vCPU aarch64 runner
/// manages ~44 tok/s even on a 0.8B model), and llmman's own load
/// deadline is already 20 minutes. In CI run 35602511987 Cline dropped
/// its first request 5:00 into the prefill and re-sent it. 30 minutes
/// covers load plus a long prefill; connection failures still fail fast,
/// and a user-set value is kept.
///
/// Written twice, since Cline has read it from two places: older versions
/// from `providers.ollama.settings.timeout` (default 5 minutes), and 2.18
/// from `requestTimeoutMs` in `globalState.json`, whose Ollama handler
/// falls back to 30 seconds without it. In CI run 38123323946 every
/// aarch64 Cline request timed out that way and was re-sent mid-prefill.
const CLINE_RESPONSE_START_TIMEOUT_MS: u64 = 30 * 60 * 1000;

fn read_cline_json(path: &Path) -> anyhow::Result<(Option<Vec<u8>>, serde_json::Value)> {
    let raw = match std::fs::read(path) {
        Ok(raw) => Some(raw),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let document = match raw.as_deref().map(|bytes| String::from_utf8_lossy(bytes)) {
        None => serde_json::json!({}),
        Some(text) if text.trim().is_empty() => serde_json::json!({}),
        Some(text) => serde_json::from_str(&text)
            .with_context(|| format!("parse {} as JSON", path.display()))?,
    };
    anyhow::ensure!(
        document.is_object(),
        "{} is not a JSON object",
        path.display()
    );
    Ok((raw, document))
}

/// Writes a changed Cline JSON document atomically, copying the exact prior
/// bytes to `<name>.json.bak` before replacing it.
fn write_cline_json(
    path: &Path,
    raw: Option<&[u8]>,
    before: &serde_json::Value,
    after: &serde_json::Value,
) -> anyhow::Result<()> {
    if before == after {
        return Ok(());
    }
    let parent = path
        .parent()
        .context("Cline settings path has no directory")?;
    std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    if let Some(raw) = raw {
        let backup = path.with_extension("json.bak");
        std::fs::write(&backup, raw)
            .with_context(|| format!("back up {} to {}", path.display(), backup.display()))?;
    }
    let mut contents = serde_json::to_vec_pretty(after).context("serialize Cline settings")?;
    contents.push(b'\n');
    crate::fsutil::write_atomic(path, &contents)
        .with_context(|| format!("write {}", path.display()))
}

fn write_cline_settings_at(
    data_dir: &Path,
    model: &str,
    server: &str,
    now: &str,
) -> anyhow::Result<()> {
    let providers_path = data_dir.join("settings/providers.json");
    let (providers_raw, mut providers_document) = read_cline_json(&providers_path)?;
    let providers_before = providers_document.clone();
    let base_url = format!("{server}/v1");
    let route_changed = providers_document
        .pointer("/providers/ollama/settings/model")
        .and_then(serde_json::Value::as_str)
        != Some(model)
        || providers_document
            .pointer("/providers/ollama/settings/baseUrl")
            .and_then(serde_json::Value::as_str)
            != Some(base_url.as_str())
        || providers_document
            .pointer("/providers/ollama/settings/timeout")
            .is_none();

    let root = providers_document
        .as_object_mut()
        .expect("read_cline_json returns an object");
    root.insert("version".to_string(), serde_json::json!(1));
    root.insert("lastUsedProvider".to_string(), serde_json::json!("ollama"));
    let providers = root
        .entry("providers")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline providers is not a JSON object")?;
    let ollama = providers
        .entry("ollama")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline providers.ollama is not a JSON object")?;
    let settings = ollama
        .entry("settings")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline providers.ollama.settings is not a JSON object")?;
    settings.insert("provider".to_string(), serde_json::json!("ollama"));
    settings.insert("model".to_string(), serde_json::json!(model));
    settings.insert("baseUrl".to_string(), serde_json::json!(base_url));
    settings
        .entry("timeout")
        .or_insert_with(|| serde_json::json!(CLINE_RESPONSE_START_TIMEOUT_MS));
    settings.shift_remove("apiKey");
    ollama.insert("tokenSource".to_string(), serde_json::json!("manual"));
    if route_changed {
        ollama.insert("updatedAt".to_string(), serde_json::json!(now));
    }
    write_cline_json(
        &providers_path,
        providers_raw.as_deref(),
        &providers_before,
        &providers_document,
    )?;

    let global_state_path = data_dir.join("globalState.json");
    let (global_raw, mut global_document) = read_cline_json(&global_state_path)?;
    let global_before = global_document.clone();
    let global = global_document
        .as_object_mut()
        .expect("read_cline_json returns an object");
    for key in [
        "ollamaBaseUrl",
        "actModeOllamaBaseUrl",
        "planModeOllamaBaseUrl",
    ] {
        global.insert(key.to_string(), serde_json::json!(server));
    }
    for key in ["actModeApiProvider", "planModeApiProvider"] {
        global.insert(key.to_string(), serde_json::json!("ollama"));
    }
    for key in ["actModeOllamaModelId", "planModeOllamaModelId"] {
        global.insert(key.to_string(), serde_json::json!(model));
    }
    global.insert("welcomeViewCompleted".to_string(), serde_json::json!(true));
    global
        .entry("requestTimeoutMs")
        .or_insert_with(|| serde_json::json!(CLINE_RESPONSE_START_TIMEOUT_MS));
    write_cline_json(
        &global_state_path,
        global_raw.as_deref(),
        &global_before,
        &global_document,
    )
}

/// What starts the key of every model entry llmman registers, so the next
/// launch replaces them, and only them: models the user added by hand
/// beside them stay.
const CLINE_MODEL_KEY_PREFIX: &str = "llmman/";

/// Registers every model of `models` under `providers.ollama.models` of `settings/models.json`.
/// Cline lists them beside the stored ones it finds at `/api/tags`; an entry of the same `id`
/// replaces it.
fn write_cline_models_at(data_dir: &Path, models: &ModelList) -> anyhow::Result<()> {
    let path = data_dir.join("settings/models.json");
    let (raw, mut document) = read_cline_json(&path)?;
    let before = document.clone();
    let root = document
        .as_object_mut()
        .expect("read_cline_json returns an object");
    root.entry("version")
        .or_insert_with(|| serde_json::json!(1));
    let registered = root
        .entry("providers")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline models.json providers is not a JSON object")?
        .entry("ollama")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline models.json providers.ollama is not a JSON object")?
        .entry("models")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("Cline models.json providers.ollama.models is not a JSON object")?;
    registered.retain(|key, _| !key.starts_with(CLINE_MODEL_KEY_PREFIX));
    let name = models.display_namer();
    let keys = models.unique_keys(|entry| format!("{CLINE_MODEL_KEY_PREFIX}{}", entry.label()));
    for (entry, key) in models.entries().iter().zip(keys) {
        registered.insert(key, cline_model(entry, &name(entry)));
    }
    write_cline_json(&path, raw.as_deref(), &before, &document)
}

/// One registered model. Cline takes one reasoning effort for the whole provider, so a model's
/// levels only decide whether it thinks.
fn cline_model(entry: &ModelEntry, name: &str) -> serde_json::Value {
    let mut model = serde_json::json!({
        "id": entry.reference,
        "name": name,
        "supportsVision": entry.vision,
        "supportsReasoning": !entry.variants().is_empty(),
        "capabilities": if entry.tools == Some(false) { vec![] } else { vec!["tools"] },
    });
    if let Some(window) = entry.context_window {
        model["contextWindow"] = window.into();
    }
    if let Some(max_output) = entry.max_output {
        model["maxTokens"] = max_output.into();
    }
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cline_settings_merge_ollama_and_preserve_user_state() {
        let root = std::env::temp_dir().join(format!(
            "llmman-cline-settings-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let providers_path = root.join("settings/providers.json");
        let global_path = root.join("globalState.json");
        let model = r#"org/model.\"quoted\""#;
        let providers_original = r#"{
  "version": 7,
  "lastUsedProvider": "anthropic",
  "mine": true,
  "providers": {
    "anthropic": { "settings": { "model": "mine" } },
    "ollama": {
      "settings": { "provider": "ollama", "model": "old", "baseUrl": "http://old", "apiKey": "delete-me", "keep": 1 },
      "updatedAt": "2000-01-01T00:00:00Z",
      "other": true
    }
  }
}"#;
        let global_original = r#"{"theme":"mine","welcomeViewCompleted":false}"#;
        std::fs::create_dir_all(providers_path.parent().unwrap()).unwrap();
        std::fs::write(&providers_path, providers_original).unwrap();
        std::fs::write(&global_path, global_original).unwrap();

        write_cline_settings_at(
            &root,
            model,
            "http://127.0.0.1:17434",
            "2026-09-20T06:00:00Z",
        )
        .unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&providers_path).unwrap()).unwrap();
        let entry = &parsed["providers"]["ollama"];
        assert_eq!(parsed["version"], 1);
        assert_eq!(parsed["lastUsedProvider"], "ollama");
        assert_eq!(parsed["mine"], true);
        assert_eq!(
            parsed["providers"]["anthropic"]["settings"]["model"],
            "mine"
        );
        assert_eq!(entry["settings"]["provider"], "ollama");
        assert_eq!(entry["settings"]["model"], model);
        assert_eq!(entry["settings"]["baseUrl"], "http://127.0.0.1:17434/v1");
        assert_eq!(entry["settings"]["keep"], 1);
        assert_eq!(
            entry["settings"]["timeout"], CLINE_RESPONSE_START_TIMEOUT_MS,
            "a missing response-start timeout gets llmman's slow-prefill default"
        );
        assert!(entry["settings"].get("apiKey").is_none());
        assert_eq!(entry["tokenSource"], "manual");
        assert_eq!(entry["updatedAt"], "2026-09-20T06:00:00Z");
        assert_eq!(entry["other"], true);
        assert_eq!(
            std::fs::read_to_string(root.join("settings/providers.json.bak")).unwrap(),
            providers_original
        );

        let global: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&global_path).unwrap()).unwrap();
        assert_eq!(global["theme"], "mine");
        assert_eq!(global["ollamaBaseUrl"], "http://127.0.0.1:17434");
        assert_eq!(global["actModeApiProvider"], "ollama");
        assert_eq!(global["planModeApiProvider"], "ollama");
        assert_eq!(global["actModeOllamaModelId"], model);
        assert_eq!(global["planModeOllamaModelId"], model);
        assert_eq!(global["actModeOllamaBaseUrl"], "http://127.0.0.1:17434");
        assert_eq!(global["planModeOllamaBaseUrl"], "http://127.0.0.1:17434");
        assert_eq!(global["welcomeViewCompleted"], true);
        assert_eq!(
            global["requestTimeoutMs"], CLINE_RESPONSE_START_TIMEOUT_MS,
            "a missing response-start timeout gets llmman's slow-prefill default"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("globalState.json.bak")).unwrap(),
            global_original
        );

        let providers_written = std::fs::read(&providers_path).unwrap();
        let global_written = std::fs::read(&global_path).unwrap();
        write_cline_settings_at(
            &root,
            model,
            "http://127.0.0.1:17434",
            "2026-09-20T07:00:00Z",
        )
        .unwrap();
        assert_eq!(std::fs::read(&providers_path).unwrap(), providers_written);
        assert_eq!(std::fs::read(&global_path).unwrap(), global_written);

        write_cline_settings_at(
            &root,
            "new-model",
            "http://127.0.0.1:17434",
            "2026-09-20T08:00:00Z",
        )
        .unwrap();
        let changed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&providers_path).unwrap()).unwrap();
        assert_eq!(
            changed["providers"]["ollama"]["updatedAt"],
            "2026-09-20T08:00:00Z"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cline_settings_keep_a_user_set_response_start_timeout() {
        let root = std::env::temp_dir().join(format!(
            "llmman-cline-timeout-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let providers_path = root.join("settings/providers.json");
        std::fs::create_dir_all(providers_path.parent().unwrap()).unwrap();
        std::fs::write(
            &providers_path,
            r#"{"providers":{"ollama":{"settings":{"timeout":45000}}}}"#,
        )
        .unwrap();
        let global_path = root.join("globalState.json");
        std::fs::write(&global_path, r#"{"requestTimeoutMs":90000}"#).unwrap();

        write_cline_settings_at(
            &root,
            "some-model",
            "http://127.0.0.1:17434",
            "2026-09-20T06:00:00Z",
        )
        .unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&providers_path).unwrap()).unwrap();
        assert_eq!(parsed["providers"]["ollama"]["settings"]["timeout"], 45000);
        let global: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&global_path).unwrap()).unwrap();
        assert_eq!(global["requestTimeoutMs"], 90000);
        let _ = std::fs::remove_dir_all(root);
    }

    fn hosted(provider: &str, id: &str) -> ModelEntry {
        ModelEntry::unlisted(&crate::providers::format_remote_ref(provider, id))
    }

    fn registered(root: &Path) -> serde_json::Map<String, serde_json::Value> {
        let text = std::fs::read_to_string(root.join("settings/models.json")).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        parsed["providers"]["ollama"]["models"]
            .as_object()
            .unwrap()
            .clone()
    }

    /// A failure of the second write must not leave the route (the
    /// provider settings that start Cline on the model) without the list.
    #[test]
    fn a_failed_list_write_leaves_no_route_to_it() {
        let root = super::super::test_temp_dir("cline-order");
        // A directory where the list's file goes: writing it fails.
        std::fs::create_dir_all(root.join("settings/models.json")).unwrap();
        let list = ModelList::of(vec![ModelEntry::unlisted("docker.io/ai/qwen3.5:0.8b")]);
        let written = write_cline_at(&root, "m", "http://h", "2026-09-20T06:00:00Z", &list);
        assert!(written.is_err());
        assert!(!root.join("settings/providers.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cline_registers_every_model_with_what_the_catalog_says() {
        let root = super::super::test_temp_dir("cline-models");
        let rich = ModelEntry {
            context_window: Some(200_000),
            max_output: Some(8000),
            thinking: Some(vec!["low".into(), "high".into()]),
            vision: true,
            tools: Some(true),
            ..hosted("alpha", "rich")
        };
        let plain = ModelEntry {
            thinking: Some(Vec::new()),
            tools: Some(false),
            ..hosted("alpha", "plain")
        };
        let stored = ModelEntry::unlisted("docker.io/ai/qwen3.5:0.8b");
        let list = ModelList::of(vec![stored.clone(), rich.clone(), plain.clone()]);
        write_cline_models_at(&root, &list).unwrap();

        let models = registered(&root);
        assert_eq!(models.len(), 3);
        let by_id = |id: &str| {
            models
                .values()
                .find(|m| m["id"] == id)
                .unwrap_or_else(|| panic!("{id} is not registered"))
        };
        // The id is what Cline sends as the model name: the reference.
        let rich = by_id(&rich.reference);
        assert_eq!(rich["name"], "rich");
        assert_eq!(rich["contextWindow"], 200_000);
        assert_eq!(rich["maxTokens"], 8000);
        assert_eq!(rich["supportsVision"], true);
        assert_eq!(rich["supportsReasoning"], true);
        assert_eq!(rich["capabilities"], serde_json::json!(["tools"]));
        let plain = by_id(&plain.reference);
        assert_eq!(plain["supportsVision"], false);
        assert_eq!(plain["supportsReasoning"], false);
        assert_eq!(plain["capabilities"], serde_json::json!([]));
        assert!(plain.get("contextWindow").is_none());
        assert!(plain.get("maxTokens").is_none());
        assert_eq!(by_id("docker.io/ai/qwen3.5:0.8b")["name"], "qwen3.5:0.8b");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cline_keeps_models_of_the_same_id_from_different_providers_apart() {
        let root = super::super::test_temp_dir("cline-twins");
        let list = ModelList::of(vec![
            hosted("alpha", "gpt"),
            hosted("beta", "gpt"),
            ModelEntry::unlisted("gpt"),
        ]);
        write_cline_models_at(&root, &list).unwrap();
        let models = registered(&root);
        assert_eq!(models.len(), 3);
        let mut names: Vec<&str> = models
            .values()
            .map(|m| m["name"].as_str().unwrap())
            .collect();
        names.sort_unstable();
        assert_eq!(names, ["alpha/gpt", "beta/gpt", "gpt"]);
        let _ = std::fs::remove_dir_all(root);
    }

    /// The route's selection is the starting model, which is also the first
    /// row of the registered ones.
    #[test]
    fn cline_starts_on_the_first_model_of_the_list() {
        let root = super::super::test_temp_dir("cline-start");
        let list = ModelList::of(vec![hosted("alpha", "first"), hosted("beta", "second")]);
        let start = list.start().unwrap().reference.clone();
        write_cline_settings_at(
            &root,
            &start,
            "http://127.0.0.1:17434",
            "2026-09-20T06:00:00Z",
        )
        .unwrap();
        write_cline_models_at(&root, &list).unwrap();
        let providers: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("settings/providers.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            providers["providers"]["ollama"]["settings"]["model"],
            start.as_str()
        );
        assert!(registered(&root)
            .values()
            .any(|m| m["id"] == start.as_str()));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cline_models_merge_keeps_the_users_and_replaces_its_own() {
        let root = super::super::test_temp_dir("cline-merge");
        let path = root.join("settings/models.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = r#"{
  "version": 1,
  "providers": {
    "mine": { "provider": { "name": "Mine", "baseUrl": "http://mine" }, "models": { "m": { "id": "m" } } },
    "ollama": { "models": {
      "llmman/gone/old": { "id": "llmman.provider/gone/old" },
      "handmade": { "id": "handmade", "name": "kept" }
    } }
  }
}"#;
        std::fs::write(&path, original).unwrap();

        let list = ModelList::of(vec![hosted("alpha", "m")]);
        write_cline_models_at(&root, &list).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(parsed["providers"]["mine"]["models"]["m"]["id"], "m");
        let models = &parsed["providers"]["ollama"]["models"];
        assert_eq!(models["handmade"]["name"], "kept");
        assert!(models.get("llmman/gone/old").is_none());
        assert_eq!(models["llmman/alpha/m"]["id"], "llmman.provider/alpha/m");
        assert_eq!(
            std::fs::read_to_string(root.join("settings/models.json.bak")).unwrap(),
            original
        );

        // Unchanged: not rewritten.
        let written = std::fs::read(&path).unwrap();
        write_cline_models_at(&root, &list).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), written);
        let _ = std::fs::remove_dir_all(root);
    }

    /// The key is not a thing Cline is given a place for here: neither file
    /// holds one, whatever the daemon is asked for.
    #[test]
    fn cline_files_hold_no_secret() {
        let root = super::super::test_temp_dir("cline-secret");
        let list = ModelList::of(vec![
            hosted("alpha", "m"),
            ModelEntry::unlisted("qwen3.5:0.8b"),
        ]);
        write_cline_settings_at(
            &root,
            &list.start().unwrap().reference,
            "http://127.0.0.1:17434",
            "2026-09-20T06:00:00Z",
        )
        .unwrap();
        write_cline_models_at(&root, &list).unwrap();
        for file in [
            "settings/providers.json",
            "settings/models.json",
            "globalState.json",
        ] {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            assert!(!text.contains("apiKey"), "{file}: {text}");
            assert!(!text.contains("sk-"), "{file}: {text}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cline_install_contract_uses_latest_and_only_yes_accepts() {
        assert_eq!(CLINE_NPM_INSTALL_ARGS, ["install", "-g", "cline@latest"]);
        assert_eq!(
            CLINE_INSTALL_PROMPT,
            "Cline is not installed. Install with npm? [y/N] "
        );
        assert_eq!(CLINE_INSTALL_CANCELLED, "cline installation cancelled");
        for answer in ["y", "Y", "yes", "YES", " yes\n"] {
            assert!(accepts_prompt(answer));
        }
        for answer in ["", "\n", "n", "no", "yep"] {
            assert!(!accepts_prompt(answer));
        }
    }

    /// Same precedence as Cline: `CLINE_DIR`, then `USERPROFILE` (Windows'
    /// `os.homedir()`), then the process home.
    #[test]
    fn cline_dir_follows_cline_dir_then_userprofile_then_home() {
        let p = |s: &str| Some(PathBuf::from(s));
        let home = || Ok(PathBuf::from("/home"));
        let resolve = |dir, profile| resolve_cline_dir(dir, profile, home).unwrap();
        assert_eq!(
            resolve(p("/explicit"), p("/profile")),
            PathBuf::from("/explicit")
        );
        assert_eq!(
            resolve(None, p("/profile")),
            PathBuf::from("/profile/.cline")
        );
        assert_eq!(resolve(None, None), PathBuf::from("/home/.cline"));
    }
}
