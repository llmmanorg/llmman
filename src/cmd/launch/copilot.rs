//! `llmman launch copilot` (and the `copilot-cli` alias).

use super::common::{self, find_on_path_or_local_bin};
use super::models::{write_in_private_dir, ModelEntry, ModelList};
use super::{
    exec_with_env_removing, has_forwarded_model_flag, sandbox, server, UNKNOWN_CONTEXT_WINDOW,
};
use crate::chat_template::EFFORT_LEVELS;

const COPILOT_ENV_TO_CLEAR: &[&str] = &[
    "COPILOT_PROVIDER_API_KEY_COMMAND",
    "COPILOT_PROVIDER_BEARER_TOKEN",
];

/// The provider the stored models are listed under in `/model`; a hosted
/// model is under its own provider's id.
const LOCAL_PROVIDER: &str = "llmman";

/// The most a reply may be for a model whose ceiling is unknown: copilot needs
/// both a window and this of a model it is given.
const FALLBACK_MAX_OUTPUT: u64 = 16_384;

/// GitHub Copilot CLI's OpenAI-compatible BYOK mode, pointed at llmman, with no
/// GitHub login and no change to the user's own provider registry.
///
/// Every model of the list is declared in a `providers.json` of this launch's
/// own (`COPILOT_PROVIDERS_CONFIG`), so `/model` switches among them with each
/// one's reasoning levels and limits. It holds the launch's key, so it is
/// private, in a directory of its own, removed on exit. An image `--sandbox`
/// cannot see the file and gets the legacy variables, which name one model.
pub(super) fn launch_copilot(
    model: &str,
    api_key: &str,
    models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_on_path_or_local_bin("copilot")
        .ok_or_else(|| anyhow::anyhow!("copilot is not installed"))?;
    let base_url = format!("{}/v1", server());
    let models = models.clone().with_model(model);
    if model.is_empty() || sandbox::runs_from_image() {
        let env = copilot_env(model, api_key, &base_url, models.start());
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        return exec_with_env_removing(
            &bin,
            &copilot_args(model, extra_args),
            &env,
            COPILOT_ENV_TO_CLEAR,
        );
    }
    let models = registry_models(&models, model, extra_args);
    let registry = write_in_private_dir(
        "copilot-providers",
        "json",
        &providers_json(&models, api_key, &base_url),
    )?;
    let registry = registry.display().to_string();
    let selected = models.entries().iter().find(|e| e.reference == model);
    let model = selected.map_or_else(|| model.to_string(), selected_model);
    exec_with_env_removing(
        &bin,
        &copilot_args(&model, extra_args),
        &[("COPILOT_PROVIDERS_CONFIG", registry.as_str())],
        // The legacy variables would be ignored for the file, but a provider
        // of the caller's own in them would still be named in a warning.
        &[COPILOT_ENV_TO_CLEAR, COPILOT_LEGACY_ENV].concat(),
    )
}

/// The variables of copilot's legacy single-provider mode.
const COPILOT_LEGACY_ENV: &[&str] = &[
    "COPILOT_PROVIDER_BASE_URL",
    "COPILOT_PROVIDER_TYPE",
    "COPILOT_PROVIDER_API_KEY",
    "COPILOT_PROVIDER_WIRE_API",
    "COPILOT_PROVIDER_MODEL_ID",
    "COPILOT_PROVIDER_WIRE_MODEL",
    "COPILOT_PROVIDER_MAX_PROMPT_TOKENS",
    "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS",
    "COPILOT_PROVIDER_VISION",
    "COPILOT_MODEL",
];

/// The provider a row is listed under.
fn provider_name(entry: &ModelEntry) -> &str {
    entry.provider_id().unwrap_or(LOCAL_PROVIDER)
}

/// What `--model` takes to select the row: `<provider>/<model id>`.
fn selected_model(entry: &ModelEntry) -> String {
    format!("{}/{}", provider_name(entry), entry.reference)
}

/// The levels llmman knows for the row, in copilot's words, as the other
/// launchers offer them: a switch-only template's `thinking` is `medium`.
fn reasoning_efforts(entry: &ModelEntry) -> Vec<&'static str> {
    let mut levels: Vec<&'static str> = Vec::new();
    for variant in entry.variants() {
        let variant = if variant == "thinking" {
            "medium"
        } else {
            variant.as_str()
        };
        // `none` and every level of [`EFFORT_LEVELS`] are copilot's.
        let known = std::iter::once("none").chain(EFFORT_LEVELS.iter().copied());
        if let Some(level) = known.into_iter().find(|l| *l == variant) {
            if !levels.contains(&level) {
                levels.push(level);
            }
        }
    }
    levels
}

/// The limits copilot is told for the row: window, most a reply may be, and
/// what is left for the prompt. A reply leaves room for the static prompt
/// ([`STATIC_PROMPT_TOKENS`]) and some input where the window has it.
fn token_limits(entry: &ModelEntry) -> (u64, u64, u64) {
    let window = entry
        .context_window
        .filter(|w| *w > 0)
        .unwrap_or(UNKNOWN_CONTEXT_WINDOW);
    // The model's own ceiling, else the fallback: the most a reply may be.
    let ceiling = entry
        .max_output
        .filter(|o| *o > 0)
        .map_or(FALLBACK_MAX_OUTPUT, u64::from);
    let output = ceiling
        .min(window / 2)
        .min(window.saturating_sub(STATIC_PROMPT_TOKENS + INPUT_ROOM_TOKENS))
        // A window too small for the prompt still gets a reply, never one
        // over the ceiling.
        .max(window / 8)
        .min(ceiling);
    (window, output, window - output)
}

/// Copilot's static prompt (system messages, tool definitions): about 15,300
/// tokens measured, with room for the user's own instructions.
const STATIC_PROMPT_TOKENS: u64 = 17_000;

/// What a prompt needs beyond that, for the model list and the user's input.
const INPUT_ROOM_TOKENS: u64 = 4_096;

/// What a declared model adds to that prompt: about 0.4 tokens a character and 20 a model.
fn listing_cost(entry: &ModelEntry) -> u64 {
    entry.reference.len() as u64 / 2 + 24
}

/// Past 256 models copilot prints "Model completion catalog has more than 256
/// visible choices" on every start, so the list is cut to 256.
const VISIBLE_CHOICES: usize = 256;

/// How many models from the front copilot can be given: at most
/// [`VISIBLE_CHOICES`] and no more than fit the starting model's window, since
/// copilot lists every model in a prompt and refuses requests once it does not
/// fit (2,536 models fit a 128k window, 32 a 32k one). At least the start.
fn fitting_models(models: &ModelList) -> usize {
    let Some(start) = models.start() else {
        return 0;
    };
    let (_, _, prompt) = token_limits(start);
    let mut used = STATIC_PROMPT_TOKENS;
    let mut fitting = 0;
    for entry in models.entries().iter().take(VISIBLE_CHOICES) {
        used += listing_cost(entry);
        if fitting > 0 && used > prompt {
            break;
        }
        fitting += 1;
    }
    fitting
}

/// The row copilot starts on: the one a forwarded `--model` names, else the
/// launch's `model`.
fn starting_entry<'a>(
    models: &'a ModelList,
    model: &str,
    extra_args: &[String],
) -> Option<&'a ModelEntry> {
    let named = if has_forwarded_model_flag("copilot", extra_args) {
        common::forwarded_model(extra_args).unwrap_or(model)
    } else {
        model
    };
    models
        .entries()
        .iter()
        .find(|e| e.reference == named || selected_model(e) == named)
        .or_else(|| models.start())
}

/// The list copilot is given: the starting row first, without rows whose own
/// window could not hold the list, cut to what fits the start's.
fn registry_models(models: &ModelList, model: &str, extra_args: &[String]) -> ModelList {
    let Some(start) = starting_entry(models, model, extra_args) else {
        return models.clone();
    };
    let mut entries = vec![start.clone()];
    entries.extend(
        models
            .entries()
            .iter()
            .filter(|e| e.reference != start.reference)
            .cloned(),
    );
    let mut list = ModelList::of(entries);
    let fitting = loop {
        let fitting = fitting_models(&list);
        let need = list
            .entries()
            .iter()
            .take(fitting)
            .fold(STATIC_PROMPT_TOKENS, |used, e| used + listing_cost(e));
        let kept: Vec<ModelEntry> = list
            .entries()
            .iter()
            .enumerate()
            .filter(|(i, e)| *i == 0 || token_limits(e).2 >= need)
            .map(|(_, e)| e.clone())
            .collect();
        if kept.len() == list.entries().len() {
            break fitting;
        }
        list = ModelList::of(kept);
    };
    let (_, _, prompt) = token_limits(start);
    if prompt < STATIC_PROMPT_TOKENS {
        eprintln!(
            "[llmman] copilot: {} leaves {prompt} tokens for a prompt, under the {STATIC_PROMPT_TOKENS} copilot needs; requests may be refused",
            start.label()
        );
    }
    list.limited(
        "copilot",
        fitting,
        "copilot warns of a list past 256 models, and sends the list with every request, so it \
         must fit the window of the model it starts on",
    )
}

/// The `providers.json` for the list: a provider per upstream provider (and
/// one for the stored models), all at llmman's `/v1` with `api_key`, and a
/// model per row, in the list's order.
fn providers_json(models: &ModelList, api_key: &str, base_url: &str) -> String {
    let mut providers: Vec<serde_json::Value> = Vec::new();
    let mut named: Vec<&str> = Vec::new();
    for entry in models.entries() {
        let name = provider_name(entry);
        if !named.contains(&name) {
            named.push(name);
            providers.push(serde_json::json!({
                "name": name,
                "type": "openai",
                "baseUrl": base_url,
                "wireApi": "responses",
                "apiKey": api_key,
            }));
        }
    }
    let rows = models.map_named(|entry, shown| {
        let (window, output, prompt) = token_limits(entry);
        let mut supports = serde_json::json!({
            "toolCalls": entry.tools.unwrap_or(true),
            "streaming": true,
            "vision": entry.vision,
        });
        let efforts = reasoning_efforts(entry);
        if !efforts.is_empty() {
            supports["reasoningEffort"] = efforts.into();
        }
        serde_json::json!({
            "id": entry.reference,
            "provider": provider_name(entry),
            "name": shown,
            "maxPromptTokens": prompt,
            "maxContextWindowTokens": window,
            "maxOutputTokens": output,
            "capabilities": { "supports": supports },
        })
    });
    serde_json::to_string_pretty(&serde_json::json!({ "providers": providers, "models": rows }))
        .expect("copilot providers serialize")
        + "\n"
}

/// A caller-supplied model after `--` is Copilot's explicit override.
fn copilot_args(model: &str, extra_args: &[String]) -> Vec<String> {
    let mut args = Vec::new();
    if !model.is_empty() && !has_forwarded_model_flag("copilot", extra_args) {
        args.extend(["--model".to_string(), model.to_string()]);
    }
    args.extend_from_slice(extra_args);
    args
}

/// The legacy variables, for a launch that cannot give copilot a file: the
/// one model, with the limits copilot would otherwise warn it lacks.
fn copilot_env(
    model: &str,
    api_key: &str,
    base_url: &str,
    entry: Option<&ModelEntry>,
) -> Vec<(&'static str, String)> {
    let mut env = vec![
        ("COPILOT_PROVIDER_BASE_URL", base_url.to_string()),
        ("COPILOT_PROVIDER_TYPE", "openai".to_string()),
        ("COPILOT_PROVIDER_API_KEY", api_key.to_string()),
        ("COPILOT_MODEL", model.to_string()),
        ("COPILOT_PROVIDER_WIRE_API", "responses".to_string()),
    ];
    if let Some(entry) = entry.filter(|e| e.reference == model) {
        let (_, output, prompt) = token_limits(entry);
        env.extend([
            ("COPILOT_PROVIDER_MAX_PROMPT_TOKENS", prompt.to_string()),
            ("COPILOT_PROVIDER_MAX_OUTPUT_TOKENS", output.to_string()),
            ("COPILOT_PROVIDER_VISION", entry.vision.to_string()),
        ]);
    }
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_select_the_resolved_model_and_yield_to_a_forwarded_one() {
        assert_eq!(
            copilot_args("local/model", &["-p".into(), "hello".into()]),
            ["--model", "local/model", "-p", "hello"]
        );
        assert_eq!(
            copilot_args(
                "local/model",
                &["--model".into(), "other/model".into(), "-p".into()]
            ),
            ["--model", "other/model", "-p"]
        );
        assert_eq!(
            copilot_args("local/model", &["-m".into(), "not-a-model-flag".into()]),
            ["--model", "local/model", "-m", "not-a-model-flag"]
        );
    }

    fn entry(reference: &str, thinking: Option<&[&str]>) -> ModelEntry {
        ModelEntry {
            thinking: thinking.map(|t| t.iter().map(|l| l.to_string()).collect()),
            tools: Some(true),
            ..ModelEntry::unlisted(reference)
        }
    }

    fn hosted(provider: &str, id: &str, thinking: Option<&[&str]>) -> ModelEntry {
        entry(&crate::providers::format_remote_ref(provider, id), thinking)
    }

    fn registry(models: Vec<ModelEntry>) -> serde_json::Value {
        let json = providers_json(
            &ModelList::of(models),
            "secret",
            "http://127.0.0.1:17434/v1",
        );
        serde_json::from_str(&json).expect("valid JSON")
    }

    /// The legacy variables gave `/model` the one model and no reasoning
    /// control, and copilot warned the model was not in its catalog.
    #[test]
    fn the_registry_declares_every_model_under_its_provider_in_the_lists_order() {
        let mut vision = hosted("acme", "gpt-5.1", Some(&["low", "high"]));
        vision.vision = true;
        vision.context_window = Some(400_000);
        vision.max_output = Some(128_000);
        let json = registry(vec![
            vision,
            hosted("acme", "plain", Some(&[])),
            hosted("hosted", "gpt-5.1", None),
            entry("qwen3.5:0.8b", Some(&["none", "thinking"])),
        ]);
        let providers: Vec<&str> = json["providers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap())
            .collect();
        // One provider each, the launched one (the list's first) first.
        assert_eq!(providers, ["acme", "hosted", "llmman"]);
        for provider in json["providers"].as_array().unwrap() {
            assert_eq!(provider["type"], "openai");
            assert_eq!(provider["baseUrl"], "http://127.0.0.1:17434/v1");
            assert_eq!(provider["wireApi"], "responses");
            assert_eq!(provider["apiKey"], "secret");
        }
        let models = json["models"].as_array().unwrap();
        let ids: Vec<(&str, &str, &str)> = models
            .iter()
            .map(|m| {
                (
                    m["id"].as_str().unwrap(),
                    m["provider"].as_str().unwrap(),
                    m["name"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            ids,
            [
                (
                    "llmman.provider/acme/gpt-5.1",
                    "acme",
                    "hosted: acme/gpt-5.1"
                ),
                ("llmman.provider/acme/plain", "acme", "hosted: acme/plain"),
                (
                    "llmman.provider/hosted/gpt-5.1",
                    "hosted",
                    "hosted: hosted/gpt-5.1"
                ),
                ("qwen3.5:0.8b", "llmman", "qwen3.5:0.8b"),
            ],
            "ids stay routable; a hosted name says so"
        );
        let supports = |i: usize| &models[i]["capabilities"]["supports"];
        assert_eq!(
            supports(0)["reasoningEffort"],
            serde_json::json!(["low", "high"])
        );
        assert_eq!(supports(0)["vision"], true);
        assert_eq!(supports(0)["toolCalls"], true);
        assert_eq!(supports(0)["streaming"], true);
        // A model that does not think has no control; one nobody knows the
        // levels of gets the portable ones; `thinking` is `medium`.
        assert!(supports(1).get("reasoningEffort").is_none());
        assert_eq!(
            supports(2)["reasoningEffort"],
            serde_json::json!(["none", "low", "medium", "high"])
        );
        assert_eq!(
            supports(3)["reasoningEffort"],
            serde_json::json!(["none", "medium"])
        );
    }

    #[test]
    fn every_model_has_limits_a_known_or_a_fallback_window() {
        let mut known = hosted("acme", "m", None);
        known.context_window = Some(400_000);
        known.max_output = Some(128_000);
        assert_eq!(token_limits(&known), (400_000, 128_000, 272_000));
        // Nobody knows: a window and ceiling copilot can use.
        assert_eq!(
            token_limits(&hosted("acme", "m", None)),
            (128_000, 16_384, 111_616)
        );
        // A ceiling above half the window leaves room for a prompt.
        known.context_window = Some(8_192);
        known.max_output = Some(32_768);
        assert_eq!(token_limits(&known), (8_192, 1_024, 7_168));
        // A reply reserve leaves room for the static prompt where the window
        // has it: half of 24,576 would leave 12,288, under the ~15,300 it takes.
        let mut small = hosted("acme", "m", None);
        small.context_window = Some(24_576);
        let (_, output, prompt) = token_limits(&small);
        assert!(
            prompt >= STATIC_PROMPT_TOKENS + INPUT_ROOM_TOKENS,
            "{prompt}"
        );
        assert_eq!(output + prompt, 24_576);
        // A known ceiling is never exceeded, whatever the window.
        let mut capped = hosted("acme", "m", None);
        capped.context_window = Some(400_000);
        capped.max_output = Some(8_192);
        assert_eq!(token_limits(&capped), (400_000, 8_192, 391_808));
        capped.context_window = Some(24_576);
        capped.max_output = Some(1_024);
        let (_, output, prompt) = token_limits(&capped);
        assert_eq!((output, prompt), (1_024, 23_552));
        let json = registry(vec![hosted("acme", "m", None)]);
        let model = &json["models"][0];
        assert_eq!(model["maxContextWindowTokens"], 128_000);
        assert_eq!(model["maxOutputTokens"], 16_384);
        assert_eq!(model["maxPromptTokens"], 111_616);
    }

    /// copilot refused every request ("Static system messages and tool
    /// definitions exceed the model's usable context budget") once a launch
    /// declared 2,537 models to a model with a 128k window, or 33 to one with
    /// 32k: the list must fit in the start's window. And it shows a banner
    /// for more than 256 models, and another for 1024.
    #[test]
    fn the_list_is_cut_to_what_fits_the_starting_models_window() {
        // The start's provider's `own` models (the start among them), then
        // `other` models of another's; ids of 44 characters of reference, as
        // the catalog's average.
        let rows = |window: u64, own: usize, other: usize| {
            let mut start = hosted("acme", "start", None);
            start.context_window = Some(window);
            let mut rows = vec![start];
            let id = |i: usize| format!("model-{i:05}-0123456789");
            rows.extend((1..own).map(|i| hosted("acme", &id(i), None)));
            rows.extend((0..other).map(|i| hosted("other", &id(i), None)));
            ModelList::of(rows)
        };
        let fits = |window, own, other| fitting_models(&rows(window, own, other));
        // Measured: 2,536 fit 128k, 32 fit 32k, and about 850 fit 64k: fewer
        // are offered.
        assert!((200..=850).contains(&fits(64_000, 5_000, 0)));
        assert!((20..=100).contains(&fits(32_768, 5_000, 0)));
        assert_eq!(fits(16_384, 5_000, 0), 1);
        // The start stays whatever its window.
        assert_eq!(fits(4_096, 5, 5), 1);
        // A big window takes the list up to the completion catalog's limit,
        // whichever provider the rows are of; past it, what draws a banner.
        assert_eq!(fits(1_000_000, 400, 8_000), 256);
        assert_eq!(fits(1_000_000, 3_000, 0), 256);
        assert_eq!(fits(1_000_000, 10, 8_000), 256);
        assert_eq!(fits(1_000_000, 256, 0), 256);
        assert_eq!(fits(1_000_000, 255, 0), 255);
        // A short list is not cut.
        assert_eq!(fits(128_000, 10, 10), 20);
        assert_eq!(fitting_models(&ModelList::default()), 0);
    }

    fn sized(provider: &str, id: &str, window: u64) -> ModelEntry {
        ModelEntry {
            context_window: Some(window),
            ..hosted(provider, id, None)
        }
    }

    /// A switch in `/model` to a small model must not leave the list over its
    /// budget, and a forwarded `--model` sizes the list, not the planned start.
    #[test]
    fn the_registry_fits_the_model_it_starts_on_and_drops_rows_too_small_for_it() {
        let rows = |window: u64| {
            let mut rows = vec![sized("acme", "big", 1_000_000)];
            rows.push(sized("acme", "tiny", window));
            rows.extend(
                (0..200).map(|i| sized("acme", &format!("model-{i:05}-0123456789"), 1_000_000)),
            );
            ModelList::of(rows)
        };
        let ids = |list: &ModelList| -> Vec<String> {
            list.entries().iter().map(|e| e.id.clone()).collect()
        };
        let list = registry_models(&rows(20_000), "llmman.provider/acme/big", &[]);
        assert_eq!(list.entries().len(), 201);
        assert!(!ids(&list).contains(&"tiny".to_string()));
        assert_eq!(ids(&list)[0], "big");
        // Started on the small model (forwarded), the list is cut to its window.
        let forward = [
            "--model".to_string(),
            "llmman.provider/acme/tiny".to_string(),
        ];
        let list = registry_models(&rows(20_000), "llmman.provider/acme/big", &forward);
        assert_eq!(ids(&list)[0], "tiny");
        assert!(list.entries().len() < 20);
        // Roomy rows all stay.
        let list = registry_models(&rows(1_000_000), "llmman.provider/acme/big", &[]);
        assert_eq!(list.entries().len(), 202);
    }

    /// copilot printed "Model completion catalog has more than 256 visible
    /// choices" at every start of a launch against a provider with thousands
    /// of models.
    #[test]
    fn a_list_past_copilots_visible_choices_is_cut_to_them_with_the_start_first() {
        let rows = |count: usize| {
            let mut rows = vec![sized("acme", "start", 1_000_000)];
            rows.extend((1..count).map(|i| {
                sized(
                    if i % 2 == 0 { "acme" } else { "other" },
                    &format!("model-{i:05}"),
                    1_000_000,
                )
            }));
            ModelList::of(rows)
        };
        let ids = |list: &ModelList| -> Vec<String> {
            list.entries().iter().map(|e| e.id.clone()).collect()
        };
        let start = "llmman.provider/acme/start";
        let list = registry_models(&rows(8_000), start, &[]);
        assert_eq!(list.entries().len(), 256);
        assert_eq!(ids(&list)[0], "start");
        assert_eq!(ids(&list)[1], "model-00001", "the list's order is kept");
        let json = registry(list.entries().to_vec());
        assert_eq!(json["models"].as_array().unwrap().len(), 256);
        // A model named with a forwarded `--model`, far down the list, leads.
        let far = "llmman.provider/acme/model-07998";
        let forward = ["--model".to_string(), far.to_string()];
        let list = registry_models(&rows(8_000), start, &forward);
        assert_eq!(list.entries().len(), 256);
        assert_eq!(ids(&list)[0], "model-07998");
        // At the limit, and below it, the list is as it was.
        assert_eq!(registry_models(&rows(256), start, &[]).entries().len(), 256);
        let list = registry_models(&rows(40), start, &[]);
        assert_eq!(list.entries().len(), 40);
        assert_eq!(ids(&list), ids(&rows(40)));
    }

    #[test]
    fn the_start_is_selected_as_provider_slash_model_id() {
        assert_eq!(
            selected_model(&hosted("acme", "gpt-5.1", None)),
            "acme/llmman.provider/acme/gpt-5.1"
        );
        assert_eq!(
            selected_model(&entry("qwen3.5:0.8b", None)),
            "llmman/qwen3.5:0.8b"
        );
        // Every level copilot takes is passed; others (`ultra`) are not.
        assert_eq!(
            reasoning_efforts(&entry(
                "m",
                Some(&["minimal", "low", "medium", "high", "xhigh", "max", "ultra", "low"])
            )),
            ["minimal", "low", "medium", "high", "xhigh", "max"]
        );
    }

    /// The registry is the launch's own file: it holds its key, so it is
    /// private, away from `~/.copilot`, and gone when the launch is.
    #[test]
    fn the_registry_is_private_outside_the_users_copilot_home_and_removed() {
        let models = ModelList::of(vec![hosted("acme", "m", None)]);
        let path = write_in_private_dir(
            "copilot-providers",
            "json",
            &providers_json(&models, "secret", "http://h/v1"),
        )
        .unwrap();
        assert!(path.starts_with(std::env::temp_dir()), "{}", path.display());
        assert!(!path.to_string_lossy().contains(".copilot"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode();
            assert_eq!(mode(&path) & 0o777, 0o600);
            assert_eq!(mode(path.parent().unwrap()) & 0o777, 0o700);
        }
        assert!(std::fs::read_to_string(&path).unwrap().contains("secret"));
        let dir = path.parent().unwrap().to_path_buf();
        super::super::models::finish_file(&path);
        // `finish` takes the directory too; here only this test's.
        super::super::models::remove_private_dir(&dir);
        assert!(!dir.exists(), "{}", dir.display());
    }

    #[test]
    fn env_points_at_llmman_and_carries_its_key() {
        let mut row = entry("local/model", None);
        row.vision = true;
        row.context_window = Some(32_768);
        let env = copilot_env(
            "local/model",
            "secret",
            "http://127.0.0.1:17434/v1",
            Some(&row),
        );
        let get = |key| {
            env.iter()
                .find(|(name, _)| *name == key)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(
            get("COPILOT_PROVIDER_BASE_URL"),
            Some("http://127.0.0.1:17434/v1")
        );
        assert_eq!(get("COPILOT_PROVIDER_TYPE"), Some("openai"));
        assert_eq!(get("COPILOT_PROVIDER_API_KEY"), Some("secret"));
        assert_eq!(get("COPILOT_MODEL"), Some("local/model"));
        assert_eq!(get("COPILOT_PROVIDER_WIRE_API"), Some("responses"));
        // The limits copilot warns it lacks for a model it does not know.
        assert_eq!(get("COPILOT_PROVIDER_MAX_PROMPT_TOKENS"), Some("21096"));
        assert_eq!(get("COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"), Some("11672"));
        assert_eq!(get("COPILOT_PROVIDER_VISION"), Some("true"));
        assert_eq!(env.len(), 8, "only documented BYOK variables are set");
        // Without the model's row, only what is known.
        assert_eq!(copilot_env("m", "k", "http://h/v1", None).len(), 5);
        assert_eq!(
            COPILOT_ENV_TO_CLEAR,
            [
                "COPILOT_PROVIDER_API_KEY_COMMAND",
                "COPILOT_PROVIDER_BEARER_TOKEN"
            ]
        );
        // What the registry launch clears covers every variable the legacy
        // one sets.
        for (name, _) in &env {
            assert!(COPILOT_LEGACY_ENV.contains(name), "{name}");
        }
    }
}
