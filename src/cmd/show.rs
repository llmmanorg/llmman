//! `llmman show MODEL` — display a locally stored model's metadata:
//! architecture, parameter count, context length, quantization, license,
//! capabilities and chat template — the llmman equivalent of `ollama show`.
//!
//! Unlike `ollama show` (which always goes through a running server),
//! this runs entirely against the local `OciStore`, same as `inspect`/
//! `tag`/`rm` — no daemon required. Real GGUF/safetensors metadata is
//! read directly (see `crate::gguf`) rather than relying on a stored
//! Modelfile — llmman has no such document, model config lives in the
//! model file itself (GGUF metadata) or its `config.json`/
//! `tokenizer_config.json` (safetensors; `params.json` for Mistral's native
//! checkpoint layout, see `crate::modelpack::mistral`).

use std::collections::BTreeMap;
use std::path::Path;

use clap::Args;
use serde::Serialize;

use crate::modelpack::{resolve_model, ModelPath};
use crate::storage::OciStore;

const AFTER_HELP: &str = "\
Examples:
  llmman show qwen3
  llmman show --template qwen3
  llmman show --json qwen3";

#[derive(Args, Debug)]
#[command(after_help = AFTER_HELP)]
pub struct ShowArgs {
    /// Model to show, or its ID as `llmman ls` shows it
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// Show only the model's license text
    #[arg(long)]
    pub license: bool,

    /// Show only the model's chat template
    #[arg(long)]
    pub template: bool,

    /// Show only the model's architecture/parameters/quantization block
    #[arg(long)]
    pub parameters: bool,

    /// Show every parsed GGUF metadata key/value pair
    #[arg(short, long)]
    pub verbose: bool,

    /// Print the summary as JSON
    #[arg(long, conflicts_with_all = ["license", "template", "parameters", "verbose"])]
    pub json: bool,
}

/// `--json`: the summary with exact numbers. A field is `null` when the model
/// does not say.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ShowJson<'a> {
    name: &'a str,
    digest: &'a str,
    size: u64,
    format: &'a str,
    #[serde(flatten)]
    parameters: Parameters,
    labels: BTreeMap<&'a str, &'a str>,
}

/// The model's own metadata in [`ShowJson`].
#[derive(Serialize, Default, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
struct Parameters {
    architecture: Option<String>,
    parameters: Option<u64>,
    context_length: Option<u64>,
    quantization: Option<String>,
}

impl Parameters {
    /// From the sources [`print_parameters_block`] prints.
    fn new(gguf_info: Option<&crate::gguf::Info>, config: Option<&SafetensorsConfig>) -> Self {
        use crate::modelpack::mistral;
        match (gguf_info, config) {
            (Some(info), _) => Self {
                architecture: info.architecture().map(str::to_string),
                parameters: info.reported_parameter_count(),
                context_length: info.context_length(),
                quantization: info.quantization.clone(),
            },
            (None, Some(SafetensorsConfig::MistralParams(params))) => Self {
                architecture: params["model_type"].as_str().map(str::to_string),
                parameters: None,
                context_length: mistral::context_length(params),
                quantization: mistral::quantization(params),
            },
            (None, Some(SafetensorsConfig::Transformers(cfg))) => Self {
                architecture: transformers_architecture(cfg).map(str::to_string),
                parameters: None,
                context_length: cfg["max_position_embeddings"].as_u64(),
                quantization: cfg["torch_dtype"].as_str().map(str::to_string),
            },
            (None, None) => Self::default(),
        }
    }
}

pub fn run(args: &ShowArgs) -> anyhow::Result<()> {
    // Resolve/validate before opening the store so a bad ref never creates
    // the store tree, matching cp.rs/build.rs.
    let reference = crate::cmd::local_model(&args.model)?;
    let store_path = crate::default_store()?;
    let store = OciStore::open(&store_path)?;
    let desc = store.find(&reference).map_err(|e| {
        crate::cmd::with_not_found_hint(
            e,
            &store,
            "`llmman list` shows the models you have; `llmman pull` downloads one.",
        )
    })?;
    let manifest = store.read_manifest(&desc.digest)?;

    let cache_path = crate::default_cache()?;
    std::fs::create_dir_all(&cache_path).ok();
    let resolved = resolve_model(&store_path, &cache_path, &reference)?;

    // A read failure here (a corrupt/truncated GGUF header) downgrades to
    // `None` rather than aborting the whole command with `?`: the
    // digest/size lines, `--license` (manifest-layer case), and any
    // Labels section below don't depend on GGUF metadata at all, and
    // still deserve to print even when it can't be read.
    let gguf_info = match &resolved {
        ModelPath::Gguf(path, _) => {
            match crate::modelpack::gguf_info(&store_path, &cache_path, &manifest) {
                Some(info) => Some(info),
                None => match crate::gguf::read_info(path) {
                    Ok(info) => Some(info),
                    Err(e) => {
                        eprintln!("[llmman] reading GGUF metadata for {reference}: {e:#}");
                        None
                    }
                },
            }
        }
        ModelPath::SafeTensors(_)
        | ModelPath::Diffusion(_)
        | ModelPath::Omni(_)
        | ModelPath::OpenVino(_) => None,
    };
    let safetensors_config = safetensors_config(&resolved);
    // Any single-focus flag suppresses the full summary and prints just
    // that one thing, matching `ollama show --license`/`--template`/
    // `--parameters`'s own behavior.
    if args.license {
        match find_license(&store, &manifest, gguf_info.as_ref()) {
            Some(text) => println!("{}", text.trim_end()),
            None => anyhow::bail!("{reference} has no license text"),
        }
        return Ok(());
    }
    let template = || crate::modelpack::chat_template(&store, &store_path, &cache_path, &manifest);
    if args.template {
        match template() {
            Some(text) if !text.trim().is_empty() => println!("{}", text.trim_end()),
            _ => anyhow::bail!("{reference} has no chat template"),
        }
        return Ok(());
    }
    if args.parameters {
        print_parameters_block(
            gguf_info.as_ref(),
            safetensors_config.as_ref(),
            resolved.format(),
        );
        return Ok(());
    }
    if args.verbose {
        if let Some(info) = gguf_info.as_ref().filter(|info| !info.metadata.is_empty()) {
            let mut keys: Vec<_> = info.metadata.keys().collect();
            keys.sort();
            for key in keys {
                println!("{key} = {}", format_value(&info.metadata[key]));
            }
        } else if let Some(cfg) = safetensors_config
            .as_ref()
            .filter(|cfg| cfg.json().as_object().is_some_and(|obj| !obj.is_empty()))
        {
            println!("{}", serde_json::to_string_pretty(cfg.json())?);
        } else {
            anyhow::bail!("{reference} has no metadata");
        }
        return Ok(());
    }

    if args.json {
        let labels = manifest.annotations.iter().flatten();
        let summary = ShowJson {
            name: &reference,
            digest: &desc.digest,
            size: store.total_size(&desc),
            format: resolved.format(),
            parameters: Parameters::new(gguf_info.as_ref(), safetensors_config.as_ref()),
            labels: labels.map(|(k, v)| (k.as_str(), v.as_str())).collect(),
        };
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    // Full summary.
    println!("  {}", reference);
    println!();
    println!("  Digest       {}", desc.digest);
    println!(
        "  Size         {}",
        crate::fmt::human_size(store.total_size(&desc))
    );
    println!();
    println!("Model");
    print_parameters_block(
        gguf_info.as_ref(),
        safetensors_config.as_ref(),
        resolved.format(),
    );

    let template = template();
    let capabilities = crate::modelpack::stored_capabilities(
        &store,
        &manifest,
        crate::modelpack::projector_info(&store_path, &cache_path, &manifest).as_ref(),
        gguf_info.as_ref(),
        template.as_deref(),
    );
    if !capabilities.is_empty() {
        println!();
        println!("Capabilities");
        println!("    {}", capabilities.join(", "));
    }

    if let Some(text) = find_license(&store, &manifest, gguf_info.as_ref()) {
        println!();
        println!("License");
        for line in text.lines().take(3) {
            println!("    {line}");
        }
        if text.lines().count() > 3 {
            println!("    ...");
        }
    }

    if let Some(template) = template {
        println!();
        println!("Template");
        println!(
            "    (present — use `llmman show --template {}` to view it)",
            args.model
        );
        let choices = crate::chat_template::thinking_controls(&template).choices();
        if !choices.is_empty() {
            println!("    thinking             {}", choices.join(", "));
        }
    }

    if let Some(annotations) = &manifest.annotations {
        if !annotations.is_empty() {
            println!();
            println!("Labels");
            let mut keys: Vec<_> = annotations.keys().collect();
            keys.sort();
            for key in keys {
                println!("    {key} = {}", annotations[key]);
            }
        }
    }

    Ok(())
}

fn print_parameters_block(
    gguf_info: Option<&crate::gguf::Info>,
    safetensors_config: Option<&SafetensorsConfig>,
    format: &str,
) {
    println!("    format               {format}");
    if let Some(info) = gguf_info {
        if let Some(arch) = info.architecture() {
            println!("    architecture         {arch}");
        }
        if let Some(params) = info.reported_parameter_count() {
            println!(
                "    parameters           {}",
                crate::fmt::human_count(params)
            );
        }
        if let Some(ctx) = info.context_length() {
            println!("    context length       {ctx}");
        }
        if let Some(emb) = info.embedding_length() {
            println!("    embedding length     {emb}");
        }
        if let Some(blocks) = info.block_count() {
            println!("    block count          {blocks}");
        }
        if let Some(q) = &info.quantization {
            println!("    quantization         {q}");
        }
    } else if let Some(SafetensorsConfig::MistralParams(params)) = safetensors_config {
        for line in mistral_params_lines(params) {
            println!("{line}");
        }
    } else if let Some(SafetensorsConfig::Transformers(cfg)) = safetensors_config {
        if let Some(arch) = transformers_architecture(cfg) {
            println!("    architecture         {arch}");
        }
        for (label, key) in [
            ("hidden size", "hidden_size"),
            ("layers", "num_hidden_layers"),
            ("attention heads", "num_attention_heads"),
            ("context length", "max_position_embeddings"),
            ("vocab size", "vocab_size"),
        ] {
            if let Some(v) = cfg.get(key).and_then(|v| v.as_u64()) {
                println!("    {label:<20} {v}");
            }
        }
        if let Some(dtype) = cfg.get("torch_dtype").and_then(|v| v.as_str()) {
            println!("    quantization         {dtype}");
        }
    }
}

/// The architecture a `config.json` names.
fn transformers_architecture(cfg: &serde_json::Value) -> Option<&str> {
    cfg.get("model_type")
        .or_else(|| cfg.get("architectures").and_then(|a| a.get(0)))
        .and_then(|v| v.as_str())
}

/// The `config.json` of a resolved safetensors model, or `params.json` for
/// Mistral's native layout (which has no `config.json`).
fn safetensors_config(resolved: &ModelPath) -> Option<SafetensorsConfig> {
    let config = match resolved {
        ModelPath::SafeTensors(dir) | ModelPath::Omni(dir) | ModelPath::OpenVino(dir) => {
            read_json_file(&dir.join("config.json")).map(SafetensorsConfig::Transformers)
        }
        ModelPath::Gguf(..) | ModelPath::Diffusion(_) => None,
    };
    match (resolved, config) {
        (ModelPath::SafeTensors(dir), None) if resolved.is_mistral_native() => {
            crate::modelpack::mistral::read_params(dir).map(SafetensorsConfig::MistralParams)
        }
        (_, config) => config,
    }
}

enum SafetensorsConfig {
    Transformers(serde_json::Value),
    MistralParams(serde_json::Value),
}

impl SafetensorsConfig {
    fn json(&self) -> &serde_json::Value {
        match self {
            SafetensorsConfig::Transformers(v) | SafetensorsConfig::MistralParams(v) => v,
        }
    }
}

/// The [`print_parameters_block`] rows for a `config.json`, read from `params.json`.
fn mistral_params_lines(params: &serde_json::Value) -> Vec<String> {
    use crate::modelpack::mistral;
    let mut lines = Vec::new();
    let mut row = |label: &str, value: String| lines.push(format!("    {label:<20} {value}"));
    if let Some(arch) = params.get("model_type").and_then(|v| v.as_str()) {
        row("architecture", arch.to_string());
    }
    for (label, key) in [
        ("hidden size", "dim"),
        ("layers", "n_layers"),
        ("attention heads", "n_heads"),
    ] {
        if let Some(v) = params.get(key).and_then(|v| v.as_u64()) {
            row(label, v.to_string());
        }
    }
    if let Some(v) = mistral::context_length(params) {
        row("context length", v.to_string());
    }
    if let Some(v) = params.get("vocab_size").and_then(|v| v.as_u64()) {
        row("vocab size", v.to_string());
    }
    if mistral::has_vision(params) {
        row("vision input", "yes".to_string());
    }
    if let Some(q) = mistral::quantization(params) {
        row("quantization", q);
    }
    lines
}

fn format_value(v: &crate::gguf::Value) -> String {
    use crate::gguf::Value;
    match v {
        // `&s[..200]` truncates on a *byte* offset — GGUF metadata
        // strings (a chat template, `general.description`, ...) are
        // routinely non-ASCII, and slicing mid-character panics with
        // "byte index 200 is not a char boundary". Walking char_indices
        // to the last boundary at or before 200 keeps the same
        // ~200-byte-ish truncation length without ever landing inside a
        // multi-byte character.
        Value::String(s) if s.len() > 200 => {
            let end = s
                .char_indices()
                .map(|(i, _)| i)
                .take_while(|&i| i <= 200)
                .last()
                .unwrap_or(0);
            format!("{}... ({} bytes)", &s[..end], s.len())
        }
        Value::String(s) => s.clone(),
        Value::Array(items) => format!("[{} items]", items.len()),
        Value::LargeArray(len) => format!("[{len} items]"),
        Value::Bool(b) => b.to_string(),
        Value::F32(f) => f.to_string(),
        Value::F64(f) => f.to_string(),
        other => other
            .as_u64()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("{other:?}")),
    }
}

/// Finds and reads a manifest layer that looks like a license file
/// (`LICENSE` or `LICENCE`, any extension, case-insensitive) — or, for a
/// GGUF file, falls back to any `general.license*` metadata string. Blank
/// text is no license.
fn find_license(
    store: &OciStore,
    manifest: &crate::storage::oci::Manifest,
    gguf_info: Option<&crate::gguf::Info>,
) -> Option<String> {
    for layer in &manifest.layers {
        let Some(filepath) = layer.annotations.as_ref().and_then(|a| {
            a.get("org.cncf.model.filepath")
                .or_else(|| a.get("org.opencontainers.image.title"))
        }) else {
            continue;
        };
        let base = Path::new(filepath)
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or(filepath)
            .to_lowercase();
        if matches!(base.split('.').next(), Some("license" | "licence")) {
            if let Ok(text) = crate::modelpack::read_layer_text(store, layer) {
                if !text.trim().is_empty() {
                    return Some(text);
                }
            }
        }
    }
    // No LICENSE-ish layer found — fall back to whichever
    // `general.license*` metadata key (if any) the GGUF file itself
    // carries, matching this function's own doc comment.
    let info = gguf_info?;
    ["general.license", "general.license.name"]
        .into_iter()
        .filter_map(|key| info.str(key))
        .find(|text| !text.trim().is_empty())
        .map(str::to_string)
}

fn read_json_file(path: &Path) -> Option<serde_json::Value> {
    let data = std::fs::read(path).ok()?;
    serde_json::from_slice(&data).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_native_layout_shows_what_params_json_holds() {
        let params = serde_json::json!({
            "dim": 6144, "n_layers": 88, "n_heads": 48, "vocab_size": 131072,
            "max_seq_len": 262144, "vision_encoder": {"image_size": 1540},
            "quantization": {"qformat_weight": "fp8_e4m3"},
        });
        assert_eq!(
            mistral_params_lines(&params),
            [
                "    hidden size          6144",
                "    layers               88",
                "    attention heads      48",
                "    context length       262144",
                "    vocab size           131072",
                "    vision input         yes",
                "    quantization         fp8_e4m3",
            ]
        );
    }

    #[test]
    fn a_stored_pack_shows_its_params_json_or_its_config_json() {
        use crate::modelpack::mistral::testing::{self, Imported};

        let native = Imported::new(&testing::files());
        match safetensors_config(&native.resolve()) {
            Some(SafetensorsConfig::MistralParams(params)) => assert_eq!(params["dim"], 64),
            _ => panic!("a native pack is described by its params.json"),
        }
        // both files: config.json wins
        let mut files = testing::files();
        files.push((
            "config.json",
            br#"{"model_type": "llama", "hidden_size": 8}"#.to_vec(),
        ));
        let both = Imported::new(&files);
        match safetensors_config(&both.resolve()) {
            Some(SafetensorsConfig::Transformers(config)) => {
                assert_eq!(config["model_type"], "llama")
            }
            _ => panic!("config.json wins when there is one"),
        }
        // neither file: nothing to show
        let bare = Imported::new(&[("model.safetensors", b"w".to_vec())]);
        assert!(safetensors_config(&bare.resolve()).is_none());
    }

    #[test]
    fn json_reads_a_safetensors_config_and_leaves_the_rest_null() {
        let config = SafetensorsConfig::Transformers(serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "max_position_embeddings": 131072, "torch_dtype": "bfloat16",
        }));
        assert_eq!(
            serde_json::to_value(Parameters::new(None, Some(&config))).unwrap(),
            serde_json::json!({
                "architecture": "LlamaForCausalLM", "parameters": null,
                "contextLength": 131072, "quantization": "bfloat16",
            })
        );
        let params = SafetensorsConfig::MistralParams(serde_json::json!({
            "max_seq_len": 262144, "quantization": {"qformat_weight": "fp8_e4m3"},
        }));
        assert_eq!(
            Parameters::new(None, Some(&params)),
            Parameters {
                context_length: Some(262144),
                quantization: Some("fp8_e4m3".to_string()),
                ..Default::default()
            }
        );
        assert_eq!(Parameters::new(None, None), Parameters::default());
    }

    #[test]
    fn a_params_file_without_a_field_leaves_its_row_out() {
        assert!(mistral_params_lines(&serde_json::json!({})).is_empty());
        assert_eq!(
            mistral_params_lines(&serde_json::json!({"n_layers": 2, "vision_encoder": null})),
            ["    layers               2"]
        );
    }
}
