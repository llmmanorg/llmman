//! The native checkpoint layout some publishers use for Mistral-family
//! models, as opposed to the Hugging Face transformers layout.
//!
//! A pack is in this layout when its own files say so: a root `params.json`
//! (the model configuration), consolidated safetensors weights
//! (`consolidated.safetensors` or `consolidated-00001-of-00004.safetensors`)
//! and no root `config.json`. Nothing here looks at a model, publisher or
//! source name, so a pack is recognized the same way whether it was pulled
//! from a torrent, Hugging Face, an OCI registry or imported from a directory.
//!
//! The values llmman reads from `config.json` for a transformers checkout
//! (see `cmd::show`, `cmd::serve::backend::vllm_family_args`) are read from
//! `params.json` here.

use std::path::Path;

use serde_json::Value;

/// The model configuration of this layout.
pub const PARAMS_FILE: &str = "params.json";
/// The tokenizer of this layout.
pub const TOKENIZER_FILE: &str = "tekken.json";
const CONFIG_FILE: &str = "config.json";

/// `consolidated.safetensors` or `consolidated-<n>-of-<m>.safetensors`.
fn is_consolidated_weight(name: &str) -> bool {
    let Some(rest) = name
        .strip_suffix(".safetensors")
        .and_then(|stem| stem.strip_prefix("consolidated"))
    else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    rest.strip_prefix('-')
        .and_then(|shard| shard.split_once("-of-"))
        .is_some_and(|(n, m)| digits(n) && digits(m))
}

/// Whether the root-level file names `root_files` are this layout: a
/// `params.json`, consolidated weights, and no `config.json`. A pack that
/// ships both `config.json` and `params.json` is a transformers checkout.
pub fn is_native_layout<'a>(root_files: impl IntoIterator<Item = &'a str>) -> bool {
    let (mut params, mut config, mut weights) = (false, false, false);
    for name in root_files {
        match name {
            PARAMS_FILE => params = true,
            CONFIG_FILE => config = true,
            name => weights |= is_consolidated_weight(name),
        }
    }
    params && weights && !config
}

/// [`is_native_layout`] for a model directory on disk.
pub fn dir_is_native_layout(dir: &Path) -> bool {
    let names: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    is_native_layout(names.iter().map(String::as_str))
}

/// [`is_native_layout`] for the files a manifest's layers name.
pub fn manifest_is_native_layout(manifest: &crate::storage::oci::Manifest) -> bool {
    is_native_layout(
        manifest
            .layers
            .iter()
            .filter_map(super::layer_filepath)
            .filter(|path| !path.contains('/')),
    )
}

/// `params.json` of a model directory, if it reads as a JSON object.
pub fn read_params(dir: &Path) -> Option<Value> {
    parse_params(&std::fs::read(dir.join(PARAMS_FILE)).ok()?)
}

/// `params.json` from its bytes, if they are a JSON object.
pub fn parse_params(bytes: &[u8]) -> Option<Value> {
    serde_json::from_slice::<Value>(bytes)
        .ok()
        .filter(Value::is_object)
}

/// Whether `params` declares a vision encoder, as a top-level
/// `vision_encoder` or a `multimodal.vision_encoder_args`.
pub fn has_vision(params: &Value) -> bool {
    let present = |v: Option<&Value>| v.is_some_and(|v| !v.is_null());
    present(params.get("vision_encoder"))
        || present(
            params
                .get("multimodal")
                .and_then(|m| m.get("vision_encoder_args")),
        )
}

/// The context length `params` states: `max_seq_len`, else
/// `max_position_embeddings`.
pub fn context_length(params: &Value) -> Option<u64> {
    ["max_seq_len", "max_position_embeddings"]
        .iter()
        .find_map(|key| params.get(key)?.as_u64())
}

/// How many tokens the multi-token-prediction head in `params` is built to
/// draft (`mtp.depth`); `None` when there is no such head or no positive
/// depth.
pub fn mtp_depth(params: &Value) -> Option<u32> {
    let depth = params.get("mtp")?.get("depth")?.as_u64()?;
    u32::try_from(depth).ok().filter(|d| *d > 0)
}

/// The weight quantization `params` names (`quantization.qformat_weight` or
/// `quantization.quant_method`), else its `dtype`.
pub fn quantization(params: &Value) -> Option<String> {
    let text = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_string);
    let quantization = params.get("quantization");
    text(quantization.and_then(|q| q.get("qformat_weight")))
        .or_else(|| text(quantization.and_then(|q| q.get("quant_method"))))
        .or_else(|| text(params.get("dtype")))
}

/// The multi-token-prediction depth of the model directory `dir`'s
/// `params.json` (see [`mtp_depth`]).
pub fn dir_mtp_depth(dir: &Path) -> Option<u32> {
    read_params(dir).as_ref().and_then(mtp_depth)
}

/// Packs in this layout for tests: the real file names, tiny stand-in
/// contents made at test time.
#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};

    use crate::modelpack::{resolve_model, ModelPath};
    use crate::sources::{local, Target};

    pub(crate) const PARAMS: &str = r#"{"dim": 64, "n_layers": 2, "n_heads": 4,
        "vocab_size": 1000, "max_seq_len": 8192, "vision_encoder": {"image_size": 16},
        "mtp": {"n_layers": 1, "depth": 3}, "quantization": {"qformat_weight": "fp8_e4m3"}}"#;

    pub(crate) const TOKENIZER: &str = r#"{"config": {"version": "v13"},
        "vocab": [{"rank": 0, "token_bytes": "AA==", "token_str": "x"}],
        "special_tokens": [{"rank": 0, "token_str": "<unk>", "is_control": true},
                           {"rank": 1, "token_str": "[TOOL_CALLS]", "is_control": true},
                           {"rank": 2, "token_str": "[THINK]", "is_control": true},
                           {"rank": 3, "token_str": "[/THINK]", "is_control": true}]}"#;

    /// The file names of a release in this layout, sharded.
    pub(crate) fn files() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            (
                "consolidated-00001-of-00002.safetensors",
                b"shard one".to_vec(),
            ),
            (
                "consolidated-00002-of-00002.safetensors",
                b"shard two".to_vec(),
            ),
            (
                "consolidated.safetensors.index.json",
                br#"{"weight_map": {}}"#.to_vec(),
            ),
            ("params.json", PARAMS.as_bytes().to_vec()),
            ("tekken.json", TOKENIZER.as_bytes().to_vec()),
        ]
    }

    pub(crate) fn write(root: &Path, files: &[(&str, Vec<u8>)]) {
        for (name, bytes) in files {
            std::fs::write(root.join(name), bytes).unwrap();
        }
    }

    /// A directory holding `files`.
    pub(crate) fn dir(files: &[(&str, Vec<u8>)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), files);
        dir
    }

    /// `files` imported from a directory into a fresh store, the way
    /// `llmman pull /path` does it.
    pub(crate) struct Imported {
        pub(crate) layout: tempfile::TempDir,
        pub(crate) cache: tempfile::TempDir,
        pub(crate) reference: String,
        _source: tempfile::TempDir,
    }

    impl Imported {
        pub(crate) fn new(files: &[(&str, Vec<u8>)]) -> Self {
            let source = dir(files);
            let layout = tempfile::tempdir().unwrap();
            crate::hf::oci::ensure_layout(layout.path()).unwrap();
            let reference = source.path().to_str().unwrap().to_string();
            local::pull(
                &reference,
                &Target {
                    layout_dir: layout.path(),
                    progress_key: "",
                    store_as: None,
                },
            )
            .unwrap();
            Self {
                layout,
                cache: tempfile::tempdir().unwrap(),
                reference,
                _source: source,
            }
        }

        pub(crate) fn resolve(&self) -> ModelPath {
            resolve_model(self.layout.path(), self.cache.path(), &self.reference).unwrap()
        }

        pub(crate) fn dir(&self) -> PathBuf {
            self.resolve().path().to_path_buf()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consolidated_weight_names() {
        for yes in [
            "consolidated.safetensors",
            "consolidated-00001-of-00004.safetensors",
            "consolidated-1-of-2.safetensors",
        ] {
            assert!(is_consolidated_weight(yes), "{yes}");
        }
        for no in [
            "consolidated.safetensors.index.json",
            "consolidated.00.pth",
            "consolidated-of-00004.safetensors",
            "consolidated-00001-of-.safetensors",
            "consolidated-00001.safetensors",
            "consolidated-a-of-b.safetensors",
            "consolidatedx.safetensors",
            "model.safetensors",
            "Consolidated.safetensors",
        ] {
            assert!(!is_consolidated_weight(no), "{no}");
        }
    }

    #[test]
    fn the_layout_is_params_plus_consolidated_weights_without_config() {
        let shards = [
            "consolidated-00001-of-00002.safetensors",
            "consolidated-00002-of-00002.safetensors",
            "consolidated.safetensors.index.json",
            "params.json",
            "tekken.json",
        ];
        assert!(is_native_layout(shards));
        assert!(is_native_layout([
            "params.json",
            "consolidated.safetensors"
        ]));
        // a transformers checkout that also ships the native files is not it
        assert!(!is_native_layout(shards.into_iter().chain(["config.json"])));
        // params.json without consolidated weights
        assert!(!is_native_layout(["params.json", "model.safetensors"]));
        assert!(!is_native_layout(["params.json", "tekken.json"]));
        // consolidated weights without params.json
        assert!(!is_native_layout(["consolidated.safetensors"]));
        assert!(!is_native_layout([]));
    }

    #[test]
    fn params_facts() {
        let params = parse_params(
            br#"{"dim": 8, "max_seq_len": 4096, "vision_encoder": {"image_size": 4},
                 "mtp": {"depth": 3, "n_layers": 1},
                 "quantization": {"qformat_weight": "fp8_e4m3"}}"#,
        )
        .unwrap();
        assert!(has_vision(&params));
        assert_eq!(context_length(&params), Some(4096));
        assert_eq!(mtp_depth(&params), Some(3));
        assert_eq!(quantization(&params).as_deref(), Some("fp8_e4m3"));

        let nested = parse_params(
            br#"{"multimodal": {"vision_encoder_args": {"image_size": 4}},
                 "max_position_embeddings": 1000, "dtype": "bfloat16"}"#,
        )
        .unwrap();
        assert!(has_vision(&nested));
        assert_eq!(context_length(&nested), Some(1000));
        assert_eq!(quantization(&nested).as_deref(), Some("bfloat16"));

        let bare = parse_params(br#"{"dim": 8, "vision_encoder": null, "mtp": {}}"#).unwrap();
        assert!(!has_vision(&bare));
        assert_eq!(context_length(&bare), None);
        assert_eq!(mtp_depth(&bare), None);
        assert_eq!(quantization(&bare), None);
        for depth in ["0", "-1", "\"3\"", "null", "99999999999"] {
            let p = parse_params(format!(r#"{{"mtp": {{"depth": {depth}}}}}"#).as_bytes());
            assert_eq!(mtp_depth(&p.unwrap()), None, "{depth}");
        }
        assert!(parse_params(b"[1]").is_none());
        assert!(parse_params(b"{").is_none());
    }

    #[test]
    fn dir_mtp_depth_reads_params() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(dir_mtp_depth(dir.path()), None);
        std::fs::write(dir.path().join(PARAMS_FILE), r#"{"mtp": {"depth": 2}}"#).unwrap();
        assert_eq!(dir_mtp_depth(dir.path()), Some(2));
        std::fs::write(dir.path().join(PARAMS_FILE), "not json").unwrap();
        assert_eq!(dir_mtp_depth(dir.path()), None);
    }
    use super::testing::{self, Imported};
    use crate::modelpack::{
        capabilities, resolve_model_dir, stored_format, stored_is_mistral_native, ModelFormat,
        ModelPath, CAPABILITY_COMPLETION, CAPABILITY_VISION,
    };
    use crate::storage::OciStore;

    fn without(names: &[&str]) -> Vec<(&'static str, Vec<u8>)> {
        let mut files = testing::files();
        files.retain(|(name, _)| !names.contains(name));
        files
    }

    fn with(extra: &[(&'static str, &str)]) -> Vec<(&'static str, Vec<u8>)> {
        let mut files = testing::files();
        files.extend(extra.iter().map(|(n, b)| (*n, b.as_bytes().to_vec())));
        files
    }

    #[test]
    fn an_imported_pack_is_recognised_by_its_files() {
        let pack = Imported::new(&testing::files());
        let model = pack.resolve();
        assert!(matches!(model, ModelPath::SafeTensors(_)));
        assert!(model.is_mistral_native());
        assert_eq!(
            stored_format(pack.layout.path(), &pack.reference).unwrap(),
            ModelFormat::SafeTensors
        );
        assert!(stored_is_mistral_native(
            pack.layout.path(),
            &pack.reference
        ));
        assert!(!stored_is_mistral_native(
            pack.layout.path(),
            "no/such:model"
        ));

        let dir = pack.dir();
        assert!(dir.join("params.json").is_file() && !dir.join("config.json").exists());
        assert!(dir_is_native_layout(&dir));
        assert_eq!(dir_mtp_depth(&dir), Some(3));

        let store = OciStore::open(pack.layout.path()).unwrap();
        let manifest = store
            .read_manifest(&store.find(&pack.reference).unwrap().digest)
            .unwrap();
        assert!(manifest_is_native_layout(&manifest));
        assert_eq!(
            capabilities(&store, &manifest),
            [CAPABILITY_COMPLETION, CAPABILITY_VISION]
        );
    }

    #[test]
    fn a_directory_in_the_layout_is_served_as_safetensors_without_a_config_json() {
        let dir = testing::dir(&testing::files());
        let model = resolve_model_dir(dir.path()).unwrap();
        assert!(matches!(model, ModelPath::SafeTensors(_)) && model.is_mistral_native());
        let plain = testing::dir(&[("model.safetensors", b"w".to_vec())]);
        let err = resolve_model_dir(plain.path()).err().unwrap().to_string();
        assert!(err.contains("holds no model"), "{err}");
    }

    #[test]
    fn a_pack_with_a_config_json_is_a_transformers_pack_whatever_else_it_holds() {
        let pack = Imported::new(&with(&[("config.json", r#"{"model_type": "llama"}"#)]));
        let model = pack.resolve();
        assert!(matches!(model, ModelPath::SafeTensors(_)));
        assert!(!model.is_mistral_native());
        assert!(!stored_is_mistral_native(
            pack.layout.path(),
            &pack.reference
        ));
        let store = OciStore::open(pack.layout.path()).unwrap();
        let manifest = store
            .read_manifest(&store.find(&pack.reference).unwrap().digest)
            .unwrap();
        assert!(!manifest_is_native_layout(&manifest));
        // its vision encoder is not read from params.json: that is config.json's job
        assert_eq!(capabilities(&store, &manifest), [CAPABILITY_COMPLETION]);
    }

    #[test]
    fn params_json_without_consolidated_weights_is_not_the_layout() {
        let files = {
            let mut f = without(&[
                "consolidated-00001-of-00002.safetensors",
                "consolidated-00002-of-00002.safetensors",
            ]);
            f.push(("model.safetensors", b"weights".to_vec()));
            f
        };
        let pack = Imported::new(&files);
        assert!(matches!(pack.resolve(), ModelPath::SafeTensors(_)));
        assert!(!pack.resolve().is_mistral_native());
        assert!(!stored_is_mistral_native(
            pack.layout.path(),
            &pack.reference
        ));
    }

    #[test]
    fn a_single_consolidated_file_is_the_layout() {
        let files = {
            let mut f = without(&[
                "consolidated-00001-of-00002.safetensors",
                "consolidated-00002-of-00002.safetensors",
                "consolidated.safetensors.index.json",
            ]);
            f.push(("consolidated.safetensors", b"weights".to_vec()));
            f
        };
        let pack = Imported::new(&files);
        assert!(pack.resolve().is_mistral_native());
        assert!(stored_is_mistral_native(
            pack.layout.path(),
            &pack.reference
        ));
    }

    #[test]
    fn consolidated_weights_without_params_json_are_not_the_layout() {
        let pack = Imported::new(&without(&["params.json"]));
        assert!(!pack.resolve().is_mistral_native());
        assert!(!stored_is_mistral_native(
            pack.layout.path(),
            &pack.reference
        ));
    }

    #[test]
    fn the_layout_in_a_subdirectory_is_not_the_root_layout() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        testing::write(&dir.path().join("sub"), &testing::files());
        assert!(!dir_is_native_layout(dir.path()));
        assert!(dir_is_native_layout(&dir.path().join("sub")));
    }
}
