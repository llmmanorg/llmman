//! The Ollama API types only the daemon serves (listing, show, pull,
//! create, embed). The chat wire types and their conversions are in
//! [`crate::wire::types`], re-exported here.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub(super) use crate::wire::ids::gen_id;
pub(super) use crate::wire::types::*;

// Also `Deserialize`: a node reads its peers' tags/ps answers back in.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct OllamaTagsResponse {
    pub(super) models: Vec<OllamaModelInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct OllamaModelInfo {
    pub(super) name: String,
    pub(super) model: String,
    pub(super) size: u64,
    pub(super) digest: String,
    pub(super) modified_at: String,
    pub(super) details: OllamaModelDetails,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct OllamaModelDetails {
    /// Always empty: llmman has no equivalent of ollama's `FROM <model>`
    /// derivation, but clients read the field.
    #[serde(default)]
    pub(super) parent_model: String,
    pub(super) format: String,
    pub(super) family: String,
    /// `family` in a list, as ollama reports it.
    #[serde(default)]
    pub(super) families: Vec<String>,
    pub(super) parameter_size: String,
    pub(super) quantization_level: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct OllamaPsResponse {
    pub(super) models: Vec<OllamaRunningModelInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct OllamaRunningModelInfo {
    pub(super) name: String,
    pub(super) model: String,
    /// When this model will be automatically unloaded if left idle —
    /// `None` (serialized as JSON `null`) when its `keep_alive` is
    /// "forever" (see `RunningModel::keep_alive`); real Ollama instead
    /// sends the sentinel zero time `"0001-01-01T00:00:00Z"` for that
    /// case, which every Ollama-API client already treats as "far future
    /// timestamp, not a real deadline" rather than parsing it — `null` is
    /// less surprising to a client not expecting Go's zero-value
    /// convention, and is exactly how `handle_show`/etc. already spell
    /// "not applicable" elsewhere in this module.
    pub(super) expires_at: Option<String>,
    pub(super) digest: String,
    /// The memory the model takes as its engine reported it, else the size
    /// it is stored at.
    pub(super) size: u64,
    /// The part of `size` in GPU memory; 0 also where the engine reports
    /// nothing. Not `null`, which an older peer cannot read.
    pub(super) size_vram: u64,
    /// Absent where it is not known, and from an older peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) details: Option<OllamaModelDetails>,
    // Real Ollama /api/ps shape ends here (see api.ProcessModelResponse in
    // ollama/api/types.go), but for `context_length`; the fields below are
    // llmman-specific additions for `llmman ps` — safe for any other
    // Ollama-API client to ignore.
    pub(super) pid: Option<u32>,
    pub(super) port: u16,
    pub(super) processor: String,
    pub(super) context_length: Option<u64>,
    pub(super) started_at: String,
    /// The peer this model is loaded on; absent for this node's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) node: Option<String>,
    /// Requests currently being served or waiting for a slot; absent from
    /// an older peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) in_flight: Option<u32>,
    /// llama-server's parallel slot count when known; absent otherwise and
    /// from an older peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) slots: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OllamaShowRequest {
    #[serde(default)]
    pub(super) model: String,
    pub(super) name: Option<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct OllamaShowResponse {
    pub(super) model_info: serde_json::Value,
    pub(super) details: OllamaModelDetails,
    /// Ollama's `api.ShowResponse.Capabilities`; see
    /// `crate::modelpack::capabilities`.
    pub(super) capabilities: Vec<String>,
    /// Ollama's `api.ShowResponse.Template` (see
    /// `crate::modelpack::chat_template`); absent when there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) template: Option<String>,
    /// Ollama's `api.ShowResponse.Thinking`, which clients read to offer a
    /// model's levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking: Option<crate::chat_template::Thinking>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OllamaDeleteRequest {
    #[serde(default)]
    pub(super) model: String,
    pub(super) name: Option<String>,
}

/// `POST /api/copy` — ollama's `api.CopyRequest`.
#[derive(Debug, Deserialize)]
pub(super) struct OllamaCopyRequest {
    pub(super) source: String,
    pub(super) destination: String,
}

/// `POST /api/create` — the subset of ollama's `api.CreateRequest` this
/// daemon honours; see [`handle_create`](super::ollama::handle_create).
#[derive(Debug, Deserialize)]
pub(super) struct OllamaCreateRequest {
    #[serde(default)]
    pub(super) model: String,
    /// Deprecated spelling of `model`.
    #[serde(default)]
    pub(super) name: String,
    /// An existing model to alias.
    #[serde(default)]
    pub(super) from: Option<String>,
    /// `{"<filename>": "sha256:<digest>"}` of blobs uploaded via
    /// `/api/blobs/<digest>`.
    #[serde(default)]
    pub(super) files: Option<HashMap<String, String>>,
    #[serde(default = "bool_true")]
    pub(super) stream: bool,
    /// Every other (Modelfile) field, kept so `handle_create` can refuse
    /// them by name rather than silently drop them.
    #[serde(flatten)]
    pub(super) unsupported: HashMap<String, serde_json::Value>,
}

/// `POST /api/embed` — ollama's `api.EmbedRequest`.
#[derive(Debug, Deserialize, Serialize)]
pub(super) struct OllamaEmbedRequest {
    pub(super) model: String,
    /// A string or an array of strings.
    #[serde(default)]
    pub(super) input: serde_json::Value,
    /// Defaults to true, as on ollama; `false` makes an over-long input a 400.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) truncate: Option<bool>,
    /// Cut each vector to this many values and re-normalise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) dimensions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) options: Option<serde_json::Value>,
    /// See `OllamaGenerateRequest::keep_alive`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) keep_alive: Option<serde_json::Value>,
}

/// ollama's `api.EmbedResponse`.
#[derive(Debug, Serialize)]
pub(super) struct OllamaEmbedResponse {
    pub(super) model: String,
    pub(super) embeddings: Vec<Vec<f32>>,
    pub(super) total_duration: u64,
    pub(super) load_duration: u64,
    pub(super) prompt_eval_count: u64,
}

/// `POST /api/embeddings` — ollama's legacy single-prompt `api.EmbeddingRequest`.
#[derive(Debug, Deserialize, Serialize)]
pub(super) struct OllamaEmbeddingsRequest {
    pub(super) model: String,
    #[serde(default)]
    pub(super) prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) options: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) keep_alive: Option<serde_json::Value>,
}

/// ollama's `api.EmbeddingResponse` — `float64`s there, hence `f64`.
#[derive(Debug, Serialize)]
pub(super) struct OllamaEmbeddingsResponse {
    pub(super) embedding: Vec<f64>,
}

/// The parts of a backend's OpenAI `/v1/embeddings` response read here.
#[derive(Debug, Deserialize)]
pub(super) struct OAIEmbeddingsResponse {
    pub(super) data: Vec<OAIEmbeddingsDatum>,
    #[serde(default)]
    pub(super) usage: OAIEmbeddingsUsage,
}

#[derive(Debug, Deserialize)]
pub(super) struct OAIEmbeddingsDatum {
    #[serde(default)]
    pub(super) index: usize,
    pub(super) embedding: Vec<f32>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct OAIEmbeddingsUsage {
    pub(super) prompt_tokens: Option<u64>,
}
