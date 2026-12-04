//! A small Ollama-compatible front end: the `/api/chat` and `/api/generate`
//! of an Ollama daemon, answered by hosted providers instead of local
//! weights, so Ollama clients work against them. `/v1/chat/completions` is
//! served too, as Ollama does.
//!
//! Built from llmman's `gateway` and `client` features (the axum server here
//! is an example's own dependency, not the library's):
//!
//! ```text
//! cargo run --example ollama_api_server --no-default-features --features gateway,client \
//!     -- --config daemon.toml --listen 127.0.0.1:11434
//! ```
//!
//! The config is the one `provider_gateway` reads; its `[models.<alias>]`
//! names are the model names Ollama clients see in `GET /api/tags`. The
//! replies are NDJSON as `wire::ollama` writes them.
//!
//! The shared forwarding is in `support/mod.rs`.

use std::sync::Arc;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use llmman::usage::Dialect;
use serde_json::json;

pub mod support;
use support::{forwards, not_found, Gateway};

/// The version `GET /api/version` reports.
const VERSION: &str = "0.0.0-llmman-example";

/// Every route, over a gateway: what `main` serves and the test drives.
pub fn router(gateway: Arc<Gateway>) -> Router {
    async fn tags(State(g): State<Arc<Gateway>>) -> Response {
        let models: Vec<_> = g
            .config
            .aliases
            .keys()
            .map(|name| {
                json!({
                    "name": name, "model": name, "modified_at": "1970-01-01T00:00:00Z",
                    "size": 0, "digest": "", "details": { "family": "remote" },
                })
            })
            .collect();
        Json(json!({ "models": models })).into_response()
    }
    async fn version() -> Response {
        Json(json!({ "version": VERSION })).into_response()
    }
    Router::new()
        .route("/api/tags", get(tags))
        .route("/api/version", get(version))
        .route("/api/chat", forwards("/api/chat", Dialect::Ollama))
        .route("/api/generate", forwards("/api/generate", Dialect::Ollama))
        .route(
            "/v1/chat/completions",
            forwards("/v1/chat/completions", Dialect::OpenAi),
        )
        .fallback(not_found)
        .with_state(gateway)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    support::serve(
        "ollama_api_server",
        "an Ollama-compatible front end over hosted providers",
        router,
    )
    .await
}
