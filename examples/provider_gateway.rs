//! A small multi-provider gateway: one HTTP server that takes OpenAI chat
//! completions, OpenAI Responses and Anthropic Messages requests and sends
//! each to whichever provider the config maps the model name to.
//!
//! Built from llmman's `gateway` and `client` features (the axum server here
//! is an example's own dependency, not the library's):
//!
//! ```text
//! cargo run --example provider_gateway --no-default-features --features gateway,client \
//!     -- --config gateway.toml --listen 127.0.0.1:4000
//! ```
//!
//! ```toml
//! [providers.openai]
//! base_url = "https://api.openai.com/v1"
//! api_key_env = "OPENAI_API_KEY"
//! [providers.openai.models.gpt-5-mini]
//! input = 0.25            # USD per million tokens
//! output = 2.0
//!
//! [providers.anthropic]
//! base_url = "https://api.anthropic.com/v1"
//! wire = "anthropic"
//! api_key_env = "ANTHROPIC_API_KEY"
//!
//! [models.fast]
//! target = "openai/gpt-5-mini"
//!
//! # `weight` says how often a target is tried first; the others are the fallbacks.
//! [models.smart]
//! targets = [
//!     { model = "anthropic/claude-sonnet-4-5", weight = 3 },
//!     { model = "openai/gpt-5", weight = 1 },
//! ]
//! ```
//!
//! Routes: `POST /v1/chat/completions`, `POST /v1/responses`,
//! `POST /v1/messages`, `GET /v1/models`, and `GET /usage` for the token and
//! cost totals since the start (kept in memory; each request also logs a
//! line). The config is the only input: no file is written and nothing is
//! global. There is no inbound authentication, so bind it to loopback.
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

/// Every route, over a gateway: what `main` serves and the test drives.
pub fn router(gateway: Arc<Gateway>) -> Router {
    async fn models(State(g): State<Arc<Gateway>>) -> Response {
        // The aliases, then every `provider/model` the config prices.
        let aliases = g.config.aliases.keys().cloned();
        let direct = g.config.catalog.iter().flat_map(|p| {
            let id = p.id.clone();
            p.models.iter().map(move |m| format!("{id}/{}", m.id))
        });
        let data: Vec<_> = aliases
            .chain(direct)
            .map(|id| json!({ "id": id, "object": "model", "created": 0, "owned_by": "gateway" }))
            .collect();
        Json(json!({ "object": "list", "data": data })).into_response()
    }
    async fn usage(State(g): State<Arc<Gateway>>) -> Response {
        Json(g.usage_json()).into_response()
    }
    Router::new()
        .route(
            "/v1/chat/completions",
            forwards("/v1/chat/completions", Dialect::OpenAi),
        )
        .route(
            "/v1/responses",
            forwards("/v1/responses", Dialect::Responses),
        )
        .route("/v1/messages", forwards("/v1/messages", Dialect::Anthropic))
        .route("/v1/models", get(models))
        .route("/usage", get(usage))
        .fallback(not_found)
        .with_state(gateway)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    support::serve(
        "provider_gateway",
        "a multi-provider gateway for chat completions, Responses and Messages",
        router,
    )
    .await
}
