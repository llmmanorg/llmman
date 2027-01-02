//! What the ledger and the client are told a reply cost, through the
//! daemon's own routes against a provider that answers in the shapes the
//! providers document. The prices and the expected dollars are from the
//! providers' price pages, not from a catalog.

use super::inference_tests::{finished, value};
use super::spend::Spend;
use super::test_support::{ledger_of, rendered_registry, serve_router_with, test_inner};
use super::*;
use crate::usage::{Decoder, Dialect, Entry};
use serde_json::{json, Value};

/// models.dev's shape, at the list prices.
fn catalog() -> crate::providers::Catalog {
    let context = |above: u64, input: f64, output: f64, read: f64, write: Option<f64>| {
        json!([{ "tier": { "type": "context", "size": above }, "input": input, "output": output,
                 "cache_read": read, "cache_write": write }])
    };
    let provider = |models: Value| {
        let models: serde_json::Map<_, _> = models.as_object().unwrap().iter().fold(
            serde_json::Map::new(),
            |mut all, (id, cost)| {
                let mode = |multiple: f64| {
                    let rate = |name: &str| cost[name].as_f64().unwrap() * multiple;
                    json!({ "cost": { "input": rate("input"), "output": rate("output") } })
                };
                let modes = json!({ "fast": mode(2.0), "flex": mode(0.5) });
                let model = json!({ "cost": cost, "experimental": { "modes": modes } });
                all.insert(id.clone(), model);
                all
            },
        );
        json!({ "npm": "@ai-sdk/openai-compatible", "api": "https://provider.invalid/v1",
                "env": ["LLMMAN_TEST_PROVIDER_KEY_UNSET"], "models": models })
    };
    let catalog = json!({
        "anthropic": provider(json!({
            "claude-opus-5-6": { "input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5 },
            "claude-sonnet-4-6": { "input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75 },
            "claude-haiku-5-5": { "input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write": 0.125,
                                  "tiers": context(100_000, 0.5, 2.5, 0.05, Some(0.625)) },
        })),
        "openai": provider(json!({
            "gpt-6.2-sol": { "input": 2, "output": 10, "cache_read": 0.1, "cache_write": 2.5,
                             "tiers": context(272_000, 4.0, 15.0, 0.2, Some(5.0)) },
            "gpt-6-luna": { "input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write": 0.125 },
        })),
        "google": provider(json!({
            "gemini-3.1-pro-preview": { "input": 2, "output": 12, "cache_read": 0.2,
                                        "tiers": context(200_000, 4.0, 18.0, 0.4, None) },
            "gemini-4-carbon": { "input": 4, "output": 20, "cache_read": 0.2 },
        })),
        "xai": provider(json!({ "grok-4.7": { "input": 2, "output": 6, "cache_read": 0.5 } })),
        "deepseek": provider(json!({
            "deepseek-flash": { "input": 0.15, "output": 0.6, "cache_read": 0.003 },
        })),
        "moonshotai": provider(json!({
            "kimi-k3.1-pro": { "input": 2, "output": 10, "cache_read": 0.2 },
        })),
        "groq": provider(json!({
            "openai/gpt-oss-120b": { "input": 0.33, "output": 0.71, "cache_read": 0.17 },
        })),
        "openrouter": provider(json!({
            "anthropic/claude-opus-5.6": { "input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5 },
        })),
    });
    crate::providers::Catalog::from_json(catalog.to_string().as_bytes()).unwrap()
}

/// The provider API a case's `usage` object is from.
#[derive(Clone, Copy, PartialEq)]
enum Api {
    Messages,
    Chat,
    Responses,
}

struct Case {
    name: &'static str,
    model: &'static str,
    api: Api,
    usage: Value,
    /// US dollars; `None` for no price.
    want: Option<f64>,
    /// Prompt and output tokens billed.
    tokens: (u64, u64),
    /// The streamed usage comes twice.
    twice: bool,
    /// The `service_tier` beside the usage.
    tier: &'static str,
}

/// A Messages `usage`: plain input, cache read, written for 5 minutes and
/// for an hour, output.
fn messages(input: u64, read: u64, short: u64, long: u64, output: u64) -> Value {
    json!({
        "input_tokens": input, "output_tokens": output, "cache_read_input_tokens": read,
        "cache_creation_input_tokens": short + long,
        "cache_creation": { "ephemeral_5m_input_tokens": short, "ephemeral_1h_input_tokens": long },
    })
}

/// A chat `usage`: prompt, cached part, output, total, and thinking if itemised.
fn chat(prompt: u64, cached: u64, output: u64, total: u64, thinking: Option<u64>) -> Value {
    json!({
        "prompt_tokens": prompt, "completion_tokens": output, "total_tokens": total,
        "prompt_tokens_details": { "cached_tokens": cached },
        "completion_tokens_details": thinking.map(|n| json!({ "reasoning_tokens": n })),
    })
}

fn with(mut usage: Value, extra: Value) -> Value {
    let extra = extra.as_object().unwrap().clone();
    usage.as_object_mut().unwrap().extend(extra);
    usage
}

fn cases() -> Vec<Case> {
    let case = |name, model, api, usage, want: f64, tokens| Case {
        name,
        model,
        api,
        usage,
        want: Some(want),
        tokens,
        twice: false,
        tier: "default",
    };
    const OPUS: &str = "anthropic/claude-opus-5-6";
    const HAIKU: &str = "anthropic/claude-haiku-5-5";
    const SOL: &str = "openai/gpt-6.2-sol";
    const PRO: &str = "google/gemini-3.1-pro-preview";
    const CARBON: &str = "google/gemini-4-carbon";
    const GROK: &str = "xai/grok-4.7";
    const ROUTED: &str = "openrouter/anthropic/claude-opus-5.6";
    let anthropic =
        |name, model, usage, want, tokens| case(name, model, Api::Messages, usage, want, tokens);
    let openai =
        |name, model, usage, want, tokens| case(name, model, Api::Chat, usage, want, tokens);
    let written = |details: Value| json!({ "input_tokens_details": details });
    let routed = || chat(3_000, 2_000, 500, 3_500, None);
    let compacted = json!({ "iterations": [
        { "type": "compaction", "input_tokens": 180_000, "output_tokens": 3_500 },
        { "type": "message", "input_tokens": 23_000, "output_tokens": 1_000 },
    ] });
    vec![
        anthropic(
            "A01",
            OPUS,
            messages(1_000, 0, 0, 0, 500),
            0.014,
            (1_000, 500),
        ),
        anthropic(
            "A02-read",
            OPUS,
            messages(500, 20_000, 0, 0, 800),
            0.022,
            (20_500, 800),
        ),
        anthropic(
            "A03-5m",
            OPUS,
            messages(200, 0, 10_000, 0, 300),
            0.0568,
            (10_200, 300),
        ),
        anthropic(
            "A04-1h",
            OPUS,
            messages(200, 0, 0, 10_000, 300),
            0.0868,
            (10_200, 300),
        ),
        anthropic(
            "A05-1h-read",
            OPUS,
            messages(200, 5_000, 0, 10_000, 300),
            0.0878,
            (15_200, 300),
        ),
        anthropic(
            "A06-5m-1h",
            "anthropic/claude-sonnet-4-6",
            messages(200, 0, 4_000, 6_000, 300),
            0.0561,
            (10_200, 300),
        ),
        anthropic(
            "A09-tier",
            HAIKU,
            messages(10_000, 90_000, 0, 0, 1_000),
            0.0024,
            (100_000, 1_000),
        ),
        anthropic(
            "A10-over-tier",
            HAIKU,
            messages(10_001, 90_000, 0, 0, 1_000),
            0.012_000_5,
            (100_001, 1_000),
        ),
        anthropic(
            "A11-tier-1h",
            HAIKU,
            messages(1_000, 0, 0, 120_000, 1_000),
            0.123,
            (121_000, 1_000),
        ),
        anthropic(
            "A13-thinking",
            OPUS,
            with(
                messages(1_000, 0, 0, 0, 5_000),
                json!({ "output_tokens_details": { "thinking_tokens": 4_200 } }),
            ),
            0.104,
            (1_000, 5_000),
        ),
        Case {
            twice: true,
            ..anthropic(
                "A17-twice",
                OPUS,
                messages(1_000, 2_000, 0, 0, 500),
                0.0144,
                (3_000, 500),
            )
        },
        anthropic(
            "A20-compaction",
            OPUS,
            with(messages(23_000, 0, 0, 0, 1_000), compacted.clone()),
            0.902,
            (203_000, 4_500),
        ),
        anthropic(
            "A14-fast",
            OPUS,
            with(messages(1_000, 0, 0, 0, 5_000), json!({ "speed": "fast" })),
            0.208,
            (1_000, 5_000),
        ),
        anthropic(
            "A15-us",
            OPUS,
            with(
                messages(1_000, 0, 0, 0, 5_000),
                json!({ "speed": "standard", "inference_geo": "us", "service_tier": "priority" }),
            ),
            0.1144,
            (1_000, 5_000),
        ),
        Case {
            tier: "fast",
            ..openai(
                "O10-fast",
                SOL,
                chat(1_000, 0, 5_000, 6_000, None),
                0.104,
                (1_000, 5_000),
            )
        },
        Case {
            tier: "priority",
            ..openai(
                "O11-priority",
                "openai/gpt-6-luna",
                chat(1_000, 0, 5_000, 6_000, None),
                0.0052,
                (1_000, 5_000),
            )
        },
        Case {
            tier: "flex",
            ..case(
                "O12-flex",
                SOL,
                Api::Responses,
                json!({ "input_tokens": 1_000, "output_tokens": 5_000, "total_tokens": 6_000 }),
                0.026,
                (1_000, 5_000),
            )
        },
        // The tier is picked by the longest prompt sent, not by their sum.
        anthropic(
            "A21-short-passes",
            HAIKU,
            with(
                messages(60_000, 0, 0, 0, 1_000),
                json!({ "iterations": [messages(60_000, 0, 0, 0, 1_000), messages(0, 60_000, 0, 1_000, 1_000)] }),
            ),
            0.0078,
            (121_000, 2_000),
        ),
        openai(
            "O01",
            SOL,
            chat(1_000, 0, 500, 1_500, None),
            0.007,
            (1_000, 500),
        ),
        openai(
            "O02-cached",
            SOL,
            chat(10_000, 9_000, 500, 10_500, None),
            0.0079,
            (10_000, 500),
        ),
        case(
            "O03-30m",
            SOL,
            Api::Responses,
            with(
                json!({ "input_tokens": 10_000, "output_tokens": 500, "total_tokens": 10_500 }),
                written(json!({ "cached_tokens": 1_000, "cache_write_tokens": 8_000,
                    "cache_write_tokens_details": { "ttl_30m_tokens": 8_000, "ttl_12h_tokens": 0 } })),
            ),
            0.0271,
            (10_000, 500),
        ),
        case(
            "O04-12h",
            SOL,
            Api::Responses,
            with(
                json!({ "input_tokens": 12_000, "output_tokens": 500, "total_tokens": 12_500 }),
                written(json!({ "cached_tokens": 4_000, "cache_write_tokens": 7_000,
                    "cache_write_tokens_details": { "ttl_30m_tokens": 3_000, "ttl_12h_tokens": 4_000 } })),
            ),
            0.0349,
            (12_000, 500),
        ),
        openai(
            "O06-tier",
            SOL,
            chat(272_000, 270_000, 1_000, 273_000, None),
            0.041,
            (272_000, 1_000),
        ),
        openai(
            "O07-over-tier",
            SOL,
            chat(272_001, 270_000, 1_000, 273_001, None),
            0.077_004,
            (272_001, 1_000),
        ),
        openai(
            "O08-reasoning",
            SOL,
            chat(1_000, 0, 5_000, 6_000, Some(4_500)),
            0.052,
            (1_000, 5_000),
        ),
        case(
            "O09-reasoning",
            SOL,
            Api::Responses,
            json!({ "input_tokens": 1_000, "output_tokens": 5_000, "total_tokens": 6_000,
                    "output_tokens_details": { "reasoning_tokens": 4_500 } }),
            0.052,
            (1_000, 5_000),
        ),
        Case {
            twice: true,
            ..openai(
                "O14-twice",
                SOL,
                chat(1_000, 0, 500, 1_500, None),
                0.007,
                (1_000, 500),
            )
        },
        openai(
            "O16-one",
            "openai/gpt-6-luna",
            chat(1, 1, 1, 2, None),
            0.000_000_51,
            (1, 1),
        ),
        Case {
            want: None,
            ..openai(
                "O17-no-price",
                "openai/gpt-unlisted",
                chat(1_000, 0, 500, 1_500, None),
                0.0,
                (1_000, 500),
            )
        },
        openai(
            "G01",
            PRO,
            chat(1_000, 0, 500, 1_500, None),
            0.008,
            (1_000, 500),
        ),
        openai(
            "G03-tier",
            PRO,
            chat(200_000, 180_000, 1_000, 201_000, None),
            0.088,
            (200_000, 1_000),
        ),
        openai(
            "G04-over-tier",
            PRO,
            chat(200_001, 180_000, 1_000, 201_001, None),
            0.170_004,
            (200_001, 1_000),
        ),
        openai(
            "G05-thinking",
            CARBON,
            chat(11, 0, 4, 33, None),
            0.000_484,
            (11, 22),
        ),
        openai(
            "G06-thinking",
            CARBON,
            chat(1_000, 0, 300, 9_300, None),
            0.17,
            (1_000, 8_300),
        ),
        openai(
            "G07-itemised",
            PRO,
            chat(1_000, 0, 43, 1_474, Some(431)),
            0.007_688,
            (1_000, 474),
        ),
        // A charge in xAI's words is xAI's alone.
        openai(
            "G08-charge",
            CARBON,
            with(
                chat(11, 0, 4, 33, None),
                json!({ "cost_in_usd_ticks": 6_730_000 }),
            ),
            0.000_484,
            (11, 22),
        ),
        openai(
            "X01-charge",
            GROK,
            with(
                chat(32, 6, 9, 135, Some(94)),
                json!({ "cost_in_usd_ticks": 6_730_000 }),
            ),
            0.000_673,
            (32, 103),
        ),
        openai(
            "X02-no-charge",
            GROK,
            chat(1_000, 0, 300, 4_300, Some(3_000)),
            0.0218,
            (1_000, 3_300),
        ),
        openai(
            "D01",
            "deepseek/deepseek-flash",
            with(
                chat(10_000, 8_000, 500, 10_500, Some(300)),
                json!({ "prompt_cache_hit_tokens": 8_000, "prompt_cache_miss_tokens": 2_000 }),
            ),
            0.000_624,
            (10_000, 500),
        ),
        openai(
            "M01",
            "moonshotai/kimi-k3.1-pro",
            chat(373, 0, 112, 485, Some(90)),
            0.001_866,
            (373, 112),
        ),
        openai(
            "Q01",
            "groq/openai/gpt-oss-120b",
            chat(2_000, 1_000, 500, 2_500, Some(200)),
            0.000_855,
            (2_000, 500),
        ),
        openai(
            "R01",
            ROUTED,
            with(routed(), json!({ "cost": 0.0144 })),
            0.0144,
            (3_000, 500),
        ),
        openai(
            "R02-dearer",
            ROUTED,
            with(routed(), json!({ "cost": 0.01584 })),
            0.01584,
            (3_000, 500),
        ),
        // Its fee of 5%, and what the provider behind it bills the caller.
        openai(
            "R03-own-key",
            ROUTED,
            with(
                routed(),
                json!({ "cost": 0.00072, "is_byok": true, "cost_details": { "upstream_inference_cost": 0.0144 } }),
            ),
            0.01512,
            (3_000, 500),
        ),
        openai(
            "R04-zero",
            ROUTED,
            with(routed(), json!({ "cost": 0 })),
            0.0144,
            (3_000, 500),
        ),
        openai(
            "R05-unlisted",
            "openrouter/new/model",
            with(routed(), json!({ "cost": 0.0021 })),
            0.0021,
            (3_000, 500),
        ),
        // Only a provider known to report its charge is taken at its word.
        openai(
            "O18-cost",
            SOL,
            with(chat(1_000, 0, 500, 1_500, None), json!({ "cost": 9 })),
            0.007,
            (1_000, 500),
        ),
    ]
}

/// The provider: answers the case the prompt names on the API it is from,
/// and has no other route.
async fn provider(uri: axum::http::Uri, Json(request): Json<Value>) -> Response {
    let text = request.to_string();
    let name = text.split("CASE=").nth(1).unwrap();
    let name = &name[..name.find(['"', '\\']).unwrap()];
    let case = cases().into_iter().find(|c| c.name == name).unwrap();
    let api = match uri.path() {
        "/v1/messages" => Api::Messages,
        "/v1/chat/completions" => Api::Chat,
        _ => Api::Responses,
    };
    if api != case.api {
        return StatusCode::NOT_FOUND.into_response();
    }
    let usage = &case.usage;
    let stream = request["stream"] == true;
    let tier = case.tier;
    let whole = match api {
        Api::Messages => json!({ "id": "m", "type": "message", "role": "assistant", "model": "up",
            "content": [{ "type": "text", "text": "ok" }], "stop_reason": "end_turn", "usage": usage }),
        Api::Chat => json!({ "id": "c", "object": "chat.completion", "model": "up", "usage": usage,
            "service_tier": tier, "choices": [{ "index": 0, "finish_reason": "stop",
                          "message": { "role": "assistant", "content": "ok" } }] }),
        Api::Responses => json!({ "id": "r", "object": "response", "status": "completed",
            "model": "up", "output": [], "usage": usage, "service_tier": tier }),
    };
    if !stream {
        return Json(whole).into_response();
    }
    let event = |v: Value| format!("data: {v}\n\n");
    let times = if case.twice { 2 } else { 1 };
    let sse = match api {
        Api::Messages => {
            let mut opening = usage.clone();
            opening["output_tokens"] = 1.into();
            opening.as_object_mut().unwrap().remove("iterations");
            // The closing event restates the counts, without the lifetimes.
            let mut closing = usage.clone();
            closing.as_object_mut().unwrap().remove("cache_creation");
            let text = json!({ "type": "text_delta", "text": "ok" });
            event(json!({ "type": "message_start", "message": { "id": "m", "usage": opening } }))
                .repeat(times)
                + &event(json!({ "type": "content_block_start", "index": 0,
                                 "content_block": { "type": "text", "text": "" } }))
                + &event(json!({ "type": "content_block_delta", "index": 0, "delta": text }))
                + &event(json!({ "type": "content_block_stop", "index": 0 }))
                + &event(
                    json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
                                 "usage": closing }),
                )
                .repeat(times)
                + &event(json!({ "type": "message_stop" }))
        }
        Api::Chat => {
            assert_eq!(request["stream_options"]["include_usage"], true, "{name}");
            let head = json!({ "id": "c", "model": "up", "service_tier": tier });
            let chunk = |choices: Value| with(head.clone(), json!({ "choices": choices }));
            let text = chunk(json!([{ "index": 0, "delta": { "content": "ok" } }]));
            let stop = chunk(json!([{ "index": 0, "delta": {}, "finish_reason": "stop" }]));
            let counts = with(chunk(json!([])), json!({ "usage": usage }));
            event(text) + &event(stop) + &event(counts).repeat(times) + "data: [DONE]\n\n"
        }
        Api::Responses => event(json!({ "type": "response.completed", "response": whole })),
    };
    ([("content-type", "text/event-stream")], sse).into_response()
}

/// The route and body of a request to `model` for the case `name`.
fn request(dialect: Dialect, model: &str, name: &str, stream: bool) -> (String, Value) {
    let text = format!("CASE={name}");
    let chat = json!([{ "role": "user", "content": text }]);
    match dialect {
        Dialect::OpenAi => (
            "/v1/chat/completions".to_string(),
            json!({ "model": model, "messages": chat, "stream": stream,
                    "stream_options": stream.then(|| json!({ "include_usage": true })) }),
        ),
        Dialect::Anthropic => (
            "/v1/messages".to_string(),
            json!({ "model": model, "messages": chat, "stream": stream, "max_tokens": 9 }),
        ),
        Dialect::Responses => (
            "/v1/responses".to_string(),
            json!({ "model": model, "input": text, "stream": stream }),
        ),
        Dialect::Ollama => (
            "/api/chat".to_string(),
            json!({ "model": model, "messages": chat, "stream": stream }),
        ),
        Dialect::Gemini => {
            let model = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(model);
            let method = if stream {
                "streamGenerateContent"
            } else {
                "generateContent"
            };
            (
                format!("/gemini/{model}/v1beta/models/x:{method}"),
                json!({ "contents": [{ "role": "user", "parts": [{ "text": text }] }] }),
            )
        }
    }
}

/// Serves [`provider`].
async fn serve_provider() -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().fallback(axum::routing::post(provider));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

/// The catalog of the process, held until this drops.
pub(super) struct HeldCatalog {
    _keys: std::sync::MutexGuard<'static, ()>,
}

impl HeldCatalog {
    /// [`catalog`], with every provider at `upstream`.
    pub(super) fn at(upstream: &str) -> Self {
        let mut providers: Vec<_> = catalog().iter().cloned().collect();
        assert_eq!(providers.len(), 8);
        for provider in &mut providers {
            provider.base_url = upstream.to_string();
        }
        Self::of(providers)
    }

    fn of(providers: Vec<crate::providers::Provider>) -> Self {
        let keys = crate::config::PROVIDER_KEYS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::providers::hold_providers_for_tests(providers);
        Self { _keys: keys }
    }
}

/// The sum of a metric over what [`catalog`]'s providers were sent.
fn hosted_total(family: &str, outcome: &str) -> u64 {
    let of_catalog = |line: &&str| {
        let names = catalog();
        let mut names = names.iter().map(|p| p.id.clone());
        line.starts_with(&format!("{family}{{"))
            && line.contains(outcome)
            && names.any(|id| line.contains(&format!("llmman.provider/{id}/")))
    };
    let count = |line: &str| line.rsplit_once(' ').unwrap().1.parse::<u64>().unwrap();
    let rendered = rendered_registry();
    rendered.lines().filter(of_catalog).map(count).sum()
}

/// Every case, on every client route it can take, streamed and not: the
/// ledger has the list price to a billionth of a dollar, the client is
/// told the tokens it is billed, and the metrics add up to them.
#[tokio::test]
async fn every_provider_reply_costs_its_list_price_on_every_route() {
    let _held = HeldCatalog::at(&format!("http://{}/v1", serve_provider().await));

    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join(crate::usage::FILE);
    let mut inner = test_inner(std::env::temp_dir());
    inner.usage_log = Some(log.clone());
    let base = serve_router_with(AppState(Arc::new(inner)), true).await;
    let client = Client::new();

    let mut sent = Vec::new();
    for case in cases() {
        for dialect in [
            Dialect::OpenAi,
            Dialect::Anthropic,
            Dialect::Responses,
            Dialect::Ollama,
            Dialect::Gemini,
        ] {
            // A provider's Responses reply reaches Responses clients alone,
            // and a stream that says things twice is only relayed.
            let native = match case.api {
                Api::Messages => Dialect::Anthropic,
                Api::Chat => Dialect::OpenAi,
                Api::Responses => Dialect::Responses,
            };
            if dialect != native && (case.twice || case.api == Api::Responses) {
                continue;
            }
            for stream in [false, true] {
                let model = format!("llmman.provider/{}", case.model);
                let (path, body) = request(dialect, &model, case.name, stream);
                let label = format!("{} {dialect:?} stream={stream}", case.name);
                let reply = client
                    .post(format!("{base}{path}"))
                    .bearer_auth("sk-caller")
                    .header("user-agent", &label)
                    .json(&body)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(reply.status(), StatusCode::OK, "{label}");
                let kind = reply.headers()["content-type"]
                    .to_str()
                    .unwrap()
                    .to_string();
                let reply = reply.bytes().await.unwrap();
                let mut told = Decoder::new(dialect, Some(&kind), false);
                if dialect == native {
                    // Relayed as its provider sent it.
                    told = told.provider(case.model.split_once('/').unwrap().0);
                }
                let told = told
                    .read_all(&reply)
                    .unwrap_or_else(|| panic!("{label}: no usage"));
                // A client of another API has nowhere to be told of more
                // than one pass.
                if dialect == native || case.usage.get("iterations").is_none() {
                    assert_eq!((told.input, told.output), case.tokens, "{label}");
                }
                sent.push((label, case.want, case.tokens));
            }
        }
    }

    let entries = ledger_of(&log, sent.len()).await;
    assert_eq!(entries.len(), sent.len());

    const REQUESTS: &str = "llmman_inference_requests_total";
    let n = sent.len() as u64;
    // A request is counted just after its ledger entry is written.
    for _ in 0..1000 {
        if hosted_total(REQUESTS, "") >= n {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(hosted_total(REQUESTS, "outcome=\"ok\""), n);
    let sum = |of: fn(&(u64, u64)) -> u64| sent.iter().map(|(_, _, t)| of(t)).sum::<u64>();
    let (input, output) = (sum(|t| t.0), sum(|t| t.1));
    assert_eq!(hosted_total("llmman_prompt_tokens_total", ""), input);
    assert_eq!(hosted_total("llmman_generated_tokens_total", ""), output);
    assert!(!rendered_registry().contains("new/model"), "unlisted");

    for (label, want, tokens) in sent {
        let of_label = |e: &&Entry| e.client.as_deref() == Some(&label);
        let entry = entries.iter().find(of_label).unwrap();
        assert_eq!((entry.tokens.input, entry.tokens.output), tokens, "{label}");
        // DeepSeek's price is the one at the hour this runs.
        let peak = label.starts_with("D01") && usage::is_peak(&entry.time);
        let want = want.map(|want| if peak { want * 2.0 } else { want });
        match (entry.cost, want) {
            (Some(cost), Some(want)) => {
                assert!((cost - want).abs() < 1e-9, "{label}: ${cost}, not ${want}");
            }
            (cost, want) => assert_eq!(cost, want, "{label}"),
        }
        // A rate is there exactly when it explains the cost.
        if let (Some(rate), Some(cost)) = (entry.rate, entry.cost) {
            assert!((rate.cost(&entry.tokens) - cost).abs() < 1e-12, "{label}");
        }
    }
}

/// A provider with an id of its own at the host of Google or xAI counts
/// thinking as they do, for the client, the ledger, the metrics and the cap.
/// Its id and its price stay its own, and what it says it charged is not read.
#[tokio::test]
async fn the_host_of_a_provider_says_how_it_counts_thinking() {
    const MODEL: &str = "llmman.provider/byhand/thinker";
    const DIALECTS: [Dialect; 5] = [
        Dialect::OpenAi,
        Dialect::Anthropic,
        Dialect::Responses,
        Dialect::Ollama,
        Dialect::Gemini,
    ];
    let upstream = serve_provider().await;
    let builtin = |id: &str| {
        let url = crate::providers::builtin_endpoint(id).unwrap().base_url;
        let url = url::Url::parse(url).unwrap();
        url.host_str().unwrap().to_string()
    };
    for (host, output) in [
        (builtin("google"), 22),
        (builtin("xai"), 22),
        ("byhand.example".to_string(), 4),
    ] {
        // $1,000 a million tokens.
        let mut thinker = crate::providers::Model::new("thinker");
        thinker.cost = Some(crate::providers::Cost::flat(1000.0, 1000.0));
        let url = format!("http://{host}:{}/v1", upstream.port());
        let mut byhand = crate::providers::Provider::new("byhand", &url, Wire::OpenAi);
        byhand.models = vec![thinker];
        let _held = HeldCatalog::of(vec![byhand]);

        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        let mut inner = test_inner(dir.path().to_path_buf());
        inner.usage_log = Some(log.clone());
        inner.client = Client::builder()
            .no_proxy()
            .resolve(&host, upstream)
            .build()
            .unwrap();
        let today = || chrono::NaiveDate::from_ymd_opt(2026, 3, 10).unwrap();
        let spend = Spend::load_with(u64::MAX, &log, today).unwrap();
        inner.hybrid.spend = Some(spend.clone());
        let base = serve_router_with(AppState(Arc::new(inner)), true).await;

        let generated = || value(MODEL, "hosted", "generated_tokens_total", "");
        let requests = value(MODEL, "hosted", "inference_requests_total", "ok");
        let before = generated();
        let mut sent = 0;
        for dialect in DIALECTS {
            for stream in [false, true] {
                let label = format!("{host} {dialect:?} stream={stream}");
                let pair = "llmman.hybrid/gemma4,byhand/thinker";
                let (path, body) = request(dialect, pair, "G08-charge", stream);
                let reply = Client::new()
                    .post(format!("{base}{path}"))
                    .bearer_auth("sk-caller")
                    .header("x-llmman-route", "cloud")
                    .json(&body)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(reply.status(), StatusCode::OK, "{label}");
                let kind = reply.headers()["content-type"]
                    .to_str()
                    .unwrap()
                    .to_string();
                let reply = reply.bytes().await.unwrap();
                let told = Decoder::new(dialect, Some(&kind), false).read_all(&reply);
                // A chat client gets the reply as its provider sent it.
                let want = if dialect == Dialect::OpenAi {
                    4
                } else {
                    output
                };
                assert_eq!(told.unwrap().output, want, "{label}");

                sent += 1;
                let entries = ledger_of(&log, sent).await;
                assert_eq!(entries.len(), sent, "{label}");
                let entry = entries.last().unwrap();
                let tokens = (entry.tokens.input, entry.tokens.output);
                assert_eq!(tokens, (11, output), "{label}");
                assert_eq!(entry.provider.as_deref(), Some("byhand"), "{label}");
                let cost = (11 + output) as f64 / 1000.0;
                assert!((entry.cost.unwrap() - cost).abs() < 1e-9, "{label}");

                finished(MODEL, "hosted", "ok", requests + sent as f64).await;
                assert_eq!(
                    generated() - before,
                    (sent as u64 * output) as f64,
                    "{label}"
                );
                // In billionths of a dollar.
                let spent = sent as u64 * (11 + output) * 1_000_000;
                assert_eq!(spend.total(), spent, "{label}");
            }
        }
    }
}
