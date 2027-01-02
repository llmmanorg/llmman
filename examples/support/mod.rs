//! What the two examples share: the config, the choice of upstream, and the
//! forwarding of one request (translate, send, stream back, count tokens).
//! `tests/gateway_examples.rs` includes the examples with `#[path]`.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{post, MethodRouter};
use axum::{Json, Router};
use bytes::Bytes;
use futures::{Stream, StreamExt};
use llmman::authscheme::Auth;
use llmman::credentials::Resolved;
use llmman::providers::{Catalog, ConfiguredProvider, Cost, Model, ModelFacts, Wire};
use llmman::reasoning::Facts;
use llmman::usage::{Decoder, Dialect, Rate, Tokens};
use llmman::wire::{self, Target, Transcoder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct File {
    #[serde(default)]
    providers: BTreeMap<String, ProviderEntry>,
    #[serde(default)]
    models: BTreeMap<String, Alias>,
}

#[derive(Deserialize)]
struct ProviderEntry {
    base_url: String,
    wire: Option<Wire>,
    api_key_env: Option<String>,
    /// What is known about this provider's models: price per million tokens,
    /// reply ceiling, reasoning levels.
    #[serde(default)]
    models: BTreeMap<String, Price>,
}

#[derive(Deserialize)]
struct Price {
    input: Option<f64>,
    output: Option<f64>,
    cache_read: Option<f64>,
    max_output: Option<u32>,
    thinking: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Alias {
    target: Option<String>,
    #[serde(default)]
    targets: Vec<Weighted>,
}

#[derive(Deserialize)]
struct Weighted {
    model: String,
    #[serde(default = "one")]
    weight: u32,
}

fn one() -> u32 {
    1
}

/// One `provider/model` an alias can go to; `weight` is how often it is the
/// first one tried.
#[derive(Clone, Debug)]
pub struct Choice {
    pub provider: String,
    pub model: String,
    pub weight: u32,
}

pub struct Config {
    pub catalog: Catalog,
    pub aliases: BTreeMap<String, Vec<Choice>>,
}

impl Config {
    /// Reads the TOML config; the providers go through the light catalog API.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let file: File = toml::from_str(text)?;
        let configured: Vec<ConfiguredProvider> = file
            .providers
            .iter()
            .map(|(id, p)| ConfiguredProvider {
                id: id.clone(),
                name: id.clone(),
                base_url: p.base_url.trim_end_matches('/').to_string(),
                wire: p.wire.unwrap_or(Wire::OpenAi),
                key_env: p.api_key_env.clone(),
            })
            .collect();
        let mut catalog = Catalog::from_configured_using(&configured, &|_| Auth::default());
        for (id, provider) in &file.providers {
            for (model, price) in &provider.models {
                let cost = price.input.zip(price.output).map(|(input, output)| {
                    let mut cost = Cost::flat(input, output);
                    cost.cache_read = price.cache_read;
                    cost
                });
                let facts = ModelFacts {
                    cost,
                    max_output: price.max_output,
                    thinking: price.thinking.clone(),
                    ..ModelFacts::default()
                };
                catalog = catalog.with_model_facts(id, model, facts)?;
            }
        }
        let choice = |spec: &str, weight: u32| -> anyhow::Result<Choice> {
            let (provider, model) = spec
                .split_once('/')
                .ok_or_else(|| anyhow::anyhow!("{spec:?} is not provider/model"))?;
            anyhow::ensure!(catalog.get(provider).is_some(), "no provider {provider:?}");
            Ok(Choice {
                provider: provider.into(),
                model: model.into(),
                weight,
            })
        };
        let mut aliases = BTreeMap::new();
        for (name, alias) in &file.models {
            let mut choices = Vec::new();
            if let Some(target) = &alias.target {
                choices.push(choice(target, 1)?);
            }
            for t in &alias.targets {
                choices.push(choice(&t.model, t.weight.max(1))?);
            }
            anyhow::ensure!(!choices.is_empty(), "model {name:?} has no target");
            aliases.insert(name.clone(), choices);
        }
        Ok(Self { catalog, aliases })
    }

    /// The upstreams to try for the client's model name, in order: the alias's
    /// list with `turn` choosing the first by weight and the rest following
    /// by descending weight, or a literal `provider/model`.
    pub fn candidates(&self, name: &str, turn: u64) -> Option<Vec<Choice>> {
        let name = name.strip_suffix(":latest").unwrap_or(name);
        let Some(choices) = self.aliases.get(name) else {
            let (provider, model) = name.split_once('/')?;
            self.catalog.get(provider)?;
            return Some(vec![Choice {
                provider: provider.into(),
                model: model.into(),
                weight: 1,
            }]);
        };
        let total: u64 = choices.iter().map(|c| u64::from(c.weight)).sum();
        let mut slot = turn % total;
        let first = choices
            .iter()
            .position(|c| match slot.checked_sub(u64::from(c.weight)) {
                Some(rest) => {
                    slot = rest;
                    false
                }
                None => true,
            })
            .unwrap_or(0);
        let mut rest: Vec<_> = choices
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != first)
            .map(|(_, c)| c.clone())
            .collect();
        rest.sort_by_key(|c| std::cmp::Reverse(c.weight));
        Some(
            std::iter::once(choices[first].clone())
                .chain(rest)
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------
// The gateway state and its usage totals
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Serialize)]
pub struct Line {
    pub requests: u64,
    pub tokens: Tokens,
    pub cost_usd: f64,
    /// Requests that reported tokens but had no price.
    pub unpriced: u64,
}

#[derive(Default, Serialize)]
pub struct Totals {
    pub total: Line,
    pub by_model: BTreeMap<String, Line>,
}

impl Totals {
    fn record(&mut self, model: &str, tokens: Option<Tokens>, cost: Option<f64>) {
        for line in [
            &mut self.total,
            self.by_model.entry(model.to_string()).or_default(),
        ] {
            line.requests += 1;
            if let Some(tokens) = &tokens {
                line.tokens.add(tokens);
            }
            match (tokens, cost) {
                (_, Some(cost)) => line.cost_usd += cost,
                (Some(_), None) => line.unpriced += 1,
                _ => {}
            }
        }
    }
}

type EnvLookup = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// How long an upstream may stay silent before it is given up on.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

pub struct Gateway {
    pub config: Config,
    client: reqwest::Client,
    env: EnvLookup,
    /// One counter per alias, so another model's traffic does not move an
    /// alias's rotation.
    turns: BTreeMap<String, AtomicU64>,
    pub totals: Mutex<Totals>,
}

impl Gateway {
    /// `env` looks up the API-key variables the config names.
    pub fn new(
        config: Config,
        env: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::with_read_timeout(config, env, READ_TIMEOUT)
    }

    /// [`Gateway::new`] with the longest an upstream may go without sending a
    /// byte: a connection that stalls fails, so the next upstream is tried,
    /// while a stream that keeps sending runs as long as it likes.
    pub fn with_read_timeout(
        config: Config,
        env: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
        read_timeout: std::time::Duration,
    ) -> Arc<Self> {
        let turns = (config.aliases.keys())
            .map(|name| (name.clone(), AtomicU64::new(0)))
            .collect();
        Arc::new(Self {
            config,
            client: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .read_timeout(read_timeout)
                // A provider's answer is never followed elsewhere: the key goes
                // in a header that a redirect would carry to another host.
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("a plain reqwest client"),
            env: Box::new(env),
            turns,
            totals: Mutex::new(Totals::default()),
        })
    }

    /// The turn of the alias `name` that this request is, counting from 0;
    /// 0 for a name that is no alias.
    fn next_turn(&self, name: &str) -> u64 {
        let name = name.strip_suffix(":latest").unwrap_or(name);
        self.turns
            .get(name)
            .map_or(0, |turn| turn.fetch_add(1, Ordering::Relaxed))
    }

    pub fn usage_json(&self) -> Value {
        serde_json::to_value(&*self.totals.lock().unwrap()).unwrap_or(Value::Null)
    }
}

// ---------------------------------------------------------------------------
// Forwarding
// ---------------------------------------------------------------------------

pub fn error(status: u16, message: impl std::fmt::Display) -> Response {
    let body = json!({ "error": { "message": message.to_string(), "type": "gateway_error" } });
    reply(
        StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
        "application/json",
        Body::from(body.to_string()),
    )
}

/// The handler of a POST route that forwards its body as a `dialect` request.
pub fn forwards(route: &'static str, dialect: Dialect) -> MethodRouter<Arc<Gateway>> {
    post(
        move |State(gateway): State<Arc<Gateway>>, Json(body): Json<Value>| async move {
            forward(&gateway, route, dialect, body).await
        },
    )
}

/// The answer to a route nothing serves.
pub async fn not_found() -> Response {
    error(404, "no such route")
}

fn reply(status: StatusCode, content_type: &str, body: Body) -> Response {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    if let Ok(value) = HeaderValue::from_str(content_type) {
        response.headers_mut().insert(header::CONTENT_TYPE, value);
    }
    response
}

/// The client's own thinking request, read in the spelling of its dialect.
enum Attempt {
    Done(Response),
    /// The upstream is down or busy: try the next one.
    Retry(Response),
}

/// Sends `body`, a `dialect` request on `route`, to the upstream its `model`
/// names, falling back through the alias's list while an upstream is down.
pub async fn forward(
    state: &Arc<Gateway>,
    route: &'static str,
    dialect: Dialect,
    body: Value,
) -> Response {
    let Some(name) = body.get("model").and_then(Value::as_str).map(String::from) else {
        return error(400, "the request has no model");
    };
    let turn = state.next_turn(&name);
    let Some(choices) = state.config.candidates(&name, turn) else {
        return error(404, format!("model {name:?} is not configured"));
    };
    let mut last = None;
    for choice in &choices {
        match attempt(state, route, dialect, &body, &name, choice).await {
            Attempt::Done(response) => return response,
            Attempt::Retry(response) => last = Some(response),
        }
    }
    last.unwrap_or_else(|| error(502, "no upstream"))
}

async fn attempt(
    state: &Arc<Gateway>,
    route: &'static str,
    dialect: Dialect,
    body: &Value,
    client_model: &str,
    choice: &Choice,
) -> Attempt {
    let Some(provider) = state.config.catalog.get(&choice.provider) else {
        return Attempt::Done(error(404, "unknown provider"));
    };
    let model = (state.config.catalog.model(&choice.provider, &choice.model))
        .cloned()
        .unwrap_or_else(|| Model::new(&choice.model));
    let wire_model = provider.wire_model(&choice.model);
    // The facts steer how the client's thinking request is mapped.
    let mut target = Target::new(&wire_model)
        .provider(&provider.id)
        .client_model(client_model)
        .facts(Facts::from_model(&provider.id, &model));
    if let Some(max) = model.max_output {
        target = target.max_output(max);
    }
    let mut t = match wire::translate_request(dialect, provider.wire, body, &target) {
        Ok(t) => t,
        Err(e) => return Attempt::Done(error(400, e)),
    };

    // A chat client that did not ask for usage still gets billed: ask for it
    // and have the decoder drop the chunk it did not ask for.
    let mut strip = false;
    if dialect == Dialect::OpenAi
        && provider.wire == Wire::OpenAi
        && t.streaming
        && body.pointer("/stream_options/include_usage") != Some(&Value::Bool(true))
    {
        t.body["stream_options"] = json!({ "include_usage": true });
        strip = true;
    }

    let mut request = state.client.post(provider.url(t.route)).json(&t.body);
    for (name, value) in &t.headers {
        request = request.header(*name, *value);
    }
    let key = provider
        .key_env
        .as_deref()
        .and_then(|var| (state.env)(var))
        .map(|key| Resolved::from_key(key, "env"));
    request = provider.auth.apply(provider.wire, request, key.as_ref());
    let upstream = match request.send().await {
        Ok(response) => response,
        Err(e) => {
            eprintln!("[example] {} unreachable: {}", provider.id, e.without_url());
            return Attempt::Retry(error(502, format!("{} is unreachable", provider.id)));
        }
    };

    let status = upstream.status();
    let content_type = (upstream.headers().get(header::CONTENT_TYPE))
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    if status.is_redirection() {
        eprintln!(
            "[example] {}/{} -> {status}, not followed",
            provider.id, choice.model
        );
        return Attempt::Done(error(
            502,
            format!("{} answered with a redirect", provider.id),
        ));
    }
    if !status.is_success() {
        let code = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let bytes = upstream.bytes().await.unwrap_or_default();
        eprintln!("[example] {}/{} -> {status}", provider.id, choice.model);
        let response = reply(
            code,
            content_type.as_deref().unwrap_or("application/json"),
            Body::from(bytes),
        );
        return if status.as_u16() == 429 || status.is_server_error() {
            Attempt::Retry(response)
        } else {
            Attempt::Done(response)
        };
    }

    let upstream_dialect = match provider.wire {
        Wire::OpenAi => Dialect::OpenAi,
        Wire::Anthropic => Dialect::Anthropic,
    };
    let transcoder = Transcoder::new(dialect, provider.wire, &t.reply, t.streaming);
    let out_type = transcoder.content_type();
    let relay = Relay {
        upstream: Box::pin(upstream.bytes_stream()),
        decoder: Decoder::new(upstream_dialect, content_type.as_deref(), strip)
            .metered()
            .provider(&provider.id),
        transcoder,
        cost: model.cost.clone(),
        label: format!("{}/{}", provider.id, choice.model),
        route,
        state: state.clone(),
        ended: false,
    };
    let response = if t.streaming {
        reply(StatusCode::OK, out_type, Body::from_stream(relay.stream()))
    } else {
        // One JSON object: read the whole reply first, so a reply that was
        // cut off is a 502 rather than a truncated 200.
        let (failed, bytes) = relay.collect().await;
        let code = if failed {
            StatusCode::BAD_GATEWAY
        } else {
            StatusCode::OK
        };
        reply(code, out_type, Body::from(bytes))
    };
    Attempt::Done(response)
}

type Upstream = Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>;

/// An upstream reply on its way to the client: read for usage, translated to
/// the client's dialect, and counted when it ends.
struct Relay {
    upstream: Upstream,
    decoder: Decoder,
    transcoder: Transcoder,
    cost: Option<Cost>,
    label: String,
    route: &'static str,
    state: Arc<Gateway>,
    ended: bool,
}

impl Relay {
    async fn next(&mut self) -> Option<Bytes> {
        if self.ended {
            return None;
        }
        match self.upstream.next().await {
            Some(Ok(chunk)) => {
                let chunk = self.decoder.feed(chunk);
                Some(self.transcoder.feed(&chunk))
            }
            // An upstream that breaks off mid-reply is a reply that never
            // finished: the transcoder ends it without its closing event.
            Some(Err(_)) | None => {
                self.ended = true;
                let rest = self.decoder.finish();
                let mut out = self.transcoder.feed(&rest).to_vec();
                out.extend_from_slice(&self.transcoder.finish());
                self.record();
                Some(Bytes::from(out))
            }
        }
    }

    fn stream(self) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
        futures::stream::unfold(self, |mut relay| async move {
            let chunk = relay.next().await?;
            Some((Ok(chunk), relay))
        })
    }

    async fn collect(mut self) -> (bool, Vec<u8>) {
        let mut out = Vec::new();
        while let Some(chunk) = self.next().await {
            out.extend_from_slice(&chunk);
        }
        (self.transcoder.failed(), out)
    }

    fn record(&self) {
        // Only counts the upstream stood behind: a stream cut off before its
        // last report is "no usage reported", not a partial bill.
        let tokens = self
            .decoder
            .evidence()
            .filter(|evidence| evidence.complete)
            .map(|evidence| evidence.tokens);
        let cost = tokens.zip(self.cost.as_ref()).map(|(tokens, price)| {
            // The tier is picked by the prompt's size.
            Rate::of(price, tokens.input).cost(&tokens)
        });
        match (&tokens, cost) {
            (Some(t), Some(c)) => eprintln!(
                "[example] {} {} input={} output={} cost=${c:.6}",
                self.route, self.label, t.input, t.output
            ),
            (Some(t), None) => eprintln!(
                "[example] {} {} input={} output={} cost=unpriced",
                self.route, self.label, t.input, t.output
            ),
            (None, _) => eprintln!("[example] {} {} no usage reported", self.route, self.label),
        }
        self.state
            .totals
            .lock()
            .unwrap()
            .record(&self.label, tokens, cost);
    }
}

/// `--config` and `--listen` of an example's command line. `--help` prints
/// the usage and returns `None`; a bad command line exits with status 2.
pub fn args(name: &str, about: &str) -> Option<(String, String)> {
    let help = format!(
        "{name}: {about}\n\nusage: {name} --config <file.toml> [--listen <addr>]\n\n\
         The config names `[providers.<id>]` (base_url, wire = \"openai\" or \
         \"anthropic\", api_key_env, and optional `[providers.<id>.models.<model>]` \
         price and thinking facts) and `[models.<alias>]` (target = \"provider/model\", \
         or targets = [{{ model = ..., weight = ... }}])."
    );
    let fail = |message: &str| -> ! {
        eprintln!("{message}\n\n{help}");
        std::process::exit(2)
    };
    let mut config = None;
    let mut listen = "127.0.0.1:4000".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{help}");
                return None;
            }
            "--config" => config = args.next(),
            "--listen" => {
                listen = args
                    .next()
                    .unwrap_or_else(|| fail("--listen needs an address"))
            }
            other => fail(&format!("unknown argument {other:?}")),
        }
    }
    Some((
        config.unwrap_or_else(|| fail("--config is required")),
        listen,
    ))
}

/// An example's `main`: reads the command line and the config, and serves
/// `router` over the gateway they make.
pub async fn serve(
    name: &str,
    about: &str,
    router: fn(Arc<Gateway>) -> Router,
) -> anyhow::Result<()> {
    let Some((config, listen)) = args(name, about) else {
        return Ok(());
    };
    let config = Config::parse(&std::fs::read_to_string(&config)?)?;
    let gateway = Gateway::new(config, |var| std::env::var(var).ok());
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    eprintln!(
        "[example] {name} listening on http://{}",
        listener.local_addr()?
    );
    axum::serve(listener, router(gateway)).await?;
    Ok(())
}
