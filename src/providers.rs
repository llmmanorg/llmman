//! The models.dev provider catalog, fetched at runtime rather than baked
//! into this binary, so a provider models.dev gains tomorrow works
//! without an llmman release.
//!
//! opencode resolves the same catalog the same way, through its own
//! mirror of it (`packages/core/src/models-dev.ts` GETs
//! `models.opencode.ai/api.json`, byte-identical to `models.dev`'s own
//! today). llmman reads the upstream directly: a mirror is one more
//! thing that can disagree, and llmman has no say in what opencode's
//! serves.
//!
//! Only a *subset* is exposed as [`Provider`]s, because `llmman serve`
//! reaches an upstream exactly two ways, one per [`Wire`]: an HTTPS POST
//! of an OpenAI Chat Completions body, or an HTTPS POST of an Anthropic
//! Messages body (see `Target::Remote` in `cmd::serve`), each carrying one
//! credential the provider's [`crate::authscheme::Auth`] says how to attach
//! — `Authorization: Bearer` and `x-api-key` by default, a named header or
//! query parameter where the provider wants one. An entry is offered only
//! if llmman can be *sure* it speaks one of those:
//!
//! * its `npm` driver is one of [`OPENAI_COMPATIBLE_NPM`], or it is a
//!   [`BUILTIN_ENDPOINTS`] entry vetted by hand (the one way onto the
//!   Anthropic wire, since `@ai-sdk/anthropic` names a body format, not
//!   an auth scheme), as opposed to `@ai-sdk/amazon-bedrock` (SigV4
//!   signing), `@ai-sdk/google-vertex` (GCP credentials), and the rest;
//! * it has one concrete `https` base URL. models.dev leaves `api` unset
//!   where the SDK hardcodes the endpoint — recovered from
//!   [`BUILTIN_ENDPOINTS`] — and templated (`${VAR}`) where it is
//!   per-account (Cloudflare, Snowflake, Databricks, Azure's resource):
//!   those are offered when every variable has a value, from the
//!   environment or `[providers.<id>] vars` in `llmman.conf`, and the
//!   value fits where it lands ([`crate::authscheme::expand`]); an unset
//!   one leaves the provider absent, as before;
//! * exactly one of its `env` entries that is not a variable of the URL is
//!   an API key. `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_KEY` is "one
//!   API key" and a locator; `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`
//!   (request signing) is not.
//!
//! Offered on top of those, when the daemon reads the catalog with logins on
//! ([`Sources::logins`]): Amazon Bedrock (OpenAI-compatible route, SigV4 or a
//! Bedrock API key) and Google Vertex AI (OpenAI-compatible endpoint, ADC),
//! built from their models.dev entries by [`cloud_providers`]; their
//! credentials, and Azure's Entra ID, Databricks', watsonx's and SAP AI
//! Core's, are the chains of `crate::chains`.
//!
//! Still absent: every `npm` driver that is neither OpenAI-compatible nor
//! vetted by hand, GitLab's and watsonx's and SAP AI Core's own APIs (their
//! credentials work for an endpoint defined in `llmman.conf`), Bedrock's
//! Converse-only models, Vertex's Claude and Mistral. Everything filtered
//! out is deliberately *absent* rather than half-supported: a provider
//! llmman offers is one it can actually reach.
//!
//! `github-copilot`, the two subscription providers (`openai-chatgpt`,
//! `xai-supergrok`) and `docker` need a login rather than a variable, and are
//! offered where `llmman serve` can use one ([`Sources::logins`]); see
//! `crate::logins`.
//!
//! The one way past the filter is `llmman.conf`: a `[providers.<id>]`
//! with a `base_url` defines a provider by hand and is merged into the
//! catalog in `catalog`. The rules above vet a list fetched from the
//! network; a URL the user wrote needs none, so a defined provider may be
//! plain `http` and may take no key ([`Provider::key_optional`]).

//!
//! # Building a catalog in code
//!
//! No network and no file: the caller supplies the models.dev JSON
//! ([`Catalog::from_json_with`], with [`Sources`] for the variables of a
//! templated base URL), then layers its own providers
//! ([`Catalog::with_provider`], [`Catalog::with_configured_using`]) and
//! per-model facts ([`Catalog::with_model_facts`], field by field) on top.
//! Each layer wins over the one before.
//!
//! ```
//! use llmman::providers::{Catalog, Cost, ModelFacts, Provider, Sources, Wire};
//!
//! let json = br#"{
//!     "groq": {
//!         "name": "Groq",
//!         "api": "https://api.groq.com/openai/v1",
//!         "npm": "@ai-sdk/openai-compatible",
//!         "env": ["GROQ_API_KEY"],
//!         "models": { "llama": { "limit": { "context": 131072, "output": 8192 } } }
//!     }
//! }"#;
//! let sources = Sources::with_vars(&|_, _| None, false);
//! let catalog = Catalog::from_json_with(json, &sources).unwrap();
//!
//! let catalog = catalog
//!     .with_provider(Provider::new("acme", "https://llm.acme.test/v1/", Wire::OpenAi))
//!     .with_model_facts(
//!         "acme",
//!         "acme-large",
//!         ModelFacts {
//!             cost: Some(Cost::flat(1.0, 4.0)),
//!             max_context: Some(200_000),
//!             thinking: Some(vec!["none".into(), "low".into(), "high".into()]),
//!             ..ModelFacts::default()
//!         },
//!     )
//!     .unwrap()
//!     .with_model_facts(
//!         "groq",
//!         "llama",
//!         ModelFacts {
//!             max_output: Some(4096),
//!             ..ModelFacts::default()
//!         },
//!     )
//!     .unwrap();
//!
//! assert_eq!(catalog.get("acme").unwrap().base_url, "https://llm.acme.test/v1");
//! let large = catalog.model("acme", "acme-large").unwrap();
//! assert_eq!(large.max_context, Some(200_000));
//! // A field the overlay leaves unset keeps the catalog's.
//! let llama = catalog.model("groq", "llama").unwrap();
//! assert_eq!((llama.max_output, llama.max_context), (Some(4096), Some(131072)));
//! assert!(catalog.model("acme", "missing").is_none());
//! ```

use std::collections::BTreeMap;

use anyhow::Context;
use serde::Deserialize;

pub mod listing;

#[cfg(feature = "daemon")]
mod runtime;
#[cfg(feature = "daemon")]
pub use runtime::*;

/// The AI SDK driver packages that speak the OpenAI wire format, which
/// [`Wire::OpenAi`] drives. See this module's own doc comment.
const OPENAI_COMPATIBLE_NPM: &[&str] = &[
    "@ai-sdk/openai-compatible",
    "@ai-sdk/openai",
    "@openrouter/ai-sdk-provider",
];

/// The wire format `llmman serve` speaks to a provider: the route, the
/// credential header, and whether a request is translated on the way.
///
/// `Deserialize` for the `wire = "openai"` field of a provider defined in
/// `llmman.conf` (see `crate::config`), spelled as [`Wire::as_str`]
/// reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wire {
    /// OpenAI Chat Completions, `Authorization: Bearer <key>`.
    OpenAi,
    /// Anthropic Messages, `x-api-key: <key>` + `anthropic-version`.
    Anthropic,
}

impl Wire {
    /// The lowercase name the daemon's own API reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Wire::OpenAi => "openai",
            Wire::Anthropic => "anthropic",
        }
    }
}

/// A provider whose endpoint models.dev leaves unset because its AI SDK
/// package hardcodes it, plus the one `env` entry that is its API key.
struct Builtin {
    /// models.dev provider id.
    id: &'static str,
    /// Base URL that the wire's route (`/chat/completions`, `/messages`)
    /// is appended to.
    base_url: &'static str,
    /// The API-key variable, picked out of the provider's `env` list.
    key_env: &'static str,
    /// What is spoken at `base_url`.
    wire: Wire,
}

/// Endpoints for providers models.dev has no `api` for, restricted to
/// ones with a published, stable endpoint that was checked by hand to
/// answer its wire's route at the URL below.
///
/// Not a second registry: an entry here must still be present in the
/// fetched catalog to be offered, and supplies only the one field
/// models.dev omits. The rest (`amazon-bedrock`, `google-vertex`,
/// `watsonx`, ...) are left out because their auth is not an API key, or
/// their wire format is neither of [`Wire`]'s. `v0` is left out for a third reason: nothing
/// answers at its documented `https://api.v0.dev/v1`, so llmman has no
/// endpoint it can vouch for.
const BUILTIN_ENDPOINTS: &[Builtin] = &[
    Builtin {
        id: "openai",
        base_url: "https://api.openai.com/v1",
        key_env: "OPENAI_API_KEY",
        wire: Wire::OpenAi,
    },
    // Its own Messages API, never the OpenAI-compatibility shim, which
    // has no thinking, cache control or beta headers.
    Builtin {
        id: "anthropic",
        base_url: "https://api.anthropic.com/v1",
        key_env: "ANTHROPIC_API_KEY",
        wire: Wire::Anthropic,
    },
    // Gemini's OpenAI-compatibility endpoint, not the native
    // generateContent one. GEMINI_API_KEY of the three variables
    // models.dev lists, matching what the Gemini docs use.
    Builtin {
        id: "google",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        key_env: "GEMINI_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "groq",
        base_url: "https://api.groq.com/openai/v1",
        key_env: "GROQ_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "mistral",
        base_url: "https://api.mistral.ai/v1",
        key_env: "MISTRAL_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "xai",
        base_url: "https://api.x.ai/v1",
        key_env: "XAI_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "cerebras",
        base_url: "https://api.cerebras.ai/v1",
        key_env: "CEREBRAS_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "togetherai",
        base_url: "https://api.together.xyz/v1",
        key_env: "TOGETHER_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "deepinfra",
        base_url: "https://api.deepinfra.com/v1/openai",
        key_env: "DEEPINFRA_API_KEY",
        wire: Wire::OpenAi,
    },
    // No `/v1`: Perplexity serves /chat/completions off the bare host.
    Builtin {
        id: "perplexity",
        base_url: "https://api.perplexity.ai",
        key_env: "PERPLEXITY_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "cohere",
        base_url: "https://api.cohere.ai/compatibility/v1",
        key_env: "COHERE_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "venice",
        base_url: "https://api.venice.ai/api/v1",
        key_env: "VENICE_API_KEY",
        wire: Wire::OpenAi,
    },
    Builtin {
        id: "vercel",
        base_url: "https://ai-gateway.vercel.sh/v1",
        key_env: "AI_GATEWAY_API_KEY",
        wire: Wire::OpenAi,
    },
    // Per-resource, so a template: filled in from AZURE_RESOURCE_NAME (the
    // catalog's own `env` entry for it) or `[providers.azure] vars`.
    // opencode `packages/ai/src/providers/azure.ts:50,122-131`: the
    // resource's `/openai/v1` route.
    Builtin {
        id: "azure",
        base_url: "https://${AZURE_RESOURCE_NAME}.openai.azure.com/openai/v1",
        key_env: "AZURE_API_KEY",
        wire: Wire::OpenAi,
    },
];

/// A provider's built-in endpoint: where it is and what it speaks, for a
/// caller that names the provider but not the endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinEndpoint {
    /// The catalog's provider id.
    pub id: &'static str,
    /// The base URL a wire's route is appended to. A `${VAR}` in it is a
    /// per-account value ([`crate::authscheme::expand`]).
    pub base_url: &'static str,
    /// The conventional environment variable holding its API key.
    pub key_env: &'static str,
    /// What is spoken there.
    pub wire: Wire,
}

/// The built-in endpoint of provider `id` (`openai`, `anthropic`, `google`,
/// `groq`, ...); `None` for one whose endpoint the catalog document itself
/// carries.
pub fn builtin_endpoint(id: &str) -> Option<BuiltinEndpoint> {
    BUILTIN_ENDPOINTS
        .iter()
        .find(|builtin| builtin.id == id)
        .map(|builtin| BuiltinEndpoint {
            id: builtin.id,
            base_url: builtin.base_url,
            key_env: builtin.key_env,
            wire: builtin.wire,
        })
}

/// Whose way of counting thinking a reply of provider `id` at `base_url`
/// follows: that of the built-in provider at the same host, if it leaves
/// thinking out of its output count, else that of `id`.
#[cfg(feature = "daemon")]
pub(crate) fn counts_as<'a>(id: &'a str, base_url: &str) -> &'a str {
    builtin_at(base_url)
        .filter(|at| crate::wire::openai::leaves_thinking_out(at))
        .unwrap_or(id)
}

/// The id of the provider whose built-in endpoint has the host of `url`.
#[cfg(feature = "daemon")]
fn builtin_at(url: &str) -> Option<&'static str> {
    let host = |url: &str| Some(url::Url::parse(url).ok()?.host_str()?.to_string());
    let wanted = host(url)?;
    BUILTIN_ENDPOINTS
        .iter()
        .find(|builtin| host(builtin.base_url).as_ref() == Some(&wanted))
        .map(|builtin| builtin.id)
}

// ---------------------------------------------------------------------------
// Remote model references
// ---------------------------------------------------------------------------

/// Namespace every provider-routed model reference is carried under.
///
/// Such a request reaches `llmman serve` through the very same `"model"`
/// field a local one does — the only field the Ollama, OpenAI, and
/// Anthropic surfaces have in common, and one the launched integrations
/// pass through opaquely.
///
/// The bare `<provider>/<model>` spelling opencode uses would be
/// ambiguous here in a way it never is there: llmman also resolves
/// two-segment names as HuggingFace repositories (see
/// `shortnames::resolve`), so routing on a bare prefix would silently
/// capture `google/gemma-3`, `openai/gpt-oss-120b` and every other real
/// `hf.co/<org>/<repo>` whose org shares a name with a provider. This
/// prefix cannot collide with one: `shortnames` only treats a first
/// segment as a registry host when it contains a dot.
pub const REMOTE_PREFIX: &str = "llmman.provider/";

/// The stand-in `cmd::launch` gives integrations pointed at a
/// locally-served model, where an API key is meaningless but omitting it
/// makes several of them refuse to start. It is not a credential, so
/// `cmd::serve` must never forward it to a real provider.
pub const PLACEHOLDER_API_KEY: &str = "llmman";

/// The other stand-ins clients send for "no key": hermes substitutes
/// `no-key-required` for a placeholder of ours, and an Ollama client says
/// `ollama-local`. Like [`PLACEHOLDER_API_KEY`] they are no credential, and
/// forwarding one to a provider is a certain 401 and a key-shaped string
/// sent where it means nothing.
pub fn is_placeholder_key(key: &str) -> bool {
    matches!(
        key,
        PLACEHOLDER_API_KEY | "no-key-required" | "ollama-local"
    )
}

/// What every session token starts with, so a request's key is told from a
/// session without a lookup and a token is never taken for a provider's key.
pub const SESSION_TOKEN_PREFIX: &str = "llmman-session-";

/// Whether `value` is a launch session's token rather than a provider's key.
pub fn is_session_token(value: &str) -> bool {
    value.starts_with(SESSION_TOKEN_PREFIX)
}

/// Encodes `provider` + `model` into the single reference that travels in
/// a request's `"model"` field. Inverse of [`split_remote_ref`].
pub fn format_remote_ref(provider: &str, model: &str) -> String {
    format!("{REMOTE_PREFIX}{provider}/{model}")
}

/// Splits a [`REMOTE_PREFIX`]-namespaced reference back into its provider
/// id and upstream model id, or `None` for any ordinary local reference.
///
/// Purely syntactic — it does not consult the catalog, so callers still
/// have to look the provider id up (and report an unknown one) themselves.
/// The model id keeps any further slashes: `openrouter`'s ids are
/// themselves `<vendor>/<model>`.
pub fn split_remote_ref(reference: &str) -> Option<(&str, &str)> {
    let rest = reference.strip_prefix(REMOTE_PREFIX)?;
    let (provider, model) = rest.split_once('/')?;
    (!provider.is_empty() && !model.is_empty()).then_some((provider, model))
}

/// Whether `reference` names a provider-routed model rather than a local
/// one. Cheaper than [`split_remote_ref`] when the parts aren't needed.
pub fn is_remote_ref(reference: &str) -> bool {
    split_remote_ref(reference).is_some()
}

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

/// One reachable provider: everything `llmman serve` needs to forward a
/// request upstream, and everything `llmman launch` needs to explain how
/// to authenticate to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Provider {
    /// models.dev provider id, as passed to `--provider`.
    pub id: String,
    /// Human-readable name, for listings and error messages.
    pub name: String,
    /// Base URL that the wire's route (`/chat/completions`, `/messages`,
    /// ...) is appended to. Never has a trailing slash.
    pub base_url: String,
    /// Environment variable holding this provider's API key. Always set
    /// for a catalog provider; a configured one may name none.
    pub key_env: Option<String>,
    /// What is spoken at `base_url`.
    pub wire: Wire,
    /// Whether a request may go upstream with no credential. True only
    /// for a provider `llmman.conf` defines; for a catalog one a keyless
    /// request is a certain 401, better reported before the handoff.
    pub key_optional: bool,
    /// Models this provider serves, sorted by id. Used to validate
    /// `--model`, to suggest values, and to answer `llmman list
    /// --provider`; the id is never sent upstream verbatim. Empty where the
    /// endpoint is asked instead ([`Provider::lists_models_itself`]).
    pub models: Vec<Model>,
    /// How a credential travels to it, and the extra headers and query
    /// parameters it wants; the default is the wire's own scheme and
    /// nothing else. See [`crate::authscheme`].
    pub auth: crate::authscheme::Auth,
}

/// One model a provider serves.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// The model id as the *provider* knows it.
    pub id: String,
    /// `None` where models.dev publishes no price, which is not the same
    /// as free and must not be rendered as one.
    pub cost: Option<Cost>,
    /// models.dev's `limit.output`, the default `max_tokens` for a wire
    /// that requires one. `None` where the catalog has none.
    pub max_output: Option<u32>,
    /// models.dev's `limit.context`, the window this model can hold —
    /// what a hybrid pair's ceiling is measured against (see
    /// `cmd::launch`'s `pair_context_window`). `None` where the catalog
    /// has none, and for a provider defined in `llmman.conf`, which has
    /// no catalog entry at all.
    pub max_context: Option<u64>,
    /// The `reasoning_effort` levels opencode offers, in cycle order (see
    /// [`thinking_levels_of`]). Empty for a model that does not reason;
    /// `None` where the catalog does not say.
    pub thinking: Option<Vec<String>>,
    /// What the catalog says the model is and takes; see [`Caps`].
    pub caps: Caps,
    /// models.dev's `release_date`, `YYYY-MM-DD` or `YYYY-MM`; `None` where
    /// the catalog (or a cache that predates the field) has none.
    pub released: Option<String>,
    /// `created` in the provider's own listing, seconds since the epoch.
    pub created: Option<u64>,
}

impl Model {
    /// A model known by its id alone: a chat model unless the id names
    /// another kind ([`Caps::of_id`]).
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            caps: Caps::of_id(&id),
            cost: None,
            max_output: None,
            max_context: None,
            thinking: None,
            released: None,
            created: None,
            id,
        }
    }
}

impl From<listing::Listed> for Model {
    fn from(listed: listing::Listed) -> Self {
        let mut model = Self::new(listed.id);
        model.caps.vision = listed
            .input
            .is_some_and(|input| input.contains(&listing::Modality::Image));
        model.created = listed.created;
        model.max_context = listed.context_length;
        model.max_output = listed.max_output.and_then(|n| u32::try_from(n).ok());
        model
    }
}

/// What a caller knows about a model, to overlay on a catalog's entry: each
/// `Some` replaces what the catalog says, each `None` leaves it. See
/// [`Catalog::with_model_facts`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelFacts {
    pub cost: Option<Cost>,
    pub max_output: Option<u32>,
    pub max_context: Option<u64>,
    /// The `reasoning_effort` levels the model offers; see [`Model::thinking`].
    pub thinking: Option<Vec<String>>,
    pub caps: Option<Caps>,
    pub released: Option<String>,
}

impl ModelFacts {
    /// Overlays these facts on `model`.
    pub fn apply(&self, model: &mut Model) {
        if let Some(cost) = &self.cost {
            model.cost = Some(cost.clone());
        }
        if let Some(max_output) = self.max_output {
            model.max_output = Some(max_output);
        }
        if let Some(max_context) = self.max_context {
            model.max_context = Some(max_context);
        }
        if let Some(thinking) = &self.thinking {
            model.thinking = Some(thinking.clone());
        }
        if let Some(caps) = self.caps {
            model.caps = caps;
        }
        if let Some(released) = &self.released {
            model.released = Some(released.clone());
        }
    }
}

/// What models.dev says a model is and takes. The default is what a model
/// the catalog says nothing about gets: a chat model, text only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    /// Whether it answers chat, as opposed to producing embeddings,
    /// images, video or speech, transcribing audio or reranking: models.dev's
    /// `type`, else its output modalities. A realtime model speaks a
    /// socket protocol, not chat completions, so it is not one either.
    pub chat: bool,
    /// Whether it takes images in (`modalities.input`).
    pub vision: bool,
    /// models.dev's `tool_call`; `None` where it says nothing.
    pub tools: Option<bool>,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            chat: true,
            vision: false,
            tools: None,
        }
    }
}

impl Caps {
    /// What a model known by its id alone is taken for (a provider defined
    /// in `llmman.conf`, whose `/v1/models` says nothing else): a chat
    /// model unless its id names another kind, as embedding, speech,
    /// transcription, image and video models and rerankers do.
    pub fn of_id(id: &str) -> Self {
        let id = id.to_ascii_lowercase();
        let other = [
            "embed",
            "whisper",
            "transcri",
            "tts",
            "speech",
            "image",
            "video",
            "rerank",
            "moderation",
            "dall-e",
            "sora",
        ]
        .iter()
        .any(|word| id.contains(word));
        Self {
            chat: !other,
            ..Self::default()
        }
    }
}

/// What [`default_model`] looks at in one chat model.
#[derive(Debug, Clone, Copy)]
pub struct Candidate<'a> {
    pub id: &'a str,
    /// models.dev's `tool_call`; `None` where it says nothing.
    pub tools: Option<bool>,
    /// Dollars per million input tokens; `None` where there is no price.
    pub input_price: Option<f64>,
    /// `release_date` (`YYYY-MM-DD` or `YYYY-MM`, which compare as text).
    pub released: Option<&'a str>,
}

/// The model a provider starts on when only `--provider` is given, the one
/// place that rule lives. Of `models` (a provider's chat models, in the
/// catalog's order): among those that call tools (else those not said to be
/// unable to), the most recently released of the ones priced at or below the
/// median input price. A model with no price stays eligible, one with no
/// date counts as the oldest, and a tie goes to the greater id. Where no
/// candidate has a date or a price (a provider from `llmman.conf`), the
/// first one.
pub fn default_model<T>(
    models: impl IntoIterator<Item = T>,
    view: impl for<'a> Fn(&'a T) -> Candidate<'a>,
) -> Option<T> {
    let models: Vec<T> = models.into_iter().collect();
    let calls_tools = |want: fn(Option<bool>) -> bool| {
        models
            .iter()
            .enumerate()
            .filter(|(_, m)| want(view(m).tools))
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    let mut pool = calls_tools(|tools| tools == Some(true));
    if pool.is_empty() {
        pool = calls_tools(|tools| tools != Some(false));
    }
    let mut prices: Vec<f64> = pool
        .iter()
        .filter_map(|&i| view(&models[i]).input_price)
        .collect();
    let dated = pool.iter().any(|&i| view(&models[i]).released.is_some());
    let best = if prices.is_empty() && !dated {
        pool.first().copied()
    } else {
        prices.sort_by(f64::total_cmp);
        let median = match prices.len() {
            0 => f64::INFINITY,
            n if n % 2 == 1 => prices[n / 2],
            n => (prices[n / 2 - 1] + prices[n / 2]) / 2.0,
        };
        pool.iter()
            .copied()
            .filter(|&i| {
                view(&models[i])
                    .input_price
                    .is_none_or(|price| price <= median)
            })
            .max_by(|&a, &b| {
                let (a, b) = (view(&models[a]), view(&models[b]));
                (a.released, a.id).cmp(&(b.released, b.id))
            })
    };
    models.into_iter().nth(best?)
}

/// US dollars per million tokens — models.dev's own unit, unconverted so
/// a printed figure matches the provider's pricing page.
#[derive(Clone, Debug, PartialEq)]
pub struct Cost {
    pub input: f64,
    pub output: f64,
    /// `None` where models.dev publishes none, which is not free.
    pub cache_read: Option<f64>,
    pub cache_write: Option<f64>,
    /// What a cache write of the longer lifetime some providers offer costs.
    /// models.dev publishes none: it is filled in for Anthropic and OpenAI,
    /// and a caller's overlay for the rest.
    pub cache_write_1h: Option<f64>,
    pub reasoning: Option<f64>,
    /// Rates for a prompt past a context size, ascending by `above`.
    pub tiers: Vec<Tier>,
    /// What every rate is multiplied by for a reply served in the named way:
    /// `fast`, `flex`, `us` (US-only inference), `peak` (hours).
    pub modes: Vec<(String, f64)>,
}

impl Cost {
    /// A price with no cache rates or tiers.
    pub fn flat(input: f64, output: f64) -> Self {
        Self {
            input,
            output,
            cache_read: None,
            cache_write: None,
            cache_write_1h: None,
            reasoning: None,
            tiers: Vec::new(),
            modes: Vec::new(),
        }
    }

    /// What a reply served as `mode` costs, in prices of an ordinary one.
    pub fn multiple(&self, mode: &str) -> f64 {
        let named = |mode: &str| self.modes.iter().find(|(name, _)| name == mode);
        match named(mode) {
            Some((_, multiple)) => *multiple,
            // The catalog lists OpenAI's `priority` under its newer name.
            None if mode == "priority" => self.multiple("fast"),
            None => 1.0,
        }
    }
}

/// The price, itself without tiers, of a prompt longer than `above`
/// tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Tier {
    pub above: u64,
    pub price: Cost,
}

impl Provider {
    /// A provider at `base_url` (trailing slash dropped) over `wire`, with the
    /// wire's default credential scheme, no models and no key required; set
    /// [`Provider::key_env`] and clear [`Provider::key_optional`] for one that needs it.
    pub fn new(id: impl Into<String>, base_url: &str, wire: Wire) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            base_url: base_url.trim_end_matches('/').to_string(),
            key_env: None,
            wire,
            key_optional: true,
            models: Vec::new(),
            auth: crate::authscheme::Auth::default(),
        }
    }

    /// The model `id`, if this provider lists it.
    pub fn model(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Whether its models are asked of its endpoint, the catalog having none:
    /// a provider `llmman.conf` defines, and Docker's.
    pub fn lists_models_itself(&self) -> bool {
        self.models.is_empty() && (self.key_optional || self.id == DOCKER)
    }

    /// The model id upstream is sent: the catalog's, except where the
    /// provider spells it differently (Vertex's OpenAI-compatible endpoint
    /// wants Google's models as `google/<id>`; see
    /// [`crate::endpoints::gcp::wire_model`]).
    pub fn wire_model(&self, model: &str) -> String {
        if self.id == crate::endpoints::gcp::PROVIDER_ID {
            crate::endpoints::gcp::wire_model(model)
        } else {
            model.to_string()
        }
    }

    /// Appends an OpenAI route to this provider's base URL. See
    /// [`rebase_url`].
    pub fn url(&self, route: &str) -> String {
        rebase_url(&self.base_url, route)
    }

    /// A provider as `llmman.conf` defines it, with the `auth` that file
    /// gives it. No models: a caller asks the endpoint when it wants the list.
    pub fn from_configured_with(conf: &ConfiguredProvider, auth: crate::authscheme::Auth) -> Self {
        Self {
            id: conf.id.clone(),
            name: conf.name.clone(),
            base_url: conf.base_url.clone(),
            key_env: conf.key_env.clone(),
            wire: conf.wire,
            key_optional: true,
            models: Vec::new(),
            auth,
        }
    }
}

/// A provider `llmman.conf` defines, merged across every file that
/// mentions it, or a caller supplies directly (see
/// [`Catalog::with_configured_using`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfiguredProvider {
    pub id: String,
    /// `name` from the file, else the id.
    pub name: String,
    /// Without its trailing slash, as `Provider::base_url` is kept.
    pub base_url: String,
    pub wire: Wire,
    /// `api_key_env`, when set. The `api_key` itself is not here: the daemon
    /// reaches it through `crate::config::provider_api_key`, behind the
    /// file-mode gate.
    pub key_env: Option<String>,
}

/// The provider id `--provider` names: `None` when the flag is absent,
/// an error when it is present but blank.
///
/// Blank is not absent. `--provider "$PROVIDER"` with the variable unset
/// would otherwise silently run, list or launch *locally* — pulling
/// weights, or reading the local store — when what was asked for was a
/// hosted model.
pub fn provider_flag(value: Option<&str>) -> anyhow::Result<Option<&str>> {
    match value.map(str::trim) {
        Some("") => anyhow::bail!(
            "--provider needs a provider id — run 'llmman providers' for the ones llmman \
             can route to"
        ),
        other => Ok(other),
    }
}

/// A few real model ids, to make "which models?" answerable without
/// leaving the error message. Ids, not a [`Provider`]: callers hold a
/// wire shape from the daemon (see `cmd::providers`).
pub fn example_models(name: &str, ids: &[&str]) -> String {
    if ids.is_empty() {
        return format!("{name} lists no models");
    }
    let shown: Vec<&str> = ids.iter().take(5).copied().collect();
    let more = ids.len().saturating_sub(shown.len());
    let suffix = if more > 0 {
        format!(", … ({more} more)")
    } else {
        String::new()
    };
    format!("{name} models include: {}{suffix}", shown.join(", "))
}

/// Suggests near-matches before falling back to `llmman providers`, so a
/// typo is one line from the right answer rather than a 180-entry
/// listing. Next to the catalog because `llmman serve` owns it, and so is
/// what reports an unknown id — to `/llmman/providers/:id` callers and to
/// a request routed at a provider that does not exist alike.
pub fn unknown_provider_error(provider: &str, catalog: &Catalog) -> anyhow::Error {
    let close = suggestions(provider, catalog);
    if close.is_empty() {
        anyhow::anyhow!(
            "unknown provider {provider:?}\nRun 'llmman providers' for the {} providers \
             llmman can route to.",
            catalog.len()
        )
    } else {
        anyhow::anyhow!(
            "unknown provider {provider:?}\nDid you mean: {}?\nRun 'llmman providers' for \
             all {} of them.",
            close.join(", "),
            catalog.len()
        )
    }
}

/// Catalog ids closest to `provider`, or nothing when it is too long to
/// be one: an id can arrive in a request body (see
/// `resolve_remote_target` in cmd::serve), and both passes below scan the
/// whole catalog against it — the second at O(needle × id) a candidate.
/// Neither could match a needle that long anyway, so the guard costs no
/// suggestion anyone would have wanted.
fn suggestions<'a>(provider: &str, catalog: &'a Catalog) -> Vec<&'a str> {
    let needle = provider.to_lowercase();
    if needle.len() > MAX_SUGGESTION_LEN {
        return Vec::new();
    }
    // A shortened or padded id first ("together" for `togetherai`), then
    // — no substring match catches a slip like "togethr" — the nearest
    // ids, allowing about one edit per three characters.
    let close: Vec<&str> = catalog
        .ids()
        .filter(|id| id.contains(&needle) || needle.contains(*id))
        .take(10)
        .collect();
    if !close.is_empty() {
        return close;
    }
    let mut ranked: Vec<(usize, &str)> = catalog
        .ids()
        .map(|id| (edit_distance(&needle, id), id))
        .filter(|(d, id)| d * 3 <= needle.len().max(id.len()))
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().take(5).map(|(_, id)| id).collect()
}

/// Longest id [`suggestions`] will look for a near-match to. A real one
/// is ~30 characters; a request body allows megabytes.
const MAX_SUGGESTION_LEN: usize = 64;

/// Levenshtein distance, two rows at a time. Run over ~180 short ids,
/// and only once no substring matched.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != *cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Re-bases one of llmman's own internal routes (`/v1/chat/completions`)
/// onto a provider base URL.
///
/// The `/v1` is dropped because a models.dev `api` already includes
/// whatever version segment the provider uses, which is not always `v1`
/// (`.../v1beta/openai` for Gemini, `.../compatibility/v1` for Cohere,
/// none at all for Perplexity).
pub fn rebase_url(base_url: &str, route: &str) -> String {
    let suffix = route.trim_start_matches('/');
    let suffix = suffix.strip_prefix("v1/").unwrap_or(suffix);
    format!("{base_url}/{suffix}")
}

/// Every provider llmman can route to, keyed by id.
#[derive(Debug, Default)]
pub struct Catalog {
    providers: BTreeMap<String, Provider>,
}

impl Catalog {
    /// The provider `id` names, or `None` if models.dev has no such
    /// provider or llmman cannot reach it (see the module doc comment).
    pub fn get(&self, id: &str) -> Option<&Provider> {
        self.providers.get(id)
    }

    /// Whether `provider` is a models.dev entry that does not list `model`,
    /// the one case a newer catalog might fix. A provider whose endpoint is
    /// asked has no list here, and an unknown id is another error.
    pub fn lacks_model(&self, provider: &str, model: &str) -> bool {
        self.get(provider)
            .is_some_and(|p| !p.lists_models_itself() && p.model(model).is_none())
    }

    /// Every routable provider, ordered by id.
    pub fn iter(&self) -> impl Iterator<Item = &Provider> {
        self.providers.values()
    }

    /// Every routable provider id, ordered.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.providers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Adds `provider`, one the caller builds ([`Provider::new`]). One with
    /// an id the catalog already has replaces that entry, models and all,
    /// the way to put a proxy in front of a hosted API.
    pub fn with_provider(mut self, mut provider: Provider) -> Self {
        provider.models.sort_by(|a, b| a.id.cmp(&b.id));
        self.providers.insert(provider.id.clone(), provider);
        self
    }

    /// Overlays `facts` on `model` of `provider`: each fact set replaces the
    /// catalog's, and an unlisted model is added with those facts alone. Fails
    /// for an unknown provider.
    pub fn with_model_facts(
        mut self,
        provider: &str,
        model: &str,
        facts: ModelFacts,
    ) -> anyhow::Result<Self> {
        let entry = self
            .providers
            .get_mut(provider)
            .with_context(|| format!("no provider {provider:?} in the catalog"))?;
        let index = match entry.models.binary_search_by(|m| m.id.as_str().cmp(model)) {
            Ok(index) => index,
            Err(index) => {
                entry.models.insert(index, Model::new(model));
                index
            }
        };
        facts.apply(&mut entry.models[index]);
        Ok(self)
    }

    /// The model `model` of `provider`, if the catalog lists it.
    pub fn model(&self, provider: &str, model: &str) -> Option<&Model> {
        self.get(provider)?.model(model)
    }

    /// The providers `configured` defines and nothing else.
    pub fn from_configured_using(
        configured: &[ConfiguredProvider],
        auth_of: &dyn Fn(&str) -> crate::authscheme::Auth,
    ) -> Self {
        Self::default().with_configured_using(configured, auth_of)
    }

    /// Adds `configured`, providers defined by hand; one with a catalog id
    /// shadows the catalog's (a proxy in front of a hosted API). `auth_of`
    /// gives each provider's authentication by id.
    pub fn with_configured_using(
        self,
        configured: &[ConfiguredProvider],
        auth_of: &dyn Fn(&str) -> crate::authscheme::Auth,
    ) -> Self {
        self.merge_configured(configured, auth_of, &mut |_| {})
    }

    /// [`Catalog::with_configured_using`], showing `inspect` each provider
    /// before it is inserted.
    fn merge_configured(
        mut self,
        configured: &[ConfiguredProvider],
        auth_of: &dyn Fn(&str) -> crate::authscheme::Auth,
        inspect: &mut dyn FnMut(&Provider),
    ) -> Self {
        // The configuration can change how a catalog provider authenticates
        // (a header, a scheme) without defining it.
        for provider in self.providers.values_mut() {
            provider.auth = provider.auth.overlaid(&auth_of(&provider.id));
        }
        for conf in configured {
            let provider = Provider::from_configured_with(conf, auth_of(&conf.id));
            inspect(&provider);
            if self
                .providers
                .insert(provider.id.clone(), provider)
                .is_some()
            {
                crate::debug_log!(
                    "provider catalog: {} from llmman.conf shadows the models.dev entry",
                    conf.id
                );
            }
        }
        self
    }

    /// Parses a models.dev `api.json` body, keeping only the entries this
    /// module's doc comment describes as reachable.
    ///
    /// Each entry is deserialized on its own, so one upstream record that
    /// grows an unexpected shape costs that provider rather than the
    /// whole catalog — and `--provider` keeps working until llmman
    /// catches up. Split out from the fetch/cache plumbing so the
    /// filtering rules are unit-testable with no network or disk at all.
    pub fn from_json(raw: &[u8]) -> anyhow::Result<Self> {
        Self::from_json_with(raw, &Sources::none())
    }

    /// [`Catalog::from_json`] read with `sources`: the variables a
    /// templated base URL is filled from, and whether the providers that
    /// need a login are offered. `llmman serve` loads with
    /// `Sources::live`.
    pub fn from_json_with(raw: &[u8], sources: &Sources<'_>) -> anyhow::Result<Self> {
        let raw: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(raw).context("parse models.dev api.json")?;
        let cloud: Vec<(String, RawProvider)> = if sources.logins {
            CLOUD_ENTRIES
                .iter()
                .filter_map(|id| {
                    let entry = serde_json::from_value(raw.get(*id)?.clone()).ok()?;
                    Some((id.to_string(), entry))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut providers: BTreeMap<_, _> = raw
            .into_iter()
            .filter_map(|(id, provider)| {
                let provider = serde_json::from_value(provider).ok()?;
                Some((id.clone(), routable(&id, provider, sources)?))
            })
            .collect();
        // An empty result is a failed load, not a catalog with nothing in
        // it: `{"error":"temporarily unavailable"}` is valid JSON and a
        // valid map, and every entry drops out of the filter. Treating it
        // as success would overwrite a good cache with nothing and
        // memoize it, so `--provider` would stay broken for a day.
        anyhow::ensure!(
            !providers.is_empty(),
            "models.dev returned no provider llmman can route to"
        );
        if sources.logins {
            let chatgpt = chatgpt_subscription(providers.get("openai"));
            providers.insert(chatgpt.id.clone(), chatgpt);
            let grok = xai_subscription(providers.get("xai"));
            providers.insert(grok.id.clone(), grok);
            let docker = docker_ai_models();
            providers.insert(docker.id.clone(), docker);
            for provider in cloud_providers(cloud, sources) {
                providers.entry(provider.id.clone()).or_insert(provider);
            }
        }
        Ok(Self { providers })
    }
}

/// A models.dev catalog entry, narrowed to the fields llmman reads —
/// `api.json` is megabytes of per-model limit/modality metadata nothing
/// here reads.
#[derive(Debug, Deserialize)]
struct RawProvider {
    #[serde(default)]
    name: String,
    #[serde(default)]
    api: Option<String>,
    #[serde(default)]
    npm: Option<String>,
    #[serde(default)]
    env: Vec<String>,
    #[serde(default)]
    models: BTreeMap<String, RawModel>,
}

/// A models.dev model entry; the id is the map key.
#[derive(Debug, Deserialize)]
struct RawModel {
    /// Untyped on purpose: a typed `{input, output}` would let an
    /// upstream `cost` that grew a new shape drop the whole *provider*,
    /// and a listing column is not worth `--provider x` breaking over.
    #[serde(default)]
    cost: Option<serde_json::Value>,
    /// Untyped for the same reason; `modes` is read.
    #[serde(default)]
    experimental: Option<serde_json::Value>,
    /// Untyped for the same reason; `output` and `context` are read.
    #[serde(default)]
    limit: Option<serde_json::Value>,
    /// Untyped for the same reason.
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
    /// Untyped for the same reason, e.g.
    /// `[{"type": "effort", "values": ["low", "high"]}]`.
    #[serde(default)]
    reasoning_options: Option<serde_json::Value>,
    /// Untyped for the same reason; `input` and `output` are read.
    #[serde(default)]
    modalities: Option<serde_json::Value>,
    /// Untyped for the same reason: `image`, `embedding`, `speech`, `chat`, ...
    #[serde(default, rename = "type")]
    kind: Option<serde_json::Value>,
    #[serde(default)]
    tool_call: Option<serde_json::Value>,
    /// Untyped for the same reason; read as a string.
    #[serde(default)]
    release_date: Option<serde_json::Value>,
}

/// [`Caps`] from a models.dev entry. A model without a `type` and without
/// modalities is taken for a chat model; so is one that takes text in and
/// gives text out.
fn caps_of(raw: &RawModel) -> Caps {
    let modalities = |side: &str| -> Option<Vec<&str>> {
        Some(
            raw.modalities
                .as_ref()?
                .get(side)?
                .as_array()?
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect(),
        )
    };
    let chat_type = match raw.kind.as_ref().and_then(serde_json::Value::as_str) {
        None | Some("chat") => true,
        Some(_) => false,
    };
    let text_in = modalities("input").is_none_or(|m| m.contains(&"text"));
    let text_out = modalities("output").is_none_or(|m| m.contains(&"text"));
    Caps {
        chat: chat_type && text_in && text_out,
        vision: modalities("input").is_some_and(|m| m.contains(&"image")),
        tools: raw.tool_call.as_ref().and_then(serde_json::Value::as_bool),
    }
}

/// A models.dev `release_date`, or `None` unless it is a non-blank string.
fn released_of(raw: &RawModel) -> Option<String> {
    raw.release_date
        .as_ref()
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|date| !date.is_empty())
        .map(str::to_string)
}

/// A models.dev `limit.output` as a token count, or `None` unless it is
/// a positive whole number that fits.
fn max_output_of(raw: &serde_json::Value) -> Option<u32> {
    let n = raw.get("output")?.as_u64()?;
    u32::try_from(n).ok().filter(|&n| n > 0)
}

/// [`max_output_of`]'s sibling for `limit.context`.
fn max_context_of(raw: &serde_json::Value) -> Option<u64> {
    raw.get("context")?.as_u64().filter(|&n| n > 0)
}

/// The levels opencode derives from a models.dev entry
/// (`ProviderTransform.reasoningVariants`, which also reads the options
/// before `reasoning`):
///
/// - an `effort` option: its `values`, `null` spelled `none`;
/// - else `budget_tokens` on the Anthropic wire: `high` and `max`;
/// - an empty list, or `reasoning: false` with nothing usable: none;
/// - anything else: `None`; opencode's per-model heuristics are not copied.
fn thinking_levels_of(raw: &RawModel, wire: Wire, max_output: Option<u32>) -> Option<Vec<String>> {
    let options = raw
        .reasoning_options
        .as_ref()
        .and_then(serde_json::Value::as_array);
    let of_type = |kind: &str| options?.iter().find(|o| o["type"] == kind);
    if options.is_some_and(Vec::is_empty) {
        return Some(Vec::new());
    }
    if let Some(effort) = of_type("effort") {
        let mut levels: Vec<String> = Vec::new();
        for value in effort["values"].as_array().into_iter().flatten() {
            let level = match value {
                serde_json::Value::Null => "none",
                serde_json::Value::String(s) => s.trim(),
                _ => continue,
            };
            if !level.is_empty() && !levels.iter().any(|l| l == level) {
                levels.push(level.to_string());
            }
        }
        return Some(levels);
    }
    // opencode caps the budget at `limit.output - 1`.
    if wire == Wire::Anthropic
        && of_type("budget_tokens").is_some()
        && max_output.is_some_and(|n| n > 1)
    {
        return Some(vec!["high".to_string(), "max".to_string()]);
    }
    (raw.reasoning.as_ref().and_then(serde_json::Value::as_bool) == Some(false)).then(Vec::new)
}

/// What a cache write of the longer lifetime costs, in input prices, at the
/// providers whose price pages say; models.dev has no such rate.
/// <https://platform.claude.com/docs/en/build-with-claude/prompt-caching#pricing>
/// <https://developers.openai.com/api/docs/guides/prompt-caching#cache-lifetime>
fn long_write_multiple(provider: &str) -> Option<f64> {
    match provider {
        "anthropic" => Some(2.0),
        "openai" => Some(2.5),
        _ => None,
    }
}

/// Prices the longer-lived cache writes of a model that charges for writes,
/// in every tier.
fn price_long_writes(cost: &mut Cost, multiple: f64) {
    if cost.cache_write.is_some() {
        cost.cache_write_1h.get_or_insert(cost.input * multiple);
    }
    for tier in &mut cost.tiers {
        price_long_writes(&mut tier.price, multiple);
    }
}

/// The [`Cost::modes`] a provider's price page gives for all its models.
/// <https://platform.claude.com/docs/en/about-claude/pricing#fast-mode-pricing>
/// <https://platform.claude.com/docs/en/about-claude/pricing#data-residency-pricing>
/// <https://api-docs.deepseek.com/quick_start/pricing>
fn documented_modes(provider: &str) -> &'static [(&'static str, f64)] {
    match provider {
        "anthropic" => &[("fast", 2.0), ("us", 1.1)],
        "deepseek" => &[("peak", 2.0)],
        _ => &[],
    }
}

/// The modes a models.dev entry prices, where one multiple gives both rates.
fn modes_of(raw: &serde_json::Value, cost: &Cost) -> Vec<(String, f64)> {
    let modes = raw.get("modes").and_then(serde_json::Value::as_object);
    modes
        .into_iter()
        .flatten()
        .filter_map(|(name, mode)| {
            let price = flat_cost_of(mode.get("cost")?)?;
            let multiple = price.input / cost.input;
            let whole = (price.output - cost.output * multiple).abs() < 1e-9;
            (multiple.is_finite() && whole).then(|| (name.clone(), multiple))
        })
        .collect()
}

/// A models.dev `cost` object as a [`Cost`], or `None` unless both
/// `input` and `output` are there and sane — half a price misleads worse
/// than none. Tiers come from `tiers` (which names the real size, e.g.
/// OpenAI's 272k), else `context_over_200k`.
fn cost_of(raw: &serde_json::Value) -> Option<Cost> {
    let tier = |above: u64, raw: &serde_json::Value| {
        Some(Tier {
            above,
            price: flat_cost_of(raw)?,
        })
    };
    let mut tiers: Vec<Tier> = raw
        .get("tiers")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| t["tier"]["type"] == "context")
        .filter_map(|t| tier(t["tier"]["size"].as_u64()?, t))
        .collect();
    if tiers.is_empty() {
        tiers.extend(raw.get("context_over_200k").and_then(|t| tier(200_000, t)));
    }
    tiers.sort_by_key(|t| t.above);
    tiers.dedup_by_key(|t| t.above);
    Some(Cost {
        tiers,
        ..flat_cost_of(raw)?
    })
}

/// One rate set, without tiers.
fn flat_cost_of(raw: &serde_json::Value) -> Option<Cost> {
    let field = |name: &str| -> Option<f64> {
        raw.get(name)?
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    Some(Cost {
        cache_read: field("cache_read"),
        cache_write: field("cache_write"),
        reasoning: field("reasoning"),
        ..Cost::flat(field("input")?, field("output")?)
    })
}

/// Providers whose catalog entry is only offered where a login can
/// actually drive them ([`Sources::logins`]), because what the catalog
/// advertises is not enough.
///
/// `github-copilot` is the case: it advertises `@ai-sdk/openai-compatible`
/// and `GITHUB_TOKEN`, but `api.githubcopilot.com` 401s a plain
/// `GITHUB_TOKEN` bearer. What it takes is the token `llmman login
/// --provider github-copilot` obtains with GitHub's device flow — sent as
/// is, with Copilot's own headers (see [`copilot_headers`]) — or one
/// exported as `COPILOT_GITHUB_TOKEN` (the variable opencode and OpenClaw
/// read). Offering it without that would mean a user exports the
/// documented variable and gets an unexplained 401.
const LOGIN_ONLY: &[&str] = &["github-copilot"];

/// The variable a [`LOGIN_ONLY`] provider reads instead of the one the
/// catalog names. opencode github-copilot.ts:258-261 (`COPILOT_GITHUB_TOKEN`);
/// openclaw extensions/github-copilot/index.ts:43.
fn login_only_key_env(id: &str) -> Option<&'static str> {
    (id == "github-copilot").then_some("COPILOT_GITHUB_TOKEN")
}

/// GMI Cloud's docs have its users export `GMI_API_KEY`, while the catalog
/// names `GMICLOUD_API_KEY`. The catalog's variable wins when both are set,
/// and stays the one a missing key is reported under.
/// <https://docs.gmicloud.ai/coding-tools/codex>
fn vendor_key_env(id: &str, catalog_var: String, sources: &Sources<'_>) -> String {
    const GMI: &str = "GMI_API_KEY";
    let set = |var: &str| (sources.vars)(id, var).is_some_and(|value| !value.trim().is_empty());
    if id == "gmicloud" && !set(&catalog_var) && set(GMI) {
        GMI.to_string()
    } else {
        catalog_var
    }
}

/// The headers Copilot's API wants, which the OpenAI-compatible wire does
/// not send on its own. litellm
/// `litellm/llms/github_copilot/common_utils.py:15-22,73-92` (the set that
/// goes with the `Iv1.b507a08c87ecfe98` client `llmman login` uses); the
/// per-request `x-initiator` and `Copilot-Vision-Request` it also sends
/// depend on the body and are not sent here.
fn copilot_headers() -> Vec<(String, String)> {
    [
        ("copilot-integration-id", "vscode-chat"),
        ("editor-version", "vscode/1.95.0"),
        ("editor-plugin-version", "copilot-chat/0.26.7"),
        ("user-agent", "GitHubCopilotChat/0.26.7"),
        ("openai-intent", "conversation-panel"),
        ("x-github-api-version", "2025-04-01"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

/// What a provider's own auth looks like before `llmman.conf` is asked.
///
/// Azure takes the key in `api-key` and the version in the query: opencode
/// `packages/ai/src/providers/azure.ts:50,107,122-131` and litellm
/// `llms/azure/common_utils.py:697-709`; the v1 route's `api-version` is
/// `v1` (azure.ts:50).
fn builtin_auth(id: &str) -> crate::authscheme::Auth {
    use crate::authscheme::{Auth, Scheme};
    match id {
        "azure" => Auth {
            scheme: Scheme::Header("api-key".into()),
            query: vec![("api-version".into(), "v1".into())],
            ..Auth::default()
        },
        "github-copilot" => Auth {
            headers: copilot_headers(),
            ..Auth::default()
        },
        "perplexity" | "perplexity-agent" => Auth {
            headers: vec![("X-Pplx-Integration".into(), "llmman".into())],
            ..Auth::default()
        },
        _ => Auth::default(),
    }
}

/// What a catalog is read with: where a `${VAR}` in a base URL gets its
/// value, and whether providers that need a login to be driven are
/// offered.
///
/// [`Sources::none`] is the catalog on a machine with no variables and no
/// logins — deterministic, so a fixture means the same thing on every
/// developer's machine. `Sources::live` is what `llmman serve` loads.
pub struct Sources<'a> {
    vars: &'a dyn Fn(&str, &str) -> Option<String>,
    logins: bool,
}

impl Sources<'static> {
    pub fn none() -> Self {
        Self {
            vars: &|_, _| None,
            logins: false,
        }
    }
}

impl<'a> Sources<'a> {
    /// A custom lookup, for tests of the templating rules.
    pub fn with_vars(vars: &'a dyn Fn(&str, &str) -> Option<String>, logins: bool) -> Self {
        Self { vars, logins }
    }
}

/// Applies this module's reachability rules to one catalog entry,
/// returning `None` for anything llmman cannot talk to.
fn routable(id: &str, raw: RawProvider, sources: &Sources<'_>) -> Option<Provider> {
    if LOGIN_ONLY.contains(&id) && !sources.logins {
        return None;
    }
    let builtin = BUILTIN_ENDPOINTS.iter().find(|b| b.id == id);

    // A builtin's whole purpose is to supply an endpoint models.dev has
    // no `api` for, so it is trusted over a templated, absent or
    // plaintext one — but never over a concrete https `api`, which is the
    // newer of the two and the one that tracks a provider moving hosts.
    //
    // https only: this URL is where an API key is sent, and the catalog
    // is fetched at runtime, so an `http://` entry upstream would be
    // enough to put a user's key on the wire in the clear. Today that
    // rule drops exactly the loopback entries (`lmstudio`, `lynkr`,
    // `privatemode-ai`, `atomic-chat`) — not a loss, since `--provider`
    // is for models llmman does not serve itself, and a local one is
    // llmman's own job.
    //
    // A templated one (`https://${CLOUDFLARE_ACCOUNT_ID}...`) is filled in
    // from the environment or `[providers.<id>] vars`, and the provider
    // is dropped when a variable is unset or holds something its position
    // does not take (see [`crate::authscheme::expand`]).
    let expand = |template: &str| -> Option<String> {
        if !template.contains("${") {
            return Some(template.to_string());
        }
        crate::authscheme::expand(template, &|var| (sources.vars)(id, var)).ok()
    };
    let api = raw
        .api
        .as_deref()
        .map(str::trim)
        .filter(|api| api.starts_with("https://") || api.starts_with("${"));
    let (template, base_url) = api.and_then(|api| Some((api, expand(api)?))).or_else(|| {
        let b = builtin?;
        Some((b.base_url, expand(b.base_url)?))
    })?;
    let template_vars = crate::authscheme::template_vars(template);

    // `npm` is the wire-format signal. A builtin has already been vetted
    // by hand, so its own `wire` stands in for a driver package this
    // doesn't know (`google`'s entry names `@ai-sdk/google` even though
    // the endpoint used here is its OpenAI-compatible one).
    let wire = match (builtin, raw.npm.as_deref()) {
        (Some(b), _) => b.wire,
        (None, Some(npm)) if OPENAI_COMPATIBLE_NPM.contains(&npm) => Wire::OpenAi,
        _ => return None,
    };

    // One API key, and llmman must know which variable holds it. A
    // builtin names it explicitly (`google` lists three aliases); for
    // everything else it is the one `env` entry that is not a variable of
    // the base URL — `CLOUDFLARE_ACCOUNT_ID` locates the account,
    // `CLOUDFLARE_API_KEY` is the key.
    let key_env = match (login_only_key_env(id), builtin) {
        (Some(var), _) => var.to_string(),
        (None, Some(b)) => b.key_env.to_string(),
        (None, None) => {
            let keys: Vec<&str> = raw
                .env
                .iter()
                .map(|v| v.trim())
                .filter(|v| !v.is_empty() && !template_vars.iter().any(|t| t == v))
                .collect();
            match keys.as_slice() {
                [only] => only.to_string(),
                _ => return None,
            }
        }
    };

    let mut models = models_of(raw.models, wire, |_| true);
    if let Some(multiple) = long_write_multiple(id) {
        for cost in models.iter_mut().filter_map(|m| m.cost.as_mut()) {
            price_long_writes(cost, multiple);
        }
    }

    for cost in models.iter_mut().filter_map(|m| m.cost.as_mut()) {
        for (mode, multiple) in documented_modes(id) {
            if !cost.modes.iter().any(|(name, _)| name == mode) {
                cost.modes.push((mode.to_string(), *multiple));
            }
        }
    }

    Some(Provider {
        id: id.to_string(),
        name: raw.name,
        base_url: base_url_of(&base_url),
        key_env: Some(vendor_key_env(id, key_env, sources)),
        wire,
        key_optional: false,
        // Sorted by id, since `models` came out of a BTreeMap.
        models,
        auth: builtin_auth(id),
    })
}

/// A catalog entry's models as [`Model`]s, those `keep` says to, sorted by id
/// (the input is a `BTreeMap`).
fn models_of(
    models: BTreeMap<String, RawModel>,
    wire: Wire,
    keep: impl Fn(&str) -> bool,
) -> Vec<Model> {
    models
        .into_iter()
        .filter(|(id, _)| keep(id))
        .map(|(id, model)| {
            let max_output = model.limit.as_ref().and_then(max_output_of);
            let mut cost = model.cost.as_ref().and_then(cost_of);
            if let (Some(cost), Some(raw)) = (&mut cost, &model.experimental) {
                cost.modes = modes_of(raw, cost);
            }
            Model {
                cost,
                thinking: thinking_levels_of(&model, wire, max_output),
                max_context: model.limit.as_ref().and_then(max_context_of),
                max_output,
                caps: caps_of(&model),
                released: released_of(&model),
                created: None,
                id,
            }
        })
        .collect()
}

/// The models.dev entries the cloud providers are built from, when this
/// catalog is read with logins on ([`Sources::logins`]); see
/// [`cloud_providers`].
const CLOUD_ENTRIES: &[&str] = &["amazon-bedrock", "google-vertex"];

/// The cloud providers a catalog entry stands for, each reachable only
/// through a credential chain (`crate::chains`) and an endpoint that
/// models.dev leaves to its SDK. Offered when the entry is in the catalog:
///
/// * `amazon-bedrock` — Bedrock's OpenAI-compatible Chat Completions route
///   on `bedrock-runtime`, in the region [`crate::aws`] resolves. Its models
///   are the ones that route serves: OpenAI's and xAI's (litellm
///   `llms/bedrock/chat/chat_completions/transformation.py`: "Grok, gpt-oss
///   and GPT 5.6 and newer"). The others are Converse-only, which is neither
///   of llmman's wires. The key is `AWS_BEARER_TOKEN_BEDROCK`; without it
///   requests are SigV4-signed.
/// * `google-vertex` — Vertex AI's OpenAI-compatible endpoint, in the project
///   and location [`crate::gcp`] resolves; absent when no project is named.
///   Its models are Google's and the Model Garden's `publisher/model-maas`
///   ids; Claude and Mistral are called by `rawPredict` on a model-specific
///   URL, which a fixed route cannot.
fn cloud_providers(entries: Vec<(String, RawProvider)>, sources: &Sources<'_>) -> Vec<Provider> {
    let mut out = Vec::new();
    for (id, raw) in entries {
        match id.as_str() {
            "amazon-bedrock" => {
                let region = bedrock_region(sources);
                out.push(Provider {
                    id: id.clone(),
                    name: if raw.name.is_empty() {
                        "Amazon Bedrock".into()
                    } else {
                        raw.name.clone()
                    },
                    base_url: crate::endpoints::aws::runtime_base(&region),
                    key_env: Some("AWS_BEARER_TOKEN_BEDROCK".into()),
                    wire: Wire::OpenAi,
                    key_optional: false,
                    models: models_of(raw.models, Wire::OpenAi, |m| {
                        ["openai.", "xai."].iter().any(|p| m.starts_with(p))
                    }),
                    auth: crate::authscheme::Auth::default(),
                });
            }
            "google-vertex" => {
                let Some((project, location)) = vertex_target(sources) else {
                    continue;
                };
                out.push(Provider {
                    id: id.clone(),
                    name: if raw.name.is_empty() {
                        "Google Vertex AI".into()
                    } else {
                        raw.name.clone()
                    },
                    base_url: crate::endpoints::gcp::openapi_base(&project, &location),
                    key_env: None,
                    wire: Wire::OpenAi,
                    key_optional: false,
                    models: models_of(raw.models, Wire::OpenAi, |m| {
                        !["claude", "mistral", "codestral"]
                            .iter()
                            .any(|p| m.starts_with(p))
                    }),
                    auth: crate::authscheme::Auth::default(),
                });
            }
            _ => {}
        }
    }
    out
}

/// Bedrock's region: `AWS_REGION` / `AWS_DEFAULT_REGION` (or `[providers.
/// amazon-bedrock] vars`), else what the daemon finds in the AWS profile
/// ([`crate::aws`]), else [`crate::endpoints::aws::DEFAULT_REGION`].
fn bedrock_region(sources: &Sources<'_>) -> String {
    use crate::endpoints::aws::{region_ok, PROVIDER_ID};
    ["AWS_REGION", "AWS_DEFAULT_REGION"]
        .iter()
        .find_map(|v| (sources.vars)(PROVIDER_ID, v).filter(|r| region_ok(r).is_ok()))
        .unwrap_or_else(profile_region)
}

#[cfg(feature = "daemon")]
fn profile_region() -> String {
    // Tests never read the real AWS configuration.
    if cfg!(test) {
        return crate::endpoints::aws::DEFAULT_REGION.to_string();
    }
    let chain = match crate::chains::chain_for(crate::chains::BEDROCK) {
        Some(crate::chains::Chain::Aws(c)) => c,
        _ => crate::aws::AwsChain::default(),
    };
    chain.region(&crate::aws::Runtime::live())
}

#[cfg(not(feature = "daemon"))]
fn profile_region() -> String {
    crate::endpoints::aws::DEFAULT_REGION.to_string()
}

/// Vertex's project and location, or `None` without a project: the daemon's
/// `gcp` table, then the variables ([`crate::gcp::GcpChain::project`]).
#[cfg(feature = "daemon")]
fn vertex_target(sources: &Sources<'_>) -> Option<(String, String)> {
    let chain = match crate::chains::chain_for(crate::chains::VERTEX) {
        Some(crate::chains::Chain::Gcp(c)) => c,
        _ => crate::gcp::GcpChain::default(),
    };
    let rt = crate::gcp::Runtime::live();
    vertex_target_from(
        sources,
        chain.project.clone(),
        chain.location.clone(),
        // gcloud's own configuration and the credentials file; tests never
        // read the real ones.
        || (!cfg!(test)).then(|| chain.project(&rt)).flatten(),
    )
}

/// Vertex's project and location, or `None` without a project: the variables.
#[cfg(not(feature = "daemon"))]
fn vertex_target(sources: &Sources<'_>) -> Option<(String, String)> {
    vertex_target_from(sources, None, None, || None)
}

/// [`vertex_target`] given what the daemon's `gcp` table names and a way to
/// ask the machine's own configuration for a project.
fn vertex_target_from(
    sources: &Sources<'_>,
    table_project: Option<String>,
    table_location: Option<String>,
    discovered_project: impl FnOnce() -> Option<String>,
) -> Option<(String, String)> {
    use crate::endpoints::gcp::{location_ok, project_ok, PROVIDER_ID};
    let var = |names: &[&str]| names.iter().find_map(|v| (sources.vars)(PROVIDER_ID, v));
    let project = table_project
        .or_else(|| {
            var(&[
                "GOOGLE_VERTEX_PROJECT",
                "GOOGLE_CLOUD_PROJECT",
                "GCP_PROJECT",
                "GCLOUD_PROJECT",
            ])
        })
        .or_else(discovered_project)
        .filter(|p| project_ok(p).is_ok())?;
    let location = table_location
        .or_else(|| {
            var(&[
                "GOOGLE_VERTEX_LOCATION",
                "GOOGLE_CLOUD_LOCATION",
                "VERTEX_LOCATION",
            ])
        })
        .filter(|l| location_ok(l).is_ok())
        .unwrap_or_else(|| "global".into());
    Some((project, location))
}

/// The ChatGPT/Codex subscription, as a provider of its own.
///
/// It is not the OpenAI API: a different host (`chatgpt.com`), the
/// Responses route only (so `codex` and `/v1/responses` clients, not chat
/// completions), no API key, and a login instead. Folding it into `openai`
/// would make `OPENAI_API_KEY` and a ChatGPT login fight over one id and
/// one base URL; as `openai-chatgpt` each keeps meaning one thing. Base
/// URL: opencode `plugin/provider/openai.ts:25`, litellm
/// `llms/chatgpt/common_utils.py:36`, openclaw `extensions/openai/base-url.ts:3`.
///
/// Its models are `openai`'s, unpriced: a subscription is not billed per
/// token, so the API's rates would misstate what a request cost.
fn chatgpt_subscription(openai: Option<&Provider>) -> Provider {
    Provider {
        id: "openai-chatgpt".into(),
        name: "OpenAI (ChatGPT subscription)".into(),
        base_url: "https://chatgpt.com/backend-api/codex".into(),
        key_env: None,
        wire: Wire::OpenAi,
        key_optional: false,
        models: openai
            .map(|p| {
                p.models
                    .iter()
                    .map(|m| Model {
                        cost: None,
                        ..m.clone()
                    })
                    .collect()
            })
            .unwrap_or_default(),
        auth: crate::authscheme::Auth::default(),
    }
}

/// The SuperGrok subscription, a provider of its own for the same reason
/// as [`chatgpt_subscription`]: OpenClaw sends a SuperGrok login to
/// `cli-chat-proxy.grok.com/v1` (`extensions/xai/provider-catalog.ts`
/// `XAI_GROK_OAUTH_BASE_URL`) and only there, over the Responses route,
/// not to `api.x.ai` with an API key. Its models are `xai`'s, unpriced.
fn xai_subscription(xai: Option<&Provider>) -> Provider {
    Provider {
        id: "xai-supergrok".into(),
        name: "xAI (SuperGrok subscription)".into(),
        base_url: "https://cli-chat-proxy.grok.com/v1".into(),
        key_env: None,
        wire: Wire::OpenAi,
        key_optional: false,
        models: xai
            .map(|p| {
                p.models
                    .iter()
                    .map(|m| Model {
                        cost: None,
                        ..m.clone()
                    })
                    .collect()
            })
            .unwrap_or_default(),
        auth: crate::authscheme::Auth::default(),
    }
}

/// The id of Docker AI Models, and of its login.
pub const DOCKER: &str = "docker";

/// Docker AI Models, which models.dev does not list: an OpenAI-compatible
/// gateway that takes a Docker account's login and no API key. Its models are
/// asked of it ([`Provider::lists_models_itself`]).
fn docker_ai_models() -> Provider {
    Provider {
        name: "Docker AI Models".into(),
        key_optional: false,
        ..Provider::new(DOCKER, "https://inference.docker.com/v1", Wire::OpenAi)
    }
}

/// Normalizes a models.dev `api` into a base URL that a route can be
/// appended to.
///
/// Some entries give the full route rather than the base it hangs off
/// (`bailing` is `.../v1/chat/completions` today). Appending to that
/// yields `.../chat/completions/chat/completions`, which fails as a
/// confusing 404 from the provider rather than anything llmman reports.
/// Trailing slashes go for the same reason — `url` adds its own.
fn base_url_of(api: &str) -> String {
    let api = api.trim_end_matches('/');
    api.strip_suffix("/chat/completions")
        .or_else(|| api.strip_suffix("/messages"))
        .unwrap_or(api)
        .trim_end_matches('/')
        .to_string()
}

#[cfg(all(test, feature = "daemon"))]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;

    /// Every builtin must name a plausible HTTPS endpoint and a key
    /// variable — a typo here would surface only as a confusing runtime
    /// failure against a real provider.
    /// What a client reads a key from is its own knowledge of the provider.
    #[test]
    fn a_client_ties_a_provider_to_its_variable_without_a_daemon() {
        assert_eq!(
            own_key_env("anthropic"),
            Some(Some("ANTHROPIC_API_KEY".to_string()))
        );
        assert_eq!(
            own_key_env("github-copilot"),
            Some(Some("COPILOT_GITHUB_TOKEN".to_string()))
        );
        assert_eq!(own_key_env("no-such-provider-for-llmman-tests"), None);
    }

    #[test]
    fn builtin_endpoints_are_well_formed_and_unique() {
        let mut seen = std::collections::BTreeSet::new();
        for b in BUILTIN_ENDPOINTS {
            assert!(seen.insert(b.id), "duplicate builtin {}", b.id);
            assert!(
                b.base_url.starts_with("https://"),
                "{} base_url is not https",
                b.id
            );
            assert!(
                !b.base_url.ends_with('/'),
                "{} base_url has a trailing slash",
                b.id
            );
            assert!(!b.key_env.is_empty(), "{} has no key_env", b.id);
        }
    }

    #[test]
    fn a_built_in_endpoint_is_found_by_provider_id() {
        let anthropic = builtin_endpoint("anthropic").unwrap();
        assert_eq!(anthropic.base_url, "https://api.anthropic.com/v1");
        assert_eq!(anthropic.wire, Wire::Anthropic);
        assert_eq!(anthropic.key_env, "ANTHROPIC_API_KEY");
        let google = builtin_endpoint("google").unwrap();
        assert_eq!(
            google.base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(google.wire, Wire::OpenAi);
        assert_eq!(
            builtin_endpoint("openai").unwrap().base_url,
            "https://api.openai.com/v1"
        );
        assert_eq!(builtin_endpoint("no-such-provider"), None);
    }

    #[test]
    fn format_and_split_remote_ref_round_trip() {
        let reference = format_remote_ref("openrouter", "qwen/qwen3-coder");
        assert_eq!(reference, "llmman.provider/openrouter/qwen/qwen3-coder");
        assert_eq!(
            split_remote_ref(&reference),
            Some(("openrouter", "qwen/qwen3-coder"))
        );
        assert_eq!(
            split_remote_ref("llmman.provider/groq/llama-3.3-70b"),
            Some(("groq", "llama-3.3-70b"))
        );
    }

    /// The whole reason [`REMOTE_PREFIX`] exists: a bare `<org>/<repo>`
    /// is a HuggingFace reference (`shortnames::resolve` turns it into
    /// `hf.co/<org>/<repo>`), and must never be mistaken for a
    /// provider-routed one just because the org shares a provider's name.
    #[test]
    fn split_remote_ref_ignores_local_and_huggingface_references() {
        for local in [
            "google/gemma-3",
            "openai/gpt-oss-120b",
            "qwen3.5:0.8b",
            "docker.io/ai/gemma4",
            "hf.co/unsloth/Qwen3.5-0.8B-GGUF",
            "",
        ] {
            assert_eq!(split_remote_ref(local), None, "{local} routed as remote");
            assert!(!is_remote_ref(local));
        }
    }

    /// A truncated reference is not a remote one — better to fall through
    /// to the normal local path (which reports "model not found") than to
    /// route to an empty provider or an empty model.
    #[test]
    fn split_remote_ref_rejects_incomplete_references() {
        assert_eq!(split_remote_ref("llmman.provider/"), None);
        assert_eq!(split_remote_ref("llmman.provider/openrouter"), None);
        assert_eq!(split_remote_ref("llmman.provider/openrouter/"), None);
        assert_eq!(split_remote_ref("llmman.provider//gpt-5"), None);
    }

    fn catalog_from(json: &str) -> Catalog {
        Catalog::from_json(json.as_bytes()).expect("fixture parses")
    }

    /// An `anthropic` catalog listing exactly `models`.
    fn anthropic_with(models: &[&str]) -> Catalog {
        let models: Vec<String> = models.iter().map(|m| format!("{m:?}: {{}}")).collect();
        catalog_from(&format!(
            r#"{{"anthropic": {{
                "id": "anthropic", "name": "Anthropic",
                "npm": "@ai-sdk/anthropic", "env": ["ANTHROPIC_API_KEY"],
                "models": {{ {} }}
            }}}}"#,
            models.join(", ")
        ))
    }

    /// Only a catalog entry missing the model lacks it: not a listed model,
    /// an unknown provider, or a configured one (its endpoint is asked).
    #[test]
    fn only_a_catalog_entry_missing_the_model_lacks_it() {
        let catalog = anthropic_with(&["claude-sonnet-5"]);
        assert!(!catalog.lacks_model("anthropic", "claude-sonnet-5"));
        assert!(catalog.lacks_model("anthropic", "claude-sonnet-5-5"));
        assert!(!catalog.lacks_model("nope", "claude-sonnet-5-5"));

        let configured = Catalog::from_configured(&[configured(
            "inferencebox",
            "http://10.0.0.5:8000/v1",
            Wire::OpenAi,
        )]);
        assert!(!configured.lacks_model("inferencebox", "anything"));
    }

    /// A [`Gate`] over a catalog held in a cell, with a scripted models.dev.
    struct Fake {
        gate: Gate,
        held: std::cell::RefCell<Arc<Catalog>>,
        fetches: std::cell::Cell<u32>,
    }

    impl Fake {
        fn new(cooldown: Duration, models: &[&str]) -> Self {
            Self {
                gate: Gate::new(cooldown),
                held: std::cell::RefCell::new(Arc::new(anthropic_with(models))),
                fetches: std::cell::Cell::new(0),
            }
        }

        /// One `catalog_listing`; models.dev lists `upstream`, or is down.
        fn listing(&self, model: &str, upstream: Option<&[&str]>) -> Arc<Catalog> {
            self.gate
                .listing(
                    "anthropic",
                    model,
                    || Ok(self.held.borrow().clone()),
                    || {
                        self.fetches.set(self.fetches.get() + 1);
                        self.gate.record();
                        let models = upstream.ok_or_else(|| anyhow::anyhow!("offline"))?;
                        let fresh = Arc::new(anthropic_with(models));
                        *self.held.borrow_mut() = fresh.clone();
                        Ok(fresh)
                    },
                )
                .unwrap()
        }
    }

    const OLD: &[&str] = &["claude-sonnet-5"];
    const NEW: &[&str] = &["claude-sonnet-5", "claude-sonnet-5-5"];

    /// The reported bug: a model newer than the snapshot is found by
    /// fetching, once, and the fresh catalog is what is held afterwards.
    #[test]
    fn a_model_newer_than_the_snapshot_is_found_by_fetching() {
        let fake = Fake::new(Duration::from_secs(60), OLD);

        let got = fake.listing("claude-sonnet-5-5", Some(NEW));

        assert!(!got.lacks_model("anthropic", "claude-sonnet-5-5"));
        assert!(!fake
            .held
            .borrow()
            .lacks_model("anthropic", "claude-sonnet-5-5"));
        assert_eq!(fake.fetches.get(), 1);
    }

    /// A listed model never fetches.
    #[test]
    fn a_listed_model_does_not_fetch() {
        let fake = Fake::new(Duration::from_secs(60), OLD);
        fake.listing("claude-sonnet-5", Some(&[]));
        assert_eq!(fake.fetches.get(), 0);
    }

    /// A model models.dev never lists stays unlisted, and is asked about
    /// once per cooldown, not once per launch.
    #[test]
    fn a_persistent_miss_fetches_once_per_cooldown() {
        let fake = Fake::new(Duration::from_secs(3600), OLD);
        for _ in 0..3 {
            assert!(fake
                .listing("typo", Some(OLD))
                .lacks_model("anthropic", "typo"));
        }
        assert_eq!(fake.fetches.get(), 1);

        let fake = Fake::new(Duration::ZERO, OLD);
        fake.listing("typo", Some(OLD));
        fake.listing("typo", Some(OLD));
        assert_eq!(fake.fetches.get(), 2);
    }

    /// A models.dev that is down keeps the catalog held, and still counts
    /// toward the cooldown so an offline machine does not retry per request.
    #[test]
    fn a_failed_fetch_keeps_the_held_catalog() {
        let fake = Fake::new(Duration::from_secs(3600), OLD);
        for _ in 0..2 {
            let got = fake.listing("claude-sonnet-5-5", None);
            assert!(got.lacks_model("anthropic", "claude-sonnet-5-5"));
            assert!(!got.lacks_model("anthropic", "claude-sonnet-5"));
        }
        assert_eq!(fake.fetches.get(), 1);
    }

    /// An unknown provider is the daemon's error to give, not a download.
    #[test]
    fn an_unknown_provider_does_not_fetch() {
        let gate = Gate::new(Duration::ZERO);
        let held = Arc::new(anthropic_with(OLD));
        gate.listing("nope", "x", || Ok(held.clone()), || panic!("fetched"))
            .unwrap();
    }

    /// A background refresh queued behind a download that already ran (even
    /// a failed one) does not download again; one queued after it does.
    #[test]
    fn a_queued_background_refresh_yields_to_a_download_that_ran() {
        let gate = Gate::new(Duration::ZERO);
        let ran = std::cell::Cell::new(0);
        let run = || ran.set(ran.get() + 1);

        gate.background_since(Instant::now(), run);
        assert_eq!(ran.get(), 1);

        let queued = Instant::now();
        gate.record();
        gate.background_since(queued, run);
        assert_eq!(ran.get(), 1, "queued before the download that ran");

        gate.background_since(Instant::now() + Duration::from_secs(1), run);
        assert_eq!(ran.get(), 2, "queued after it");
    }

    /// The base case: an `@ai-sdk/openai-compatible` provider with one
    /// concrete URL and one key variable is taken straight from
    /// models.dev, builtins uninvolved.
    #[test]
    fn openai_compatible_providers_come_from_the_catalog() {
        let catalog = catalog_from(
            r#"{
                "openrouter": {
                    "id": "openrouter",
                    "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider",
                    "env": ["OPENROUTER_API_KEY"],
                    "models": {
                        "z-model": { "cost": { "input": 2.5, "output": 10 }, "limit": { "context": 200000, "output": 32000 } },
                        "a-model": {}
                    }
                }
            }"#,
        );
        let p = catalog.get("openrouter").expect("openrouter is routable");
        assert_eq!(p.name, "OpenRouter");
        assert_eq!(p.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(p.key_env.as_deref(), Some("OPENROUTER_API_KEY"));
        assert_eq!(p.wire, Wire::OpenAi);
        // Sorted by id; an unpriced model keeps `None`, not a zero.
        assert_eq!(
            p.models,
            vec![
                Model {
                    id: "a-model".into(),
                    cost: None,
                    max_output: None,
                    max_context: None,
                    thinking: None,
                    caps: Caps::default(),
                    released: None,
                    created: None,
                },
                Model {
                    id: "z-model".into(),
                    cost: Some(Cost::flat(2.5, 10.0)),
                    max_output: Some(32000),
                    // The fixture's `limit.context`, now carried too.
                    max_context: Some(200_000),
                    thinking: None,
                    caps: Caps::default(),
                    released: None,
                    created: None,
                },
            ]
        );
    }

    fn candidates(rows: &[(&str, Option<f64>, Option<&str>)]) -> Option<String> {
        default_model(rows, |&&(id, input_price, released)| Candidate {
            id,
            tools: Some(true),
            input_price,
            released,
        })
        .map(|row| row.0.to_string())
    }

    #[test]
    fn the_default_model_is_the_newest_at_or_below_the_median_price() {
        // Median of 1, 2, 3, 4 is 2.5: the 3 and the 4 are out.
        let rows = [
            ("new-dear", Some(4.0), Some("2026-10-01")),
            ("new-mid", Some(3.0), Some("2026-09-01")),
            ("pick", Some(2.0), Some("2026-06-01")),
            ("old-cheap", Some(1.0), Some("2025-01-01")),
        ];
        assert_eq!(candidates(&rows).as_deref(), Some("pick"));
        // No price stays eligible; no date is the oldest; a tie takes the greater id.
        let rows = [
            ("a", None, None),
            ("b", Some(1.0), Some("2026-01")),
            ("c", Some(1.0), Some("2026-01")),
            ("d", None, Some("2025-12-31")),
        ];
        assert_eq!(candidates(&rows).as_deref(), Some("c"));
        assert_eq!(
            candidates(&[("x", None, None), ("y", None, Some("2020-01-01"))]).as_deref(),
            Some("y")
        );
        // Neither dates nor prices: the first listed, as before.
        assert_eq!(
            candidates(&[("m", None, None), ("z", None, None)]).as_deref(),
            Some("m")
        );
        assert_eq!(candidates(&[]), None);
    }

    #[test]
    fn the_default_model_prefers_tool_callers_and_then_those_not_said_to_lack_them() {
        type Row = (&'static str, Option<bool>, Option<&'static str>);
        fn view<'a>(row: &'a &Row) -> Candidate<'a> {
            Candidate {
                id: row.0,
                tools: row.1,
                input_price: None,
                released: row.2,
            }
        }
        let rows: [Row; 3] = [
            ("no-tools", Some(false), Some("2026-12-01")),
            ("unknown", None, Some("2026-01-01")),
            ("tools", Some(true), Some("2025-01-01")),
        ];
        assert_eq!(default_model(&rows, view).map(|r| r.0), Some("tools"));
        assert_eq!(
            default_model(&rows[..2], view).map(|r| r.0),
            Some("unknown")
        );
        assert_eq!(default_model(&rows[..1], view), None);
    }

    #[test]
    fn a_models_release_date_is_read_and_a_missing_one_is_none() {
        let catalog = catalog_from(
            r#"{ "p": { "id": "p", "name": "P", "api": "https://p.example/v1",
                "npm": "@ai-sdk/openai-compatible", "env": ["P_API_KEY"],
                "models": { "dated": { "release_date": "2026-04" }, "blank": { "release_date": " " },
                            "odd": { "release_date": 5 }, "none": {} } } }"#,
        );
        let released: Vec<_> = catalog
            .get("p")
            .unwrap()
            .models
            .iter()
            .map(|m| (m.id.as_str(), m.released.as_deref()))
            .collect();
        assert_eq!(
            released,
            [
                ("blank", None),
                ("dated", Some("2026-04")),
                ("none", None),
                ("odd", None)
            ]
        );
    }

    /// The levels opencode's `reasoningVariants` offers for each entry.
    #[test]
    fn thinking_levels_follow_the_catalogs_reasoning_options() {
        let catalog = catalog_from(
            r#"{
                "anthropic": {
                    "id": "anthropic", "name": "Anthropic",
                    "npm": "@ai-sdk/anthropic", "env": ["ANTHROPIC_API_KEY"],
                    "models": {
                        "claude-opus-5-5": { "reasoning": true, "limit": { "output": 128000 },
                            "reasoning_options": [{ "type": "effort", "values": ["low", "medium", "high", "xhigh", "max"] }] },
                        "claude-sonnet-5": { "reasoning": true, "limit": { "output": 128000 },
                            "reasoning_options": [{ "type": "toggle" }, { "type": "effort", "values": ["low", "high"] }] },
                        "claude-haiku-4-5": { "reasoning": true, "limit": { "output": 64000 },
                            "reasoning_options": [{ "type": "budget_tokens", "min": 1024 }] },
                        "claude-no-ceiling": { "reasoning": true,
                            "reasoning_options": [{ "type": "budget_tokens", "min": 1024 }] },
                        "claude-3-haiku": { "reasoning": false, "limit": { "output": 4096 } }
                    }
                },
                "cheap": {
                    "id": "cheap", "name": "Cheap", "api": "https://cheap.example/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": ["CHEAP_API_KEY"],
                    "models": {
                        "gpt-x": { "reasoning": true,
                            "reasoning_options": [{ "type": "effort", "values": [null, "low", "low", 3, "", "xhigh"] }] },
                        "qwen-budget": { "reasoning": true, "limit": { "output": 32000 },
                            "reasoning_options": [{ "type": "toggle" }, { "type": "budget_tokens", "max": 32768 }] },
                        "no-reasoning": { "reasoning": false,
                            "reasoning_options": [{ "type": "toggle" }] },
                        "switch-off": { "reasoning": true, "reasoning_options": [] },
                        "unsaid": { "reasoning": true },
                        "odd": { "reasoning": "yes", "reasoning_options": { "type": "effort" } }
                    }
                }
            }"#,
        );
        let levels = |provider: &str, model: &str| {
            catalog
                .get(provider)
                .and_then(|p| p.models.iter().find(|m| m.id == model))
                .unwrap_or_else(|| panic!("{provider}/{model}"))
                .thinking
                .clone()
        };
        let some = |levels: &[&str]| Some(levels.iter().map(|l| l.to_string()).collect());

        assert_eq!(
            levels("anthropic", "claude-opus-5-5"),
            some(&["low", "medium", "high", "xhigh", "max"])
        );
        assert_eq!(
            levels("anthropic", "claude-sonnet-5"),
            some(&["low", "high"])
        );
        assert_eq!(
            levels("anthropic", "claude-haiku-4-5"),
            some(&["high", "max"])
        );
        assert_eq!(levels("anthropic", "claude-no-ceiling"), None);
        assert_eq!(levels("anthropic", "claude-3-haiku"), some(&[]));

        assert_eq!(levels("cheap", "gpt-x"), some(&["none", "low", "xhigh"]));
        assert_eq!(levels("cheap", "qwen-budget"), None);
        assert_eq!(levels("cheap", "no-reasoning"), some(&[]));
        assert_eq!(levels("cheap", "switch-off"), some(&[]));
        assert_eq!(levels("cheap", "unsaid"), None);
        assert_eq!(levels("cheap", "odd"), None);
    }

    /// models.dev leaves `api` unset for providers whose SDK hardcodes
    /// the endpoint; those are recovered from `BUILTIN_ENDPOINTS`, each
    /// with the wire format its builtin was vetted for.
    #[test]
    fn builtins_supply_endpoints_the_catalog_omits() {
        let catalog = catalog_from(
            r#"{
                "anthropic": {
                    "id": "anthropic", "name": "Anthropic",
                    "npm": "@ai-sdk/anthropic", "env": ["ANTHROPIC_API_KEY"],
                    "models": { "claude-sonnet-4": {} }
                },
                "google": {
                    "id": "google", "name": "Google",
                    "npm": "@ai-sdk/google",
                    "env": ["GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY"],
                    "models": { "gemini-2.5-pro": {} }
                }
            }"#,
        );
        let anthropic = catalog.get("anthropic").expect("anthropic is routable");
        assert_eq!(anthropic.base_url, "https://api.anthropic.com/v1");
        assert_eq!(anthropic.key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        // Its own Messages API, never the OpenAI-compatibility shim.
        assert_eq!(anthropic.wire, Wire::Anthropic);

        // Three candidate variables in the catalog, one unambiguous
        // choice from the builtin.
        let google = catalog.get("google").expect("google is routable");
        assert_eq!(google.key_env.as_deref(), Some("GEMINI_API_KEY"));
        assert_eq!(google.wire, Wire::OpenAi);
    }

    /// A full `/messages` route is trimmed to its base like
    /// `/chat/completions` is.
    #[test]
    fn a_messages_route_is_trimmed_to_its_base() {
        assert_eq!(
            base_url_of("https://api.anthropic.com/v1/messages/"),
            "https://api.anthropic.com/v1"
        );
    }

    /// A concrete `api` tracks a provider moving hosts, so it wins over
    /// the hand-written fallback rather than the other way round.
    #[test]
    fn a_concrete_api_overrides_the_builtin_endpoint() {
        let catalog = catalog_from(
            r#"{
                "openai": {
                    "id": "openai", "name": "OpenAI",
                    "api": "https://api.openai.example/v2/",
                    "npm": "@ai-sdk/openai", "env": ["OPENAI_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        let p = catalog.get("openai").expect("openai is routable");
        // Trailing slash normalized away so `url()` can't double it.
        assert_eq!(p.base_url, "https://api.openai.example/v2");
    }

    /// Everything llmman cannot reach with an API-key POST in one of its
    /// two wire formats must be absent rather than half-supported.
    #[test]
    fn unreachable_providers_are_dropped() {
        let catalog = catalog_from(
            r#"{
                "minimax": {
                    "id": "minimax", "name": "MiniMax",
                    "api": "https://api.minimax.io/anthropic/v1",
                    "npm": "@ai-sdk/anthropic", "env": ["MINIMAX_API_KEY"],
                    "models": { "minimax-m2": {} }
                },
                "amazon-bedrock": {
                    "id": "amazon-bedrock", "name": "Amazon Bedrock",
                    "npm": "@ai-sdk/amazon-bedrock",
                    "env": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"],
                    "models": { "claude": {} }
                },
                "snowflake-cortex": {
                    "id": "snowflake-cortex", "name": "Snowflake Cortex",
                    "api": "https://${SNOWFLAKE_ACCOUNT}.snowflakecomputing.com/api/v2/cortex/v1",
                    "npm": "@ai-sdk/openai-compatible",
                    "env": ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_CORTEX_PAT"],
                    "models": { "claude": {} }
                },
                "cloudflare-workers-ai": {
                    "id": "cloudflare-workers-ai", "name": "Cloudflare Workers AI",
                    "api": "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1",
                    "npm": "@ai-sdk/openai-compatible",
                    "env": ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_KEY"],
                    "models": { "llama": {} }
                },
                "github-copilot": {
                    "id": "github-copilot", "name": "GitHub Copilot",
                    "api": "https://api.githubcopilot.com",
                    "npm": "@ai-sdk/openai-compatible", "env": ["GITHUB_TOKEN"],
                    "models": { "gpt-5": {} }
                },
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider", "env": ["OPENROUTER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        // The Messages body format, but no vetted auth scheme: only the
        // `anthropic` builtin rides that wire.
        assert!(catalog.get("minimax").is_none());
        // SigV4 signing, and no endpoint at all.
        assert!(catalog.get("amazon-bedrock").is_none());
        // Per-account templated endpoint, two-variable auth.
        assert!(catalog.get("snowflake-cortex").is_none());
        assert!(catalog.get("cloudflare-workers-ai").is_none());
        // Advertises a plain bearer variable, but the real credential is
        // minted by an OAuth exchange. See LOGIN_ONLY.
        assert!(catalog.get("github-copilot").is_none());
        // The one entry llmman can actually drive, so the filter is doing
        // the dropping rather than the catalog being unusable outright.
        assert_eq!(catalog.len(), 1);
        assert!(catalog.get("openrouter").is_some());
    }

    /// A plaintext `api` is where an API key would be sent, so it is no
    /// more usable than a templated one: a builtin's own https endpoint
    /// stands in where there is one, and the provider is dropped where
    /// there isn't. In today's catalog that second case is the loopback
    /// entries, which `--provider` has no business routing to anyway.
    #[test]
    fn plaintext_endpoints_are_never_routed_to() {
        let catalog = catalog_from(
            r#"{
                "openai": {
                    "id": "openai", "name": "OpenAI",
                    "api": "http://api.openai.example/v1",
                    "npm": "@ai-sdk/openai", "env": ["OPENAI_API_KEY"],
                    "models": { "gpt-5": {} }
                },
                "lmstudio": {
                    "id": "lmstudio", "name": "LM Studio",
                    "api": "http://127.0.0.1:1234/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": ["LMSTUDIO_API_KEY"],
                    "models": { "some-model": {} }
                }
            }"#,
        );
        assert_eq!(
            catalog.get("openai").expect("openai is routable").base_url,
            "https://api.openai.com/v1"
        );
        assert!(catalog.get("lmstudio").is_none());
    }

    /// A real models.dev response, trimmed to the fields llmman reads
    /// (the per-model metadata is megabytes and none of it is used).
    /// Hand-written fixtures above pin one rule each; this one is what
    /// says the rules together produce a usable list from real data.
    const REAL_CATALOG: &[u8] = include_bytes!("../tests/fixtures/models-dev-providers.json");

    /// The filter has to be selective without being empty: a rule that
    /// accidentally excluded everything, or admitted a provider llmman
    /// cannot authenticate to, would pass every fixture above.
    #[test]
    fn the_real_catalog_yields_a_usable_provider_list() {
        let catalog = Catalog::from_json(REAL_CATALOG).expect("real catalog parses");
        assert!(
            (150..207).contains(&catalog.len()),
            "{} of 207 routable — the filter moved a lot",
            catalog.len()
        );
        for p in catalog.iter() {
            assert!(
                p.base_url.starts_with("https://"),
                "{}: {}",
                p.id,
                p.base_url
            );
            assert!(!p.base_url.ends_with('/'), "{}: {}", p.id, p.base_url);
            assert!(!p.base_url.contains("${"), "{}: {}", p.id, p.base_url);
            assert!(
                p.key_env.as_deref().is_some_and(|v| !v.is_empty()),
                "{} has no key variable",
                p.id
            );
        }

        // The providers someone actually reaches for, at the endpoints
        // each was verified to answer `POST /chat/completions` on.
        for (id, base_url) in [
            ("openai", "https://api.openai.com/v1"),
            ("anthropic", "https://api.anthropic.com/v1"),
            (
                "google",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
            ("groq", "https://api.groq.com/openai/v1"),
            ("openrouter", "https://openrouter.ai/api/v1"),
            ("perplexity", "https://api.perplexity.ai"),
        ] {
            let p = catalog.get(id).unwrap_or_else(|| panic!("{id} is dropped"));
            assert_eq!(p.base_url, base_url, "{id}");
        }

        // And the ones it must not offer, each for a different reason.
        for id in [
            "amazon-bedrock", // SigV4 signing
            "google-vertex",  // GCP service-account credentials
            "azure",          // per-account endpoint
            "lmstudio",       // loopback, and llmman's own job anyway
        ] {
            assert!(catalog.get(id).is_none(), "{id} is offered");
        }
    }

    /// Some entries give the full chat route where a base URL belongs
    /// (`bailing` does today). Appending to that yields
    /// `.../chat/completions/chat/completions`, which reaches the user as
    /// a bare 404 from the provider rather than anything llmman said.
    #[test]
    fn a_route_specific_api_is_normalized_back_to_its_base() {
        let catalog = catalog_from(
            r#"{
                "bailing": {
                    "id": "bailing", "name": "Bailing",
                    "api": "https://api.tbox.cn/api/llm/v1/chat/completions",
                    "npm": "@ai-sdk/openai-compatible", "env": ["BAILING_API_KEY"],
                    "models": { "ling-1t": {} }
                }
            }"#,
        );
        let p = catalog.get("bailing").expect("bailing is routable");
        assert_eq!(p.base_url, "https://api.tbox.cn/api/llm/v1");
        assert_eq!(
            p.url("/v1/chat/completions"),
            "https://api.tbox.cn/api/llm/v1/chat/completions"
        );

        // A trailing slash on the route form too, and a base that merely
        // ends in something similar must be left alone.
        assert_eq!(
            base_url_of("https://x.example/v1/chat/completions/"),
            "https://x.example/v1"
        );
        assert_eq!(
            base_url_of("https://x.example/completions"),
            "https://x.example/completions"
        );
    }

    /// No provider may produce a doubled route, whatever shape its `api`
    /// arrives in — the fixture is where such an entry actually shows up.
    #[test]
    fn no_real_provider_builds_a_doubled_route() {
        for p in Catalog::from_json(REAL_CATALOG).unwrap().iter() {
            let url = p.url("/v1/chat/completions");
            assert_eq!(
                url.matches("/chat/completions").count(),
                1,
                "{}: {url}",
                p.id
            );
        }
    }

    /// A body that parses but yields nothing routable is a failed
    /// refresh, not an empty catalog. `{"error":"..."}` is the shape that
    /// matters: accepting it would overwrite a good cache with nothing
    /// and memoize that, breaking `--provider` until the TTL expired.
    #[test]
    fn a_body_with_nothing_routable_is_an_error_not_an_empty_catalog() {
        for body in [
            r#"{"error":"temporarily unavailable"}"#,
            r#"{"message":"rate limited","retry_after":30}"#,
            "{}",
        ] {
            assert!(
                Catalog::from_json(body.as_bytes()).is_err(),
                "{body} was accepted as a catalog"
            );
        }
    }

    /// A stale catalog is a *failed* refresh that happened to have
    /// something to fall back on, so it must expire on the retry cooldown
    /// like any other failure. Holding it for the full TTL is how one
    /// second offline pins an out-of-date provider list for a day.
    #[test]
    fn a_stale_catalog_is_held_no_longer_than_a_failure() {
        assert_eq!(Loaded::Fresh(Catalog::default()).good_for(), CACHE_TTL);
        assert_eq!(Loaded::Stale(Catalog::default()).good_for(), RETRY_COOLDOWN);
        assert!(
            RETRY_COOLDOWN < CACHE_TTL,
            "a failed refresh outlives a good one"
        );
    }

    /// A builtin only ever supplies the endpoint models.dev omits, so one
    /// naming a provider that already has a concrete `api` upstream is
    /// dead weight nobody would notice — the entry is silently unused.
    #[test]
    fn every_builtin_is_for_a_provider_the_catalog_leaves_without_an_api() {
        let raw: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(REAL_CATALOG).expect("fixture parses");
        for b in BUILTIN_ENDPOINTS {
            let entry = raw
                .get(b.id)
                .unwrap_or_else(|| panic!("builtin {} is not in the catalog at all", b.id));
            let api = entry.get("api").and_then(|v| v.as_str()).unwrap_or("");
            assert!(
                !api.starts_with("https://"),
                "builtin {} is unused: the catalog already gives it {api}",
                b.id
            );
            let env: Vec<&str> = entry["env"]
                .as_array()
                .map(|e| e.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            assert!(
                env.contains(&b.key_env),
                "builtin {} names {}, which is not one of the catalog's {env:?}",
                b.id,
                b.key_env
            );
        }
    }

    /// One upstream entry that grows an unexpected shape must cost that
    /// provider, not the catalog — `--provider` keeps working on today's
    /// llmman against tomorrow's api.json.
    #[test]
    fn a_malformed_entry_does_not_reject_the_whole_catalog() {
        let catalog = catalog_from(
            r#"{
                "broken": { "id": "broken", "name": ["not", "a", "string"] },
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider",
                    "env": ["OPENROUTER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        assert!(catalog.get("broken").is_none());
        assert!(catalog.get("openrouter").is_some());
    }

    /// An OpenAI-compatible provider is still dropped when llmman can't
    /// tell which of its variables is the API key.
    #[test]
    fn multi_variable_auth_is_dropped_without_a_builtin() {
        let catalog = catalog_from(
            r#"{
                "databricks": {
                    "id": "databricks", "name": "Databricks",
                    "api": "https://example.cloud.databricks.com/ai-gateway/mlflow/v1",
                    "npm": "@ai-sdk/openai-compatible",
                    "env": ["DATABRICKS_HOST", "DATABRICKS_TOKEN"],
                    "models": { "dbrx": {} }
                },
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider", "env": ["OPENROUTER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        assert!(catalog.get("databricks").is_none());
        assert!(catalog.get("openrouter").is_some());
    }

    /// `url()` has to append to whatever version segment the provider
    /// already published, since that is not always `/v1`.
    #[test]
    fn url_appends_routes_to_the_published_base() {
        let p = Provider {
            id: "groq".into(),
            name: "Groq".into(),
            base_url: "https://api.groq.com/openai/v1".into(),
            key_env: Some("GROQ_API_KEY".into()),
            key_optional: false,
            wire: Wire::OpenAi,
            models: vec![],
            auth: Default::default(),
        };
        assert_eq!(
            p.url("/v1/chat/completions"),
            "https://api.groq.com/openai/v1/chat/completions"
        );
        assert_eq!(
            p.url("/v1/embeddings"),
            "https://api.groq.com/openai/v1/embeddings"
        );

        // A base with a non-`v1` version segment, and one with none at
        // all, must both come out with exactly one `/chat/completions`.
        let gemini = Provider {
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            ..p.clone()
        };
        assert_eq!(
            gemini.url("/v1/chat/completions"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        let perplexity = Provider {
            base_url: "https://api.perplexity.ai".into(),
            ..p
        };
        assert_eq!(
            perplexity.url("/v1/chat/completions"),
            "https://api.perplexity.ai/chat/completions"
        );
    }

    #[test]
    fn api_key_reads_the_providers_own_variable() {
        let p = Provider {
            id: "test".into(),
            name: "Test".into(),
            base_url: "https://example.invalid/v1".into(),
            key_env: Some("LLMMAN_TEST_PROVIDER_KEY_UNSET".into()),
            key_optional: false,
            wire: Wire::OpenAi,
            models: vec![],
            auth: Default::default(),
        };
        assert_eq!(p.api_key(), None);
    }

    /// An `export` overrides the standing answer in `llmman.conf`. The
    /// other way round would quietly spend the wrong key.
    #[test]
    fn the_environment_beats_the_config_file() {
        assert_eq!(
            resolve_key(Some("from-env".into()), Some("from-conf")),
            Some("from-env".to_string())
        );
        assert_eq!(
            resolve_key(None, Some("from-conf")),
            Some("from-conf".to_string())
        );
        assert_eq!(
            resolve_key(Some("from-env".into()), None),
            Some("from-env".to_string())
        );
        assert_eq!(resolve_key(None, None), None);
    }

    /// What is only whitespace is no key — as in the environment.
    #[test]
    fn a_config_file_key_is_trimmed_and_a_blank_one_ignored() {
        assert_eq!(
            resolve_key(None, Some("  padded  ")),
            Some("padded".to_string())
        );
        assert_eq!(resolve_key(None, Some("   ")), None);
        assert_eq!(resolve_key(None, Some("")), None);
    }

    #[test]
    fn key_hint_names_the_variable_and_the_command() {
        assert_eq!(
            key_hint("openrouter", Some("OPENROUTER_API_KEY")),
            "set OPENROUTER_API_KEY in the environment, or run \
             `llmman config set providers.openrouter.api_key <key>`"
        );
        // No variable to name: the command alone, and no dangling "or".
        assert_eq!(
            key_hint("inferencebox", None),
            "run `llmman config set providers.inferencebox.api_key <key>`"
        );
    }

    fn configured(id: &str, base_url: &str, wire: Wire) -> crate::config::ConfiguredProvider {
        crate::config::ConfiguredProvider {
            id: id.into(),
            name: id.into(),
            base_url: base_url.into(),
            wire,
            key_env: None,
        }
    }

    /// A provider `llmman.conf` defines joins the catalog as a full
    /// [`Provider`]: no models, no key demanded, plain `http` allowed —
    /// none of which a catalog entry could get away with.
    #[test]
    fn configured_providers_join_the_catalog_with_key_optional() {
        let catalog = catalog_from(
            r#"{
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider",
                    "env": ["OPENROUTER_API_KEY"],
                    "models": { "m": {} }
                }
            }"#,
        )
        .with_configured(&[
            configured("inferencebox", "http://inferencebox:8000/v1", Wire::OpenAi),
            crate::config::ConfiguredProvider {
                id: "relay".into(),
                name: "Claude relay".into(),
                base_url: "https://relay.example/v1".into(),
                wire: Wire::Anthropic,
                key_env: Some("RELAY_KEY".into()),
            },
        ]);

        assert_eq!(catalog.len(), 3);
        assert_eq!(
            catalog.ids().collect::<Vec<_>>(),
            ["inferencebox", "openrouter", "relay"]
        );

        let inferencebox = catalog.get("inferencebox").unwrap();
        assert_eq!(inferencebox.base_url, "http://inferencebox:8000/v1");
        assert_eq!(inferencebox.wire, Wire::OpenAi);
        assert!(inferencebox.key_optional);
        assert_eq!(inferencebox.key_env, None);
        assert!(inferencebox.models.is_empty());
        assert_eq!(inferencebox.api_key(), None);
        assert_eq!(
            inferencebox.url("/v1/chat/completions"),
            "http://inferencebox:8000/v1/chat/completions"
        );

        let relay = catalog.get("relay").unwrap();
        assert_eq!(relay.name, "Claude relay");
        assert_eq!(relay.wire, Wire::Anthropic);
        assert_eq!(relay.key_env.as_deref(), Some("RELAY_KEY"));
        assert!(relay.key_optional);

        // The catalog entry is as it was.
        let openrouter = catalog.get("openrouter").unwrap();
        assert!(!openrouter.key_optional);
        assert_eq!(openrouter.models.len(), 1);
    }

    /// The file is the user's deliberate word, so it wins over the
    /// catalog for the same id — the one way to point `openai` at a
    /// proxy without renaming every integration's model.
    #[test]
    fn a_configured_provider_shadows_the_catalog_entry_with_its_id() {
        let catalog = catalog_from(
            r#"{
                "openai": {
                    "id": "openai", "name": "OpenAI",
                    "npm": "@ai-sdk/openai", "env": ["OPENAI_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        )
        .with_configured(&[configured(
            "openai",
            "http://proxy.corp:4000/v1",
            Wire::OpenAi,
        )]);
        assert_eq!(catalog.len(), 1);
        let p = catalog.get("openai").unwrap();
        assert_eq!(p.base_url, "http://proxy.corp:4000/v1");
        assert!(p.key_optional);
        assert!(
            p.models.is_empty(),
            "the catalog's models are not the proxy's"
        );
    }

    /// With no models.dev at all — offline, or a first run with no cache
    /// — the configured providers are still a catalog. That is the case
    /// they exist for.
    #[test]
    fn configured_providers_stand_alone_without_the_catalog() {
        let catalog = Catalog::from_configured(&[configured(
            "inferencebox",
            "http://inferencebox:8000/v1",
            Wire::OpenAi,
        )]);
        assert_eq!(catalog.len(), 1);
        assert!(catalog.get("inferencebox").is_some());
        assert!(Catalog::from_configured(&[]).is_empty());
    }

    /// `wire = "openai"` in the file is the same spelling the daemon's
    /// API reports; anything else is a parse error, not a default.
    #[test]
    fn wire_deserializes_from_its_reported_name() {
        #[derive(Deserialize)]
        struct W {
            wire: Wire,
        }
        let parse = |s: &str| toml::from_str::<W>(&format!("wire = {s:?}")).map(|w| w.wire);
        assert_eq!(parse("openai").unwrap(), Wire::OpenAi);
        assert_eq!(parse("anthropic").unwrap(), Wire::Anthropic);
        assert!(parse("OpenAI").is_err());
        assert!(parse("ollama").is_err());
        for wire in [Wire::OpenAi, Wire::Anthropic] {
            assert_eq!(parse(wire.as_str()).unwrap(), wire);
        }
    }

    /// models.dev ships `wafer.ai`; `providers.wafer.ai` is two nested
    /// tables, so the key is TOML-quoted and then shell-quoted.
    #[test]
    fn key_hint_quotes_an_id_that_is_not_a_bare_toml_key() {
        assert_eq!(
            key_hint("wafer.ai", None),
            r#"run `llmman config set 'providers."wafer.ai".api_key' <key>`"#
        );
        assert_eq!(shell_word("it's"), r"'it'\''s'");
        assert_eq!(shell_word(""), "''");

        // Quoted or not, the key parses back to exactly the id.
        for id in ["z-ai", "wafer.ai", "it's", "a\"b"] {
            let key = format!("providers.{}.api_key", crate::config::toml_key(id));
            let parts = toml_edit::Key::parse(&key).expect("a valid dotted key");
            let parts: Vec<&str> = parts.iter().map(toml_edit::Key::get).collect();
            assert_eq!(parts, ["providers", id, "api_key"], "{key}");
        }
    }

    /// The listing has to stay short enough to read in an error message
    /// while still saying how much was elided.
    #[test]
    fn example_models_lists_a_few_and_counts_the_rest() {
        assert_eq!(
            example_models("Groq", &["a", "b"]),
            "Groq models include: a, b"
        );
        assert_eq!(
            example_models("Groq", &["a", "b", "c", "d", "e", "f", "g"]),
            "Groq models include: a, b, c, d, e, … (2 more)"
        );
        assert_eq!(example_models("Groq", &[]), "Groq lists no models");
    }

    /// An explicitly blank `--provider` asked for a hosted model and gave
    /// no id; running locally instead would pull weights nobody asked
    /// for.
    #[test]
    fn a_blank_provider_flag_is_an_error_not_an_absent_one() {
        assert_eq!(provider_flag(None).unwrap(), None);
        assert_eq!(provider_flag(Some("  openai ")).unwrap(), Some("openai"));
        assert!(provider_flag(Some("")).is_err());
        assert!(provider_flag(Some("   ")).is_err());
    }

    /// A price is carried only when llmman is sure of it; anything else
    /// is `None`, which `list --provider` prints as unknown, not free.
    #[test]
    fn cost_of_takes_both_figures_or_neither() {
        let cost = |json: &str| cost_of(&serde_json::from_str(json).unwrap());
        assert_eq!(
            cost(r#"{"input": 2.5, "output": 10}"#),
            Some(Cost::flat(2.5, 10.0))
        );
        // A genuinely free model is a price, not a missing one.
        assert_eq!(
            cost(r#"{"input": 0, "output": 0}"#),
            Some(Cost::flat(0.0, 0.0))
        );
        // Half a price, no price, and a shape llmman doesn't recognize.
        assert_eq!(cost(r#"{"input": 2.5}"#), None);
        assert_eq!(cost(r#"{"cache_read": 1}"#), None);
        assert_eq!(cost(r#"{}"#), None);
        assert_eq!(cost(r#"{"input": "2.5", "output": "10"}"#), None);
        assert_eq!(cost(r#"{"input": -1, "output": 10}"#), None);
        assert_eq!(cost(r#"[]"#), None);
    }

    /// Cache and reasoning rates are kept when published, `None` (not
    /// zero) when not.
    #[test]
    fn cost_of_keeps_the_cache_rates() {
        let cost = |json: &str| cost_of(&serde_json::from_str(json).unwrap()).unwrap();
        let sonnet = cost(
            r#"{"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75, "reasoning": 20}"#,
        );
        assert_eq!(sonnet.cache_read, Some(0.3));
        assert_eq!(sonnet.cache_write, Some(3.75));
        assert_eq!(sonnet.reasoning, Some(20.0));
        let partial = cost(r#"{"input": 2.5, "output": 10, "cache_read": "0.25"}"#);
        assert_eq!(partial, Cost::flat(2.5, 10.0));
    }

    /// `tiers` wins over `context_over_200k`, the fallback when it has
    /// nothing usable.
    #[test]
    fn cost_of_reads_context_tiers() {
        let cost = |json: &str| cost_of(&serde_json::from_str(json).unwrap()).unwrap();
        let gpt = cost(
            r#"{"input": 2.5, "output": 15, "cache_read": 0.25,
                "tiers": [{"input": 5, "output": 22.5, "cache_read": 0.5, "tier": {"type": "context", "size": 272000}}],
                "context_over_200k": {"input": 5, "output": 22.5, "cache_read": 0.5}}"#,
        );
        assert_eq!(
            gpt.tiers,
            vec![Tier {
                above: 272_000,
                price: Cost {
                    cache_read: Some(0.5),
                    ..Cost::flat(5.0, 22.5)
                },
            }]
        );
        let legacy = cost(
            r#"{"input": 3, "output": 15, "context_over_200k": {"input": 6, "output": 22.5}}"#,
        );
        assert_eq!(legacy.tiers.len(), 1);
        assert_eq!(legacy.tiers[0].above, 200_000);
        // Sorted, deduplicated, and a tier llmman can't read is skipped.
        let many = cost(
            r#"{"input": 1, "output": 2, "tiers": [
                {"input": 4, "output": 8, "tier": {"type": "context", "size": 128000}},
                {"input": 2, "output": 4, "tier": {"type": "context", "size": 32000}},
                {"input": 9, "output": 9, "tier": {"type": "context", "size": 32000}},
                {"input": 3, "output": 6, "tier": {"type": "time_of_day", "size": 64000}},
                {"input": 3, "tier": {"type": "context", "size": 64000}}]}"#,
        );
        let above: Vec<u64> = many.tiers.iter().map(|t| t.above).collect();
        assert_eq!(above, [32_000, 128_000]);
        let unusable = cost(
            r#"{"input": 3, "output": 15, "tiers": [{"input": 6, "tier": {"type": "context", "size": 1}}],
                "context_over_200k": {"input": 6, "output": 22.5}}"#,
        );
        assert_eq!(unusable.tiers[0].above, 200_000);
    }

    /// Only where the provider's own price page gives the multiple, in every
    /// tier, and only for a model that charges for cache writes.
    #[test]
    fn a_long_lived_cache_write_is_priced_for_the_providers_that_say() {
        let models = r#"{
            "tiered": { "cost": { "input": 2, "output": 10, "cache_write": 2.5, "tiers": [
                { "input": 4, "output": 15, "cache_write": 5, "tier": { "type": "context", "size": 9 } }
            ] } },
            "unwritten": { "cost": { "input": 2, "output": 10 } }
        }"#;
        let entry = |id: &str| {
            format!(
                r#""{id}": {{ "api": "https://{id}.invalid/v1", "npm": "@ai-sdk/openai-compatible",
                    "env": ["K"], "models": {models} }}"#
            )
        };
        let ids = ["anthropic", "openai", "openrouter"];
        let catalog = catalog_from(&format!("{{{}}}", ids.map(entry).join(",")));
        let long = |id: &str, model: &str| {
            let cost = catalog.model(id, model).unwrap().cost.clone().unwrap();
            let tier = cost.tiers.first().and_then(|t| t.price.cache_write_1h);
            (cost.cache_write_1h, tier)
        };
        assert_eq!(long("anthropic", "tiered"), (Some(4.0), Some(8.0)));
        assert_eq!(long("openai", "tiered"), (Some(5.0), Some(10.0)));
        assert_eq!(long("openrouter", "tiered"), (None, None));
        assert_eq!(long("anthropic", "unwritten"), (None, None));
    }

    /// From the catalog where it has them, else from the provider's page.
    #[test]
    fn modes_are_multiples_of_the_ordinary_price() {
        let models = r#"{ "m": { "cost": { "input": 5, "output": 30 }, "experimental": { "modes": {
            "flex": { "cost": { "input": 2.5, "output": 15 } },
            "odd": { "cost": { "input": 10, "output": 30 } },
            "pro": {}
        } } } }"#;
        let entry = |id: &str| {
            format!(
                r#""{id}": {{ "api": "https://{id}.invalid/v1", "npm": "@ai-sdk/openai-compatible",
                    "env": ["K"], "models": {models} }}"#
            )
        };
        let ids = ["anthropic", "openai", "deepseek"];
        let catalog = catalog_from(&format!("{{{}}}", ids.map(entry).join(",")));
        let multiple = |id: &str, mode: &str| {
            let cost = catalog.model(id, "m").unwrap().cost.as_ref().unwrap();
            cost.multiple(mode)
        };
        for id in ids {
            assert_eq!(multiple(id, "flex"), 0.5, "{id}");
            assert_eq!(multiple(id, "odd"), 1.0, "{id}");
            assert_eq!(multiple(id, "pro"), 1.0, "{id}");
        }
        assert_eq!(
            (multiple("anthropic", "fast"), multiple("openai", "fast")),
            (2.0, 1.0)
        );
        assert_eq!(
            (multiple("anthropic", "us"), multiple("openai", "us")),
            (1.1, 1.0)
        );
        assert_eq!(
            (multiple("deepseek", "peak"), multiple("openai", "peak")),
            (2.0, 1.0)
        );
        // Fireworks' `priority` is priced as such, OpenAI's as `fast`.
        for (listed, multiple) in [("priority", 1.25), ("fast", 2.0), ("flex", 1.0)] {
            let cost = Cost {
                modes: vec![(listed.to_string(), multiple)],
                ..Cost::flat(1.0, 1.0)
            };
            assert_eq!(cost.multiple("priority"), multiple, "{listed}");
        }
    }

    /// The reason `cost` is untyped: a shape llmman doesn't know costs
    /// that model its price, not the provider its routability.
    #[test]
    fn an_unrecognized_cost_shape_keeps_the_provider() {
        let catalog = catalog_from(
            r#"{
                "openrouter": {
                    "id": "openrouter", "name": "OpenRouter",
                    "api": "https://openrouter.ai/api/v1",
                    "npm": "@openrouter/ai-sdk-provider", "env": ["OPENROUTER_API_KEY"],
                    "models": {
                        "weird": { "cost": "free, actually" },
                        "fine": { "cost": { "input": 1, "output": 2 } }
                    }
                }
            }"#,
        );
        let p = catalog.get("openrouter").expect("openrouter is routable");
        assert_eq!(p.models.len(), 2);
        assert_eq!(p.models[0].id, "fine");
        assert!(p.models[1].cost.is_none());
    }

    /// A half-remembered or fat-fingered id has to come back with the
    /// real one, or a 180-entry listing has to be re-read.
    #[test]
    fn unknown_provider_error_suggests_near_matches() {
        let catalog = catalog_from(
            r#"{
                "togetherai": {
                    "id": "togetherai", "name": "Together",
                    "api": "https://api.together.xyz/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": ["TOGETHER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        // A shortened id, caught by the substring pass.
        let short = unknown_provider_error("together", &catalog).to_string();
        assert!(short.contains("unknown provider \"together\""), "{short}");
        assert!(short.contains("Did you mean: togetherai?"), "{short}");
        assert!(short.contains("llmman providers"), "{short}");

        // A dropped character, which only the distance pass catches.
        let typo = unknown_provider_error("togethr", &catalog).to_string();
        assert!(typo.contains("Did you mean: togetherai?"), "{typo}");

        // Nothing close: still name the command that lists them all,
        // without inventing a suggestion.
        let far = unknown_provider_error("nope", &catalog).to_string();
        assert!(!far.contains("Did you mean"), "{far}");
        assert!(far.contains("llmman providers"), "{far}");
    }

    /// An id from a request body can be megabytes long (see
    /// `resolve_remote_target` in cmd::serve). Scanning the catalog
    /// against it — let alone a distance matrix per entry — buys nothing:
    /// it cannot match either pass.
    #[test]
    fn an_absurdly_long_id_is_reported_without_a_suggestion_pass() {
        let catalog = catalog_from(
            r#"{
                "togetherai": {
                    "id": "togetherai", "name": "Together",
                    "api": "https://api.together.xyz/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": ["TOGETHER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        // Absurdly long, and *padding a real id* so the assertion below
        // actually pins the length guard: `needle.contains(id)` would
        // match without it, so "Did you mean" appearing is exactly the
        // signal that the search was not skipped. A plain run of "z"
        // returns no suggestion either way and would pass regardless.
        //
        // No wall-clock budget: the previous one measured this test's own
        // multi-megabyte `{:?}` formatting and `contains` scans on a
        // shared CI runner more than anything in `suggestions`.
        let huge = format!("togetherai{}", "z".repeat(64 * 1024));
        let error = unknown_provider_error(&huge, &catalog).to_string();
        assert!(!error.contains("Did you mean"), "suggested for a huge id");
        assert!(error.contains("llmman providers"));
    }

    /// The exact threshold, pinned deterministically — what the test
    /// above used to approximate with a timer. `suggestions` short-
    /// circuits on length because `edit_distance` over every catalog id
    /// is superlinear in a caller-supplied one.
    #[test]
    fn suggestions_are_skipped_just_above_the_length_limit() {
        let catalog = catalog_from(
            r#"{
                "togetherai": {
                    "id": "togetherai", "name": "Together",
                    "api": "https://api.together.xyz/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": ["TOGETHER_API_KEY"],
                    "models": { "gpt-5": {} }
                }
            }"#,
        );
        // Both of these contain a real id, so both would be suggested if
        // the guard were gone; only the length distinguishes them.
        let pad = |len: usize| format!("togetherai{}", "z".repeat(len - "togetherai".len()));

        assert_eq!(
            suggestions(&pad(MAX_SUGGESTION_LEN), &catalog),
            vec!["togetherai"],
            "an id at exactly the limit was not searched"
        );
        assert!(
            suggestions(&pad(MAX_SUGGESTION_LEN + 1), &catalog).is_empty(),
            "one byte over the limit was still searched"
        );
    }

    // -----------------------------------------------------------------
    // Templated URLs, logins and credentials
    // -----------------------------------------------------------------

    fn catalog_with_vars(json: &str, vars: &[(&str, &str)], logins: bool) -> Catalog {
        let vars: Vec<(String, String)> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let lookup =
            move |_: &str, name: &str| vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        Catalog::from_json_with(json.as_bytes(), &Sources::with_vars(&lookup, logins))
            .expect("fixture parses")
    }

    #[test]
    fn gmicloud_reads_the_key_variable_its_own_docs_name() {
        const GMI: &str = r#"{
            "gmicloud": {
                "id": "gmicloud", "name": "GMI Cloud",
                "api": "https://api.gmi-serving.com/v1",
                "npm": "@ai-sdk/openai-compatible", "env": ["GMICLOUD_API_KEY"],
                "models": { "deepseek-ai/DeepSeek-V4-Pro": {} }
            },
            "other": {
                "id": "other", "name": "Other",
                "api": "https://other.example/v1",
                "npm": "@ai-sdk/openai-compatible", "env": ["OTHER_API_KEY"],
                "models": { "m": {} }
            }
        }"#;
        let key_env = |vars: &[(&str, &str)], id: &str| {
            catalog_with_vars(GMI, vars, false)
                .get(id)
                .and_then(|p| p.key_env.clone())
        };
        let gmi = ("GMI_API_KEY", "k1");
        let catalog = ("GMICLOUD_API_KEY", "k2");
        for (vars, expected) in [
            (&[gmi][..], "GMI_API_KEY"),
            (&[gmi, catalog][..], "GMICLOUD_API_KEY"),
            (&[gmi, ("GMICLOUD_API_KEY", " ")][..], "GMI_API_KEY"),
            (&[catalog][..], "GMICLOUD_API_KEY"),
            (&[][..], "GMICLOUD_API_KEY"),
        ] {
            assert_eq!(
                key_env(vars, "gmicloud").as_deref(),
                Some(expected),
                "{vars:?}"
            );
        }
        assert_eq!(key_env(&[gmi], "other").as_deref(), Some("OTHER_API_KEY"));
    }

    const TEMPLATED: &str = r#"{
        "openrouter": {
            "id": "openrouter", "name": "OpenRouter",
            "api": "https://openrouter.ai/api/v1",
            "npm": "@openrouter/ai-sdk-provider", "env": ["OPENROUTER_API_KEY"],
            "models": { "gpt-5": {} }
        },
        "cloudflare-workers-ai": {
            "id": "cloudflare-workers-ai", "name": "Cloudflare Workers AI",
            "api": "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1",
            "npm": "@ai-sdk/openai-compatible",
            "env": ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_KEY"],
            "models": { "llama": {} }
        },
        "snowflake-cortex": {
            "id": "snowflake-cortex", "name": "Snowflake Cortex",
            "api": "https://${SNOWFLAKE_ACCOUNT}.snowflakecomputing.com/api/v2/cortex/v1",
            "npm": "@ai-sdk/openai-compatible",
            "env": ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_CORTEX_PAT"],
            "models": { "claude": {} }
        },
        "databricks": {
            "id": "databricks", "name": "Databricks",
            "api": "https://${DATABRICKS_HOST}/ai-gateway/mlflow/v1",
            "npm": "@ai-sdk/openai-compatible",
            "env": ["DATABRICKS_HOST", "DATABRICKS_TOKEN"],
            "models": { "dbrx": {} }
        },
        "neon": {
            "id": "neon", "name": "Neon",
            "api": "${NEON_AI_GATEWAY_BASE_URL}/v1",
            "npm": "@ai-sdk/openai-compatible",
            "env": ["NEON_AI_GATEWAY_BASE_URL", "NEON_AI_GATEWAY_TOKEN"],
            "models": { "m": {} }
        },
        "amazon-bedrock": {
            "id": "amazon-bedrock", "name": "Amazon Bedrock",
            "npm": "@ai-sdk/amazon-bedrock",
            "env": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"],
            "models": { "claude": {} }
        },
        "google-vertex": {
            "id": "google-vertex", "name": "Vertex",
            "npm": "@ai-sdk/google-vertex",
            "env": ["GOOGLE_VERTEX_PROJECT", "GOOGLE_VERTEX_LOCATION"],
            "models": { "gemini": {} }
        }
    }"#;

    /// What blocked these was a `${VAR}` and a second `env` entry that
    /// only locates the account. With the variables, they route.
    #[test]
    fn templated_providers_are_offered_when_their_variables_resolve() {
        let vars = [
            ("CLOUDFLARE_ACCOUNT_ID", "0af3"),
            ("SNOWFLAKE_ACCOUNT", "myorg-acct"),
            ("DATABRICKS_HOST", "https://adb-1.azuredatabricks.net/"),
            ("NEON_AI_GATEWAY_BASE_URL", "https://gw.example.com"),
        ];
        let catalog = catalog_with_vars(TEMPLATED, &vars, false);
        let get = |id: &str| {
            catalog
                .get(id)
                .unwrap_or_else(|| panic!("{id} is routable"))
        };
        assert_eq!(
            get("cloudflare-workers-ai").base_url,
            "https://api.cloudflare.com/client/v4/accounts/0af3/ai/v1"
        );
        assert_eq!(
            get("cloudflare-workers-ai").key_env.as_deref(),
            Some("CLOUDFLARE_API_KEY"),
            "the account id locates; the other variable is the key"
        );
        assert_eq!(
            get("snowflake-cortex").base_url,
            "https://myorg-acct.snowflakecomputing.com/api/v2/cortex/v1"
        );
        assert_eq!(
            get("snowflake-cortex").key_env.as_deref(),
            Some("SNOWFLAKE_CORTEX_PAT")
        );
        assert_eq!(
            get("databricks").base_url,
            "https://adb-1.azuredatabricks.net/ai-gateway/mlflow/v1"
        );
        assert_eq!(
            get("databricks").key_env.as_deref(),
            Some("DATABRICKS_TOKEN")
        );
        assert_eq!(get("neon").base_url, "https://gw.example.com/v1");
        assert_eq!(
            get("neon").key_env.as_deref(),
            Some("NEON_AI_GATEWAY_TOKEN")
        );
        // Request signing and GCP credentials are still not an API key.
        assert!(catalog.get("amazon-bedrock").is_none());
        assert!(catalog.get("google-vertex").is_none());
        assert_eq!(catalog.len(), 5);

        // Without the variables, as before: absent.
        let bare = catalog_with_vars(TEMPLATED, &[], false);
        assert_eq!(bare.ids().collect::<Vec<_>>(), ["openrouter"]);
        // One missing drops only its provider.
        let some = catalog_with_vars(TEMPLATED, &vars[..1], false);
        assert_eq!(
            some.ids().collect::<Vec<_>>(),
            ["cloudflare-workers-ai", "openrouter"]
        );
    }

    /// A value that would change which host receives the key is a reason
    /// to drop the provider, not to interpolate it.
    #[test]
    fn a_variable_that_would_redirect_the_key_drops_the_provider() {
        for (var, value) in [
            ("CLOUDFLARE_ACCOUNT_ID", "../../evil"),
            ("CLOUDFLARE_ACCOUNT_ID", "a/b"),
            ("SNOWFLAKE_ACCOUNT", "evil.example/"),
            ("SNOWFLAKE_ACCOUNT", "x@evil.example"),
            ("DATABRICKS_HOST", "evil.example/x?y"),
            ("NEON_AI_GATEWAY_BASE_URL", "http://gw.example.com"),
        ] {
            let catalog = catalog_with_vars(TEMPLATED, &[(var, value)], false);
            assert_eq!(
                catalog.ids().collect::<Vec<_>>(),
                ["openrouter"],
                "{var}={value} was accepted"
            );
        }
    }

    #[test]
    fn perplexity_requests_name_the_integration() {
        let catalog = catalog_from(
            r#"{"perplexity": {"id": "perplexity", "name": "Perplexity",
                "env": ["PERPLEXITY_API_KEY"], "models": {"sonar": {}}},
            "perplexity-agent": {"id": "perplexity-agent", "name": "Perplexity Agent",
                "api": "https://api.perplexity.ai/v1", "npm": "@ai-sdk/openai",
                "env": ["PERPLEXITY_API_KEY"], "models": {"sonar": {}}}}"#,
        );
        for id in ["perplexity", "perplexity-agent"] {
            let provider = catalog.get(id).expect("routable");
            assert_eq!(
                provider.auth.headers,
                vec![("X-Pplx-Integration".to_string(), "llmman".to_string())],
                "{id}"
            );
        }
    }

    #[test]
    fn azure_takes_its_key_in_api_key_and_a_version_in_the_query() {
        let json = r#"{"openrouter": {
            "id": "openrouter", "name": "OpenRouter",
            "api": "https://openrouter.ai/api/v1",
            "npm": "@openrouter/ai-sdk-provider", "env": ["OPENROUTER_API_KEY"],
            "models": { "gpt-5": {} }
        }, "azure": {
            "id": "azure", "name": "Azure", "npm": "@ai-sdk/azure",
            "env": ["AZURE_RESOURCE_NAME", "AZURE_API_KEY"],
            "models": { "gpt-5": {} }
        }}"#;
        let catalog = catalog_with_vars(json, &[("AZURE_RESOURCE_NAME", "my-resource")], false);
        let azure = catalog.get("azure").expect("azure is routable");
        assert_eq!(
            azure.base_url,
            "https://my-resource.openai.azure.com/openai/v1"
        );
        assert_eq!(azure.key_env.as_deref(), Some("AZURE_API_KEY"));
        assert_eq!(azure.wire, Wire::OpenAi);
        assert_eq!(
            azure.auth.scheme,
            crate::authscheme::Scheme::Header("api-key".into())
        );
        assert_eq!(
            azure.auth.query,
            vec![("api-version".to_string(), "v1".to_string())]
        );
        assert!(catalog_with_vars(json, &[], false).get("azure").is_none());
        // Not a hostname.
        assert!(
            catalog_with_vars(json, &[("AZURE_RESOURCE_NAME", "a.evil.com/")], false)
                .get("azure")
                .is_none()
        );
    }

    const SUBSCRIPTIONS: &str = r#"{
        "openai": {"id": "openai", "name": "OpenAI", "npm": "@ai-sdk/openai",
            "env": ["OPENAI_API_KEY"],
            "models": {"gpt-5": {"cost": {"input": 1.0, "output": 2.0}}}},
        "xai": {"id": "xai", "name": "xAI", "npm": "@ai-sdk/xai",
            "env": ["XAI_API_KEY"],
            "models": {"grok-4": {"cost": {"input": 1.0, "output": 2.0}}}},
        "github-copilot": {"id": "github-copilot", "name": "GitHub Copilot",
            "api": "https://api.githubcopilot.com",
            "npm": "@ai-sdk/openai-compatible", "env": ["GITHUB_TOKEN"],
            "models": {"gpt-5": {}}}
    }"#;

    #[test]
    fn subscription_providers_exist_only_where_a_login_can_drive_them() {
        let without = catalog_with_vars(SUBSCRIPTIONS, &[], false);
        assert_eq!(without.ids().collect::<Vec<_>>(), ["openai", "xai"]);

        let with = catalog_with_vars(SUBSCRIPTIONS, &[], true);
        let chatgpt = with
            .get("openai-chatgpt")
            .expect("the ChatGPT subscription");
        assert_eq!(chatgpt.base_url, "https://chatgpt.com/backend-api/codex");
        assert_eq!(chatgpt.key_env, None);
        assert!(!chatgpt.key_optional);
        // The API's models, but not the API's prices.
        assert_eq!(
            chatgpt
                .models
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>(),
            ["gpt-5"]
        );
        assert!(chatgpt.models.iter().all(|m| m.cost.is_none()));
        assert!(with.get("openai").unwrap().models[0].cost.is_some());

        let grok = with
            .get("xai-supergrok")
            .expect("the SuperGrok subscription");
        assert_eq!(grok.base_url, "https://cli-chat-proxy.grok.com/v1");
        assert!(grok.models.iter().all(|m| m.cost.is_none()));

        // Docker's gateway takes the login alone, and lists its own models.
        let docker = with.get("docker").expect("Docker AI Models");
        assert_eq!(docker.base_url, "https://inference.docker.com/v1");
        assert_eq!(
            (docker.key_env.as_deref(), docker.key_optional),
            (None, false)
        );
        assert!(docker.lists_models_itself() && !chatgpt.lists_models_itself());
        assert!(!with.lacks_model("docker", "zai-org/glm-5.3"));

        // Copilot reads the variable its own CLI does, and sends its headers.
        let copilot = with.get("github-copilot").expect("copilot with a login");
        assert_eq!(copilot.key_env.as_deref(), Some("COPILOT_GITHUB_TOKEN"));
        let names: Vec<_> = copilot
            .auth
            .headers
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert!(names.contains(&"copilot-integration-id") && names.contains(&"editor-version"));
        // The default catalog (no logins, no variables) is unchanged.
        assert!(Catalog::from_json(SUBSCRIPTIONS.as_bytes())
            .unwrap()
            .get("openai-chatgpt")
            .is_none());
    }

    #[test]
    fn a_missing_credential_points_at_the_login_for_a_provider_that_has_one() {
        assert_eq!(
            key_hint("openai-chatgpt", None),
            "run `llmman login --provider openai-chatgpt`"
        );
        // A provider with a variable keeps its hint exactly.
        assert_eq!(
            key_hint("openrouter", Some("OPENROUTER_API_KEY")),
            "set OPENROUTER_API_KEY in the environment, or run \
             `llmman config set providers.openrouter.api_key <key>`"
        );
    }

    #[test]
    fn llmman_conf_overlays_a_catalog_providers_auth() {
        let _fx = crate::config::CredentialsFixture::new();
        // No `llmman.conf` in tests: `with_configured` with nothing changes
        // nothing, and the built-in auth stays.
        let catalog = catalog_with_vars(SUBSCRIPTIONS, &[], true).with_configured(&[]);
        assert!(!catalog
            .get("github-copilot")
            .unwrap()
            .auth
            .headers
            .is_empty());
        assert_eq!(
            catalog.get("openai").unwrap().auth,
            crate::authscheme::Auth::default()
        );
    }

    fn provider_for(id: &str, base_url: &str, key_env: Option<&str>) -> Provider {
        Provider {
            id: id.into(),
            name: id.into(),
            base_url: base_url.into(),
            key_env: key_env.map(str::to_string),
            wire: Wire::OpenAi,
            key_optional: false,
            models: vec![],
            auth: Default::default(),
        }
    }

    fn oauth_login(flow: &str, access: &str) -> crate::credentials::Credential {
        crate::credentials::Credential::OAuth(crate::credentials::OAuth {
            flow: flow.into(),
            access: access.into(),
            refresh: "r".into(),
            expires_ms: crate::credentials::now_ms() + 3_600_000,
            metadata: Default::default(),
        })
    }

    /// Environment variable, then a stored credential, then `llmman.conf`:
    /// each one shadows the next, and `key_for` — what a client process
    /// sends per request — never sends a `llmman.conf` key a login outranks.
    #[cfg(unix)]
    #[test]
    fn credentials_are_chosen_env_then_stored_then_conf() {
        use std::os::unix::fs::PermissionsExt as _;
        let _keys = crate::config::PROVIDER_KEYS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fx = crate::config::CredentialsFixture::new();
        let dir = fx.store.path().parent().unwrap().to_path_buf();
        let conf = dir.join("llmman.conf");
        std::fs::write(&conf, "[providers.prec-test]\napi_key = \"sk-conf\"\n").unwrap();
        std::fs::set_permissions(&conf, std::fs::Permissions::from_mode(0o600)).unwrap();
        *crate::config::TEST_PROVIDER_FILES.lock().unwrap() = vec![conf];
        crate::config::reload_provider_keys().unwrap();

        let var = "LLMMAN_TEST_PRECEDENCE_KEY";
        let p = provider_for("prec-test", "https://api.example.test/v1", Some(var));
        let spend = |p: &Provider| {
            p.credential()
                .unwrap()
                .map(|c| (c.secret.expose().to_string(), c.kind))
        };

        // llmman.conf alone: as it has always been.
        std::env::remove_var(var);
        assert_eq!(spend(&p), Some(("sk-conf".into(), "config")));
        assert_eq!(p.api_key().as_deref(), Some("sk-conf"));
        assert_eq!(p.credential_status().map(|s| s.kind), Some("config"));

        // A stored login outranks the file…
        fx.store
            .put(
                "prec-test",
                crate::credentials::Credential::ApiKey {
                    key: "sk-stored".into(),
                    flow: None,
                },
            )
            .unwrap();
        assert_eq!(spend(&p), Some(("sk-stored".into(), "api_key")));
        assert_eq!(p.credential_status().map(|s| s.kind), Some("api_key"));
        // …and a client process does not send the file's key past it.
        assert_eq!(p.api_key(), None);
        assert!(p.has_credential());

        // The environment outranks both.
        std::env::set_var(var, "sk-env");
        assert_eq!(spend(&p), Some(("sk-env".into(), "env")));
        assert_eq!(p.api_key().as_deref(), Some("sk-env"));
        std::env::remove_var(var);

        // Logging out falls back to the file.
        fx.store.remove("prec-test").unwrap();
        assert_eq!(spend(&p), Some(("sk-conf".into(), "config")));

        crate::config::TEST_PROVIDER_FILES.lock().unwrap().clear();
        crate::config::reload_provider_keys().unwrap();
        assert_eq!(spend(&p), None);
        assert!(!p.has_credential());
        assert_eq!(p.credential_status(), None);
    }

    /// A token that cannot be renewed is not "a key": the provider counts
    /// as having none, and spending it is an error that says to log in.
    #[test]
    fn a_lapsed_token_is_not_a_credential_and_says_to_log_in() {
        let fx = crate::config::CredentialsFixture::new();
        let p = provider_for("anthropic", "https://api.anthropic.com/v1", None);
        fx.store
            .put(
                "anthropic",
                crate::credentials::Credential::Token {
                    token: "sk-ant-oat01-x".into(),
                    expires_ms: Some(1),
                    flow: Some(crate::logins::FLOW_SETUP_TOKEN.into()),
                },
            )
            .unwrap();
        assert_eq!(p.credential_status().map(|s| s.state), Some("expired"));
        assert!(!p.has_credential());
        let err = p.credential().unwrap_err();
        assert!(err.is::<crate::credentials::ReloginRequired>(), "{err:#}");
        assert!(
            err.to_string()
                .contains("llmman login --provider anthropic"),
            "{err}"
        );
    }

    /// The subscription token goes to its own host, however the provider
    /// came to point elsewhere.
    #[test]
    fn a_login_is_refused_for_a_base_url_that_is_not_its_hosts() {
        let fx = crate::config::CredentialsFixture::new();
        fx.store
            .put(
                "openai-chatgpt",
                oauth_login(crate::logins::FLOW_CHATGPT, "at-secret"),
            )
            .unwrap();
        let own = provider_for(
            "openai-chatgpt",
            "https://chatgpt.com/backend-api/codex",
            None,
        );
        let got = own.credential().unwrap().unwrap();
        assert_eq!(got.secret.expose(), "at-secret");
        assert_eq!(got.style, crate::credentials::Style::Bearer);

        for elsewhere in [
            "https://chatgpt.com.evil.example/backend-api/codex",
            "http://chatgpt.com/backend-api/codex",
            "https://api.openai.com/v1",
            "http://127.0.0.1:9/v1",
        ] {
            let moved = provider_for("openai-chatgpt", elsewhere, None);
            let err = moved.credential().unwrap_err();
            assert!(
                err.to_string().contains("only sent to its own https host"),
                "{err:#}"
            );
            assert!(!format!("{err:#}").contains("at-secret"));
        }
        // A key someone pasted has no such restriction: it is theirs to point.
        fx.store
            .put(
                "local",
                crate::credentials::Credential::ApiKey {
                    key: "k".into(),
                    flow: None,
                },
            )
            .unwrap();
        provider_for("local", "http://127.0.0.1:9/v1", None)
            .credential()
            .unwrap()
            .unwrap();
    }

    /// Copilot's API host is whatever `copilot_internal/user` said at login,
    /// but only if it is GitHub's.
    #[test]
    fn copilot_goes_to_the_endpoint_its_login_learned() {
        let fx = crate::config::CredentialsFixture::new();
        let mut login = oauth_login(crate::logins::FLOW_COPILOT, "gho");
        if let crate::credentials::Credential::OAuth(o) = &mut login {
            o.expires_ms = 0;
            o.metadata.insert(
                "api_endpoint".into(),
                "https://api.individual.githubcopilot.com".into(),
            );
        }
        fx.store.put("github-copilot", login).unwrap();
        let p = provider_for("github-copilot", "https://api.githubcopilot.com", None);
        let got = p.credential().unwrap().unwrap();
        assert_eq!(
            p.base_url_for(&got),
            "https://api.individual.githubcopilot.com"
        );

        // A hand-edited store pointing it elsewhere is ignored, not obeyed.
        let mut login = oauth_login(crate::logins::FLOW_COPILOT, "gho");
        if let crate::credentials::Credential::OAuth(o) = &mut login {
            o.expires_ms = 0;
            o.metadata
                .insert("api_endpoint".into(), "https://evil.example".into());
        }
        fx.store.put("github-copilot", login).unwrap();
        let got = p.credential().unwrap().unwrap();
        assert_eq!(p.base_url_for(&got), "https://api.githubcopilot.com");
    }

    // -----------------------------------------------------------------
    // Cloud providers and their chains
    // -----------------------------------------------------------------

    const CLOUD: &str = r#"{
        "openrouter": {"name": "OpenRouter", "npm": "@openrouter/ai-sdk-provider",
            "api": "https://openrouter.ai/api/v1", "env": ["OPENROUTER_API_KEY"], "models": {}},
        "amazon-bedrock": {"name": "Amazon Bedrock", "npm": "@ai-sdk/amazon-bedrock",
            "env": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "AWS_BEARER_TOKEN_BEDROCK"],
            "models": {
                "openai.gpt-oss-120b-1:0": {"cost": {"input": 0.15, "output": 0.6}},
                "xai.grok-4": {},
                "anthropic.claude-sonnet-4-20250514-v1:0": {},
                "amazon.nova-pro-v1:0": {}
            }},
        "google-vertex": {"name": "Vertex", "npm": "@ai-sdk/google-vertex",
            "env": ["GOOGLE_VERTEX_PROJECT", "GOOGLE_VERTEX_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS"],
            "models": {
                "gemini-2.5-flash": {},
                "claude-sonnet-4@20250514": {},
                "mistral-medium-3": {},
                "meta/llama-4-scout-17b-16e-instruct-maas": {}
            }}
    }"#;

    #[test]
    fn bedrock_and_vertex_are_offered_where_their_endpoint_can_be_named() {
        let ids = |c: &Catalog| c.ids().map(str::to_string).collect::<Vec<_>>();
        // Never without logins on: a fixture means the same everywhere.
        let off = catalog_with_vars(
            CLOUD,
            &[
                ("AWS_REGION", "eu-west-1"),
                ("GOOGLE_VERTEX_PROJECT", "p-1"),
            ],
            false,
        );
        assert_eq!(ids(&off), ["openrouter"]);

        let catalog = catalog_with_vars(
            CLOUD,
            &[
                ("AWS_REGION", "eu-west-1"),
                ("GOOGLE_VERTEX_PROJECT", "p-1"),
                ("GOOGLE_VERTEX_LOCATION", "us-central1"),
            ],
            true,
        );
        let bedrock = catalog.get("amazon-bedrock").expect("bedrock");
        assert_eq!(
            bedrock.base_url,
            "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"
        );
        assert_eq!(bedrock.wire, Wire::OpenAi);
        // The bearer token is its key; the SigV4 chain stands behind it.
        assert_eq!(bedrock.key_env.as_deref(), Some("AWS_BEARER_TOKEN_BEDROCK"));
        let served: Vec<&str> = bedrock.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(served, ["openai.gpt-oss-120b-1:0", "xai.grok-4"]);
        assert!(bedrock.models[0].cost.is_some());

        let vertex = catalog.get("google-vertex").expect("vertex");
        assert_eq!(
            vertex.base_url,
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p-1/locations/us-central1/endpoints/openapi"
        );
        assert_eq!(vertex.key_env, None, "express-mode keys do not work here");
        let served: Vec<&str> = vertex.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            served,
            [
                "gemini-2.5-flash",
                "meta/llama-4-scout-17b-16e-instruct-maas"
            ]
        );
        assert_eq!(
            vertex.wire_model("gemini-2.5-flash"),
            "google/gemini-2.5-flash"
        );
        assert_eq!(
            vertex.wire_model("meta/llama-4-scout-17b-16e-instruct-maas"),
            "meta/llama-4-scout-17b-16e-instruct-maas"
        );
        assert_eq!(
            bedrock.wire_model("openai.gpt-oss-120b-1:0"),
            "openai.gpt-oss-120b-1:0"
        );

        // Vertex without a project is absent, Bedrock without a region uses
        // the default; the global location has the plain host.
        let bare = catalog_with_vars(CLOUD, &[], true);
        assert!(bare.get("google-vertex").is_none());
        assert_eq!(
            bare.get("amazon-bedrock").unwrap().base_url,
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
        );
        let global = catalog_with_vars(CLOUD, &[("GCP_PROJECT", "p-2")], true);
        assert_eq!(
            global.get("google-vertex").unwrap().base_url,
            "https://aiplatform.googleapis.com/v1/projects/p-2/locations/global/endpoints/openapi"
        );
        // A value that would move the request is no region or project.
        let hostile = catalog_with_vars(
            CLOUD,
            &[
                ("AWS_REGION", "x.evil.com/"),
                ("GOOGLE_VERTEX_PROJECT", "a/../b"),
            ],
            true,
        );
        assert!(hostile.get("google-vertex").is_none());
        assert!(hostile
            .get("amazon-bedrock")
            .unwrap()
            .base_url
            .contains("us-east-1"));
    }

    fn token_provider(id: &str) -> Provider {
        Provider {
            id: id.into(),
            name: id.into(),
            base_url: "https://gw.example/v1".into(),
            key_env: None,
            wire: Wire::OpenAi,
            key_optional: false,
            models: Vec::new(),
            auth: crate::authscheme::Auth::default(),
        }
    }

    /// A stored token service stands behind a provider: its status says so
    /// without a secret or a request, and a request resolves a bearer from
    /// it.
    #[test]
    fn a_stored_token_service_is_a_providers_credential() {
        use crate::chains::Chain;
        use crate::credentials::Credential;
        use crate::tokensvc::TokenService;
        let fx = crate::config::CredentialsFixture::new();
        let server = crate::testserver::server();
        server.fake.on(
            "/prov-token",
            vec![(
                200,
                serde_json::json!({"access_token": "minted-1", "expires_in": 3600}),
            )],
        );
        let provider = token_provider("provider-chain-1");
        assert_eq!(provider.credential_status(), None);
        assert!(!provider.has_credential());
        fx.store
            .put(
                "provider-chain-1",
                Credential::Chain(Chain::Token(TokenService {
                    token_url: Some(format!("{}/prov-token", server.origin)),
                    client_id: Some("c".into()),
                    client_secret: Some("provider-secret".into()),
                    ..TokenService::default()
                })),
            )
            .unwrap();
        let status = provider.credential_status().unwrap();
        assert_eq!((status.kind, status.state), ("client_credentials", "ready"));
        assert!(provider.has_credential());
        assert!(
            server.fake.hits("/prov-token").is_empty(),
            "status asks nobody"
        );
        assert!(!serde_json::to_string(&status)
            .unwrap()
            .contains("provider-secret"));
        // The daemon holds it: a client keeps no key of its own for it.
        assert_eq!(key_for("provider-chain-1", None), None);

        let got = provider.credential().unwrap().unwrap();
        assert_eq!(got.secret.expose(), "minted-1");
        assert_eq!(got.kind, "client_credentials");
        assert_eq!(got.style, crate::credentials::Style::Bearer);
        provider.credential().unwrap();
        assert_eq!(
            server.fake.hits("/prov-token").len(),
            1,
            "the token is cached"
        );

        // A key in the store, or the provider's variable, still comes first.
        fx.store
            .put(
                "provider-chain-1",
                Credential::ApiKey {
                    key: "sk-first".into(),
                    flow: None,
                },
            )
            .unwrap();
        assert_eq!(
            provider.credential().unwrap().unwrap().secret.expose(),
            "sk-first"
        );
    }

    /// A chain with nothing set up is no credential: the ordinary "no key"
    /// answer, not a request to anywhere.
    #[test]
    fn a_chain_with_nothing_to_go_on_is_no_credential() {
        let _fx = crate::config::CredentialsFixture::new();
        // watsonx's profile reads WATSONX_API_KEY; unset, it is not configured.
        if std::env::var_os("WATSONX_API_KEY").is_none() {
            let provider = token_provider("watsonx");
            assert_eq!(provider.credential_status(), None);
            assert!(provider.credential().unwrap().is_none());
        }
    }

    #[test]
    fn a_stored_aws_selection_shows_as_a_signing_credential() {
        use crate::chains::Chain;
        use crate::credentials::Credential;
        let fx = crate::config::CredentialsFixture::new();
        fx.store
            .put(
                "amazon-bedrock",
                Credential::Chain(Chain::Aws(crate::aws::AwsChain {
                    profile: Some("work".into()),
                    ..Default::default()
                })),
            )
            .unwrap();
        let provider = token_provider("amazon-bedrock");
        let status = provider.credential_status().unwrap();
        assert_eq!((status.kind, status.state), ("aws_sigv4", "ready"));
        assert!(provider.has_credential());
    }
}

#[cfg(test)]
mod layers {
    use super::*;

    fn base() -> Catalog {
        let json = br#"{
            "groq": {
                "name": "Groq", "api": "https://api.groq.com/openai/v1",
                "npm": "@ai-sdk/openai-compatible", "env": ["GROQ_API_KEY"],
                "models": {
                    "b": { "cost": { "input": 1.0, "output": 2.0 }, "limit": { "context": 1000, "output": 100 } },
                    "d": {}
                }
            }
        }"#;
        Catalog::from_json_with(json, &Sources::with_vars(&|_, _| None, false)).unwrap()
    }

    #[test]
    fn a_provider_added_in_code_replaces_one_of_the_same_id() {
        let mut mine = Provider::new("groq", "http://proxy.test/v1//", Wire::OpenAi);
        mine.models = vec![Model::new("z"), Model::new("a")];
        let catalog = base().with_provider(mine);
        let groq = catalog.get("groq").unwrap();
        assert_eq!(groq.base_url, "http://proxy.test/v1");
        assert!(groq.key_optional);
        let ids: Vec<&str> = groq.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["a", "z"]);
        assert_eq!(catalog.len(), 1);
    }

    #[test]
    fn model_facts_replace_field_by_field_and_add_what_is_missing() {
        let catalog = base()
            .with_model_facts(
                "groq",
                "b",
                ModelFacts {
                    max_output: Some(50),
                    thinking: Some(vec!["low".into()]),
                    ..ModelFacts::default()
                },
            )
            .unwrap()
            .with_model_facts(
                "groq",
                "c",
                ModelFacts {
                    caps: Some(Caps {
                        vision: true,
                        ..Caps::default()
                    }),
                    ..ModelFacts::default()
                },
            )
            .unwrap();
        let b = catalog.model("groq", "b").unwrap();
        assert_eq!(b.max_output, Some(50));
        assert_eq!(b.max_context, Some(1000));
        assert_eq!(b.cost, Some(Cost::flat(1.0, 2.0)));
        assert_eq!(b.thinking, Some(vec!["low".to_string()]));
        // A model the catalog lacked is added in order, known by its facts.
        let ids: Vec<&str> = catalog
            .get("groq")
            .unwrap()
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect();
        assert_eq!(ids, ["b", "c", "d"]);
        assert!(catalog.model("groq", "c").unwrap().caps.vision);
        assert!(catalog.model("groq", "nope").is_none());
        assert!(catalog.model("nope", "b").is_none());
    }

    #[test]
    fn model_facts_for_an_unknown_provider_are_an_error() {
        let error = match base().with_model_facts("nope", "m", ModelFacts::default()) {
            Ok(_) => panic!("an unknown provider takes no facts"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("nope"), "{error}");
    }

    #[test]
    fn a_model_known_by_id_alone_is_a_chat_model_unless_its_id_says_otherwise() {
        assert!(Model::new("some-chat-model").caps.chat);
        assert!(!Model::new("text-embedding-3").caps.chat);
    }

    #[test]
    fn a_configured_provider_is_added_with_no_files_or_environment() {
        let conf = ConfiguredProvider {
            id: "mine".into(),
            name: "Mine".into(),
            base_url: "https://mine.test/v1".into(),
            key_env: None,
            wire: Wire::Anthropic,
        };
        let catalog =
            base().with_configured_using(&[conf], &|_| crate::authscheme::Auth::default());
        let mine = catalog.get("mine").unwrap();
        assert_eq!((mine.wire, mine.name.as_str()), (Wire::Anthropic, "Mine"));
        assert_eq!(catalog.len(), 2);
    }
}
