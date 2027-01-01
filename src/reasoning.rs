//! Reasoning controls: a client's thinking request mapped to the parameters
//! an upstream takes, and the levels a model offers.
//!
//! [`Request`] reads a thinking request from any dialect (Ollama's `think`,
//! OpenAI's `reasoning_effort`, Anthropic's `thinking` budget and
//! `output_config.effort`, Gemini's `thinkingConfig`). [`upstream_params`]
//! maps it, for a [`Target`] and what is known about the model ([`Facts`]),
//! to [`Params`]: template kwargs for a local engine, `reasoning_effort` for
//! an OpenAI-wire provider, `thinking` and `output_config` for an
//! Anthropic-wire one. [`offered_levels`] lists the levels a model offers.
//! A caller's own model facts come in through [`Overrides`].
//!
//! ```
//! use llmman::providers::Wire;
//! use llmman::reasoning::{upstream_params, Facts, Request, Target};
//!
//! let request = Request::from_chat(&serde_json::json!({ "reasoning_effort": "high" }));
//! let target = Target::hosted("openrouter", "some/model", Wire::OpenAi);
//! let params = upstream_params(&request, &target, &Facts::default());
//! assert_eq!(params.reasoning_effort.as_deref(), Some("high"));
//!
//! // On a local engine the same request is the template kwargs.
//! let local = upstream_params(&request, &Target::local("qwen3"), &Facts::default());
//! assert_eq!(
//!     local.template_kwargs,
//!     Some(serde_json::json!({ "enable_thinking": true, "reasoning_effort": "high" }))
//! );
//! ```

use serde_json::{json, Map, Value};

use crate::chat_template::EFFORT_LEVELS;
use crate::providers::{Model, Wire};

/// A client's thinking request, whatever dialect it was spelled in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    /// `none` or a level, kept as the client spelled it so a provider that
    /// takes a level this crate does not know still gets it.
    pub effort: Option<String>,
    /// A level the client put in `chat_template_kwargs`.
    pub template_effort: Option<String>,
    /// A thinking budget in tokens; `-1` for no limit or a non-number.
    pub budget_tokens: Option<i64>,
    /// Thinking switched on or off outright.
    pub enabled: Option<bool>,
    /// `low`, `medium` or `high`: how long the answer should be.
    pub verbosity: Option<String>,
}

impl Request {
    /// Reads a chat completion: `reasoning_effort`, `verbosity`, a budget in
    /// `reasoning_budget_tokens` or `thinking_budget_tokens`, and the
    /// `enable_thinking` and `reasoning_effort` of `chat_template_kwargs`.
    pub fn from_chat(body: &Value) -> Self {
        let kwargs = body.get("chat_template_kwargs");
        let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_string);
        Self {
            effort: text(body.get("reasoning_effort")),
            template_effort: text(kwargs.and_then(|k| k.get("reasoning_effort"))),
            budget_tokens: ["reasoning_budget_tokens", "thinking_budget_tokens"]
                .iter()
                .filter_map(|key| body.get(*key))
                .find(|value| !value.is_null())
                .map(|value| value.as_i64().unwrap_or(-1)),
            enabled: kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(Value::as_bool),
            verbosity: text(body.get("verbosity")),
        }
    }

    /// Reads Ollama's `think`: a switch or a level; anything else is no request.
    pub fn from_think(think: &Value) -> Self {
        match think {
            Value::Bool(on) => Self {
                enabled: Some(*on),
                ..Self::default()
            },
            Value::String(level) if EFFORT_LEVELS.contains(&level.trim()) => Self {
                effort: Some(level.trim().to_string()),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// Reads a Messages request. `output_config.effort` beats a level guessed
    /// from `thinking.budget_tokens`; `adaptive` without one leaves the
    /// model's default; `disabled` is off.
    pub fn from_messages(req: &Value) -> Self {
        let named = output_effort(req);
        let budget = req
            .pointer("/thinking/budget_tokens")
            .and_then(Value::as_i64);
        let mut request = Self {
            budget_tokens: budget,
            ..Self::default()
        };
        match req.get("thinking").map(|t| &t["type"]) {
            Some(Value::String(kind)) if kind == "enabled" => {
                request.effort = Some(
                    named
                        .unwrap_or_else(|| portable_effort(&req["thinking"]))
                        .to_string(),
                );
            }
            Some(Value::String(kind)) if kind == "adaptive" => {
                request.effort = named.map(str::to_string);
            }
            Some(Value::String(kind)) if kind == "disabled" => request.enabled = Some(false),
            _ => {}
        }
        request
    }

    /// Reads a Gemini `generationConfig`'s `thinkingConfig`: a `thinkingLevel`
    /// (any case) beats a budget; a `thinkingBudget` of `0` is off, `-1` is the
    /// model's choice, a positive count the largest portable level it covers.
    /// `includeThoughts` is no request.
    pub fn from_gemini(generation: &Value) -> Self {
        let config = &generation["thinkingConfig"];
        let level = config["thinkingLevel"]
            .as_str()
            .map(|level| level.trim().to_ascii_lowercase())
            .filter(|level| EFFORT_LEVELS.contains(&level.as_str()));
        if let Some(level) = level {
            return Self {
                effort: Some(level),
                ..Self::default()
            };
        }
        match config["thinkingBudget"].as_i64() {
            Some(0) => Self {
                enabled: Some(false),
                ..Self::default()
            },
            Some(tokens) if tokens > 0 => Self {
                effort: Some(effort_for_budget(tokens as u64).to_string()),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// Reads an OpenAI Responses request: `reasoning.effort` and
    /// `text.verbosity`.
    pub fn from_responses(req: &Value) -> Self {
        Self {
            effort: req
                .pointer("/reasoning/effort")
                .and_then(Value::as_str)
                .filter(|effort| !effort.is_empty())
                .map(str::to_string),
            verbosity: req
                .pointer("/text/verbosity")
                .and_then(Value::as_str)
                .map(str::to_string),
            ..Self::default()
        }
    }

    /// Whether the client asked for nothing about thinking.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The `chat_template_kwargs` llama-server's templates read: `none` or
    /// `enabled: false` is off, a level is on at that depth, `enabled: true`
    /// alone is the switch. An unknown level is no request.
    pub fn template_kwargs(&self) -> Option<Value> {
        match self.effort.as_deref().map(str::trim) {
            Some("none") => return Some(json!({ "enable_thinking": false })),
            Some(level) if EFFORT_LEVELS.contains(&level) => {
                return Some(json!({ "enable_thinking": true, "reasoning_effort": level }));
            }
            _ => {}
        }
        self.enabled
            .map(|enabled| json!({ "enable_thinking": enabled }))
    }

    /// Writes the effort and verbosity into a chat completion, in the
    /// spelling of `reasoning_effort` and `verbosity`.
    pub fn write_chat(&self, body: &mut Value) {
        if let Some(effort) = &self.effort {
            body["reasoning_effort"] = json!(effort);
        }
        if let Some(verbosity) = &self.verbosity {
            body["verbosity"] = json!(verbosity);
        }
    }

    /// Writes [`Request::template_kwargs`] into a chat completion,
    /// replacing any `chat_template_kwargs` it has.
    pub fn write_template_kwargs(&self, body: &mut Value) {
        if let Some(kwargs) = self.template_kwargs() {
            body["chat_template_kwargs"] = kwargs;
        }
    }
}

/// The request's `output_config.effort`, when it is one of
/// [`EFFORT_LEVELS`].
fn output_effort(req: &Value) -> Option<&'static str> {
    let effort = req
        .get("output_config")
        .and_then(|c| c.get("effort"))
        .and_then(Value::as_str)?
        .trim();
    EFFORT_LEVELS.iter().copied().find(|level| *level == effort)
}

/// An enabled `thinking` budget as the largest portable
/// `reasoning_effort` level it covers.
pub fn portable_effort(thinking: &Value) -> &'static str {
    effort_for_budget(thinking["budget_tokens"].as_u64().unwrap_or(0))
}

fn effort_for_budget(budget: u64) -> &'static str {
    let levels = portable_efforts();
    levels
        .iter()
        .rev()
        .find(|(_, tokens)| u64::from(*tokens) <= budget)
        .or(levels.first())
        .map(|(level, _)| *level)
        .expect("portable_efforts is not empty")
}

/// What is known about the model a request is bound for. A field is `None`
/// where nothing says, and the request then goes through as the client wrote it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    /// The levels it offers, in cycle order; empty for a model that does not reason.
    pub levels: Option<Vec<String>>,
    /// Whether it reasons at all; a provider 400s `reasoning_effort` otherwise.
    pub reasons: Option<bool>,
    /// Whether it accepts `verbosity`.
    pub verbosity: Option<bool>,
    /// A local model whose template only switches thinking takes a token
    /// budget at the lowest levels; the flag says whether
    /// [`EFFORT_BUDGET_MESSAGE`] goes with it.
    pub budget: Option<bool>,
}

/// A caller's own model facts, consulted after the catalog's. Any
/// `Fn(Option<&str>, &str, Facts) -> Facts` (provider id, model id, facts so
/// far) is one.
pub trait Overrides {
    fn facts(&self, provider: Option<&str>, model: &str, base: Facts) -> Facts;
}

impl<F> Overrides for F
where
    F: Fn(Option<&str>, &str, Facts) -> Facts,
{
    fn facts(&self, provider: Option<&str>, model: &str, base: Facts) -> Facts {
        self(provider, model, base)
    }
}

/// No overrides: the facts are the catalog's.
pub struct NoOverrides;

impl Overrides for NoOverrides {
    fn facts(&self, _provider: Option<&str>, _model: &str, base: Facts) -> Facts {
        base
    }
}

impl Facts {
    /// What the provider and the model's name say, with no catalog: OpenAI's
    /// reasoning models by name. `verbosity` is left as the client sent it.
    pub fn for_provider(provider: &str, model: &str) -> Self {
        Self {
            reasons: (provider == "openai").then(|| openai_reasoning_model(model)),
            ..Self::default()
        }
    }

    /// [`Facts::for_provider`] and the catalog: the levels `model.thinking`
    /// lists (none means it does not reason), and `verbosity` only where
    /// [`accepts_verbosity`].
    pub fn from_model(provider: &str, model: &Model) -> Self {
        let mut facts = Self::for_provider(provider, &model.id);
        facts.verbosity = Some(accepts_verbosity(Some(provider), &model.id));
        if let Some(levels) = &model.thinking {
            facts.levels = Some(levels.clone());
            facts.reasons = Some(!levels.is_empty());
        }
        facts
    }

    /// `base`, then `overrides`' say.
    pub fn resolve(
        provider: Option<&str>,
        model: &str,
        base: Facts,
        overrides: &dyn Overrides,
    ) -> Self {
        overrides.facts(provider, model, base)
    }
}

/// OpenAI's reasoning models, by name: `o<digit>...` and `gpt-5`/`gpt-6`, bar `gpt-5-chat`.
pub fn openai_reasoning_model(model: &str) -> bool {
    let name = model.rsplit('/').next().unwrap_or(model);
    let o_series = name
        .strip_prefix('o')
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c.is_ascii_digit());
    let gpt = (name.contains("gpt-5") || name.contains("gpt-6")) && !name.starts_with("gpt-5-chat");
    o_series || gpt
}

/// Whether `verbosity` may be sent: only to OpenAI's own models; others 400.
pub fn accepts_verbosity(provider: Option<&str>, model: &str) -> bool {
    provider == Some("openai")
        || ["gpt-5", "o3", "o4"]
            .iter()
            .any(|family| model.starts_with(family))
}

/// What a model whose levels nothing says offers: off, then [`portable_efforts`].
pub const PORTABLE_VARIANTS: &[&str] = &["none", "low", "medium", "high"];

/// The levels a model offers, in cycle order: `facts.levels`, else
/// [`PORTABLE_VARIANTS`].
pub fn offered_levels(facts: &Facts) -> Vec<String> {
    variants(facts.levels.as_deref())
}

/// `levels`, else [`PORTABLE_VARIANTS`].
pub fn variants(levels: Option<&[String]>) -> Vec<String> {
    match levels {
        Some(levels) => levels.to_vec(),
        None => PORTABLE_VARIANTS.iter().map(|l| l.to_string()).collect(),
    }
}

/// Where a request is going.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target<'a> {
    /// The provider's id; `None` for a local engine.
    pub provider: Option<&'a str>,
    /// The model id the upstream is asked for.
    pub model: &'a str,
    /// What the upstream speaks. A local engine speaks the OpenAI wire.
    pub wire: Wire,
    /// The most tokens the reply may hold, which sizes a thinking budget.
    pub max_tokens: Option<u64>,
    /// Set when a budgeted model cannot think on this request: its last
    /// assistant turn holds a tool call (which needs a signed thinking block
    /// no OpenAI client can hand back), or a tool is forced.
    pub no_budget: bool,
}

impl<'a> Target<'a> {
    /// A local engine, which reads chat-template kwargs.
    pub fn local(model: &'a str) -> Self {
        Self {
            provider: None,
            model,
            wire: Wire::OpenAi,
            max_tokens: None,
            no_budget: false,
        }
    }

    /// A hosted provider speaking `wire`.
    pub fn hosted(provider: &'a str, model: &'a str, wire: Wire) -> Self {
        Self {
            provider: Some(provider),
            model,
            wire,
            max_tokens: None,
            no_budget: false,
        }
    }

    /// With the reply's token limit.
    pub fn with_max_tokens(self, max_tokens: Option<u64>) -> Self {
        Self { max_tokens, ..self }
    }
}

/// The upstream parameters a [`Request`] maps to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params {
    /// `reasoning_effort` for a chat completion, unless the body has one.
    pub reasoning_effort: Option<String>,
    /// `chat_template_kwargs`, merged key by key under the caller's own.
    pub template_kwargs: Option<Value>,
    /// llama-server's `reasoning_budget_tokens`.
    pub budget_tokens: Option<u64>,
    /// llama-server's `reasoning_budget_message`, said when the budget runs out.
    pub budget_message: Option<&'static str>,
    /// `verbosity` for a chat completion.
    pub verbosity: Option<String>,
    /// Top-level fields of an Anthropic Messages request: `thinking` and
    /// `output_config`.
    pub messages: Map<String, Value>,
    /// Chat-completion fields to remove, after the above are set.
    pub unset: Vec<&'static str>,
}

impl Params {
    /// Applies them to a chat completion. What the body already holds wins (a
    /// `null` counts as unset); then `unset` is removed.
    pub fn apply_to_chat(&self, body: &mut Value) {
        let Some(object) = body.as_object_mut() else {
            return;
        };
        let mut fill = |key: &str, value: Value| {
            if object.get(key).is_none_or(Value::is_null) {
                object.insert(key.to_string(), value);
            }
        };
        if let Some(effort) = &self.reasoning_effort {
            fill("reasoning_effort", json!(effort));
        }
        if let Some(verbosity) = &self.verbosity {
            fill("verbosity", json!(verbosity));
        }
        if let Some(budget) = self.budget_tokens {
            fill("reasoning_budget_tokens", json!(budget));
        }
        if let Some(message) = self.budget_message {
            fill("reasoning_budget_message", json!(message));
        }
        if let Some(Value::Object(kwargs)) = &self.template_kwargs {
            let slot = object
                .entry("chat_template_kwargs")
                .or_insert_with(|| json!({}));
            if let Some(existing) = slot.as_object_mut() {
                for (key, value) in kwargs {
                    existing.entry(key.clone()).or_insert(value.clone());
                }
            }
        }
        for key in &self.unset {
            object.shift_remove(*key);
        }
    }

    /// Applies the Messages fields to an Anthropic Messages request.
    pub fn apply_to_messages(&self, body: &mut Value) {
        if let Some(object) = body.as_object_mut() {
            for (key, value) in &self.messages {
                object.insert(key.clone(), value.clone());
            }
        }
    }

    /// Applies the effort and verbosity to a Responses request as
    /// `reasoning.effort` and `text.verbosity`. What the body holds wins; then
    /// `unset` removes. The other chat fields have no Responses spelling.
    pub fn apply_to_responses(&self, body: &mut Value) {
        let Some(object) = body.as_object_mut() else {
            return;
        };
        for (outer, inner, value) in [
            ("reasoning", "effort", &self.reasoning_effort),
            ("text", "verbosity", &self.verbosity),
        ] {
            if let Some(value) = value {
                let held = object.entry(outer).or_insert_with(|| json!({}));
                if held.is_null() {
                    *held = json!({});
                }
                if let Some(held) = held.as_object_mut() {
                    if held.get(inner).is_none_or(Value::is_null) {
                        held.insert(inner.to_string(), json!(value));
                    }
                }
            }
        }
        for (field, outer, inner) in [
            ("reasoning_effort", "reasoning", "effort"),
            ("verbosity", "text", "verbosity"),
        ] {
            if !self.unset.contains(&field) {
                continue;
            }
            if let Some(Value::Object(held)) = object.get_mut(outer) {
                held.shift_remove(inner);
                if held.is_empty() {
                    object.shift_remove(outer);
                }
            }
        }
    }
}

/// The upstream parameters for `request` bound for `target`, given `facts`.
///
/// - A local engine gets [`Request::template_kwargs`] and, where `facts.budget`
///   says so, a budget at `minimal` and `low` ([`effort_budget_tokens`]).
/// - A provider gets `reasoning_effort`: the client's level, else the one in
///   its template kwargs, else on the Anthropic wire `medium` for `true` and
///   `none` for `false`. `chat_template_kwargs` never goes to a provider.
///   Where `facts.reasons` is `Some(false)` the effort is removed on any
///   provider and no `thinking` is added; where it is `None` the request goes
///   through as written.
/// - `verbosity` goes where `facts.verbosity` is `Some(true)` and is removed
///   where it is `Some(false)`.
/// - An Anthropic-wire provider also gets `thinking` and `output_config`
///   ([`Params::messages`]).
pub fn upstream_params(request: &Request, target: &Target<'_>, facts: &Facts) -> Params {
    let mut params = Params::default();
    match facts.verbosity {
        Some(true) => params.verbosity = request.verbosity.clone(),
        Some(false) => params.unset.push("verbosity"),
        None => {}
    }
    if target.provider.is_none() {
        params.template_kwargs = request.template_kwargs();
        let level = request.effort.as_deref();
        if let (Some(message), Some(level)) = (facts.budget, level) {
            if request.enabled != Some(false) && request.budget_tokens.is_none() {
                params.budget_tokens = effort_budget_tokens(level, target.max_tokens);
                params.budget_message =
                    (message && params.budget_tokens.is_some()).then_some(EFFORT_BUDGET_MESSAGE);
            }
        }
        return params;
    }
    let effort = request
        .effort
        .clone()
        .or_else(|| request.template_effort.clone())
        .or_else(|| match (request.enabled, target.wire) {
            (Some(true), Wire::Anthropic) => Some("medium".to_string()),
            (Some(false), Wire::Anthropic) => Some("none".to_string()),
            _ => None,
        });
    params.unset.push("chat_template_kwargs");
    let reasons = facts.reasons != Some(false);
    if reasons {
        params.reasoning_effort = effort.clone();
    } else {
        params.unset.push("reasoning_effort");
    }
    if target.wire == Wire::Anthropic && reasons {
        let max_tokens = target.max_tokens.and_then(|n| u32::try_from(n).ok());
        params.messages = anthropic_params(
            target.model,
            effort.as_deref(),
            max_tokens,
            !target.no_budget,
        );
    }
    params
}

/// Maps `body`'s own thinking request to what `target` takes and applies it:
/// the reasoning part of preparing a chat completion for an upstream. A local
/// budget is sized from the body's [`token_limit`].
pub fn apply_to_chat(body: &mut Value, target: &Target<'_>, facts: &Facts) {
    let request = Request::from_chat(body);
    let target = Target {
        max_tokens: target.max_tokens.or_else(|| token_limit(body)),
        ..*target
    };
    upstream_params(&request, &target, facts).apply_to_chat(body);
}

/// [`apply_to_chat`] for a Responses request bound for a Responses upstream.
pub fn apply_to_responses(body: &mut Value, target: &Target<'_>, facts: &Facts) {
    let request = Request::from_responses(body);
    upstream_params(&request, target, facts).apply_to_responses(body);
}

/// The first of `n_predict`, `max_completion_tokens` and `max_tokens` a body sets.
pub fn token_limit(body: &Value) -> Option<u64> {
    ["n_predict", "max_completion_tokens", "max_tokens"]
        .iter()
        .find_map(|key| body.get(*key).filter(|v| !v.is_null()))
        .and_then(Value::as_f64)
        .filter(|n| *n >= 1.0)
        .map(|n| n as u64)
}

/// The `thinking` and `output_config` a Messages request takes for `model` at
/// `effort`: adaptive from Claude 4.6 ([`adaptive_thinking`]), else a budget
/// ([`thinking_budget`]) unless `budget_allowed` is false.
pub fn anthropic_params(
    model: &str,
    effort: Option<&str>,
    max_tokens: Option<u32>,
    budget_allowed: bool,
) -> Map<String, Value> {
    let mut out = json!({});
    if adaptive_thinker(model) {
        if let Some(effort) = effort {
            adaptive_thinking(model, effort, &mut out);
        }
    } else if let Some(budget) = max_tokens
        .and_then(|max| thinking_budget(effort, max))
        .filter(|_| budget_allowed)
    {
        out["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
    }
    match out {
        Value::Object(fields) => fields,
        _ => Map::new(),
    }
}

/// Ollama's `think` as the `chat_template_kwargs` llama-server reads; see
/// [`Request::from_think`] and [`Request::template_kwargs`].
pub fn think_to_chat_template_kwargs(think: &Option<Value>) -> Option<Value> {
    Request::from_think(think.as_ref()?).template_kwargs()
}

/// Ollama's `ResolveThinking`: a level the model does not take gets its default.
pub fn resolve_think(
    think: &Option<serde_json::Value>,
    thinking: Option<&crate::chat_template::Thinking>,
) -> Option<serde_json::Value> {
    match (think, thinking) {
        (Some(serde_json::Value::String(level)), Some(thinking))
            if !thinking.values.contains(&serde_json::json!(level.trim())) =>
        {
            Some(thinking.default.clone())
        }
        _ => think.clone(),
    }
}

/// Thinking budgets per [`EFFORT_LEVELS`] level for a model that thinks on a
/// budget; also the cap in [`apply_effort_budget`].
pub const THINKING_BUDGETS: [(&str, u32); 6] = [
    ("minimal", 1024),
    ("low", 2048),
    ("medium", 8192),
    ("high", 16384),
    ("xhigh", 24576),
    ("max", 32768),
];

/// The levels every provider's `reasoning_effort` takes (`low` to `high`).
pub fn portable_efforts() -> &'static [(&'static str, u32)] {
    &THINKING_BUDGETS[1..4]
}

/// The smallest budget the API accepts.
pub const MIN_THINKING_BUDGET: u32 = 1024;

/// The beta header for a budgeted model thinking between tool calls.
pub const INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";

/// What llama-server writes when the budget runs out; without it a small
/// model cut off mid-thought keeps reasoning in its answer.
pub const EFFORT_BUDGET_MESSAGE: &str = "Okay, I have to answer now.";

/// The levels [`effort_budget_tokens`] bounds, and each one's divisor of the limit.
const EFFORT_BUDGET_SHARES: [(&str, u64); 2] = [("minimal", 8), ("low", 4)];

/// The budget for `minimal` or `low`: a share of `limit`, at least 1 and at
/// most the level's [`THINKING_BUDGETS`] value (the budget without a limit).
/// `None` for any other level.
pub fn effort_budget_tokens(effort: &str, limit: Option<u64>) -> Option<u64> {
    let effort = effort.trim();
    let &(_, share) = EFFORT_BUDGET_SHARES.iter().find(|(l, _)| *l == effort)?;
    let &(_, cap) = THINKING_BUDGETS.iter().find(|(l, _)| *l == effort)?;
    let cap = u64::from(cap);
    Some(limit.map_or(cap, |limit| (limit / share).clamp(1, cap)))
}

/// The budget `effort` asks for, clamped to leave room for the answer; `None`
/// when not requested or `max_tokens` is too small.
pub fn thinking_budget(effort: Option<&str>, max_tokens: u32) -> Option<u32> {
    let effort = effort?;
    if effort == "none" {
        return None;
    }
    let budget = THINKING_BUDGETS
        .iter()
        .find(|(name, _)| *name == effort)
        .map(|(_, b)| *b)
        .unwrap_or(THINKING_BUDGETS[2].1);
    // Must be below `max_tokens`; leave as much again for the answer.
    let budget = budget.min(max_tokens / 2);
    (budget >= MIN_THINKING_BUDGET).then_some(budget)
}

/// Whether `model` thinks adaptively, steered by `output_config.effort`: a
/// Claude from 4.6 or unversioned. Older Claudes and other vendors take a budget.
pub fn adaptive_thinker(model: &str) -> bool {
    claude(model) && claude_version(model).is_none_or(|v| v >= (4, 6))
}

/// Adaptive thinking at `effort`, with the summaries 4.7+ omit by default.
/// `minimal` is `low`, `xhigh` is `high` on 4.6, an unknown level is the
/// model's default. `none` is `disabled`, `low` on Fable and Mythos (which
/// always think), and `between_tools` on Sonnet 5 and later (which refuse
/// `disabled`).
pub fn adaptive_thinking(model: &str, effort: &str, out: &mut Value) {
    let lower = model.to_ascii_lowercase();
    let always_thinks = lower.contains("fable") || lower.contains("mythos");
    if effort == "none" && !always_thinks {
        let between_tools = lower.contains("sonnet") && claude_version(model) >= Some((5, 0));
        let kind = if between_tools {
            "between_tools"
        } else {
            "disabled"
        };
        out["thinking"] = json!({ "type": kind });
        return;
    }
    out["thinking"] = json!({ "type": "adaptive", "display": "summarized" });
    let effort = match effort {
        "none" | "minimal" => "low",
        "xhigh" if claude_version(model) == Some((4, 6)) => "high",
        "low" | "medium" | "high" | "xhigh" | "max" => effort,
        _ => return,
    };
    out["output_config"] = json!({ "effort": effort });
}

pub fn claude(model: &str) -> bool {
    model.to_ascii_lowercase().contains("claude")
}

/// Whether a Claude is newer than Opus 4.6, or unversioned.
pub fn fixed_sampling(model: &str) -> bool {
    claude_version(model).is_none_or(|v| v > (4, 6))
}

/// The version in a Claude model name: `claude-sonnet-4-5-20250929` and
/// `claude-3-5-sonnet-20241022` are (4, 5) and (3, 5), `claude-sonnet-5`
/// is (5, 0). A date or build suffix is not a version segment.
pub fn claude_version(model: &str) -> Option<(u32, u32)> {
    let is_version = |s: &&str| (1..=2).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    let mut numbers = model
        .split(|c: char| !c.is_ascii_alphanumeric())
        .skip_while(|s| !is_version(s))
        .take_while(is_version)
        .filter_map(|s| s.parse::<u32>().ok());
    let major = numbers.next()?;
    Some((major, numbers.next().unwrap_or(0)))
}

/// Whether a translated request thinks on a budget (which wants [`INTERLEAVED_THINKING_BETA`]).
pub fn manual_thinking(messages_req: &Value) -> bool {
    messages_req.pointer("/thinking/type") == Some(&json!("enabled"))
}

/// Mirrors a local chat completion's `reasoning_effort` into the
/// `chat_template_kwargs` that older llama-server builds and vLLM read. The
/// caller's own kwargs win key by key.
pub fn mirror_effort_into_template_kwargs(body: &mut Value) {
    let params = Params {
        template_kwargs: Request::from_chat(body).template_kwargs(),
        ..Params::default()
    };
    params.apply_to_chat(body);
}

/// [`effort_budget_tokens`] for a chat completion; a caller's budget, or
/// thinking off, is left alone. `message` adds [`EFFORT_BUDGET_MESSAGE`].
pub fn apply_effort_budget(body: &mut Value, message: bool) {
    let facts = Facts {
        budget: Some(message),
        ..Facts::default()
    };
    let target = Target::local("").with_max_tokens(token_limit(body));
    let mut params = upstream_params(&Request::from_chat(body), &target, &facts);
    params.template_kwargs = None;
    params.apply_to_chat(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ported from ollama's openai/openai_test.go
    /// (TestFromChatRequest_ReasoningEffort): a boolean `think` maps to
    /// `enable_thinking`, and a string thinking level (any of
    /// `chat_template::EFFORT_LEVELS`) additionally maps to
    /// `reasoning_effort`, the jinja variable gpt-oss's, Qwen3.8's and
    /// DeepSeek-V4's own chat templates read.
    #[test]
    fn resolve_think_replaces_only_a_level_the_model_does_not_take() {
        use serde_json::json;
        let thinking = crate::chat_template::Thinking {
            values: vec![json!(false), json!("low"), json!("medium")],
            default: json!("medium"),
        };
        let resolve = |think: serde_json::Value, thinking| resolve_think(&Some(think), thinking);
        assert_eq!(
            resolve(json!("xhigh"), Some(&thinking)),
            Some(json!("medium"))
        );
        assert_eq!(resolve(json!("low"), Some(&thinking)), Some(json!("low")));
        assert_eq!(
            resolve(json!(" low "), Some(&thinking)),
            Some(json!(" low "))
        );
        assert_eq!(resolve(json!(true), Some(&thinking)), Some(json!(true)));
        assert_eq!(resolve(json!("xhigh"), None), Some(json!("xhigh")));
        assert_eq!(resolve_think(&None, Some(&thinking)), None);
    }

    #[test]
    fn think_to_chat_template_kwargs_maps_booleans_and_reasoning_levels() {
        assert_eq!(
            think_to_chat_template_kwargs(&Some(serde_json::json!(true))),
            Some(serde_json::json!({ "enable_thinking": true }))
        );
        assert_eq!(
            think_to_chat_template_kwargs(&Some(serde_json::json!(false))),
            Some(serde_json::json!({ "enable_thinking": false }))
        );
        for level in crate::chat_template::EFFORT_LEVELS {
            assert_eq!(
                think_to_chat_template_kwargs(&Some(serde_json::json!(level))),
                Some(serde_json::json!({
                    "enable_thinking": true,
                    "reasoning_effort": level,
                })),
                "string level {level:?}"
            );
        }
        // Anything other than a known level is a no-op, an unrecognized
        // value shouldn't be forwarded to the template verbatim (see
        // think_to_chat_template_kwargs's own comment). `none` is a
        // switch, not a level: Ollama spells that `think: false`.
        for not_a_level in ["", "  ", "verbose", "LOW", "none"] {
            assert_eq!(
                think_to_chat_template_kwargs(&Some(serde_json::json!(not_a_level))),
                None,
                "string {not_a_level:?}"
            );
        }
        assert_eq!(think_to_chat_template_kwargs(&None), None);
        assert_eq!(
            think_to_chat_template_kwargs(&Some(serde_json::Value::Null)),
            None
        );
    }

    /// The version is read from either side of the family name, never
    /// from a date; above 4.6 or absent means fixed sampling, from 4.6
    /// or absent adaptive thinking.
    #[test]
    fn claude_versions_tell_fixed_sampling_and_adaptive_thinking_apart() {
        for (model, version, fixed, adaptive) in [
            ("claude-sonnet-5", Some((5, 0)), true, true),
            ("claude-fable-5-1", Some((5, 1)), true, true),
            ("claude-opus-4-7", Some((4, 7)), true, true),
            ("claude-mythos-preview", None, true, true),
            ("claude", None, true, true),
            ("claude-opus-4-6", Some((4, 6)), false, true),
            ("claude-sonnet-4-6", Some((4, 6)), false, true),
            ("claude-haiku-4-5-20251001", Some((4, 5)), false, false),
            ("claude-sonnet-4-20250514", Some((4, 0)), false, false),
            ("claude-opus-4-1@20250805", Some((4, 1)), false, false),
            (
                "anthropic.claude-3-5-sonnet-20241022-v2:0",
                Some((3, 5)),
                false,
                false,
            ),
            ("claude-2.1", Some((2, 1)), false, false),
            ("Claude-3-7-Sonnet-Latest", Some((3, 7)), false, false),
        ] {
            assert_eq!(claude_version(model), version, "{model}");
            assert_eq!(fixed_sampling(model), fixed, "{model}");
            assert_eq!(adaptive_thinker(model), adaptive, "{model}");
        }
        assert_eq!(claude_version("MiniMax-M2"), None);
        assert!(!adaptive_thinker("MiniMax-M2"));
        assert!(!adaptive_thinker(""));
    }

    /// What Antigravity's `agy` sends for its effort control, as observed:
    /// the level in `thinkingConfig`, upper case, beside `includeThoughts`;
    /// with no level chosen, a dynamic budget.
    #[test]
    fn a_gemini_thinking_config_is_a_level_a_budget_or_nothing() {
        let read = |config: Value| {
            Request::from_gemini(&json!({ "maxOutputTokens": 4096, "thinkingConfig": config }))
        };
        for (sent, level) in [
            ("LOW", "low"),
            ("MEDIUM", "medium"),
            ("HIGH", "high"),
            ("XHIGH", "xhigh"),
            ("MAX", "max"),
            ("minimal", "minimal"),
        ] {
            let request = read(json!({ "includeThoughts": true, "thinkingLevel": sent }));
            assert_eq!(request.effort.as_deref(), Some(level), "{sent}");
            assert_eq!(request.enabled, None);
        }
        // The dynamic budget and an unnamed level ask for nothing.
        for config in [
            json!({ "includeThoughts": true, "thinkingBudget": -1 }),
            json!({ "includeThoughts": true, "thinkingLevel": "THINKING_LEVEL_UNSPECIFIED" }),
            json!({ "includeThoughts": false }),
            json!({ "thinkingLevel": 3 }),
        ] {
            assert!(read(config.clone()).is_empty(), "{config}");
        }
        assert!(Request::from_gemini(&json!({})).is_empty());
        // A budget of none is thinking off; any other covers a level.
        assert_eq!(read(json!({ "thinkingBudget": 0 })).enabled, Some(false));
        assert_eq!(
            read(json!({ "thinkingBudget": 24576 })).effort.as_deref(),
            Some("high")
        );
        assert_eq!(
            read(json!({ "thinkingBudget": 100 })).effort.as_deref(),
            Some("low")
        );
        // A level beats a budget.
        let both = read(json!({ "thinkingLevel": "LOW", "thinkingBudget": 24576 }));
        assert_eq!(both.effort.as_deref(), Some("low"));
    }

    #[test]
    fn portable_efforts_are_low_medium_high() {
        let levels: Vec<&str> = portable_efforts().iter().map(|(l, _)| *l).collect();
        assert_eq!(levels, ["low", "medium", "high"]);
    }

    /// A local `reasoning_effort` becomes the `chat_template_kwargs` Ollama's
    /// `think` would; the caller's kwargs win; an unknown level changes nothing.
    #[test]
    fn apply_reasoning_effort_mirrors_it_into_template_kwargs() {
        let with = |req: serde_json::Value| {
            let mut req = req;
            mirror_effort_into_template_kwargs(&mut req);
            req
        };
        assert_eq!(
            with(serde_json::json!({ "model": "m", "reasoning_effort": "none" })),
            serde_json::json!({
                "model": "m", "reasoning_effort": "none",
                "chat_template_kwargs": { "enable_thinking": false }
            })
        );
        for level in crate::chat_template::EFFORT_LEVELS {
            assert_eq!(
                with(serde_json::json!({ "model": "m", "reasoning_effort": level })),
                serde_json::json!({
                    "model": "m", "reasoning_effort": level,
                    "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": level }
                }),
                "{level}"
            );
        }
        assert_eq!(
            with(serde_json::json!({
                "model": "m", "reasoning_effort": "high",
                "chat_template_kwargs": { "enable_thinking": false }
            })),
            serde_json::json!({
                "model": "m", "reasoning_effort": "high",
                "chat_template_kwargs": { "enable_thinking": false, "reasoning_effort": "high" }
            })
        );
        let unknown = serde_json::json!({ "model": "m", "reasoning_effort": "verbose" });
        assert_eq!(with(unknown.clone()), unknown);
        let absent = serde_json::json!({ "model": "m", "chat_template_kwargs": { "a": 1 } });
        assert_eq!(with(absent.clone()), absent);
        let not_a_string = serde_json::json!({ "model": "m", "reasoning_effort": 3 });
        assert_eq!(with(not_a_string.clone()), not_a_string);
    }

    /// The budget's share, floor and cap; the caller's budget or message wins.
    #[test]
    fn apply_effort_budget_bounds_minimal_and_low() {
        let budget = |req: serde_json::Value| {
            let mut req = req;
            apply_effort_budget(&mut req, true);
            req
        };
        let low = |extra: serde_json::Value| {
            let mut req = serde_json::json!({ "model": "m", "reasoning_effort": "low" });
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            budget(req)["reasoning_budget_tokens"].clone()
        };
        assert_eq!(
            budget(serde_json::json!({
                "model": "m", "reasoning_effort": "minimal", "max_tokens": 120
            })),
            serde_json::json!({
                "model": "m", "reasoning_effort": "minimal", "max_tokens": 120,
                "reasoning_budget_tokens": 15,
                "reasoning_budget_message": EFFORT_BUDGET_MESSAGE
            })
        );
        assert_eq!(low(serde_json::json!({ "max_tokens": 120 })), 30);
        assert_eq!(low(serde_json::json!({ "max_tokens": 100_000 })), 2048);
        assert_eq!(low(serde_json::json!({})), 2048);
        assert_eq!(low(serde_json::json!({ "max_tokens": 1 })), 1);
        assert_eq!(low(serde_json::json!({ "max_tokens": 120.0 })), 30);
        assert_eq!(low(serde_json::json!({ "max_tokens": 0.5 })), 2048);
        assert_eq!(low(serde_json::json!({ "max_tokens": 0 })), 2048);
        assert_eq!(
            low(serde_json::json!({ "n_predict": 400, "max_tokens": 120 })),
            100
        );
        assert_eq!(
            low(serde_json::json!({ "max_completion_tokens": 400, "max_tokens": 120 })),
            100
        );
        // No limit: llama-server's -1 wins over `max_tokens`.
        assert_eq!(
            low(serde_json::json!({ "n_predict": -1, "max_tokens": 120 })),
            2048
        );
        assert_eq!(
            budget(serde_json::json!({
                "model": "m", "reasoning_effort": "low", "max_tokens": 120,
                "reasoning_budget_message": "mine"
            }))["reasoning_budget_message"],
            "mine"
        );
        assert_eq!(
            budget(serde_json::json!({
                "model": "m", "reasoning_effort": "low", "max_tokens": 120,
                "reasoning_budget_tokens": null, "thinking_budget_tokens": null,
                "reasoning_budget_message": null
            })),
            serde_json::json!({
                "model": "m", "reasoning_effort": "low", "max_tokens": 120,
                "reasoning_budget_tokens": 30, "thinking_budget_tokens": null,
                "reasoning_budget_message": EFFORT_BUDGET_MESSAGE
            })
        );
        // The user set a server-wide message.
        let mut own_message = serde_json::json!({ "model": "m", "reasoning_effort": "low" });
        apply_effort_budget(&mut own_message, false);
        assert_eq!(
            own_message,
            serde_json::json!({
                "model": "m", "reasoning_effort": "low", "reasoning_budget_tokens": 2048
            })
        );
        for unchanged in [
            serde_json::json!({ "model": "m", "max_tokens": 120 }),
            serde_json::json!({ "model": "m", "reasoning_effort": "none" }),
            serde_json::json!({ "model": "m", "reasoning_effort": "medium" }),
            serde_json::json!({ "model": "m", "reasoning_effort": "high" }),
            serde_json::json!({ "model": "m", "reasoning_effort": "LOW" }),
            serde_json::json!({
                "model": "m", "reasoning_effort": "low",
                "chat_template_kwargs": { "enable_thinking": false }
            }),
            serde_json::json!({
                "model": "m", "reasoning_effort": "low", "reasoning_budget_tokens": -1
            }),
            serde_json::json!({
                "model": "m", "reasoning_effort": "low", "thinking_budget_tokens": 64
            }),
        ] {
            assert_eq!(budget(unchanged.clone()), unchanged);
        }
    }

    #[test]
    fn requests_read_from_every_dialect() {
        let chat = Request::from_chat(&json!({
            "reasoning_effort": "high", "verbosity": "low",
            "reasoning_budget_tokens": 64,
            "chat_template_kwargs": { "enable_thinking": false, "reasoning_effort": "low" },
        }));
        assert_eq!(chat.effort.as_deref(), Some("high"));
        assert_eq!(chat.template_effort.as_deref(), Some("low"));
        assert_eq!(chat.enabled, Some(false));
        assert_eq!(chat.budget_tokens, Some(64));
        assert_eq!(chat.verbosity.as_deref(), Some("low"));
        assert!(Request::from_chat(&json!({ "model": "m" })).is_empty());
        // A budget of the wrong type still counts as one the caller set.
        let odd = Request::from_chat(&json!({ "thinking_budget_tokens": "lots" }));
        assert_eq!(odd.budget_tokens, Some(-1));

        assert_eq!(
            Request::from_think(&json!(" medium ")).effort.as_deref(),
            Some("medium")
        );
        assert_eq!(Request::from_think(&json!(false)).enabled, Some(false));
        assert!(Request::from_think(&json!("none")).is_empty());
        assert!(Request::from_think(&json!(3)).is_empty());

        let enabled = Request::from_messages(&json!({
            "thinking": { "type": "enabled", "budget_tokens": 9000 }
        }));
        assert_eq!(enabled.effort.as_deref(), Some("medium"));
        assert_eq!(enabled.budget_tokens, Some(9000));
        let named = Request::from_messages(&json!({
            "thinking": { "type": "adaptive" }, "output_config": { "effort": "max" }
        }));
        assert_eq!(named.effort.as_deref(), Some("max"));
        let off = Request::from_messages(&json!({ "thinking": { "type": "disabled" } }));
        assert_eq!(off.enabled, Some(false));
        assert!(Request::from_messages(&json!({ "max_tokens": 1 })).is_empty());

        let responses = Request::from_responses(&json!({
            "reasoning": { "effort": "xhigh" }, "text": { "verbosity": "high" }
        }));
        assert_eq!(responses.effort.as_deref(), Some("xhigh"));
        assert_eq!(responses.verbosity.as_deref(), Some("high"));
        assert!(Request::from_responses(&json!({ "reasoning": { "effort": "" } })).is_empty());
    }

    #[test]
    fn template_kwargs_say_on_off_or_depth() {
        let kwargs = |effort: Option<&str>, enabled| {
            Request {
                effort: effort.map(str::to_string),
                enabled,
                ..Request::default()
            }
            .template_kwargs()
        };
        assert_eq!(
            kwargs(Some("none"), None),
            Some(json!({ "enable_thinking": false }))
        );
        assert_eq!(
            kwargs(Some("xhigh"), None),
            Some(json!({ "enable_thinking": true, "reasoning_effort": "xhigh" }))
        );
        assert_eq!(
            kwargs(None, Some(true)),
            Some(json!({ "enable_thinking": true }))
        );
        assert_eq!(kwargs(Some("verbose"), None), None);
        assert_eq!(kwargs(None, None), None);
    }

    #[test]
    fn a_local_engine_gets_kwargs_and_a_budget_where_its_model_takes_one() {
        let request = Request::from_chat(&json!({ "reasoning_effort": "low", "max_tokens": 120 }));
        let local = Target::local("qwen3").with_max_tokens(Some(120));
        let plain = upstream_params(&request, &local, &Facts::default());
        assert_eq!(
            plain.template_kwargs,
            Some(json!({ "enable_thinking": true, "reasoning_effort": "low" }))
        );
        assert_eq!(plain.budget_tokens, None);
        let facts = Facts {
            budget: Some(true),
            ..Facts::default()
        };
        let budgeted = upstream_params(&request, &local, &facts);
        assert_eq!(budgeted.budget_tokens, Some(30));
        assert_eq!(budgeted.budget_message, Some(EFFORT_BUDGET_MESSAGE));
        // Thinking off, or a budget the caller sent, is left alone.
        let off = Request::from_chat(&json!({
            "reasoning_effort": "low", "chat_template_kwargs": { "enable_thinking": false }
        }));
        assert_eq!(upstream_params(&off, &local, &facts).budget_tokens, None);
        let own = Request::from_chat(&json!({
            "reasoning_effort": "low", "reasoning_budget_tokens": 5
        }));
        assert_eq!(upstream_params(&own, &local, &facts).budget_tokens, None);
    }

    #[test]
    fn a_provider_gets_reasoning_effort_and_never_the_template_kwargs() {
        let mut body = json!({
            "model": "m",
            "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": "high" },
        });
        apply_to_chat(
            &mut body,
            &Target::hosted("groq", "m", Wire::OpenAi),
            &Facts::default(),
        );
        assert_eq!(body, json!({ "model": "m", "reasoning_effort": "high" }));

        // A bare switch is a level only where the wire has a budget to turn on or off.
        let switch = json!({ "chat_template_kwargs": { "enable_thinking": false } });
        let mut openai_wire = switch.clone();
        apply_to_chat(
            &mut openai_wire,
            &Target::hosted("groq", "m", Wire::OpenAi),
            &Facts::default(),
        );
        assert_eq!(openai_wire, json!({}));
        let mut anthropic_wire = switch;
        apply_to_chat(
            &mut anthropic_wire,
            &Target::hosted("anthropic", "claude-sonnet-4-5", Wire::Anthropic),
            &Facts::default(),
        );
        assert_eq!(anthropic_wire, json!({ "reasoning_effort": "none" }));

        // The caller's own level wins.
        let mut own = json!({
            "reasoning_effort": "low", "chat_template_kwargs": { "reasoning_effort": "max" }
        });
        apply_to_chat(
            &mut own,
            &Target::hosted("groq", "m", Wire::OpenAi),
            &Facts::default(),
        );
        assert_eq!(own, json!({ "reasoning_effort": "low" }));
    }

    #[test]
    fn openai_takes_reasoning_effort_only_on_a_model_that_reasons() {
        let request = Request::from_chat(&json!({ "reasoning_effort": "high" }));
        let params = |model: &'static str| {
            upstream_params(
                &request,
                &Target::hosted("openai", model, Wire::OpenAi),
                &Facts::for_provider("openai", model),
            )
        };
        assert_eq!(params("o3").reasoning_effort.as_deref(), Some("high"));
        assert_eq!(params("gpt-4o").reasoning_effort, None);
        assert!(params("gpt-4o").unset.contains(&"reasoning_effort"));
    }

    #[test]
    fn an_anthropic_provider_gets_thinking_by_model() {
        let request = Request::from_chat(&json!({ "reasoning_effort": "high" }));
        let params = |model: &'static str, max: u64| {
            upstream_params(
                &request,
                &Target::hosted("anthropic", model, Wire::Anthropic).with_max_tokens(Some(max)),
                &Facts::default(),
            )
            .messages
        };
        // Adaptive from 4.6, steered by the effort.
        let adaptive = params("claude-opus-4-6", 8192);
        assert_eq!(adaptive["thinking"]["type"], "adaptive");
        assert_eq!(adaptive["output_config"]["effort"], "high");
        // A budget before it, left room under `max_tokens`.
        let budgeted = params("claude-sonnet-4-5", 8192);
        assert_eq!(budgeted["thinking"]["budget_tokens"], 4096);
        assert!(params("claude-sonnet-4-5", 1024).is_empty());
        // Nothing for a tool call awaiting its result.
        let mut target = Target::hosted("anthropic", "claude-sonnet-4-5", Wire::Anthropic)
            .with_max_tokens(Some(8192));
        target.no_budget = true;
        assert!(upstream_params(&request, &target, &Facts::default())
            .messages
            .is_empty());
        let mut body = json!({ "model": "m" });
        upstream_params(
            &request,
            &Target::hosted("anthropic", "claude-opus-4-6", Wire::Anthropic)
                .with_max_tokens(Some(8192)),
            &Facts::default(),
        )
        .apply_to_messages(&mut body);
        assert_eq!(body["thinking"]["type"], "adaptive");
    }

    #[test]
    fn verbosity_goes_only_where_the_facts_allow_it() {
        let request = Request::from_responses(&json!({ "text": { "verbosity": "low" } }));
        let hosted = |provider, model| {
            let facts = Facts {
                verbosity: Some(accepts_verbosity(Some(provider), model)),
                ..Facts::default()
            };
            let mut body = json!({ "model": model, "verbosity": "low" });
            upstream_params(
                &request,
                &Target::hosted(provider, model, Wire::OpenAi),
                &facts,
            )
            .apply_to_chat(&mut body);
            body
        };
        assert_eq!(hosted("openai", "gpt-5")["verbosity"], "low");
        assert_eq!(hosted("groq", "llama")["model"], "llama");
        assert!(hosted("groq", "llama").get("verbosity").is_none());
        // Where nothing says, the client's own field stays.
        let mut body = json!({ "verbosity": "low" });
        apply_to_chat(
            &mut body,
            &Target::hosted("groq", "llama", Wire::OpenAi),
            &Facts::default(),
        );
        assert_eq!(body["verbosity"], "low");
        assert!(accepts_verbosity(None, "o3-mini"));
        assert!(!accepts_verbosity(None, "claude-sonnet-4-5"));
    }

    #[test]
    fn a_callers_overrides_have_the_last_word() {
        let model = Model {
            id: "gpt-5".to_string(),
            cost: None,
            max_output: None,
            max_context: None,
            thinking: Some(vec!["none".into(), "low".into(), "high".into()]),
            caps: crate::providers::Caps::default(),
            released: None,
            created: None,
        };
        let base = Facts::from_model("openai", &model);
        assert_eq!(base.reasons, Some(true));
        assert_eq!(base.verbosity, Some(true));
        assert_eq!(offered_levels(&base), ["none", "low", "high"]);

        let reviewed = |provider: Option<&str>, model: &str, mut facts: Facts| {
            if (provider, model) == (Some("openai"), "gpt-5") {
                facts.levels = Some(vec!["low".into(), "xhigh".into()]);
                facts.verbosity = Some(false);
            }
            facts
        };
        let facts = Facts::resolve(Some("openai"), "gpt-5", base.clone(), &reviewed);
        assert_eq!(offered_levels(&facts), ["low", "xhigh"]);
        assert_eq!(facts.verbosity, Some(false));
        assert_eq!(
            Facts::resolve(Some("openai"), "gpt-5", base.clone(), &NoOverrides),
            base
        );

        let none = Model {
            thinking: Some(Vec::new()),
            ..model
        };
        assert_eq!(Facts::from_model("groq", &none).reasons, Some(false));
        assert_eq!(offered_levels(&Facts::default()), PORTABLE_VARIANTS);
    }

    /// A model the facts say does not reason loses the effort whoever serves
    /// it; where the facts are unknown the effort goes through.
    #[test]
    fn a_model_known_not_to_reason_loses_its_effort_on_any_provider() {
        let none = Facts {
            levels: Some(Vec::new()),
            reasons: Some(false),
            ..Facts::default()
        };
        let request =
            json!({"model": "m", "reasoning_effort": "high", "chat_template_kwargs": {"x": 1}});
        for (provider, wire) in [
            ("groq", Wire::OpenAi),
            ("openrouter", Wire::OpenAi),
            ("acme", Wire::OpenAi),
            ("anthropic", Wire::Anthropic),
        ] {
            let target = Target::hosted(provider, "m", wire);
            let mut body = request.clone();
            apply_to_chat(&mut body, &target, &none);
            assert_eq!(body, json!({"model": "m"}), "{provider}");
            let mut body = json!({"model": "m", "reasoning": {"effort": "high"}});
            apply_to_responses(&mut body, &target, &none);
            assert_eq!(body, json!({"model": "m"}), "{provider}");
            let params = upstream_params(&Request::from_chat(&request), &target, &none);
            assert_eq!(params.reasoning_effort, None, "{provider}");
            assert!(params.messages.is_empty(), "{provider}");

            // Unknown facts: today's behaviour, the effort goes through.
            let mut body = request.clone();
            apply_to_chat(&mut body, &target, &Facts::default());
            assert_eq!(body["reasoning_effort"], "high", "{provider}");
            let mut known = request.clone();
            let reasons = Facts {
                reasons: Some(true),
                ..Facts::default()
            };
            apply_to_chat(&mut known, &target, &reasons);
            assert_eq!(known["reasoning_effort"], "high", "{provider}");
        }
        // A model that reasons on the Anthropic wire still gets its thinking.
        let target = Target::hosted("anthropic", "claude-sonnet-4-5", Wire::Anthropic);
        let facts = Facts {
            reasons: Some(true),
            ..Facts::default()
        };
        let params = upstream_params(
            &Request::from_chat(&json!({"reasoning_effort": "high"})),
            &Target {
                max_tokens: Some(8000),
                ..target
            },
            &facts,
        );
        assert!(!params.messages.is_empty());
    }

    #[test]
    fn a_responses_request_is_mapped_in_its_own_spelling() {
        let target = Target::hosted("openai", "gpt-x", Wire::OpenAi);
        let held = |facts: &Facts, body: Value| {
            let mut body = body;
            apply_to_responses(&mut body, &target, facts);
            body
        };
        // What the client set stays, and nothing is added to it.
        let body =
            json!({"model": "m", "reasoning": {"effort": "high"}, "text": {"verbosity": "low"}});
        let facts = Facts {
            verbosity: Some(true),
            reasons: Some(true),
            ..Facts::default()
        };
        assert_eq!(held(&facts, body.clone()), body);
        // A model that takes no verbosity or effort has them taken out, and the
        // objects that held only those go with them.
        let facts = Facts {
            verbosity: Some(false),
            reasons: Some(false),
            ..Facts::default()
        };
        assert_eq!(held(&facts, body), json!({"model": "m"}),);
        // Other keys in those objects stay.
        let body = json!({"reasoning": {"effort": "low", "summary": "auto"}, "text": {"format": {"type": "text"}, "verbosity": "high"}});
        assert_eq!(
            held(&facts, body),
            json!({"reasoning": {"summary": "auto"}, "text": {"format": {"type": "text"}}})
        );
        // A request that asks for nothing is left alone.
        let body = json!({"model": "m", "input": "hi"});
        assert_eq!(held(&Facts::default(), body.clone()), body);
    }

    #[test]
    fn a_responses_null_is_unset_and_a_non_object_is_left_alone() {
        let params = Params {
            reasoning_effort: Some("low".into()),
            verbosity: Some("high".into()),
            ..Params::default()
        };
        let mut body = json!({"reasoning": null, "text": {"verbosity": null}});
        params.apply_to_responses(&mut body);
        assert_eq!(
            body,
            json!({"reasoning": {"effort": "low"}, "text": {"verbosity": "high"}})
        );
        let mut odd = json!({"reasoning": "high", "text": 3});
        params.apply_to_responses(&mut odd);
        assert_eq!(odd, json!({"reasoning": "high", "text": 3}));
    }
}
