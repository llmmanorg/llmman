//! Hybrid model pairs: one model name carrying a local model and a hosted
//! one, with `llmman serve` choosing which serves each request.
//!
//! ```text
//! llmman.hybrid/<local-ref>,<provider>/<hosted-model>
//! llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5
//! ```
//!
//! The reference travels in the same `"model"` field a plain one does,
//! so every surface and integration carries it unchanged.
//! [`crate::cmd::serve::ensure_model`] resolves it to one side's own
//! ordinary reference before anything else runs, so loading, keep-alive,
//! model-name rewriting and provider auth need no third case.
//!
//! [`route`] is mechanical, not semantic: a [`ROUTE_HEADER`] pin wins,
//! otherwise a request too large for the local context goes to the
//! provider, otherwise it stays here. [`queue_overflow`] is a further,
//! opt-in rule for a local model with too many requests waiting. Local is
//! the default because the two mistakes are not equal: a worse local answer
//! is recoverable, data sent to someone else's servers is not.

use crate::providers;
use crate::usage::{Rate, Tokens};

// ---------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------

/// Namespace every hybrid reference is carried under. Like
/// [`crate::providers::REMOTE_PREFIX`], the dotted first segment cannot
/// collide with a real registry host.
pub const HYBRID_PREFIX: &str = "llmman.hybrid/";

/// Separates the local half from the hosted half. Both halves contain
/// slashes and neither may contain a comma (OCI references are
/// `[a-zA-Z0-9._/:-]`, models.dev ids have none), so one `split_once`
/// is unambiguous. [`pair_with_local`] rejects a local name that has one.
const SEPARATOR: char = ',';

/// Request header pinning one request to one side: `local` or `cloud`.
pub const ROUTE_HEADER: &str = "x-llmman-route";

/// The two halves of a hybrid reference, validated as non-empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair<'a> {
    /// An ordinary llmman reference, resolved exactly as if asked for alone.
    pub local: &'a str,
    /// models.dev provider id serving the hosted half.
    pub provider: &'a str,
    /// The hosted model's id, as that provider knows it.
    pub model: &'a str,
}

impl Pair<'_> {
    /// The hosted half as the reference `cmd::serve` routes on.
    pub fn remote_ref(&self) -> String {
        providers::format_remote_ref(self.provider, self.model)
    }

    /// This pair's reference for `side`, with no trace of the pair left.
    pub fn side_ref(&self, side: Side) -> String {
        match side {
            Side::Local => self.local.to_string(),
            Side::Cloud => self.remote_ref(),
        }
    }
}

/// Unchecked inverse of [`split_ref`]; [`pair_with_local`] validates.
fn format_ref(local: &str, provider: &str, model: &str) -> String {
    format!("{HYBRID_PREFIX}{local}{SEPARATOR}{provider}/{model}")
}

/// Splits a [`HYBRID_PREFIX`] reference into its halves, or `None` for
/// any reference that is not one. Purely syntactic: an unknown provider
/// or missing local model is reported by whoever resolves that half.
///
/// The local half must itself be local. Otherwise
/// `llmman.hybrid/llmman.provider/openai/gpt-5,anthropic/claude` would
/// take a `local` pin to OpenAI.
pub fn split_ref(reference: &str) -> Option<Pair<'_>> {
    let rest = reference.strip_prefix(HYBRID_PREFIX)?;
    let (local, remote) = rest.split_once(SEPARATOR)?;
    let (provider, model) = remote.split_once('/')?;
    (!local.is_empty() && !provider.is_empty() && !model.is_empty() && is_local_ref(local))
        .then_some(Pair {
            local,
            provider,
            model,
        })
}

/// Whether `reference` is neither provider-routed nor itself a pair.
fn is_local_ref(reference: &str) -> bool {
    !providers::is_remote_ref(reference) && !reference.starts_with(HYBRID_PREFIX)
}

/// Whether `reference` names a hybrid pair.
pub fn is_hybrid_ref(reference: &str) -> bool {
    split_ref(reference).is_some()
}

/// The reference a local-only operation (preload, unload) should use: a
/// pair's local half, since the hosted half is never loaded; anything
/// else as-is.
pub fn local_half(reference: &str) -> &str {
    split_ref(reference).map_or(reference, |pair| pair.local)
}

/// Pairs a validated [`crate::providers::REMOTE_PREFIX`] reference with
/// a local one. The CLI builds pairs from the hosted reference
/// `--provider`/`--model` already resolved, so no second place has to
/// agree on how a hosted reference is spelled.
pub fn pair_with_local(local: &str, remote_ref: &str) -> anyhow::Result<String> {
    let (provider, model) = providers::split_remote_ref(remote_ref)
        .ok_or_else(|| anyhow::anyhow!("not a provider-routed reference: {remote_ref}"))?;
    anyhow::ensure!(
        !local.is_empty(),
        "a hybrid pair needs a local model as well as {provider}/{model}"
    );
    anyhow::ensure!(
        !local.contains(SEPARATOR),
        "local model {local:?} cannot be paired: {SEPARATOR:?} separates the two halves of a \
         hybrid reference"
    );
    anyhow::ensure!(
        is_local_ref(local),
        "{local:?} is not served on this machine, so it cannot be a pair's local half"
    );
    Ok(format_ref(local, provider, model))
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// The hosted half `--overflow-provider`/`--overflow-model` name: `None`
/// when neither flag is given, an error when only one is, either is
/// blank, or `--provider` is also set. Blank is not absent, as in
/// [`crate::providers::provider_flag`]: `--overflow-model "$M"` with the
/// variable unset must fail rather than silently run local-only.
///
/// `--provider` is refused because it makes `--model` a hosted model,
/// and a pair's local half has to be local (see [`split_ref`]).
pub fn overflow_flags<'a>(
    provider: Option<&'a str>,
    model: Option<&'a str>,
    primary_provider: Option<&str>,
) -> anyhow::Result<Option<(&'a str, &'a str)>> {
    let provider = provider.map(str::trim);
    let model = model.map(str::trim);
    match (provider, model) {
        (None, None) => Ok(None),
        (Some(_), None) => anyhow::bail!(
            "--overflow-provider also needs --overflow-model naming that provider's model"
        ),
        (None, Some(_)) => anyhow::bail!(
            "--overflow-model also needs --overflow-provider (openai, anthropic, openrouter, ...)"
        ),
        (Some(provider), Some(model)) => {
            anyhow::ensure!(
                !provider.is_empty() && !model.is_empty(),
                "--overflow-provider and --overflow-model both need a value"
            );
            anyhow::ensure!(
                primary_provider.is_none(),
                "--overflow-provider pairs a hosted model with the local --model, so it cannot \
                 be combined with --provider: pass the local model as --model."
            );
            Ok(Some((provider, model)))
        }
    }
}

// ---------------------------------------------------------------------------
// Routing policy
// ---------------------------------------------------------------------------

/// Which half of a pair serves one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Local,
    Cloud,
}

impl Side {
    /// How a side is named in a log line and in [`ROUTE_HEADER`].
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Cloud => "cloud",
        }
    }
}

/// Why [`route`] chose the side it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The caller sent [`ROUTE_HEADER`].
    Pinned,
    /// The request is larger than the local side's context can hold.
    Overflow { bytes: u64, budget: u64 },
    /// The local model has as many requests waiting as it is allowed.
    Queue { waiting: u32, limit: u32 },
    /// The local backend refused the request as over its context.
    Refused,
    /// Nothing said otherwise.
    LocalFirst,
}

impl Reason {
    /// How a reason is named in the usage ledger and in a metric label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pinned => "pinned",
            Self::Overflow { .. } => "size",
            Self::Queue { .. } => "queue",
            Self::Refused => "refused",
            Self::LocalFirst => "default",
        }
    }
}

/// One routing decision: the side, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub side: Side,
    pub reason: Reason,
}

/// Applies the policy in the module doc. `request_bytes` is `None` for a
/// request that declared no length, `budget` is `None` when the overflow
/// rule is disabled; both fall through to [`Side::Local`], since an
/// unknown is not evidence a request has to leave the machine.
pub fn route(pin: Option<Side>, request_bytes: Option<u64>, budget: Option<u64>) -> Decision {
    if let Some(side) = pin {
        return Decision {
            side,
            reason: Reason::Pinned,
        };
    }
    match (request_bytes, budget) {
        (Some(bytes), Some(budget)) if bytes > budget => Decision {
            side: Side::Cloud,
            reason: Reason::Overflow { bytes, budget },
        },
        _ => Decision {
            side: Side::Local,
            reason: Reason::LocalFirst,
        },
    }
}

/// What the next request for a local model would find ahead of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backlog {
    /// Loaded: `active` requests hold or wait for one of `slots`.
    Loaded { active: u32, slots: u32 },
    /// Not loaded: `waiting` requests for the load under way, 0 if none is.
    Loading { waiting: u32 },
    /// Nobody knows how many requests it serves at once.
    Unknown,
}

/// Why the next request should not join `backlog`, when `limit` requests may
/// already be waiting. While a model loads every request for it waits; one
/// that finds no load under way always stays, or nothing would ever load.
/// An unknown slot count is not guessed at: the request stays.
pub fn queue_overflow(backlog: Backlog, limit: u32) -> Option<Reason> {
    let (must_wait, waiting) = match backlog {
        Backlog::Loaded { active, slots } => (active >= slots, active.saturating_sub(slots)),
        Backlog::Loading { waiting } => (waiting > 0, waiting),
        Backlog::Unknown => (false, 0),
    };
    (must_wait && waiting >= limit).then_some(Reason::Queue { waiting, limit })
}

/// The window and reply length assumed of a hosted model whose catalog entry
/// has none.
const ASSUMED_CONTEXT: u64 = 200_000;
const ASSUMED_OUTPUT: u32 = 32_768;

/// Most replies to one request an estimate counts: past what providers allow,
/// and small enough not to overflow a day's total.
const MOST_CHOICES: u64 = 1 << 16;

/// What a request says of how much may be written in reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reply {
    limit: Option<u64>,
    choices: Option<u64>,
}

impl Reply {
    /// Reads the token limit `request` sets in one of `limits`, and its `n`.
    /// The largest limit counts, as providers differ in which they heed. One
    /// that is not a positive integer does not.
    pub fn asked(request: Option<&serde_json::Value>, limits: &[&str]) -> Self {
        let count = |field: &str| request?.get(field)?.as_u64().filter(|n| *n > 0);
        Self {
            limit: limits.iter().filter_map(|field| count(field)).max(),
            choices: count("n"),
        }
    }

    /// The most tokens of output from a model whose longest reply is `longest`.
    fn most(self, longest: u64) -> u64 {
        let choices = self.choices.unwrap_or(1).min(MOST_CHOICES);
        self.limit
            .map_or(longest, |limit| limit.min(longest))
            .saturating_mul(choices)
    }
}

/// What a request to a hosted model may cost, in billionths of a dollar.
#[derive(Clone, Debug)]
pub struct Estimate {
    price: providers::Cost,
    /// What `price` is multiplied by.
    multiple: f64,
    input: u64,
    output: u64,
    /// The longest prompt the model takes.
    window: u64,
}

impl Estimate {
    /// For a request of `request_bytes` to `model`: its body at
    /// [`BYTES_PER_TOKEN`], or the whole window when it declared no length,
    /// and the longest reply it lets the model give. `None` without a price.
    pub fn of(model: &providers::Model, request_bytes: Option<u64>, reply: Reply) -> Option<Self> {
        let window = model.max_context.unwrap_or(ASSUMED_CONTEXT);
        Some(Self {
            price: model.cost.clone()?,
            multiple: 1.0,
            input: request_bytes.map_or(window, |b| b.div_ceil(BYTES_PER_TOKEN).min(window)),
            output: reply.most(model.max_output.unwrap_or(ASSUMED_OUTPUT).into()),
            window,
        })
    }

    /// For a model with no known price: nothing.
    pub fn unpriced() -> Self {
        Self {
            price: providers::Cost::flat(0.0, 0.0),
            multiple: 1.0,
            input: 0,
            output: 0,
            window: 0,
        }
    }

    /// The same request in peak hours, where the provider has them.
    pub fn at_peak(self) -> Self {
        Self {
            multiple: self.price.multiple("peak"),
            ..self
        }
    }

    /// The prompt is `bytes` longer.
    pub fn grow(&mut self, bytes: u64) {
        let longer = self.input.saturating_add(bytes.div_ceil(BYTES_PER_TOKEN));
        self.input = longer.min(self.window);
    }

    /// With the longest reply.
    pub fn most(&self) -> u64 {
        self.with_output(self.output)
    }

    /// With a reply cut short after `reply_bytes`, also at
    /// [`BYTES_PER_TOKEN`] and never past the longest. `reported` is what the
    /// provider said of the prompt before that, if anything, and its rate.
    pub fn cut_short(&self, reported: Option<(Tokens, Rate)>, reply_bytes: u64) -> u64 {
        let output = reply_bytes.div_ceil(BYTES_PER_TOKEN).min(self.output);
        match reported {
            Some((tokens, rate)) => rate.cost_nano_usd(&Tokens {
                output: tokens.output.max(output),
                ..tokens
            }),
            None => self.with_output(output),
        }
    }

    /// The prompt counts as written to the cache, and the output as
    /// reasoning, where that costs more.
    fn with_output(&self, output: u64) -> u64 {
        let plain = Tokens::new(self.input, 0, 0, output);
        let cached = Tokens::new(self.input, 0, self.input, output).with_cache_write_1h(self.input);
        let rate = Rate::of(&self.price, self.input).times(self.multiple);
        let cost = |tokens: Tokens| {
            let reasoning = rate.cost_nano_usd(&tokens.with_reasoning(output));
            rate.cost_nano_usd(&tokens).max(reasoning)
        };
        cost(plain).max(cost(cached))
    }
}

/// Reads [`ROUTE_HEADER`]: `None` when absent or blank, an error when
/// present but not a side. An error rather than a fallback, because this
/// is the caller stating where a request may go and a silent guess would
/// send it the wrong way invisibly. Takes raw bytes so a non-UTF-8 value
/// is unreadable, not absent.
pub fn parse_pin(value: Option<&[u8]>) -> anyhow::Result<Option<Side>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let value = std::str::from_utf8(value)
        .map_err(|_| anyhow::anyhow!("{ROUTE_HEADER}: value is not valid UTF-8"))?
        .trim();
    if value.is_empty() {
        return Ok(None);
    }
    match value.to_ascii_lowercase().as_str() {
        "local" => Ok(Some(Side::Local)),
        "cloud" => Ok(Some(Side::Cloud)),
        other => anyhow::bail!(
            "{ROUTE_HEADER}: {other:?} is not a side of a hybrid pair, use \"local\" or \"cloud\""
        ),
    }
}

/// Bytes of request body assumed per token of context. Generous on
/// purpose (JSON-encoded English is nearer 3.5): over-estimating keeps a
/// borderline request local.
const BYTES_PER_TOKEN: u64 = 4;

/// Largest request body the local side is assumed to hold, or `None` to
/// disable the overflow rule. Derived from the context size the daemon
/// starts its backends with, in bytes rather than tokens because the
/// choice is made before any tokenizer exists. `env`
/// (`LLMMAN_HYBRID_LOCAL_BYTES`) sets it outright; `0` disables the rule;
/// unparseable is treated as unset, like the daemon's other numeric
/// variables.
pub fn local_budget_bytes(ctx_size: Option<u32>, env: Option<&str>) -> Option<u64> {
    match local_budget_override(env) {
        Some(bytes) => bytes,
        None => ctx_size.and_then(budget_bytes_for_ctx),
    }
}

/// The budget `env` (`LLMMAN_HYBRID_LOCAL_BYTES`) states outright:
/// `Some(Some(bytes))`, or `Some(None)` for the `0` that disables the
/// overflow rule. `None` when it states none — unset, blank, or
/// unparseable — leaving the budget to be derived from a context size.
///
/// Kept apart from the derived budget so `local_budget` (see
/// cmd::serve::hybrid) can tell them apart: it replaces a derived
/// budget with the local half's real window once loaded, and leaves a
/// stated one alone.
pub fn local_budget_override(env: Option<&str>) -> Option<Option<u64>> {
    let value = env.map(str::trim).filter(|v| !v.is_empty())?;
    match value.parse::<u64>() {
        Ok(0) => Some(None),
        Ok(bytes) => Some(Some(bytes)),
        Err(_) => None,
    }
}

/// The budget a context window of `ctx_size` tokens is worth. `None`
/// for a zero context size, which `LLMMAN_CONTEXT_LENGTH=0` uses to
/// mean the model's trained context.
pub fn budget_bytes_for_ctx(ctx_size: u32) -> Option<u64> {
    (ctx_size > 0).then(|| u64::from(ctx_size).saturating_mul(BYTES_PER_TOKEN))
}

/// [`local_budget_bytes`] against this process's own environment.
pub fn local_budget_bytes_from_env(ctx_size: Option<u32>) -> Option<u64> {
    local_budget_bytes(
        ctx_size,
        std::env::var("LLMMAN_HYBRID_LOCAL_BYTES").ok().as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- References ---------------------------------------------------------

    #[test]
    fn a_pair_round_trips_through_its_reference() {
        let reference = format_ref("gemma4", "anthropic", "claude-sonnet-4-5");
        assert_eq!(
            reference,
            "llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5"
        );
        assert_eq!(
            split_ref(&reference),
            Some(Pair {
                local: "gemma4",
                provider: "anthropic",
                model: "claude-sonnet-4-5",
            })
        );
    }

    /// A local `hf.co/<org>/<repo>` and an openrouter `<vendor>/<model>`
    /// put four slashes in one reference between them.
    #[test]
    fn both_halves_keep_their_own_slashes() {
        let reference = format_ref(
            "hf.co/ggml-org/gemma-3-270m-GGUF",
            "openrouter",
            "z-ai/glm-5",
        );
        let pair = split_ref(&reference).expect("multi-segment halves must parse");
        assert_eq!(pair.local, "hf.co/ggml-org/gemma-3-270m-GGUF");
        assert_eq!(pair.provider, "openrouter");
        assert_eq!(pair.model, "z-ai/glm-5");
    }

    #[test]
    fn a_plain_reference_is_not_a_pair() {
        for reference in [
            "gemma4",
            "hf.co/ggml-org/gemma-3-270m-GGUF",
            "llmman.provider/anthropic/claude-sonnet-4-5",
            // Prefixed, but missing a half or a provider segment.
            "llmman.hybrid/gemma4",
            "llmman.hybrid/gemma4,anthropic",
            "llmman.hybrid/,anthropic/claude",
            "llmman.hybrid/gemma4,/claude",
            "llmman.hybrid/gemma4,anthropic/",
        ] {
            assert_eq!(split_ref(reference), None, "{reference} parsed as a pair");
            assert!(!is_hybrid_ref(reference), "{reference} parsed as a pair");
        }
    }

    /// A `local` pin promises on-machine inference, so a provider-routed
    /// local half must not parse at all.
    #[test]
    fn a_local_half_that_is_not_local_is_not_a_pair() {
        for reference in [
            "llmman.hybrid/llmman.provider/openai/gpt-5,anthropic/claude",
            "llmman.hybrid/llmman.hybrid/a,b/c,anthropic/claude",
        ] {
            assert_eq!(split_ref(reference), None, "{reference} parsed as a pair");
        }
        assert!(pair_with_local(
            "llmman.provider/openai/gpt-5",
            "llmman.provider/anthropic/claude"
        )
        .is_err());
    }

    #[test]
    fn side_ref_yields_an_ordinary_reference_for_either_half() {
        let pair = split_ref("llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5").unwrap();
        assert_eq!(pair.side_ref(Side::Local), "gemma4");
        assert_eq!(
            pair.side_ref(Side::Cloud),
            "llmman.provider/anthropic/claude-sonnet-4-5"
        );
        // Neither is a pair any more, or `ensure_model`'s substitution
        // would loop.
        assert!(!is_hybrid_ref(&pair.side_ref(Side::Local)));
        assert!(!is_hybrid_ref(&pair.side_ref(Side::Cloud)));
    }

    #[test]
    fn local_half_of_a_pair_or_the_reference_itself() {
        assert_eq!(
            local_half("llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5"),
            "gemma4"
        );
        assert_eq!(local_half("gemma4:latest"), "gemma4:latest");
        assert_eq!(
            local_half("llmman.provider/anthropic/claude"),
            "llmman.provider/anthropic/claude"
        );
    }

    #[test]
    fn pair_with_local_wraps_a_provider_reference() {
        let remote = providers::format_remote_ref("anthropic", "claude-sonnet-4-5");
        assert_eq!(
            pair_with_local("gemma4", &remote).unwrap(),
            "llmman.hybrid/gemma4,anthropic/claude-sonnet-4-5"
        );
    }

    #[test]
    fn pair_with_local_rejects_halves_it_could_not_recover() {
        // Not a provider reference at all.
        assert!(pair_with_local("gemma4", "claude-sonnet-4-5").is_err());
        assert!(pair_with_local("", "llmman.provider/anthropic/claude").is_err());
        // A local name carrying the separator would re-split elsewhere.
        assert!(pair_with_local("a,b", "llmman.provider/anthropic/claude").is_err());
    }

    // -- CLI ----------------------------------------------------------------

    #[test]
    fn overflow_flags_need_each_other() {
        assert_eq!(
            overflow_flags(Some("anthropic"), Some("claude"), None).unwrap(),
            Some(("anthropic", "claude"))
        );
        assert_eq!(overflow_flags(None, None, None).unwrap(), None);
        assert_eq!(overflow_flags(None, None, Some("openai")).unwrap(), None);
        let err = overflow_flags(Some("anthropic"), None, None).unwrap_err();
        assert!(err.to_string().contains("--overflow-model"), "{err}");
        let err = overflow_flags(None, Some("claude"), None).unwrap_err();
        assert!(err.to_string().contains("--overflow-provider"), "{err}");
    }

    /// A hosted --model cannot be a pair's local half.
    #[test]
    fn overflow_flags_refuse_a_hosted_primary() {
        let err = overflow_flags(Some("anthropic"), Some("claude"), Some("openai")).unwrap_err();
        assert!(err.to_string().contains("--provider"), "{err}");
    }

    #[test]
    fn overflow_flags_reject_blank_values_and_trim() {
        assert!(overflow_flags(Some(""), Some("claude"), None).is_err());
        assert!(overflow_flags(Some("anthropic"), Some("  "), None).is_err());
        assert_eq!(
            overflow_flags(Some(" anthropic "), Some(" claude "), None).unwrap(),
            Some(("anthropic", "claude"))
        );
    }

    // -- Routing policy -----------------------------------------------------

    #[test]
    fn nothing_in_particular_stays_local() {
        assert_eq!(
            route(None, Some(1024), Some(262_144)),
            Decision {
                side: Side::Local,
                reason: Reason::LocalFirst
            }
        );
    }

    #[test]
    fn a_request_past_the_local_budget_goes_to_the_provider() {
        assert_eq!(
            route(None, Some(262_145), Some(262_144)),
            Decision {
                side: Side::Cloud,
                reason: Reason::Overflow {
                    bytes: 262_145,
                    budget: 262_144
                }
            }
        );
        // Exactly at the budget still fits.
        assert_eq!(route(None, Some(262_144), Some(262_144)).side, Side::Local);
    }

    #[test]
    fn an_unknown_size_or_no_budget_stays_local() {
        assert_eq!(route(None, None, Some(1)).side, Side::Local);
        assert_eq!(route(None, Some(u64::MAX), None).side, Side::Local);
        assert_eq!(route(None, None, None).side, Side::Local);
    }

    #[test]
    fn a_pinned_side_beats_every_other_rule() {
        // Cloud, despite fitting locally.
        assert_eq!(
            route(Some(Side::Cloud), Some(1), Some(u64::MAX)),
            Decision {
                side: Side::Cloud,
                reason: Reason::Pinned
            }
        );
        // Local, despite overflowing.
        assert_eq!(
            route(Some(Side::Local), Some(u64::MAX), Some(1)),
            Decision {
                side: Side::Local,
                reason: Reason::Pinned
            }
        );
    }

    #[test]
    fn the_queue_rule_counts_requests_past_the_slots() {
        let loaded = |active| Backlog::Loaded { active, slots: 2 };
        let queue = |waiting, limit| Some(Reason::Queue { waiting, limit });
        // A free slot is never a queue, even when none may wait.
        assert_eq!(queue_overflow(loaded(1), 0), None);
        assert_eq!(queue_overflow(loaded(2), 0), queue(0, 0));
        // One may wait: the third request does, the fourth goes.
        assert_eq!(queue_overflow(loaded(2), 1), None);
        assert_eq!(queue_overflow(loaded(3), 1), queue(1, 1));
        assert_eq!(queue_overflow(Backlog::Unknown, 0), None);
    }

    #[test]
    fn a_loading_model_counts_all_its_requests_as_waiting() {
        let loading = |waiting| Backlog::Loading { waiting };
        // The first request has to start the load.
        assert_eq!(queue_overflow(loading(0), 0), None);
        assert!(queue_overflow(loading(1), 0).is_some());
        assert_eq!(queue_overflow(loading(1), 2), None);
        assert!(queue_overflow(loading(2), 2).is_some());
    }

    #[test]
    fn an_estimate_covers_the_longest_reply_a_cache_write_and_reasoning() {
        let mut model = providers::Model::new("m");
        let most =
            |model: &_, bytes| Estimate::of(model, bytes, Reply::default()).map(|e| e.most());
        assert_eq!(most(&model, Some(4_000)), None, "no price");
        model.cost = Some(providers::Cost::flat(3.0, 15.0));
        model.max_output = Some(1_000);
        model.max_context = Some(10_000);
        // 1,000 tokens in at $3 and 1,000 out at $15, per million.
        assert_eq!(most(&model, Some(4_000)), Some(18_000_000));
        // No declared length: the whole window. A body past it: no more.
        assert_eq!(most(&model, None), Some(45_000_000));
        assert_eq!(most(&model, Some(1 << 30)), Some(45_000_000));
        model.cost.as_mut().unwrap().cache_write = Some(3.75);
        assert_eq!(most(&model, Some(4_000)), Some(18_750_000));
        // The longer-lived write costs more, and may be the one asked for.
        model.cost.as_mut().unwrap().cache_write_1h = Some(6.0);
        assert_eq!(most(&model, Some(4_000)), Some(21_000_000));
        model.cost.as_mut().unwrap().reasoning = Some(20.0);
        assert_eq!(most(&model, Some(4_000)), Some(26_000_000));
    }

    #[test]
    fn an_estimate_takes_the_requests_own_limit_times_n() {
        let mut model = providers::Model::new("m");
        model.cost = Some(providers::Cost::flat(0.0, 1.0));
        model.max_output = Some(1_000);
        let output = |request: serde_json::Value| {
            let reply = Reply::asked(Some(&request), &["max_completion_tokens", "max_tokens"]);
            Estimate::of(&model, Some(4), reply).unwrap().most() / 1_000
        };
        for (request, tokens) in [
            (serde_json::json!({}), 1_000),
            (serde_json::json!({ "max_tokens": 10 }), 10),
            (serde_json::json!({ "max_completion_tokens": 10 }), 10),
            (serde_json::json!({ "max_tokens": 5_000 }), 1_000),
            (serde_json::json!({ "max_tokens": 10, "n": 3 }), 30),
            (serde_json::json!({ "n": 3 }), 3_000),
            (serde_json::json!({ "max_tokens": 10, "n": 0 }), 10),
            // Either may be the one that is heeded.
            (
                serde_json::json!({ "max_completion_tokens": 10, "max_tokens": 20 }),
                20,
            ),
            (
                serde_json::json!({ "max_completion_tokens": 0, "max_tokens": 20 }),
                20,
            ),
            (serde_json::json!({ "max_tokens": u64::MAX }), 1_000),
            (serde_json::json!({ "n": u64::MAX }), 1_000 * MOST_CHOICES),
        ] {
            assert_eq!(output(request.clone()), tokens, "{request}");
        }
        for ignored in [
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("10"),
            serde_json::Value::Null,
        ] {
            let request = serde_json::json!({ "max_tokens": ignored, "n": ignored });
            assert_eq!(output(request.clone()), 1_000, "{request}");
        }
    }

    #[test]
    fn a_reply_cut_short_costs_the_prompt_and_the_output_so_far() {
        let mut model = providers::Model::new("m");
        model.cost = Some(providers::Cost::flat(3.0, 15.0));
        model.max_output = Some(1_000);
        let estimate = Estimate::of(&model, Some(4_000), Reply::default()).unwrap();
        assert_eq!(estimate.cut_short(None, 0), 3_000_000);
        assert_eq!(estimate.cut_short(None, 397), 4_500_000);
        assert_eq!(estimate.cut_short(None, 1 << 30), estimate.most());
        // The provider's own prompt count, with a placeholder for the output.
        let rate = Rate::of(model.cost.as_ref().unwrap(), 10);
        let reported = Some((Tokens::new(10, 0, 0, 1), rate));
        assert_eq!(estimate.cut_short(reported, 0), 45_000);
        assert_eq!(estimate.cut_short(reported, 400), 1_530_000);
    }

    #[test]
    fn a_prompt_grows_to_the_models_window_at_most() {
        let mut model = providers::Model::new("m");
        model.cost = Some(providers::Cost::flat(3.0, 15.0));
        model.max_context = Some(2_000);
        let mut estimate = Estimate::of(&model, Some(4_000), Reply::default()).unwrap();
        estimate.grow(2_000);
        assert_eq!(estimate.cut_short(None, 0), 4_500_000);
        estimate.grow(1 << 30);
        assert_eq!(estimate.cut_short(None, 0), 6_000_000);
        let mut whole = Estimate::of(&model, None, Reply::default()).unwrap();
        whole.grow(4_000);
        assert_eq!(whole.cut_short(None, 0), 6_000_000);
    }

    #[test]
    fn an_estimate_doubles_in_peak_hours_where_the_provider_charges_double() {
        let mut model = providers::Model::new("m");
        model.max_output = Some(1_000);
        for (modes, multiple) in [(vec![], 1), (vec![("peak".to_string(), 2.0)], 2)] {
            model.cost = Some(providers::Cost {
                modes,
                ..providers::Cost::flat(3.0, 15.0)
            });
            let estimate = Estimate::of(&model, Some(4_000), Reply::default()).unwrap();
            assert_eq!(estimate.most(), 18_000_000);
            let peak = estimate.at_peak();
            assert_eq!(peak.most(), 18_000_000 * multiple);
            assert_eq!(peak.cut_short(None, 0), 3_000_000 * multiple);
        }
    }

    #[test]
    fn parse_pin_reads_both_sides_case_insensitively() {
        assert_eq!(parse_pin(Some(b"local")).unwrap(), Some(Side::Local));
        assert_eq!(parse_pin(Some(b" Local ")).unwrap(), Some(Side::Local));
        assert_eq!(parse_pin(Some(b"cloud")).unwrap(), Some(Side::Cloud));
        assert_eq!(parse_pin(Some(b"CLOUD")).unwrap(), Some(Side::Cloud));
    }

    #[test]
    fn parse_pin_treats_absent_and_blank_alike() {
        assert_eq!(parse_pin(None).unwrap(), None);
        assert_eq!(parse_pin(Some(b"")).unwrap(), None);
        assert_eq!(parse_pin(Some(b"   ")).unwrap(), None);
    }

    /// Only the two documented spellings are accepted; a misspelled pin
    /// must not fall back to either side.
    #[test]
    fn parse_pin_rejects_anything_that_is_not_a_side() {
        for value in [
            &b"locl"[..],
            b"on-device",
            b"remote",
            b"true",
            b"cloud,local",
            // Present but not UTF-8: unreadable, not absent.
            &[0xff, 0xfe][..],
        ] {
            let err = parse_pin(Some(value)).expect_err("must not parse as a side");
            assert!(
                err.to_string().contains(ROUTE_HEADER),
                "error must name the header: {err}"
            );
        }
    }

    // -- Local budget -------------------------------------------------------

    #[test]
    fn the_budget_follows_the_daemons_own_context_length() {
        assert_eq!(local_budget_bytes(Some(65536), None), Some(262_144));
        assert_eq!(local_budget_bytes(Some(4096), None), Some(16_384));
    }

    /// `LLMMAN_CONTEXT_LENGTH=0` defers to the trained context.
    #[test]
    fn no_context_length_means_no_budget() {
        assert_eq!(local_budget_bytes(None, None), None);
        assert_eq!(local_budget_bytes(Some(0), None), None);
    }

    #[test]
    fn the_environment_overrides_the_estimate() {
        assert_eq!(local_budget_bytes(Some(65536), Some("1024")), Some(1024));
        assert_eq!(local_budget_bytes(None, Some("1024")), Some(1024));
    }

    #[test]
    fn zero_disables_the_overflow_rule_entirely() {
        assert_eq!(local_budget_bytes(Some(65536), Some("0")), None);
        assert_eq!(route(None, Some(u64::MAX), None).side, Side::Local);
    }

    /// The two halves the daemon composes at startup have to agree:
    /// `local_budget_override` marks exactly the inputs on which
    /// `local_budget_bytes` ignores the context size, since that flag is
    /// what stops a loaded model's own window replacing a stated budget
    /// (see `local_budget` in cmd::serve::hybrid).
    #[test]
    fn an_override_is_flagged_exactly_when_it_ignores_the_context_size() {
        for env in [None, Some("1024"), Some("0"), Some("lots"), Some("  ")] {
            let derived = local_budget_bytes(Some(4096), env);
            let stated = local_budget_override(env);
            assert_eq!(
                stated.is_some(),
                derived != Some(16_384),
                "{env:?} is flagged as stated but derived {derived:?}"
            );
            if let Some(stated) = stated {
                assert_eq!(stated, derived, "{env:?}");
            }
        }
    }

    #[test]
    fn an_unparseable_override_falls_back_to_the_estimate() {
        assert_eq!(local_budget_bytes(Some(4096), Some("lots")), Some(16_384));
        assert_eq!(local_budget_bytes(Some(4096), Some("-1")), Some(16_384));
        assert_eq!(local_budget_bytes(Some(4096), Some("  ")), Some(16_384));
    }

    #[test]
    fn an_absurd_context_length_does_not_overflow_the_budget() {
        assert_eq!(
            local_budget_bytes(Some(u32::MAX), None),
            Some(u64::from(u32::MAX) * 4)
        );
    }
}
