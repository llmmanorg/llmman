//! Token accounting: what a reply reported, and what it cost.
//!
//! [`Decoder`] reads any dialect's reply, streamed or whole, into [`Tokens`]
//! (cached tokens counted inside `input` whatever the wire), and [`Rate`] and
//! [`Cost::nano_usd`] price them. A caller that bills what it reads builds the
//! decoder [`Decoder::metered`] and takes [`Evidence`]: the tokens, a
//! [`Presence`] saying which counters the reply named (zero and unreported
//! differ), and whether the counts are final or a running tally.
//! [`Decoder::unexplained`] is what the reply's total has beyond them.
//!
//! ```
//! use llmman::providers::Cost;
//! use llmman::usage::{Decoder, Dialect, Rate};
//!
//! let body = br#"{"usage":{"input_tokens":100,"output_tokens":20,"cache_read_input_tokens":50}}"#;
//! let tokens = Decoder::document(Dialect::Anthropic).read_all(body).unwrap();
//! assert_eq!((tokens.input, tokens.cache_read, tokens.output), (150, 50, 20));
//!
//! let price = Cost::flat(3.0, 15.0);
//! assert!((Rate::of(&price, tokens.input).cost(&tokens) - 0.000_75).abs() < 1e-9);
//! assert_eq!(price.nano_usd(&tokens), 750_000, "billionths of a dollar, rounded up");
//!
//! let mut decoder = Decoder::stream(Dialect::OpenAi).metered();
//! decoder.observe(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12}}\n\n");
//! let evidence = decoder.evidence().unwrap();
//! assert!(evidence.presence.input && !evidence.presence.output && evidence.complete);
//! ```
//!
//! The ledger file (`usage.jsonl`) is the daemon's: `llmman serve` appends a
//! line per reply that reports usage or exceeds a decoder limit. The raw
//! ledger marks the latter with `overflowed`. `LLMMAN_NOUSAGE` turns it off.

#[cfg(feature = "daemon")]
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::providers::Cost;
use crate::wire::openai::{billed_output, leaves_thinking_out};

pub const FILE: &str = "usage.jsonl";

#[cfg(feature = "daemon")]
pub fn path() -> anyhow::Result<PathBuf> {
    crate::promptlog::beside_store(FILE)
}

#[cfg(feature = "daemon")]
pub fn enabled_from_env() -> bool {
    !crate::env_flag_set("LLMMAN_NOUSAGE")
}

/// One request's token counts; the cache counts are parts of `input`,
/// `reasoning` of `output`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tokens {
    pub input: u64,
    /// Read from a prompt cache (a provider's, or llama-server's KV cache).
    #[serde(default)]
    pub cache_read: u64,
    /// Written to a provider's prompt cache.
    #[serde(default)]
    pub cache_write: u64,
    /// The part of `cache_write` written with the longer lifetime some
    /// providers offer, which they price above the default one.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_write_1h: u64,
    pub output: u64,
    #[serde(default)]
    pub reasoning: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Tokens {
    /// Clamps the cache counts into `input`, so an over-report never
    /// bills a token twice.
    pub fn new(input: u64, cache_read: u64, cache_write: u64, output: u64) -> Self {
        let cache_read = cache_read.min(input);
        let cache_write = cache_write.min(input - cache_read);
        Self {
            input,
            cache_read,
            cache_write,
            cache_write_1h: 0,
            output,
            reasoning: 0,
        }
    }

    /// With `cache_write_1h` of the cache writes, clamped into them.
    pub fn with_cache_write_1h(self, cache_write_1h: u64) -> Self {
        Self {
            cache_write_1h: cache_write_1h.min(self.cache_write),
            ..self
        }
    }

    /// With `reasoning` of the output tokens, clamped into it.
    pub fn with_reasoning(self, reasoning: u64) -> Self {
        Self {
            reasoning: reasoning.min(self.output),
            ..self
        }
    }

    /// Prompt tokens billed at the plain input rate.
    pub fn uncached(&self) -> u64 {
        self.input
            .saturating_sub(self.cache_read)
            .saturating_sub(self.cache_write)
    }

    pub fn add(&mut self, other: &Self) {
        self.input = self.input.saturating_add(other.input);
        self.cache_read = self.cache_read.saturating_add(other.cache_read);
        self.cache_write = self.cache_write.saturating_add(other.cache_write);
        self.cache_write_1h = self.cache_write_1h.saturating_add(other.cache_write_1h);
        self.output = self.output.saturating_add(other.output);
        self.reasoning = self.reasoning.saturating_add(other.reasoning);
    }
}

/// The rates a request was charged, USD per million tokens, all filled
/// in so `rate` alone explains `cost`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rate {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
    /// What the longer-lived cache writes cost, where the catalog says;
    /// otherwise they are charged at `cache_write`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h: Option<f64>,
    pub reasoning: f64,
}

impl Rate {
    /// The highest tier `input` is past (exclusive, as opencode reads
    /// models.dev), else the base price. A rate the tier lacks is the base
    /// one; a cache rate the catalog lacks is the input rate, a reasoning
    /// rate the output rate.
    pub fn of(cost: &Cost, input: u64) -> Self {
        let price = cost
            .tiers
            .iter()
            .rev()
            .find(|t| input > t.above)
            .map_or(cost, |t| &t.price);
        Self {
            input: price.input,
            output: price.output,
            cache_read: price.cache_read.or(cost.cache_read).unwrap_or(price.input),
            cache_write: price
                .cache_write
                .or(cost.cache_write)
                .unwrap_or(price.input),
            cache_write_1h: price.cache_write_1h.or(cost.cache_write_1h),
            reasoning: price.reasoning.or(cost.reasoning).unwrap_or(price.output),
        }
    }

    /// Every rate times `factor`.
    pub(crate) fn times(self, factor: f64) -> Self {
        Self {
            input: self.input * factor,
            output: self.output * factor,
            cache_read: self.cache_read * factor,
            cache_write: self.cache_write * factor,
            cache_write_1h: self.cache_write_1h.map(|rate| rate * factor),
            reasoning: self.reasoning * factor,
        }
    }

    /// US dollars.
    pub fn cost(&self, tokens: &Tokens) -> f64 {
        let long = tokens.cache_write_1h;
        (tokens.uncached() as f64 * self.input
            + tokens.cache_read as f64 * self.cache_read
            + tokens.cache_write.saturating_sub(long) as f64 * self.cache_write
            + long as f64 * self.cache_write_1h.unwrap_or(self.cache_write)
            + tokens.output.saturating_sub(tokens.reasoning) as f64 * self.output
            + tokens.reasoning as f64 * self.reasoning)
            / 1_000_000.0
    }

    /// Billionths of a US dollar, rounded up so a request is never
    /// under-charged. Rates are first rounded to whole billionths per million
    /// tokens and summed in integers, so the amount does not depend on the
    /// order a ledger adds in. Saturates at `u64::MAX`.
    pub fn cost_nano_usd(&self, tokens: &Tokens) -> u64 {
        fn nanos(usd_per_million: f64) -> u128 {
            (usd_per_million * 1e9).round() as u128
        }
        // A configured rate can be anything: saturate rather than overflow.
        let part = |count: u64, rate: u128| u128::from(count).saturating_mul(rate);
        let write = nanos(self.cache_write);
        let scaled = [
            part(tokens.uncached(), nanos(self.input)),
            part(tokens.cache_read, nanos(self.cache_read)),
            part(
                tokens.cache_write.saturating_sub(tokens.cache_write_1h),
                write,
            ),
            part(
                tokens.cache_write_1h,
                self.cache_write_1h.map_or(write, nanos),
            ),
            part(
                tokens.output.saturating_sub(tokens.reasoning),
                nanos(self.output),
            ),
            part(tokens.reasoning, nanos(self.reasoning)),
        ]
        .into_iter()
        .fold(0u128, u128::saturating_add);
        u64::try_from(scaled.div_ceil(1_000_000)).unwrap_or(u64::MAX)
    }
}

impl Cost {
    /// What `tokens` cost at this price, in billionths of a US dollar, at
    /// the tier the prompt falls in ([`Rate::cost_nano_usd`]).
    pub fn nano_usd(&self, tokens: &Tokens) -> u64 {
        Rate::of(self, tokens.input).cost_nano_usd(tokens)
    }
}

/// A ledger entry with reported token counts.
pub type Entry = LedgerEntry<Tokens>;

/// The raw ledger can also record a reply whose counts were lost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LedgerEntry<T> {
    /// The prompt log's id for the request when it has one.
    pub id: String,
    /// RFC 3339, UTC, when the request arrived.
    pub time: String,
    pub route: String,
    /// What served it; for a hybrid pair, the half that answered.
    pub model: String,
    /// `null` for a local model or a peer.
    #[serde(default)]
    pub provider: Option<String>,
    /// `User-Agent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub tokens: T,
    /// The price at the time; absent (not zero) where there is none, or
    /// where `cost` is what the provider said it charged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<Rate>,
    /// US dollars.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
}

impl<T: Copy + Into<Option<Tokens>>> LedgerEntry<T> {
    pub fn price(&mut self, cost: &Cost) {
        let Some(tokens) = self.tokens.into() else {
            return;
        };
        let rate = Rate::of(cost, tokens.input);
        self.cost = Some(rate.cost(&tokens));
        self.rate = Some(rate);
    }
}

/// The raw ledger also shows readings lost to a limit. A null token
/// report stays out of the regular reader and its totals.
#[cfg(feature = "daemon")]
#[derive(Serialize, Deserialize)]
pub(crate) struct LedgerLine<E = LedgerEntry<Option<Tokens>>> {
    #[serde(flatten)]
    pub entry: E,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub overflowed: bool,
    /// Why a hybrid pair's hosted half served this
    /// ([`crate::hybrid::Reason::as_str`]); absent for anything else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<String>,
}

#[cfg(feature = "daemon")]
impl<E: Serialize> LedgerLine<E> {
    pub(crate) fn append(&self, path: &Path) -> std::io::Result<()> {
        crate::promptlog::append_line(path, self)
    }
}

#[cfg(feature = "daemon")]
pub fn append(path: &Path, entry: &Entry) -> std::io::Result<()> {
    LedgerLine {
        entry,
        overflowed: false,
        hybrid: None,
    }
    .append(path)
}

#[cfg(feature = "daemon")]
pub fn read(path: &Path) -> std::io::Result<Vec<Entry>> {
    crate::promptlog::read_lines(path)
}

/// The local calendar day of an RFC 3339 time.
#[cfg(feature = "daemon")]
pub(crate) fn local_day(time: &str) -> Option<chrono::NaiveDate> {
    chrono::DateTime::parse_from_rfc3339(time)
        .ok()
        .map(|t| t.with_timezone(&chrono::Local).date_naive())
}

/// A ledger entry's dollars in billionths, rounded up.
#[cfg(feature = "daemon")]
pub(crate) fn nano_usd(usd: f64) -> u64 {
    (usd * 1e9).ceil() as u64
}

/// What hybrid pairs spent on their hosted halves on `day` (local time), in
/// billionths of a dollar.
#[cfg(feature = "daemon")]
pub(crate) fn hybrid_spend(lines: &[LedgerLine], day: chrono::NaiveDate) -> u64 {
    lines
        .iter()
        .filter(|l| l.hybrid.is_some() && local_day(&l.entry.time) == Some(day))
        .filter_map(|l| l.entry.cost.map(nano_usd))
        .fold(0, u64::saturating_add)
}

// ---------------------------------------------------------------------------
// Reading usage off a reply
// ---------------------------------------------------------------------------

pub use crate::wire::Dialect;

impl Dialect {
    /// The dialect of a route template, or `None` if it reports no usage.
    pub fn of_route(route: &str) -> Option<Self> {
        match route {
            "/api/chat" | "/api/generate" | "/api/embed" => Some(Self::Ollama),
            "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings"
            | "/v1/rerank"
            | "/infill" => Some(Self::OpenAi),
            "/v1/messages" => Some(Self::Anthropic),
            "/v1/responses" => Some(Self::Responses),
            "/v1beta/models/*path" | "/gemini/:model/*gemini_path" => Some(Self::Gemini),
            _ => None,
        }
    }

    /// One is in every line that carries usage, so token deltas are never
    /// parsed.
    fn markers(self) -> &'static [&'static [u8]] {
        match self {
            Self::Ollama => &[b"eval_count"],
            // llama-server's `timings`, sent unasked.
            Self::OpenAi => &[b"usage", b"timings"],
            // `message_stop` closes the stream the last `message_delta` is in.
            Self::Anthropic => &[b"usage", b"message_stop"],
            // See `is_responses_end`: these close a stream, usage or not.
            Self::Responses => &[
                b"usage",
                b"\"response.completed\"",
                b"\"response.incomplete\"",
                b"\"response.failed\"",
            ],
            Self::Gemini => &[b"usage"],
        }
    }
}

/// Whether a reply of this content type is a stream of events or lines.
pub(crate) fn is_stream(content_type: Option<&str>) -> bool {
    let essence = content_type
        .and_then(|ct| ct.split(';').next())
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    essence == "text/event-stream" || essence.ends_with("ndjson")
}

/// Which counters a reply reported: a counter left out reads as zero in
/// [`Tokens`], and this keeps zero and unreported apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Presence {
    pub input: bool,
    pub output: bool,
    pub cache_read: bool,
    pub cache_write: bool,
    pub cache_write_1h: bool,
    pub reasoning: bool,
}

impl Presence {
    /// The two counts nearly every report carries, and no other.
    pub const INPUT_OUTPUT: Self = Self {
        input: true,
        output: true,
        cache_read: false,
        cache_write: false,
        cache_write_1h: false,
        reasoning: false,
    };

    /// Also those `other` names.
    fn add(&mut self, other: Self) {
        self.input |= other.input;
        self.output |= other.output;
        self.cache_read |= other.cache_read;
        self.cache_write |= other.cache_write;
        self.cache_write_1h |= other.cache_write_1h;
        self.reasoning |= other.reasoning;
    }
}

/// What a reply said about its own cost in tokens, and how far to trust it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evidence {
    pub tokens: Tokens,
    pub presence: Presence,
    /// Whether the upstream marked these counts as its last word, as
    /// opposed to a running tally a stream can still change or end
    /// without. A whole reply is always complete.
    pub complete: bool,
}

/// Which completion choices still owe a finish reason, in fixed space even for
/// an untrusted `n` (past 128 choices nothing is tracked).
#[derive(Clone, Copy, Debug)]
pub struct ChoiceFinishes {
    count: u64,
    remaining: u128,
}

impl ChoiceFinishes {
    pub fn new(count: u64) -> Self {
        let remaining = match count {
            1..=128 => u128::MAX >> (128 - count),
            _ => 0,
        };
        Self { count, remaining }
    }

    /// Records the finishes in a chunk's `choices`, and says whether the chunk
    /// holds nothing else and every choice now has one. A missing index is
    /// unambiguous only for a single choice.
    pub fn observe(&mut self, choices: &[Value]) -> bool {
        if !(1..=128).contains(&self.count) || choices.is_empty() {
            return false;
        }
        let mut only_finishes = true;
        for choice in choices {
            let index = match choice.get("index") {
                Some(i) => i.as_u64(),
                None => (self.count == 1).then_some(0),
            };
            if let Some(i) =
                index.filter(|&i| i < self.count && choice["finish_reason"].is_string())
            {
                self.remaining &= !(1u128 << i);
            } else {
                only_finishes = false;
            }
        }
        only_finishes && self.remaining == 0
    }

    /// Whether a choice that can be tracked has yet to finish.
    pub fn pending(&self) -> bool {
        (1..=128).contains(&self.count) && self.remaining != 0
    }
}

/// Whether a streamed event of this `type` is the last one of its Responses
/// or Messages reply: the one that carries, or closes, the final usage.
pub fn is_terminal_event(kind: &str) -> bool {
    is_responses_end(kind) || kind == "message_stop"
}

/// Whether a streamed Responses event of this `type` ends its reply, the
/// last word on its usage whether it completed, fell short or failed.
pub fn is_responses_end(kind: &str) -> bool {
    matches!(
        kind,
        "response.completed" | "response.incomplete" | "response.failed"
    )
}

/// Longest stream line parsed (`response.completed` repeats the output).
pub(crate) const LINE_LIMIT: usize = 16 * 1024 * 1024;
/// Largest whole body parsed.
pub const BODY_LIMIT: usize = 64 * 1024 * 1024;
/// Longer lines can't be the usage chunk, so `Strip` doesn't hold them.
const STRIP_LINE_LIMIT: usize = 64 * 1024;

/// Reads what a provider says it charged off its `usage` object, in US dollars.
type Charge = fn(&Value) -> Option<f64>;

/// The [`Charge`] of a provider known to report one. A zero is not taken for
/// one, so the catalog decides whether a model is free.
fn charge_of(provider: &str) -> Option<Charge> {
    fn amount(u: &Value, ptr: &str) -> Option<f64> {
        let amount = u.pointer(ptr)?.as_f64()?;
        (amount.is_finite() && amount >= 0.0).then_some(amount)
    }
    let charge: Charge = match provider {
        // With the caller's own key behind it, `cost` is OpenRouter's fee
        // alone and the provider behind it bills the rest.
        "openrouter" => |u| {
            let cost = amount(u, "/cost")?;
            if u["is_byok"] == true {
                return Some(cost + amount(u, "/cost_details/upstream_inference_cost")?);
            }
            Some(cost)
        },
        "xai" => |u| Some(amount(u, "/cost_in_usd_ticks")? / 1e10),
        _ => return None,
    };
    Some(charge)
}

/// Counts as the dialect reported them.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    input: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
    output: Option<u64>,
    reasoning: Option<u64>,
    /// The cache writes by lifetime, which replace the aggregate in
    /// `cache_write` when they say anything: 5 minutes and 1 hour in the
    /// Messages API, 30 minutes and 12 hours in OpenAI's.
    write_5m: Option<u64>,
    write_1h: Option<u64>,
    /// US dollars, where the provider says ([`charge_of`]).
    charge: Option<f64>,
    /// [`Decoder::unexplained`].
    unexplained: u64,
}

impl Counts {
    /// The cache writes and the long-lived part of them. A positive
    /// breakdown by lifetime wins over the aggregate, so the same tokens
    /// are never counted twice; an all-zero one gives way to it.
    fn writes(&self) -> (Option<u64>, Option<u64>) {
        let breakdown = self.breakdown();
        if breakdown.unwrap_or(0) > 0 || self.cache_write.is_none() {
            (breakdown, self.write_1h)
        } else {
            (self.cache_write, None)
        }
    }

    /// The cache writes summed over the lifetimes, if any were named.
    fn breakdown(&self) -> Option<u64> {
        (self.write_5m.is_some() || self.write_1h.is_some()).then(|| {
            self.write_5m
                .unwrap_or(0)
                .saturating_add(self.write_1h.unwrap_or(0))
        })
    }

    fn tokens(&self, dialect: Dialect) -> Tokens {
        let (written, written_1h) = self.writes();
        let read = self.cache_read.unwrap_or(0);
        let write = written.unwrap_or(0);
        let mut input = self.input.unwrap_or(0);
        if dialect == Dialect::Anthropic {
            input = input.saturating_add(read).saturating_add(write);
        }
        Tokens::new(input, read, write, self.output.unwrap_or(0))
            .with_cache_write_1h(written_1h.unwrap_or(0))
            .with_reasoning(self.reasoning.unwrap_or(0))
    }

    fn presence(&self) -> Presence {
        let (written, written_1h) = self.writes();
        Presence {
            input: self.input.is_some(),
            output: self.output.is_some(),
            cache_read: self.cache_read.is_some(),
            cache_write: written.is_some(),
            cache_write_1h: written_1h.is_some(),
            reasoning: self.reasoning.is_some(),
        }
    }

    /// Takes the counts a Messages `usage` object names over those in hand.
    fn read_messages(&mut self, u: &Value, placeholder_output: bool) {
        let set = |field: &mut Option<u64>, key: &str| {
            if let Some(value) = u.get(key).and_then(Value::as_u64) {
                *field = Some(value);
            }
        };
        let written_before = self.cache_write;
        set(&mut self.input, "input_tokens");
        set(&mut self.cache_read, "cache_read_input_tokens");
        set(&mut self.cache_write, "cache_creation_input_tokens");
        if !placeholder_output {
            set(&mut self.output, "output_tokens");
        }
        if let Some(by_lifetime) = u.get("cache_creation").filter(|b| b.is_object()) {
            self.write_5m = count(by_lifetime, "/ephemeral_5m_input_tokens");
            self.write_1h = count(by_lifetime, "/ephemeral_1h_input_tokens");
        } else if self.cache_write != written_before {
            // A changed aggregate with no breakdown of its own
            // supersedes the breakdown an earlier event gave.
            (self.write_5m, self.write_1h) = (None, None);
        }
    }
}

/// A Messages reply billed as several runs of the model: one that compacted
/// its context leaves that run out of the top-level counts.
#[derive(Clone, Copy, Debug, Default)]
struct Passes {
    total: Tokens,
    /// The counters any run named.
    presence: Presence,
    /// The longest prompt of any run, which picks the price tier.
    longest: u64,
}

impl Passes {
    /// The sum of `usage.iterations`, if every one of them can be read.
    fn of(u: &Value) -> Option<Self> {
        let iterations = u.get("iterations")?.as_array()?;
        let mut passes = Self::default();
        for iteration in iterations {
            let mut counts = Counts::default();
            counts.read_messages(iteration, false);
            counts.input.and(counts.output)?;
            let tokens = counts.tokens(Dialect::Anthropic);
            passes.longest = passes.longest.max(tokens.input);
            passes.total.add(&tokens);
            passes.presence.add(counts.presence());
        }
        (!iterations.is_empty()).then_some(passes)
    }
}

/// The unsigned integer at JSON pointer `ptr` in `v`.
fn count(v: &Value, ptr: &str) -> Option<u64> {
    v.pointer(ptr).and_then(Value::as_u64)
}

/// The counts of an OpenAI `usage` object, spelled `prompt_tokens` and
/// `completion_tokens` (Chat) or `input_tokens` and `output_tokens` (Responses).
/// `lenient` takes either, Responses first, and one count alone; otherwise the
/// dialect's own spelling and an input count are required. `generated` and
/// `thinking_apart` say how to read the total ([`billed_output`]).
fn openai_counts(
    u: &Value,
    dialect: Dialect,
    lenient: bool,
    generated: bool,
    thinking_apart: bool,
) -> Option<Counts> {
    let n = |ptr: &str| count(u, ptr);
    let first = |ptrs: &[&str]| ptrs.iter().find_map(|ptr| n(ptr));
    let responses = dialect == Dialect::Responses;
    let (input, output) = match (lenient, responses) {
        (true, _) => (
            first(&["/input_tokens", "/prompt_tokens"]),
            first(&["/output_tokens", "/completion_tokens"]),
        ),
        (false, true) => (n("/input_tokens"), n("/output_tokens")),
        (false, false) => (n("/prompt_tokens"), n("/completion_tokens")),
    };
    if input.is_none() && (!lenient || output.is_none()) {
        return None;
    }
    let (read, write, reasoning): (&[&str], &[&str], &[&str]) = match (lenient, responses) {
        (true, _) => (
            &[
                "/input_tokens_details/cached_tokens",
                "/prompt_tokens_details/cached_tokens",
                // DeepSeek's.
                "/prompt_cache_hit_tokens",
            ],
            &[
                "/input_tokens_details/cache_write_tokens",
                "/prompt_tokens_details/cache_write_tokens",
            ],
            &[
                "/output_tokens_details/reasoning_tokens",
                "/completion_tokens_details/reasoning_tokens",
            ],
        ),
        (false, true) => (
            &["/input_tokens_details/cached_tokens"],
            &["/input_tokens_details/cache_write_tokens"],
            &["/output_tokens_details/reasoning_tokens"],
        ),
        (false, false) => (
            &[
                "/prompt_tokens_details/cached_tokens",
                "/prompt_cache_hit_tokens",
            ],
            // OpenRouter's, and llmman's from an Anthropic provider.
            &["/prompt_tokens_details/cache_write_tokens"],
            &["/completion_tokens_details/reasoning_tokens"],
        ),
    };
    let reasoning = first(reasoning);
    let total = n("/total_tokens").unwrap_or(0);
    // Without the input, or in a reply that has no output, the rest of a
    // total is not thinking.
    let readable = input.is_some() && generated;
    let billed = billed_output(
        input.unwrap_or(0),
        output.unwrap_or(0),
        reasoning,
        if readable { total } else { 0 },
        thinking_apart,
    );
    let unexplained = if readable {
        billed.unexplained
    } else {
        total
            .saturating_sub(input.unwrap_or(0))
            .saturating_sub(billed.output)
    };
    let cache_write = first(write);
    let write_1h = first(&[
        "/input_tokens_details/cache_write_tokens_details/ttl_12h_tokens",
        "/prompt_tokens_details/cache_write_tokens_details/ttl_12h_tokens",
    ]);
    Some(Counts {
        input,
        output: (output.is_some() || billed.output > 0).then_some(billed.output),
        cache_read: first(read),
        cache_write,
        write_5m: write_1h.map(|long| cache_write.unwrap_or(0).saturating_sub(long)),
        write_1h,
        reasoning: billed.reasoning,
        charge: None,
        unexplained,
    })
}

/// Whether the OpenAI reply or chunk `v`, whose usage is `u`, is of a
/// generation. An embeddings or rerank reply is a list with no output.
fn generated(v: &Value, u: &Value) -> bool {
    let names_output = ["/completion_tokens", "/output_tokens"]
        .iter()
        .any(|ptr| count(u, ptr).is_some());
    let list = v["data"].is_array() || v["results"].is_array();
    v["choices"].is_array() || (names_output && !list)
}

/// Reads token usage off a reply as it streams past, holding only the
/// current line (or a whole-document body). With `strip`, it also drops
/// the choiceless usage chunk the daemon asked for on a client's behalf.
///
/// [`Decoder::tokens`] is what a ledger wants: whatever the reply reported,
/// as it reads best. A caller that bills what it reads asks for
/// [`Decoder::metered`] and takes [`Decoder::evidence`], which also says
/// which counters were reported and whether they are final.
pub struct Decoder {
    dialect: Dialect,
    /// SSE or NDJSON rather than one JSON document.
    lines: bool,
    buf: Vec<u8>,
    /// The current line is over the limit and is being skipped.
    skipping: bool,
    finished: bool,
    counts: Counts,
    /// Set, these replace the tokens in `counts` and their presence.
    passes: Option<Passes>,
    charge: Option<Charge>,
    /// The provider counts thinking in the total alone.
    thinking_apart: bool,
    /// How the reply says it was served, a name in [`Cost::modes`].
    mode: Option<String>,
    /// Served in the US only.
    us_only: bool,
    strip: Option<Strip>,
    metered: bool,
    line_limit: usize,
    /// Some line or body went over its limit.
    limit_hit: bool,
    /// Metered and over a limit: nothing more is read.
    halted: bool,
    finishes: ChoiceFinishes,
    several_choices: bool,
    /// The counts in hand were the last of their kind: a closing event, the
    /// usage of a chunk that finishes every choice, a whole document.
    complete: bool,
    /// An OpenAI `usage` object was accepted, which a timings report from
    /// llama-server must not replace.
    reported: bool,
    /// A Messages stream's `message_stop` has come.
    stopped: bool,
    /// A Messages stream's `message_delta` has reported the output.
    delta_output: bool,
    /// The reply said it was over ([`Decoder::ended`]).
    closed: bool,
    /// The reply said it failed, after a success status.
    failed: bool,
    generation: Option<Duration>,
}

impl Decoder {
    /// A decoder for an SSE or NDJSON stream of `dialect`.
    pub fn stream(dialect: Dialect) -> Self {
        Self::of(dialect, true, false)
    }

    /// A decoder for a reply of `dialect` held as one JSON document.
    pub fn document(dialect: Dialect) -> Self {
        Self::of(dialect, false, false)
    }

    /// Reads `body`, a whole reply or the whole stream, and returns what it
    /// reported.
    pub fn read_all(mut self, body: &[u8]) -> Option<Tokens> {
        self.feed(bytes::Bytes::copy_from_slice(body));
        self.finish();
        self.tokens()
    }

    /// [`Decoder::read_all`], with the evidence instead of the tokens.
    pub fn read_evidence(mut self, body: &[u8]) -> Option<Evidence> {
        self.observe(body);
        self.finish();
        self.evidence()
    }

    /// The decoder for a reply of `dialect` whose content type is
    /// `content_type` (`text/event-stream` and NDJSON are streams, anything
    /// else one document). With `strip`, the choiceless usage chunk the
    /// daemon asked for on a client's behalf is dropped from what
    /// [`Decoder::feed`] returns.
    pub fn new(dialect: Dialect, content_type: Option<&str>, strip: bool) -> Self {
        Self::of(dialect, is_stream(content_type), strip)
    }

    fn of(dialect: Dialect, lines: bool, strip: bool) -> Self {
        Self {
            dialect,
            lines,
            buf: Vec::new(),
            skipping: false,
            finished: false,
            counts: Counts::default(),
            passes: None,
            charge: None,
            thinking_apart: false,
            mode: None,
            us_only: false,
            // Whatever the content type says: a mislabelled stream still
            // carries the chunk, and a document has no `data:` lines.
            strip: strip.then(Strip::default),
            metered: false,
            line_limit: LINE_LIMIT,
            limit_hit: false,
            halted: false,
            finishes: ChoiceFinishes::new(1),
            several_choices: false,
            complete: false,
            reported: false,
            stopped: false,
            delta_output: false,
            closed: false,
            failed: false,
            generation: None,
        }
    }

    /// Reads for billing rather than a ledger: only what the upstream stood
    /// behind counts, and a line over the limit ends the reading
    /// ([`Decoder::overflowed`]). A Responses stream counts only its closing
    /// event, a Messages stream nothing until `message_delta` reports the
    /// output (`message_start`'s is a placeholder), and the OpenAI dialects
    /// take either spelling and one count alone.
    pub fn metered(mut self) -> Self {
        self.metered = true;
        self
    }

    /// The number of completion choices a chat stream carries. With more
    /// than one, a stream's usage is complete only once every choice has
    /// finished. Defaults to one.
    pub fn choices(mut self, count: u64) -> Self {
        self.finishes = ChoiceFinishes::new(count);
        self.several_choices = count > 1;
        self
    }

    /// Reads the reply of `provider` itself (its id in the catalog), so what
    /// it says it charged can be taken for the cost ([`Decoder::price`]), and
    /// thinking that Google and xAI count in the total alone for output.
    /// Without this such thinking is [`Decoder::unexplained`], unless the
    /// reply itemises exactly as much.
    pub fn provider(mut self, provider: &str) -> Self {
        self.charge = charge_of(provider);
        self.counts_as(provider)
    }

    /// Reads the total as [`Decoder::provider`] does for `provider`, and
    /// leaves whose charge is taken as it is.
    pub(crate) fn counts_as(mut self, provider: &str) -> Self {
        self.thinking_apart = leaves_thinking_out(provider);
        self
    }

    /// The longest stream line read, in bytes (default 16 MiB). A line over
    /// it is skipped, or with [`Decoder::metered`] ends the reading.
    /// When a buffered document turns out to be a stream, a metered reader
    /// still checks each line. A ledger keeps the document's body limit.
    pub fn line_limit(mut self, bytes: usize) -> Self {
        self.line_limit = bytes;
        self
    }

    /// Whether a line (or a whole body) went over its limit.
    pub fn overflowed(&self) -> bool {
        self.limit_hit
    }

    /// Whether the reply is whole: its dialect's closing event has come, or
    /// it was one document. One past a limit is taken for whole.
    pub fn ended(&self) -> bool {
        self.closed || self.complete || self.stopped || self.limit_hit
    }

    /// Whether the reply carried an error, such as a stream's error event.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Whether this is a Messages stream whose output count is still the
    /// placeholder it starts with.
    pub fn awaits_output(&self) -> bool {
        self.lines && self.dialect == Dialect::Anthropic && !self.delta_output
    }

    /// How long the engine said it spent generating the output.
    pub fn generation(&self) -> Option<Duration> {
        self.generation
    }

    /// Reads a chunk; returns what to send on in its place.
    pub fn feed(&mut self, chunk: bytes::Bytes) -> bytes::Bytes {
        self.observe(&chunk);
        match &mut self.strip {
            Some(strip) => strip.filter(&chunk),
            None => chunk,
        }
    }

    /// Reads a chunk without relaying it.
    pub fn observe(&mut self, chunk: &[u8]) {
        if !self.finished && !self.halted {
            self.inspect(chunk);
        }
    }

    /// Reads the rest; returns what a strip still held. Idempotent.
    pub fn finish(&mut self) -> bytes::Bytes {
        if std::mem::replace(&mut self.finished, true) {
            return bytes::Bytes::new();
        }
        let rest = std::mem::take(&mut self.buf);
        if !self.skipping && !self.halted {
            if self.lines {
                self.line(&rest);
            } else {
                self.read_document(&rest);
            }
        }
        match &mut self.strip {
            Some(strip) => strip.flush(),
            None => bytes::Bytes::new(),
        }
    }

    /// What the reply reported, if anything.
    pub fn tokens(&self) -> Option<Tokens> {
        self.evidence().map(|evidence| evidence.tokens)
    }

    /// How many tokens the reply's total has that [`Decoder::tokens`] does
    /// not: neither input, nor output, nor thinking known to be left out of
    /// the output. Zero for a reply whose total is its parts, or has none. A
    /// caller that bills should look into a reply where this is not zero.
    ///
    /// Google's total also holds the prompts of the tools it runs itself. Its
    /// native API itemises them, and they are read as input; its
    /// OpenAI-compatible API does not. So for a request with server tools the
    /// reply alone cannot tell them from thinking: with
    /// [`Decoder::provider`] the whole rest is read as thinking
    /// ([`Tokens::reasoning`]) and this is zero. Read such a reply without
    /// the provider to have the whole rest here instead.
    pub fn unexplained(&self) -> u64 {
        self.counts.unexplained
    }

    /// What the reply cost in US dollars, and the rate that explains it: what
    /// the provider said it charged, with no rate, else what `catalog` makes
    /// of its tokens and the way it was served, `peak` hours included.
    pub fn price(&self, catalog: Option<&Cost>, peak: bool) -> (Option<Rate>, Option<f64>) {
        let Some(tokens) = self.tokens() else {
            return (None, None);
        };
        if self.counts.charge.is_some() {
            return (None, self.counts.charge);
        }
        let prompt = self.passes.map_or(tokens.input, |passes| passes.longest);
        let modes = [
            self.mode.as_deref(),
            self.us_only.then_some("us"),
            peak.then_some("peak"),
        ];
        let rate = catalog.map(|cost| {
            let multiples = modes.into_iter().flatten().map(|mode| cost.multiple(mode));
            Rate::of(cost, prompt).times(multiples.product())
        });
        (rate, rate.map(|rate| rate.cost(&tokens)))
    }

    /// What the reply reported, which counters it named, and whether it is
    /// final, if it reported anything.
    pub fn evidence(&self) -> Option<Evidence> {
        let c = &self.counts;
        if c.input.is_none() && c.output.is_none() {
            return None;
        }
        // A Messages stream's output is a placeholder until the delta.
        if self.metered && self.awaits_output() {
            return None;
        }
        let (tokens, presence) = self.passes.map_or_else(
            || (c.tokens(self.dialect), c.presence()),
            |passes| (passes.total, passes.presence),
        );
        let complete = match (self.dialect, self.lines) {
            (Dialect::Anthropic, true) => self.stopped,
            _ => self.complete,
        };
        Some(Evidence {
            tokens,
            presence,
            complete,
        })
    }

    /// A line or body past its limit: skipped, or with `metered` the end of
    /// the reading.
    fn over_limit(&mut self) {
        self.limit_hit = true;
        if self.metered {
            self.halted = true;
            self.buf = Vec::new();
        }
    }

    fn check_line_limit(&mut self, len: usize) -> bool {
        if len > self.line_limit {
            self.over_limit();
            return false;
        }
        true
    }

    fn inspect(&mut self, chunk: &[u8]) {
        if !self.lines {
            if self.skipping {
                return;
            }
            if self.buf.len() + chunk.len() > BODY_LIMIT {
                self.skipping = true;
                self.over_limit();
                self.buf = Vec::new();
            } else {
                self.buf.extend_from_slice(chunk);
            }
            return;
        }
        let mut rest = chunk;
        while let Some(pos) = rest.iter().position(|&b| b == b'\n') {
            let (head, tail) = (&rest[..pos], &rest[pos + 1..]);
            if !self.skipping && self.check_line_limit(self.buf.len() + head.len()) {
                if self.buf.is_empty() {
                    self.line(head);
                } else {
                    let mut line = std::mem::take(&mut self.buf);
                    line.extend_from_slice(head);
                    self.line(&line);
                    line.clear();
                    self.buf = line;
                }
            }
            if self.halted {
                return;
            }
            self.buf.clear();
            self.skipping = false;
            rest = tail;
        }
        if self.skipping {
            return;
        }
        if self.check_line_limit(self.buf.len() + rest.len()) {
            self.buf.extend_from_slice(rest);
        } else {
            self.skipping = true;
            self.buf.clear();
        }
    }

    /// Whether a line is worth parsing.
    fn marked(&self, payload: &[u8]) -> bool {
        self.dialect.markers().iter().any(|m| contains(payload, m))
            || (self.several_choices
                && self.dialect == Dialect::OpenAi
                && contains(payload, b"finish_reason"))
    }

    /// An SSE `data:` line or an NDJSON object.
    fn line(&mut self, line: &[u8]) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let payload = sse_data(line).unwrap_or(line);
        let payload = match (self.dialect, payload) {
            // An array cut short, which held an event a line.
            (Dialect::Gemini, [b'[' | b',', event @ ..]) => event,
            _ => payload,
        };
        self.watch(line, payload);
        // Quoted text cannot match: its own quotes are escaped.
        if !self.marked(payload) && !contains(payload, b"\"error\"") {
            return;
        }
        if let Ok(value) = serde_json::from_slice::<Value>(payload) {
            self.read(&value);
        }
    }

    /// Notes a line that ends the reply without parsing it.
    fn watch(&mut self, line: &[u8], payload: &[u8]) {
        self.failed |= line == b"event: error";
        self.closed |= match self.dialect {
            Dialect::OpenAi => payload == b"[DONE]",
            // Its closing event is parsed.
            Dialect::Responses => false,
            Dialect::Anthropic => line == b"event: message_stop",
            Dialect::Ollama => contains(payload, b"\"done\":true"),
            Dialect::Gemini => contains(payload, b"\"finishReason\":"),
        };
    }

    /// One JSON document (an array for Gemini without `alt=sse`), or
    /// failing that, lines after all.
    fn read_document(&mut self, body: &[u8]) {
        match serde_json::from_slice::<Value>(body) {
            Ok(Value::Array(items)) => {
                items.iter().for_each(|item| self.read(item));
                // A Gemini array holds a stream's events, so it is whole
                // only once one of them says so.
                self.complete = self.dialect != Dialect::Gemini
                    || items
                        .iter()
                        .any(|item| item.pointer("/candidates/0/finishReason").is_some());
            }
            Ok(value) => {
                self.read(&value);
                self.complete = true;
            }
            // A stream under the wrong content type is read by its own
            // rules: it is as complete as it says.
            Err(_) => {
                self.lines = true;
                for line in body.split(|&b| b == b'\n') {
                    // A ledger already buffered the whole reply under the
                    // body limit. Keep its final report even on a long line.
                    if self.metered && !self.check_line_limit(line.len()) {
                        break;
                    }
                    self.line(line);
                }
            }
        }
    }

    /// Notes the tier an OpenAI reply, chunk or event was served in.
    fn read_tier(&mut self, v: &Value) {
        if let Some(tier) = v.get("service_tier").and_then(Value::as_str) {
            self.mode = Some(tier.to_string());
        }
    }

    /// The counts of `u`, the OpenAI `usage` object of the reply or chunk
    /// `v`, and the charge beside them.
    fn openai(&self, v: &Value, u: &Value) -> Option<Counts> {
        Some(Counts {
            charge: self
                .charge
                .and_then(|charge| charge(u))
                .filter(|c| *c > 0.0),
            ..openai_counts(
                u,
                self.dialect,
                self.metered,
                generated(v, u),
                self.thinking_apart,
            )?
        })
    }

    fn read(&mut self, v: &Value) {
        self.failed |= v["type"] == "error"
            || v["type"] == "response.failed"
            || !v["error"].is_null()
            || !v["response"]["error"].is_null();
        let ms = |v: &Value| Duration::try_from_secs_f64(v.as_f64()? / 1e3).ok();
        // llama-server's, or a native reply's own.
        let generation = v
            .pointer("/timings/predicted_ms")
            .and_then(ms)
            .or_else(|| count(v, "/eval_duration").map(Duration::from_nanos));
        self.generation = generation.filter(|d| !d.is_zero()).or(self.generation);
        match self.dialect {
            Dialect::OpenAi => {
                self.read_tier(v);
                // A chunk with no choices closes the stream, unless some of
                // several choices have yet to finish; so does llama-server's
                // native `"stop": true` (`/infill`).
                let terminal = v
                    .get("choices")
                    .and_then(Value::as_array)
                    .is_some_and(|choices| {
                        if choices.is_empty() {
                            !(self.several_choices && self.finishes.pending())
                        } else {
                            self.finishes.observe(choices)
                        }
                    })
                    || v["stop"] == true;
                if let Some(counts) = v.get("usage").and_then(|u| self.openai(v, u)) {
                    self.counts = counts;
                    self.reported = true;
                    self.complete = terminal;
                } else if let (Some(t), false, false) =
                    (v.get("timings"), self.complete, self.reported)
                {
                    // llama-server's, sent unasked; a later `usage` wins, and
                    // so do later timings (`timings_per_token` sends them in
                    // every chunk) until the closing one.
                    let cached = count(t, "/cache_n").unwrap_or(0);
                    if let (Some(prompt), Some(output)) =
                        (count(t, "/prompt_n"), count(t, "/predicted_n"))
                    {
                        self.counts = Counts {
                            input: Some(prompt.saturating_add(cached)),
                            cache_read: Some(cached),
                            output: Some(output),
                            ..Counts::default()
                        };
                        self.complete = terminal;
                    }
                }
            }
            Dialect::Responses => {
                self.read_tier(v.get("response").unwrap_or(v));
                let end = v
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(is_responses_end);
                self.closed |= end;
                let sources = if self.metered && self.lines {
                    // Only the closing event's usage is the upstream's last word.
                    if !end {
                        return;
                    }
                    [v.pointer("/response/usage"), None]
                } else {
                    [v.get("usage"), v.pointer("/response/usage")]
                };
                for u in sources.into_iter().flatten() {
                    if let Some(counts) = self.openai(v, u) {
                        self.counts = counts;
                        self.complete = end;
                    }
                }
            }
            Dialect::Anthropic => {
                // Spread over `message_start` and `message_delta`, either
                // of which may carry any field, so each is kept apart.
                let kind = v.get("type").and_then(Value::as_str);
                if kind == Some("message_stop") {
                    self.stopped = true;
                }
                let strict = self.metered && self.lines;
                let (sources, placeholder_output) = match (strict, kind) {
                    (true, Some("message_start")) => ([v.pointer("/message/usage"), None], true),
                    (true, Some("message_delta")) => ([v.get("usage"), None], false),
                    (true, _) => return,
                    (false, _) => ([v.get("usage"), v.pointer("/message/usage")], false),
                };
                let mut delta_output = false;
                for u in sources.into_iter().flatten() {
                    self.counts.read_messages(u, placeholder_output);
                    if let Some(speed) = u.get("speed").and_then(Value::as_str) {
                        self.mode = Some(speed.to_string());
                    }
                    if let Some(geo) = u.get("inference_geo").and_then(Value::as_str) {
                        self.us_only = geo == "us";
                    }
                    // The opening event's are not final.
                    if kind != Some("message_start") {
                        self.passes = Passes::of(u).or(self.passes);
                    }
                    delta_output |=
                        kind == Some("message_delta") && count(u, "/output_tokens").is_some();
                }
                self.delta_output |= delta_output;
            }
            Dialect::Ollama => {
                let prompt = count(v, "/prompt_eval_count");
                let output = count(v, "/eval_count");
                if prompt.is_none() && output.is_none() {
                    return;
                }
                // `prompt_eval_count` is the whole prompt, cached part
                // included; `max` keeps `cached` within the input.
                let cached = count(v, "/prompt_eval_cached_count");
                self.counts = Counts {
                    input: (prompt.is_some() || cached.is_some())
                        .then(|| prompt.unwrap_or(0).max(cached.unwrap_or(0))),
                    cache_read: cached,
                    cache_write: count(v, "/prompt_eval_cache_write_count"),
                    output,
                    ..Counts::default()
                };
                self.complete = v.get("done").and_then(Value::as_bool) == Some(true);
            }
            Dialect::Gemini => {
                let Some(m) = v.get("usageMetadata") else {
                    return;
                };
                let Some(prompt) = count(m, "/promptTokenCount") else {
                    return;
                };
                // The prompt count includes cached content; candidates
                // exclude thoughts.
                let tool_prompt = count(m, "/toolUsePromptTokenCount").unwrap_or(0);
                let candidates = count(m, "/candidatesTokenCount");
                let thoughts = count(m, "/thoughtsTokenCount");
                let input = prompt.saturating_add(tool_prompt);
                let output = candidates
                    .unwrap_or(0)
                    .saturating_add(thoughts.unwrap_or(0));
                self.counts = Counts {
                    input: Some(input),
                    cache_read: count(m, "/cachedContentTokenCount"),
                    output: (candidates.is_some() || thoughts.is_some()).then_some(output),
                    reasoning: thoughts,
                    unexplained: count(m, "/totalTokenCount")
                        .unwrap_or(0)
                        .saturating_sub(input)
                        .saturating_sub(output),
                    ..Counts::default()
                };
                self.complete = v.pointer("/candidates/0/finishReason").is_some();
            }
        }
    }
}

/// Holds each line until whole and drops the choiceless usage chunk with
/// the blank line ending its event; everything else passes byte for byte.
#[derive(Debug, Default)]
struct Strip {
    held: Vec<u8>,
    /// The current line is too long to be the chunk: relayed as it comes.
    passing: bool,
    drop_blank: bool,
}

impl Strip {
    fn filter(&mut self, chunk: &[u8]) -> bytes::Bytes {
        let mut out = Vec::with_capacity(chunk.len() + self.held.len());
        let mut rest = chunk;
        while let Some(pos) = rest.iter().position(|&b| b == b'\n') {
            let (line, tail) = rest.split_at(pos + 1);
            if self.passing {
                out.extend_from_slice(line);
                self.passing = false;
            } else {
                self.held.extend_from_slice(line);
                let line = std::mem::take(&mut self.held);
                if !self.drops(&line) {
                    out.extend_from_slice(&line);
                }
            }
            rest = tail;
        }
        if self.passing {
            out.extend_from_slice(rest);
        } else if self.held.len() + rest.len() > STRIP_LINE_LIMIT {
            out.append(&mut self.held);
            out.extend_from_slice(rest);
            self.passing = true;
        } else {
            self.held.extend_from_slice(rest);
        }
        bytes::Bytes::from(out)
    }

    fn flush(&mut self) -> bytes::Bytes {
        let held = std::mem::take(&mut self.held);
        if held.is_empty() || self.drops(&held) {
            return bytes::Bytes::new();
        }
        bytes::Bytes::from(held)
    }

    fn drops(&mut self, line: &[u8]) -> bool {
        let content = line.strip_suffix(b"\n").unwrap_or(line);
        let content = content.strip_suffix(b"\r").unwrap_or(content);
        if content.is_empty() {
            return std::mem::take(&mut self.drop_blank);
        }
        self.drop_blank = is_usage_chunk(content);
        self.drop_blank
    }
}

/// `data: {"choices": [], "usage": {...}}`, what `include_usage` adds.
fn is_usage_chunk(line: &[u8]) -> bool {
    let Some(payload) = sse_data(line).filter(|p| contains(p, b"usage")) else {
        return false;
    };
    serde_json::from_slice::<Value>(payload)
        .is_ok_and(|v| v["choices"].as_array().is_some_and(Vec::is_empty) && v["usage"].is_object())
}

fn sse_data(line: &[u8]) -> Option<&[u8]> {
    let payload = line.strip_prefix(b"data:")?;
    Some(payload.strip_prefix(b" ").unwrap_or(payload))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::Tier;
    use bytes::Bytes;
    use serde_json::json;

    /// Feeds `body` in `size`-byte chunks; returns tokens and output.
    fn decode_in(
        dialect: Dialect,
        content_type: &str,
        strip: bool,
        body: &str,
        size: usize,
    ) -> (Option<Tokens>, String) {
        let mut decoder = Decoder::new(dialect, Some(content_type), strip);
        let mut out = Vec::new();
        for chunk in body.as_bytes().chunks(size) {
            out.extend_from_slice(&decoder.feed(Bytes::copy_from_slice(chunk)));
        }
        out.extend_from_slice(&decoder.finish());
        (decoder.tokens(), String::from_utf8(out).unwrap())
    }

    fn decode(dialect: Dialect, content_type: &str, body: &str) -> Option<Tokens> {
        let whole = decode_in(dialect, content_type, false, body, body.len().max(1));
        for size in [1, 3, 7] {
            assert_eq!(
                decode_in(dialect, content_type, false, body, size),
                whole,
                "chunks of {size}"
            );
        }
        assert_eq!(whole.1, body, "relayed unchanged");
        whole.0
    }

    #[test]
    fn a_stream_says_whether_it_ended_or_failed_in_every_dialect() {
        let read = |dialect, body: &str| {
            let kind = match dialect {
                Dialect::Ollama => "application/x-ndjson",
                _ => "text/event-stream",
            };
            let mut decoder = Decoder::new(dialect, Some(kind), false);
            for chunk in body.as_bytes().chunks(5) {
                decoder.observe(chunk);
            }
            decoder.finish();
            (decoder.ended(), decoder.failed())
        };
        for (dialect, token, end, error) in [
            (
                Dialect::OpenAi,
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
                "data: [DONE]\n\n",
                "data: {\"error\":{\"message\":\"x\"}}\n\n",
            ),
            (
                Dialect::Responses,
                "data: {\"type\":\"x\",\"delta\":\"response.completed\"}\n\n",
                "data: {\"type\": \"response.completed\"}\n\n",
                "data: {\"type\": \"response.failed\"}\n\n",
            ),
            (
                Dialect::Anthropic,
                "event: content_block_delta\ndata: {\"delta\":{\"text\":\"a\"}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                "event: error\ndata: {\"type\":\"error\",\"error\":{}}\n\n",
            ),
            (
                Dialect::Ollama,
                "{\"message\":{\"content\":\"\\\"done\\\":true\"},\"done\":false}\n",
                "{\"done\":true}\n",
                "{\"error\":\"x\"}\n",
            ),
            (
                Dialect::Gemini,
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"finishReason\"}]}}]}\n\n",
                "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\n",
                "data: {\"error\":{\"code\":500}}\n\n",
            ),
        ] {
            assert_eq!(read(dialect, token), (false, false), "{dialect:?}");
            let whole = format!("{token}{end}");
            assert_eq!(read(dialect, &whole), (true, false), "{dialect:?}");
            let broken = format!("{token}{error}");
            assert!(read(dialect, &broken).1, "{dialect:?}");
        }
    }

    #[test]
    fn an_engines_own_generation_time_is_read_where_it_is_given() {
        for (dialect, body, ms) in [
            (
                Dialect::OpenAi,
                r#"{"choices":[],"timings":{"predicted_n":5,"predicted_ms":100.5}}"#,
                Some(100.5),
            ),
            (
                Dialect::Ollama,
                r#"{"done":true,"eval_count":5,"eval_duration":20000000}"#,
                Some(20.0),
            ),
            (
                Dialect::OpenAi,
                r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}"#,
                None,
            ),
        ] {
            let mut decoder = Decoder::new(dialect, Some("application/json"), false);
            decoder.observe(body.as_bytes());
            decoder.finish();
            let want = ms.map(|ms| Duration::from_secs_f64(ms / 1e3));
            assert_eq!(decoder.generation(), want, "{body}");
            assert!(decoder.ended() && !decoder.failed(), "{body}");
        }
    }

    #[test]
    fn a_chat_completion_counts_its_cached_prefix_inside_the_prompt() {
        let json = r#"{"id":"x","choices":[{"message":{"content":"hi"}}],
            "usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":80},
            "completion_tokens_details":{"reasoning_tokens":5}}}"#;
        assert_eq!(
            decode(Dialect::OpenAi, "application/json", json),
            Some(Tokens::new(100, 80, 0, 7).with_reasoning(5))
        );
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"usage\"}}]}\n\n\
                   data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                   data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\
                   \"prompt_tokens_details\":{\"cached_tokens\":4,\"cache_write_tokens\":6}}}\n\n\
                   data: [DONE]\n\n";
        assert_eq!(
            decode(Dialect::OpenAi, "text/event-stream", sse),
            Some(Tokens::new(12, 4, 6, 3))
        );
        // DeepSeek's spelling; an embeddings reply has no output.
        assert_eq!(
            decode(
                Dialect::OpenAi,
                "application/json",
                r#"{"usage":{"prompt_tokens":9,"prompt_cache_hit_tokens":5}}"#
            ),
            Some(Tokens::new(9, 5, 0, 0))
        );
    }

    /// llama-server's `timings` stand in for an unasked `usage`, and give
    /// way to one.
    #[test]
    fn llama_server_timings_count_when_there_is_no_usage() {
        let finish = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\
                      \"timings\":{\"prompt_n\":5,\"cache_n\":95,\"predicted_n\":7}}\n\n";
        assert_eq!(
            decode(Dialect::OpenAi, "text/event-stream", finish),
            Some(Tokens::new(100, 95, 0, 7))
        );
        let both = format!(
            "{finish}data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":9,\"completion_tokens\":1}}}}\n\n"
        );
        assert_eq!(
            decode(Dialect::OpenAi, "text/event-stream", &both),
            Some(Tokens::new(9, 0, 0, 1))
        );
    }

    /// An `/infill` reply, llama-server's native shape, is counted by its
    /// `timings`, whole or streamed.
    #[test]
    fn an_infill_reply_counts_by_its_timings() {
        assert_eq!(Dialect::of_route("/infill"), Some(Dialect::OpenAi));
        let last =
            r#"{"content":"b","stop":true,"timings":{"prompt_n":5,"cache_n":2,"predicted_n":3}}"#;
        assert_eq!(
            decode(Dialect::OpenAi, "application/json", last),
            Some(Tokens::new(7, 2, 0, 3))
        );
        let stream = format!("data: {{\"content\":\"a + \",\"stop\":false}}\n\ndata: {last}\n\n");
        assert_eq!(
            decode(Dialect::OpenAi, "text/event-stream", &stream),
            Some(Tokens::new(7, 2, 0, 3))
        );
    }

    /// With `timings_per_token`, every chunk carries timings: the closing
    /// one's count, and it marks the reply complete.
    #[test]
    fn streamed_timings_per_token_count_the_closing_chunk() {
        let chunk = |stop, predicted| {
            format!(
                "data: {{\"content\":\"x\",\"stop\":{stop},\
                 \"timings\":{{\"prompt_n\":5,\"cache_n\":2,\"predicted_n\":{predicted}}}}}\n\n"
            )
        };
        let stream = [chunk(false, 1), chunk(false, 2), chunk(true, 3)].concat();
        assert_eq!(
            decode(Dialect::OpenAi, "text/event-stream", &stream),
            Some(Tokens::new(7, 2, 0, 3))
        );
        let mut decoder = Decoder::stream(Dialect::OpenAi);
        decoder.observe(stream.as_bytes());
        let evidence = decoder.evidence().unwrap();
        assert_eq!((evidence.tokens.output, evidence.complete), (3, true));
    }

    #[test]
    fn a_reply_without_usage_records_nothing() {
        for (dialect, body) in [
            (Dialect::OpenAi, r#"{"choices":[]}"#),
            (Dialect::OpenAi, r#"{"usage":null}"#),
            (Dialect::Anthropic, r#"{"type":"error","error":{}}"#),
            (
                Dialect::Ollama,
                r#"{"model":"m","done":true,"done_reason":"load"}"#,
            ),
            (Dialect::Gemini, r#"{"totalTokens":31}"#),
            (Dialect::Responses, "not json"),
        ] {
            assert_eq!(decode(dialect, "application/json", body), None, "{body}");
        }
    }

    #[test]
    fn an_error_in_a_reply_is_told_from_text_about_one() {
        let failed = |dialect, body: &str| {
            let mut decoder = Decoder::stream(dialect);
            decoder.observe(body.as_bytes());
            decoder.finish();
            decoder.failed()
        };
        for (dialect, body) in [
            (Dialect::OpenAi, r#"data: {"error":{"message":"x"}}"#),
            (Dialect::Anthropic, r#"data: {"type":"error","error":{}}"#),
            (Dialect::Responses, r#"data: {"type":"error","code":"x"}"#),
            (
                Dialect::Responses,
                r#"data: {"type":"response.failed","response":{"error":{"code":"x"}}}"#,
            ),
            (Dialect::Ollama, r#"{"error":"x"}"#),
        ] {
            assert!(failed(dialect, body), "{body}");
        }
        for body in [
            r#"data: {"error":null,"choices":[]}"#,
            r#"data: {"choices":[{"delta":{"content":"{\"error\":1}"}}]}"#,
            r#"data: {"response":{"error":null}}"#,
        ] {
            assert!(!failed(Dialect::OpenAi, body), "{body}");
        }
    }

    #[test]
    fn a_messages_stream_adds_the_cache_counts_to_the_prompt() {
        let sse = "event: message_start\n\
            data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":25,\
            \"cache_read_input_tokens\":1000,\"cache_creation_input_tokens\":200,\"output_tokens\":1}}}\n\n\
            event: content_block_delta\n\
            data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\n\
            event: message_delta\n\
            data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":42}}\n\n";
        assert_eq!(
            decode(Dialect::Anthropic, "text/event-stream", sse),
            Some(Tokens::new(1225, 1000, 200, 42))
        );
        let json = r#"{"type":"message","usage":{"input_tokens":5,"output_tokens":7,"cache_read_input_tokens":3}}"#;
        assert_eq!(
            decode(Dialect::Anthropic, "application/json", json),
            Some(Tokens::new(8, 3, 0, 7))
        );
    }

    #[test]
    fn a_responses_stream_reads_the_completed_event() {
        let sse = "event: response.created\n\
            data: {\"type\":\"response.created\",\"response\":{\"usage\":null}}\n\n\
            event: response.completed\n\
            data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\
            \"input_tokens_details\":{\"cached_tokens\":40,\"cache_write_tokens\":5},\"output_tokens\":9,\
            \"output_tokens_details\":{\"reasoning_tokens\":4}}}}\n\n";
        assert_eq!(
            decode(Dialect::Responses, "text/event-stream; charset=utf-8", sse),
            Some(Tokens::new(50, 40, 5, 9).with_reasoning(4))
        );
        let json = r#"{"object":"response","usage":{"input_tokens":3,"output_tokens":2}}"#;
        assert_eq!(
            decode(Dialect::Responses, "application/json", json),
            Some(Tokens::new(3, 0, 0, 2))
        );
    }

    #[test]
    fn ollama_counts_come_off_the_done_object() {
        let ndjson = "{\"message\":{\"content\":\"a\"},\"done\":false}\n\
            {\"message\":{\"content\":\"\"},\"done\":true,\"prompt_eval_count\":100,\
            \"prompt_eval_cached_count\":90,\"prompt_eval_cache_write_count\":6,\"eval_count\":4}\n";
        assert_eq!(
            decode(Dialect::Ollama, "application/x-ndjson", ndjson),
            Some(Tokens::new(100, 90, 6, 4))
        );
        assert_eq!(
            decode(
                Dialect::Ollama,
                "application/json",
                r#"{"embeddings":[[0.1]],"prompt_eval_count":6}"#
            ),
            Some(Tokens::new(6, 0, 0, 0))
        );
    }

    #[test]
    fn gemini_takes_the_last_metadata_and_bills_thinking_as_output() {
        let sse = "data: {\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":1}}\n\n\
            data: {\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":20,\
            \"cachedContentTokenCount\":15,\"candidatesTokenCount\":8,\"thoughtsTokenCount\":30}}\n\n";
        assert_eq!(
            decode(Dialect::Gemini, "text/event-stream", sse),
            Some(Tokens::new(20, 15, 0, 38).with_reasoning(30))
        );
        // `streamGenerateContent` without `alt=sse` is one JSON array.
        let array = r#"[{"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1}},
            {"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":5}}]"#;
        assert_eq!(
            decode(Dialect::Gemini, "application/json", array),
            Some(Tokens::new(2, 0, 0, 5))
        );
        // It is whole once an event has a finish reason, as a stream is.
        let finished = r#"[{"candidates":[{"finishReason":"STOP"}]},{"usageMetadata":{"promptTokenCount":2}}]"#;
        for (body, ended) in [(array, false), (finished, true)] {
            let mut decoder = Decoder::new(Dialect::Gemini, Some("application/json"), false);
            decoder.feed(body.as_bytes().to_vec().into());
            decoder.finish();
            assert_eq!(decoder.ended(), ended, "{body}");
        }
    }

    #[test]
    fn a_stream_without_its_content_type_is_still_read() {
        let sse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
        assert_eq!(
            decode(Dialect::OpenAi, "application/octet-stream", sse),
            Some(Tokens::new(2, 0, 0, 1))
        );
    }

    #[test]
    fn strip_removes_only_the_usage_event() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n\
                   data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\r\n\r\n\
                   data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\r\n\r\n\
                   data: [DONE]\r\n\r\n";
        let want = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n\
                    data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\r\n\r\n\
                    data: [DONE]\r\n\r\n";
        for size in [1, 2, 5, 64, sse.len()] {
            let (tokens, out) = decode_in(Dialect::OpenAi, "text/event-stream", true, sse, size);
            assert_eq!(out, want, "chunks of {size}");
            assert_eq!(tokens, Some(Tokens::new(12, 0, 0, 3)));
        }
        // A trailing usage chunk with no newline goes too.
        let tail = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}";
        let (tokens, out) = decode_in(Dialect::OpenAi, "text/event-stream", true, tail, 4);
        assert_eq!(out, "");
        assert_eq!(tokens, Some(Tokens::new(1, 0, 0, 1)));
    }

    /// Usage on a chunk with a choice stays; a long line is not held.
    #[test]
    fn strip_keeps_everything_else_byte_for_byte() {
        let long = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            "x".repeat(STRIP_LINE_LIMIT * 2)
        );
        let sse = format!(
            "{long}data: {{\"choices\":[{{\"delta\":{{}}}}],\"usage\":{{\"prompt_tokens\":4,\"completion_tokens\":2}}}}\n\nid: 7\n\n"
        );
        let (tokens, out) = decode_in(Dialect::OpenAi, "text/event-stream", true, &sse, 4096);
        assert_eq!(out, sse);
        assert_eq!(tokens, Some(Tokens::new(4, 0, 0, 2)));
    }

    #[test]
    fn strip_works_on_a_mislabelled_stream() {
        let sse = "data: {\"choices\":[{\"delta\":{}}]}\n\n\
                   data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\n\
                   data: [DONE]\n\n";
        let (tokens, out) = decode_in(Dialect::OpenAi, "application/octet-stream", true, sse, 9);
        assert_eq!(
            out,
            "data: {\"choices\":[{\"delta\":{}}]}\n\ndata: [DONE]\n\n"
        );
        assert_eq!(tokens, Some(Tokens::new(2, 0, 0, 1)));
    }

    #[test]
    fn strip_does_nothing_to_a_whole_document() {
        let json = r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
        let (_, out) = decode_in(Dialect::OpenAi, "application/json", true, json, 5);
        assert_eq!(out, json);
    }

    #[test]
    fn tokens_are_clamped_into_the_prompt() {
        assert_eq!(Tokens::new(10, 50, 5, 1), Tokens::new(10, 10, 0, 1));
        assert_eq!(Tokens::new(10, 4, 50, 1), Tokens::new(10, 4, 6, 1));
        assert_eq!(Tokens::new(10, 4, 6, 1).uncached(), 0);
    }

    fn sonnet() -> Cost {
        Cost {
            cache_read: Some(0.3),
            cache_write: Some(3.75),
            tiers: vec![Tier {
                above: 200_000,
                price: Cost {
                    cache_read: Some(0.6),
                    ..Cost::flat(6.0, 22.5)
                },
            }],
            ..Cost::flat(3.0, 15.0)
        }
    }

    #[test]
    fn cost_prices_each_class_of_token_at_its_rate() {
        let tokens = Tokens::new(18_240, 17_010, 1_000, 412);
        let rate = Rate::of(&sonnet(), tokens.input);
        assert_eq!(
            rate,
            Rate {
                input: 3.0,
                output: 15.0,
                cache_read: 0.3,
                cache_write: 3.75,
                cache_write_1h: None,
                reasoning: 15.0,
            }
        );
        let want = (230.0 * 3.0 + 17_010.0 * 0.3 + 1_000.0 * 3.75 + 412.0 * 15.0) / 1e6;
        assert!((rate.cost(&tokens) - want).abs() < 1e-12);
    }

    /// Reasoning tokens are billed at a published reasoning rate.
    #[test]
    fn reasoning_is_priced_at_its_own_rate() {
        let cost = Cost {
            reasoning: Some(2.1),
            ..Cost::flat(0.2, 0.7)
        };
        let tokens = Tokens::new(0, 0, 0, 1_000).with_reasoning(600);
        let want = (400.0 * 0.7 + 600.0 * 2.1) / 1e6;
        assert!((Rate::of(&cost, 0).cost(&tokens) - want).abs() < 1e-12);
        assert_eq!(Tokens::new(0, 0, 0, 5).with_reasoning(9).reasoning, 5);
    }

    /// A cache rate the tier lacks is the base one, not the input rate.
    #[test]
    fn a_long_prompt_is_priced_at_its_tier() {
        assert_eq!(Rate::of(&sonnet(), 200_000).input, 3.0);
        let rate = Rate::of(&sonnet(), 200_001);
        assert_eq!(
            rate,
            Rate {
                input: 6.0,
                output: 22.5,
                cache_read: 0.6,
                cache_write: 3.75,
                cache_write_1h: None,
                reasoning: 22.5,
            }
        );
        let tiered = Cost {
            tiers: vec![
                Tier {
                    above: 32_000,
                    price: Cost::flat(2.0, 2.0),
                },
                Tier {
                    above: 128_000,
                    price: Cost::flat(4.0, 4.0),
                },
            ],
            ..Cost::flat(1.0, 1.0)
        };
        assert_eq!(Rate::of(&tiered, 64_000).input, 2.0);
        assert_eq!(Rate::of(&tiered, 500_000).input, 4.0);
    }

    #[test]
    fn a_missing_cache_rate_is_the_input_rate() {
        let rate = Rate::of(&Cost::flat(2.0, 8.0), 10);
        assert_eq!((rate.cache_read, rate.cache_write), (2.0, 2.0));
        let free = Rate::of(&Cost::flat(0.0, 0.0), 10);
        assert_eq!(free.cost(&Tokens::new(10, 5, 0, 10)), 0.0);
    }

    #[cfg(feature = "daemon")]
    #[test]
    fn append_then_read_round_trips() {
        let dir = std::env::temp_dir().join(format!("llmman-usage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(FILE);
        let mut priced = Entry {
            id: "a".repeat(40),
            time: "2026-09-10T14:02:11Z".into(),
            route: "/v1/messages".into(),
            model: "llmman.provider/openrouter/anthropic/claude-sonnet-4".into(),
            provider: Some("openrouter".into()),
            client: Some("claude-cli/1.0.83".into()),
            tokens: Tokens::new(18_240, 17_010, 0, 412),
            rate: None,
            cost: None,
        };
        priced.price(&sonnet());
        let local = Entry {
            model: "qwen3:8b".into(),
            provider: None,
            client: None,
            rate: None,
            cost: None,
            ..priced.clone()
        };
        append(&path, &priced).unwrap();
        append(&path, &local).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.lines().next().unwrap(),
            serde_json::to_string(&priced).unwrap()
        );
        assert_eq!(read(&path).unwrap(), vec![priced, local]);
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(lines[1]["provider"].is_null());
        assert!(lines[1].get("rate").is_none() && lines[1].get("cost").is_none());
        assert_eq!(lines[0]["rate"]["cache_read"], 0.3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn priced(provider: &str, usage: &str) -> (Option<Rate>, Option<f64>) {
        let mut decoder = Decoder::document(Dialect::OpenAi).provider(provider);
        decoder.observe(format!(r#"{{"choices":[],"usage":{usage}}}"#).as_bytes());
        decoder.finish();
        decoder.price(Some(&Cost::flat(2.0, 10.0)), false)
    }

    /// A charge that is not a positive amount leaves the catalog price, which
    /// is 0.007 here.
    #[test]
    fn a_reported_charge_wins_where_it_is_one() {
        for (provider, charge, want) in [
            ("openrouter", r#""cost":0.5"#, 0.5),
            ("openrouter", r#""cost":0"#, 0.007),
            ("openrouter", r#""cost":-0.5"#, 0.007),
            ("openrouter", r#""cost":"0.5""#, 0.007),
            ("openrouter", r#""cost":null"#, 0.007),
            ("openrouter", r#""cost_in_usd_ticks":5000000000"#, 0.007),
            ("xai", r#""cost_in_usd_ticks":5000000000"#, 0.5),
            ("xai", r#""cost_in_usd_ticks":0"#, 0.007),
            ("xai", r#""cost":0.5"#, 0.007),
            (
                "groq",
                r#""cost":0.5,"cost_in_usd_ticks":5000000000"#,
                0.007,
            ),
            // The caller's own key: the fee, which can be waived, and the
            // bill of the provider behind.
            (
                "openrouter",
                r#""cost":0,"is_byok":true,"cost_details":{"upstream_inference_cost":0.4}"#,
                0.4,
            ),
            ("openrouter", r#""cost":0.02,"is_byok":true"#, 0.007),
        ] {
            let usage = format!(r#"{{"prompt_tokens":1000,"completion_tokens":500,{charge}}}"#);
            let (rate, cost) = priced(provider, &usage);
            assert!((cost.unwrap() - want).abs() < 1e-12, "{provider} {charge}");
            assert_eq!(rate.is_none(), want != 0.007, "{provider} {charge}");
        }
        assert_eq!(priced("openrouter", r#"{"cost":0.5}"#), (None, None));
    }

    /// Fields a newer daemon adds, and a cost with no rate, are read; so is a
    /// line from before `cache_write_1h`.
    #[cfg(feature = "daemon")]
    #[test]
    fn ledger_lines_of_other_versions_are_read() {
        let line = r#"{"id":"a","time":"2026-09-10T14:02:11Z","route":"/v1/messages","model":"m",
            "provider":"openrouter","new":{},"cost":0.5,
            "tokens":{"input":5,"cache_read":1,"cache_write":1,"output":2,"reasoning":0,"new":1}}"#;
        let entry: Entry = serde_json::from_str(line).unwrap();
        assert_eq!((entry.rate, entry.cost), (None, Some(0.5)));
        assert_eq!(entry.tokens, Tokens::new(5, 1, 1, 2));
        let old = line.replace(
            r#""new":{}"#,
            r#""rate":{"input":1,"output":2,"cache_read":0.1,"cache_write":1.25,"reasoning":2,"new":1}"#,
        );
        let entry: LedgerLine = serde_json::from_str(&old).unwrap();
        assert_eq!(entry.entry.rate.unwrap().cache_write_1h, None);
    }

    /// Passes that cannot all be read leave the top-level counts.
    #[test]
    fn iterations_replace_the_top_level_counts_only_when_all_are_readable() {
        let read = |iterations: &str| {
            let body = format!(
                r#"{{"usage":{{"input_tokens":5,"output_tokens":2,"iterations":{iterations}}}}}"#
            );
            let evidence = whole(Dialect::Anthropic, &body).unwrap();
            (evidence.tokens, evidence.presence)
        };
        let pass = r#"{"input_tokens":5,"output_tokens":2}"#;
        let compaction = r#"{"type":"compaction","input_tokens":90,"output_tokens":8,
            "cache_read_input_tokens":3,"cache_creation":{"ephemeral_1h_input_tokens":4}}"#;
        let top = (Tokens::new(5, 0, 0, 2), Presence::INPUT_OUTPUT);
        assert_eq!(read(&format!("[{pass}]")), top);
        let named = Presence {
            cache_read: true,
            cache_write: true,
            cache_write_1h: true,
            ..Presence::INPUT_OUTPUT
        };
        assert_eq!(
            read(&format!("[{compaction},{pass}]")),
            (Tokens::new(102, 3, 4, 10).with_cache_write_1h(4), named)
        );
        for unread in [
            "[]",
            "null",
            "[{}]",
            &format!(r#"[{pass},{{"type":"new"}}]"#),
        ] {
            assert_eq!(read(unread), top, "{unread}");
        }
    }

    fn metered_stream(dialect: Dialect, events: &[&str]) -> Option<Evidence> {
        let mut decoder = Decoder::stream(dialect).metered();
        for event in events {
            decoder.observe(format!("data: {event}\n\n").as_bytes());
        }
        decoder.evidence()
    }

    fn whole(dialect: Dialect, body: &str) -> Option<Evidence> {
        Decoder::document(dialect)
            .metered()
            .read_evidence(body.as_bytes())
    }

    /// Input, output, thinking and unexplained of the reply `body`, whole and
    /// as the closing event of a stream, metered and not.
    fn split(provider: &str, dialect: Dialect, body: &Value) -> [u64; 4] {
        let event = match dialect {
            Dialect::Responses => json!({ "type": "response.completed", "response": body }),
            _ => body.clone(),
        };
        let replies = [
            (false, body.to_string()),
            (true, format!("data: {event}\n\n")),
        ];
        let mut read = Vec::new();
        for (stream, text) in replies {
            for metered in [false, true] {
                let mut decoder = Decoder::of(dialect, stream, false);
                if metered {
                    decoder = decoder.metered();
                }
                if !provider.is_empty() {
                    decoder = decoder.provider(provider);
                }
                decoder.observe(text.as_bytes());
                decoder.finish();
                let evidence = decoder.evidence().unwrap();
                assert!(evidence.complete, "{text}");
                let t = evidence.tokens;
                read.push([t.input, t.output, t.reasoning, decoder.unexplained()]);
            }
        }
        assert!(read.iter().all(|r| *r == read[0]), "{body}: {read:?}");
        read[0]
    }

    #[test]
    fn only_known_thinking_is_read_out_of_a_total() {
        // The provider; input, output and itemised thinking as reported; the
        // total; then input, output, thinking and unexplained as read.
        for (provider, (input, output, thinking), total, want) in [
            // Not itemised: thinking only where it is known to be left out.
            ("google", (11, 4, None), Some(33), [11, 22, 18, 0]),
            ("xai", (11, 4, None), Some(33), [11, 22, 18, 0]),
            ("openai", (11, 4, None), Some(33), [11, 4, 0, 18]),
            (
                "",
                (1_000, 100, None),
                Some(11_100),
                [1_000, 100, 0, 10_000],
            ),
            // Itemised, and the rest is as much.
            ("xai", (32, 9, Some(94)), Some(135), [32, 103, 94, 0]),
            (
                "xai-supergrok",
                (32, 9, Some(94)),
                Some(135),
                [32, 103, 94, 0],
            ),
            (
                "google-vertex",
                (32, 9, Some(94)),
                Some(135),
                [32, 103, 94, 0],
            ),
            ("", (32, 9, Some(94)), Some(135), [32, 103, 94, 0]),
            // One short, and one over.
            ("xai", (32, 99, Some(94)), Some(224), [32, 99, 94, 93]),
            ("", (32, 99, Some(94)), Some(224), [32, 99, 94, 93]),
            ("xai", (32, 99, Some(94)), Some(226), [32, 193, 94, 1]),
            ("", (32, 99, Some(94)), Some(226), [32, 99, 94, 95]),
            // Room for far more.
            (
                "google",
                (1_000, 1_100, Some(500)),
                Some(12_100),
                [1_000, 1_600, 500, 9_500],
            ),
            (
                "openai",
                (1_000, 1_100, Some(500)),
                Some(12_100),
                [1_000, 1_100, 500, 10_000],
            ),
            (
                "",
                (1_000, 1_100, Some(500)),
                Some(12_100),
                [1_000, 1_100, 500, 10_000],
            ),
            // No rest, no total, and a total below the parts.
            ("google", (100, 50, Some(40)), Some(150), [100, 50, 40, 0]),
            ("google", (100, 50, None), None, [100, 50, 0, 0]),
            ("xai", (100, 50, Some(40)), None, [100, 50, 40, 0]),
            ("google", (100, 50, None), Some(90), [100, 50, 0, 0]),
            ("", (100, 50, Some(40)), Some(90), [100, 50, 40, 0]),
        ] {
            let mut chat = json!({ "prompt_tokens": input, "completion_tokens": output });
            let mut responses = json!({ "input_tokens": input, "output_tokens": output });
            if let Some(n) = thinking {
                chat["completion_tokens_details"] = json!({ "reasoning_tokens": n });
                responses["output_tokens_details"] = json!({ "reasoning_tokens": n });
            }
            if let Some(n) = total {
                chat["total_tokens"] = n.into();
                responses["total_tokens"] = n.into();
            }
            let choice = json!({ "index": 0, "finish_reason": "stop" });
            for (dialect, body) in [
                (
                    Dialect::OpenAi,
                    json!({ "choices": [choice], "usage": chat }),
                ),
                (
                    Dialect::Responses,
                    json!({ "object": "response", "usage": responses }),
                ),
            ] {
                let read = split(provider, dialect, &body);
                assert_eq!(read, want, "{provider} {dialect:?} {body}");
            }
        }
    }

    #[test]
    fn a_reply_without_output_gets_none_from_its_total() {
        for provider in ["", "google", "xai", "openai"] {
            for usage in [
                json!({ "prompt_tokens": 8, "total_tokens": 20 }),
                json!({ "prompt_tokens": 8, "completion_tokens": 0, "total_tokens": 20 }),
            ] {
                for list in ["data", "results"] {
                    let body = json!({ "object": "list", list: [{ "index": 0 }], "usage": usage });
                    let mut decoder = Decoder::document(Dialect::OpenAi).metered();
                    if !provider.is_empty() {
                        decoder = decoder.provider(provider);
                    }
                    decoder.observe(body.to_string().as_bytes());
                    decoder.finish();
                    assert_eq!(decoder.tokens(), Some(Tokens::new(8, 0, 0, 0)), "{body}");
                    assert_eq!(decoder.unexplained(), 12, "{provider} {body}");
                }
            }
        }
        // A chat that stopped in its thinking may leave the output count out.
        let usage = json!({ "prompt_tokens": 8, "total_tokens": 20 });
        let cut = json!({ "choices": [{ "finish_reason": "length" }], "usage": usage });
        assert_eq!(split("google", Dialect::OpenAi, &cut), [8, 12, 12, 0]);
        // Without an input count the rest could be all of it.
        let usage = json!({ "completion_tokens": 5, "total_tokens": 20 });
        let body = json!({ "choices": [], "usage": usage });
        let mut decoder = Decoder::document(Dialect::OpenAi)
            .metered()
            .provider("google");
        decoder.observe(body.to_string().as_bytes());
        decoder.finish();
        assert_eq!(decoder.tokens(), Some(Tokens::new(0, 0, 0, 5)));
        assert_eq!(decoder.unexplained(), 15);
    }

    #[test]
    fn a_native_gemini_total_is_compared_with_every_part() {
        let mut usage = json!({
            "promptTokenCount": 1_000, "toolUsePromptTokenCount": 9_000,
            "candidatesTokenCount": 100, "thoughtsTokenCount": 900, "totalTokenCount": 11_000,
        });
        for (total, unexplained) in [(11_000, 0), (11_007, 7), (10_000, 0)] {
            usage["totalTokenCount"] = total.into();
            let body =
                json!({ "candidates": [{ "finishReason": "STOP" }], "usageMetadata": usage });
            let read = split("google", Dialect::Gemini, &body);
            assert_eq!(read, [10_000, 1_000, 900, unexplained], "{total}");
        }
    }

    #[test]
    fn evidence_tells_a_zero_from_a_count_that_was_not_reported() {
        let only_output = whole(
            Dialect::OpenAi,
            r#"{"id":"c","choices":[],"usage":{"output_tokens":5}}"#,
        )
        .unwrap();
        assert_eq!(only_output.tokens, Tokens::new(0, 0, 0, 5));
        assert_eq!(
            only_output.presence,
            Presence {
                output: true,
                ..Presence::default()
            }
        );
        assert!(only_output.complete, "a whole reply is complete");
        let zeros = whole(
            Dialect::OpenAi,
            r#"{"usage":{"prompt_tokens":0,"completion_tokens":0,
               "prompt_tokens_details":{"cached_tokens":0}}}"#,
        )
        .unwrap();
        assert_eq!(zeros.tokens, Tokens::default());
        assert_eq!(
            zeros.presence,
            Presence {
                cache_read: true,
                ..Presence::INPUT_OUTPUT
            }
        );
    }

    /// A metered reading takes the Responses names over the Chat ones, field
    /// by field, and one count alone is a report; a usage object with
    /// neither, or with counts that are not integers, is not.
    #[test]
    fn metered_openai_usage_takes_either_spelling_and_one_count() {
        let read = |usage: &str| {
            whole(Dialect::OpenAi, &format!(r#"{{"usage":{usage}}}"#))
                .map(|e| (e.tokens, e.presence))
        };
        assert_eq!(
            read(r#"{"output_tokens":2}"#),
            Some((
                Tokens::new(0, 0, 0, 2),
                Presence {
                    output: true,
                    ..Presence::default()
                }
            ))
        );
        let mixed = read(
            r#"{"input_tokens":9,"prompt_tokens":1,"output_tokens":4,
                "input_tokens_details":{"cached_tokens":0},
                "prompt_tokens_details":{"cached_tokens":7},
                "output_tokens_details":{"reasoning_tokens":3},
                "completion_tokens_details":{"reasoning_tokens":1}}"#,
        )
        .unwrap();
        assert_eq!(mixed.0, Tokens::new(9, 0, 0, 4).with_reasoning(3));
        assert!(mixed.1.cache_read && mixed.1.reasoning);
        let chat =
            read(r#"{"completion_tokens":5,"completion_tokens_details":{"reasoning_tokens":2}}"#)
                .unwrap();
        assert_eq!(chat.0, Tokens::new(0, 0, 0, 5).with_reasoning(2));
        for none in [r#"{}"#, r#"{"total_tokens":5}"#, r#"{"input_tokens":"5"}"#] {
            assert_eq!(read(none), None, "{none}");
        }
    }

    /// The ledger reading keeps to the dialect's own spelling and wants the
    /// input count, as it always has.
    #[test]
    fn a_ledger_reading_does_not_take_the_other_spelling_or_a_lone_count() {
        for (dialect, body) in [
            (Dialect::OpenAi, r#"{"usage":{"completion_tokens":5}}"#),
            (
                Dialect::OpenAi,
                r#"{"usage":{"input_tokens":1,"output_tokens":5}}"#,
            ),
            (
                Dialect::Responses,
                r#"{"usage":{"prompt_tokens":1,"completion_tokens":5}}"#,
            ),
        ] {
            assert_eq!(
                Decoder::document(dialect).read_all(body.as_bytes()),
                None,
                "{body}"
            );
            assert!(whole(dialect, body).is_some(), "{body}");
        }
    }

    #[test]
    fn a_chat_stream_is_complete_once_every_choice_has_finished() {
        let usage = r#""usage":{"prompt_tokens":3,"completion_tokens":2}"#;
        let one = |finish: &str| format!(r#"{{"choices":[{finish}],{usage}}}"#);
        let stream = |count: u64, events: &[String]| {
            let mut decoder = Decoder::stream(Dialect::OpenAi).metered().choices(count);
            for event in events {
                decoder.observe(format!("data: {event}\n\n").as_bytes());
            }
            decoder.evidence().map(|e| (e.tokens.output, e.complete))
        };
        // The usage chunk with no choices closes a single-choice stream.
        assert_eq!(
            stream(1, &[format!(r#"{{"choices":[],{usage}}}"#)]),
            Some((2, true))
        );
        assert_eq!(
            stream(1, &[one(r#"{"finish_reason":"stop"}"#)]),
            Some((2, true))
        );
        assert_eq!(
            stream(1, &[one(r#"{"finish_reason":null}"#)]),
            Some((2, false))
        );
        // One finished choice repeated does not finish the other.
        let first = one(r#"{"index":1,"finish_reason":"stop"}"#);
        assert_eq!(stream(2, &[first.clone(), first.clone()]), Some((2, false)));
        let last = r#"{"choices":[{"index":0,"finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":7}}"#;
        assert_eq!(stream(2, &[first, last.to_string()]), Some((7, true)));
        // Finishes seen on chunks without usage count.
        assert_eq!(
            stream(
                2,
                &[
                    r#"{"choices":[{"index":1,"finish_reason":"stop"}]}"#.to_string(),
                    last.to_string(),
                ]
            ),
            Some((7, true))
        );
    }

    #[test]
    fn the_last_usage_chunk_wins_with_its_own_presence() {
        let evidence = metered_stream(
            Dialect::OpenAi,
            &[
                r#"{"choices":[],"usage":{"prompt_tokens":1}}"#,
                r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#,
            ],
        )
        .unwrap();
        assert_eq!((evidence.tokens.input, evidence.tokens.output), (3, 2));
        assert_eq!(evidence.presence, Presence::INPUT_OUTPUT);
        let partial = metered_stream(
            Dialect::OpenAi,
            &[r#"{"choices":[],"usage":{"prompt_tokens":1}}"#],
        )
        .unwrap();
        assert_eq!(
            partial.presence,
            Presence {
                input: true,
                ..Presence::default()
            }
        );
    }

    #[test]
    fn a_metered_responses_stream_counts_only_its_closing_event() {
        let usage = r#""usage":{"input_tokens":10,"output_tokens":4,"input_tokens_details":{"cached_tokens":6},"output_tokens_details":{"reasoning_tokens":3}}"#;
        let created = format!(
            r#"{{"type":"response.created","response":{{"status":"in_progress",{usage}}}}}"#
        );
        let completed = format!(
            r#"{{"type":"response.completed","response":{{"status":"completed",{usage}}}}}"#
        );
        assert_eq!(metered_stream(Dialect::Responses, &[&created]), None);
        let evidence = metered_stream(
            Dialect::Responses,
            &[
                &created,
                r#"{"type":"response.output_text.delta","delta":"x"}"#,
                &completed,
            ],
        )
        .unwrap();
        assert_eq!(evidence.tokens, Tokens::new(10, 6, 0, 4).with_reasoning(3));
        assert!(evidence.complete);
        for end in ["response.incomplete", "response.failed"] {
            let ended = completed.replace("response.completed", end);
            assert!(
                metered_stream(Dialect::Responses, &[&ended])
                    .unwrap()
                    .complete
            );
        }
        // A ledger takes the interim report, which is not complete.
        let mut ledger = Decoder::stream(Dialect::Responses);
        ledger.observe(format!("data: {created}\n\n").as_bytes());
        let interim = ledger.evidence().unwrap();
        assert_eq!(interim.tokens.input, 10);
        assert!(!interim.complete);
        let body = format!(r#"{{"id":"resp","status":"completed",{usage}}}"#);
        assert_eq!(
            whole(Dialect::Responses, &body).map(|e| e.tokens),
            Some(evidence.tokens)
        );
    }

    const SPLIT: [&str; 3] = [
        r#"{"type":"message_start","message":{"usage":{"input_tokens":25,"output_tokens":1,"cache_read_input_tokens":5,"cache_creation_input_tokens":99,"cache_creation":{"ephemeral_5m_input_tokens":3,"ephemeral_1h_input_tokens":2}}}}"#,
        r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#,
        r#"{"type":"message_delta","usage":{"output_tokens":250}}"#,
    ];

    #[test]
    fn a_metered_messages_stream_joins_start_and_delta_with_the_write_lifetimes() {
        let evidence = metered_stream(Dialect::Anthropic, &SPLIT).unwrap();
        // 25 + 5 read + 3 + 2 written: the breakdown replaces the aggregate 99.
        assert_eq!(
            evidence.tokens,
            Tokens::new(35, 5, 5, 250).with_cache_write_1h(2)
        );
        assert!(!evidence.complete, "no message_stop yet");
        assert!(evidence.presence.cache_write_1h);
        let mut all = SPLIT.to_vec();
        all.push(r#"{"type":"message_stop"}"#);
        assert!(metered_stream(Dialect::Anthropic, &all).unwrap().complete);
        // The output at `message_start` is a placeholder, not a count.
        assert_eq!(metered_stream(Dialect::Anthropic, &SPLIT[..2]), None);
        // A ledger takes it.
        let mut ledger = Decoder::stream(Dialect::Anthropic);
        ledger.observe(format!("data: {}\n\n", SPLIT[0]).as_bytes());
        assert_eq!(ledger.tokens().map(|t| t.output), Some(1));
    }

    /// A later event that changes the cache-write aggregate and gives no
    /// breakdown makes the breakdown of `message_start` stale: it must not
    /// price writes the newer aggregate has replaced.
    #[test]
    fn a_newer_cache_write_aggregate_drops_the_stale_breakdown() {
        let delta = r#"{"type":"message_delta","usage":{"output_tokens":9,"cache_creation_input_tokens":40}}"#;
        let stale = [SPLIT[0], delta];
        let evidence = metered_stream(Dialect::Anthropic, &stale).unwrap();
        assert_eq!(evidence.tokens, Tokens::new(70, 5, 40, 9));
        assert!(!evidence.presence.cache_write_1h);
        // The same aggregate restated keeps the breakdown.
        let same = r#"{"type":"message_delta","usage":{"output_tokens":9,"cache_creation_input_tokens":99}}"#;
        let evidence = metered_stream(Dialect::Anthropic, &[SPLIT[0], same]).unwrap();
        assert_eq!(evidence.tokens.cache_write_1h, 2);
    }

    #[test]
    fn a_messages_stream_reports_what_each_side_named() {
        let both = metered_stream(
            Dialect::Anthropic,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":25,"output_tokens":1}}}"#,
                r#"{"type":"message_delta","usage":{"output_tokens":250}}"#,
            ],
        )
        .unwrap();
        assert_eq!(both.presence, Presence::INPUT_OUTPUT);
        // A start without `input_tokens`, which some providers send.
        let no_input = metered_stream(
            Dialect::Anthropic,
            &[
                r#"{"type":"message_start","message":{"usage":{"output_tokens":1}}}"#,
                r#"{"type":"message_delta","usage":{"output_tokens":9}}"#,
            ],
        )
        .unwrap();
        assert_eq!(
            no_input.presence,
            Presence {
                output: true,
                ..Presence::default()
            }
        );
    }

    /// A positive breakdown by lifetime replaces the aggregate, and an
    /// all-zero one gives way to it.
    #[test]
    fn cache_writes_prefer_a_positive_breakdown_and_fall_back_to_the_aggregate() {
        let writes = |generic: Option<u64>, ttl_5m: Option<u64>, ttl_1h: Option<u64>| {
            let mut usage = serde_json::json!({"input_tokens": 0, "output_tokens": 0});
            if let Some(generic) = generic {
                usage["cache_creation_input_tokens"] = generic.into();
            }
            let mut by_lifetime = serde_json::Map::new();
            if let Some(tokens) = ttl_5m {
                by_lifetime.insert("ephemeral_5m_input_tokens".into(), tokens.into());
            }
            if let Some(tokens) = ttl_1h {
                by_lifetime.insert("ephemeral_1h_input_tokens".into(), tokens.into());
            }
            usage["cache_creation"] = by_lifetime.into();
            let evidence = whole(
                Dialect::Anthropic,
                &serde_json::json!({ "usage": usage }).to_string(),
            )
            .unwrap();
            let (tokens, presence) = (evidence.tokens, evidence.presence);
            (
                tokens.input,
                presence.cache_write.then_some(tokens.cache_write),
                presence.cache_write_1h.then_some(tokens.cache_write_1h),
            )
        };
        assert_eq!(writes(Some(5), Some(3), Some(2)), (5, Some(5), Some(2)));
        assert_eq!(writes(Some(5), Some(0), Some(0)), (5, Some(5), None));
        assert_eq!(writes(None, Some(0), Some(0)), (0, Some(0), Some(0)));
        assert_eq!(writes(None, None, None), (0, None, None));
        assert_eq!(writes(Some(4), None, None), (4, Some(4), None));
    }

    #[test]
    fn a_whole_messages_reply_adds_the_cache_counts_and_needs_a_real_count() {
        let evidence = whole(
            Dialect::Anthropic,
            r#"{"type":"message","usage":{"input_tokens":10,"output_tokens":7,
               "cache_read_input_tokens":20,"cache_creation_input_tokens":30}}"#,
        )
        .unwrap();
        assert_eq!(evidence.tokens, Tokens::new(60, 20, 30, 7));
        assert_eq!(
            whole(
                Dialect::Anthropic,
                r#"{"usage":{"cache_read_input_tokens":3}}"#
            ),
            None,
            "cache counts alone are not usage"
        );
        let zero = whole(
            Dialect::Anthropic,
            r#"{"usage":{"input_tokens":0,"output_tokens":0}}"#,
        )
        .unwrap();
        assert_eq!(zero.tokens, Tokens::default(), "a known zero stays known");
    }

    #[test]
    fn a_metered_decoder_stops_at_a_line_over_its_limit_and_a_ledger_skips_it() {
        let usage =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\n";
        let mut metered = Decoder::stream(Dialect::OpenAi).metered().line_limit(16);
        metered.observe(b"data: 0123456789");
        assert!(!metered.overflowed());
        metered.observe(b"0123456789");
        assert!(metered.overflowed());
        assert_eq!(metered.buf.capacity(), 0, "the long line is not held");
        metered.observe(usage.as_bytes());
        metered.observe(b"data: [DONE]\n\n");
        assert_eq!(metered.evidence(), None);
        assert_eq!(metered.finish(), bytes::Bytes::new());

        let mut ledger = Decoder::stream(Dialect::OpenAi).line_limit(16 * 1024);
        let long = format!("data: {}\n\n", "x".repeat(32 * 1024));
        for chunk in long.as_bytes().chunks(4096) {
            ledger.observe(chunk);
        }
        ledger.observe(usage.as_bytes());
        assert!(ledger.overflowed());
        assert_eq!(ledger.tokens(), Some(Tokens::new(7, 0, 0, 2)));
    }

    #[test]
    fn a_line_split_at_every_byte_reads_the_same_when_metered() {
        let stream = SPLIT
            .iter()
            .chain(&[r#"{"type":"message_stop"}"#])
            .map(|event| format!("event: x\ndata: {event}\n\n"))
            .collect::<String>();
        let want = metered_stream(
            Dialect::Anthropic,
            &[SPLIT[0], SPLIT[2], r#"{"type":"message_stop"}"#],
        );
        for split in 1..stream.len() {
            let mut decoder = Decoder::stream(Dialect::Anthropic).metered();
            decoder.observe(&stream.as_bytes()[..split]);
            decoder.observe(&stream.as_bytes()[split..]);
            assert_eq!(decoder.evidence(), want, "split at {split}");
        }
    }

    /// The limit is on a line, not on how it arrives: a line read whole in
    /// one chunk is held to it like one split across chunks.
    #[test]
    fn a_line_over_the_limit_is_over_it_in_one_read_too() {
        let usage =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\n";
        let line = usage.lines().next().unwrap().len();
        let read = |limit: usize, metered: bool, split: bool| {
            let mut decoder = Decoder::stream(Dialect::OpenAi).line_limit(limit);
            if metered {
                decoder = decoder.metered();
            }
            if split {
                let (a, b) = usage.split_at(10);
                decoder.observe(a.as_bytes());
                decoder.observe(b.as_bytes());
            } else {
                decoder.observe(usage.as_bytes());
            }
            (decoder.overflowed(), decoder.tokens())
        };
        for split in [false, true] {
            assert_eq!(read(line - 1, true, split), (true, None), "split {split}");
            assert_eq!(
                read(line - 1, false, split),
                (true, None),
                "a ledger skips it, split {split}"
            );
            assert_eq!(
                read(line, true, split),
                (false, Some(Tokens::new(7, 0, 0, 2))),
                "a line at the limit is read, split {split}"
            );
        }
    }

    /// A stream sent under a document's content type and cut off after an
    /// interim report is not a whole reply.
    #[test]
    fn a_stream_read_as_a_document_is_not_complete_for_being_read() {
        let interim = "data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n";
        let cut = Decoder::document(Dialect::Responses)
            .read_evidence(interim.as_bytes())
            .unwrap();
        assert_eq!(cut.tokens, Tokens::new(3, 0, 0, 1));
        assert!(!cut.complete);
        assert_eq!(whole(Dialect::Responses, interim), None);
        let closed = format!(
            "{interim}data: {{\"type\":\"response.completed\",\"response\":{{\"usage\":{{\"input_tokens\":3,\"output_tokens\":9}}}}}}\n\n"
        );
        let done = Decoder::document(Dialect::Responses)
            .read_evidence(closed.as_bytes())
            .unwrap();
        assert_eq!(done.tokens, Tokens::new(3, 0, 0, 9));
        assert!(done.complete);
        assert_eq!(whole(Dialect::Responses, &closed), Some(done));
        let whole = Decoder::document(Dialect::Responses)
            .read_evidence(br#"{"usage":{"input_tokens":3,"output_tokens":9}}"#)
            .unwrap();
        assert!(whole.complete, "a real document is whole");
    }

    #[test]
    fn a_mislabelled_messages_stream_still_needs_the_delta() {
        let start = format!("data: {}\n\n", SPLIT[0]);
        assert_eq!(whole(Dialect::Anthropic, &start), None);
        let delta = format!("{start}data: {}\n\n", SPLIT[2]);
        let interim = whole(Dialect::Anthropic, &delta).unwrap();
        assert_eq!(interim.tokens.output, 250);
        assert!(!interim.complete);
        let stopped = format!("{delta}data: {{\"type\":\"message_stop\"}}");
        assert!(whole(Dialect::Anthropic, &stopped).unwrap().complete);
    }

    #[test]
    fn a_buffered_ledger_keeps_a_large_delta_before_message_stop() {
        let body = format!(
            "data: {}\n\ndata: {}{}\n\ndata: {{\"type\":\"message_stop\"}}\n\n",
            SPLIT[0],
            " ".repeat(256),
            SPLIT[2]
        );
        let evidence = Decoder::document(Dialect::Anthropic)
            .line_limit(256)
            .read_evidence(body.as_bytes())
            .unwrap();
        assert_eq!(evidence.tokens.output, 250);
        assert!(evidence.complete);
    }

    #[test]
    fn a_mislabelled_metered_stream_stops_at_the_line_limit() {
        let usage = r#"data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}"#;
        let body = format!(": {}\n\n{usage}", "x".repeat(usage.len()));
        let mut metered = Decoder::document(Dialect::OpenAi)
            .metered()
            .line_limit(usage.len());
        metered.observe(body.as_bytes());
        metered.finish();
        assert!(metered.overflowed());
        assert_eq!(metered.evidence(), None);
    }

    /// A usage chunk with no choices ends a single-choice stream; with
    /// several, it ends the stream only once every choice has finished.
    #[test]
    fn a_choiceless_usage_chunk_waits_for_every_choice() {
        let usage = r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#;
        let finish =
            |index: u64| format!(r#"{{"choices":[{{"index":{index},"finish_reason":"stop"}}]}}"#);
        let complete = |events: &[String]| {
            let mut decoder = Decoder::stream(Dialect::OpenAi).metered().choices(2);
            for event in events {
                decoder.observe(format!("data: {event}\n\n").as_bytes());
            }
            decoder.evidence().map(|e| e.complete)
        };
        assert_eq!(complete(&[finish(0), usage.to_string()]), Some(false));
        assert_eq!(
            complete(&[finish(0), finish(1), usage.to_string()]),
            Some(true)
        );
        assert_eq!(complete(&[usage.to_string()]), Some(false));
    }

    #[test]
    fn a_timings_report_does_not_replace_usage_that_was_accepted() {
        let evidence = metered_stream(
            Dialect::OpenAi,
            &[
                r#"{"choices":[],"usage":{"completion_tokens":12}}"#,
                r#"{"choices":[],"timings":{"prompt_n":4,"predicted_n":7,"cache_n":0}}"#,
            ],
        )
        .unwrap();
        assert_eq!(evidence.tokens.output, 12);
        let only_timings = metered_stream(
            Dialect::OpenAi,
            &[r#"{"choices":[],"timings":{"prompt_n":4,"predicted_n":7,"cache_n":0}}"#],
        )
        .unwrap();
        assert_eq!(
            (only_timings.tokens.input, only_timings.tokens.output),
            (4, 7)
        );
    }

    #[test]
    fn ollama_and_gemini_name_only_the_counts_they_reported() {
        let ollama = whole(Dialect::Ollama, r#"{"done":true,"prompt_eval_count":12}"#).unwrap();
        assert_eq!(ollama.tokens, Tokens::new(12, 0, 0, 0));
        assert_eq!(
            ollama.presence,
            Presence {
                input: true,
                ..Presence::default()
            }
        );
        let zeros = whole(
            Dialect::Ollama,
            r#"{"done":true,"prompt_eval_count":12,"eval_count":0,"prompt_eval_cached_count":0}"#,
        )
        .unwrap();
        assert_eq!(
            zeros.presence,
            Presence {
                cache_read: true,
                ..Presence::INPUT_OUTPUT
            }
        );
        let gemini = whole(
            Dialect::Gemini,
            r#"{"usageMetadata":{"promptTokenCount":9}}"#,
        )
        .unwrap();
        assert_eq!(gemini.tokens, Tokens::new(9, 0, 0, 0));
        assert_eq!(
            gemini.presence,
            Presence {
                input: true,
                ..Presence::default()
            }
        );
        let thoughts = whole(
            Dialect::Gemini,
            r#"{"usageMetadata":{"promptTokenCount":9,"thoughtsTokenCount":4}}"#,
        )
        .unwrap();
        assert_eq!(thoughts.tokens.output, 4);
        assert_eq!(
            thoughts.presence,
            Presence {
                input: true,
                output: true,
                reasoning: true,
                ..Presence::default()
            }
        );
    }

    /// Counts built by hand can name more reasoning than output; pricing
    /// does not underflow on them.
    #[test]
    fn reasoning_over_output_does_not_underflow_the_dollar_cost() {
        let tokens = Tokens {
            output: 1,
            reasoning: 5,
            ..Tokens::default()
        };
        let rate = Rate::of(&Cost::flat(1.0, 2.0), 0);
        assert!(rate.cost(&tokens) > 0.0);
        assert_eq!(rate.cost_nano_usd(&tokens), 10_000);
    }

    #[test]
    fn a_huge_rate_saturates_instead_of_overflowing() {
        let mut rate = Rate::of(&flat(1e30, 1e30, 1e30), 0);
        rate.cache_write = 1e30;
        let tokens = Tokens::new(u64::MAX, u64::MAX / 2, 5, u64::MAX / 2);
        assert_eq!(rate.cost_nano_usd(&tokens), u64::MAX);
        assert_eq!(
            rate.cost_nano_usd(&Tokens::new(2, 0, 0, 0)),
            u64::MAX,
            "two tokens at an absurd rate"
        );
    }

    #[test]
    fn choices_finish_in_any_order_and_only_with_an_index_when_there_are_several() {
        let finish = |index: Option<u64>, reason: Value| {
            let mut choice = serde_json::json!({ "finish_reason": reason });
            if let Some(index) = index {
                choice["index"] = index.into();
            }
            choice
        };
        let mut two = ChoiceFinishes::new(2);
        assert!(!two.observe(&[finish(Some(1), "stop".into())]));
        // Repeats, a bad index and a non-string reason finish nothing.
        for choices in [
            vec![finish(Some(1), "stop".into())],
            vec![finish(Some(2), "stop".into()), finish(Some(0), true.into())],
            vec![finish(None, "stop".into())],
            vec![finish(Some(0), Value::Null), finish(Some(1), "stop".into())],
            vec![],
        ] {
            assert!(!two.observe(&choices), "{choices:?}");
        }
        assert!(two.observe(&[finish(Some(0), "length".into())]));
        let mut one = ChoiceFinishes::new(1);
        assert!(one.observe(&[finish(None, "stop".into())]));
        // Past the bitmap nothing can be told apart.
        assert!(!ChoiceFinishes::new(129).observe(&[finish(Some(0), "stop".into())]));
    }

    #[test]
    fn terminal_events_are_those_that_close_a_reply() {
        for kind in [
            "response.completed",
            "response.incomplete",
            "response.failed",
            "message_stop",
        ] {
            assert!(is_terminal_event(kind), "{kind}");
        }
        for kind in [
            "response.created",
            "message_delta",
            "response.output_text.done",
        ] {
            assert!(!is_terminal_event(kind), "{kind}");
        }
    }

    fn flat(input: f64, output: f64, cache_read: f64) -> Cost {
        Cost {
            cache_read: Some(cache_read),
            ..Cost::flat(input, output)
        }
    }

    #[test]
    fn nano_dollars_price_each_class_of_token_and_round_up() {
        let cost = flat(0.15, 0.60, 0.075);
        let tokens = Tokens::new(1_000_000, 200_000, 0, 500_000);
        // 800k * 0.15 + 200k * 0.075 + 500k * 0.60 = 0.12 + 0.015 + 0.30 USD.
        assert_eq!(cost.nano_usd(&tokens), 435_000_000);
        assert_eq!(
            cost.nano_usd(&Tokens::new(1, 0, 0, 0)),
            150,
            "0.15 USD per million is 150 nano per token"
        );
        let tiny = Cost::flat(0.000_000_001, 0.0);
        assert_eq!(
            tiny.nano_usd(&Tokens::new(1, 0, 0, 0)),
            1,
            "a fraction rounds up"
        );
        assert_eq!(tiny.nano_usd(&Tokens::default()), 0);
    }

    #[test]
    fn nano_dollars_price_cache_writes_and_their_longer_lifetime() {
        let cost = Cost {
            cache_write: Some(0.30),
            ..flat(0.15, 0.60, 0.075)
        };
        let written = Tokens::new(1_000_000, 200_000, 300_000, 0);
        // 500k * 0.15 + 200k * 0.075 + 300k * 0.30 = 0.075 + 0.015 + 0.09 USD.
        assert_eq!(cost.nano_usd(&written), 180_000_000);
        // An over-report is clamped into the prompt, never priced past it.
        let clamped = Tokens::new(10, 8, 1_000, 0);
        assert_eq!(
            cost.nano_usd(&clamped),
            (8 * 75_000_000u64 + 2 * 300_000_000u64).div_ceil(1_000_000)
        );
        // Without a longer-lived rate, those writes cost the same.
        let split = written.with_cache_write_1h(100_000);
        assert_eq!(cost.nano_usd(&split), 180_000_000);
        let priced = Cost {
            cache_write_1h: Some(0.60),
            ..cost
        };
        // 200k of the writes at 0.30 and 100k at 0.60: 0.03 USD more.
        assert_eq!(priced.nano_usd(&split), 210_000_000);
        assert!((Rate::of(&priced, split.input).cost(&split) - 0.21).abs() < 1e-12);
    }

    /// Reasoning is part of the output; at the output rate it adds nothing.
    #[test]
    fn nano_dollars_agree_with_dollars() {
        let cost = Cost {
            reasoning: Some(2.1),
            ..flat(0.2, 0.7, 0.1)
        };
        let tokens = Tokens::new(1_000, 100, 0, 1_000).with_reasoning(600);
        let usd = Rate::of(&cost, tokens.input).cost(&tokens);
        let nanos = cost.nano_usd(&tokens);
        assert!((nanos as f64 / 1e9 - usd).abs() < 1e-9, "{nanos} vs {usd}");
        let plain = Tokens::new(1_000, 100, 0, 1_000);
        assert_eq!(
            cost.nano_usd(&plain.with_reasoning(600)),
            Cost {
                reasoning: None,
                ..cost.clone()
            }
            .nano_usd(&plain)
                + (600 * 1_400_000_000u64).div_ceil(1_000_000)
        );
    }

    #[test]
    fn tokens_without_a_long_write_serialize_as_they_always_did() {
        let tokens = Tokens::new(10, 4, 6, 1);
        let json = serde_json::to_value(tokens).unwrap();
        assert!(json.get("cache_write_1h").is_none(), "{json}");
        assert_eq!(serde_json::from_value::<Tokens>(json).unwrap(), tokens);
        let long = tokens.with_cache_write_1h(99);
        assert_eq!(long.cache_write_1h, 6, "clamped into the writes");
        let json = serde_json::to_value(long).unwrap();
        assert_eq!(json["cache_write_1h"], 6);
        assert_eq!(serde_json::from_value::<Tokens>(json).unwrap(), long);
        let mut total = long;
        total.add(&long);
        assert_eq!(total.cache_write_1h, 12);
        let rate = Rate::of(&Cost::flat(1.0, 2.0), 10);
        assert!(serde_json::to_value(rate)
            .unwrap()
            .get("cache_write_1h")
            .is_none());
    }

    /// The same reply read whole and as a stream gives the same tokens, in
    /// every dialect.
    #[test]
    fn every_dialect_reads_a_whole_reply_and_a_stream() {
        let expected = Tokens::new(100, 40, 0, 30).with_reasoning(0);
        let cases: [(Dialect, &str, &str, Tokens); 5] = [
            (
                Dialect::OpenAi,
                r#"{"usage":{"prompt_tokens":100,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":40}}}"#,
                concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,",
                    "\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\n",
                    "data: [DONE]\n\n",
                ),
                expected,
            ),
            (
                Dialect::Anthropic,
                r#"{"usage":{"input_tokens":60,"cache_read_input_tokens":40,"output_tokens":30}}"#,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{",
                    "\"input_tokens\":60,\"cache_read_input_tokens\":40,\"output_tokens\":1}}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":30}}\n\n",
                ),
                expected,
            ),
            (
                Dialect::Responses,
                r#"{"usage":{"input_tokens":100,"output_tokens":30,"input_tokens_details":{"cached_tokens":40}}}"#,
                concat!(
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{",
                    "\"input_tokens\":100,\"output_tokens\":30,",
                    "\"input_tokens_details\":{\"cached_tokens\":40}}}}\n\n",
                ),
                expected,
            ),
            (
                Dialect::Ollama,
                r#"{"done":true,"prompt_eval_count":100,"prompt_eval_cached_count":40,"eval_count":30}"#,
                concat!(
                    "{\"done\":false,\"response\":\"x\"}\n",
                    "{\"done\":true,\"prompt_eval_count\":100,",
                    "\"prompt_eval_cached_count\":40,\"eval_count\":30}\n",
                ),
                expected,
            ),
            (
                Dialect::Gemini,
                r#"{"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":40,"candidatesTokenCount":30}}"#,
                concat!(
                    "data: {\"usageMetadata\":{\"promptTokenCount\":100,",
                    "\"cachedContentTokenCount\":40,\"candidatesTokenCount\":30}}\n\n",
                ),
                expected,
            ),
        ];
        for (dialect, body, stream, tokens) in cases {
            let whole = Decoder::document(dialect).read_all(body.as_bytes());
            assert_eq!(whole, Some(tokens), "{dialect:?} whole");
            let streamed = Decoder::stream(dialect).read_all(stream.as_bytes());
            assert_eq!(streamed, Some(tokens), "{dialect:?} stream");
            // By content type, as the daemon picks it.
            let by_type = |content_type| {
                let mut decoder = Decoder::new(dialect, Some(content_type), false);
                decoder.feed(Bytes::copy_from_slice(stream.as_bytes()));
                decoder.finish();
                decoder.tokens()
            };
            let ct = if dialect == Dialect::Ollama {
                "application/x-ndjson"
            } else {
                "text/event-stream; charset=utf-8"
            };
            assert_eq!(by_type(ct), Some(tokens), "{dialect:?} by content type");
        }
        assert_eq!(Decoder::document(Dialect::OpenAi).read_all(b"{}"), None);
    }
}
