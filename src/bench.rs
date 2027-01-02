//! Measuring an OpenAI-compatible chat endpoint: one timed request
//! ([`chat`]), and a level of concurrent multi-turn sessions ([`run_level`],
//! from a [`workload`]). `llmman-bench` is the command line over it; see
//! docs/bench.md.

pub mod workload;

use std::time::{Duration, Instant};

use anyhow::Context;
use futures::StreamExt;
use serde::Serialize;
use serde_json::{json, Value};

use crate::usage::Decoder;
use crate::wire::milestones::Observer;
use crate::wire::sse::{data_payload, LineBuffer};
use crate::wire::types::OAIChunk;
use crate::wire::Dialect;
use workload::Session;

/// The longest stream line read; a healthy one is a few hundred bytes.
const LINE_LIMIT: usize = 16 << 20;

/// Where requests go.
#[derive(Debug, Clone)]
pub struct Endpoint {
    client: reqwest::Client,
    chat_url: String,
}

impl Endpoint {
    /// The llmman daemon every other client of this process talks to.
    pub fn daemon(timeout: Duration) -> anyhow::Result<Self> {
        Self::new(
            crate::daemon::async_client_builder()?,
            &crate::daemon::server(),
            timeout,
        )
    }

    /// Any OpenAI-compatible server, with or without `/v1` on `url`. Only
    /// `api_key` is sent to it, never the daemon's own key.
    pub fn url(url: &str, api_key: Option<&str>, timeout: Duration) -> anyhow::Result<Self> {
        let parsed = reqwest::Url::parse(url).with_context(|| format!("invalid URL {url:?}"))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            anyhow::bail!("invalid URL {url:?}: it must start with http:// or https://");
        }
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(key) = api_key {
            let host = parsed.host_str().unwrap_or_default();
            if parsed.scheme() == "http" && !crate::is_loopback_host(host) {
                eprintln!("[llmman] warning: the API key for --url goes to {host} over plain http");
            }
            headers.insert(
                reqwest::header::AUTHORIZATION,
                crate::auth::bearer(key.trim())?,
            );
        }
        Self::new(
            crate::auth::trusted_client()?.default_headers(headers),
            url,
            timeout,
        )
    }

    fn new(client: reqwest::ClientBuilder, url: &str, timeout: Duration) -> anyhow::Result<Self> {
        let base = url.trim_end_matches('/').trim_end_matches("/v1");
        Ok(Self {
            client: client
                .timeout(timeout)
                .build()
                .context("build http client")?,
            chat_url: format!("{base}/v1/chat/completions"),
        })
    }
}

/// What every request of a run asks for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Generation {
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: Option<u64>,
    /// Generate `max_tokens` whatever the model says, so engines are compared
    /// over equal output. vLLM and llama-server honor it, Ollama does not.
    pub ignore_eos: bool,
    /// Let the model call a tool. llama-server fails a reply that holds a
    /// call it was not to make, and does not take `ignore_eos` with this.
    pub tool_calls: bool,
}

/// One request's measurements. `ttft` (time to first streamed token) is
/// treated as prefill time — the two are inseparable from a plain HTTP
/// client's view, matching how `ollama-bench` and most black-box LLM
/// benchmarks approximate the same split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub ttft: Duration,
    pub total: Duration,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

impl Sample {
    pub fn prefill_toks_per_sec(&self) -> f64 {
        let secs = self.ttft.as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            self.prompt_tokens as f64 / secs
        }
    }

    /// Excludes the one token already counted within `ttft`.
    pub fn decode_toks_per_sec(&self) -> f64 {
        let decode_tokens = self.completion_tokens.saturating_sub(1);
        let secs = (self.total - self.ttft.min(self.total)).as_secs_f64();
        if decode_tokens == 0 || secs <= 0.0 {
            0.0
        } else {
            decode_tokens as f64 / secs
        }
    }

    /// Averages every field across `samples`; all zero for none.
    pub fn mean(samples: &[Sample]) -> Sample {
        let n = samples.len().max(1) as u32;
        let tokens =
            |field: fn(&Sample) -> u64| samples.iter().map(field).sum::<u64>() / u64::from(n);
        Sample {
            ttft: samples.iter().map(|s| s.ttft).sum::<Duration>() / n,
            total: samples.iter().map(|s| s.total).sum::<Duration>() / n,
            prompt_tokens: tokens(|s| s.prompt_tokens),
            completion_tokens: tokens(|s| s.completion_tokens),
        }
    }
}

/// One finished request.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub sample: Sample,
    /// Prompt tokens served from the prefix cache; `None` when the server
    /// does not say.
    pub cached_tokens: Option<u64>,
    /// The answer text, without reasoning.
    pub content: String,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Value],
    #[serde(skip_serializing_if = "<[Value]>::is_empty")]
    tools: &'a [Value],
    /// `none` with `tools`, unless calls are wanted: they stay in the prompt,
    /// but the engine holds no tokens back to parse a call, which would read
    /// as a slow first token.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,
    stream: bool,
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    ignore_eos: bool,
    stream_options: Value,
}

/// Sends one streamed chat completion and measures it. `on_text` gets each
/// piece of generated text (reasoning included) as it arrives.
pub async fn chat(
    endpoint: &Endpoint,
    model: &str,
    messages: &[Value],
    tools: &[Value],
    generation: &Generation,
    mut on_text: impl FnMut(&str),
) -> anyhow::Result<Reply> {
    let request = endpoint.client.post(&endpoint.chat_url).json(&ChatRequest {
        model,
        messages,
        tools,
        tool_choice: (!tools.is_empty() && !generation.tool_calls).then_some("none"),
        stream: true,
        temperature: generation.temperature,
        max_tokens: generation.max_tokens,
        seed: generation.seed,
        ignore_eos: generation.ignore_eos,
        stream_options: json!({"include_usage": true}),
    });
    let start = Instant::now();
    let resp = request
        .send()
        .await
        .with_context(|| format!("connect to {}", endpoint.chat_url))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!(
            "{model}: {}",
            crate::daemon::api_error(&body)
                .unwrap_or_else(|| format!("server returned {status}: {body}"))
        );
    }

    let mut stream = resp.bytes_stream();
    let mut lines = LineBuffer::with_limit(LINE_LIMIT);
    let mut first = Observer::new(Dialect::OpenAi, LINE_LIMIT).expect("chat streams are observed");
    // Named by the model through a daemon, or by the host of `--url`.
    let provider = crate::providers::split_remote_ref(model).map_or("", |(provider, _)| provider);
    let mut usage = Decoder::stream(Dialect::OpenAi)
        .counts_as(crate::providers::counts_as(provider, &endpoint.chat_url));
    let mut ttft = None;
    // llama-server's own count, for a `usage` without one.
    let mut timings_cached = None;
    let mut content = String::new();
    // Set only by the `[DONE]` sentinel, not by the stream simply ending
    // (a connection dropped mid-response does that too) — so a truncated
    // stream errors instead of reporting a silently partial Sample.
    let mut done = false;
    while !done {
        let Some(chunk) = stream.next().await else {
            break;
        };
        let chunk = chunk.context("read response stream")?;
        if first.observe(&chunk).milestones.token {
            ttft = Some(start.elapsed());
        }
        usage.observe(&chunk);
        for line in lines.push(&chunk) {
            let Some(payload) = data_payload(&line) else {
                continue;
            };
            if payload == "[DONE]" {
                done = true;
                break;
            }
            let Ok(chunk) = serde_json::from_str::<OAIChunk>(payload) else {
                continue;
            };
            if let Some(error) = chunk.error {
                anyhow::bail!("{model}: the stream failed: {error}");
            }
            timings_cached = chunk.timings.and_then(|t| t.cache_n).or(timings_cached);
            let Some(choice) = chunk.choices.into_iter().next() else {
                continue;
            };
            let delta = choice.delta;
            content.push_str(delta.content.as_deref().unwrap_or_default());
            [
                delta.reasoning_content,
                delta.reasoning,
                delta.thinking,
                delta.content,
            ]
            .iter()
            .flatten()
            .filter(|text| !text.is_empty())
            .for_each(|text| on_text(text));
        }
    }
    let total = start.elapsed();

    if !done {
        anyhow::bail!(
            "{model}: stream ended without a [DONE] terminator (connection dropped mid-response?)"
        );
    }
    let usage = usage.evidence().ok_or_else(|| {
        anyhow::anyhow!(
            "{model}: stream completed without a usage summary — backend may not support \
             stream_options.include_usage"
        )
    })?;
    let usage_cached = usage.presence.cache_read.then_some(usage.tokens.cache_read);
    Ok(Reply {
        sample: Sample {
            ttft: ttft.unwrap_or(total),
            total,
            prompt_tokens: usage.tokens.input,
            completion_tokens: usage.tokens.output,
        },
        cached_tokens: usage_cached.or(timings_cached),
        content,
    })
}

/// Whose assistant turns the later requests of a session carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Assistant {
    /// The recorded ones: every engine gets the same bytes
    #[default]
    Recorded,
    /// The model's own answers, in place of the recorded text
    Generated,
}

/// What one concurrency level measured. The percentiles are over completed
/// requests and `None` without any.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Level {
    /// Sessions in flight at once.
    pub concurrency: usize,
    pub sessions: usize,
    /// Requests the sessions hold, and how many of them completed.
    pub requests: usize,
    pub completed: usize,
    /// Failed requests. Each ends its session, whose later turns are not sent.
    pub errors: usize,
    pub first_error: Option<String>,
    pub wall_ms: f64,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    /// From sending a request to the end of its reply.
    pub reply_p50_ms: Option<f64>,
    pub reply_p95_ms: Option<f64>,
    /// Median over requests of each one's own decode speed.
    pub decode_p50_toks_per_sec: Option<f64>,
    /// Every completed request's output over the wall time.
    pub output_toks_per_sec: f64,
    pub output_tokens: u64,
    pub prompt_tokens: u64,
    /// The longest prompt: what a server slot's context must hold, plus the
    /// output.
    pub max_prompt_tokens: u64,
    /// Summed over the requests whose server reported it, `None` if none did.
    pub cached_prompt_tokens: Option<u64>,
    /// Completed requests without a cached count.
    pub cached_unknown_requests: usize,
    /// The server held these prompts before the level began (an earlier run
    /// with the same seed), so its first tokens came too soon.
    pub warm_start: bool,
}

/// One session's outcome: the replies up to the first failure.
struct Replay {
    planned: usize,
    replies: Vec<Reply>,
    error: Option<String>,
}

/// Replays `sessions`, `concurrency` at a time. The turns of a session go one
/// after the other, each with the whole history before it.
pub async fn run_level(
    endpoint: &Endpoint,
    model: &str,
    sessions: Vec<Session>,
    concurrency: usize,
    generation: &Generation,
    assistant: Assistant,
) -> Level {
    let start = Instant::now();
    let replays = futures::stream::iter(sessions)
        .map(|session| replay(endpoint, model, session, generation, assistant))
        .buffer_unordered(concurrency.max(1))
        .collect::<Vec<_>>()
        .await;
    summarize(concurrency, start.elapsed(), replays)
}

async fn replay(
    endpoint: &Endpoint,
    model: &str,
    mut session: Session,
    generation: &Generation,
    assistant: Assistant,
) -> Replay {
    let turns = session.turns();
    let mut out = Replay {
        planned: turns.len(),
        replies: Vec::with_capacity(turns.len()),
        error: None,
    };
    for end in turns {
        let history = &session.messages[..end];
        match chat(endpoint, model, history, &session.tools, generation, |_| {}).await {
            Ok(reply) => {
                if assistant == Assistant::Generated {
                    // A recorded answer of several messages gets it in the first.
                    let mut text = reply.content.as_str();
                    let answer = session.messages[end..].iter_mut();
                    for message in answer.take_while(|m| m["role"] == "assistant") {
                        message["content"] = std::mem::take(&mut text).into();
                    }
                }
                out.replies.push(reply);
            }
            Err(e) => {
                out.error = Some(format!("{e:#}"));
                break;
            }
        }
    }
    out
}

fn summarize(concurrency: usize, wall: Duration, mut replays: Vec<Replay>) -> Level {
    let first_error = replays.iter_mut().find_map(|r| r.error.take());
    let errors = replays
        .iter()
        .filter(|r| r.replies.len() < r.planned)
        .count();
    let replies: Vec<&Reply> = replays.iter().flat_map(|r| &r.replies).collect();
    let samples = || replies.iter().map(|r| r.sample);
    let percentiles = |values: Vec<f64>| (!values.is_empty()).then(|| median_p95(values));
    let ttft = percentiles(samples().map(|s| ms(s.ttft)).collect());
    let whole = percentiles(samples().map(|s| ms(s.total)).collect());
    let decode = percentiles(
        samples()
            .map(|s| s.decode_toks_per_sec())
            .filter(|speed| *speed > 0.0)
            .collect(),
    );
    let output_tokens = samples().map(|s| s.completion_tokens).sum();
    let cached: Vec<u64> = replies.iter().filter_map(|r| r.cached_tokens).collect();
    let mut openings = replays.iter().filter_map(|r| r.replies.first()).peekable();
    Level {
        concurrency,
        sessions: replays.len(),
        requests: replays.iter().map(|r| r.planned).sum(),
        completed: replies.len(),
        errors,
        first_error,
        wall_ms: ms(wall),
        ttft_p50_ms: ttft.map(|t| t.0),
        ttft_p95_ms: ttft.map(|t| t.1),
        reply_p50_ms: whole.map(|t| t.0),
        reply_p95_ms: whole.map(|t| t.1),
        decode_p50_toks_per_sec: decode.map(|d| d.0),
        output_toks_per_sec: if wall.is_zero() {
            0.0
        } else {
            output_tokens as f64 / wall.as_secs_f64()
        },
        output_tokens,
        prompt_tokens: samples().map(|s| s.prompt_tokens).sum(),
        max_prompt_tokens: samples().map(|s| s.prompt_tokens).max().unwrap_or(0),
        cached_prompt_tokens: (!cached.is_empty()).then(|| cached.iter().sum()),
        cached_unknown_requests: replies.len() - cached.len(),
        // Whichever opening request ran first had nothing of its level to reuse.
        warm_start: openings.peek().is_some()
            && openings.all(|r| {
                r.cached_tokens
                    .is_some_and(|cached| cached * 2 > r.sample.prompt_tokens)
            }),
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The median and the nearest-rank 95th percentile; zeros for no values.
pub fn median_p95(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let med = v[v.len() / 2];
    let idx = ((v.len() as f64 * 0.95).ceil() as usize).clamp(1, v.len()) - 1;
    (med, v[idx])
}

/// A seeded xorshift generator: the same corpus on every machine.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.fill(&mut v);
        v
    }
}

#[cfg(test)]
mod tests;
