//! `llmman-bench` — measures prefill/decode throughput against one or
//! more models served by an already-running `llmman serve`. The llmman
//! equivalent of Ollama's own standalone `ollama-bench` (`ollama/cmd/
//! bench`): a separate binary, not a subcommand, and — like
//! `ollama-bench` — it never starts the server itself.
//!
//! Talks to `/v1/chat/completions` with `stream_options.include_usage`;
//! `cmd::serve`'s OpenAI proxy forwards both request and response
//! byte-for-byte to the backend `llama-server`, so its own final
//! `usage` chunk gives real prompt/completion token counts here — only
//! wall-clock time is measured. `--url` sends the same requests to any
//! other OpenAI-compatible server.
//!
//! Several behaviors are ported from `ollama-bench` for parity: varying
//! the prompt per warmup/epoch/retry to defeat KV-cache prefix
//! matching, retrying a short (< `--max-tokens`) timed epoch, an
//! optional `--seed`, and unloading each model once its run finishes.
//! Not ported: `-num-ctx` (context size is fixed at model-load time by
//! a daemon that may already be running), `-image` (no vision-bench
//! path yet), `-k`/keep-alive-between-epochs (every model still ends
//! up unloaded either way), and the `benchstat` format (`--format`
//! has the same information).
//!
//! `--workload agent` is llmman's own: concurrent multi-turn sessions
//! that reuse the prefix cache instead of defeating it. That workload and
//! all measuring are in `llmman::bench`; docs/bench.md has the usage.

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::{json, Value};

use llmman::bench::workload::{read_sessions, Source, Synthetic};
use llmman::bench::{chat, run_level, Assistant, Endpoint, Generation, Level, Sample};
use llmman::daemon;
use llmman::fmt::columns;
use llmman::shortnames;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// Default prompt: long/open-ended enough to reliably fill `--max-tokens`
/// instead of stopping early, mirroring `ollama-bench`'s own default.
const DEFAULT_PROMPT: &str =
    "Write a detailed short story about a robot exploring an abandoned space station.";

/// Retries for a short timed epoch, matching `ollama-bench`'s own `maxRetries`.
const MAX_SHORT_RESPONSE_RETRIES: u32 = 3;

#[derive(Parser, Debug)]
#[command(
    name = "llmman-bench",
    about = "Measure prefill/decode throughput for one or more served models",
    version = env!("LLMMAN_VERSION")
)]
struct Args {
    /// Model(s) to benchmark (repeat, or comma-separate, e.g. `-m a,b`).
    #[arg(
        short = 'm',
        long = "model",
        value_name = "MODEL",
        value_delimiter = ',',
        required = true
    )]
    model: Vec<String>,

    /// What to send: one prompt at a time, or concurrent agent sessions.
    #[arg(long, value_enum, default_value_t = Workload::Prompt)]
    workload: Workload,

    /// Benchmark this OpenAI-compatible server (vLLM, llama-server, Ollama)
    /// instead of llmman, e.g. `http://127.0.0.1:8000`. --model is then
    /// sent as typed, and nothing is pulled or unloaded.
    #[arg(long, value_name = "URL")]
    url: Option<String>,

    /// Environment variable holding the API key for --url.
    #[arg(long, value_name = "VAR", requires = "url")]
    api_key_env: Option<String>,

    /// Prompt sent on every request, tagged with a `[N]` marker per
    /// request (see `build_prompt`). Ignored when --prompt-tokens > 0.
    #[arg(short = 'p', long, default_value = DEFAULT_PROMPT)]
    prompt: String,

    /// Build a synthetic filler prompt targeting ~N tokens instead of
    /// --prompt. 0 (default) uses --prompt as-is. Only a target — the
    /// real prefill count reported is whatever the backend measures.
    #[arg(long, default_value_t = 0, value_name = "N")]
    prompt_tokens: u32,

    /// Max tokens to generate per request. A timed epoch shorter than
    /// this is retried (up to `MAX_SHORT_RESPONSE_RETRIES` times) with
    /// a varied prompt, since a truncated response skews decode tok/s.
    #[arg(long, default_value_t = 200, value_name = "N")]
    max_tokens: u32,

    /// Timed iterations per model, averaged in the result. Defaults to
    /// 6, matching `ollama-bench`'s own default.
    #[arg(long, default_value_t = 6, value_name = "N")]
    epochs: u32,

    /// Untimed requests before the timed epochs, letting a cold model
    /// finish loading without skewing the timed results.
    #[arg(long, default_value_t = 1, value_name = "N")]
    warmup: u32,

    /// Sampling temperature; 0 (default) is greedy, for reproducible
    /// timing across epochs.
    #[arg(long, default_value_t = 0.0, value_name = "N")]
    temperature: f32,

    /// Random seed forwarded to the backend when non-zero; 0 (default)
    /// omits the field, matching `ollama-bench`'s own `-seed`. Also seeds
    /// the agent workload: use a new one to repeat a run on a server that
    /// still has the last run's prompts cached.
    #[arg(long, default_value_t = 0, value_name = "N")]
    seed: u64,

    /// Per-request timeout, in seconds.
    #[arg(long, default_value_t = 300, value_name = "SECONDS")]
    timeout: u64,

    /// Output format: `text` (aligned table), `markdown`, `csv` or `json`.
    #[arg(long, default_value = "text", value_name = "text|markdown|csv|json")]
    format: String,

    /// Write results to this file instead of stdout.
    #[arg(long, value_name = "FILE")]
    output: Option<String>,

    /// Print basic system info (OS/architecture) to stderr before running.
    #[arg(short = 'v', long)]
    verbose: bool,

    /// Echo each streamed token to stderr as it arrives (prompt workload).
    #[arg(long)]
    debug: bool,

    #[command(flatten)]
    agent: AgentArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Workload {
    /// One request at a time, each prompt new to the prefix cache
    Prompt,
    /// Concurrent multi-turn sessions, each turn repeating the history
    Agent,
}

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Agent workload")]
struct AgentArgs {
    /// Sessions to run at once, one level after the other.
    #[arg(long, value_name = "N", value_delimiter = ',', default_values_t = [1usize, 4, 8, 32])]
    concurrency: Vec<usize>,

    /// Replay these sessions instead of the built-in ones: a file of OpenAI
    /// chat-completions request bodies, the last one of each session.
    #[arg(long, value_name = "FILE")]
    sessions: Option<PathBuf>,

    /// Requests per built-in session.
    #[arg(long, value_name = "N", default_value_t = Synthetic::default().turns)]
    turns: usize,

    /// Target size of the built-in system prompt and tool definitions.
    #[arg(long, value_name = "N", default_value_t = Synthetic::default().system_tokens)]
    system_tokens: usize,

    /// Target average size of a built-in tool result.
    #[arg(long, value_name = "N", default_value_t = Synthetic::default().tool_tokens)]
    tool_tokens: usize,

    /// Whose assistant turns the history carries.
    #[arg(long, value_enum, default_value_t)]
    assistant: Assistant,

    /// Let the model end a turn before --max-tokens, instead of asking for
    /// `ignore_eos`.
    #[arg(long)]
    stop_at_eos: bool,

    /// Let the model call the tools, and end a turn with that. For a model
    /// that calls them anyway, which llama-server answers with an error.
    #[arg(long)]
    tool_calls: bool,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    // Before any thread or HTTP client: it changes the environment.
    daemon::bypass_proxy_for_loopback();
    let args = Args::parse();
    if let Err(e) = run(&args) {
        eprintln!("Error: {:#}", e);
        std::process::exit(1);
    }
}

fn run(args: &Args) -> anyhow::Result<()> {
    if !matches!(args.format.as_str(), "text" | "markdown" | "csv" | "json") {
        anyhow::bail!(
            "--format must be \"text\", \"markdown\", \"csv\" or \"json\" (got {:?})",
            args.format
        );
    }
    if args.epochs == 0 {
        // Sample::mean's `len().max(1)` divisor would otherwise silently
        // report an all-zero "success" instead of measuring nothing.
        anyhow::bail!("--epochs must be at least 1");
    }
    let agent = match args.workload {
        Workload::Agent => Some(Agent::new(args)?),
        Workload::Prompt if args.agent.sessions.is_some() => {
            anyhow::bail!("--sessions needs --workload agent")
        }
        Workload::Prompt => None,
    };
    let _output = args.output.as_deref().map(check_output).transpose()?;
    let timeout = Duration::from_secs(args.timeout);
    let endpoint = match &args.url {
        Some(url) => {
            let key = args.api_key_env.as_ref().map(|var| {
                std::env::var(var).with_context(|| format!("--api-key-env: read ${var}"))
            });
            Endpoint::url(url, key.transpose()?.as_deref(), timeout)?
        }
        // Unlike `llmman bench` (its former subcommand incarnation), this
        // binary never spawns the daemon itself — see this file's own doc
        // comment for why — so it needs an explicit, actionable error
        // instead of a raw connection-refused a few requests in.
        None if !daemon::server_alive() => anyhow::bail!(
            "llmman serve is not running on {} — start it first (`llmman serve`), then retry",
            daemon::bind_addr()
        ),
        None => Endpoint::daemon(timeout)?,
    };
    if args.verbose {
        eprintln!(
            "os: {} | arch: {}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }

    let mut environment = Environment::now();
    if args.url.is_none() {
        environment.server_version = server_version();
    }

    let rt = tokio::runtime::Runtime::new().context("start tokio runtime")?;

    let mut prompt_results = Vec::new();
    let mut agent_results = Vec::new();
    let mut bench = |raw_model: &String| -> anyhow::Result<()> {
        let model = if args.url.is_some() {
            raw_model.clone()
        } else {
            let model = shortnames::resolve(raw_model)?;
            // Fail fast on a bad/unresolvable reference rather than only
            // discovering it partway through warmup below.
            daemon::ensure_model_pulled(&model, || Ok(None))?;
            model
        };

        let result = rt.block_on(async {
            warm_up(&endpoint, &model, args).await?;
            match &agent {
                Some(agent) => {
                    let slots = match args.url {
                        Some(_) => None,
                        None => loaded_slots(&model).await,
                    };
                    let levels = agent.run(&endpoint, (&model, raw_model), slots, args).await;
                    agent_results.push((raw_model.clone(), levels));
                }
                None => {
                    let samples = bench_one_model(&endpoint, &model, args).await?;
                    prompt_results.push((raw_model.clone(), Sample::mean(&samples)));
                }
            }
            anyhow::Ok(())
        });
        // Unload unconditionally — including on a failed/short-circuited
        // benchmark run — so a model never lingers resident (or
        // contends for VRAM with whatever gets benchmarked next) just
        // because one of its requests errored out. Mirrors
        // `ollama-bench`'s own unconditional, best-effort `unloadModel`.
        if args.url.is_none() {
            if let Err(e) = daemon::unload(&model) {
                eprintln!("[llmman-bench] WARNING: {model} may still be loaded: {e:#}");
            }
        }
        result
    };
    // Stop at the first model that fails, but keep what the others measured.
    let failure = args
        .model
        .iter()
        .find_map(|model| bench(model).with_context(|| format!("model {model}")).err());
    if prompt_results.is_empty() && agent_results.is_empty() {
        return failure.map_or(Ok(()), Err);
    }

    let mut out: Box<dyn Write> = match &args.output {
        Some(path) => Box::new(
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(path)
                .with_context(|| format!("open --output file {path:?}"))?,
        ),
        None => Box::new(std::io::stdout()),
    };
    match (&agent, args.format.as_str()) {
        (None, "markdown") => print_markdown(&mut out, &prompt_rows(&prompt_results)),
        (None, "csv") => print_csv(&mut out, &prompt_results),
        (None, "json") => print_json(&mut out, &prompt_json(&environment, &prompt_results)),
        (None, _) => print_table(&mut out, &prompt_results),
        (Some(_), "markdown") => print_markdown(&mut out, &agent_rows(&agent_results)),
        (Some(_), "csv") => print_agent_csv(&mut out, &agent_results),
        (Some(agent), "json") => print_json(&mut out, &agent.json(&environment, &agent_results)),
        (Some(_), _) => print_agent_table(&mut out, &agent_results),
    }
    .context("write results")?;
    if let Some(e) = failure {
        return Err(e);
    }

    let levels = || agent_results.iter().flat_map(|(_, levels)| levels);
    let errors: usize = levels().map(|l| l.errors).sum();
    if errors > 0 {
        let first = levels().find_map(|l| l.first_error.as_deref());
        anyhow::bail!(
            "{errors} request(s) failed, the first with: {}",
            first.unwrap_or_default()
        );
    }
    Ok(())
}

/// Fails if `path` cannot be written, without emptying it or leaving a new
/// file behind. An existing one is returned open: closing a named pipe here
/// would end it for its reader.
fn check_output(path: &str) -> anyhow::Result<Option<File>> {
    match OpenOptions::new().write(true).open(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => File::create(path).map(|_| {
            // The real path, so that a dangling symlink itself stays.
            let _ = std::fs::canonicalize(path).and_then(std::fs::remove_file);
            None
        }),
        opened => opened.map(Some),
    }
    .with_context(|| format!("open --output file {path:?}"))
}

/// The untimed requests of `--warmup`.
async fn warm_up(endpoint: &Endpoint, model: &str, args: &Args) -> anyhow::Result<()> {
    eprintln!(
        "[llmman-bench] {model}: {} warmup request(s)...",
        args.warmup
    );
    for i in 0..args.warmup {
        // Negative variants so they can never collide with a timed
        // epoch's own variant below.
        let variant = -(i as i64 + 1);
        let prompt = build_prompt(&args.prompt, args.prompt_tokens, variant);
        one_request(endpoint, model, &prompt, args).await?;
    }
    Ok(())
}

/// The slots of `model`'s llama-server. `None` when the model is not loaded
/// (`--warmup 0`), another engine runs it, or the server cannot be asked.
async fn loaded_slots(model: &str) -> Option<usize> {
    let url = reqwest::Url::parse_with_params("http://localhost/props", [("model", model)]).ok()?;
    let path = format!("{}?{}", url.path(), url.query()?);
    // `get_json` blocks.
    let props = tokio::task::spawn_blocking(move || daemon::get_json::<Value>(&path).ok())
        .await
        .ok()??;
    props["total_slots"].as_u64()?.try_into().ok()
}

/// What to say before the first of `levels` that has more sessions than
/// `slots`, if one does. Zero slots means unknown, as in `llmman serve`.
fn slots_warning(model: &str, slots: Option<usize>, levels: &[usize]) -> Option<String> {
    let slots = slots.filter(|n| *n > 0)?;
    let most = *levels.iter().max()?;
    (most > slots).then(|| {
        let (s, sessions) = if slots == 1 {
            ("", "session")
        } else {
            ("s", "sessions")
        };
        format!(
            "{model} has {slots} slot{s}; levels above {slots} {sessions} will wait for a free \
             slot. To measure {most} at once, start the server with LLMMAN_NUM_PARALLEL={most} \
             (memory grows with it; LLMMAN_CONTEXT_LENGTH is per slot)."
        )
    })
}

/// `--workload agent`: what to replay, and how.
struct Agent {
    source: Source,
    concurrency: Vec<usize>,
    assistant: Assistant,
    generation: Generation,
}

impl Agent {
    fn new(args: &Args) -> anyhow::Result<Self> {
        let agent = &args.agent;
        if agent.concurrency.contains(&0) || agent.turns == 0 {
            anyhow::bail!("--concurrency and --turns must be at least 1");
        }
        let source = match &agent.sessions {
            Some(path) => Source::Recorded(read_sessions(path)?),
            None => Source::Synthetic(Synthetic {
                seed: args.seed,
                turns: agent.turns,
                system_tokens: agent.system_tokens,
                tool_tokens: agent.tool_tokens,
            }),
        };
        Ok(Self {
            source,
            concurrency: agent.concurrency.clone(),
            assistant: agent.assistant,
            generation: Generation {
                ignore_eos: !agent.stop_at_eos && !agent.tool_calls,
                tool_calls: agent.tool_calls,
                ..generation(args)
            },
        })
    }

    /// `model` is the resolved name and the one the user typed.
    async fn run(
        &self,
        endpoint: &Endpoint,
        (model, typed): (&str, &str),
        slots: Option<usize>,
        args: &Args,
    ) -> Vec<Level> {
        let mut warning = slots_warning(typed, slots, &self.concurrency);
        let mut levels = Vec::with_capacity(self.concurrency.len());
        for (i, &concurrency) in self.concurrency.iter().enumerate() {
            if slots.is_some_and(|slots| concurrency > slots) {
                if let Some(warning) = warning.take() {
                    eprintln!("[llmman-bench] WARNING: {warning}");
                }
            }
            let sessions = self
                .source
                .sessions(concurrency, &format!("{}-{i}", args.seed));
            eprintln!(
                "[llmman-bench] {model}: {} session(s), {concurrency} at a time...",
                sessions.len()
            );
            let level = run_level(
                endpoint,
                model,
                sessions,
                concurrency,
                &self.generation,
                self.assistant,
            )
            .await;
            if level.warm_start {
                eprintln!(
                    "[llmman-bench] WARNING: the server already had these prompts cached; \
                     restart it or change --seed for a comparable run."
                );
            }
            levels.push(level);
        }
        levels
    }

    fn json(&self, environment: &Environment, results: &[(String, Vec<Level>)]) -> Value {
        let source = match &self.source {
            Source::Synthetic(synthetic) => json!({"synthetic": synthetic}),
            Source::Recorded(sessions) => json!({"recorded": {"sessions": sessions.len()}}),
        };
        json!({
            "workload": "agent",
            "environment": environment,
            "source": source,
            "assistant": self.assistant,
            "generation": self.generation,
            "results": results
                .iter()
                .map(|(model, levels)| json!({"model": model, "levels": levels}))
                .collect::<Vec<_>>(),
        })
    }
}

/// Runs every timed epoch for one model, retrying a short
/// response as described on `Args::max_tokens`. Returns one `Sample`
/// per timed epoch (not yet averaged — see `Sample::mean`).
async fn bench_one_model(
    endpoint: &Endpoint,
    model: &str,
    args: &Args,
) -> anyhow::Result<Vec<Sample>> {
    eprintln!("[llmman-bench] {model}: {} timed epoch(s)...", args.epochs);
    let mut samples = Vec::with_capacity(args.epochs as usize);
    let mut short_count = 0u32;
    for epoch in 0..args.epochs {
        let mut accepted = None;
        for attempt in 0..=MAX_SHORT_RESPONSE_RETRIES {
            // (epoch, attempt) -> a unique variant with no fixed stride
            // to collide across epochs (unlike a plain `epoch +
            // attempt*1000`, which repeats once epoch reaches 1000).
            let variant = epoch as i64 * (MAX_SHORT_RESPONSE_RETRIES as i64 + 1) + attempt as i64;
            let prompt = build_prompt(&args.prompt, args.prompt_tokens, variant);
            let sample = one_request(endpoint, model, &prompt, args).await?;
            let short =
                args.max_tokens > 0 && sample.completion_tokens < u64::from(args.max_tokens);
            if short && attempt < MAX_SHORT_RESPONSE_RETRIES {
                eprintln!(
                    "[llmman-bench]   epoch {}/{}: short response ({}/{} tokens), retrying \
                     ({}/{MAX_SHORT_RESPONSE_RETRIES})...",
                    epoch + 1,
                    args.epochs,
                    sample.completion_tokens,
                    args.max_tokens,
                    attempt + 1,
                );
                continue;
            }
            if short {
                short_count += 1;
            }
            accepted = Some(sample);
            break;
        }
        let sample =
            accepted.expect("the attempt loop above always assigns before its last iteration");
        eprintln!(
            "[llmman-bench]   epoch {}/{}: prefill {:.1} tok/s, decode {:.1} tok/s",
            epoch + 1,
            args.epochs,
            sample.prefill_toks_per_sec(),
            sample.decode_toks_per_sec(),
        );
        samples.push(sample);
    }
    if short_count > 0 {
        eprintln!(
            "[llmman-bench] WARNING: {short_count}/{} epoch(s) for {model} had short responses \
             (<{} tokens) even after retrying; decode tok/s may be unreliable.",
            args.epochs, args.max_tokens
        );
    }
    Ok(samples)
}

/// Filler word list for a synthetic `--prompt-tokens` prompt, ported
/// verbatim from `ollama-bench`'s own `promptWordList`.
const PROMPT_WORD_LIST: &[&str] = &[
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "a",
    "bright",
    "sunny",
    "day",
    "in",
    "the",
    "meadow",
    "where",
    "flowers",
    "bloom",
    "and",
    "birds",
    "sing",
    "their",
    "morning",
    "songs",
    "while",
    "gentle",
    "breeze",
    "carries",
    "sweet",
    "scent",
    "of",
    "pine",
    "trees",
    "across",
    "rolling",
    "hills",
    "toward",
    "distant",
    "mountains",
    "covered",
    "with",
    "fresh",
    "snow",
    "beneath",
    "clear",
    "blue",
    "sky",
    "children",
    "play",
    "near",
    "old",
    "stone",
    "bridge",
    "that",
    "crosses",
    "winding",
    "river",
];

/// `ollama-bench`'s own initial (uncalibrated) tokens-per-word ratio —
/// llmman has no local tokenizer to calibrate against, so this fixed
/// value is the whole estimate.
const TOKENS_PER_WORD: f64 = 1.3;

/// Builds one request's prompt. `variant` (distinct per warmup/epoch/
/// retry — see call sites) keeps repeated requests from being
/// byte-identical, so the backend's KV-cache prefix matching can't
/// quietly turn a "cold" prefill measurement into a cache hit.
/// `--prompt-tokens` (when non-zero) always wins over `--prompt`.
fn build_prompt(base_prompt: &str, prompt_tokens: u32, variant: i64) -> String {
    if prompt_tokens > 0 {
        synthetic_prompt(prompt_tokens, variant)
    } else {
        format!("[{variant}] {base_prompt}")
    }
}

/// A synthetic filler prompt targeting roughly `target_tokens` tokens,
/// strided by `variant` — see `build_prompt`.
fn synthetic_prompt(target_tokens: u32, variant: i64) -> String {
    let target_words = ((target_tokens as f64 / TOKENS_PER_WORD) as i64).max(1) as usize;
    let n = PROMPT_WORD_LIST.len() as i64;
    // Stride by a prime (7, matching ollama-bench) so consecutive
    // variants don't just shift the word list by one.
    let offset = (variant * 7).rem_euclid(n) as usize;
    (0..target_words)
        .map(|i| PROMPT_WORD_LIST[(i + offset) % PROMPT_WORD_LIST.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// One timed request
// ---------------------------------------------------------------------------

fn generation(args: &Args) -> Generation {
    Generation {
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        seed: (args.seed > 0).then_some(args.seed),
        ignore_eos: false,
        tool_calls: false,
    }
}

/// Sends one prompt and measures it — see `Sample`.
async fn one_request(
    endpoint: &Endpoint,
    model: &str,
    prompt: &str,
    args: &Args,
) -> anyhow::Result<Sample> {
    let messages = [json!({"role": "user", "content": prompt})];
    let reply = chat(endpoint, model, &messages, &[], &generation(args), |text| {
        if args.debug {
            eprint!("{text}");
        }
    })
    .await;
    if args.debug {
        eprintln!();
    }
    Ok(reply?.sample)
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// The prompt table's cells, header first. The text and Markdown
/// formats print these same rows, so their columns and rounding agree.
fn prompt_rows(results: &[(String, Sample)]) -> Vec<Vec<String>> {
    let header = [
        "MODEL",
        "PREFILL tok/s",
        "DECODE tok/s",
        "TTFT",
        "TOTAL",
        "PROMPT tok",
        "COMPLETION tok",
    ];
    let mut rows = vec![header.map(String::from).to_vec()];
    rows.extend(results.iter().map(|(name, s)| {
        vec![
            name.clone(),
            format!("{:.1}", s.prefill_toks_per_sec()),
            format!("{:.1}", s.decode_toks_per_sec()),
            format!("{:.2}s", s.ttft.as_secs_f64()),
            format!("{:.2}s", s.total.as_secs_f64()),
            s.prompt_tokens.to_string(),
            s.completion_tokens.to_string(),
        ]
    }));
    rows
}

fn print_table(w: &mut dyn Write, results: &[(String, Sample)]) -> anyhow::Result<()> {
    let name_w = results
        .iter()
        .map(|(n, _)| n.len())
        .max()
        .unwrap_or(5)
        .max(5);
    for row in prompt_rows(results) {
        writeln!(
            w,
            "{:<name_w$}  {:>14}  {:>14}  {:>10}  {:>10}  {:>12}  {:>14}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            name_w = name_w,
        )?;
    }
    Ok(())
}

/// A Markdown table of `rows` (header first), for pasting into an issue
/// or chat. The first column is left-aligned and the numbers are
/// right-aligned. A `|` in a cell, as in a model name, is escaped so
/// it does not split the cell; a line break becomes a space.
fn print_markdown(w: &mut dyn Write, rows: &[Vec<String>]) -> anyhow::Result<()> {
    // Backslashes first, so a name like `a\|b` does not end up with an
    // even run of backslashes before the pipe, which Markdown would
    // read as an escaped backslash and then a cell boundary.
    let cell = |text: &str| {
        text.replace('\\', "\\\\")
            .replace('|', "\\|")
            .replace(['\n', '\r'], " ")
    };
    for (i, row) in rows.iter().enumerate() {
        let cells: Vec<String> = row.iter().map(|text| cell(text)).collect();
        writeln!(w, "| {} |", cells.join(" | "))?;
        if i == 0 {
            let align: Vec<&str> = row
                .iter()
                .enumerate()
                .map(|(column, _)| if column == 0 { "---" } else { "---:" })
                .collect();
            writeln!(w, "|{}|", align.join("|"))?;
        }
    }
    Ok(())
}

fn print_csv(w: &mut dyn Write, results: &[(String, Sample)]) -> anyhow::Result<()> {
    writeln!(
        w,
        "model,prefill_toks_per_sec,decode_toks_per_sec,ttft_ms,total_ms,prompt_tokens,completion_tokens"
    )?;
    for (name, s) in results {
        writeln!(
            w,
            "{},{:.2},{:.2},{},{},{},{}",
            name,
            s.prefill_toks_per_sec(),
            s.decode_toks_per_sec(),
            s.ttft.as_millis(),
            s.total.as_millis(),
            s.prompt_tokens,
            s.completion_tokens,
        )?;
    }
    Ok(())
}

fn print_json(w: &mut dyn Write, value: &Value) -> anyhow::Result<()> {
    writeln!(w, "{}", serde_json::to_string_pretty(value)?)?;
    Ok(())
}

/// When and on what a run was made, for the JSON output. Results get shared,
/// so nothing in it names the computer, its user or the server's address.
#[derive(Debug, Serialize)]
struct Environment {
    /// Before the first request, in UTC.
    started_at: String,
    bench_version: &'static str,
    /// Absent with `--url`, or when the server does not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    server_version: Option<String>,
    /// Of the machine the benchmark runs on.
    os: &'static str,
    arch: &'static str,
}

impl Environment {
    fn now() -> Self {
        Self {
            started_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            bench_version: env!("LLMMAN_VERSION"),
            server_version: None,
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
}

/// What the llmman daemon says its version is.
fn server_version() -> Option<String> {
    let identity: Value = daemon::get_json("/api/version").ok()?;
    identity["version"].as_str().map(str::to_string)
}

/// The CSV's columns, under the same names.
fn prompt_json(environment: &Environment, results: &[(String, Sample)]) -> Value {
    let rows: Vec<Value> = results
        .iter()
        .map(|(model, s)| {
            json!({
                "model": model,
                "prefill_toks_per_sec": s.prefill_toks_per_sec(),
                "decode_toks_per_sec": s.decode_toks_per_sec(),
                "ttft_ms": s.ttft.as_millis() as u64,
                "total_ms": s.total.as_millis() as u64,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
            })
        })
        .collect();
    json!({"workload": "prompt", "environment": environment, "results": rows})
}

/// `>=` when only some requests reported a count.
fn cached(level: &Level) -> String {
    match level.cached_prompt_tokens {
        None => "unknown".to_string(),
        Some(n) if level.cached_unknown_requests > 0 => format!(">={n}"),
        Some(n) => n.to_string(),
    }
}

/// The agent table's cells, header first, shared by the text and
/// Markdown formats.
fn agent_rows(results: &[(String, Vec<Level>)]) -> Vec<Vec<String>> {
    let header = [
        "MODEL",
        "SESSIONS",
        "TTFT p50",
        "TTFT p95",
        "DECODE tok/s",
        "OUTPUT tok/s",
        "WALL",
        "REQUESTS",
        "ERRORS",
        "OUTPUT tok",
        "PROMPT tok",
        "LONGEST",
        "CACHED tok",
    ];
    let mut rows = vec![header.map(String::from).to_vec()];
    let or_dash = |value: Option<String>| value.unwrap_or_else(|| "-".to_string());
    let secs = |ms: f64| format!("{:.2}s", ms / 1e3);
    for (model, levels) in results {
        rows.extend(levels.iter().map(|l| {
            vec![
                model.clone(),
                l.concurrency.to_string(),
                or_dash(l.ttft_p50_ms.map(secs)),
                or_dash(l.ttft_p95_ms.map(secs)),
                or_dash(l.decode_p50_toks_per_sec.map(|v| format!("{v:.1}"))),
                format!("{:.1}", l.output_toks_per_sec),
                secs(l.wall_ms),
                format!("{}/{}", l.completed, l.requests),
                l.errors.to_string(),
                l.output_tokens.to_string(),
                l.prompt_tokens.to_string(),
                l.max_prompt_tokens.to_string(),
                cached(l),
            ]
        }));
    }
    rows
}

fn print_agent_table(w: &mut dyn Write, results: &[(String, Vec<Level>)]) -> anyhow::Result<()> {
    write!(w, "{}", columns(&agent_rows(results), 2))?;
    Ok(())
}

fn print_agent_csv(w: &mut dyn Write, results: &[(String, Vec<Level>)]) -> anyhow::Result<()> {
    writeln!(
        w,
        "model,concurrency,sessions,requests,completed,errors,wall_ms,ttft_p50_ms,ttft_p95_ms,\
         decode_p50_toks_per_sec,output_toks_per_sec,output_tokens,prompt_tokens,\
         max_prompt_tokens,cached_prompt_tokens,cached_unknown_requests,warm_start"
    )?;
    let number = |value: Option<f64>| value.map(|v| format!("{v:.2}")).unwrap_or_default();
    for (model, levels) in results {
        for l in levels {
            let cached = l
                .cached_prompt_tokens
                .map_or_else(|| "unknown".to_string(), |n| n.to_string());
            writeln!(
                w,
                "{model},{},{},{},{},{},{:.2},{},{},{},{:.2},{},{},{},{cached},{},{}",
                l.concurrency,
                l.sessions,
                l.requests,
                l.completed,
                l.errors,
                l.wall_ms,
                number(l.ttft_p50_ms),
                number(l.ttft_p95_ms),
                number(l.decode_p50_toks_per_sec),
                l.output_toks_per_sec,
                l.output_tokens,
                l.prompt_tokens,
                l.max_prompt_tokens,
                l.cached_unknown_requests,
                l.warm_start,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(model: &str, format: &str, epochs: u32) -> Args {
        let epochs = epochs.to_string();
        Args::parse_from([
            "llmman-bench",
            "--model",
            model,
            "--format",
            format,
            "--epochs",
            &epochs,
        ])
    }

    fn environment(server_version: Option<&str>) -> Environment {
        Environment {
            started_at: "2027-01-01T12:00:00Z".into(),
            bench_version: "1.2.3",
            server_version: server_version.map(str::to_string),
            os: "linux",
            arch: "x86_64",
        }
    }

    fn level() -> Level {
        Level {
            concurrency: 4,
            sessions: 4,
            requests: 32,
            completed: 31,
            errors: 1,
            first_error: Some("boom".into()),
            wall_ms: 12_345.678,
            ttft_p50_ms: Some(250.0),
            ttft_p95_ms: Some(1500.0),
            reply_p50_ms: Some(2750.0),
            reply_p95_ms: Some(6000.0),
            decode_p50_toks_per_sec: Some(41.26),
            output_toks_per_sec: 99.5,
            output_tokens: 1228,
            prompt_tokens: 200_000,
            max_prompt_tokens: 9000,
            cached_prompt_tokens: Some(150_000),
            cached_unknown_requests: 0,
            warm_start: false,
        }
    }

    fn printed(
        print: impl Fn(&mut dyn Write, &[(String, Vec<Level>)]) -> anyhow::Result<()>,
        level: Level,
    ) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        print(&mut out, &[("m".to_string(), vec![level])]).unwrap();
        String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|line| {
                line.split([',', ' '])
                    .filter(|cell| !cell.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn an_agent_level_is_one_row() {
        let row = printed(print_agent_table, level()).remove(1);
        let expected = "m 4 0.25s 1.50s 41.3 99.5 12.35s 31/32 1 1228 200000 9000 150000";
        assert_eq!(row.join(" "), expected);

        let csv = printed(print_agent_csv, level());
        assert_eq!(csv[0].len(), csv[1].len());
        let expected =
            "m 4 4 32 31 1 12345.68 250.00 1500.00 41.26 99.50 1228 200000 9000 150000 0 false";
        assert_eq!(csv[1].join(" "), expected);
    }

    #[test]
    fn markdown_tables_have_the_same_cells_and_escape_pipes() {
        let cells = |line: &str| line.matches('|').count() - line.matches("\\|").count();
        let mut out = Vec::new();
        print_markdown(
            &mut out,
            &agent_rows(&[("a\\|b".to_string(), vec![level()])]),
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("| MODEL | SESSIONS |"), "{}", lines[0]);
        assert!(lines[1].starts_with("|---|---:|---:|"), "{}", lines[1]);
        assert!(lines[2].contains("a\\\\\\|b"), "{}", lines[2]);
        assert!(lines.iter().all(|line| cells(line) == 14), "{text}");

        let sample = Sample {
            ttft: Duration::from_millis(250),
            total: Duration::from_secs(2),
            prompt_tokens: 100,
            completion_tokens: 50,
        };
        let results = [("m".to_string(), sample)];
        let mut out = Vec::new();
        print_markdown(&mut out, &prompt_rows(&results)).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines.iter().all(|line| cells(line) == 8), "{text}");
        assert!(lines[2].contains("400.0"), "{}", lines[2]);

        // The text table keeps its old shape.
        let mut out = Vec::new();
        print_table(&mut out, &results).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("MODEL"), "{}", lines[0]);
        assert!(lines[1].starts_with("m"), "{}", lines[1]);
        assert!(lines[1].contains("400.0"), "{}", lines[1]);

        // Same for the agent text table.
        let mut out = Vec::new();
        print_agent_table(&mut out, &[("m".to_string(), vec![level()])]).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("MODEL"), "{}", lines[0]);
        assert!(lines[0].contains("CACHED tok"), "{}", lines[0]);
        assert!(lines[1].starts_with("m"), "{}", lines[1]);
    }

    #[test]
    fn an_absent_cache_count_is_unknown_and_a_partial_one_a_lower_bound() {
        let with = |cached_prompt_tokens, cached_unknown_requests| Level {
            cached_prompt_tokens,
            cached_unknown_requests,
            ..level()
        };
        assert_eq!(cached(&with(None, 31)), "unknown");
        assert_eq!(cached(&with(Some(0), 0)), "0");
        assert_eq!(cached(&with(Some(70), 2)), ">=70");
        let csv = printed(print_agent_csv, with(None, 31)).remove(1);
        assert_eq!(csv[14], "unknown");
    }

    #[test]
    fn agent_json_carries_the_workload_and_every_level() {
        let args = Args::parse_from(["llmman-bench", "-m", "m", "--workload", "agent"]);
        let agent = Agent::new(&args).unwrap();
        assert_eq!(agent.concurrency, [1, 4, 8, 32]);
        let unknown = Level {
            cached_prompt_tokens: None,
            ..level()
        };
        let value = agent.json(&environment(None), &[("m".to_string(), vec![unknown])]);
        assert_eq!(
            value["environment"],
            json!({
                "started_at": "2027-01-01T12:00:00Z",
                "bench_version": "1.2.3",
                "os": "linux",
                "arch": "x86_64",
            })
        );
        assert_eq!(value["source"]["synthetic"]["turns"], 8);
        assert_eq!(value["assistant"], "recorded");
        assert_eq!(value["generation"]["ignore_eos"], true);
        let row = &value["results"][0]["levels"][0];
        assert_eq!(row["ttft_p95_ms"], 1500.0);
        assert!(row["cached_prompt_tokens"].is_null());
    }

    #[test]
    fn prompt_json_carries_the_environment_and_every_model() {
        let value = prompt_json(
            &environment(Some("1.2.4")),
            &[("m".to_string(), Sample::mean(&[]))],
        );
        assert_eq!(value["workload"], "prompt");
        assert_eq!(value["environment"]["started_at"], "2027-01-01T12:00:00Z");
        assert_eq!(value["environment"]["server_version"], "1.2.4");
        assert_eq!(value["results"][0]["model"], "m");
    }

    #[test]
    fn levels_above_the_slots_are_warned_about() {
        assert_eq!(
            slots_warning("qwen3.8", Some(4), &[1, 4, 8, 32]).as_deref(),
            Some(
                "qwen3.8 has 4 slots; levels above 4 sessions will wait for a free slot. To \
                 measure 32 at once, start the server with LLMMAN_NUM_PARALLEL=32 (memory grows \
                 with it; LLMMAN_CONTEXT_LENGTH is per slot)."
            )
        );
        // The largest level counts, wherever it is in the list.
        let unsorted = slots_warning("m", Some(1), &[8, 1]).unwrap();
        assert!(unsorted.starts_with("m has 1 slot; levels above 1 session will wait"));
        assert!(unsorted.contains("LLMMAN_NUM_PARALLEL=8 "));

        for (slots, levels) in [
            (Some(4), &[1, 2][..]),
            (Some(4), &[4]),
            (Some(0), &[1]),
            (None, &[1, 32]),
        ] {
            assert_eq!(
                slots_warning("m", slots, levels),
                None,
                "{slots:?} {levels:?}"
            );
        }
    }

    #[test]
    fn run_rejects_agent_flags_that_cannot_work_before_touching_the_network() {
        let error = |extra: &[&str]| {
            let args = ["llmman-bench", "-m", "m"].iter().chain(extra);
            run(&Args::parse_from(args)).unwrap_err().to_string()
        };
        assert!(error(&["--sessions", "f"]).contains("--workload agent"));
        assert!(error(&["--workload", "agent", "--concurrency", "1,0"]).contains("at least 1"));
        assert!(error(&["--workload", "agent", "--turns", "0"]).contains("at least 1"));
        assert!(error(&["--url", "localhost:1"]).contains("http://"));
    }

    #[test]
    fn run_rejects_zero_epochs_before_touching_the_network() {
        let err = run(&args("unused-model", "text", 0)).unwrap_err();
        assert!(err.to_string().contains("--epochs must be at least 1"));
    }

    #[test]
    fn run_rejects_an_output_file_it_cannot_open_before_touching_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing").join("out.json");
        let mut args = args("unused-model", "json", 1);
        args.output = Some(path.to_str().unwrap().to_string());
        let err = run(&args).unwrap_err();
        assert!(err.to_string().contains("open --output file"), "{err:#}");
    }

    #[test]
    fn checking_the_output_file_neither_creates_nor_empties_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.json");
        check_output(path.to_str().unwrap()).unwrap();
        assert!(!path.exists());
        std::fs::write(&path, "old").unwrap();
        check_output(path.to_str().unwrap()).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "old");
    }

    #[test]
    fn run_rejects_an_unknown_format_before_touching_the_network() {
        let err = run(&args("unused-model", "yaml", 1)).unwrap_err();
        assert!(err.to_string().contains("--format must be"));
    }

    #[test]
    fn synthetic_prompt_targets_roughly_the_requested_token_count() {
        assert_eq!(synthetic_prompt(10, 0).split(' ').count(), 7);
        assert_eq!(synthetic_prompt(0, 0).split(' ').count(), 1);
    }

    #[test]
    fn synthetic_prompt_varies_with_variant_to_defeat_kv_cache_prefix_matching() {
        let a = synthetic_prompt(50, 0);
        let b = synthetic_prompt(50, 1);
        assert_ne!(a, b);
        assert_eq!(a.split(' ').count(), b.split(' ').count());
    }

    #[test]
    fn build_prompt_prefers_prompt_tokens_over_the_literal_prompt() {
        let p = build_prompt("ignored", 10, 0);
        assert!(!p.contains("ignored"));
    }

    #[test]
    fn build_prompt_tags_the_literal_prompt_with_its_variant() {
        let p = build_prompt("hello", 0, 3);
        assert_eq!(p, "[3] hello");
    }

    #[test]
    fn epoch_retry_variants_never_collide_across_epochs() {
        // The formula `epoch * (MAX_RETRIES + 1) + attempt` (unlike a
        // fixed `epoch + attempt * 1000` stride) never repeats a
        // variant for any (epoch, attempt) pair up to a large epoch
        // count — regression test for the collision CodeRabbit flagged
        // in the original `epoch + attempt * 1000` formula.
        let mut seen = std::collections::HashSet::new();
        for epoch in 0..2000i64 {
            for attempt in 0..=MAX_SHORT_RESPONSE_RETRIES as i64 {
                let variant = epoch * (MAX_SHORT_RESPONSE_RETRIES as i64 + 1) + attempt;
                assert!(seen.insert(variant), "duplicate variant {variant}");
            }
        }
    }
}
