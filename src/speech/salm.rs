//! Speech-LM transcription (NVIDIA's "SALM"): the [`super::pee`] encoder's embeddings
//! are spliced into a chat prompt of the Nemotron-H decoder, run by libllama. Prompt
//! and request rules follow NVIDIA's NeMo-Speech.cpp (Apache-2.0).
//!
//! The prompt is the chat template with an empty system turn and thinking off; the
//! instruction's `<|audio|>` locator becomes one embedding per 80 ms:
//!
//! ```text
//! <|im_start|>system\n<|im_end|>\n<|im_start|>user\n{before}[audio]{after}<|im_end|>\n<|im_start|>assistant\n<think></think>
//! ```
//!
//! This module holds the pure rules and [`Decoder`]: prefix tokens, audio embeddings
//! and suffix tokens go in as three batches of one sequence, decoded greedily until
//! `<|im_end|>`.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::Write as _;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context as _, Result};

use super::loop_guard::{Cycle, LoopGuard};
use super::spec::Draft;
use crate::mediagen::ffi::{self, Api, LlamaBatch, LlamaContextParams, LlamaModelParams};

pub const AUDIO_LOCATOR: &str = "<|audio|>";
pub const CHAT_PREFIX: &str = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n";
pub const CHAT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
pub const TURN_END: &str = "<|im_end|>";

pub const TRANSCRIPTION_INSTRUCTION: &str = "Produce a verbatim transcript of the audio. \
Preserve named entities, abbreviations, numbers, dates, measurements, acronyms, and technical \
terms as clearly as possible. Keep the same language as spoken and do not translate.";

pub const MAX_SECONDS: usize = 3600;
/// 20 ms: the two mel frames the per-feature normalization needs.
pub const MIN_SAMPLES: usize = 320;

const PREFILL_CHUNK: usize = 512;

/// BCP-47 primary subtag and the language name the decoder's hint uses.
pub(super) const LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("ar", "Arabic"),
    ("zh", "Chinese"),
    ("fr", "French"),
    ("de", "German"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("es", "Spanish"),
    ("ko", "Korean"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("hy", "Armenian"),
    ("nn", "Norwegian"),
    ("nb", "Norwegian"),
    ("no", "Norwegian"),
    ("bg", "Bulgarian"),
    ("hr", "Croatian"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("et", "Estonian"),
    ("fi", "Finnish"),
    ("el", "Greek"),
    ("he", "Hebrew"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("lv", "Latvian"),
    ("lt", "Lithuanian"),
    ("mt", "Maltese"),
    ("ta", "Tamil"),
    ("bn", "Bengali"),
    ("pl", "Polish"),
    ("ro", "Romanian"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("tl", "Filipino"),
    ("fil", "Filipino"),
    ("uk", "Ukrainian"),
    ("vi", "Vietnamese"),
];

/// Name of a client's language tag (`en`, `en-US`, `de_DE`, any case); `None`
/// (no hint) for an empty tag, more than two subtags or an unlisted language (`und`, `auto`, `eng`).
pub fn language_name(code: &str) -> Option<&'static str> {
    let code = code.trim().to_lowercase().replace('_', "-");
    let mut parts = code.split('-');
    let primary = parts.next().filter(|p| !p.is_empty())?;
    if parts.count() > 1 {
        return None;
    }
    LANGUAGES
        .iter()
        .find(|(key, _)| *key == primary)
        .map(|(_, name)| *name)
}

/// The instruction, with "The speech is in {Name}." for a known language, then the locator.
pub fn user_turn(language: Option<&str>) -> String {
    match language.and_then(language_name) {
        Some(name) => {
            format!("{TRANSCRIPTION_INSTRUCTION} The speech is in {name}. {AUDIO_LOCATOR}")
        }
        None => format!("{TRANSCRIPTION_INSTRUCTION} {AUDIO_LOCATOR}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    #[default]
    Transcribe,
    Translate,
}

/// The speaker-tag instruction, as the model card's prompt guide and NeMo-Speech.cpp give it.
pub const SPEAKER_INSTRUCTION: &str = "Transcribe this audio. Include all spoken words and \
verbal fillers. Write numbers as spoken. Use no punctuation and no capitalization. Start every \
speaker turn with a speaker tag such as <spk:0>, <spk:1>, <spk:2>, etc.; assign one stable tag per \
speaker and keep speaker identities consistent. Output only the speaker-tagged transcript.";

#[derive(Debug, Clone, Copy, Default)]
pub struct PromptRequest<'a> {
    pub task: Task,
    /// The client's `prompt`; replaces the served instruction.
    pub instruction: Option<&'a str>,
    /// A hint for the served transcription prompt only.
    pub language: Option<&'a str>,
    /// `target_language`, English when absent.
    pub target: Option<&'a str>,
    pub speakers: bool,
}

/// The user turn, after NeMo-Speech.cpp's `plan_prompt`. Precedence: stripped client
/// instruction, translation, speaker tags, transcription default. A client
/// instruction naming the locator is refused: the worker places the audio.
pub fn plan_prompt(req: &PromptRequest) -> Result<String, String> {
    let custom = req.instruction.map(str::trim).filter(|s| !s.is_empty());
    let turn = match (custom, req.task) {
        (Some(text), _) if text.contains(AUDIO_LOCATOR) => {
            return Err(format!(
                "the prompt must not contain {AUDIO_LOCATOR}: the audio is placed after it"
            ))
        }
        (Some(text), _) => format!("{text} {AUDIO_LOCATOR}"),
        (None, Task::Translate) => {
            let target = match req.target.map(str::trim).filter(|t| !t.is_empty()) {
                None => "English",
                Some(code) => language_name(code)
                    .ok_or_else(|| format!("target_language {code:?} is not supported"))?,
            };
            format!("Translate the audio into {target}. {AUDIO_LOCATOR}")
        }
        (None, Task::Transcribe) if req.speakers => {
            format!("{SPEAKER_INSTRUCTION} {AUDIO_LOCATOR}")
        }
        (None, Task::Transcribe) => user_turn(req.language),
    };
    Ok(turn)
}

/// A tag the model writes in a transcript and an instruction may name:
/// `<spk:N>`, `<ev:name>`, `<sty:stt:name>`, `<sty:end:name>`.
pub fn is_transcript_tag(token: &str) -> bool {
    let Some(inner) = token.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else {
        return false;
    };
    let name = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
    if let Some(n) = inner.strip_prefix("spk:") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(n) = inner.strip_prefix("ev:") {
        return name(n);
    }
    inner
        .strip_prefix("sty:stt:")
        .or_else(|| inner.strip_prefix("sty:end:"))
        .is_some_and(name)
}

/// The text around the audio locator, which the turn must hold exactly once.
pub fn split_user_turn(turn: &str) -> Result<(&str, &str)> {
    let (before, after) = turn
        .split_once(AUDIO_LOCATOR)
        .ok_or_else(|| anyhow!("the prompt has no {AUDIO_LOCATOR} locator"))?;
    if after.contains(AUDIO_LOCATOR) {
        bail!("the prompt has more than one {AUDIO_LOCATOR} locator");
    }
    Ok((before, after))
}

/// NeMo-Speech's transcript token budget: 6 per second plus 24.
pub fn max_new_tokens(samples: usize, sample_rate: usize) -> usize {
    let seconds_x6 = (6 * samples).div_ceil(sample_rate.max(1));
    (seconds_x6 + 24).max(24)
}

/// Tokens before the loop guard's replay rule applies: 3.5 per second plus 32.
/// Read speech runs at about 3 tokens/s; past this floor a replay of earlier
/// text is a runaway, not a repeated sentence in the recording.
pub fn replay_floor(samples: usize, sample_rate: usize) -> usize {
    (7 * samples).div_ceil(2 * sample_rate.max(1)) + 32
}

/// The prefix of a runaway decode to keep, given the `heard` words of the CTC head:
/// `None` when `text` has at most 10% (and 8 words) more, else `1.05 * heard + 4` words.
pub fn trim_to_heard(text: &str, heard: usize) -> Option<&str> {
    let words = text.split_whitespace().count();
    if words <= heard + heard / 10 + 8 {
        return None;
    }
    let keep = heard + heard / 20 + 4;
    let mut seen = 0;
    let mut in_word = false;
    for (i, c) in text.char_indices() {
        let space = c.is_whitespace();
        if space && in_word {
            seen += 1;
            if seen == keep {
                return Some(&text[..i]);
            }
        }
        in_word = !space;
    }
    None
}

/// Near-digital silence (peak below -60 dBFS, RMS below -90 dBFS); the decoder
/// would invent text for it.
pub fn near_silent(pcm: &[i16]) -> bool {
    if pcm.is_empty() {
        return true;
    }
    let peak = pcm.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / pcm.len() as f64).sqrt() / 32768.0;
    f64::from(peak) / 32768.0 < 1e-3 && rms < 3e-5
}

pub fn chunks(n: usize, chunk: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let chunk = chunk.max(1);
    (0..n.div_ceil(chunk)).map(move |i| i * chunk..((i + 1) * chunk).min(n))
}

/// Context cells needed: prompt text, one per audio frame, the budget, plus template slack.
pub fn context_needed(text_tokens: usize, frames: usize, budget: usize) -> usize {
    text_tokens + frames + budget + 8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    EndOfTurn,
    Budget,
    Repetition(Cycle),
}

impl Stop {
    /// The `X-Llmman-Decode-Stop` header value; `None` for a complete transcript.
    pub fn header(self) -> Option<&'static str> {
        match self {
            Stop::EndOfTurn => None,
            Stop::Budget => Some("token-budget"),
            Stop::Repetition(_) => Some("repetition"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generated {
    pub text: String,
    /// Tokens kept (end of turn excluded).
    pub tokens: usize,
    /// Tokens decoded, including those the loop guard cut off.
    pub decoded: usize,
    pub stop: Stop,
}

/// Fits the longest request: an hour of audio is 45,000 frames, plus its transcript.
pub const MAX_CONTEXT: u32 = 73_728;

struct Output {
    bytes: Vec<u8>,
    /// Transcript byte length after each token, to cut it.
    ends: Vec<usize>,
    guard: LoopGuard,
}

impl Output {
    fn new(replay_after: usize) -> Output {
        Output {
            bytes: Vec::new(),
            ends: Vec::new(),
            guard: LoopGuard::new(replay_after),
        }
    }

    fn len(&self) -> usize {
        self.ends.len()
    }
}

pub struct Decoder {
    api: &'static Api,
    model: *mut ffi::LlamaModel,
    ctx: *mut ffi::LlamaContextT,
    sampler: *mut ffi::LlamaSampler,
    vocab: *const ffi::LlamaVocab,
    n_embd: usize,
    n_ctx: usize,
    turn_end: Option<i32>,
    draft: Option<Draft>,
    /// Polled by llama.cpp's CPU compute; see [`Decoder::set_abort_flag`].
    abort: Arc<AtomicBool>,
}

// SAFETY: the raw pointers belong to this value alone; the worker mutex serializes use.
unsafe impl Send for Decoder {}

unsafe extern "C" fn abort_requested(data: *mut c_void) -> bool {
    (*(data as *const AtomicBool)).load(Ordering::Relaxed)
}

/// libllama's log callback: warnings and errors only. The load and graph traces
/// are thousands of lines, some not UTF-8, which the daemon's output relay cannot
/// read; a worker still writing after the relay gave up dies on the broken pipe.
pub(super) unsafe extern "C" fn log_warnings(level: c_int, text: *const c_char, _: *mut c_void) {
    const GGML_LOG_LEVEL_WARN: c_int = 3;
    const GGML_LOG_LEVEL_CONT: c_int = 5;
    static LAST: AtomicI32 = AtomicI32::new(0);
    let level = if level == GGML_LOG_LEVEL_CONT {
        LAST.load(Ordering::Relaxed)
    } else {
        LAST.store(level, Ordering::Relaxed);
        level
    };
    if level >= GGML_LOG_LEVEL_WARN && !text.is_null() {
        let line = String::from_utf8_lossy(CStr::from_ptr(text).to_bytes()).into_owned();
        // a closed pipe must not stop a decode
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

/// Context of a draft-model error; the target can go on without the draft.
#[derive(Debug)]
struct DraftFailed;

impl std::fmt::Display for DraftFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the draft model failed")
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // the draft context points at the target's
        self.draft = None;
        unsafe {
            (self.api.llama_sampler_free)(self.sampler);
            (self.api.llama_free)(self.ctx);
            (self.api.llama_model_free)(self.model);
        }
    }
}

impl Decoder {
    /// Loads the decoder GGUF and creates a one-sequence context of [`MAX_CONTEXT`] cells.
    pub fn load(
        api: &'static Api,
        path: &std::path::Path,
        draft: Option<&std::path::Path>,
        use_gpu: bool,
        n_threads: i32,
    ) -> Result<Decoder> {
        let cpath = CString::new(path.to_string_lossy().as_bytes())?;
        // the target's recurrent layers keep one snapshot per drafted token (`n_rs_seq`),
        // so a rejected draft can be rolled back
        let draft_block = draft.and_then(|p| {
            let block = Draft::supported(api)
                .then(|| crate::gguf::read_info(p).ok())
                .flatten()
                .and_then(|info| super::spec::block_size(&info));
            if block.is_none() {
                eprintln!(
                    "[llmman] salm: the draft model {} is not used: this llama.cpp has no \
                     DFlash support or the file has no usable block size",
                    p.display()
                );
            }
            block
        });
        unsafe {
            (api.llama_log_set)(Some(log_warnings), ptr::null_mut());
            let mut mp = (api.llama_model_default_params)();
            {
                let p = mp.view_mut::<LlamaModelParams>();
                ffi::check_model_params(p)?;
                p.n_gpu_layers = if use_gpu { 999 } else { 0 };
            }
            let mut cp = (api.llama_context_default_params)();
            {
                let p = cp.view_mut::<LlamaContextParams>();
                ffi::check_context_params(p)?;
                p.n_ctx = MAX_CONTEXT;
                p.n_batch = PREFILL_CHUNK as u32;
                p.n_ubatch = PREFILL_CHUNK as u32;
                p.n_seq_max = 1;
                p.n_rs_seq = draft_block.map_or(0, |b| b.saturating_sub(1) as u32);
                p.n_threads = n_threads;
                p.n_threads_batch = n_threads;
                p.no_perf = true;
            }
            let model = (api.llama_model_load_from_file)(cpath.as_ptr(), mp);
            if model.is_null() {
                bail!("llama.cpp could not load the decoder {}", path.display());
            }
            let ctx = (api.llama_init_from_model)(model, cp);
            if ctx.is_null() {
                (api.llama_model_free)(model);
                bail!("llama.cpp could not create a context for the decoder");
            }
            let sampler =
                (api.llama_sampler_chain_init)((api.llama_sampler_chain_default_params)());
            (api.llama_sampler_chain_add)(sampler, (api.llama_sampler_init_greedy)());
            let vocab = (api.llama_model_get_vocab)(model);
            let mut dec = Decoder {
                api,
                model,
                ctx,
                sampler,
                vocab,
                n_embd: (api.llama_model_n_embd)(model) as usize,
                n_ctx: MAX_CONTEXT as usize,
                turn_end: None,
                draft: None,
                abort: Arc::new(AtomicBool::new(false)),
            };
            if let (Some(path), Some(block)) = (draft, draft_block) {
                let attached = Draft::attach(
                    api,
                    path,
                    model,
                    ctx,
                    block,
                    MAX_CONTEXT,
                    PREFILL_CHUNK as u32,
                    use_gpu,
                    n_threads,
                );
                match attached {
                    Ok(d) => dec.draft = Some(d),
                    Err(e) => eprintln!("[llmman] salm: the draft model is not used: {e:#}"),
                }
            }
            dec.set_abort_flag(Arc::new(AtomicBool::new(false)));
            dec.turn_end = match dec.tokenize(TURN_END)?.as_slice() {
                [t] => Some(*t),
                _ => None,
            };
            Ok(dec)
        }
    }

    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Makes llama.cpp's CPU compute stop after the current node while `flag` is
    /// set. The decoder keeps the flag alive.
    pub fn set_abort_flag(&mut self, flag: Arc<AtomicBool>) {
        let data = Arc::as_ptr(&flag) as *mut c_void;
        self.abort = flag;
        unsafe { (self.api.llama_set_abort_callback)(self.ctx, Some(abort_requested), data) };
    }

    /// Tokens of `text` with special tokens parsed and no BOS (the template starts the prompt).
    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let ctext = CString::new(text)?;
        let mut tokens = vec![0i32; text.len() + 16];
        let run = |tokens: &mut [i32]| unsafe {
            (self.api.llama_tokenize)(
                self.vocab,
                ctext.as_ptr(),
                text.len() as i32,
                tokens.as_mut_ptr(),
                tokens.len() as i32,
                false,
                true,
            )
        };
        let mut n = run(&mut tokens);
        if n < 0 {
            tokens.resize((-n) as usize, 0);
            n = run(&mut tokens);
        }
        if n < 0 {
            bail!("the decoder could not tokenize the prompt");
        }
        tokens.truncate(n as usize);
        Ok(tokens)
    }

    /// The first control or user-defined token in `text` other than the audio locator
    /// and transcript tags ([`is_transcript_tag`]); it would let a client write the
    /// chat template's own turn markers.
    pub fn special_token_in(&self, text: &str) -> Result<Option<String>> {
        const CONTROL: c_int = 1 << 3;
        const USER_DEFINED: c_int = 1 << 4;
        for id in self.tokenize(text)? {
            unsafe {
                if (self.api.llama_vocab_get_attr)(self.vocab, id) & (CONTROL | USER_DEFINED) == 0 {
                    continue;
                }
                let raw = (self.api.llama_vocab_get_text)(self.vocab, id);
                if raw.is_null() {
                    continue;
                }
                let token = String::from_utf8_lossy(CStr::from_ptr(raw).to_bytes()).into_owned();
                if token != AUDIO_LOCATOR && !is_transcript_tag(&token) {
                    return Ok(Some(token));
                }
            }
        }
        Ok(None)
    }

    /// Runs the prompt (`prefix` tokens, audio `embeddings`, `suffix` tokens) and
    /// decodes greedily, at most `budget` tokens. `cancelled` is asked between
    /// batches and steps. If the draft model fails, the request and all later ones
    /// run without it.
    pub fn generate(
        &mut self,
        prefix: &[i32],
        embeddings: &[f32],
        suffix: &[i32],
        budget: usize,
        replay_after: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Generated> {
        let run = |d: &mut Decoder| {
            d.generate_once(prefix, embeddings, suffix, budget, replay_after, cancelled)
        };
        match run(self) {
            Err(e) if self.draft.is_some() && !cancelled() && e.is::<DraftFailed>() => {
                eprintln!("[llmman] salm: the draft model failed, decoding without it: {e:#}");
                self.draft = None;
                run(self)
            }
            r => r,
        }
    }

    fn generate_once(
        &mut self,
        prefix: &[i32],
        embeddings: &[f32],
        suffix: &[i32],
        budget: usize,
        replay_after: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Generated> {
        let frames = embeddings.len() / self.n_embd;
        if !embeddings.len().is_multiple_of(self.n_embd) || suffix.is_empty() {
            bail!("the decoder was given a malformed prompt");
        }
        let needed = context_needed(prefix.len() + suffix.len(), frames, budget);
        if needed > self.n_ctx {
            bail!(
                "the audio needs {needed} context cells, the decoder holds {}",
                self.n_ctx
            );
        }
        let api = self.api;
        unsafe {
            (api.llama_memory_clear)((api.llama_get_memory)(self.ctx), true);
            if let Some(d) = &self.draft {
                d.clear();
            }
            let mut pos = 0i32;
            for run in chunks(prefix.len(), PREFILL_CHUNK) {
                let from = pos;
                self.decode_tokens(&prefix[run], &mut pos, false, cancelled)?;
                self.feed_draft(from, pos)?;
            }
            for run in chunks(frames, PREFILL_CHUNK) {
                let from = pos;
                self.decode_embeddings(
                    &embeddings[run.start * self.n_embd..run.end * self.n_embd],
                    &mut pos,
                    cancelled,
                )?;
                self.feed_draft(from, pos)?;
            }
            for run in chunks(suffix.len(), PREFILL_CHUNK) {
                let logits = run.end == suffix.len();
                let from = pos;
                self.decode_tokens(&suffix[run], &mut pos, logits, cancelled)?;
                self.feed_draft(from, pos)?;
            }
            let mut out = Output::new(replay_after);
            let mut sampled = (api.llama_sampler_sample)(self.sampler, self.ctx, -1);
            let mut drafted = 0usize;
            let mut accepted = 0usize;
            let mut stop = Stop::Budget;
            'steps: while out.len() < budget {
                if cancelled() {
                    bail!("graph compute cancelled");
                }
                if let Some(s) = self.record(&mut out, sampled) {
                    stop = s;
                    break;
                }
                if out.len() >= budget {
                    break;
                }
                let guess = match self.draft.as_mut() {
                    Some(d) => d
                        .draft(sampled, pos, budget - out.len())
                        .context(DraftFailed)?,
                    None => Vec::new(),
                };
                let from = pos;
                let mut rows = Vec::with_capacity(guess.len() + 1);
                rows.push(sampled);
                rows.extend_from_slice(&guess);
                self.decode_rows(&rows, &mut pos, cancelled)?;
                self.feed_draft(from, pos)?;
                // the target's own choice after each row, while the draft agrees
                let mut kept = 0usize;
                let next = loop {
                    let t = (api.llama_sampler_sample)(self.sampler, self.ctx, kept as i32);
                    if kept < guess.len() && guess[kept] == t {
                        kept += 1;
                    } else {
                        break t;
                    }
                };
                drafted += guess.len();
                accepted += kept;
                for &t in &guess[..kept] {
                    if let Some(s) = self.record(&mut out, t) {
                        stop = s;
                        break 'steps;
                    }
                    if out.len() >= budget {
                        break 'steps;
                    }
                }
                if kept < guess.len() {
                    let new_pos = from + 1 + kept as i32;
                    self.drop_cells(new_pos)?;
                    pos = new_pos;
                }
                sampled = next;
            }
            (api.llama_memory_clear)((api.llama_get_memory)(self.ctx), true);
            if let Some(d) = &self.draft {
                d.clear();
                if drafted > 0 {
                    eprintln!(
                        "[llmman] salm: draft accepted {accepted} of {drafted} tokens ({:.0}%)",
                        100.0 * accepted as f64 / drafted as f64
                    );
                }
            }
            let decoded = out.len();
            let tokens = match stop {
                Stop::Repetition(_) => out.guard.keep(),
                _ => decoded,
            };
            out.bytes.truncate(match tokens {
                0 => 0,
                n => out.ends[n - 1],
            });
            Ok(Generated {
                text: String::from_utf8_lossy(&out.bytes).into_owned(),
                tokens,
                decoded,
                stop,
            })
        }
    }

    /// Adds token `id` to `out`; `Some(stop)` at the end of turn (not recorded) or
    /// when the loop guard fires.
    unsafe fn record(&self, out: &mut Output, id: i32) -> Option<Stop> {
        let api = self.api;
        if Some(id) == self.turn_end || (api.llama_vocab_is_eog)(self.vocab, id) {
            return Some(Stop::EndOfTurn);
        }
        let to_piece = |buf: &mut [u8]| {
            (api.llama_token_to_piece)(
                self.vocab,
                id,
                buf.as_mut_ptr() as *mut _,
                buf.len() as i32,
                0,
                // special = true: the model's tags (`<spk:0>`, `<ev:laughter>`) are
                // control tokens and part of its answer
                true,
            )
        };
        let mut small = [0u8; 256];
        let mut n = to_piece(&mut small);
        let mut long = Vec::new();
        let piece: &[u8] = if n < 0 {
            long.resize(n.unsigned_abs() as usize, 0);
            n = to_piece(&mut long);
            &long
        } else {
            &small
        };
        if n > 0 {
            out.bytes.extend_from_slice(&piece[..n as usize]);
        }
        out.ends.push(out.bytes.len());
        if out.guard.push(id) {
            return Some(Stop::Repetition(out.guard.cycle().unwrap_or(Cycle::Replay)));
        }
        None
    }

    fn feed_draft(&mut self, from: i32, to: i32) -> Result<()> {
        match self.draft.as_mut() {
            Some(d) if to > from => d.inject(from, (to - from) as usize).context(DraftFailed),
            _ => Ok(()),
        }
    }

    unsafe fn drop_cells(&self, pos: i32) -> Result<()> {
        let api = self.api;
        let rm = api
            .llama_memory_seq_rm
            .ok_or_else(|| anyhow!("this libllama cannot drop cells"))?;
        if !rm((api.llama_get_memory)(self.ctx), 0, pos, -1) {
            bail!("the decoder could not roll back its rejected draft tokens");
        }
        if let Some(d) = &self.draft {
            d.truncate(pos).context(DraftFailed)?;
        }
        Ok(())
    }

    unsafe fn decode_rows(
        &self,
        tokens: &[i32],
        pos: &mut i32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let api = self.api;
        let mut batch = (api.llama_batch_init)(tokens.len() as i32, 0, 1);
        for (i, &tok) in tokens.iter().enumerate() {
            *batch.token.add(i) = tok;
        }
        batch.n_tokens = tokens.len() as i32;
        for i in 0..tokens.len() {
            *batch.pos.add(i) = *pos;
            *batch.n_seq_id.add(i) = 1;
            **batch.seq_id.add(i) = 0;
            *batch.logits.add(i) = 1;
            *pos += 1;
        }
        let ret = self.decode(batch, cancelled);
        (api.llama_batch_free)(batch);
        ret
    }

    /// `logits` asks for the last token's.
    unsafe fn decode_tokens(
        &self,
        tokens: &[i32],
        pos: &mut i32,
        logits: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let api = self.api;
        let mut batch = (api.llama_batch_init)(tokens.len() as i32, 0, 1);
        for (i, &tok) in tokens.iter().enumerate() {
            *batch.token.add(i) = tok;
        }
        batch.n_tokens = tokens.len() as i32;
        self.fill(&batch, tokens.len(), pos, logits);
        let ret = self.decode(batch, cancelled);
        (api.llama_batch_free)(batch);
        ret
    }

    unsafe fn decode_embeddings(
        &self,
        embd: &[f32],
        pos: &mut i32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let api = self.api;
        let n = embd.len() / self.n_embd;
        let mut batch = (api.llama_batch_init)(n as i32, self.n_embd as i32, 1);
        ptr::copy_nonoverlapping(embd.as_ptr(), batch.embd, embd.len());
        batch.n_tokens = n as i32;
        self.fill(&batch, n, pos, false);
        let ret = self.decode(batch, cancelled);
        (api.llama_batch_free)(batch);
        ret
    }

    unsafe fn fill(&self, batch: &LlamaBatch, n: usize, pos: &mut i32, logits: bool) {
        for i in 0..n {
            *batch.pos.add(i) = *pos;
            *batch.n_seq_id.add(i) = 1;
            **batch.seq_id.add(i) = 0;
            *batch.logits.add(i) = i8::from(logits && i + 1 == n);
            *pos += 1;
        }
    }

    unsafe fn decode(&self, batch: LlamaBatch, cancelled: &dyn Fn() -> bool) -> Result<()> {
        if cancelled() {
            bail!("graph compute cancelled");
        }
        match (self.api.llama_decode)(self.ctx, batch) {
            0 => Ok(()),
            2 => bail!("graph compute cancelled"),
            1 => bail!("the decoder found no free context cells"),
            code => bail!("llama_decode failed with {code}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_names_follow_the_primary_subtag() {
        assert_eq!(language_name("en"), Some("English"));
        assert_eq!(language_name("en-US"), Some("English"));
        assert_eq!(language_name("de_DE"), Some("German"));
        assert_eq!(language_name(" FR "), Some("French"));
        assert_eq!(language_name("nb"), Some("Norwegian"));
        assert_eq!(language_name("fil"), Some("Filipino"));
        for code in ["", "und", "auto", "eng", "en-US-x", "-en", "xx"] {
            assert_eq!(language_name(code), None, "{code:?}");
        }
        assert_eq!(LANGUAGES.len(), 43);
    }

    #[test]
    fn the_user_turn_ends_with_the_locator_and_hints_a_known_language() {
        let plain = user_turn(None);
        assert!(plain.starts_with("Produce a verbatim transcript of the audio. Preserve named"));
        assert!(plain.ends_with("do not translate. <|audio|>"));
        assert_eq!(user_turn(Some("und")), plain);
        assert_eq!(user_turn(Some("")), plain);
        let fr = user_turn(Some("fr-CA"));
        assert!(
            fr.ends_with("do not translate. The speech is in French. <|audio|>"),
            "{fr}"
        );
        assert_eq!(fr.matches(AUDIO_LOCATOR).count(), 1);
    }

    #[test]
    fn a_request_without_a_prompt_gets_exactly_the_default_turn() {
        for language in [None, Some(""), Some("und"), Some("en"), Some("fr-CA")] {
            let req = PromptRequest {
                language,
                ..Default::default()
            };
            assert_eq!(
                plan_prompt(&req).unwrap(),
                user_turn(language),
                "{language:?}"
            );
        }
        let blank = PromptRequest {
            instruction: Some("  \n"),
            language: Some("de"),
            ..Default::default()
        };
        assert_eq!(plan_prompt(&blank).unwrap(), user_turn(Some("de")));
    }

    #[test]
    fn a_client_instruction_replaces_the_default_and_takes_no_language_hint() {
        let req = PromptRequest {
            instruction: Some("  Transcribe without punctuation. \n"),
            language: Some("fr"),
            ..Default::default()
        };
        assert_eq!(
            plan_prompt(&req).unwrap(),
            "Transcribe without punctuation. <|audio|>"
        );
        let bad = PromptRequest {
            instruction: Some("say <|audio|> twice"),
            ..Default::default()
        };
        assert!(plan_prompt(&bad).unwrap_err().contains("<|audio|>"));
    }

    #[test]
    fn translation_and_speaker_prompts_follow_the_served_wording() {
        let en = PromptRequest {
            task: Task::Translate,
            ..Default::default()
        };
        assert_eq!(
            plan_prompt(&en).unwrap(),
            "Translate the audio into English. <|audio|>"
        );
        let de = PromptRequest {
            task: Task::Translate,
            target: Some("de-DE"),
            language: Some("fr"),
            ..Default::default()
        };
        assert_eq!(
            plan_prompt(&de).unwrap(),
            "Translate the audio into German. <|audio|>"
        );
        let unknown = PromptRequest {
            task: Task::Translate,
            target: Some("xx"),
            ..Default::default()
        };
        assert!(plan_prompt(&unknown).unwrap_err().contains("not supported"));
        let custom = PromptRequest {
            task: Task::Translate,
            instruction: Some("Please translate the given speech to German."),
            ..Default::default()
        };
        assert_eq!(
            plan_prompt(&custom).unwrap(),
            "Please translate the given speech to German. <|audio|>"
        );
        let spk = PromptRequest {
            speakers: true,
            language: Some("en"),
            ..Default::default()
        };
        let turn = plan_prompt(&spk).unwrap();
        assert!(turn.starts_with("Transcribe this audio. Include all spoken words"));
        assert!(turn.ends_with("speaker-tagged transcript. <|audio|>"));
        assert!(!turn.contains("The speech is in"));
    }

    #[test]
    fn transcript_tags_are_the_models_own_vocabulary() {
        for tag in [
            "<spk:0>",
            "<spk:12>",
            "<ev:laughter>",
            "<sty:stt:formal>",
            "<sty:end:formal>",
        ] {
            assert!(is_transcript_tag(tag), "{tag}");
        }
        for tag in [
            "<|im_end|>",
            "<spk:>",
            "<spk:a>",
            "<ev:>",
            "<ev:Laugh>",
            "<sty:mid:x>",
            "spk:0",
            "<think>",
        ] {
            assert!(!is_transcript_tag(tag), "{tag}");
        }
    }

    #[test]
    fn the_locator_splits_the_turn_once() {
        assert_eq!(split_user_turn("a <|audio|>").unwrap(), ("a ", ""));
        assert_eq!(split_user_turn("a <|audio|> b").unwrap(), ("a ", " b"));
        assert!(split_user_turn("no locator").is_err());
        assert!(split_user_turn("<|audio|><|audio|>").is_err());
        let turn = user_turn(None);
        let (before, after) = split_user_turn(&turn).unwrap();
        assert!(before.ends_with("translate. ") && after.is_empty());
        let text = format!("{CHAT_PREFIX}{before}[audio]{after}{CHAT_SUFFIX}");
        assert!(text.starts_with("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nProduce"));
        assert!(text.ends_with("[audio]<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn the_token_budget_is_six_per_second_plus_24() {
        let sr = 16_000;
        assert_eq!(max_new_tokens(0, sr), 24);
        assert_eq!(max_new_tokens(320, sr), 24 + 1);
        assert_eq!(max_new_tokens(16_000, sr), 30);
        // 33.6 s: ceil(201.6) + 24
        assert_eq!(max_new_tokens(537_600, sr), 226);
        assert_eq!(max_new_tokens(MAX_SECONDS * sr, sr), 6 * 3600 + 24);
    }

    #[test]
    fn the_replay_floor_sits_between_speech_and_the_budget() {
        let sr = 16_000;
        assert_eq!(replay_floor(0, sr), 32);
        assert_eq!(replay_floor(33 * sr, sr), 116 + 32);
        for secs in [1usize, 30, 100, 3600] {
            let floor = replay_floor(secs * sr, sr);
            assert!(floor > 3 * secs, "{secs} s");
        }
        // under about 3 s the budget ends a decode before the floor
        for secs in [30usize, 100, 3600] {
            assert!(replay_floor(secs * sr, sr) < max_new_tokens(secs * sr, sr));
        }
    }

    #[test]
    fn a_runaway_tail_is_cut_to_what_the_audio_holds() {
        let text = (0..200)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        // 100 words heard: up to 118 are doubt-free, 200 are a runaway
        assert_eq!(
            trim_to_heard(&text, 100),
            Some(text.rsplit_once(" w109").unwrap().0)
        );
        assert_eq!(
            trim_to_heard(&text, 100)
                .unwrap()
                .split_whitespace()
                .count(),
            109
        );
        assert_eq!(trim_to_heard(&text, 185), None);
        assert_eq!(trim_to_heard("a b c", 0), None);
        assert_eq!(trim_to_heard("", 0), None);
        // a short transcript is never cut below 8 words of slack
        let ten = "a b c d e f g h i j";
        assert_eq!(trim_to_heard(ten, 0), Some("a b c d"));
        assert_eq!(trim_to_heard("a b c d e f g h", 0), None);
    }

    #[test]
    fn silence_is_digital_zero_or_below_minus_60_dbfs() {
        assert!(near_silent(&[]));
        assert!(near_silent(&[0; 16_000]));
        // one LSB of dither is silence, a steady +-1 LSB (rms 3.05e-5) is not
        assert!(near_silent(&[0, 0, 1, 0]));
        assert!(!near_silent(&[1, -1, 1, -1]));
        // peak 32 / 32768 = 1e-3 is not below the threshold
        assert!(!near_silent(&[32; 100]));
        // a single click is above -60 dBFS
        let mut click = vec![0i16; 16_000];
        click[100] = 2000;
        assert!(!near_silent(&click));
        // a quiet but steady hum: peak under 1e-3, rms over 3e-5
        let hum: Vec<i16> = (0..16_000)
            .map(|i| if i % 2 == 0 { 20 } else { -20 })
            .collect();
        assert!(!near_silent(&hum));
    }

    #[test]
    fn prefill_runs_are_bounded_and_cover_every_row() {
        let runs: Vec<_> = chunks(1100, 512).collect();
        assert_eq!(runs, vec![0..512, 512..1024, 1024..1100]);
        assert_eq!(chunks(0, 512).count(), 0);
        assert_eq!(chunks(512, 512).collect::<Vec<_>>(), vec![0..512]);
        assert_eq!(
            chunks(45_000, PREFILL_CHUNK)
                .map(|r| r.len())
                .sum::<usize>(),
            45_000
        );
    }

    #[test]
    fn an_hour_of_audio_fits_the_context() {
        let frames = MAX_SECONDS * 25 / 2;
        let budget = max_new_tokens(MAX_SECONDS * 16_000, 16_000);
        assert!(context_needed(120, frames, budget) <= MAX_CONTEXT as usize);
        assert!(context_needed(120, 2 * frames, 2 * budget) > MAX_CONTEXT as usize);
    }

    #[test]
    fn a_draft_failure_is_told_apart_from_the_targets() {
        let draft = Err::<(), _>(anyhow!("llama_decode failed")).context(DraftFailed);
        assert!(draft.unwrap_err().is::<DraftFailed>());
        assert!(!anyhow!("llama_decode failed").is::<DraftFailed>());
    }
}
