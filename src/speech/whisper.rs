//! In-process transcription of multilingual Whisper GGUFs (transcribe.cpp layout).
mod graph;
mod model;

use anyhow::{Context, Result};
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::HeaderMap,
    response::Response,
    routing::post,
    Router,
};
use std::{
    path::Path,
    sync::{atomic::AtomicBool, Arc, Mutex},
};
use tokenizers::{decoders::byte_level::ByteLevel, Decoder};
use tokio::sync::Semaphore;

use super::{
    loop_guard::LoopGuard,
    server::{self, Clip, Error},
};
use crate::mediagen::{
    backend::Backend,
    ffi::Api,
    http,
    weights::{self, LoadOpts, Weights},
};
use model::{Config, TEXT_CTX};

pub struct Worker {
    cfg: Arc<Config>,
    weights: Weights,
    basis: Vec<f32>,
    be: Backend,
}

impl Worker {
    pub fn load(path: &Path, api: &'static Api, threads: i32) -> Result<Self> {
        anyhow::ensure!(
            api.ggml_set_rows.is_some(),
            "Whisper requires ggml_set_rows from the pinned llama.cpp release"
        );
        let cfg = Arc::new(Config::from_info(&crate::gguf::read_info_full(path)?)?);
        let idx = weights::read_index(path)?;
        cfg.check(&idx)?;
        let be = Backend::new(
            api,
            false,
            threads,
            super::graph_nodes(cfg.enc.max(cfg.dec)),
        )?;
        let weights = Weights::load_files_indexed(
            api,
            &[path],
            &[idx],
            be.weight_buft(),
            &LoadOpts::default(),
        )?;
        let basis = graph::basis(&weights.read_f32("frontend.window")?);
        Ok(Self {
            cfg,
            weights,
            basis,
            be,
        })
    }

    fn transcribe(
        &mut self,
        samples: &[i16],
        language: Option<usize>,
        gone: Arc<AtomicBool>,
    ) -> Result<(Vec<Clip>, String), Error> {
        if samples.is_empty() {
            return Err(Error::Invalid("the audio is empty".into()));
        }
        self.be.set_abort_flag(gone);
        self.cfg.clips(samples, language, |pcm| {
            if self.be.cancelled() {
                return Err(Error::Cancelled);
            }
            if server::is_silent(pcm) {
                return Ok(None);
            }
            let failure = |e| server::compute_error(e, self.be.cancelled());
            let Some(mel) = self.features(pcm).map_err(failure)? else {
                return Ok(None);
            };
            let encoded = self.encode(&mel).map_err(failure)?;
            self.decode(&encoded, language).map(Some).map_err(failure)
        })
    }
}

impl Config {
    fn clips(
        &self,
        mut samples: &[i16],
        language: Option<usize>,
        mut decode: impl FnMut(&[i16]) -> Result<Option<(String, usize)>, Error>,
    ) -> Result<(Vec<Clip>, String), Error> {
        let mut clips = Vec::new();
        let len = samples.len();
        let mut detected = language;
        while !samples.is_empty() {
            let (pcm, tail) = samples.split_at(clip_len(samples));
            samples = tail;
            let mut clip = Clip {
                text: String::new(),
                end: len - tail.len(),
            };
            if let Some((text, id)) = decode(pcm)? {
                // Report the first speech language, but keep detecting per clip.
                if !text.is_empty() {
                    detected.get_or_insert(id);
                }
                clip.text = text;
            }
            clips.push(clip);
        }
        let code = self
            .languages
            .iter()
            .find(|(_, id)| Some(*id) == detected)
            .map_or("und", |(code, _)| code.as_str());
        Ok((clips, code.to_owned()))
    }
}

/// Start with evenly sized clips, then look back about five seconds for
/// a quiet frame, as in speech-LM realtime. Keep enough samples in this
/// clip that the remaining ones still fit in the same number of windows.
fn clip_len(samples: &[i16]) -> usize {
    const MAX: usize = server::CLIP_SECONDS * server::SAMPLE_RATE;
    if samples.len() <= MAX {
        return samples.len();
    }
    let n = samples.len().div_ceil(MAX);
    let target = samples.len() / n;
    let prefix = &samples[..target];
    // Keep a pause at the original boundary. An even quieter frame far
    // back in the clip could leave one side with only background noise.
    if super::salm_realtime::ends_in_quiet_frame(prefix) {
        return target;
    }
    let earliest = samples.len() - (n - 1) * MAX;
    let window = (target - earliest).min(5 * server::SAMPLE_RATE);
    super::salm_realtime::quietest_cut(prefix, window).max(earliest)
}

/// Whisper's English names beyond the speech-LM hint vocabulary, including
/// the aliases in openai/whisper's tokenizer. Resolve Norwegian to `no`
/// before the speech-LM table, which also uses that name for `nn`.
fn language_code(input: &str) -> Option<&str> {
    const NAMES: &[(&str, &str)] = &[
        ("af", "Afrikaans"),
        ("sq", "Albanian"),
        ("am", "Amharic"),
        ("as", "Assamese"),
        ("az", "Azerbaijani"),
        ("ba", "Bashkir"),
        ("eu", "Basque"),
        ("be", "Belarusian"),
        ("bs", "Bosnian"),
        ("br", "Breton"),
        ("my", "Burmese"),
        ("yue", "Cantonese"),
        ("es", "Castilian"),
        ("ca", "Catalan"),
        ("fo", "Faroese"),
        ("nl", "Flemish"),
        ("gl", "Galician"),
        ("ka", "Georgian"),
        ("gu", "Gujarati"),
        ("ht", "Haitian"),
        ("ht", "Haitian Creole"),
        ("ha", "Hausa"),
        ("haw", "Hawaiian"),
        ("is", "Icelandic"),
        ("jw", "Javanese"),
        ("kn", "Kannada"),
        ("kk", "Kazakh"),
        ("km", "Khmer"),
        ("lo", "Lao"),
        ("la", "Latin"),
        ("lb", "Letzeburgesch"),
        ("ln", "Lingala"),
        ("lb", "Luxembourgish"),
        ("mk", "Macedonian"),
        ("mg", "Malagasy"),
        ("ms", "Malay"),
        ("ml", "Malayalam"),
        ("zh", "Mandarin"),
        ("mi", "Maori"),
        ("mr", "Marathi"),
        ("ro", "Moldavian"),
        ("ro", "Moldovan"),
        ("mn", "Mongolian"),
        ("my", "Myanmar"),
        ("ne", "Nepali"),
        ("no", "Norwegian"),
        ("nn", "Nynorsk"),
        ("oc", "Occitan"),
        ("pa", "Panjabi"),
        ("ps", "Pashto"),
        ("fa", "Persian"),
        ("pa", "Punjabi"),
        ("ps", "Pushto"),
        ("sa", "Sanskrit"),
        ("sr", "Serbian"),
        ("sn", "Shona"),
        ("sd", "Sindhi"),
        ("si", "Sinhala"),
        ("si", "Sinhalese"),
        ("so", "Somali"),
        ("su", "Sundanese"),
        ("sw", "Swahili"),
        ("tl", "Tagalog"),
        ("tg", "Tajik"),
        ("tt", "Tatar"),
        ("te", "Telugu"),
        ("bo", "Tibetan"),
        ("tk", "Turkmen"),
        ("ur", "Urdu"),
        ("uz", "Uzbek"),
        ("ca", "Valencian"),
        ("cy", "Welsh"),
        ("yi", "Yiddish"),
        ("yo", "Yoruba"),
    ];
    if let Some((code, _)) = NAMES
        .iter()
        .chain(super::salm::LANGUAGES)
        .find(|(_, name)| name.eq_ignore_ascii_case(input))
    {
        return Some(code);
    }
    let mut parts = input.split(['-', '_']);
    let primary = parts.next()?;
    // Use only the primary subtag, retaining the model as the authority
    // on which codes it can decode.
    if primary.is_empty()
        || parts
            .any(|p| p.is_empty() || p.len() > 8 || !p.bytes().all(|b| b.is_ascii_alphanumeric()))
    {
        return None;
    }
    Some(primary)
}

// Shift by the largest finite logit. Ignore the same masked and
// non-finite scores as the greedy selection below.
fn log_probability(scores: &[f32], token: usize) -> f32 {
    let finite = scores.iter().copied().filter(|s| s.is_finite());
    let peak = finite.clone().fold(f32::NEG_INFINITY, f32::max);
    let sum = finite.map(|s| (s - peak).exp()).sum::<f32>();
    scores[token] - peak - sum.ln()
}

impl Config {
    fn language(&self, language: Option<&str>) -> Result<Option<usize>, Error> {
        let code = language.unwrap_or_default().trim();
        if code.is_empty() || code.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        language_code(code)
            .and_then(|primary| {
                self.languages
                    .iter()
                    .find(|(lang, _)| lang.eq_ignore_ascii_case(primary))
            })
            .map(|(_, id)| Some(*id))
            .ok_or_else(|| Error::Invalid(format!("unsupported Whisper language: {code}")))
    }

    /// Greedy transcription without timestamps. Language detection uses
    /// only the language-token logits at the start of the transcript.
    fn greedy(
        &self,
        language: Option<usize>,
        mut step: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<(String, usize)> {
        let scores = step(0, self.sot)?;
        // Whisper scores silence at SOT over the full vocabulary, even
        // with an explicit language. Some GGUFs use the HF spelling.
        let likely_silent = (self.transcribe + 1..self.no_timestamps).any(|id| {
            matches!(self.tokens[id].as_str(), "<|nospeech|>" | "<|nocaptions|>")
                && scores[id].is_finite()
                && log_probability(&scores, id).exp() > 0.6
        });
        let language = match language {
            Some(id) => id,
            None => self
                .languages
                .iter()
                .map(|(_, id)| *id)
                .filter(|&id| scores[id].is_finite())
                .min_by(|&a, &b| scores[b].total_cmp(&scores[a]))
                .context("no finite Whisper language scores")?,
        };
        step(1, language)?;
        step(2, self.transcribe)?;
        let mut logits = step(3, self.no_timestamps)?;
        let mut pieces = Vec::new();
        let mut sum_logprob = 0.;
        let mut sampled = 0;
        let mut guard = LoopGuard::new(0);
        // The four prompt tokens count toward the decoder context.
        for pos in 4..TEXT_CTX {
            for &id in &self.suppress {
                logits[id] = f32::NEG_INFINITY;
            }
            if pos == 4 {
                for &id in &self.begin_suppress {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
            let (token, _) = logits[..=self.eot]
                .iter()
                .enumerate()
                .filter(|(_, s)| s.is_finite())
                // Like argmax, keep the first token on an exact tie.
                .min_by(|(_, a), (_, b)| b.total_cmp(a))
                .context("no finite Whisper token scores")?;
            // Only uncertain clips need this extra pass. Include the
            // end token and normalize over just the allowed logits.
            if likely_silent {
                sum_logprob += log_probability(&logits[..=self.eot], token);
                sampled += 1;
            }
            if token == self.eot {
                break;
            }
            pieces.push(self.tokens[token].clone());
            if guard.push(token as i32) {
                pieces.truncate(guard.keep());
                break;
            }
            if pos + 1 == TEXT_CTX {
                break;
            }
            logits = step(pos, token)?;
        }
        if likely_silent && sum_logprob / sampled as f32 <= -1. {
            return Ok((String::new(), language));
        }
        let text = ByteLevel::default()
            .decode(pieces)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((text.trim().to_owned(), language))
    }
}

struct Server {
    // Validate the language before waiting for another transcription.
    cfg: Arc<Config>,
    worker: Mutex<Worker>,
    inflight: Arc<Semaphore>,
    limits: server::Limits,
}

async fn transcriptions(
    State(s): State<Arc<Server>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    let (permit, body, content_type) =
        server::read_transcription_with(&s.inflight, &headers, body, &s.limits, true).await?;
    let (form, format) = server::clip_form(&body, &content_type, &s.limits).await?;
    drop(body);
    let language = s.cfg.language(form.language.as_deref())?;
    let samples = server::decode_wav(&form.file, &s.limits)?;
    drop(form.file);
    super::salm_server::check_max_length(samples.len())?;
    server::transcription_task(permit, format, move |gone| {
        let mut worker = s.worker.lock().unwrap_or_else(|e| e.into_inner());
        worker.transcribe(&samples, language, gone)
    })
    .await
}

/// Batch transcription and discovery, with no realtime route.
pub fn router(worker: Worker, model_name: String, model_path: String) -> Router {
    let limits = super::salm_server::limits();
    let s = Arc::new(Server {
        cfg: worker.cfg.clone(),
        worker: Mutex::new(worker),
        inflight: Arc::new(Semaphore::new(limits.max_inflight)),
        limits,
    });
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions).layer(DefaultBodyLimit::disable()),
        )
        .with_state(s)
        .merge(http::discovery_routes(server::discovery(
            "whisper", model_name, model_path,
        )))
        .merge(http::text_routes_refused(server::NOT_SUPPORTED))
}

#[cfg(test)]
mod tests;
