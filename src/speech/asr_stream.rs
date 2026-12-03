//! One transcription stream of a Nemotron ASR model: PCM goes through the mel front
//! end ([`MelStream`]), each full chunk through [`Encoder::step`] and
//! [`Decoder::decode`]. A whole file is the same loop (push all, then finish).
//! Finishing pads the mel with zero frames (NeMo's `padding_value 0`) up to a full
//! chunk plus one more of right context: a transducer emits its last words late.

use std::time::{Duration, Instant};

use anyhow::{bail, Result};

use super::asr::{AsrHParams, AsrModel, Prompt, TextBuilder, PRE_ENCODE_CACHE, SUBSAMPLING};
use super::asr_encoder::{Caches, Encoder};
use super::mel::MelStream;
use super::rnnt::{Decoder, Emitted};
use crate::mediagen::backend::Backend;

/// What one chunk did.
#[derive(Debug, Clone, Default)]
pub struct ChunkOut {
    /// Encoder frames before this chunk, and in it.
    pub first_frame: usize,
    pub frames: usize,
    /// Text the chunk added, with its leading space except for the stream's first word.
    pub text: String,
    pub tokens: usize,
    pub encode: Duration,
    pub decode: Duration,
}

pub struct Stream {
    right: usize,
    prompt: Prompt,
    mel: MelStream,
    /// Mel frames from stream frame `buf_start`.
    buf: Vec<f32>,
    buf_start: usize,
    /// Stream mel frames already consumed by chunks.
    pos: usize,
    caches: Caches,
    decoder: Decoder,
    text: TextBuilder,
    tokens: Vec<Emitted>,
    finished: bool,
}

impl Stream {
    pub fn new(model: &AsrModel, be: &Backend, right: usize, prompt: &Prompt) -> Result<Stream> {
        Ok(Stream {
            right,
            prompt: prompt.clone(),
            mel: MelStream::new(),
            buf: Vec::new(),
            buf_start: 0,
            pos: 0,
            caches: Caches::new(be, &model.hp)?,
            decoder: Decoder::new(&model.hp),
            text: TextBuilder::default(),
            tokens: Vec::new(),
            finished: false,
        })
    }

    pub fn right_ctx(&self) -> usize {
        self.right
    }

    /// The transcript so far, trimmed.
    pub fn text(&self) -> String {
        self.text.finish()
    }

    /// Language tags the model wrote (the multilingual model, under `auto`).
    pub fn languages(&self) -> &[String] {
        &self.text.tags
    }

    /// The language asked for or, under `auto`, the first tag written (empty if none).
    pub fn language(&self) -> String {
        if self.prompt.auto {
            self.text.tags.first().cloned().unwrap_or_default()
        } else {
            self.prompt.key.clone()
        }
    }

    pub fn tokens(&self) -> &[Emitted] {
        &self.tokens
    }

    pub fn samples(&self) -> usize {
        self.mel.samples()
    }

    pub fn frames(&self) -> usize {
        self.decoder.frames()
    }

    /// Appends PCM; nothing is computed until [`Stream::advance`].
    pub fn push(&mut self, model: &AsrModel, pcm: &[i16]) -> Result<()> {
        if self.finished {
            bail!("the stream is finished");
        }
        self.mel.push(&model.mel, pcm);
        let frames = self.mel.take(&model.mel, usize::MAX, false);
        self.buf.extend(frames);
        Ok(())
    }

    fn have(&self, hp: &AsrHParams) -> usize {
        self.buf_start + self.buf.len() / hp.n_mels
    }

    /// Runs every full chunk the audio allows; `finish` first ends the stream (rest of the mel, then zero padding).
    pub fn advance(
        &mut self,
        model: &AsrModel,
        be: &Backend,
        enc: &Encoder,
        finish: bool,
    ) -> Result<Vec<ChunkOut>> {
        let hp = &model.hp;
        if enc.right_ctx() != self.right {
            bail!(
                "the stream runs at right context {}, not {}",
                self.right,
                enc.right_ctx()
            );
        }
        if finish && !self.finished {
            self.finished = true;
            let rest = self.mel.take(&model.mel, usize::MAX, true);
            self.buf.extend(rest);
            let real = self.buf_start + self.buf.len() / hp.n_mels;
            if real > 0 {
                let pad = PRE_ENCODE_CACHE + 2 * SUBSAMPLING * (1 + self.right);
                self.buf.resize(self.buf.len() + pad * hp.n_mels, 0.0);
            }
        }
        let mut out = Vec::new();
        loop {
            let first = self.caches.is_first();
            let end = self.pos + enc.mel_advance(&self.caches);
            if self.have(hp) < end {
                break;
            }
            // A first chunk shorter than the 9-frame overlap (right context 0)
            // leaves zero features before the stream, as in NeMo.
            let window: Vec<f32> = if first {
                self.buf[..end * hp.n_mels].to_vec()
            } else {
                let missing = PRE_ENCODE_CACHE.saturating_sub(self.pos);
                let mut w = vec![0.0f32; missing * hp.n_mels];
                let start = self.pos - (PRE_ENCODE_CACHE - missing);
                w.extend_from_slice(
                    &self.buf
                        [(start - self.buf_start) * hp.n_mels..(end - self.buf_start) * hp.n_mels],
                );
                w
            };
            let window = &window[..];
            let t0 = Instant::now();
            let projected = enc.step(model, be, &mut self.caches, window, self.prompt.index)?;
            let encode = t0.elapsed();
            self.pos = end;
            let t1 = Instant::now();
            let frames = enc.chunk_frames();
            let first_frame = self.decoder.frames();
            let emitted = self.decoder.decode(model, be, &projected, frames)?;
            let decode = t1.elapsed();
            let mut text = String::new();
            for e in &emitted {
                text.push_str(&self.text.push(&model.vocab, e.token));
            }
            out.push(ChunkOut {
                first_frame,
                frames,
                text,
                tokens: emitted.len(),
                encode,
                decode,
            });
            self.tokens.extend(emitted);
            let keep = self.pos.saturating_sub(PRE_ENCODE_CACHE);
            if keep > self.buf_start {
                self.buf.drain(..(keep - self.buf_start) * hp.n_mels);
                self.buf_start = keep;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mediagen::ffi::Api;
    use crate::speech::asr_encoder::graph_nodes;

    /// Transcribes a WAV on a real model when `LLMMAN_GGML_DIR`, `LLMMAN_ASR_GGUF` and
    /// `LLMMAN_ASR_WAV` are set. Optional: `LLMMAN_ASR_CPU=1` (hide the GPU),
    /// `LLMMAN_ASR_RIGHT`, `LLMMAN_ASR_LANG`, `LLMMAN_ASR_PACE_MS` (feed in pieces of
    /// that many ms), `LLMMAN_ASR_OUT` (write the text).
    #[test]
    fn transcribes_a_wav_on_a_real_model() {
        let var = |n: &str| std::env::var(n).ok();
        let (Some(dir), Some(gguf), Some(wav)) = (
            var("LLMMAN_GGML_DIR"),
            var("LLMMAN_ASR_GGUF"),
            var("LLMMAN_ASR_WAV"),
        ) else {
            return;
        };
        let api = Box::leak(Box::new(Api::load(std::path::Path::new(&dir)).unwrap()));
        let info = crate::gguf::read_info(std::path::Path::new(&gguf)).unwrap();
        let hp = AsrHParams::from_info(&info).unwrap();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
        let be = Backend::new(
            api,
            var("LLMMAN_ASR_CPU").is_none(),
            threads,
            graph_nodes(hp.n_layers),
        )
        .unwrap();
        let t0 = Instant::now();
        let model = super::super::asr::load(std::path::Path::new(&gguf), &be).unwrap();
        eprintln!("asr: loaded in {:.2?}", t0.elapsed());
        let right = var("LLMMAN_ASR_RIGHT").map_or(hp.default_right_ctx, |v| v.parse().unwrap());
        let prompt = model
            .prompts
            .resolve(&var("LLMMAN_ASR_LANG").unwrap_or_default())
            .unwrap();
        let t0 = Instant::now();
        let enc = Encoder::new(&model, &be, right).unwrap();
        eprintln!("asr: positional projections {:.2?}", t0.elapsed());
        let bytes = std::fs::read(wav).unwrap();
        let pcm = crate::speech::wav::parse(&bytes, bytes.len() + 1).unwrap();
        let piece =
            var("LLMMAN_ASR_PACE_MS").map_or(pcm.len(), |v| v.parse::<usize>().unwrap() * 16);
        let t0 = Instant::now();
        let mut stream = Stream::new(&model, &be, right, &prompt).unwrap();
        let (mut enc_t, mut dec_t, mut chunks) = (Duration::ZERO, Duration::ZERO, 0usize);
        for part in pcm.chunks(piece.max(1)) {
            stream.push(&model, part).unwrap();
            for c in stream.advance(&model, &be, &enc, false).unwrap() {
                enc_t += c.encode;
                dec_t += c.decode;
                chunks += 1;
            }
        }
        for c in stream.advance(&model, &be, &enc, true).unwrap() {
            enc_t += c.encode;
            dec_t += c.decode;
            chunks += 1;
        }
        let text = stream.text();
        eprintln!(
            "asr: {} samples, {chunks} chunks of {} ms, total {:.2?} (encoder {enc_t:.2?}, decoder {dec_t:.2?}), languages {:?}",
            pcm.len(),
            AsrHParams::chunk_ms(right),
            t0.elapsed(),
            stream.languages()
        );
        eprintln!("asr transcript: {text}");
        if let Some(out) = var("LLMMAN_ASR_OUT") {
            std::fs::write(out, &text).unwrap();
        }
        assert!(!text.is_empty());
    }
}
