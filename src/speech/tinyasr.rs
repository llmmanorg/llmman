//! In-process transcription with Telegram's TinyASR packs, from the GGUF that
//! `hf::tzf` writes of them. Ported from dkaraush/tinyasr (Apache-2.0).
mod decoder;
mod encoder;
mod fbank;

use anyhow::{ensure, Context, Result};
use std::{
    collections::HashSet,
    ops::{Range, RangeInclusive},
    path::Path,
    sync::{atomic::AtomicBool, Arc},
};

use super::{
    batch::{self, Recognizer},
    model::{kv_string, kv_strings, kv_u64},
    server::{Clip, Error, SAMPLE_RATE},
};
use crate::gguf::Info;
use crate::mediagen::{
    backend::Backend,
    ffi::{self, Api},
    weights::{self, LoadOpts, Weights},
};

/// The packs are made for pieces of up to 20 seconds.
const CLIP: usize = 20 * SAMPLE_RATE;
/// Where longer audio is cut: shorter pieces hold fewer sentences, of which
/// the models drop some.
const CUT: Range<usize> = 5 * SAMPLE_RATE..15 * SAMPLE_RATE;
/// The silence looked for, 0.32 s.
const PAUSE: usize = 5120;
/// The fewest feature frames worth decoding.
const MIN_FRAMES: usize = 16;

struct Language {
    code: String,
    /// Letters no other language of the pack writes, unless it lists them.
    own: String,
}

/// One stack of encoder layers.
struct Stack {
    layers: usize,
    dim: i64,
    /// Encoder frames per frame of this stack.
    down: i64,
    heads: i64,
    /// Dimensions of one head's queries, values and position queries.
    query: i64,
    value: i64,
    pos: i64,
    kernel: i64,
}

pub(super) struct Config {
    languages: Vec<Language>,
    pieces: Vec<String>,
    /// Output tokens all languages use, and those of each one after them.
    shared: usize,
    size: usize,
    /// All languages use the first one's tokens as well.
    first_all: bool,
    stacks: Vec<Stack>,
    /// The output subsampling of a Zapformer; `None` is a Zipformer2.
    zap: Option<i64>,
    /// Width of the Zipformer2's position table.
    pos_dim: usize,
    /// Tokens the decoder's convolution sees, and the taps of a second one.
    context: usize,
    second_conv: usize,
    decoder: usize,
    joiner: usize,
    /// Units of the decoder's LSTM, zero without one.
    lstm: usize,
    /// The joiner also predicts how many frames a token takes.
    durations: bool,
}

fn int(info: &Info, key: &str, range: RangeInclusive<u64>) -> Result<i64> {
    let key = format!("tinyasr.{key}");
    let value = kv_u64(info, &key)?;
    ensure!(range.contains(&value), "{key}: {value} is out of range");
    Ok(value as i64)
}

impl Config {
    fn from_info(info: &Info, idx: &weights::Index) -> Result<Self> {
        let has = |key: &str| info.metadata.contains_key(&format!("tinyasr.{key}"));
        let or = |key, range, default| {
            if has(key) {
                int(info, key, range)
            } else {
                Ok(default)
            }
        };
        let zap = match has("arch") {
            true => {
                let arch = kv_string(info, "tinyasr.arch")?;
                ensure!(arch == "zapformer", "unknown TinyASR encoder {arch:?}");
                Some(or("output_downsampling_factor", 1..=16, 2)?)
            }
            false => None,
        };
        let stacks = (0..int(info, "n_stacks", 1..=16)?).map(|i| {
            let get = |key: &str, range| int(info, &format!("{key}.{i}"), range);
            Ok(Stack {
                layers: get("num_encoder_layers", 1..=64)? as usize,
                dim: get("encoder_dim", 4..=4096)?,
                down: get("downsampling_factor", 1..=64)?,
                heads: get("num_heads", 1..=64)?,
                query: get("query_head_dim", 1..=1024)?,
                value: get("value_head_dim", 1..=1024)?,
                pos: get("pos_head_dim", 1..=1024)?,
                kernel: get("cnn_module_kernel", 0..=255)?,
            })
        });
        let stacks = stacks.collect::<Result<Vec<_>>>()?;
        let languages = (0..int(info, "n_langs", 1..=256)?).map(|k| {
            let own = format!("tinyasr.lang.{k}.own");
            Ok(Language {
                code: kv_string(info, &format!("tinyasr.lang.{k}"))?,
                own: info.str(&own).unwrap_or_default().to_owned(),
            })
        });
        let size = |name: &str| match idx.tensors.iter().any(|t| t.name == name) {
            true => Ok(idx.dim(name, 1)? as usize),
            false => Ok::<_, anyhow::Error>(0),
        };
        let cfg = Config {
            languages: languages.collect::<Result<_>>()?,
            pieces: kv_strings(info, "tokenizer.ggml.tokens")?,
            shared: int(info, "shared", 0..=65536)? as usize,
            size: int(info, "lang_size", 0..=65536)? as usize,
            first_all: or("first_block_all", 0..=u64::MAX, 1)? != 0,
            stacks,
            zap,
            pos_dim: or("pos_dim", 2..=1024, 2)? as usize,
            context: int(info, "context", 1..=16)? as usize,
            second_conv: or("dec_conv2_k", 0..=16, 0)? as usize,
            decoder: idx.dim("decoder.embedding.weight", 0)? as usize,
            joiner: size("joiner.encoder_proj.weight")?,
            lstm: size("decoder.lstm.weight_hh_l0")? / 4,
            durations: size("joiner.duration_linear.weight")? > 1,
        };
        let outputs = cfg.shared + cfg.languages.len() * cfg.size;
        let sizes = [
            cfg.pieces.len(),
            size("decoder.embedding.weight")?,
            size("joiner.output_linear.weight")?,
        ];
        ensure!(
            cfg.shared + cfg.size > 0 && sizes.iter().all(|&n| n >= outputs),
            "the pack has {sizes:?} tokens, its languages {outputs}"
        );
        ensure!(
            cfg.second_conv <= cfg.context && cfg.decoder.is_multiple_of(4),
            "invalid TinyASR decoder"
        );
        let most = cfg.stacks.iter().map(|s| s.down).max().unwrap_or(1);
        let valid = |s: &Stack| match zap {
            Some(out) => most % out == 0 && most % s.down == 0,
            None => s.kernel % 2 == 1 && cfg.pos_dim.is_multiple_of(2),
        };
        ensure!(cfg.stacks.iter().all(valid), "invalid TinyASR encoder");
        Ok(cfg)
    }

    /// Codes match as in the pack, whatever their case and with `_` for `-`;
    /// one without a region or script takes the first that has one.
    fn language(&self, language: Option<&str>) -> Result<usize, Error> {
        let normal = |code: &str| code.to_ascii_lowercase().replace('_', "-");
        let code = language.unwrap_or_default().trim();
        let codes = || {
            let codes: Vec<_> = self.languages.iter().map(|l| l.code.as_str()).collect();
            codes.join(", ")
        };
        let wanted = normal(code);
        if wanted.is_empty() || wanted == "auto" {
            return match self.languages.len() {
                1 => Ok(0),
                _ => Err(Error::Invalid(format!(
                    "this model cannot detect the language, set \"language\" to one of: {}",
                    codes()
                ))),
            };
        }
        let find = |same: &dyn Fn(&str) -> bool| {
            let mut all = self.languages.iter();
            all.position(|l| same(&normal(&l.code)))
        };
        find(&|c| c == wanted)
            .or_else(|| find(&|c| c.split('-').next() == Some(&wanted)))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "unsupported language {code:?}, this model has: {}",
                    codes()
                ))
            })
    }

    fn text(&self, tokens: &[usize]) -> String {
        let text: String = tokens.iter().map(|&t| self.pieces[t].as_str()).collect();
        text.replace('▁', " ").trim().to_owned()
    }
}

pub struct Worker {
    cfg: Arc<Config>,
    weights: Weights,
    /// The matrices of the encoder the CPU has faster kernels for.
    packed: Option<Weights>,
    fbank: fbank::Fbank,
    be: Backend,
    /// One thread for the many small graphs of the decoder.
    small: Backend,
}

impl Worker {
    pub fn load(path: &Path, api: &'static Api, threads: i32) -> Result<Self> {
        // SAFETY: a callback without data. The CPU logs each tensor it packs.
        unsafe { (api.llama_log_set)(Some(super::salm::log_warnings), std::ptr::null_mut()) };
        let idx = weights::read_index(path)?;
        let cfg = Config::from_info(&crate::gguf::read_info_full(path)?, &idx)?;
        let layers = cfg.stacks.iter().map(|s| s.layers).sum();
        let be = Backend::new(api, false, threads, encoder::graph_nodes(layers))?;
        let small = Backend::new(api, false, 1, decoder::GRAPH_NODES)?;
        let matrices = idx.tensors.iter().filter(|t| t.name.starts_with("encoder"));
        let packs = matrices.filter_map(|t| {
            let quantized = matches!(t.ty, ffi::ty::Q4_0 | ffi::ty::Q8_0);
            let buft = quantized.then(|| be.packed_buft(t.ty, &t.ne))??;
            Some((t.name.clone(), buft))
        });
        let mut packs: Vec<(String, _)> = packs.collect();
        let buft = packs.first().map(|(_, buft)| *buft);
        packs.retain(|(_, b)| Some(*b) == buft);
        let load = |buft, packed: bool| {
            let names: HashSet<_> = packs.iter().map(|(name, _)| name.clone()).collect();
            let keep = move |name: &str| (names.contains(name) == packed).then(|| name.to_owned());
            let opts = LoadOpts {
                rename: Some(Box::new(keep)),
                ..LoadOpts::default()
            };
            Weights::load_files_indexed(api, &[path], std::slice::from_ref(&idx), buft, &opts)
        };
        let weights = load(be.weight_buft(), false)?;
        let packed = buft.map(|buft| load(buft, true)).transpose()?;
        let worker = Self {
            cfg: Arc::new(cfg),
            weights,
            packed,
            fbank: fbank::Fbank::new(),
            be,
            small,
        };
        // Meets every tensor, so a broken file fails here.
        worker
            .decode(&[0; SAMPLE_RATE], 0)
            .context("the TinyASR model is not valid")?;
        Ok(worker)
    }

    fn decode(&self, pcm: &[i16], language: usize) -> Result<String> {
        let mel = self.fbank.features(pcm);
        if mel.len() < MIN_FRAMES * fbank::BINS {
            return Ok(String::new());
        }
        let encoded = self.encode(&mel, language)?;
        Ok(self.cfg.text(&self.search(&encoded, language)?))
    }
}

impl Recognizer for Worker {
    const FAMILY: &'static str = "tinyasr";
    type Config = Config;

    fn config(&self) -> Arc<Config> {
        self.cfg.clone()
    }

    fn language(cfg: &Config, language: Option<&str>) -> Result<Option<usize>, Error> {
        cfg.language(language).map(Some)
    }

    fn transcribe(
        &mut self,
        samples: &[i16],
        language: Option<usize>,
        gone: Arc<AtomicBool>,
    ) -> Result<(Vec<Clip>, String), Error> {
        self.be.set_abort_flag(gone.clone());
        self.small.set_abort_flag(gone);
        let language = language.unwrap_or(0);
        let clips = batch::clips(samples, clip_len, |pcm| {
            let text = batch::decode_clip(&self.be, pcm, || self.decode(pcm, language).map(Some));
            Ok(text?.unwrap_or_default())
        })?;
        Ok((clips, self.cfg.languages[language].code.clone()))
    }
}

/// The length of the first piece: up to the middle of the quietest [`PAUSE`].
fn clip_len(samples: &[i16]) -> usize {
    if samples.len() <= CLIP {
        return samples.len();
    }
    const STEP: usize = 320;
    let steps = samples[..CUT.end + PAUSE / 2].chunks(STEP);
    let energy = steps.map(|f| f.iter().map(|&s| i64::from(s).pow(2)).sum::<i64>());
    let energy: Vec<i64> = energy.collect();
    let first = (CUT.start - PAUSE / 2) / STEP;
    let pauses = energy[first..]
        .windows(PAUSE / STEP)
        .map(|w| w.iter().sum::<i64>());
    let quietest = pauses.enumerate().min_by_key(|&(_, e)| e);
    quietest.map_or(CUT.end, |(i, _)| CUT.start + i * STEP)
}

pub fn router(worker: Worker, model_name: String, model_path: String) -> axum::Router {
    batch::router(worker, model_name, model_path)
}

#[cfg(test)]
mod tests;
