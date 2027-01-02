//! The transcribe.cpp multilingual Whisper GGUF layout. Validate shapes before
//! handing tensor dimensions or block sizes to ggml.
use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};

use crate::gguf::{Info, Value};
use crate::mediagen::{ffi::ty, weights::Index};
use crate::speech::model::{kv_bool, kv_f32, kv_strings, kv_u64};

pub(super) const HEAD_DIM: usize = 64;
pub(super) const FRAMES: usize = 3000;
pub(super) const AUDIO_CTX: usize = FRAMES / 2;
pub(super) const TEXT_CTX: usize = 448;
pub(super) const FFT: usize = 400;
pub(super) const BINS: usize = FFT / 2 + 1;
pub(super) const HOP: usize = 160;

pub(in crate::speech) struct Config {
    pub dim: usize,
    pub mels: usize,
    pub enc: usize,
    pub dec: usize,
    pub tokens: Vec<String>,
    pub sot: usize,
    pub eot: usize,
    pub transcribe: usize,
    pub no_timestamps: usize,
    pub languages: Vec<(String, usize)>,
    pub suppress: Vec<usize>,
    pub begin_suppress: Vec<usize>,
}

fn array<'a>(info: &'a Info, key: &str) -> Result<&'a [Value]> {
    match info.metadata.get(key) {
        Some(Value::Array(v)) => Ok(v),
        _ => bail!("missing or invalid {key}"),
    }
}

impl Config {
    pub fn from_info(info: &Info) -> Result<Self> {
        ensure!(
            info.architecture() == Some("whisper"),
            "expected a Whisper GGUF"
        );
        let number = |key: &str| {
            usize::try_from(kv_u64(info, key)?).with_context(|| format!("invalid {key}"))
        };
        let dim = number("stt.whisper.encoder.d_model")?;
        let mels = number("stt.whisper.encoder.num_mel_bins")?;
        let enc = number("stt.whisper.encoder.n_layers")?;
        let dec = number("stt.whisper.decoder.n_layers")?;
        ensure!(
            (1..=32).contains(&enc)
                && (1..=32).contains(&dec)
                && (HEAD_DIM..=1280).contains(&dim)
                && dim.is_multiple_of(HEAD_DIM)
                && matches!(mels, 80 | 128),
            "unsupported Whisper dimensions"
        );
        for side in ["encoder", "decoder"] {
            let key = |field: &str| format!("stt.whisper.{side}.{field}");
            ensure!(
                number(&key("d_model"))? == dim
                    && number(&key("n_heads"))? == dim / HEAD_DIM
                    && number(&key("ffn_dim"))? == 4 * dim
                    && info.str(&key("activation")) == Some("gelu"),
                "unsupported Whisper {side} layout"
            );
        }
        for (key, expected) in [
            ("stt.whisper.encoder.max_source_positions", AUDIO_CTX),
            ("stt.whisper.decoder.max_target_positions", TEXT_CTX),
            ("stt.frontend.sample_rate", 16_000),
            ("stt.frontend.num_mels", mels),
            ("stt.frontend.n_fft", FFT),
            ("stt.frontend.win_length", FFT),
            ("stt.frontend.hop_length", HOP),
            ("stt.frontend.nb_max_frames", FRAMES),
            ("stt.frontend.n_samples", FRAMES * HOP),
        ] {
            ensure!(
                number(key)? == expected,
                "Whisper requires {key}={expected}"
            );
        }
        for (key, expected) in [
            ("stt.frontend.type", "mel"),
            ("stt.frontend.window", "hann_periodic"),
            ("stt.frontend.pad_mode", "reflect"),
            ("stt.frontend.normalize", "whisper_logmel"),
            ("tokenizer.ggml.model", "gpt2"),
        ] {
            ensure!(
                info.str(key) == Some(expected),
                "Whisper requires {key}={expected}"
            );
        }
        for (key, expected) in [
            ("stt.frontend.center", true),
            ("stt.whisper.decoder.tie_word_embeddings", true),
            ("stt.whisper.decoder.scale_embedding", false),
        ] {
            ensure!(
                kv_bool(info, key)? == expected,
                "Whisper requires {key}={expected}"
            );
        }
        for key in ["stt.frontend.dither", "stt.frontend.pre_emphasis"] {
            ensure!(kv_f32(info, key)? == 0., "unsupported nonzero {key}");
        }
        let vocab = number("stt.whisper.decoder.vocab_size")?;
        let tokens = kv_strings(info, "tokenizer.ggml.tokens")?;
        ensure!(
            vocab == tokens.len() && vocab <= 65536,
            "invalid Whisper vocabulary size"
        );
        let special = |key: &str, token: &str| -> Result<usize> {
            let id = number(key)?;
            ensure!(
                tokens.get(id).map(String::as_str) == Some(token),
                "invalid {key}"
            );
            Ok(id)
        };
        let eot = special("tokenizer.ggml.eos_token_id", "<|endoftext|>")?;
        let sot = special("stt.whisper.sot_token_id", "<|startoftranscript|>")?;
        let translate = special("stt.whisper.translate_token_id", "<|translate|>")?;
        let transcribe = special("stt.whisper.transcribe_token_id", "<|transcribe|>")?;
        let no_timestamps = special("stt.whisper.no_timestamps_token_id", "<|notimestamps|>")?;
        ensure!(
            eot > 0
                && sot == eot + 1
                && translate > sot + 1
                && translate < transcribe
                && transcribe < no_timestamps,
            "expected multilingual Whisper special tokens"
        );
        let languages = (sot + 1..translate)
            .map(|id| {
                let lang = tokens[id]
                    .strip_prefix("<|")
                    .and_then(|s| s.strip_suffix("|>"))
                    .context("malformed Whisper language token")?;
                Ok((lang.to_owned(), id))
            })
            .collect::<Result<Vec<_>>>()?;
        let ids = |key: &str| {
            array(info, key)?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .filter(|&n| n < vocab as u64)
                        .map(|n| n as usize)
                        .with_context(|| format!("invalid {key}"))
                })
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            dim,
            mels,
            enc,
            dec,
            tokens,
            sot,
            eot,
            transcribe,
            no_timestamps,
            languages,
            suppress: ids("stt.whisper.suppress_tokens")?,
            begin_suppress: ids("stt.whisper.begin_suppress_tokens")?,
        })
    }

    pub fn check(&self, idx: &Index) -> Result<()> {
        let mut tensors: HashMap<_, _> = idx.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        ensure!(
            tensors.len() == idx.tensors.len(),
            "duplicate Whisper tensors"
        );
        let d = self.dim as i64;
        let mut check = |name: &str, shape: &[i64], linear: bool| -> Result<()> {
            let t = tensors
                .remove(name)
                .with_context(|| format!("missing tensor {name}"))?;
            ensure!(
                t.ne == shape,
                "{name} has shape {:?}, expected {shape:?}",
                t.ne
            );
            let supported = match t.ty {
                ty::F32 => true,
                ty::F16 => linear || shape.len() == 3,
                ty::Q8_0 => linear && shape[0] % 32 == 0,
                ty::Q4_K | ty::Q5_K | ty::Q6_K => linear && shape[0] % 256 == 0,
                _ => false,
            };
            ensure!(
                supported,
                "unsupported Whisper tensor type {} for {name}",
                t.ty
            );
            Ok(())
        };
        check(
            "frontend.mel_filterbank",
            &[BINS as i64, self.mels as i64],
            false,
        )?;
        check("frontend.window", &[FFT as i64], false)?;
        check(
            "dec.token_embd.weight",
            &[d, self.tokens.len() as i64],
            true,
        )?;
        for (i, channels) in [self.mels as i64, d].into_iter().enumerate() {
            check(&format!("enc.conv.{i}.weight"), &[3, channels, d], false)?;
            check(&format!("enc.conv.{i}.bias"), &[d], false)?;
        }
        for (side, layers, ctx) in [("enc", self.enc, AUDIO_CTX), ("dec", self.dec, TEXT_CTX)] {
            check(&format!("{side}.pos_emb.weight"), &[d, ctx as i64], false)?;
            for part in ["weight", "bias"] {
                check(&format!("{side}.final_norm.{part}"), &[d], false)?;
            }
            let attn: &[(&str, &str)] = if side == "enc" {
                &[("attn", "norm_attn")]
            } else {
                &[("self_attn", "norm_self"), ("cross_attn", "norm_cross")]
            };
            for i in 0..layers {
                let p = format!("{side}.blocks.{i}");
                for &(name, norm) in attn {
                    for part in ["weight", "bias"] {
                        check(&format!("{p}.{norm}.{part}"), &[d], false)?;
                    }
                    for proj in ["q", "k", "v", "out"] {
                        check(&format!("{p}.{name}.{proj}.weight"), &[d, d], true)?;
                        if proj != "k" {
                            check(&format!("{p}.{name}.{proj}.bias"), &[d], false)?;
                        }
                    }
                }
                for part in ["weight", "bias"] {
                    check(&format!("{p}.norm_ffn.{part}"), &[d], false)?;
                }
                for (layer, input, output) in [("fc1", d, 4 * d), ("fc2", 4 * d, d)] {
                    check(&format!("{p}.ffn.{layer}.weight"), &[input, output], true)?;
                    check(&format!("{p}.ffn.{layer}.bias"), &[output], false)?;
                }
            }
        }
        ensure!(
            tensors.is_empty(),
            "unexpected Whisper tensors: {:?}",
            tensors.keys().next()
        );
        Ok(())
    }
}
