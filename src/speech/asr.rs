//! Loader for NVIDIA's cache-aware streaming FastConformer-RNNT models (Nemotron
//! Speech Streaming 0.6B, English; Nemotron 3.5 ASR Streaming 0.6B, multilingual
//! with language-ID prompts): `general.architecture` is `asr`, `asr.head_type` is
//! `rnnt`. Reads the GGUF header, checks the tensor contract and uploads the
//! weights; [`super::asr_encoder`] and [`super::rnnt`] build the graphs.
//! Layout follows `conversion/asr.py` of NeMo-Speech.cpp (Apache-2.0, NVIDIA).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use super::mel::{FeatureExtractor, MelConfig, Normalize, Window};
use super::model::{kv_bool, kv_string, kv_strings, kv_u64};
use crate::gguf::{Info, Value};
use crate::mediagen::backend::Backend;
use crate::mediagen::ffi::ty;
use crate::mediagen::weights::{self, Index, LoadOpts, Weights};

/// `general.architecture` of these files.
pub const ARCH: &str = "asr";

/// Right contexts trained, in 80 ms encoder frames (a chunk is `1 + R` frames);
/// the model cards list `{0, 1, 6, 13}` (English) and `{0, 1, 3, 6, 13}` (multilingual).
const TRAINED_RIGHT_CONTEXTS: [usize; 4] = [0, 1, 6, 13];

/// Sanity limits on header values.
const MAX_LAYERS: usize = 256;
const MAX_DIM: usize = 16_384;

/// Mel frames per encoder frame: the subsampler is 8x.
pub const SUBSAMPLING: usize = 8;
/// Mel frames of the previous chunk a later chunk repeats, for the causal subsampler's receptive field.
pub const PRE_ENCODE_CACHE: usize = SUBSAMPLING + 1;
/// Extra encoder frames a later chunk produces from that overlap; dropped.
pub const DROP_EXTRA: usize = 2;

/// See [`Info::is_streaming_asr`].
pub fn is_streaming_asr(info: &Info) -> bool {
    info.is_streaming_asr()
}

/// The header, validated at load.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrHParams {
    pub name: String,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub conv_kernel: usize,
    pub sub_channels: usize,
    pub n_mels: usize,
    /// Cached attention frames (`train_left_ctx`).
    pub left_ctx: usize,
    /// `train_right_ctx`.
    pub default_right_ctx: usize,
    pub sample_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop: usize,
    pub preemph: f64,
    /// Joint outputs, blank (the last id) included.
    pub vocab_size: usize,
    pub blank_id: usize,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_dim: usize,
    pub max_symbols: usize,
    /// Language one-hot width; 0 without prompts.
    pub num_prompts: usize,
}

impl AsrHParams {
    pub fn from_info(info: &Info) -> Result<AsrHParams> {
        if !is_streaming_asr(info) {
            bail!(
                "not a cache-aware RNNT ASR model: general.architecture {:?}, asr.head_type {:?} \
                 (llmman runs the `asr` GGUF of NeMo-Speech.cpp's convert_model.py with an RNNT \
                 head and cache_supported)",
                info.architecture(),
                info.str("asr.head_type")
            );
        }
        let u = |key: &str| -> Result<usize> {
            let v = kv_u64(info, key)?;
            usize::try_from(v).map_err(|_| anyhow!("{key}: {v} is out of range"))
        };
        let s = |key: &str| kv_string(info, key);
        let f = |key: &str| -> Result<f64> {
            match info.metadata.get(key) {
                Some(Value::F32(v)) => Ok(f64::from(*v)),
                Some(Value::F64(v)) => Ok(*v),
                _ => bail!("{key}: missing or not a float"),
            }
        };
        for (key, want) in [
            ("asr.encoder.conv_norm", "layer_norm"),
            ("asr.encoder.conv_context", "causal"),
            ("asr.encoder.att_context_style", "chunked_limited"),
            ("asr.preprocessor.normalize", "NA"),
        ] {
            let got = s(key)?;
            if got != want {
                bail!("{key}: {got:?}, this runtime computes {want:?}");
            }
        }
        if kv_bool(info, "asr.encoder.xscaling")? {
            bail!("asr.encoder.xscaling: true is not supported");
        }
        // Missing key: the converter default (centered symmetric Hann).
        for (key, want) in [
            ("asr.preprocessor.stft_center_window", true),
            ("asr.preprocessor.hann_periodic", false),
        ] {
            if let Some(got) = info.metadata.get(key).and_then(Value::as_bool) {
                if got != want {
                    bail!("{key}: {got}, this runtime computes {want}");
                }
            }
        }
        if u("asr.encoder.subsampling_factor")? != SUBSAMPLING {
            bail!("asr.encoder.subsampling_factor: only 8 is computed");
        }
        let sample_rate = u("asr.preprocessor.sample_rate")?;
        let samples = |secs: f64| (secs * sample_rate as f64).round() as usize;
        let hp = AsrHParams {
            name: s("general.name").unwrap_or_default(),
            d_model: u("asr.encoder.d_model")?,
            n_layers: u("asr.encoder.n_layers")?,
            n_heads: u("asr.encoder.n_heads")?,
            d_ff: u("asr.encoder.d_ff")?,
            conv_kernel: u("asr.encoder.conv_kernel_size")?,
            sub_channels: u("asr.encoder.subsampling_conv_channels")?,
            n_mels: u("asr.encoder.feat_in")?,
            left_ctx: u("asr.encoder.train_left_ctx")?,
            default_right_ctx: u("asr.encoder.train_right_ctx")?,
            sample_rate,
            n_fft: u("asr.preprocessor.n_fft")?,
            win_length: samples(f("asr.preprocessor.window_size")?),
            hop: samples(f("asr.preprocessor.window_stride")?),
            preemph: f("asr.preprocessor.preemph")?,
            vocab_size: u("asr.rnnt.vocab_size")?,
            blank_id: u("asr.rnnt.blank_id")?,
            pred_hidden: u("asr.rnnt.pred_hidden")?,
            pred_layers: u("asr.rnnt.pred_num_layers")?,
            joint_dim: u("asr.rnnt.joint_dim")?,
            max_symbols: u("asr.rnnt.max_symbols_per_step")?,
            num_prompts: u("asr.rnnt.num_prompts")?,
        };
        hp.check()?;
        Ok(hp)
    }

    fn check(&self) -> Result<()> {
        for (key, n, min, max) in [
            ("asr.encoder.n_layers", self.n_layers, 1, MAX_LAYERS),
            ("asr.encoder.d_model", self.d_model, 1, MAX_DIM),
            ("asr.encoder.n_heads", self.n_heads, 1, MAX_DIM),
            ("asr.encoder.d_ff", self.d_ff, 1, MAX_DIM),
            ("asr.encoder.conv_kernel_size", self.conv_kernel, 1, 255),
            (
                "asr.encoder.subsampling_conv_channels",
                self.sub_channels,
                1,
                MAX_DIM,
            ),
            ("asr.encoder.feat_in", self.n_mels, 1, 1024),
            ("asr.encoder.train_left_ctx", self.left_ctx, 1, 4096),
            ("asr.rnnt.pred_hidden", self.pred_hidden, 1, MAX_DIM),
            ("asr.rnnt.pred_num_layers", self.pred_layers, 1, 16),
            ("asr.rnnt.joint_dim", self.joint_dim, 1, MAX_DIM),
            ("asr.rnnt.vocab_size", self.vocab_size, 2, 1 << 20),
            ("asr.rnnt.max_symbols_per_step", self.max_symbols, 1, 1000),
            ("asr.rnnt.num_prompts", self.num_prompts, 0, 4096),
        ] {
            if n < min || n > max {
                bail!("{key}: {n} is outside {min}..={max}");
            }
        }
        if !self.d_model.is_multiple_of(self.n_heads) || !self.d_model.is_multiple_of(2) {
            bail!(
                "asr.encoder: d_model {} must be even and a multiple of {} heads",
                self.d_model,
                self.n_heads
            );
        }
        if self.conv_kernel.is_multiple_of(2) {
            bail!(
                "asr.encoder.conv_kernel_size: {} (the depthwise conv needs an odd kernel)",
                self.conv_kernel
            );
        }
        if self.sample_rate != 16_000 {
            bail!(
                "asr.preprocessor.sample_rate: {}, the worker accepts 16 kHz WAV only",
                self.sample_rate
            );
        }
        if self.hop == 0
            || self.win_length == 0
            || self.win_length > self.n_fft
            || !self.n_fft.is_power_of_two()
            || self.n_fft > 4096
        {
            bail!(
                "asr.preprocessor: window {} hop {} n_fft {} is not a usable front end",
                self.win_length,
                self.hop,
                self.n_fft
            );
        }
        if self.blank_id.checked_add(1) != Some(self.vocab_size) {
            bail!(
                "asr.rnnt.blank_id {} is not the last of {} outputs",
                self.blank_id,
                self.vocab_size
            );
        }
        if !self.preemph.is_finite() || !(0.0..1.0).contains(&self.preemph) {
            bail!(
                "asr.preprocessor.preemph: {} is outside [0, 1)",
                self.preemph
            );
        }
        if self.default_right_ctx > 64 {
            bail!(
                "asr.encoder.train_right_ctx: {} is out of range",
                self.default_right_ctx
            );
        }
        // The cache must hold whole chunks.
        for r in self.right_contexts() {
            if !self.left_ctx.is_multiple_of(r + 1) {
                bail!(
                    "asr.encoder.train_left_ctx {} is not a multiple of the {}-frame chunk of right context {r}",
                    self.left_ctx,
                    r + 1
                );
            }
        }
        Ok(())
    }

    /// Right contexts a request may ask for, ascending.
    pub fn right_contexts(&self) -> Vec<usize> {
        let mut all: Vec<usize> = TRAINED_RIGHT_CONTEXTS.to_vec();
        if !all.contains(&self.default_right_ctx) {
            all.push(self.default_right_ctx);
        }
        all.sort_unstable();
        all
    }

    /// Chunk length in ms for right context `r`.
    pub fn chunk_ms(r: usize) -> usize {
        (r + 1) * 80
    }

    /// The right context for a chunk of `ms`, if supported.
    pub fn right_ctx_for_ms(&self, ms: usize) -> Result<usize> {
        self.right_contexts()
            .into_iter()
            .find(|&r| Self::chunk_ms(r) == ms)
            .ok_or_else(|| {
                anyhow!(
                    "chunk_ms {ms} is not supported, the model was trained for {}",
                    self.right_contexts()
                        .iter()
                        .map(|&r| Self::chunk_ms(r).to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }

    /// Mel frames per chunk for right context `r`.
    pub fn chunk_mel_frames(r: usize, first: bool) -> usize {
        if first {
            1 + SUBSAMPLING * r
        } else {
            PRE_ENCODE_CACHE + SUBSAMPLING * (1 + r)
        }
    }

    /// Raw log-mel (no normalization) over a symmetric Hann window; the trailing
    /// column is left out as NeMo's `get_seq_len` does.
    pub fn mel_config(&self) -> MelConfig {
        MelConfig {
            n_mels: self.n_mels,
            sample_rate: self.sample_rate as u32,
            n_fft: self.n_fft,
            win_length: self.win_length,
            hop: self.hop,
            preemph: self.preemph,
            normalize: Normalize::None,
            window: Window::Symmetric,
            trailing_frame: false,
            ..MelConfig::default()
        }
    }
}

/// The SentencePiece pieces by id; the blank is the id after the last.
#[derive(Debug, Clone)]
pub struct Vocab {
    pieces: Vec<String>,
}

/// `<xx-XX>` tags the multilingual model emits when it detects the language.
fn language_tag(piece: &str) -> Option<&str> {
    let inner = piece.strip_prefix('<')?.strip_suffix('>')?;
    let (lang, region) = match inner.split_once('-') {
        Some((l, r)) => (l, Some(r)),
        None => (inner, None),
    };
    let ok_lang = (2..=3).contains(&lang.len()) && lang.bytes().all(|b| b.is_ascii_lowercase());
    let ok_region = region
        .is_none_or(|r| (2..=4).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_alphanumeric()));
    (ok_lang && ok_region).then_some(inner)
}

impl Vocab {
    pub fn from_info(info: &Info, hp: &AsrHParams) -> Result<Vocab> {
        let pieces = kv_strings(info, "asr.tokenizer.vocab")?;
        if pieces.len() + 1 != hp.vocab_size {
            bail!(
                "asr.tokenizer.vocab has {} pieces, asr.rnnt.vocab_size {} counts the blank too",
                pieces.len(),
                hp.vocab_size
            );
        }
        Ok(Vocab { pieces })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    /// The text of `ids` and the language tags among them, in order.
    pub fn detokenize(&self, ids: &[usize]) -> (String, Vec<String>) {
        let mut text = TextBuilder::default();
        for &id in ids {
            text.push(self, id);
        }
        (text.finish(), text.tags)
    }
}

/// Detokenizes as SentencePiece does: `▁` is a space except before a
/// sentence-final mark; `<unk>`, unknown ids and language tags add no text.
#[derive(Debug, Default, Clone)]
pub struct TextBuilder {
    text: String,
    pub tags: Vec<String>,
}

const WORD_MARK: char = '\u{2581}';

impl TextBuilder {
    /// Adds `id`; returns the text it added (with its leading space, except the first word).
    pub fn push(&mut self, vocab: &Vocab, id: usize) -> String {
        let Some(piece) = vocab.piece(id) else {
            return String::new();
        };
        if piece == "<unk>" {
            return String::new();
        }
        if let Some(tag) = language_tag(piece) {
            if !self.tags.iter().any(|t| t == tag) {
                self.tags.push(tag.to_owned());
            }
            return String::new();
        }
        let body = piece.strip_prefix(WORD_MARK);
        let terminator = body.is_some_and(|b| matches!(b, "." | "?" | "!" | "\u{964}" | "\u{965}"));
        let mut add = String::new();
        match body {
            Some(b) => {
                if !terminator && !self.text.is_empty() {
                    add.push(' ');
                }
                add.push_str(&b.replace(WORD_MARK, " "));
            }
            None => add.push_str(&piece.replace(WORD_MARK, " ")),
        }
        // The multilingual model writes a lone `▁` after a sentence end.
        if self.text.is_empty() || self.text.ends_with(' ') {
            add = add.trim_start().to_owned();
        }
        self.text.push_str(&add);
        add
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn finish(&self) -> String {
        self.text.trim().to_owned()
    }
}

/// The word text of `piece` and whether it continues the previous word. Empty
/// text is a non-word (`<unk>`, tag, lone marker); only a lone marker breaks the word.
pub fn word_piece(piece: &str) -> (String, bool) {
    if piece == "<unk>" || language_tag(piece).is_some() {
        return (String::new(), true);
    }
    match piece.strip_prefix(WORD_MARK) {
        Some(body) => {
            let terminator = matches!(body, "." | "?" | "!" | "\u{964}" | "\u{965}");
            (body.replace(WORD_MARK, " "), terminator)
        }
        None => (piece.replace(WORD_MARK, " "), true),
    }
}

/// `asr.rnnt.prompt_dictionary` entries such as `"en-US:0"`, `"auto:101"`.
#[derive(Debug, Clone, Default)]
pub struct Prompts {
    map: BTreeMap<String, usize>,
    pub width: usize,
}

/// A resolved request `language`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    /// `None` for a model without prompts.
    pub index: Option<usize>,
    /// Dictionary key matched.
    pub key: String,
    /// The slot is the model's own language detection.
    pub auto: bool,
}

impl Prompts {
    pub fn from_info(info: &Info, hp: &AsrHParams) -> Result<Prompts> {
        if hp.num_prompts == 0 {
            return Ok(Prompts::default());
        }
        let mut map = BTreeMap::new();
        for entry in kv_strings(info, "asr.rnnt.prompt_dictionary")? {
            let bad = || anyhow!("asr.rnnt.prompt_dictionary: {entry:?} is not lang:index");
            let (lang, idx) = entry.rsplit_once(':').ok_or_else(bad)?;
            let idx: usize = idx.parse().map_err(|_| bad())?;
            if idx >= hp.num_prompts {
                bail!(
                    "asr.rnnt.prompt_dictionary: {entry:?} is past the {} prompts",
                    hp.num_prompts
                );
            }
            map.insert(lang.to_owned(), idx);
        }
        if !map.contains_key("auto") {
            bail!("asr.rnnt.prompt_dictionary has no auto entry");
        }
        Ok(Prompts {
            map,
            width: hp.num_prompts,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.width == 0
    }

    /// Language keys the model takes, sorted.
    pub fn languages(&self) -> Vec<&str> {
        self.map.keys().map(String::as_str).collect()
    }

    /// Empty or `auto` is the model's own detection; a locale or bare code is
    /// matched case-insensitively (a bare code takes the lowest-slot locale).
    /// A model without prompts takes English only.
    pub fn resolve(&self, language: &str) -> Result<Prompt> {
        let want = language.trim();
        if self.is_empty() {
            return match want.to_ascii_lowercase().as_str() {
                "" | "auto" | "en" | "en-us" | "en-gb" => Ok(Prompt {
                    index: None,
                    key: "en".to_owned(),
                    auto: false,
                }),
                _ => bail!(
                    "this model transcribes English only, language {want:?} is not supported \
                     (nemotron-3.5-asr-streaming-0.6b is the multilingual model)"
                ),
            };
        }
        let want = if want.is_empty() { "auto" } else { want };
        let lower = want.to_ascii_lowercase();
        let found = self
            .map
            .iter()
            .find(|(k, _)| k.to_ascii_lowercase() == lower)
            .or_else(|| {
                let prefix = format!("{lower}-");
                self.map
                    .iter()
                    .filter(|(k, _)| k.to_ascii_lowercase().starts_with(&prefix))
                    // lowest slot; of two names for it, not a region that repeats the language (`ja-JA`)
                    .min_by_key(|(k, &i)| {
                        (i, k.to_ascii_lowercase().ends_with(&format!("-{lower}")))
                    })
            });
        match found {
            Some((key, &index)) => Ok(Prompt {
                index: Some(index),
                key: key.clone(),
                auto: key == "auto",
            }),
            None => bail!(
                "language {want:?} is not one of the model's {} languages: {}",
                self.map.len(),
                self.languages().join(", ")
            ),
        }
    }
}

/// A loaded model: header, vocabulary, prompts, weights and mel front end.
pub struct AsrModel {
    pub hp: AsrHParams,
    pub vocab: Vocab,
    pub prompts: Prompts,
    pub weights: Weights,
    pub mel: FeatureExtractor,
}

/// Mel bins left after the three causal stride-2 stages (`len / 2 + 1`).
pub fn subsampled_freq(n_mels: usize) -> usize {
    causal_len(n_mels)
}

/// Each causal stride-2 stage pads (2, 1): `len / 2 + 1`.
pub fn causal_len(len: usize) -> usize {
    (0..3).fold(len, |len, _| len / 2 + 1)
}

/// Per-layer tensors with shapes (ggml order).
fn layer_contract(hp: &AsrHParams, i: usize) -> Vec<(String, Vec<i64>)> {
    let d = hp.d_model as i64;
    let ff = hp.d_ff as i64;
    let dk = (hp.d_model / hp.n_heads) as i64;
    let h = hp.n_heads as i64;
    let k = hp.conv_kernel as i64;
    let p = format!("encoder.layers.{i}");
    let mut v = Vec::new();
    for norm in [
        "norm_feed_forward1",
        "norm_conv",
        "conv.batch_norm",
        "norm_self_att",
        "norm_feed_forward2",
        "norm_out",
    ] {
        v.push((format!("{p}.{norm}.weight"), vec![d]));
        v.push((format!("{p}.{norm}.bias"), vec![d]));
    }
    for block in ["feed_forward1", "feed_forward2"] {
        v.push((format!("{p}.{block}.linear1.weight"), vec![d, ff]));
        v.push((format!("{p}.{block}.linear2.weight"), vec![ff, d]));
    }
    v.push((format!("{p}.conv.pointwise_conv1.weight"), vec![d, 2 * d]));
    v.push((format!("{p}.conv.pointwise_conv2.weight"), vec![d, d]));
    v.push((format!("{p}.conv.depthwise_conv.weight"), vec![k, 1, d]));
    v.push((format!("{p}.self_attn.pos_bias_u"), vec![dk, h]));
    v.push((format!("{p}.self_attn.pos_bias_v"), vec![dk, h]));
    for w in [
        "linear_q",
        "linear_k",
        "linear_v",
        "linear_out",
        "linear_pos",
    ] {
        v.push((format!("{p}.self_attn.{w}.weight"), vec![d, d]));
    }
    v
}

/// Every tensor the graphs read, with its shape (ggml order). Encoder linears
/// have no bias in these files (`use_bias` false).
pub fn contract(hp: &AsrHParams) -> Vec<(String, Vec<i64>)> {
    let d = hp.d_model as i64;
    let c = hp.sub_channels as i64;
    let freq = subsampled_freq(hp.n_mels) as i64;
    let ph = hp.pred_hidden as i64;
    let j = hp.joint_dim as i64;
    let v = hp.vocab_size as i64;
    let mut t: Vec<(String, Vec<i64>)> = vec![
        (
            "preprocessor.fb".into(),
            vec![(hp.n_fft / 2 + 1) as i64, hp.n_mels as i64],
        ),
        ("encoder.pre_encode.out.weight".into(), vec![c * freq, d]),
        ("encoder.pre_encode.out.bias".into(), vec![d]),
        ("encoder.pre_encode.conv.0.weight".into(), vec![3, 3, 1, c]),
        ("encoder.pre_encode.conv.0.bias".into(), vec![c]),
        ("encoder.pre_encode.conv.2.weight".into(), vec![3, 3, 1, c]),
        ("encoder.pre_encode.conv.2.bias".into(), vec![c]),
        ("encoder.pre_encode.conv.3.weight".into(), vec![1, 1, c, c]),
        ("encoder.pre_encode.conv.3.bias".into(), vec![c]),
        ("encoder.pre_encode.conv.5.weight".into(), vec![3, 3, 1, c]),
        ("encoder.pre_encode.conv.5.bias".into(), vec![c]),
        ("encoder.pre_encode.conv.6.weight".into(), vec![1, 1, c, c]),
        ("encoder.pre_encode.conv.6.bias".into(), vec![c]),
        ("decoder.prediction.embed.weight".into(), vec![ph, v]),
        ("joint.pred.weight".into(), vec![ph, j]),
        ("joint.pred.bias".into(), vec![j]),
        ("joint.enc.weight".into(), vec![d, j]),
        ("joint.enc.bias".into(), vec![j]),
        ("joint.joint_net.2.weight".into(), vec![j, v]),
        ("joint.joint_net.2.bias".into(), vec![v]),
    ];
    for l in 0..hp.pred_layers {
        for kind in ["ih", "hh"] {
            t.push((
                format!("decoder.prediction.dec_rnn.lstm.{kind}_l{l}.weight"),
                vec![ph, 4 * ph],
            ));
            t.push((
                format!("decoder.prediction.dec_rnn.lstm.{kind}_l{l}.bias"),
                vec![4 * ph],
            ));
        }
    }
    if hp.num_prompts > 0 {
        let p = hp.num_prompts as i64;
        t.push(("prompt_kernel.0.weight".into(), vec![d + p, 2 * d]));
        t.push(("prompt_kernel.0.bias".into(), vec![2 * d]));
        t.push(("prompt_kernel.2.weight".into(), vec![2 * d, d]));
        t.push(("prompt_kernel.2.bias".into(), vec![d]));
    }
    for i in 0..hp.n_layers {
        t.extend(layer_contract(hp, i));
    }
    t
}

/// Vectors (norm scale, bias, `pos_bias_*`) are F32.
fn is_vector(name: &str) -> bool {
    name.ends_with(".bias")
        || name.ends_with(".pos_bias_u")
        || name.ends_with(".pos_bias_v")
        || name == "preprocessor.fb"
        || (name.ends_with(".weight")
            && (name.contains(".norm_") || name.contains("conv.batch_norm")))
}

fn is_conv(name: &str) -> bool {
    name.contains("pre_encode.conv.") || name.ends_with("depthwise_conv.weight")
}

/// Checks `idx` against [`contract`]: shapes, vectors F32, kernels F32/F16,
/// weights a type the CPU `mul_mat` takes, rows a whole number of blocks.
pub fn check_index(idx: &Index, hp: &AsrHParams, blck_size: &dyn Fn(u32) -> i64) -> Result<()> {
    let mut problems = Vec::new();
    let by_name: HashMap<&str, &weights::TensorDesc> =
        idx.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    for (name, shape) in contract(hp) {
        let Some(t) = by_name.get(name.as_str()) else {
            problems.push(format!("missing tensor {name}"));
            continue;
        };
        if t.ne != shape {
            problems.push(format!("{name}: shape {:?}, expected {shape:?}", t.ne));
            continue;
        }
        let allowed: &[u32] = if is_vector(&name) {
            &[ty::F32]
        } else if is_conv(&name) {
            &[ty::F32, ty::F16]
        } else {
            &[
                ty::F32,
                ty::F16,
                ty::BF16,
                ty::Q4_0,
                ty::Q4_1,
                ty::Q5_0,
                ty::Q5_1,
                ty::Q8_0,
                ty::Q2_K,
                ty::Q3_K,
                ty::Q4_K,
                ty::Q5_K,
                ty::Q6_K,
            ]
        };
        if !allowed.contains(&t.ty) {
            problems.push(format!("{name}: storage type {} is not allowed here", t.ty));
            continue;
        }
        let width = t.ne.first().copied().unwrap_or(1);
        let blck = if t.ty < ty::COUNT { blck_size(t.ty) } else { 0 };
        if blck <= 0 || width % blck != 0 {
            problems.push(format!(
                "{name}: row of {width} is not a whole number of type-{} blocks",
                t.ty
            ));
        }
    }
    if problems.is_empty() {
        return Ok(());
    }
    bail!(
        "asr tensor contract: {} problems\n  {}",
        problems.len(),
        problems.join("\n  ")
    )
}

/// Reads, checks and uploads the GGUF at `path`.
pub fn load(path: &Path, be: &Backend) -> Result<AsrModel> {
    // The vocabulary exceeds the 1024 elements `read_info` keeps.
    let info = crate::gguf::read_info_full(path)?;
    let ctx = || path.display().to_string();
    let hp = AsrHParams::from_info(&info).with_context(ctx)?;
    let vocab = Vocab::from_info(&info, &hp).with_context(ctx)?;
    let prompts = Prompts::from_info(&info, &hp).with_context(ctx)?;
    let idx = weights::read_index(path)?;
    check_index(&idx, &hp, &|t| unsafe { (be.api.ggml_blck_size)(t) }).with_context(ctx)?;
    // The positional table is rebuilt on the host per context; keep its 40 MB off the device.
    let opts = LoadOpts {
        rename: Some(Box::new(|n: &str| {
            (n != "encoder.pos_enc.pe").then(|| n.to_owned())
        })),
        ..LoadOpts::default()
    };
    let weights = Weights::load_files_indexed(
        be.api,
        &[path],
        std::slice::from_ref(&idx),
        be.weight_buft(),
        &opts,
    )?;
    let fb: Vec<f64> = weights
        .read_f32("preprocessor.fb")?
        .into_iter()
        .map(f64::from)
        .collect();
    let mel = FeatureExtractor::with_filterbank(hp.mel_config(), fb)
        .map_err(|e| anyhow!("asr front end: {e}"))?;
    Ok(AsrModel {
        hp,
        vocab,
        prompts,
        weights,
        mel,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The English model's header, as the HF file has it.
    pub(crate) fn en_info() -> Info {
        let mut m = HashMap::new();
        let s = |v: &str| Value::String(v.to_owned());
        let u = Value::U32;
        for (k, v) in [
            ("general.architecture", s("asr")),
            ("general.name", s("nemotron-speech-streaming-en-0.6b")),
            ("asr.head_type", s("rnnt")),
            ("asr.encoder.d_model", u(1024)),
            ("asr.encoder.n_layers", u(24)),
            ("asr.encoder.n_heads", u(8)),
            ("asr.encoder.d_ff", u(4096)),
            ("asr.encoder.conv_kernel_size", u(9)),
            ("asr.encoder.subsampling_factor", u(8)),
            ("asr.encoder.subsampling_conv_channels", u(256)),
            ("asr.encoder.feat_in", u(128)),
            ("asr.encoder.xscaling", Value::Bool(false)),
            ("asr.encoder.cache_supported", Value::Bool(true)),
            ("asr.encoder.train_left_ctx", u(70)),
            ("asr.encoder.train_right_ctx", u(13)),
            ("asr.encoder.conv_norm", s("layer_norm")),
            ("asr.encoder.conv_context", s("causal")),
            ("asr.encoder.att_context_style", s("chunked_limited")),
            ("asr.preprocessor.sample_rate", u(16000)),
            ("asr.preprocessor.window_size", Value::F32(0.025)),
            ("asr.preprocessor.window_stride", Value::F32(0.01)),
            ("asr.preprocessor.n_fft", u(512)),
            ("asr.preprocessor.normalize", s("NA")),
            ("asr.preprocessor.preemph", Value::F32(0.97)),
            ("asr.preprocessor.stft_center_window", Value::Bool(true)),
            ("asr.preprocessor.hann_periodic", Value::Bool(false)),
            ("asr.rnnt.vocab_size", u(1025)),
            ("asr.rnnt.blank_id", u(1024)),
            ("asr.rnnt.pred_embed_dim", u(640)),
            ("asr.rnnt.pred_hidden", u(640)),
            ("asr.rnnt.pred_num_layers", u(2)),
            ("asr.rnnt.joint_dim", u(640)),
            ("asr.rnnt.max_symbols_per_step", u(10)),
            ("asr.rnnt.num_prompts", u(0)),
        ] {
            m.insert(k.to_owned(), v);
        }
        Info {
            metadata: m,
            ..Info::default()
        }
    }

    pub(crate) fn multi_info() -> Info {
        let mut info = en_info();
        let m = &mut info.metadata;
        m.insert("asr.encoder.train_left_ctx".into(), Value::U32(56));
        m.insert("asr.encoder.train_right_ctx".into(), Value::U32(3));
        m.insert("asr.rnnt.vocab_size".into(), Value::U32(13088));
        m.insert("asr.rnnt.blank_id".into(), Value::U32(13087));
        m.insert("asr.rnnt.num_prompts".into(), Value::U32(128));
        let dict = [
            "en-US:0", "en:0", "en-GB:1", "es-ES:2", "es:3", "es-US:3", "ja-JA:10", "ja-JP:10",
            "pt-BR:12", "pt:13", "pt-PT:13", "zh-ZH:4", "zh-CN:4", "zh-TW:5", "th-TH:32",
            "auto:101",
        ];
        m.insert(
            "asr.rnnt.prompt_dictionary".into(),
            Value::Array(dict.iter().map(|d| Value::String(d.to_string())).collect()),
        );
        info
    }

    #[test]
    fn detection_wants_asr_rnnt_with_a_cache() {
        assert!(is_streaming_asr(&en_info()));
        for (key, v) in [
            ("general.architecture", "canary"),
            ("asr.head_type", "ctc"),
            ("asr.head_type", "tdt"),
        ] {
            let mut other = en_info();
            other
                .metadata
                .insert(key.into(), Value::String(v.to_owned()));
            assert!(!is_streaming_asr(&other), "{key}={v}");
        }
        let mut offline = en_info();
        offline
            .metadata
            .insert("asr.encoder.cache_supported".into(), Value::Bool(false));
        assert!(!is_streaming_asr(&offline));
        assert!(!is_streaming_asr(&Info::default()));
    }

    #[test]
    fn hparams_read_the_en_header() {
        let hp = AsrHParams::from_info(&en_info()).unwrap();
        assert_eq!(
            (hp.d_model, hp.n_layers, hp.n_heads, hp.d_ff),
            (1024, 24, 8, 4096)
        );
        assert_eq!(
            (hp.win_length, hp.hop, hp.n_fft, hp.n_mels),
            (400, 160, 512, 128)
        );
        assert_eq!((hp.left_ctx, hp.default_right_ctx), (70, 13));
        assert_eq!(
            (hp.vocab_size, hp.blank_id, hp.num_prompts),
            (1025, 1024, 0)
        );
        assert_eq!(hp.right_contexts(), vec![0, 1, 6, 13]);
        assert_eq!(hp.mel_config().normalize, Normalize::None);
    }

    #[test]
    fn hparams_read_the_multilingual_header() {
        let hp = AsrHParams::from_info(&multi_info()).unwrap();
        assert_eq!(
            (hp.left_ctx, hp.default_right_ctx, hp.num_prompts),
            (56, 3, 128)
        );
        assert_eq!(hp.right_contexts(), vec![0, 1, 3, 6, 13]);
        assert_eq!(hp.right_ctx_for_ms(160).unwrap(), 1);
        assert_eq!(hp.right_ctx_for_ms(320).unwrap(), 3);
        let err = hp.right_ctx_for_ms(240).unwrap_err().to_string();
        assert!(err.contains("80, 160, 320, 560, 1120"), "{err}");
        let en = AsrHParams::from_info(&en_info()).unwrap();
        assert!(en.right_ctx_for_ms(320).is_err());
    }

    #[test]
    fn hparams_refuse_what_the_graphs_do_not_compute() {
        let s = |v: &str| Value::String(v.to_owned());
        for (key, v, needle) in [
            ("asr.encoder.conv_norm", s("batch_norm"), "layer_norm"),
            ("asr.encoder.conv_context", s("symmetric"), "causal"),
            ("asr.encoder.xscaling", Value::Bool(true), "xscaling"),
            ("asr.encoder.subsampling_factor", Value::U32(4), "only 8"),
            ("asr.preprocessor.normalize", s("per_feature"), "NA"),
            (
                "asr.preprocessor.hann_periodic",
                Value::Bool(true),
                "hann_periodic",
            ),
            ("asr.preprocessor.sample_rate", Value::U32(8000), "16 kHz"),
            ("asr.rnnt.blank_id", Value::U32(3), "blank_id"),
            ("asr.encoder.conv_kernel_size", Value::U32(8), "odd kernel"),
            ("asr.encoder.train_left_ctx", Value::U32(71), "multiple"),
            ("asr.encoder.n_heads", Value::U32(7), "multiple of 7 heads"),
            ("asr.encoder.n_layers", Value::U32(0), "n_layers"),
        ] {
            let mut info = en_info();
            info.metadata.insert(key.into(), v);
            let err = AsrHParams::from_info(&info).unwrap_err().to_string();
            assert!(err.contains(needle), "{key}: {err}");
        }
        let err = AsrHParams::from_info(&Info::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a cache-aware RNNT ASR model"), "{err}");
    }

    #[test]
    fn chunk_geometry_matches_the_cache_aware_recipe() {
        // Both chunk kinds give 1 + R encoder frames once the later one drops DROP_EXTRA.
        for r in [0usize, 1, 3, 6, 13] {
            assert_eq!(causal_len(AsrHParams::chunk_mel_frames(r, true)), 1 + r);
            assert_eq!(
                causal_len(AsrHParams::chunk_mel_frames(r, false)) - DROP_EXTRA,
                1 + r
            );
        }
        assert_eq!(subsampled_freq(128), 17);
        assert_eq!(17 * 256, 4352);
        assert_eq!(AsrHParams::chunk_ms(13), 1120);
        assert_eq!(AsrHParams::chunk_ms(1), 160);
    }

    #[test]
    fn contract_names_the_pinned_tensors() {
        let hp = AsrHParams::from_info(&multi_info()).unwrap();
        let c: HashMap<_, _> = contract(&hp).into_iter().collect();
        assert_eq!(c["encoder.pre_encode.out.weight"], vec![4352, 1024]);
        assert_eq!(
            c["encoder.layers.0.conv.pointwise_conv1.weight"],
            vec![1024, 2048]
        );
        assert_eq!(
            c["encoder.layers.23.conv.depthwise_conv.weight"],
            vec![9, 1, 1024]
        );
        assert_eq!(c["encoder.layers.0.self_attn.pos_bias_u"], vec![128, 8]);
        assert_eq!(
            c["decoder.prediction.dec_rnn.lstm.ih_l1.weight"],
            vec![640, 2560]
        );
        assert_eq!(c["joint.joint_net.2.weight"], vec![640, 13088]);
        assert_eq!(c["prompt_kernel.0.weight"], vec![1152, 2048]);
        assert!(!c.contains_key("encoder.layers.24.norm_out.weight"));
        let en = AsrHParams::from_info(&en_info()).unwrap();
        let c: HashMap<_, _> = contract(&en).into_iter().collect();
        assert!(!c.contains_key("prompt_kernel.0.weight"));
        assert_eq!(c["decoder.prediction.embed.weight"], vec![640, 1025]);
    }

    fn index_of(hp: &AsrHParams) -> Index {
        let mut idx = Index::default();
        for (name, ne) in contract(hp) {
            let ty = if is_vector(&name) {
                ty::F32
            } else if is_conv(&name) {
                ty::F16
            } else {
                ty::Q8_0
            };
            idx.tensors.push(weights::TensorDesc {
                name,
                ty,
                ne,
                offset: 0,
                nbytes: 0,
            });
        }
        idx
    }

    fn blck(t: u32) -> i64 {
        if t == ty::Q8_0 {
            32
        } else {
            1
        }
    }

    #[test]
    fn check_index_accepts_the_pinned_mix_and_names_each_problem() {
        let hp = AsrHParams::from_info(&en_info()).unwrap();
        let mut idx = index_of(&hp);
        check_index(&idx, &hp, &blck).unwrap();

        idx.tensors.retain(|t| t.name != "joint.enc.bias");
        for t in &mut idx.tensors {
            if t.name == "encoder.layers.3.norm_out.bias" {
                t.ty = ty::Q8_0;
            }
            if t.name == "encoder.layers.1.self_attn.linear_q.weight" {
                t.ne = vec![1024, 512];
            }
            if t.name == "encoder.layers.2.conv.depthwise_conv.weight" {
                t.ty = ty::Q8_0;
            }
        }
        let err = check_index(&idx, &hp, &blck).unwrap_err().to_string();
        assert!(err.starts_with("asr tensor contract: 4 problems"), "{err}");
        for needle in [
            "missing tensor joint.enc.bias",
            "encoder.layers.3.norm_out.bias: storage type 8 is not allowed",
            "encoder.layers.1.self_attn.linear_q.weight: shape [1024, 512]",
            "encoder.layers.2.conv.depthwise_conv.weight: storage type 8",
        ] {
            assert!(err.contains(needle), "{needle}\n{err}");
        }
    }

    fn vocab() -> Vocab {
        let pieces = [
            "<unk>",
            "<en-US>",
            "\u{2581}hello",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}.",
            "\u{2581}it",
            "'s",
            "<de-DE>",
            "\u{2581}",
            "\u{2581}!",
        ];
        Vocab {
            pieces: pieces.iter().map(|p| p.to_string()).collect(),
        }
    }

    #[test]
    fn text_joins_pieces_and_drops_the_first_space() {
        let v = vocab();
        let (text, tags) = v.detokenize(&[2, 3, 4, 5]);
        assert_eq!(text, "hello world.");
        assert!(tags.is_empty());
        // sentence mark takes no space; apostrophes join
        let (text, _) = v.detokenize(&[2, 6, 7, 8]);
        assert_eq!(text, "hello. it's");
        let (text, _) = v.detokenize(&[2, 11, 7]);
        assert_eq!(text, "hello! it");
    }

    #[test]
    fn a_lone_word_marker_does_not_double_the_space() {
        let v = vocab();
        let (text, _) = v.detokenize(&[2, 5, 10, 7]);
        assert_eq!(text, "hello. it");
        let mut b = TextBuilder::default();
        let parts: Vec<String> = [2, 5, 10, 7].iter().map(|&i| b.push(&v, i)).collect();
        assert_eq!(parts.concat(), "hello. it");
    }

    #[test]
    fn language_tags_are_not_text_and_are_listed_once() {
        let v = vocab();
        let (text, tags) = v.detokenize(&[2, 5, 1, 7, 9, 1]);
        assert_eq!(text, "hello. it");
        assert_eq!(tags, vec!["en-US", "de-DE"]);
        // <unk>, a lone marker and out-of-table ids add nothing
        let (text, tags) = v.detokenize(&[0, 10, 99]);
        assert_eq!((text.as_str(), tags.len()), ("", 0));
        assert_eq!(language_tag("<fr>"), Some("fr"));
        assert_eq!(language_tag("<haw-US>"), Some("haw-US"));
        assert_eq!(language_tag("<"), None);
        assert_eq!(language_tag("<EN-us>"), None);
        assert_eq!(language_tag("a<en>"), None);
    }

    #[test]
    fn word_pieces_start_words_or_continue_them() {
        assert_eq!(word_piece("\u{2581}hello"), ("hello".to_owned(), false));
        assert_eq!(word_piece("llo"), ("llo".to_owned(), true));
        assert_eq!(word_piece("."), (".".to_owned(), true));
        assert_eq!(word_piece("\u{2581}."), (".".to_owned(), true));
        assert_eq!(word_piece("\u{2581}"), (String::new(), false));
        assert_eq!(word_piece("<en-US>"), (String::new(), true));
        assert_eq!(word_piece("<unk>"), (String::new(), true));
    }

    #[test]
    fn text_builder_reports_what_each_token_added() {
        let v = vocab();
        let mut b = TextBuilder::default();
        assert_eq!(b.push(&v, 2), "hello");
        assert_eq!(b.push(&v, 3), " wor");
        assert_eq!(b.push(&v, 4), "ld");
        assert_eq!(b.push(&v, 1), "");
        assert_eq!(b.push(&v, 6), ".");
        assert_eq!(b.text(), "hello world.");
        assert_eq!(b.tags, vec!["en-US"]);
    }

    #[test]
    fn prompts_resolve_locales_codes_and_auto() {
        let hp = AsrHParams::from_info(&multi_info()).unwrap();
        let p = Prompts::from_info(&multi_info(), &hp).unwrap();
        assert_eq!(p.width, 128);
        let r = |l: &str| p.resolve(l).unwrap();
        assert_eq!((r("").index, r("").auto), (Some(101), true));
        assert_eq!(r("auto").index, Some(101));
        assert_eq!(r("AUTO").index, Some(101));
        assert_eq!(r("en").index, Some(0));
        assert_eq!(r("en-GB").index, Some(1));
        assert_eq!(r("es-es").index, Some(2));
        assert_eq!(r("es").index, Some(3));
        assert_eq!(r("pt").key, "pt");
        // a bare code takes the lowest slot
        assert_eq!((r("ja").index, r("ja").key.as_str()), (Some(10), "ja-JP"));
        assert_eq!((r("zh").index, r("zh").key.as_str()), (Some(4), "zh-CN"));
        assert_eq!(r("th").index, Some(32));
        let err = p.resolve("xx").unwrap_err().to_string();
        assert!(
            err.contains("language \"xx\" is not one of the model's 16 languages"),
            "{err}"
        );
        assert!(err.contains("auto") && err.contains("es-ES"), "{err}");
    }

    #[test]
    fn prompt_dictionary_is_validated() {
        let hp = AsrHParams::from_info(&multi_info()).unwrap();
        for (entries, needle) in [
            (vec!["en-US:0", "en"], "not lang:index"),
            (vec!["en-US:x", "auto:1"], "not lang:index"),
            (vec!["en-US:0", "auto:128"], "past the 128 prompts"),
            (vec!["en-US:0"], "no auto entry"),
        ] {
            let mut info = multi_info();
            info.metadata.insert(
                "asr.rnnt.prompt_dictionary".into(),
                Value::Array(
                    entries
                        .iter()
                        .map(|e| Value::String(e.to_string()))
                        .collect(),
                ),
            );
            let err = Prompts::from_info(&info, &hp).unwrap_err().to_string();
            assert!(err.contains(needle), "{err}");
        }
    }

    #[test]
    fn an_english_model_takes_english_or_nothing() {
        let hp = AsrHParams::from_info(&en_info()).unwrap();
        let p = Prompts::from_info(&en_info(), &hp).unwrap();
        assert!(p.is_empty());
        for l in ["", "auto", "en", "en-US", "EN-gb"] {
            assert_eq!(p.resolve(l).unwrap().index, None, "{l}");
        }
        let err = p.resolve("de").unwrap_err().to_string();
        assert!(
            err.contains("English only") && err.contains("nemotron-3.5"),
            "{err}"
        );
    }

    #[test]
    fn vocab_must_match_the_output_width() {
        let mut info = en_info();
        info.metadata.insert(
            "asr.tokenizer.vocab".into(),
            Value::Array(vec![Value::String("a".into()); 5]),
        );
        let hp = AsrHParams::from_info(&info).unwrap();
        let err = Vocab::from_info(&info, &hp).unwrap_err().to_string();
        assert!(err.contains("5 pieces") && err.contains("1025"), "{err}");
        info.metadata.insert(
            "asr.tokenizer.vocab".into(),
            Value::Array(vec![Value::String("a".into()); 1024]),
        );
        assert_eq!(Vocab::from_info(&info, &hp).unwrap().len(), 1024);
    }
}
