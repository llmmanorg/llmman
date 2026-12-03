//! The audio encoder of Nemotron 3.5 Transcribe (GGUF arch `pee`, NeMo's
//! `ParallelExpertEncoder`) as ggml graphs on [`Backend`]. Numerics follow
//! NeMo-Speech.cpp (Apache-2.0, github.com/NVIDIA-NeMo/Speech.cpp).
//!
//! An ASR expert (32 layers, 1280 wide) and a speaker expert (Sortformer,
//! 31 layers, 512 wide) read one log-mel, 8 frames stacked per input vector
//! (80 ms grid). Binarized speaker activity is added to the ASR states and
//! `fusion.proj` maps the sum to one decoder embedding per 80 ms, which
//! [`super::salm`] splices into the prompt.
//!
//! Long audio is encoded in windows of 500 output frames with 50 frames of
//! context per side; the ASR input is normalized with whole-recording
//! statistics, the speaker expert sees each window alone (NeMo's streaming
//! speaker cache is not carried across windows).

use std::path::Path;

use anyhow::{anyhow, bail, Context as _, Result};

use super::encoder::layer_norm;
use super::graph_nodes;
use super::mel::{FeatureExtractor, MelConfig, Normalize, Window as MelWindow};
use super::model::{kv_bool, kv_f32, kv_u64};
use crate::gguf::Info;
use crate::mediagen::backend::{Backend, Graph};
use crate::mediagen::ffi::{ty, Tensor};
use crate::mediagen::weights::{self, Index, LoadOpts, Weights};

/// Counts and dimensions past these are a corrupt or hostile header.
const MAX_LAYERS: u64 = 256;
const MAX_DIM: u64 = 1 << 16;
/// Fixed by NeMo's module.
const ROPE_BASE: f32 = 10_000.0;
/// `nn.LayerNorm`'s default epsilon.
const LN_EPS: f32 = 1e-5;
/// NeMo's `CONSTANT`, added to the std in per-feature normalization.
const STD_FLOOR: f32 = 1e-5;

/// One of the two Transformers.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    pub feat_in: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ff_hidden: usize,
    pub subsampling: usize,
    pub rotary_dims: usize,
    /// LayerNorm over each head's `d_k` on q and k before the rotation.
    pub qk_norm: bool,
    pub qkv_bias: bool,
    pub pre_block_norm: bool,
}

impl Branch {
    fn from_info(info: &Info, p: &str) -> Result<Branch> {
        let u = |name: &str| kv_u64(info, &format!("{p}.{name}"));
        let flag = |name: &str, default: bool| {
            let key = format!("{p}.{name}");
            if info.metadata.contains_key(&key) {
                kv_bool(info, &key)
            } else {
                Ok(default)
            }
        };
        let to_usize = |key: &str, v: u64, max: u64| -> Result<usize> {
            if v == 0 || v > max {
                bail!("{p}.{key}: implausible value {v}");
            }
            Ok(v as usize)
        };
        let d_model = to_usize("d_model", u("d_model")?, MAX_DIM)?;
        let n_heads = to_usize("n_heads", u("n_heads")?, MAX_DIM)?;
        if d_model % n_heads != 0 {
            bail!("{p}.n_heads {n_heads} does not divide d_model {d_model}");
        }
        let d_k = d_model / n_heads;
        let rotary_dims = match info.u64(&format!("{p}.rotary_dims")) {
            Some(v) => v as usize,
            None => d_k,
        };
        if rotary_dims == 0 || rotary_dims % 2 != 0 || rotary_dims > d_k {
            bail!("{p}.rotary_dims {rotary_dims}: must be even and at most the head size {d_k}");
        }
        Ok(Branch {
            feat_in: to_usize("feat_in", u("feat_in")?, MAX_DIM)?,
            d_model,
            n_heads,
            n_layers: to_usize("n_layers", u("n_layers")?, MAX_LAYERS)?,
            ff_hidden: to_usize("ff_hidden", u("ff_hidden")?, MAX_DIM)?,
            subsampling: to_usize("subsampling_factor", u("subsampling_factor")?, MAX_DIM)?,
            rotary_dims,
            qk_norm: flag("qk_norm", false)?,
            qkv_bias: flag("qkv_bias", false)?,
            pre_block_norm: flag("pre_block_norm", true)?,
        })
    }

    pub fn d_k(&self) -> usize {
        self.d_model / self.n_heads
    }
}

/// Hyperparameters of a `pee` GGUF, `pee.*`.
#[derive(Debug, Clone, PartialEq)]
pub struct PeeHParams {
    pub asr: Branch,
    pub diar: Branch,
    pub num_speakers: usize,
    pub tf_d_model: usize,
    pub speaker_threshold: f32,
    /// The decoder's embedding width.
    pub proj_dim: usize,
    pub online_len: usize,
    pub left_context: usize,
    pub right_context: usize,
    pub sample_rate: u32,
    pub n_fft: usize,
    pub n_mels: usize,
    pub win_length: usize,
    pub hop: usize,
}

impl PeeHParams {
    pub fn from_info(info: &Info) -> Result<PeeHParams> {
        match info.architecture() {
            Some("pee") => {}
            other => bail!("general.architecture is {other:?}, expected \"pee\""),
        }
        let asr = Branch::from_info(info, "pee.asr")?;
        let diar = Branch::from_info(info, "pee.diar")?;
        let u = |key: &str| kv_u64(info, key);
        let sample_rate = u("pee.preprocessor.sample_rate")?;
        let window_size = kv_f32(info, "pee.preprocessor.window_size")?;
        let window_stride = kv_f32(info, "pee.preprocessor.window_stride")?;
        let rate = sample_rate as f64;
        let hp = PeeHParams {
            num_speakers: u("pee.diar.num_speakers")? as usize,
            tf_d_model: u("pee.diar.tf_d_model")? as usize,
            speaker_threshold: kv_f32(info, "pee.fusion.speaker_activity_threshold")?,
            proj_dim: u("pee.fusion.proj_dim")? as usize,
            online_len: u("pee.online.inference_length")? as usize,
            left_context: u("pee.online.chunk_left_context")? as usize,
            right_context: u("pee.online.chunk_right_context")? as usize,
            sample_rate: u32::try_from(sample_rate).map_err(|_| {
                anyhow!("pee.preprocessor.sample_rate {sample_rate} is out of range")
            })?,
            n_fft: u("pee.preprocessor.n_fft")? as usize,
            n_mels: u("pee.preprocessor.features")? as usize,
            win_length: (f64::from(window_size) * rate).round() as usize,
            hop: (f64::from(window_stride) * rate).round() as usize,
            asr,
            diar,
        };
        // The window upload and fusion arithmetic divide and multiply by these.
        for (key, n, max) in [
            ("pee.diar.num_speakers", hp.num_speakers, 64),
            ("pee.diar.tf_d_model", hp.tf_d_model, MAX_DIM as usize),
            ("pee.fusion.proj_dim", hp.proj_dim, MAX_DIM as usize),
            ("pee.online.inference_length", hp.online_len, 1 << 16),
            ("pee.preprocessor.n_fft", hp.n_fft, 1 << 16),
            ("pee.preprocessor.features", hp.n_mels, 1024),
            ("pee.preprocessor.window_size", hp.win_length, hp.n_fft),
            ("pee.preprocessor.window_stride", hp.hop, 1 << 16),
        ] {
            if n == 0 || n > max {
                bail!("{key}: implausible value {n}");
            }
        }
        if hp.left_context > 1 << 16 || hp.right_context > 1 << 16 {
            bail!("pee.online.chunk_*_context: implausible value");
        }
        if hp.asr.subsampling != hp.diar.subsampling {
            bail!("pee: the ASR and speaker experts stack different frame counts");
        }
        if kv_u64(info, "pee.diar.upsample_factor")? as usize != hp.diar.subsampling {
            bail!("pee.diar.upsample_factor must equal the speaker expert's subsampling factor");
        }
        if hp.asr.feat_in != hp.n_mels || hp.diar.feat_in != hp.n_mels {
            bail!("pee: the experts' feat_in must equal pee.preprocessor.features");
        }
        if !hp.n_fft.is_multiple_of(2) || !hp.n_fft.is_power_of_two() {
            bail!("pee.preprocessor.n_fft {} is not a power of two", hp.n_fft);
        }
        if hp.sample_rate == 0 {
            bail!("pee.preprocessor.sample_rate is zero");
        }
        Ok(hp)
    }

    pub fn out_frames(&self, t_mel: usize) -> usize {
        t_mel.div_ceil(self.asr.subsampling)
    }

    /// `samples / hop + 1`: the centered STFT's columns.
    pub fn mel_frames(&self, samples: usize) -> usize {
        samples / self.hop + 1
    }
}

pub fn expected_tensors(hp: &PeeHParams) -> Vec<(String, Vec<i64>)> {
    let mut out: Vec<(String, Vec<i64>)> = Vec::new();
    let mut add =
        |name: String, ne: &[usize]| out.push((name, ne.iter().map(|&n| n as i64).collect()));
    let n_freq = hp.n_fft / 2 + 1;
    add("preprocessor.fb".into(), &[n_freq, hp.n_mels]);
    for (p, b) in [("asr", &hp.asr), ("diar", &hp.diar)] {
        let d = b.d_model;
        add(
            format!("{p}.pre_encode.proj.weight"),
            &[b.feat_in * b.subsampling, d],
        );
        if b.pre_block_norm {
            add(format!("{p}.embed_norm.weight"), &[d]);
            add(format!("{p}.embed_norm.bias"), &[d]);
        }
        add(format!("{p}.final_norm.weight"), &[d]);
        add(format!("{p}.final_norm.bias"), &[d]);
        for i in 0..b.n_layers {
            let l = format!("{p}.layers.{i}");
            for n in ["norm1", "norm2"] {
                add(format!("{l}.{n}.weight"), &[d]);
                add(format!("{l}.{n}.bias"), &[d]);
            }
            add(format!("{l}.attn.w_qkv.weight"), &[d, 3 * d]);
            if b.qkv_bias {
                add(format!("{l}.attn.w_qkv.bias"), &[3 * d]);
            }
            add(format!("{l}.attn.out_proj.weight"), &[d, d]);
            add(format!("{l}.attn.out_proj.bias"), &[d]);
            if b.qk_norm {
                for n in ["q_norm", "k_norm"] {
                    add(format!("{l}.attn.{n}.weight"), &[b.d_k()]);
                    add(format!("{l}.attn.{n}.bias"), &[b.d_k()]);
                }
            }
            add(format!("{l}.ffn.net.0.weight"), &[d, b.ff_hidden]);
            add(format!("{l}.ffn.net.0.bias"), &[b.ff_hidden]);
            add(format!("{l}.ffn.net.3.weight"), &[b.ff_hidden, d]);
            add(format!("{l}.ffn.net.3.bias"), &[d]);
        }
    }
    let (d_diar, tf, ns, d_asr) = (
        hp.diar.d_model,
        hp.tf_d_model,
        hp.num_speakers,
        hp.asr.d_model,
    );
    let up = hp.diar.subsampling;
    add("diar.head.encoder_proj.weight".into(), &[d_diar, tf]);
    add("diar.head.encoder_proj.bias".into(), &[tf]);
    add(
        "diar.head.subpixel_upsample.weight".into(),
        &[3, tf, tf * up],
    );
    add("diar.head.subpixel_upsample.bias".into(), &[tf * up]);
    add("diar.head.first_hidden_to_hidden.weight".into(), &[tf, tf]);
    add("diar.head.first_hidden_to_hidden.bias".into(), &[tf]);
    add("diar.head.single_hidden_to_spks.weight".into(), &[tf, ns]);
    add("diar.head.single_hidden_to_spks.bias".into(), &[ns]);
    add("fusion.diar_kernel".into(), &[d_asr, ns]);
    add("fusion.diar_norm.weight".into(), &[ns]);
    add("fusion.diar_norm.bias".into(), &[ns]);
    add("fusion.asr_norm.weight".into(), &[d_asr]);
    add("fusion.asr_norm.bias".into(), &[d_asr]);
    add("fusion.proj.weight".into(), &[d_asr, hp.proj_dim]);
    add("fusion.proj.bias".into(), &[hp.proj_dim]);
    out
}

/// Every tensor of [`expected_tensors`] is in `idx` with its shape; extras
/// (the CTC head) are ignored.
fn check_index(idx: &Index, hp: &PeeHParams) -> Result<()> {
    let by_name: std::collections::HashMap<&str, &weights::TensorDesc> =
        idx.tensors.iter().map(|d| (d.name.as_str(), d)).collect();
    for (name, ne) in expected_tensors(hp) {
        let d = by_name
            .get(name.as_str())
            .ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if d.ne != ne {
            bail!("tensor {name} has shape {:?}, expected {ne:?}", d.ne);
        }
    }
    Ok(())
}

fn is_encoder_tensor(name: &str) -> bool {
    ["preprocessor.", "asr.", "diar.", "fusion."]
        .iter()
        .any(|p| name.starts_with(p))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// The mel slice `[enc_stt, enc_end)`.
    pub enc_stt: usize,
    pub enc_end: usize,
    /// Leading output frames that belong to the previous window.
    pub left_drop: usize,
    pub core: usize,
}

impl Window {
    pub fn len(&self) -> usize {
        self.enc_end - self.enc_stt
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `ParallelExpertEncoder._forward_online`'s windows: one up to `online_len`
/// output frames, else cores of `online_len` with context, cut at the
/// recording's ends. The cores add up to `out_frames(t_mel)`.
pub fn plan_windows(t_mel: usize, hp: &PeeHParams) -> Vec<Window> {
    let sub = hp.asr.subsampling;
    let chunk = hp.online_len * sub;
    if t_mel <= chunk {
        return vec![Window {
            enc_stt: 0,
            enc_end: t_mel,
            left_drop: 0,
            core: hp.out_frames(t_mel),
        }];
    }
    let (lc, rc) = (hp.left_context * sub, hp.right_context * sub);
    (0..t_mel.div_ceil(chunk))
        .map(|i| {
            let stt = i * chunk;
            let end = (stt + chunk).min(t_mel);
            let enc_stt = stt.saturating_sub(lc);
            let enc_end = (end + rc).min(t_mel);
            let left_drop = (stt - enc_stt) / sub;
            let core = end.div_ceil(sub) - stt.div_ceil(sub);
            let room = hp.out_frames(enc_end - enc_stt).saturating_sub(left_drop);
            Window {
                enc_stt,
                enc_end,
                left_drop,
                core: core.min(room),
            }
        })
        .collect()
}

/// Per-bin mean and `1 / (std + 1e-5)` of a frame-major log-mel: NeMo's
/// `per_feature` normalization (unbiased std).
#[derive(Debug, Clone, PartialEq)]
pub struct NormStats {
    pub mean: Vec<f32>,
    pub inv_std: Vec<f32>,
}

pub fn norm_stats(mel: &[f32], n_mels: usize) -> NormStats {
    let frames = mel.len() / n_mels;
    let mut mean = vec![0f64; n_mels];
    let mut m2 = vec![0f64; n_mels];
    for (t, row) in mel.chunks_exact(n_mels).enumerate() {
        let k = (t + 1) as f64;
        for ((mu, acc), &v) in mean.iter_mut().zip(&mut m2).zip(row) {
            let v = f64::from(v);
            let delta = v - *mu;
            *mu += delta / k;
            *acc += delta * (v - *mu);
        }
    }
    let inv_std = m2
        .iter()
        .map(|&acc| {
            let var = if frames > 1 {
                acc / (frames - 1) as f64
            } else {
                0.0
            };
            1.0 / ((var.sqrt() as f32) + STD_FLOOR)
        })
        .collect();
    NormStats {
        mean: mean.iter().map(|&m| m as f32).collect(),
        inv_std,
    }
}

/// The window's mel, normalized with `stats` when given, then zero-padded
/// to `t_pad` frames (NeMo pads after normalizing).
fn window_input(
    mel: &[f32],
    w: &Window,
    n_mels: usize,
    t_pad: usize,
    stats: Option<&NormStats>,
) -> Vec<f32> {
    let mut out = vec![0f32; t_pad * n_mels];
    let src = &mel[w.enc_stt * n_mels..w.enc_end * n_mels];
    match stats {
        None => out[..src.len()].copy_from_slice(src),
        Some(s) => {
            for (dst, row) in out.chunks_exact_mut(n_mels).zip(src.chunks_exact(n_mels)) {
                for (((d, &v), &m), &i) in dst.iter_mut().zip(row).zip(&s.mean).zip(&s.inv_std) {
                    *d = (v - m) * i;
                }
            }
        }
    }
    out
}

/// Averages the speaker head's 10 ms probabilities (`[frame][speaker]`) to
/// the 80 ms grid over real frames only (`< t_valid`); an output frame with
/// none is zero.
pub fn pool_speaker_probs(
    probs: &[f32],
    n_spk: usize,
    sub: usize,
    t_out: usize,
    t_valid: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; t_out * n_spk];
    for t in 0..t_out {
        let frames = (t * sub..(t + 1) * sub).take_while(|&f| f < t_valid);
        let mut n = 0usize;
        for f in frames {
            n += 1;
            for s in 0..n_spk {
                out[t * n_spk + s] += probs[f * n_spk + s];
            }
        }
        if n > 0 {
            for s in 0..n_spk {
                out[t * n_spk + s] /= n as f32;
            }
        }
    }
    out
}

/// The term added to the ASR states: `step(p - threshold)` normalized across
/// speakers (`fusion.diar_norm`) times the `[n_spk, d_model]` kernel.
pub fn speaker_infusion(
    p80: &[f32],
    n_spk: usize,
    threshold: f32,
    norm_w: &[f32],
    norm_b: &[f32],
    kernel: &[f32],
    d_model: usize,
) -> Vec<f32> {
    let t_out = p80.len() / n_spk;
    let mut out = vec![0f32; t_out * d_model];
    let mut ln = vec![0f32; n_spk];
    for (t, row) in p80.chunks_exact(n_spk).enumerate() {
        let bin: Vec<f32> = row.iter().map(|&p| f32::from(p > threshold)).collect();
        let mean = bin.iter().sum::<f32>() / n_spk as f32;
        let var = bin.iter().map(|&b| (b - mean) * (b - mean)).sum::<f32>() / n_spk as f32;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for s in 0..n_spk {
            ln[s] = (bin[s] - mean) * inv * norm_w[s] + norm_b[s];
        }
        let dst = &mut out[t * d_model..(t + 1) * d_model];
        for (s, &l) in ln.iter().enumerate() {
            for (d, &k) in dst.iter_mut().zip(&kernel[s * d_model..(s + 1) * d_model]) {
                *d += l * k;
            }
        }
    }
    out
}

/// Whether any speaker is above `threshold` in the `core` frames after `left_drop`.
pub fn has_voice(p80: &[f32], n_spk: usize, threshold: f32, left_drop: usize, core: usize) -> bool {
    p80[left_drop * n_spk..(left_drop + core) * n_spk]
        .iter()
        .any(|&p| p > threshold)
}

#[derive(Debug, Clone)]
pub struct Encoded {
    pub frames: usize,
    pub embeddings: Vec<f32>,
    /// The ASR expert's final states (`[frames, asr.d_model]`, what the CTC
    /// head reads); only kept when asked for.
    pub states: Option<Vec<f32>>,
    /// Whether the speaker expert heard a voice; without one (noise, a tone)
    /// the decoder would invent a transcript.
    pub voice: bool,
}

/// The `pee` front end: the file's sizes, a periodic Hann window, no
/// normalization (the ASR expert normalizes per recording, the speaker
/// expert reads raw log-mel) and the centered STFT's trailing column.
///
/// Pre-emphasis 0.97 and log guard 2^-24 are not in the GGUF: they are NeMo's
/// `AudioToMelSpectrogramPreprocessor` defaults, as NeMo-Speech.cpp's SALM
/// front end uses (`MelSpecConfig`, `src/asr/features/fe.h`). Dither is
/// training-only and not applied.
fn front_end_config(hp: &PeeHParams) -> MelConfig {
    MelConfig {
        n_mels: hp.n_mels,
        sample_rate: hp.sample_rate,
        n_fft: hp.n_fft,
        win_length: hp.win_length,
        hop: hp.hop,
        preemph: 0.97,
        log_zero_guard: 2f64.powi(-24),
        normalize: Normalize::None,
        window: MelWindow::PeriodicLeft,
        trailing_frame: true,
        ..MelConfig::default()
    }
}

pub struct Pee {
    hp: PeeHParams,
    weights: Weights,
    filterbank: Vec<f32>,
    diar_norm_w: Vec<f32>,
    diar_norm_b: Vec<f32>,
    kernel: Vec<f32>,
}

impl Pee {
    /// Checks the header and tensor contract and uploads the encoder's
    /// weights; the CTC head is skipped.
    pub fn load(path: &Path, be: &Backend) -> Result<Pee> {
        let info = crate::gguf::read_info(path)?;
        let hp = PeeHParams::from_info(&info).with_context(|| path.display().to_string())?;
        let idx = weights::read_index(path)?;
        check_index(&idx, &hp).with_context(|| path.display().to_string())?;
        let kept = idx.renamed(|n| is_encoder_tensor(n).then(|| n.to_owned()));
        let weights = Weights::load_files_indexed(
            be.api,
            &[path],
            std::slice::from_ref(&kept),
            be.weight_buft(),
            &LoadOpts::default(),
        )?;
        Ok(Pee {
            filterbank: weights.read_f32("preprocessor.fb")?,
            diar_norm_w: weights.read_f32("fusion.diar_norm.weight")?,
            diar_norm_b: weights.read_f32("fusion.diar_norm.bias")?,
            kernel: weights.read_f32("fusion.diar_kernel")?,
            hp,
            weights,
        })
    }

    pub fn hparams(&self) -> &PeeHParams {
        &self.hp
    }

    /// The mel front end: the file's filterbank under [`front_end_config`].
    pub fn mel_front_end(&self) -> Result<FeatureExtractor> {
        FeatureExtractor::with_filterbank(
            front_end_config(&self.hp),
            self.filterbank.iter().map(|&w| f64::from(w)).collect(),
        )
        .map_err(|e| anyhow!("pee front end: {e}"))
    }

    /// Decoder embeddings of a recording's frame-major `mel`, window by
    /// window; the backend's abort flag is checked before each window.
    pub fn encode(&self, be: &Backend, mel: &[f32]) -> Result<Encoded> {
        self.encode_with(be, mel, false)
    }

    /// [`Pee::encode`], keeping the ASR expert's states when `keep_states`.
    pub fn encode_with(&self, be: &Backend, mel: &[f32], keep_states: bool) -> Result<Encoded> {
        let hp = &self.hp;
        let t_mel = mel.len() / hp.n_mels;
        if t_mel == 0 || !mel.len().is_multiple_of(hp.n_mels) {
            bail!(
                "pee: {} mel values are not whole {}-bin frames",
                mel.len(),
                hp.n_mels
            );
        }
        let stats = norm_stats(mel, hp.n_mels);
        let plan = plan_windows(t_mel, hp);
        let mut embeddings = Vec::with_capacity(hp.out_frames(t_mel) * hp.proj_dim);
        let mut states = keep_states.then(Vec::new);
        let mut voice = false;
        for w in &plan {
            if be.cancelled() {
                bail!("graph compute cancelled");
            }
            let t_out = hp.out_frames(w.len());
            let t_pad = t_out * hp.asr.subsampling;
            let raw = window_input(mel, w, hp.n_mels, t_pad, None);
            let p10 = self.speaker_probs(be, &raw, t_out)?;
            let p80 = pool_speaker_probs(&p10, hp.num_speakers, hp.asr.subsampling, t_out, w.len());
            voice |= has_voice(
                &p80,
                hp.num_speakers,
                hp.speaker_threshold,
                w.left_drop,
                w.core,
            );
            let infusion = speaker_infusion(
                &p80,
                hp.num_speakers,
                hp.speaker_threshold,
                &self.diar_norm_w,
                &self.diar_norm_b,
                &self.kernel,
                hp.asr.d_model,
            );
            let norm = window_input(mel, w, hp.n_mels, t_pad, Some(&stats));
            let (proj, asr) = self.project(be, &norm, &infusion, t_out, keep_states)?;
            embeddings.extend_from_slice(
                &proj[w.left_drop * hp.proj_dim..(w.left_drop + w.core) * hp.proj_dim],
            );
            if let (Some(all), Some(asr)) = (states.as_mut(), asr) {
                let d = hp.asr.d_model;
                all.extend_from_slice(&asr[w.left_drop * d..(w.left_drop + w.core) * d]);
            }
        }
        let frames = embeddings.len() / hp.proj_dim;
        if frames != hp.out_frames(t_mel) {
            bail!(
                "pee: {frames} output frames for {t_mel} mel frames, expected {}",
                hp.out_frames(t_mel)
            );
        }
        Ok(Encoded {
            frames,
            embeddings,
            states,
            voice,
        })
    }

    fn w(&self, name: &str) -> Result<Tensor<'_>> {
        self.weights.get(name)
    }

    /// The speaker expert over one window's zero-padded raw mel:
    /// `[t_out * sub, n_spk]` probabilities at 10 ms.
    fn speaker_probs(&self, be: &Backend, raw: &[f32], t_out: usize) -> Result<Vec<f32>> {
        let hp = &self.hp;
        let b = &hp.diar;
        let g = Graph::new(be.api, graph_nodes(b.n_layers))?;
        let mel = g.input_f32(
            &[hp.n_mels as i64, (t_out * b.subsampling) as i64],
            raw,
            "mel",
        );
        let pos = positions(&g, t_out);
        let emb = self.transformer(&g, "diar", b, mel, pos, t_out)?;
        // sub-pixel upsample: a k=3 convolution whose 1536 outputs per frame
        // are 8 frames of 192 values
        let p = g.linear(
            emb,
            self.w("diar.head.encoder_proj.weight")?,
            Some(self.w("diar.head.encoder_proj.bias")?),
        );
        let pt = g.cont(g.transpose(p));
        let up = g.conv_1d(self.w("diar.head.subpixel_upsample.weight")?, pt, 1, 1, 1);
        let bias = self.w("diar.head.subpixel_upsample.bias")?;
        let up = g.add(up, g.reshape_2d(bias, 1, bias.shape()[0]));
        let up = g.cont(g.transpose(up));
        let hi = g.reshape_2d(up, hp.tf_d_model as i64, (t_out * b.subsampling) as i64);
        let h1 = g.linear(
            g.relu(hi),
            self.w("diar.head.first_hidden_to_hidden.weight")?,
            Some(self.w("diar.head.first_hidden_to_hidden.bias")?),
        );
        let logits = g.linear(
            g.relu(h1),
            self.w("diar.head.single_hidden_to_spks.weight")?,
            Some(self.w("diar.head.single_hidden_to_spks.bias")?),
        );
        let probs = g.sigmoid(logits);
        g.mark_output(probs);
        g.compute(be)?;
        Ok(g.output_f32(probs))
    }

    /// The ASR expert over a normalized window, fused with the speaker
    /// `infusion` (`[t_out, d_model]`) and projected to `[t_out, proj_dim]`.
    fn project(
        &self,
        be: &Backend,
        norm: &[f32],
        infusion: &[f32],
        t_out: usize,
        keep_states: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let hp = &self.hp;
        let b = &hp.asr;
        let g = Graph::new(be.api, graph_nodes(b.n_layers))?;
        let mel = g.input_f32(
            &[hp.n_mels as i64, (t_out * b.subsampling) as i64],
            norm,
            "mel",
        );
        let pos = positions(&g, t_out);
        let inf = g.input_f32(&[b.d_model as i64, t_out as i64], infusion, "infusion");
        let states = self.transformer(&g, "asr", b, mel, pos, t_out)?;
        let ln = layer_norm(
            &g,
            states,
            self.w("fusion.asr_norm.weight")?,
            self.w("fusion.asr_norm.bias")?,
        );
        let fused = g.add(ln, inf);
        let out = g.linear(
            fused,
            self.w("fusion.proj.weight")?,
            Some(self.w("fusion.proj.bias")?),
        );
        g.mark_output(out);
        if keep_states {
            g.mark_output(states);
        }
        g.compute(be)?;
        Ok((g.output_f32(out), keep_states.then(|| g.output_f32(states))))
    }

    /// Stacking, input projection and blocks of one expert: mel
    /// `[feat_in, t_out * sub]` to `[d_model, t_out]`.
    fn transformer<'g>(
        &'g self,
        g: &'g Graph<'g>,
        p: &str,
        b: &Branch,
        mel: Tensor<'g>,
        pos: Tensor<'g>,
        t_out: usize,
    ) -> Result<Tensor<'g>> {
        let ln = |x, name: &str| -> Result<Tensor<'g>> {
            Ok(layer_norm(
                g,
                x,
                self.w(&format!("{p}.{name}.weight"))?,
                self.w(&format!("{p}.{name}.bias"))?,
            ))
        };
        let stacked = g.reshape_2d(mel, (b.feat_in * b.subsampling) as i64, t_out as i64);
        let mut x = g.mul_mat(self.w(&format!("{p}.pre_encode.proj.weight"))?, stacked);
        if b.pre_block_norm {
            x = ln(x, "embed_norm")?;
        }
        for i in 0..b.n_layers {
            x = self.block(g, p, i, b, x, pos, t_out)?;
        }
        ln(x, "final_norm")
    }

    #[allow(clippy::too_many_arguments)]
    fn block<'g>(
        &'g self,
        g: &'g Graph<'g>,
        p: &str,
        i: usize,
        b: &Branch,
        x: Tensor<'g>,
        pos: Tensor<'g>,
        t: usize,
    ) -> Result<Tensor<'g>> {
        rope_block(g, &self.weights, p, i, b, x, pos, t)
    }
}

/// One pre-LN block (`{p}.layers.{i}.*`): rotary self-attention, then the
/// GELU MLP, each with a residual.
#[allow(clippy::too_many_arguments)]
pub(super) fn rope_block<'g>(
    g: &'g Graph<'g>,
    w: &'g Weights,
    p: &str,
    i: usize,
    b: &Branch,
    x: Tensor<'g>,
    pos: Tensor<'g>,
    t: usize,
) -> Result<Tensor<'g>> {
    let l = format!("{p}.layers.{i}");
    let ln = |x, name: &str| -> Result<Tensor<'g>> {
        Ok(layer_norm(
            g,
            x,
            w.get(&format!("{l}.{name}.weight"))?,
            w.get(&format!("{l}.{name}.bias"))?,
        ))
    };
    let (d, d_k, heads, t) = (b.d_model, b.d_k() as i64, b.n_heads as i64, t as i64);
    let h = ln(x, "norm1")?;
    let mut qkv = g.mul_mat(w.get(&format!("{l}.attn.w_qkv.weight"))?, h);
    if b.qkv_bias {
        qkv = g.add(qkv, w.get(&format!("{l}.attn.w_qkv.bias"))?);
    }
    // rows of w_qkv are q, k, v, each (head, d_k)
    let nb = qkv.strides();
    let part = |n: usize| g.view_3d(qkv, d_k, heads, t, nb[0] * b.d_k(), nb[1], n * d * nb[0]);
    let (mut q, mut k, v) = (part(0), part(1), part(2));
    if b.qk_norm {
        q = ln(q, "attn.q_norm")?;
        k = ln(k, "attn.k_norm")?;
    }
    let q = g.rope_neox(q, pos, b.rotary_dims as i32, ROPE_BASE);
    let k = g.rope_neox(k, pos, b.rotary_dims as i32, ROPE_BASE);
    let qp = g.permute(q, 0, 2, 1, 3);
    let kp = g.cast(g.permute(k, 0, 2, 1, 3), ty::F16);
    let vp = g.cast(g.permute(v, 0, 2, 1, 3), ty::F16);
    let attn = g.flash_attn_ext(qp, kp, vp, None, 1.0 / (b.d_k() as f32).sqrt(), 0.0, 0.0);
    let attn = g.reshape_2d(g.prec_f32(attn), d as i64, t);
    let attn = g.linear(
        attn,
        w.get(&format!("{l}.attn.out_proj.weight"))?,
        Some(w.get(&format!("{l}.attn.out_proj.bias"))?),
    );
    let x = g.add(x, attn);
    let h = ln(x, "norm2")?;
    let f = g.linear(
        h,
        w.get(&format!("{l}.ffn.net.0.weight"))?,
        Some(w.get(&format!("{l}.ffn.net.0.bias"))?),
    );
    let f = g.linear(
        g.gelu_erf(f),
        w.get(&format!("{l}.ffn.net.3.weight"))?,
        Some(w.get(&format!("{l}.ffn.net.3.bias"))?),
    );
    Ok(g.add(x, f))
}

pub(super) fn positions<'g>(g: &'g Graph<'g>, t: usize) -> Tensor<'g> {
    let pos: Vec<i32> = (0..t as i32).collect();
    g.input_i32(&[t as i64], &pos, "pos")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The pinned `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`.
    pub(crate) fn pinned() -> PeeHParams {
        let asr = Branch {
            feat_in: 128,
            d_model: 1280,
            n_heads: 10,
            n_layers: 32,
            ff_hidden: 5120,
            subsampling: 8,
            rotary_dims: 64,
            qk_norm: true,
            qkv_bias: false,
            pre_block_norm: true,
        };
        let diar = Branch {
            d_model: 512,
            n_heads: 8,
            n_layers: 31,
            ff_hidden: 2048,
            qk_norm: false,
            ..asr.clone()
        };
        PeeHParams {
            asr,
            diar,
            num_speakers: 8,
            tf_d_model: 192,
            speaker_threshold: 0.5,
            proj_dim: 2688,
            online_len: 500,
            left_context: 50,
            right_context: 50,
            sample_rate: 16_000,
            n_fft: 512,
            n_mels: 128,
            win_length: 400,
            hop: 160,
        }
    }

    #[test]
    fn frame_arithmetic_of_the_pinned_file() {
        let hp = pinned();
        // one mel frame per 10 ms plus the trailing column, one output per 80 ms
        assert_eq!(hp.mel_frames(16_000), 101);
        assert_eq!(hp.out_frames(101), 13);
        assert_eq!(hp.mel_frames(320), 3);
        assert_eq!(hp.out_frames(3), 1);
        assert_eq!(hp.mel_frames(537_600), 3361);
        assert_eq!(hp.out_frames(3361), 421);
        assert_eq!(hp.out_frames(hp.mel_frames(1_612_800)), 1261);
    }

    #[test]
    fn a_recording_up_to_forty_seconds_is_one_window() {
        let hp = pinned();
        let plan = plan_windows(3361, &hp);
        assert_eq!(
            plan,
            vec![Window {
                enc_stt: 0,
                enc_end: 3361,
                left_drop: 0,
                core: 421
            }]
        );
        assert_eq!(plan_windows(4000, &hp).len(), 1);
        assert_eq!(plan_windows(4001, &hp).len(), 2);
    }

    #[test]
    fn long_windows_keep_context_and_their_cores_tile_the_output() {
        let hp = pinned();
        let plan = plan_windows(10_081, &hp); // 100.8 s
        assert_eq!(plan.len(), 3);
        assert_eq!(
            plan[0],
            Window {
                enc_stt: 0,
                enc_end: 4400,
                left_drop: 0,
                core: 500
            }
        );
        assert_eq!(
            plan[1],
            Window {
                enc_stt: 3600,
                enc_end: 8400,
                left_drop: 50,
                core: 500
            }
        );
        assert_eq!(
            plan[2],
            Window {
                enc_stt: 7600,
                enc_end: 10_081,
                left_drop: 50,
                core: 261
            }
        );
        for n in [4001usize, 8000, 8001, 12_345, 360_000, 360_001] {
            let plan = plan_windows(n, &hp);
            assert_eq!(
                plan.iter().map(|w| w.core).sum::<usize>(),
                hp.out_frames(n),
                "{n}"
            );
            for w in &plan {
                assert!(
                    w.len() <= (500 + 100) * 8,
                    "{n}: window of {} frames",
                    w.len()
                );
                assert!(w.left_drop + w.core <= hp.out_frames(w.len()));
            }
        }
        assert_eq!(plan_windows(360_000, &hp).len(), 90);
    }

    #[test]
    fn normalization_statistics_are_the_unbiased_per_bin_ones() {
        let mel = [1.0, 10.0, 2.0, 10.0, 3.0, 10.0, 4.0, 10.0];
        let s = norm_stats(&mel, 2);
        assert!((s.mean[0] - 2.5).abs() < 1e-6 && (s.mean[1] - 10.0).abs() < 1e-6);
        let std0 = (5.0f32 / 3.0).sqrt(); // unbiased: 5 / (4 - 1)
        assert!((s.inv_std[0] - 1.0 / (std0 + 1e-5)).abs() < 1e-5);
        // a constant bin divides by the floor, not by zero
        assert!((s.inv_std[1] - 1.0 / 1e-5).abs() < 1.0);
        assert!(norm_stats(&[3.0, 4.0], 2)
            .inv_std
            .iter()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn a_window_is_normalized_then_padded_with_zeros() {
        let mel: Vec<f32> = (0..10).map(|i| i as f32).collect(); // 5 frames x 2 bins
        let w = Window {
            enc_stt: 1,
            enc_end: 3,
            left_drop: 0,
            core: 1,
        };
        let stats = NormStats {
            mean: vec![1.0, 2.0],
            inv_std: vec![2.0, 0.5],
        };
        let raw = window_input(&mel, &w, 2, 4, None);
        assert_eq!(raw, vec![2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0]);
        let norm = window_input(&mel, &w, 2, 4, Some(&stats));
        assert_eq!(norm, vec![2.0, 0.5, 6.0, 1.5, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn speaker_probabilities_average_over_real_frames_only() {
        // 1 speaker, 4 frames per output frame, 6 real frames of 8
        let p = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.9, 0.9];
        let got = pool_speaker_probs(&p, 1, 4, 2, 6);
        assert!((got[0] - 0.5).abs() < 1e-6);
        assert!(
            (got[1] - 1.0).abs() < 1e-6,
            "second frame averages its two real frames"
        );
        // a frame with no real audio is zero, not NaN
        let got = pool_speaker_probs(&p, 1, 4, 2, 4);
        assert_eq!(got[1], 0.0);
    }

    #[test]
    fn a_voice_is_activity_above_the_threshold_in_the_core_frames() {
        // 2 speakers, 3 frames: only the context frame 0 is active
        let p80 = [0.9, 0.1, 0.2, 0.3, 0.5, 0.1];
        assert!(has_voice(&p80, 2, 0.5, 0, 1));
        assert!(
            !has_voice(&p80, 2, 0.5, 1, 2),
            "0.5 is not above the threshold"
        );
        assert!(has_voice(&p80, 2, 0.4, 1, 2));
        assert!(!has_voice(&p80, 2, 0.5, 1, 0));
    }

    #[test]
    fn infusion_is_the_normalized_binary_activity_times_the_kernel() {
        // 2 speakers, d_model 3; speaker 0 active in frame 0, nobody in frame 1
        let p80 = [0.9, 0.1, 0.2, 0.3];
        let kernel = [1.0, 0.0, 2.0, 0.0, 1.0, -2.0];
        let got = speaker_infusion(&p80, 2, 0.5, &[1.0, 1.0], &[0.0, 0.0], &kernel, 3);
        // frame 0: bin [1, 0] -> mean 0.5, var 0.25 -> [1, -1] (to eps)
        let inv = 1.0 / (0.25f32 + 1e-5).sqrt();
        let (a, b) = (0.5 * inv, -0.5 * inv);
        assert!((got[0] - a).abs() < 1e-5);
        assert!((got[1] - b).abs() < 1e-5);
        assert!((got[2] - (2.0 * a - 2.0 * b)).abs() < 1e-4);
        // frame 1: all-zero activity normalizes to zero (bias zero)
        assert!(got[3..].iter().all(|v| v.abs() < 1e-6));
        // the bias reaches the output through the kernel
        let got = speaker_infusion(&p80, 2, 0.5, &[1.0, 1.0], &[1.0, 0.0], &kernel, 3);
        assert!((got[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_tensor_contract_of_the_pinned_file() {
        let hp = pinned();
        let t = expected_tensors(&hp);
        let shape = |name: &str| t.iter().find(|(n, _)| n == name).map(|(_, s)| s.clone());
        assert_eq!(shape("asr.pre_encode.proj.weight"), Some(vec![1024, 1280]));
        assert_eq!(
            shape("asr.layers.31.attn.w_qkv.weight"),
            Some(vec![1280, 3840])
        );
        assert_eq!(shape("asr.layers.0.attn.q_norm.weight"), Some(vec![128]));
        assert_eq!(
            shape("diar.layers.30.ffn.net.0.weight"),
            Some(vec![512, 2048])
        );
        assert_eq!(shape("diar.layers.0.attn.q_norm.weight"), None);
        assert_eq!(
            shape("diar.head.subpixel_upsample.weight"),
            Some(vec![3, 192, 1536])
        );
        assert_eq!(shape("fusion.proj.weight"), Some(vec![1280, 2688]));
        assert_eq!(shape("fusion.diar_kernel"), Some(vec![1280, 8]));
        assert_eq!(shape("preprocessor.fb"), Some(vec![257, 128]));
        // filterbank, 5 stem tensors per expert, 15 (ASR, qk_norm) or 11 per
        // layer, 8 head and 7 fusion tensors
        assert_eq!(t.len(), 1 + (5 + 32 * 15) + (5 + 31 * 11) + 8 + 7);
        let mut names: Vec<_> = t.iter().map(|(n, _)| n.clone()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), t.len());
    }

    #[test]
    fn check_index_names_the_first_missing_or_misshapen_tensor() {
        let hp = pinned();
        let mut idx = Index::default();
        for (name, ne) in expected_tensors(&hp) {
            idx.tensors.push(weights::TensorDesc {
                name,
                ty: ty::F16,
                ne,
                offset: 0,
                nbytes: 0,
            });
        }
        idx.tensors.push(weights::TensorDesc {
            name: "ctc.classifier.weight".into(),
            ty: ty::F32,
            ne: vec![1280, 23863],
            offset: 0,
            nbytes: 0,
        });
        check_index(&idx, &hp).unwrap();
        idx.tensors[10].ne = vec![1, 1];
        let name = idx.tensors[10].name.clone();
        let err = check_index(&idx, &hp).unwrap_err().to_string();
        assert!(err.contains(&name) && err.contains("shape"), "{err}");
        idx.tensors.remove(10);
        let err = check_index(&idx, &hp).unwrap_err().to_string();
        assert!(err.contains(&format!("missing tensor {name}")), "{err}");
        assert!(is_encoder_tensor("asr.layers.0.norm1.bias"));
        assert!(!is_encoder_tensor("ctc.classifier.weight"));
    }

    fn info_of(pairs: &[(&str, crate::gguf::Value)]) -> Info {
        let mut info = Info::default();
        for (k, v) in pairs {
            info.metadata.insert((*k).to_string(), v.clone());
        }
        info
    }

    /// A change to the Canary defaults must not move these (see [`front_end_config`]).
    #[test]
    fn front_end_pins_the_nemo_preprocessor_values() {
        let cfg = front_end_config(&pinned());
        assert_eq!(cfg.preemph, 0.97);
        assert_eq!(cfg.log_zero_guard, 1.0 / 16_777_216.0);
        assert_eq!(
            (cfg.n_mels, cfg.n_fft, cfg.win_length, cfg.hop),
            (128, 512, 400, 160)
        );
        assert!(matches!(cfg.normalize, Normalize::None));
        assert!(cfg.trailing_frame);
    }

    #[test]
    fn hparams_need_the_pee_architecture() {
        use crate::gguf::Value;
        let info = info_of(&[("general.architecture", Value::String("canary".into()))]);
        let err = PeeHParams::from_info(&info).unwrap_err().to_string();
        assert!(err.contains("expected \"pee\""), "{err}");
        let info = info_of(&[("general.architecture", Value::String("pee".into()))]);
        assert!(PeeHParams::from_info(&info).is_err(), "no pee.asr.* keys");
    }

    #[test]
    fn hparams_read_every_key_and_refuse_inconsistent_ones() {
        use crate::gguf::Value::{Bool, String as S, F32, U32};
        let mut kv: Vec<(String, crate::gguf::Value)> = vec![
            ("general.architecture".into(), S("pee".into())),
            ("pee.diar.num_speakers".into(), U32(8)),
            ("pee.diar.tf_d_model".into(), U32(192)),
            ("pee.diar.upsample_factor".into(), U32(8)),
            ("pee.fusion.speaker_activity_threshold".into(), F32(0.5)),
            ("pee.fusion.proj_dim".into(), U32(2688)),
            ("pee.online.inference_length".into(), U32(500)),
            ("pee.online.chunk_left_context".into(), U32(50)),
            ("pee.online.chunk_right_context".into(), U32(50)),
            ("pee.preprocessor.sample_rate".into(), U32(16000)),
            ("pee.preprocessor.window_size".into(), F32(0.025)),
            ("pee.preprocessor.window_stride".into(), F32(0.01)),
            ("pee.preprocessor.n_fft".into(), U32(512)),
            ("pee.preprocessor.features".into(), U32(128)),
        ];
        for (p, d, h, n, ff, qk) in [
            ("asr", 1280, 10, 32, 5120, true),
            ("diar", 512, 8, 31, 2048, false),
        ] {
            for (k, v) in [
                ("feat_in", 128),
                ("d_model", d),
                ("n_heads", h),
                ("n_layers", n),
                ("ff_hidden", ff),
                ("subsampling_factor", 8),
                ("rotary_dims", 64),
            ] {
                kv.push((format!("pee.{p}.{k}"), U32(v)));
            }
            kv.push((format!("pee.{p}.qk_norm"), Bool(qk)));
        }
        let build = |kv: &[(String, crate::gguf::Value)]| {
            let mut info = Info::default();
            for (k, v) in kv {
                info.metadata.insert(k.clone(), v.clone());
            }
            PeeHParams::from_info(&info)
        };
        assert_eq!(build(&kv).unwrap(), pinned());
        let mut bad = kv.clone();
        bad.iter_mut()
            .find(|(k, _)| k == "pee.asr.n_heads")
            .unwrap()
            .1 = U32(7);
        assert!(build(&bad)
            .unwrap_err()
            .to_string()
            .contains("does not divide"));
        let mut bad = kv.clone();
        bad.iter_mut()
            .find(|(k, _)| k == "pee.diar.upsample_factor")
            .unwrap()
            .1 = U32(4);
        assert!(build(&bad)
            .unwrap_err()
            .to_string()
            .contains("upsample_factor"));
        let mut bad = kv.clone();
        bad.iter_mut()
            .find(|(k, _)| k == "pee.asr.n_layers")
            .unwrap()
            .1 = U32(1 << 20);
        assert!(build(&bad).unwrap_err().to_string().contains("implausible"));
        let mut bad = kv;
        bad.iter_mut()
            .find(|(k, _)| k == "pee.asr.rotary_dims")
            .unwrap()
            .1 = U32(63);
        assert!(build(&bad).unwrap_err().to_string().contains("rotary_dims"));
    }
}
