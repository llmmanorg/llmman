//! The CTC timestamp head of the Nemotron Transcribe encoder file (`ctc.*`):
//! an adapter over the ASR expert's states giving, per 40 ms frame, the
//! probability of each BPE piece or the blank. Numerics follow
//! NeMo-Speech.cpp (Apache-2.0).
//!
//! States (`d_model` per 80 ms) are linearly expanded to `upsampling` frames
//! of 40 ms, pass `embed_norm`, rotary blocks like the encoder's and
//! `final_norm`, are added back scaled by `residual_scale`, then a classifier
//! (BPE pieces, blank last) and softmax. Windows of `online_len` encoder
//! frames with context are processed as in the encoder; only cores are kept.

use std::path::Path;

use anyhow::{anyhow, bail, Context as _, Result};

use super::bpe::Bpe;
use super::encoder::layer_norm;
use super::graph_nodes;
use super::model::{kv_bool, kv_f32, kv_u64};
use super::pee::{positions, rope_block, Branch, PeeHParams};
use crate::gguf::Info;
use crate::mediagen::backend::{Backend, Graph};
use crate::mediagen::weights::{self, LoadOpts, Weights};

/// Dimensions past this are a corrupt header.
const MAX_DIM: u64 = 1 << 20;

#[derive(Debug, Clone, PartialEq)]
pub struct CtcHParams {
    pub block: Branch,
    pub vocab: usize,
    pub upsampling: usize,
    pub residual_scale: f32,
}

impl CtcHParams {
    pub fn from_info(info: &Info) -> Result<CtcHParams> {
        let u = |name: &str, max: u64| -> Result<usize> {
            let v = kv_u64(info, &format!("ctc.{name}"))?;
            if v == 0 || v > max {
                bail!("ctc.{name}: implausible value {v}");
            }
            Ok(v as usize)
        };
        let d_model = u("d_model", MAX_DIM)?;
        let n_heads = u("n_heads", MAX_DIM)?;
        if d_model % n_heads != 0 {
            bail!("ctc.n_heads {n_heads} does not divide ctc.d_model {d_model}");
        }
        let rotary_dims = u("rotary_dims", MAX_DIM)?;
        if rotary_dims % 2 != 0 || rotary_dims > d_model / n_heads {
            bail!("ctc.rotary_dims {rotary_dims} must be even and at most the head size");
        }
        let flag = |name: &str| kv_bool(info, &format!("ctc.{name}"));
        let block = Branch {
            feat_in: d_model,
            d_model,
            n_heads,
            n_layers: u("n_layers", 64)?,
            ff_hidden: u("ff_hidden", MAX_DIM)?,
            subsampling: 1,
            rotary_dims,
            qk_norm: flag("qk_norm")?,
            qkv_bias: flag("qkv_bias")?,
            pre_block_norm: true,
        };
        Ok(CtcHParams {
            block,
            vocab: u("vocab_size", 1 << 24)?,
            upsampling: u("upsampling_factor", 8)?,
            residual_scale: kv_f32(info, "ctc.residual_scale")?,
        })
    }
}

/// Graph nodes the scheduler must hold for the encoder file `info`: its
/// largest graph, including the CTC head's, whose depth is its own.
pub fn scheduler_nodes(info: &Info, pee: &PeeHParams) -> usize {
    let ctc = CtcHParams::from_info(info).map_or(0, |c| c.block.n_layers);
    graph_nodes(pee.asr.n_layers.max(pee.diar.n_layers).max(ctc))
}

pub fn expected_tensors(hp: &CtcHParams) -> Vec<(String, Vec<i64>)> {
    let b = &hp.block;
    let d = b.d_model as i64;
    let mut out: Vec<(String, Vec<i64>)> = vec![
        (
            "ctc.upsample.weight".into(),
            vec![d, d * hp.upsampling as i64],
        ),
        ("ctc.upsample.bias".into(), vec![d * hp.upsampling as i64]),
        ("ctc.classifier.weight".into(), vec![d, hp.vocab as i64]),
        ("ctc.classifier.bias".into(), vec![hp.vocab as i64]),
    ];
    for n in ["embed_norm", "final_norm"] {
        out.push((format!("ctc.transformer.{n}.weight"), vec![d]));
        out.push((format!("ctc.transformer.{n}.bias"), vec![d]));
    }
    let (dk, ff) = (b.d_k() as i64, b.ff_hidden as i64);
    for i in 0..b.n_layers {
        let l = format!("ctc.transformer.layers.{i}");
        for n in ["norm1", "norm2"] {
            out.push((format!("{l}.{n}.weight"), vec![d]));
            out.push((format!("{l}.{n}.bias"), vec![d]));
        }
        out.push((format!("{l}.attn.w_qkv.weight"), vec![d, 3 * d]));
        if b.qkv_bias {
            out.push((format!("{l}.attn.w_qkv.bias"), vec![3 * d]));
        }
        out.push((format!("{l}.attn.out_proj.weight"), vec![d, d]));
        out.push((format!("{l}.attn.out_proj.bias"), vec![d]));
        if b.qk_norm {
            for n in ["q_norm", "k_norm"] {
                out.push((format!("{l}.attn.{n}.weight"), vec![dk]));
                out.push((format!("{l}.attn.{n}.bias"), vec![dk]));
            }
        }
        out.push((format!("{l}.ffn.net.0.weight"), vec![d, ff]));
        out.push((format!("{l}.ffn.net.0.bias"), vec![ff]));
        out.push((format!("{l}.ffn.net.3.weight"), vec![ff, d]));
        out.push((format!("{l}.ffn.net.3.bias"), vec![d]));
    }
    out
}

/// A head window: the frames kept and the frames read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadWindow {
    pub start: usize,
    pub end: usize,
    pub ctx_start: usize,
    pub ctx_end: usize,
}

/// One window when `frames <= core`, else cores of `core` with `left`/`right`
/// context, clipped to the recording.
pub fn head_windows(frames: usize, core: usize, left: usize, right: usize) -> Vec<HeadWindow> {
    if core == 0 || frames <= core {
        return vec![HeadWindow {
            start: 0,
            end: frames,
            ctx_start: 0,
            ctx_end: frames,
        }];
    }
    (0..frames.div_ceil(core))
        .map(|i| {
            let start = i * core;
            let end = (start + core).min(frames);
            HeadWindow {
                start,
                end,
                ctx_start: start.saturating_sub(left),
                ctx_end: (end + right).min(frames),
            }
        })
        .collect()
}

/// Greedy CTC output of per-frame ids: repeats collapsed, blanks dropped.
pub fn collapse(frames: &[u32], blank: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut prev = blank;
    for &id in frames {
        if id != blank && id != prev {
            out.push(id);
        }
        prev = id;
    }
    out
}

pub struct CtcHead {
    hp: CtcHParams,
    weights: Weights,
    bpe: Bpe,
    core: usize,
    left: usize,
    right: usize,
}

impl CtcHead {
    /// `asr_d_model` is the width of the states it will be given; the window
    /// shape is the encoder's own (`pee.online.*`).
    pub fn load(
        path: &Path,
        be: &Backend,
        asr_d_model: usize,
        window: (usize, usize, usize),
    ) -> Result<CtcHead> {
        let info = crate::gguf::read_info(path)?;
        let hp = CtcHParams::from_info(&info).with_context(|| path.display().to_string())?;
        if hp.block.d_model != asr_d_model {
            bail!(
                "ctc.d_model {} is not the encoder's width {asr_d_model}",
                hp.block.d_model
            );
        }
        let text = info
            .str("ctc.tokenizer.spm_model")
            .ok_or_else(|| anyhow!("{}: no ctc.tokenizer.spm_model", path.display()))?;
        let bpe = Bpe::from_base64(text)?;
        if bpe.len() + 1 != hp.vocab {
            bail!(
                "the CTC tokenizer has {} pieces, the classifier {} classes",
                bpe.len(),
                hp.vocab
            );
        }
        let idx = weights::read_index(path)?;
        for (name, ne) in expected_tensors(&hp) {
            let d = idx
                .tensors
                .iter()
                .find(|d| d.name == name)
                .ok_or_else(|| anyhow!("{}: missing tensor {name}", path.display()))?;
            if d.ne != ne {
                bail!("tensor {name} has shape {:?}, expected {ne:?}", d.ne);
            }
        }
        let kept = idx.renamed(|n| n.starts_with("ctc.").then(|| n.to_owned()));
        let weights = Weights::load_files_indexed(
            be.api,
            &[path],
            std::slice::from_ref(&kept),
            be.weight_buft(),
            &LoadOpts::default(),
        )?;
        Ok(CtcHead {
            hp,
            weights,
            bpe,
            core: window.0,
            left: window.1,
            right: window.2,
        })
    }

    pub fn tokenizer(&self) -> &Bpe {
        &self.bpe
    }

    pub fn blank(&self) -> u32 {
        (self.hp.vocab - 1) as u32
    }

    /// The most likely class (blank included) per CTC frame of `states` (`[frames, d_model]`).
    pub fn greedy(&self, be: &Backend, states: &[f32]) -> Result<Vec<u32>> {
        let v = self.hp.vocab;
        let mut out = Vec::new();
        self.for_each_frame(be, states, &mut |probs: &[f32]| {
            let best = probs[..v]
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &p)| if p > b.1 { (i, p) } else { b },
                );
            out.push(best.0 as u32);
        })?;
        Ok(out)
    }

    /// Log-probabilities of the cells of `band`: state `s` is the blank when
    /// even, else token `(s - 1) / 2` of `labels`.
    pub fn emissions(
        &self,
        be: &Backend,
        states: &[f32],
        band: &super::align::Band,
        labels: &[u32],
    ) -> Result<Vec<f32>> {
        let blank = self.blank() as usize;
        let mut out = vec![0f32; band.cells];
        let mut t = 0usize;
        self.for_each_frame(be, states, &mut |probs: &[f32]| {
            if t < band.frames() {
                let at = band.start[t];
                for s in band.lo[t] as usize..=band.hi[t] as usize {
                    let col = if s % 2 == 0 {
                        blank
                    } else {
                        labels[(s - 1) / 2] as usize
                    };
                    out[at + s - band.lo[t] as usize] = probs[col].max(1e-30).ln();
                }
            }
            t += 1;
        })?;
        if t != band.frames() {
            bail!(
                "the CTC head gave {t} frames, the alignment expects {}",
                band.frames()
            );
        }
        Ok(out)
    }

    /// Calls `each` with the class probabilities of every kept CTC frame, in order.
    fn for_each_frame(
        &self,
        be: &Backend,
        states: &[f32],
        each: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        let d = self.hp.block.d_model;
        let up = self.hp.upsampling;
        let v = self.hp.vocab;
        if states.is_empty() || !states.len().is_multiple_of(d) {
            bail!(
                "ctc: {} state values are not whole {d}-wide frames",
                states.len()
            );
        }
        let frames = states.len() / d;
        for w in head_windows(frames, self.core, self.left, self.right) {
            if be.cancelled() {
                bail!("graph compute cancelled");
            }
            let t = w.ctx_end - w.ctx_start;
            let probs = self.window(be, &states[w.ctx_start * d..w.ctx_end * d], t)?;
            let first = (w.start - w.ctx_start) * up;
            let last = (w.end - w.ctx_start) * up;
            for f in first..last {
                each(&probs[f * v..(f + 1) * v]);
            }
        }
        Ok(())
    }

    /// One window of `t` encoder frames: `[vocab, up * t]` probabilities.
    fn window(&self, be: &Backend, states: &[f32], t: usize) -> Result<Vec<f32>> {
        let hp = &self.hp;
        let b = &hp.block;
        let d = b.d_model as i64;
        let t2 = hp.upsampling * t;
        let w = &self.weights;
        let g = Graph::new(be.api, graph_nodes(b.n_layers))?;
        let x = g.input_f32(&[d, t as i64], states, "states");
        let up = g.linear(
            x,
            w.get("ctc.upsample.weight")?,
            Some(w.get("ctc.upsample.bias")?),
        );
        let x2 = g.reshape_2d(up, d, t2 as i64);
        let mut h = layer_norm(
            &g,
            x2,
            w.get("ctc.transformer.embed_norm.weight")?,
            w.get("ctc.transformer.embed_norm.bias")?,
        );
        let pos = positions(&g, t2);
        for i in 0..b.n_layers {
            h = rope_block(&g, w, "ctc.transformer", i, b, h, pos, t2)?;
        }
        let y = layer_norm(
            &g,
            h,
            w.get("ctc.transformer.final_norm.weight")?,
            w.get("ctc.transformer.final_norm.bias")?,
        );
        let h = g.add(x2, g.scale(y, hp.residual_scale));
        let logits = g.linear(
            h,
            w.get("ctc.classifier.weight")?,
            Some(w.get("ctc.classifier.bias")?),
        );
        let probs = g.soft_max_ext(logits, None, 1.0, 0.0);
        g.mark_output(probs);
        g.compute(be)?;
        Ok(g.output_f32(probs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Word-level edit distance (the WER numerator).
    fn word_errors(reference: &str, hypothesis: &str) -> usize {
        let norm = |s: &str| -> Vec<String> {
            s.split_whitespace()
                .map(|w| {
                    w.chars()
                        .filter(|c| c.is_alphanumeric())
                        .flat_map(char::to_lowercase)
                        .collect::<String>()
                })
                .filter(|w| !w.is_empty())
                .collect()
        };
        let (r, h) = (norm(reference), norm(hypothesis));
        let mut d: Vec<usize> = (0..=h.len()).collect();
        for i in 1..=r.len() {
            let mut prev = d[0];
            d[0] = i;
            for j in 1..=h.len() {
                let cur = d[j];
                d[j] = (d[j] + 1)
                    .min(d[j - 1] + 1)
                    .min(prev + usize::from(r[i - 1] != h[j - 1]));
                prev = cur;
            }
        }
        d[h.len()]
    }

    #[test]
    fn word_errors_count_edits() {
        assert_eq!(word_errors("The cat sat.", "the cat sat"), 0);
        assert_eq!(word_errors("a b c d", "a x c"), 2);
        assert_eq!(word_errors("", "a b"), 2);
    }

    /// Greedy WAV transcription with the encoder file alone (no decoder).
    /// Needs `LLMMAN_GGML_DIR`, `LLMMAN_NEMOTRON_ENCODER` (the
    /// `-Encoder-F16.gguf`) and `LLMMAN_NEMOTRON_WAV`; `LLMMAN_NEMOTRON_CPU=1`
    /// hides the GPU, `LLMMAN_NEMOTRON_EXPECT` names another platform's
    /// transcript (at most `LLMMAN_NEMOTRON_TOLERANCE` word errors, default
    /// 2) and `LLMMAN_NEMOTRON_OUT` receives this one.
    #[test]
    fn encoder_and_ctc_head_transcribe_a_wav() {
        let var = |n: &str| std::env::var_os(n);
        let (Some(dir), Some(enc), Some(wav)) = (
            var("LLMMAN_GGML_DIR"),
            var("LLMMAN_NEMOTRON_ENCODER"),
            var("LLMMAN_NEMOTRON_WAV"),
        ) else {
            return;
        };
        let enc = std::path::PathBuf::from(enc);
        let api = Box::leak(Box::new(
            crate::mediagen::ffi::Api::load(std::path::Path::new(&dir)).unwrap(),
        ));
        let info = crate::gguf::read_info(&enc).unwrap();
        let hp = super::super::pee::PeeHParams::from_info(&info).unwrap();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
        let be = Backend::new(
            api,
            var("LLMMAN_NEMOTRON_CPU").is_none(),
            threads,
            graph_nodes(hp.asr.n_layers.max(hp.diar.n_layers)),
        )
        .unwrap();
        let pee = super::super::pee::Pee::load(&enc, &be).unwrap();
        let bytes = std::fs::read(wav).unwrap();
        let samples = super::super::wav::parse(&bytes, bytes.len() + 1).unwrap();
        let t0 = std::time::Instant::now();
        let mel = pee
            .mel_front_end()
            .unwrap()
            .features(&samples, &mut || false)
            .unwrap();
        let t_mel = t0.elapsed();
        let encoded = pee.encode_with(&be, &mel, true).unwrap();
        let t_enc = t0.elapsed();
        let head = CtcHead::load(
            &enc,
            &be,
            hp.asr.d_model,
            (hp.online_len, hp.left_context, hp.right_context),
        )
        .unwrap();
        let states = encoded.states.as_deref().unwrap();
        let ids = collapse(&head.greedy(&be, states).unwrap(), head.blank());
        let text = head.tokenizer().decode(&ids);
        eprintln!(
            "ctc: {} frames, mel {t_mel:.2?}, encoder {:.2?}, head {:.2?}, voice {}",
            encoded.frames,
            t_enc - t_mel,
            t0.elapsed() - t_enc,
            encoded.voice
        );
        eprintln!("ctc transcript: {text}");
        assert!(encoded.voice && !text.trim().is_empty());
        if let Some(out) = var("LLMMAN_NEMOTRON_OUT") {
            std::fs::write(out, &text).unwrap();
        }
        if let Some(expect) = var("LLMMAN_NEMOTRON_EXPECT") {
            let expect = std::fs::read_to_string(expect).unwrap();
            let tol: usize = std::env::var("LLMMAN_NEMOTRON_TOLERANCE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            let errors = word_errors(&expect, &text);
            eprintln!("ctc: {errors} word errors against the expected transcript");
            assert!(errors <= tol, "{errors} word errors: {text}");
        }
    }

    #[test]
    fn short_recordings_are_one_window_and_long_ones_keep_context() {
        assert_eq!(
            head_windows(300, 500, 50, 50),
            vec![HeadWindow {
                start: 0,
                end: 300,
                ctx_start: 0,
                ctx_end: 300
            }]
        );
        assert_eq!(head_windows(500, 500, 50, 50).len(), 1);
        let w = head_windows(1200, 500, 50, 50);
        assert_eq!(w.len(), 3);
        assert_eq!(
            w[0],
            HeadWindow {
                start: 0,
                end: 500,
                ctx_start: 0,
                ctx_end: 550
            }
        );
        assert_eq!(
            w[1],
            HeadWindow {
                start: 500,
                end: 1000,
                ctx_start: 450,
                ctx_end: 1050
            }
        );
        assert_eq!(
            w[2],
            HeadWindow {
                start: 1000,
                end: 1200,
                ctx_start: 950,
                ctx_end: 1200
            }
        );
        assert_eq!(w.iter().map(|w| w.end - w.start).sum::<usize>(), 1200);
        assert_eq!(head_windows(10, 0, 5, 5).len(), 1);
    }

    #[test]
    fn greedy_output_collapses_repeats_and_drops_blanks() {
        assert_eq!(collapse(&[9, 1, 1, 9, 1, 2, 2, 3], 9), vec![1, 1, 2, 3]);
        assert!(collapse(&[9, 9], 9).is_empty());
    }

    #[test]
    fn the_tensor_contract_of_the_released_head() {
        let hp = CtcHParams {
            block: Branch {
                feat_in: 1280,
                d_model: 1280,
                n_heads: 16,
                n_layers: 2,
                ff_hidden: 640,
                subsampling: 1,
                rotary_dims: 40,
                qk_norm: true,
                qkv_bias: false,
                pre_block_norm: true,
            },
            vocab: 23863,
            upsampling: 2,
            residual_scale: 0.1,
        };
        let t = expected_tensors(&hp);
        let get = |n: &str| {
            t.iter()
                .find(|(name, _)| name == n)
                .map(|(_, ne)| ne.clone())
        };
        assert_eq!(get("ctc.upsample.weight"), Some(vec![1280, 2560]));
        assert_eq!(get("ctc.classifier.weight"), Some(vec![1280, 23863]));
        assert_eq!(
            get("ctc.transformer.layers.1.attn.q_norm.bias"),
            Some(vec![80])
        );
        assert_eq!(
            get("ctc.transformer.layers.0.ffn.net.3.weight"),
            Some(vec![640, 1280])
        );
        assert_eq!(get("ctc.transformer.layers.0.attn.w_qkv.bias"), None);
        assert_eq!(t.len(), 8 + 2 * 15);
    }

    #[test]
    fn the_scheduler_holds_the_deepest_graph_of_the_file() {
        use crate::gguf::Value::{Bool, F32, U32};
        let mut info = Info::default();
        let mut set = |k: &str, v| {
            info.metadata.insert(format!("ctc.{k}"), v);
        };
        for k in ["d_model", "ff_hidden", "vocab_size"] {
            set(k, U32(64));
        }
        set("n_heads", U32(4));
        set("rotary_dims", U32(8));
        set("n_layers", U32(64));
        set("upsampling_factor", U32(2));
        set("residual_scale", F32(0.1));
        set("qk_norm", Bool(true));
        set("qkv_bias", Bool(false));
        CtcHParams::from_info(&info).unwrap();
        let mut pee = crate::speech::pee::tests::pinned();
        pee.asr.n_layers = 2;
        pee.diar.n_layers = 2;
        assert_eq!(scheduler_nodes(&info, &pee), graph_nodes(64));
        assert_eq!(scheduler_nodes(&Info::default(), &pee), graph_nodes(2));
    }
}
