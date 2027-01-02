//! The two encoders of the packs, Zipformer2 and Zapformer, over a whole clip
//! (icefall's `full_context`), as one ggml graph. Activations are `[dim, t]`.
use anyhow::{ensure, Result};

use super::{fbank::BINS, Stack, Worker};
use crate::mediagen::{
    backend::{Graph, RowOp},
    ffi::ty,
    ffi::Tensor,
};
use crate::speech::encoder::{attend, rel_shift};

/// Frequencies of the Zapformer's position table.
const FREQS: usize = 64;

pub(super) fn graph_nodes(layers: usize) -> usize {
    2048 + 512 * layers
}

/// The position table of Zipformer2's `CompactRelPositionalEncoding`: one row
/// of `dim` values for each lag `-(t - 1)..t`.
pub(super) fn compact_positions(t: usize, dim: usize) -> Vec<f32> {
    let compress = (dim as f64).sqrt();
    let mut out = Vec::with_capacity((2 * t - 1) * dim);
    for lag in 1 - t as i64..t as i64 {
        let log = ((lag.abs() as f64 + compress) / compress).ln();
        let x = compress * log * lag.signum() as f64;
        let angle = (x / (dim as f64 / std::f64::consts::TAU)).atan();
        for f in 0..dim / 2 {
            let (sin, cos) = (angle * (f + 1) as f64).sin_cos();
            out.extend([cos as f32, sin as f32]);
        }
        if let Some(last) = out.last_mut() {
            *last = 1.;
        }
    }
    out
}

/// The Zapformer's position table: for each lag `-(t - 1)..t`, [`FREQS`]
/// cosines and as many sines, each averaged over its band of frequencies.
pub(super) fn band_positions(t: usize) -> Vec<f32> {
    let low = 0.001f64;
    let step = ((1. + low).ln() - low.ln()) / (FREQS - 1) as f64;
    let freqs: Vec<f64> = (0..FREQS)
        .map(|k| match k {
            0 => 0.,
            k => std::f64::consts::PI * ((low.ln() + step * k as f64).exp() - low),
        })
        .collect();
    let gap = |k: usize| freqs[k + 1] - freqs[k];
    let mut out = Vec::with_capacity((2 * t - 1) * 2 * FREQS);
    for lag in 1 - t as i64..t as i64 {
        let d = lag.abs() as f64;
        let band = |k: usize, wave: fn(f64) -> f64| {
            let (left, right) = (gap(k.max(1) - 1), gap(k.min(FREQS - 2)));
            let at = |f: f64| wave(f * d);
            let sum = (at(freqs[k]) - at(freqs[k] - right)) / right
                + (at(freqs[k]) - at(freqs[k] + left)) / left;
            sum / (d * d * 0.5 * (left + right))
        };
        for k in 0..FREQS {
            out.push(if lag == 0 {
                1.
            } else {
                band(k, f64::cos) as f32
            });
        }
        for k in 0..FREQS {
            out.push((lag.signum() as f64 * if lag == 0 { 0. } else { band(k, f64::sin) }) as f32);
        }
    }
    out
}

/// Swoosh activations: `ln(1 + exp(slope * x - shift)) * gain - 0.08 x - offset`.
struct Swoosh {
    slope: f32,
    shift: f32,
    gain: f32,
    offset: f32,
}

static SWOOSH_L: Swoosh = swoosh([1., 4., 1., 0.035]);
static SWOOSH_R: Swoosh = swoosh([1., 1., 1., 0.313_261_7]);
static SWASH: Swoosh = swoosh([4., 1., 0.25, 0.078_315_42]);

const fn swoosh([slope, shift, gain, offset]: [f32; 4]) -> Swoosh {
    Swoosh {
        slope,
        shift,
        gain,
        offset,
    }
}

impl RowOp for Swoosh {
    fn run(&self, x: &[f32], out: &mut [f32]) {
        for (out, &x) in out.iter_mut().zip(x) {
            let soft = softplus(self.slope * x - self.shift);
            *out = soft * self.gain - 0.08 * x - self.offset;
        }
    }
}

/// `ln(1 + exp(x))` within 3e-7, without a branch or a call so that it runs
/// on whole vectors, unlike ggml's.
#[inline(always)]
pub(super) fn softplus(x: f32) -> f32 {
    /// Adding this leaves the nearest integer in the lowest bits.
    const ROUND: f32 = 12_582_912.;
    const EXP: [f32; 6] = [
        1.,
        1.,
        0.499_988_7,
        0.166_665_05,
        0.041_917_507,
        0.008_369_148,
    ];
    const LN_1P: [f32; 9] = [
        0.,
        0.999_999_8,
        -0.499_971_75,
        0.332_719_3,
        -0.244_747_74,
        0.176_874_77,
        -0.106_850_03,
        0.043_493_9,
        -0.008_371_153,
    ];
    let poly = |c: &[f32], x: f32| c.iter().rev().fold(0., |sum, c| sum * x + c);
    // ln(1 + exp(x)) = max(x, 0) + ln(1 + exp(-|x|))
    let a = (-x.abs()).max(-87.);
    let n = a * std::f32::consts::LOG2_E + ROUND;
    let power = f32::from_bits((n.to_bits() << 23).wrapping_add(1f32.to_bits()));
    let e = power * poly(&EXP, a - (n - ROUND) * std::f32::consts::LN_2);
    x.max(0.) + poly(&LN_1P, e)
}

/// Rows `n` to `n + len` of every frame.
fn part<'g>(g: &'g Graph<'g>, x: Tensor<'g>, n: i64, len: i64) -> Tensor<'g> {
    let nb = x.strides();
    g.view_2d(x, len, x.shape()[1], nb[1], n as usize * nb[0])
}

/// `x[index]` over the frames.
fn frames<'g>(g: &'g Graph<'g>, x: Tensor<'g>, index: impl Iterator<Item = i64>) -> Tensor<'g> {
    let index: Vec<i32> = index.map(|i| i as i32).collect();
    g.get_rows(x, g.input_i32(&[index.len() as i64], &index, "frames"))
}

/// `[channel, frequency, time]` as one `[frequency, time]` plane per channel.
fn planes<'g>(g: &'g Graph<'g>, x: Tensor<'g>) -> Tensor<'g> {
    g.cont(g.permute(x, 2, 0, 1, 3))
}

/// Attention weights `[t, t, heads]` from queries, keys and position queries
/// side by side and the projected position table.
fn attention_weights<'g>(
    g: &'g Graph<'g>,
    qkp: Tensor<'g>,
    pos: Tensor<'g>,
    s: &Stack,
    scale: f32,
) -> Tensor<'g> {
    let (t, h, nb) = (qkp.shape()[1], s.heads, qkp.strides());
    let heads = |at: i64, d: i64| {
        let v = g.view_3d(qkp, d, h, t, d as usize * nb[0], nb[1], at as usize * nb[0]);
        g.cont(g.permute(v, 0, 2, 1, 3))
    };
    let q = heads(0, s.query);
    let q = if scale == 1. { q } else { g.scale(q, scale) };
    let content = g.mul_mat(heads(h * s.query, s.query), q);
    // The position queries are so short that whole rows of lags add up faster.
    let across = |x| g.cont(g.permute(x, 1, 2, 0, 3));
    let p = g.view_3d(
        qkp,
        s.pos,
        h,
        t,
        s.pos as usize * nb[0],
        nb[1],
        (2 * h * s.query) as usize * nb[0],
    );
    let pos = g.out_prod(across(g.reshape_3d(pos, s.pos, h, 2 * t - 1)), across(p));
    g.soft_max_ext(g.add(content, rel_shift(g, pos)), None, 1., 0.)
}

impl Worker {
    /// The encoder's output for `mel`, already projected for the joiner.
    pub(super) fn encode(&self, mel: &[f32], language: usize) -> Result<Vec<f32>> {
        let cfg = &*self.cfg;
        let g = &Graph::new(self.be.api, self.be.max_nodes())?;
        let mut x = self.embed(g, mel)?;
        let dim = x.shape()[0];
        x = g.add(x, self.language_row(g, "lang_embed.weight", dim, language)?);
        x = match cfg.zap {
            Some(out) => self.zapformer(g, x, out)?,
            None => self.zipformer(g, x)?,
        };
        let out = self.linear_to(g, x, "joiner.encoder_proj", cfg.joiner as i64)?;
        g.mark_output(out);
        g.compute(&self.be)?;
        Ok(g.output_f32(out))
    }

    /// Subsamples the features by two and maps each frame onto the first stack.
    fn embed<'g>(&'g self, g: &'g Graph<'g>, mel: &[f32]) -> Result<Tensor<'g>> {
        let p = "encoder_embed";
        let (names, act) = match self.cfg.zap {
            Some(_) => ([0, 3, 5], &SWASH),
            None => ([0, 4, 7], &SWOOSH_R),
        };
        let bins = BINS as i64;
        let mut shape = [1, bins, mel.len() as i64 / bins];
        let mut x = g.input_f32(&shape, mel, "features");
        // (frequency, time) strides; only the first pads, in frequency.
        for (name, [sf, st, pad]) in names.into_iter().zip([[1, 1, 1], [2, 2, 0], [2, 1, 0]]) {
            // Only the shape of this kernel counts.
            let kernel = vec![0.; 9 * shape[0] as usize];
            let kernel = g.input_f32(&[3, 3, shape[0]], &kernel, "kernel");
            let patches = g.im2col(kernel, planes(g, x), sf, st, pad, 0, 1, 1, true, ty::F32);
            let [n, f, t, _] = patches.shape();
            let y = g.reshape_2d(patches, n, f * t);
            let y = g.map_rows(self.linear(g, y, &format!("{p}.conv.{name}"))?, act);
            shape = [y.shape()[0], f, t];
            x = g.reshape_3d(y, shape[0], f, t);
        }
        let [c, f, t] = shape;
        let name = format!("{p}.convnext.depthwise_conv");
        let y = self.depthwise(g, x, &name, [7, 7], 3)?;
        let y = g.add(y, self.param(g, &format!("{name}.bias"), &[c])?);
        let y = g.reshape_2d(y, c, f * t);
        let y = self.linear(g, y, &format!("{p}.convnext.pointwise_conv1"))?;
        let act = if self.cfg.zap.is_some() {
            act
        } else {
            &SWOOSH_L
        };
        let y = g.map_rows(y, act);
        let y = self.linear_to(g, y, &format!("{p}.convnext.pointwise_conv2"), c)?;
        let x = g.add(x, g.reshape_3d(y, c, f, t));
        let x = g.cont(g.permute(x, 1, 0, 2, 3));
        let x = self.linear(g, g.reshape_2d(x, f * c, t), &format!("{p}.out"))?;
        match self.cfg.zap {
            Some(_) => Ok(g.scale(x, 0.15)),
            None => self.bias_norm(g, x, &format!("{p}.out_norm")),
        }
    }

    fn zipformer<'g>(&'g self, g: &'g Graph<'g>, mut x: Tensor<'g>) -> Result<Tensor<'g>> {
        let t = x.shape()[1];
        let mut outputs: Vec<Tensor<'g>> = Vec::new();
        for (i, s) in self.cfg.stacks.iter().enumerate() {
            let p = format!("encoder.encoders.{i}");
            let d = x.shape()[0];
            if d > s.dim {
                x = g.cont(part(g, x, 0, s.dim));
            } else if d < s.dim {
                x = g.pad(x, (s.dim - d) as i32, 0, 0, 0);
            }
            let orig = x;
            let mut layers = format!("{p}.layers");
            if s.down > 1 {
                x = self.downsample(g, x, s.down, &format!("{p}.downsample.bias"))?;
                layers = format!("{p}.encoder.layers");
            }
            let t_down = x.shape()[1];
            let table = compact_positions(t_down as usize, self.cfg.pos_dim);
            let pos = [self.cfg.pos_dim as i64, 2 * t_down - 1];
            let pos = g.input_f32(&pos, &table, "positions");
            for l in 0..s.layers {
                x = self.zip_layer(g, x, &format!("{layers}.{l}"), s, pos)?;
            }
            if s.down > 1 {
                x = frames(g, x, (0..t).map(|i| i / s.down));
                x = self.bypass(g, orig, x, &format!("{p}.out_combiner.bypass_scale"))?;
            }
            outputs.push(x);
        }
        // Channels the last stack lacks come from the latest wider one.
        for &o in outputs.iter().rev() {
            let (d, wide) = (x.shape()[0], o.shape()[0]);
            if wide > d {
                x = g.concat(x, g.cont(part(g, o, d, wide - d)), 0);
            }
        }
        self.downsample(g, x, 2, "encoder.downsample_output.bias")
    }

    /// Every `n` frames as one, weighted by the softmax of `bias`.
    fn downsample<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        n: i64,
        bias: &str,
    ) -> Result<Tensor<'g>> {
        let [d, t, _, _] = x.shape();
        let out = (t + n - 1) / n;
        let x = frames(g, x, (0..out * n).map(|i| i.min(t - 1)));
        let x = g.cont(g.permute(g.reshape_3d(x, d, n, out), 1, 0, 2, 3));
        let weights = g.soft_max_ext(self.param(g, bias, &[n])?, None, 1., 0.);
        Ok(g.reshape_2d(g.mul_mat(weights, x), d, out))
    }

    fn bypass<'g>(
        &'g self,
        g: &'g Graph<'g>,
        orig: Tensor<'g>,
        x: Tensor<'g>,
        scale: &str,
    ) -> Result<Tensor<'g>> {
        let scale = self.param(g, scale, &[x.shape()[0]])?;
        Ok(g.add(orig, g.mul(g.sub(x, orig), scale)))
    }

    /// `x * exp(log_scale) / rms(x - bias)`.
    fn bias_norm<'g>(&'g self, g: &'g Graph<'g>, x: Tensor<'g>, p: &str) -> Result<Tensor<'g>> {
        let bias = self.param(g, &format!("{p}.bias"), &[x.shape()[0]])?;
        let rms = g.sqrt(g.mean(g.sqr(g.sub(x, bias))));
        let scale = self.scalar(&format!("{p}.log_scale"))?.exp();
        Ok(g.scale(g.div(x, rms), scale))
    }

    fn zip_layer<'g>(
        &'g self,
        g: &'g Graph<'g>,
        orig: Tensor<'g>,
        p: &str,
        s: &Stack,
        pos: Tensor<'g>,
    ) -> Result<Tensor<'g>> {
        let d = s.dim;
        let linear = |x, name: &str| self.linear(g, x, &format!("{p}.{name}"));
        let output = |x, name: &str| self.linear_to(g, x, &format!("{p}.{name}.out_proj"), d);
        let input = |x, name: &str, n| self.linear_to(g, x, &format!("{p}.{name}.in_proj"), n);
        let feed_forward = |x, name: &str| {
            let h = linear(x, &format!("{name}.in_proj"))?;
            Ok::<_, anyhow::Error>(g.add(x, output(g.map_rows(h, &SWOOSH_L), name)?))
        };
        let attention = |x, name: &str, probs| {
            let v = input(x, name, s.heads * s.value)?;
            Ok::<_, anyhow::Error>(g.add(x, output(attend(g, probs, v, s.heads), name)?))
        };

        let qkp = input(orig, "self_attn_weights", s.heads * (2 * s.query + s.pos))?;
        let table = self.matrix(
            &format!("{p}.self_attn_weights.linear_pos.weight"),
            pos.shape()[0],
        )?;
        ensure!(table.shape()[1] == s.heads * s.pos, "invalid {p} positions");
        let probs = attention_weights(g, qkp, g.mul_mat(table, pos), s, 1.);

        let mut x = feed_forward(orig, "feed_forward1")?;
        let c = 3 * d / 4;
        let h = input(x, "nonlin_attention", 3 * c)?;
        let gate = g.tanh(g.cont(part(g, h, 0, c)));
        let v = g.mul(part(g, h, c, c), gate);
        let t = x.shape()[1];
        let first = g.view_2d(probs, t, t, probs.strides()[1], 0);
        let v = g.mul(attend(g, first, v, 1), part(g, h, 2 * c, c));
        x = g.add(x, output(v, "nonlin_attention")?);
        x = attention(x, "self_attn1", probs)?;
        x = self.zip_conv(g, x, &format!("{p}.conv_module1"), s)?;
        x = feed_forward(x, "feed_forward2")?;
        x = self.bypass(g, orig, x, &format!("{p}.bypass_mid.bypass_scale"))?;
        x = attention(x, "self_attn2", probs)?;
        x = self.zip_conv(g, x, &format!("{p}.conv_module2"), s)?;
        x = feed_forward(x, "feed_forward3")?;
        x = self.bias_norm(g, x, &format!("{p}.norm"))?;
        self.bypass(g, orig, x, &format!("{p}.bypass.bypass_scale"))
    }

    /// Each channel of `x`, `[channels, width, time]`, through its own kernel,
    /// whose output for a frame starts `before` frames earlier.
    fn depthwise<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        p: &str,
        [w, t]: [i64; 2],
        before: i64,
    ) -> Result<Tensor<'g>> {
        let c = x.shape()[0];
        let kernel = self.param(g, &format!("{p}.weight"), &[w * t, c])?;
        let kernel = g.reshape_3d(g.cont(g.transpose(kernel)), c, w, t);
        Ok(g.depthwise(x, kernel, before as usize))
    }

    /// The conv module with icefall's `ChunkCausalDepthwiseConv1d`, the whole
    /// clip being one chunk.
    fn zip_conv<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        p: &str,
        s: &Stack,
    ) -> Result<Tensor<'g>> {
        let (d, t, k, half) = (s.dim, x.shape()[1], s.kernel, s.kernel / 2);
        let h = self.glu(g, x, &format!("{p}.in_proj"))?;
        let h = g.reshape_3d(h, d, 1, t);
        let p = format!("{p}.depthwise_conv");
        let conv = |name: &str, taps: i64| {
            let name = format!("{p}.{name}");
            let y = self.depthwise(g, h, &name, [1, taps], half)?;
            let bias = self.param(g, &format!("{name}.bias"), &[d])?;
            Ok::<_, anyhow::Error>(g.add(g.reshape_2d(y, d, t), bias))
        };
        let causal = conv("causal_conv", half + 1)?;
        let chunk = conv("chunkwise_conv", k)?;
        // The first and the last frames have a scale of their own.
        let edges = self.param(g, &format!("{p}.chunkwise_conv_scale"), &[k, d, 2])?;
        let (n, nb) = (t.min(k), edges.strides());
        let edge = |at: usize| g.cont(g.transpose(g.view_2d(edges, n, d, nb[1], at)));
        let rest = (t - n) as i32;
        let left = g.pad(edge(0), 0, rest, 0, 0);
        let right = edge(nb[2] + (k - n) as usize * nb[0]);
        let right = g.pad_ext(right, 0, 0, rest, 0, 0, 0, 0, 0);
        let chunk = g.add(chunk, g.mul(chunk, g.add(left, right)));
        let h = g.map_rows(g.add(causal, chunk), &SWOOSH_R);
        let p = p.trim_end_matches(".depthwise_conv");
        Ok(g.add(x, self.linear_to(g, h, &format!("{p}.out_proj"), d)?))
    }

    /// A projection to twice the width, one half gating the other.
    fn glu<'g>(&'g self, g: &'g Graph<'g>, x: Tensor<'g>, p: &str) -> Result<Tensor<'g>> {
        let d = x.shape()[0];
        let h = self.linear_to(g, x, p, 2 * d)?;
        Ok(g.mul(part(g, h, 0, d), g.sigmoid(g.cont(part(g, h, d, d)))))
    }

    fn zapformer<'g>(&'g self, g: &'g Graph<'g>, x: Tensor<'g>, out: i64) -> Result<Tensor<'g>> {
        let [d0, frames_in, _, _] = x.shape();
        let most = self.cfg.stacks.iter().map(|s| s.down).max().unwrap_or(1);
        let t = (frames_in + most - 1) / most * most;
        let mut full = frames(g, x, (0..t).map(|i| i.min(frames_in - 1)));
        for (i, s) in self.cfg.stacks.iter().enumerate() {
            let p = format!("encoder.encoders.{i}");
            let (wide, t_down) = (d0 * s.down, t / s.down);
            let proj = self.param(g, &format!("{p}.proj.weight"), &[wide, s.dim])?;
            let scales = self.floats(&format!("{p}.residual_scales"), s.layers + 1)?;
            let mut x = g.mul_mat(proj, g.reshape_2d(full, wide, t_down));
            let mut residual = g.scale(x, scales[0]);
            x = g.scale(x, self.scalar(&format!("{p}.input_scale"))?);
            let table = band_positions(t_down as usize);
            let pos = [2 * FREQS as i64, 2 * t_down - 1];
            let pos = g.input_f32(&pos, &table, "positions");
            let counts: Vec<f32> = (1..=t_down).map(|n| n as f32).collect();
            let counts = g.input_f32(&[t_down], &counts, "counts");
            for l in 0..s.layers {
                x = self.zap_layer(g, x, &format!("{p}.layers.{l}"), s, [pos, counts])?;
                residual = g.add(residual, g.scale(x, scales[l + 1]));
            }
            let back = g.mul_mat(g.cont(g.transpose(proj)), residual);
            full = g.add(full, g.reshape_2d(back, d0, t));
        }
        let x = g.reshape_2d(full, d0 * out, t / out);
        let x = g.view_2d(x, d0 * out, (frames_in + out - 1) / out, x.strides()[1], 0);
        self.rms_norm(g, x, "encoder.out_norm")
    }

    fn rms_norm<'g>(&'g self, g: &'g Graph<'g>, x: Tensor<'g>, p: &str) -> Result<Tensor<'g>> {
        let eps = self.scalar(&format!("{p}.eps"))?;
        let scale = self.scalar(&format!("{p}.scale"))?;
        Ok(g.scale(g.rms_norm(x, (eps * eps).max(1e-12)), scale))
    }

    /// The mean of all frames up to each one, times a weight per channel.
    fn running_mean<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        counts: Tensor<'g>,
        p: &str,
    ) -> Result<Tensor<'g>> {
        let weights = self.param(g, &format!("{p}.weighted_mean.weights"), &[x.shape()[0]])?;
        let sum = g.cumsum(g.cont(g.transpose(x)));
        Ok(g.mul(g.cont(g.transpose(g.div(sum, counts))), weights))
    }

    fn zap_layer<'g>(
        &'g self,
        g: &'g Graph<'g>,
        orig: Tensor<'g>,
        p: &str,
        s: &Stack,
        [pos, counts]: [Tensor<'g>; 2],
    ) -> Result<Tensor<'g>> {
        let d = s.dim;
        let feed_forward = |x, name: &str| {
            let h = self.linear(g, x, &format!("{p}.{name}.in_proj"))?;
            let h = self.linear_to(g, g.silu(h), &format!("{p}.{name}.out_proj"), d)?;
            Ok::<_, anyhow::Error>(g.add(x, h))
        };
        let mut x = feed_forward(orig, "feed_forward1")?;

        let a = format!("{p}.self_attn");
        let h = self.rms_norm(g, orig, &format!("{a}.in_norm"))?;
        let qkp = s.heads * (2 * s.query + s.pos);
        let qkp = self.linear_to(g, h, &format!("{a}.qkp_in_proj"), qkp)?;
        let table = [pos.shape()[0], s.heads * s.pos];
        let table = self.param(g, &format!("{a}.rel_pos.weight"), &table)?;
        let scale = 1. / (s.query as f32).sqrt();
        let probs = attention_weights(g, qkp, g.mul_mat(table, pos), s, scale);
        let n = s.heads * s.value;
        let h = self.linear_to(g, x, &format!("{a}.vg_in_proj"), 3 * n)?;
        let gate = |i| g.sigmoid(g.cont(part(g, h, i * n, n)));
        let v = g.mul(part(g, h, 0, n), gate(1));
        let mean = self.running_mean(g, v, counts, &a)?;
        let h = g.mul(g.add(attend(g, probs, v, s.heads), mean), gate(2));
        x = g.add(x, self.linear_to(g, h, &format!("{a}.out_proj"), d)?);

        if s.kernel > 0 {
            let c = format!("{p}.conv_module");
            let h = self.linear_to(g, g.scale(x, 3.), &format!("{c}.in_proj"), 2 * d)?;
            let v = g.cont(part(g, h, 0, d));
            let name = format!("{c}.depthwise_conv");
            let y = g.reshape_3d(v, d, 1, x.shape()[1]);
            let y = self.depthwise(g, y, &name, [1, s.kernel], s.kernel - 1)?;
            let y = g.add(
                g.reshape_2d(y, d, x.shape()[1]),
                self.running_mean(g, v, counts, &c)?,
            );
            let y = g.silu(g.mul(y, g.sigmoid(g.cont(part(g, h, d, d)))));
            x = g.add(x, self.linear_to(g, y, &format!("{c}.out_proj"), d)?);
            x = feed_forward(x, "feed_forward2")?;
        }
        x = g.add(orig, g.scale(g.sub(x, orig), 0.25));

        // The norm divides by the rms of all frames so far, and of a ballast.
        let norm = |name: &str| self.scalar(&format!("{p}.norm.{name}"));
        let ballast = 100. * norm("ballast_frames")?.abs();
        let sum = g.cumsum(g.cont(g.transpose(g.mean(g.sqr(x)))));
        let sum = g.scale_bias(sum, 1., ballast * norm("ballast_rms")?.powi(2));
        let ratio = g.div(
            g.scale_bias(counts, 1., ballast),
            g.clamp(sum, 1e-12, f32::MAX),
        );
        let gain = g.scale_bias(g.sqrt(ratio), norm("scale")?, norm("offset")?);
        let x = g.mul(x, g.reshape_2d(gain, 1, x.shape()[1]));
        Ok(g.clamp(x, -5., 5.))
    }

    /// The matrix `name` taking vectors of `input` values.
    pub(super) fn matrix(&self, name: &str, input: i64) -> Result<Tensor<'_>> {
        let packed = self.packed.as_ref().filter(|p| p.has(name));
        let w = packed.unwrap_or(&self.weights).get(name)?;
        ensure!(
            w.shape()[0] == input
                && w.shape()[2] == 1
                && matches!(w.dtype(), ty::F32 | ty::Q8_0 | ty::Q4_0),
            "{name} has shape {:?}, expected {input} values a row",
            w.shape()
        );
        Ok(w)
    }

    /// The row for `language` of the matrix `name`, `dim` values.
    pub(super) fn language_row<'g>(
        &'g self,
        g: &'g Graph<'g>,
        name: &str,
        dim: i64,
        language: usize,
    ) -> Result<Tensor<'g>> {
        let table = self.matrix(name, dim)?;
        ensure!((language as i64) < table.shape()[1], "{name} is too small");
        Ok(g.get_rows(table, g.input_i32(&[1], &[language as i32], "language")))
    }

    /// The tensor `name` in F32, as the shape `ne`.
    pub(super) fn param<'g>(
        &'g self,
        g: &'g Graph<'g>,
        name: &str,
        ne: &[i64],
    ) -> Result<Tensor<'g>> {
        let w = self.weights.get(name)?;
        ensure!(
            w.shape().iter().product::<i64>() == ne.iter().product::<i64>(),
            "{name} has shape {:?}, expected {ne:?}",
            w.shape()
        );
        let w = match w.dtype() {
            ty::F32 => w,
            _ => frames(g, w, 0..w.shape()[1]),
        };
        let at = |i| ne.get(i).copied().unwrap_or(1);
        Ok(g.reshape_4d(w, at(0), at(1), at(2), at(3)))
    }

    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let values = self.weights.read_f32(name)?;
        ensure!(values.len() == n, "{name} has {} values", values.len());
        Ok(values)
    }

    pub(super) fn scalar(&self, name: &str) -> Result<f32> {
        Ok(self.floats(name, 1)?[0])
    }

    pub(super) fn linear<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        p: &str,
    ) -> Result<Tensor<'g>> {
        let w = self.matrix(&format!("{p}.weight"), x.shape()[0])?;
        let bias = format!("{p}.bias");
        let bias = match self.weights.has(&bias) {
            true => Some(self.param(g, &bias, &[w.shape()[1]])?),
            false => None,
        };
        Ok(g.linear(x, w, bias))
    }

    /// [`Worker::linear`] to exactly `out` values.
    pub(super) fn linear_to<'g>(
        &'g self,
        g: &'g Graph<'g>,
        x: Tensor<'g>,
        p: &str,
        out: i64,
    ) -> Result<Tensor<'g>> {
        let y = self.linear(g, x, p)?;
        ensure!(y.shape()[0] == out, "{p} does not give {out} values");
        Ok(y)
    }
}
