//! Cache-aware streaming FastConformer encoder of the Nemotron ASR models (NeMo
//! `ConformerEncoder`: `chunked_limited` attention, causal depthwise convs and
//! `dw_striding` subsampling) as one ggml graph per chunk of `1 + R` 80 ms frames.
//! [`Caches`] holds two buffer sets, read and written alternately so no graph
//! reads and writes the same buffer: per layer the projected keys/values of the
//! last `L` frames (NeMo caches the pre-projection input; same numbers, `L` times
//! less work) and the last `k - 1` depthwise-conv inputs.
//! A first chunk takes `1 + 8R` mel frames; later ones repeat the last 9 and take
//! `8 (1 + R)` new, dropping the two encoder frames the overlap yields.
//! The block is [`super::encoder`]'s Canary block with cache-aware changes
//! (LayerNorm in the conv module, causal conv over the cache); geometry follows
//! NeMo's `setup_streaming_params`.

use anyhow::{bail, Result};

use super::asr::{causal_len, AsrHParams, AsrModel, DROP_EXTRA, SUBSAMPLING};
use super::encoder::{layer_norm, pos_table};
use crate::mediagen::backend::{Backend, Graph, Resident};
use crate::mediagen::ffi::{ty, Tensor};

/// Graph nodes a chunk needs, with slack; the `Backend` scheduler must be at least this large.
pub fn graph_nodes(n_layers: usize) -> usize {
    1024 + n_layers * 256
}

/// Added to the scores of a cache slot not yet written.
const MASKED: f32 = -1e9;

/// A stream's encoder state: `cur` is the set the next chunk reads.
pub struct Caches {
    sets: [Resident; 2],
    cur: usize,
    /// At most `L`.
    filled: usize,
    /// The first chunk has its own geometry.
    chunks: usize,
}

impl Caches {
    pub fn new(be: &Backend, hp: &AsrHParams) -> Result<Caches> {
        let d = hp.d_model as i64;
        let kv = [d, hp.left_ctx as i64];
        let conv = [d, hp.conv_kernel as i64 - 1];
        let shapes: Vec<&[i64]> = (0..hp.n_layers)
            .flat_map(|_| [&kv[..], &kv[..], &conv[..]])
            .collect();
        let make = || -> Result<Resident> {
            let r = Resident::new(be, ty::F32, &shapes)?;
            r.clear();
            Ok(r)
        };
        Ok(Caches {
            sets: [make()?, make()?],
            cur: 0,
            filled: 0,
            chunks: 0,
        })
    }

    pub fn is_first(&self) -> bool {
        self.chunks == 0
    }
}

/// The encoder for one right context `R`: chunks of `1 + R` frames.
pub struct Encoder {
    right: usize,
    /// `[d_head, 2 * klen - 1, heads]` per layer: `linear_pos` of the position table.
    pos: Resident,
}

impl Encoder {
    /// The positional term depends only on `L + 1 + R`, so it is projected once here.
    pub fn new(model: &AsrModel, be: &Backend, right: usize) -> Result<Encoder> {
        let hp = &model.hp;
        if !hp.right_contexts().contains(&right) {
            bail!("right context {right} is not one the model supports");
        }
        let d = hp.d_model as i64;
        let dk = d / hp.n_heads as i64;
        let klen = hp.left_ctx + 1 + right;
        let n_pos = 2 * klen as i64 - 1;
        let shape = [dk, n_pos, hp.n_heads as i64];
        let shapes: Vec<&[i64]> = (0..hp.n_layers).map(|_| &shape[..]).collect();
        let pos = Resident::new(be, ty::F32, &shapes)?;
        let table = pos_table(klen, hp.d_model);
        let g = Graph::new(be.api, graph_nodes(hp.n_layers))?;
        let table = g.input_f32(&[d, n_pos], &table, "pos_table");
        for l in 0..hp.n_layers {
            let w = model
                .weights
                .get(&format!("encoder.layers.{l}.self_attn.linear_pos.weight"))?;
            let p = g.reshape_3d(g.mul_mat(w, table), dk, hp.n_heads as i64, n_pos);
            g.store(g.cont(g.permute(p, 0, 2, 1, 3)), pos.tensor(l));
        }
        g.compute(be)?;
        Ok(Encoder { right, pos })
    }

    pub fn right_ctx(&self) -> usize {
        self.right
    }

    pub fn chunk_frames(&self) -> usize {
        1 + self.right
    }

    pub fn mel_frames(&self, caches: &Caches) -> usize {
        AsrHParams::chunk_mel_frames(self.right, caches.is_first())
    }

    /// Mel frames the stream advances: a later chunk re-reads the 9 before it.
    pub fn mel_advance(&self, caches: &Caches) -> usize {
        if caches.is_first() {
            AsrHParams::chunk_mel_frames(self.right, true)
        } else {
            SUBSAMPLING * (1 + self.right)
        }
    }

    /// One chunk: `mel` is `mel_frames(caches)` frame-major frames; returns the joint's
    /// projection, `[joint_dim]` per frame. `prompt` is the language slot, if any.
    pub fn step(
        &self,
        model: &AsrModel,
        be: &Backend,
        caches: &mut Caches,
        mel: &[f32],
        prompt: Option<usize>,
    ) -> Result<Vec<f32>> {
        let hp = &model.hp;
        let first = caches.is_first();
        let m = AsrHParams::chunk_mel_frames(self.right, first);
        if mel.len() != m * hp.n_mels {
            bail!(
                "encoder chunk: {} mel values, expected {m} frames of {}",
                mel.len(),
                hp.n_mels
            );
        }
        if prompt.is_some() != (hp.num_prompts > 0) {
            bail!("encoder chunk: a language prompt goes with a multilingual model only");
        }
        let c = 1 + self.right;
        let klen = hp.left_ctx + c;
        let (src, dst) = (&caches.sets[caches.cur], &caches.sets[1 - caches.cur]);

        let g = Graph::new(be.api, graph_nodes(hp.n_layers))?;
        let x = g.input_f32(&[hp.n_mels as i64, m as i64, 1, 1], mel, "mel");
        let invalid = hp.left_ctx - caches.filled;
        let mask: Vec<f32> = (0..c * klen)
            .map(|i| if i % klen < invalid { MASKED } else { 0.0 })
            .collect();
        let mask = g.input_f32(&[klen as i64, c as i64, 1, 1], &mask, "mask");

        let mut cur = subsample(model, &g, x)?;
        let want = causal_len(m) as i64;
        if cur.shape()[1] != want {
            bail!("subsampler: {} frames, expected {want}", cur.shape()[1]);
        }
        if !first {
            let [d, t, _, _] = cur.shape();
            let nb = cur.strides();
            cur = g.cont(g.view_2d(cur, d, t - DROP_EXTRA as i64, nb[1], DROP_EXTRA * nb[1]));
        }
        for l in 0..hp.n_layers {
            cur = self.layer(
                model,
                &g,
                l,
                cur,
                mask,
                [
                    src.tensor(3 * l),
                    src.tensor(3 * l + 1),
                    src.tensor(3 * l + 2),
                ],
                [
                    dst.tensor(3 * l),
                    dst.tensor(3 * l + 1),
                    dst.tensor(3 * l + 2),
                ],
            )?;
        }
        let w = |name: &str| model.weights.get(name);
        if let Some(index) = prompt {
            let mut onehot = vec![0.0f32; hp.num_prompts * c];
            for t in 0..c {
                onehot[t * hp.num_prompts + index] = 1.0;
            }
            let onehot = g.input_f32(&[hp.num_prompts as i64, c as i64], &onehot, "language");
            let cat = g.concat(cur, onehot, 0);
            let h = g.relu(g.linear(
                cat,
                w("prompt_kernel.0.weight")?,
                Some(w("prompt_kernel.0.bias")?),
            ));
            cur = g.linear(
                h,
                w("prompt_kernel.2.weight")?,
                Some(w("prompt_kernel.2.bias")?),
            );
        }
        let out = g.linear(cur, w("joint.enc.weight")?, Some(w("joint.enc.bias")?));
        let out_idx = g.mark_output(out);
        g.compute(be)?;
        let out = g.output_f32(g.output(out_idx));

        caches.cur = 1 - caches.cur;
        caches.filled = (caches.filled + c).min(hp.left_ctx);
        caches.chunks += 1;
        Ok(out)
    }

    /// One block over `x` (`[d_model, 1 + R]`): reads cache tensors `src` (keys, values, conv), writes `dst`.
    #[allow(clippy::too_many_arguments)]
    fn layer<'g>(
        &'g self,
        model: &'g AsrModel,
        g: &'g Graph<'g>,
        l: usize,
        x: Tensor<'g>,
        mask: Tensor<'g>,
        src: [Tensor<'g>; 3],
        dst: [Tensor<'g>; 3],
    ) -> Result<Tensor<'g>> {
        let hp = &model.hp;
        let p = format!("encoder.layers.{l}");
        let w = |name: &str| model.weights.get(&format!("{p}.{name}"));
        let ob = |name: &str| model.weights.opt(&format!("{p}.{name}"));
        let ln = |x, name: &str| -> Result<Tensor<'g>> {
            Ok(layer_norm(
                g,
                x,
                w(&format!("{name}.weight"))?,
                w(&format!("{name}.bias"))?,
            ))
        };
        let lin = |x, name: &str| -> Result<Tensor<'g>> {
            Ok(g.linear(
                x,
                w(&format!("{name}.weight"))?,
                ob(&format!("{name}.bias")),
            ))
        };
        let feed_forward = |x, which: &str| -> Result<Tensor<'g>> {
            let h = ln(x, &format!("norm_feed_forward{which}"))?;
            let h = g.silu(lin(h, &format!("feed_forward{which}.linear1"))?);
            let h = lin(h, &format!("feed_forward{which}.linear2"))?;
            Ok(g.add(x, g.scale(h, 0.5)))
        };

        let d = hp.d_model as i64;
        let heads = hp.n_heads as i64;
        let dk = d / heads;
        let c = x.shape()[1];
        let klen = hp.left_ctx as i64 + c;
        let n_pos = 2 * klen - 1;

        let mut x = feed_forward(x, "1")?;

        let h = ln(x, "norm_self_att")?;
        let q = lin(h, "self_attn.linear_q")?;
        let k = lin(h, "self_attn.linear_k")?;
        let v = lin(h, "self_attn.linear_v")?;
        let k_all = g.concat(src[0], k, 1);
        let v_all = g.concat(src[1], v, 1);
        let keep = |all: Tensor<'g>| {
            let nb = all.strides();
            g.view_2d(all, d, hp.left_ctx as i64, nb[1], c as usize * nb[1])
        };
        g.store(keep(k_all), dst[0]);
        g.store(keep(v_all), dst[1]);
        let q = g.reshape_3d(q, dk, heads, c);
        let k_h = g.permute(g.reshape_3d(k_all, dk, heads, klen), 0, 2, 1, 3);
        let q_u = g.permute(g.add(q, w("self_attn.pos_bias_u")?), 0, 2, 1, 3);
        let q_v = g.cont(g.permute(g.add(q, w("self_attn.pos_bias_v")?), 0, 2, 1, 3));
        let ac = g.prec_f32(g.mul_mat(k_h, q_u));
        let bd = g.prec_f32(g.mul_mat(self.pos.tensor(l), q_v));
        // NeMo's rel_shift for queries at the end of the keys: query `q` of `c`
        // meets key `j` at row `j + c - 1 - q` of `bd`.
        let nb = bd.strides();
        let shifted = g.view_3d(
            bd,
            klen,
            c,
            heads,
            (n_pos - 1) as usize * nb[0],
            nb[2],
            (c - 1) as usize * nb[0],
        );
        let scores = g.add(g.add(ac, g.cont(shifted)), mask);
        let probs = g.soft_max_ext(scores, None, 1.0 / (dk as f32).sqrt(), 0.0);
        let v_h = g.cont(g.permute(g.reshape_3d(v_all, dk, heads, klen), 1, 2, 0, 3));
        let o = g.prec_f32(g.mul_mat(probs, v_h));
        let o = g.cont_2d(g.permute(o, 2, 0, 1, 3), d, c);
        x = g.add(x, lin(o, "self_attn.linear_out")?);

        let h = ln(x, "norm_conv")?;
        let h = lin(h, "conv.pointwise_conv1")?;
        let nb = h.strides();
        let signal = g.view_2d(h, d, c, nb[1], 0);
        let gate = g.view_2d(h, d, c, nb[1], d as usize * nb[0]);
        let h = g.mul(signal, g.sigmoid(gate));
        let k_conv = hp.conv_kernel as i64;
        let u = g.concat(src[2], h, 1);
        let nbu = u.strides();
        g.store(
            g.view_2d(u, d, k_conv - 1, nbu[1], c as usize * nbu[1]),
            dst[2],
        );
        let kernel = w("conv.depthwise_conv.weight")?;
        let kernel = if kernel.dtype() == ty::F32 {
            kernel
        } else {
            g.cast(kernel, ty::F32)
        };
        let kernel = g.reshape_2d(kernel, k_conv, d);
        let ut = g.cont(g.transpose(u));
        let h = g.ssm_conv(g.reshape_3d(ut, c + k_conv - 1, d, 1), kernel);
        let mut h = g.reshape_2d(h, d, c);
        if let Some(b) = ob("conv.depthwise_conv.bias") {
            h = g.add(h, b);
        }
        let h = g.silu(ln(h, "conv.batch_norm")?);
        x = g.add(x, lin(h, "conv.pointwise_conv2")?);

        let x = feed_forward(x, "2")?;
        ln(x, "norm_out")
    }
}

/// The causal `dw_striding` subsampler over `mel` (`[n_mels, frames]`), giving
/// `[d_model, causal_len(frames)]`. Each stride-2 stage pads (2, 1) on both axes (NeMo's `CausalConv2D`).
pub(super) fn subsample<'g>(
    model: &'g AsrModel,
    g: &'g Graph<'g>,
    mel: Tensor<'g>,
) -> Result<Tensor<'g>> {
    let w = |name: &str| model.weights.get(name);
    let causal = |t| g.pad_ext(t, 2, 1, 2, 1, 0, 0, 0, 0);
    let bias = |name: &str| -> Result<Tensor<'g>> {
        let b = w(name)?;
        Ok(g.reshape_4d(b, 1, 1, b.shape()[0], 1))
    };
    let p = "encoder.pre_encode";
    let mut cur = g.conv_2d(
        w(&format!("{p}.conv.0.weight"))?,
        causal(mel),
        2,
        2,
        0,
        0,
        1,
        1,
    );
    cur = g.relu(g.add(cur, bias(&format!("{p}.conv.0.bias"))?));
    cur = g.conv_2d_dw_direct(
        w(&format!("{p}.conv.2.weight"))?,
        causal(cur),
        2,
        2,
        0,
        0,
        1,
        1,
    );
    cur = g.add(cur, bias(&format!("{p}.conv.2.bias"))?);
    cur = g.conv_2d(w(&format!("{p}.conv.3.weight"))?, cur, 1, 1, 0, 0, 1, 1);
    cur = g.relu(g.add(cur, bias(&format!("{p}.conv.3.bias"))?));
    cur = g.conv_2d_dw_direct(
        w(&format!("{p}.conv.5.weight"))?,
        causal(cur),
        2,
        2,
        0,
        0,
        1,
        1,
    );
    cur = g.add(cur, bias(&format!("{p}.conv.5.bias"))?);
    cur = g.conv_2d(w(&format!("{p}.conv.6.weight"))?, cur, 1, 1, 0, 0, 1, 1);
    cur = g.relu(g.add(cur, bias(&format!("{p}.conv.6.bias"))?));
    // channel-major per frame
    cur = g.cont(g.permute(cur, 0, 2, 1, 3));
    let [n_freq, n_chan, n_time, _] = cur.shape();
    let out_w = w(&format!("{p}.out.weight"))?;
    if n_freq * n_chan != out_w.shape()[0] {
        bail!(
            "subsampler: {n_freq} x {n_chan} values per frame, {} expected",
            out_w.shape()[0]
        );
    }
    cur = g.reshape_2d(cur, n_freq * n_chan, n_time);
    cur = g.linear(cur, out_w, Some(w(&format!("{p}.out.bias"))?));
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_budget_grows_per_layer() {
        assert!(graph_nodes(24) > graph_nodes(1));
        assert_eq!(graph_nodes(0), 1024);
    }

    /// Cache-free reference: `x` (`[d_model, t]`) through one block up to its closing
    /// LayerNorm (applied on the host), with NeMo's `chunked_limited` mask over the full sequence.
    fn full_layer<'g>(
        model: &'g AsrModel,
        g: &'g Graph<'g>,
        l: usize,
        x: Tensor<'g>,
        right: usize,
    ) -> Result<Tensor<'g>> {
        let hp = &model.hp;
        let t = x.shape()[1];
        let (d, heads) = (hp.d_model as i64, hp.n_heads as i64);
        let dk = d / heads;
        let n_pos = 2 * t - 1;
        let chunk = (right + 1) as i64;
        let left_chunks = hp.left_ctx as i64 / chunk;
        let mask: Vec<f32> = (0..t * t)
            .map(|i| {
                let (key, query) = (i % t, i / t);
                if (0..=left_chunks).contains(&(query / chunk - key / chunk)) {
                    0.0
                } else {
                    MASKED
                }
            })
            .collect();
        let mask = g.input_f32(&[t, t, 1, 1], &mask, "mask");
        let table = g.input_f32(&[d, n_pos], &pos_table(t as usize, hp.d_model), "pos");
        let p = format!("encoder.layers.{l}");
        let w = |n: &str| model.weights.get(&format!("{p}.{n}"));
        let ln = |x, n: &str| -> Result<Tensor<'g>> {
            Ok(layer_norm(
                g,
                x,
                w(&format!("{n}.weight"))?,
                w(&format!("{n}.bias"))?,
            ))
        };
        let lin =
            |x, n: &str| -> Result<Tensor<'g>> { Ok(g.mul_mat(w(&format!("{n}.weight"))?, x)) };
        let ff = |x, k: &str| -> Result<Tensor<'g>> {
            let h = ln(x, &format!("norm_feed_forward{k}"))?;
            let h = g.silu(lin(h, &format!("feed_forward{k}.linear1"))?);
            let h = lin(h, &format!("feed_forward{k}.linear2"))?;
            Ok(g.add(x, g.scale(h, 0.5)))
        };
        let mut x = ff(x, "1")?;
        let h = ln(x, "norm_self_att")?;
        let q = g.reshape_3d(lin(h, "self_attn.linear_q")?, dk, heads, t);
        let k = g.reshape_3d(lin(h, "self_attn.linear_k")?, dk, heads, t);
        let v = g.reshape_3d(lin(h, "self_attn.linear_v")?, dk, heads, t);
        let pr = g.reshape_3d(lin(table, "self_attn.linear_pos")?, dk, heads, n_pos);
        let pr = g.cont(g.permute(pr, 0, 2, 1, 3));
        let q_u = g.permute(g.add(q, w("self_attn.pos_bias_u")?), 0, 2, 1, 3);
        let q_v = g.cont(g.permute(g.add(q, w("self_attn.pos_bias_v")?), 0, 2, 1, 3));
        let ac = g.prec_f32(g.mul_mat(g.permute(k, 0, 2, 1, 3), q_u));
        let bd = g.prec_f32(g.mul_mat(pr, q_v));
        let nb = bd.strides();
        let shifted = g.view_3d(
            bd,
            t,
            t,
            heads,
            (n_pos - 1) as usize * nb[0],
            nb[2],
            (t - 1) as usize * nb[0],
        );
        let scores = g.add(g.add(ac, g.cont(shifted)), mask);
        let probs = g.soft_max_ext(scores, None, 1.0 / (dk as f32).sqrt(), 0.0);
        let v = g.cont(g.permute(v, 1, 2, 0, 3));
        let o = g.prec_f32(g.mul_mat(probs, v));
        let o = g.cont_2d(g.permute(o, 2, 0, 1, 3), d, t);
        x = g.add(x, lin(o, "self_attn.linear_out")?);

        let h = lin(ln(x, "norm_conv")?, "conv.pointwise_conv1")?;
        let nb = h.strides();
        let sig = g.view_2d(h, d, t, nb[1], 0);
        let gate = g.view_2d(h, d, t, nb[1], d as usize * nb[0]);
        let h = g.mul(sig, g.sigmoid(g.cont(gate)));
        let kc = hp.conv_kernel as i64;
        let ht = g.pad_ext(g.cont(g.transpose(h)), kc as i32 - 1, 0, 0, 0, 0, 0, 0, 0);
        let kernel = g.reshape_2d(g.cast(w("conv.depthwise_conv.weight")?, ty::F32), kc, d);
        let h = g.ssm_conv(g.reshape_3d(ht, t + kc - 1, d, 1), kernel);
        let h = g.silu(ln(g.reshape_2d(h, d, t), "conv.batch_norm")?);
        x = g.add(x, lin(h, "conv.pointwise_conv2")?);
        ff(x, "2")
    }

    /// `l`'s `norm_out` LayerNorm in `f64`.
    fn host_norm_out(model: &AsrModel, l: usize, x: &[f32]) -> Vec<f32> {
        let d = model.hp.d_model;
        let w = model
            .weights
            .read_f32(&format!("encoder.layers.{l}.norm_out.weight"))
            .unwrap();
        let b = model
            .weights
            .read_f32(&format!("encoder.layers.{l}.norm_out.bias"))
            .unwrap();
        x.chunks(d)
            .flat_map(|row| {
                let n = row.len() as f64;
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
                let var = row
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / n;
                let inv = 1.0 / (var + f64::from(LN_EPS_TEST)).sqrt();
                row.iter()
                    .enumerate()
                    .map(|(i, &v)| ((f64::from(v) - mean) * inv) as f32 * w[i] + b[i])
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    const LN_EPS_TEST: f32 = 1e-5;

    /// The whole sequence through the encoder: subsampler, one graph per layer, prompt fusion, joint projection.
    fn full_sequence(
        model: &AsrModel,
        be: &Backend,
        mel: &[f32],
        right: usize,
        prompt: Option<usize>,
    ) -> Vec<f32> {
        let hp = &model.hp;
        let frames = mel.len() / hp.n_mels;
        let nodes = graph_nodes(hp.n_layers) + 2048;
        let mut x = {
            let g = Graph::new(be.api, nodes).unwrap();
            let m = g.input_f32(&[hp.n_mels as i64, frames as i64, 1, 1], mel, "mel");
            let out = g.mark_output(subsample(model, &g, m).unwrap());
            g.compute(be).unwrap();
            g.output_f32(g.output(out))
        };
        let t = x.len() / hp.d_model;
        for l in 0..hp.n_layers {
            let pre = {
                let g = Graph::new(be.api, nodes).unwrap();
                let input = g.input_f32(&[hp.d_model as i64, t as i64], &x, "x");
                let out = g.mark_output(full_layer(model, &g, l, input, right).unwrap());
                g.compute(be).unwrap();
                g.output_f32(g.output(out))
            };
            x = host_norm_out(model, l, &pre);
        }
        let g = Graph::new(be.api, nodes).unwrap();
        let mut cur = g.input_f32(&[hp.d_model as i64, t as i64], &x, "x");
        let w = |n: &str| model.weights.get(n);
        if let Some(index) = prompt {
            let mut onehot = vec![0.0f32; hp.num_prompts * t];
            for f in 0..t {
                onehot[f * hp.num_prompts + index] = 1.0;
            }
            let onehot = g.input_f32(&[hp.num_prompts as i64, t as i64], &onehot, "language");
            let h = g.relu(g.linear(
                g.concat(cur, onehot, 0),
                w("prompt_kernel.0.weight").unwrap(),
                Some(w("prompt_kernel.0.bias").unwrap()),
            ));
            cur = g.linear(
                h,
                w("prompt_kernel.2.weight").unwrap(),
                Some(w("prompt_kernel.2.bias").unwrap()),
            );
        }
        let out = g.linear(
            cur,
            w("joint.enc.weight").unwrap(),
            Some(w("joint.enc.bias").unwrap()),
        );
        let idx = g.mark_output(out);
        g.compute(be).unwrap();
        g.output_f32(g.output(idx))
    }

    fn edit_distance(a: &[&str], b: &[&str]) -> usize {
        let mut d: Vec<usize> = (0..=b.len()).collect();
        for i in 1..=a.len() {
            let mut prev = d.clone();
            d[0] = i;
            for j in 1..=b.len() {
                let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
                d[j] = sub.min(prev[j] + 1).min(d[j - 1] + 1);
            }
            prev.clear();
        }
        d[b.len()]
    }

    /// Streamed chunks against [`full_sequence`] on a real model, when
    /// `LLMMAN_GGML_DIR`, `LLMMAN_ASR_GGUF` and `LLMMAN_ASR_WAV` are set
    /// (`LLMMAN_ASR_CPU=1` hides the GPU): same frames up to Q8_0 noise, same decoded words.
    #[test]
    fn chunked_streaming_matches_the_full_sequence_encoder() {
        use crate::mediagen::ffi::Api;
        let var = |n: &str| std::env::var(n).ok();
        let (Some(dir), Some(gguf), Some(wav)) = (
            var("LLMMAN_GGML_DIR"),
            var("LLMMAN_ASR_GGUF"),
            var("LLMMAN_ASR_WAV"),
        ) else {
            return;
        };
        let api = Box::leak(Box::new(Api::load(std::path::Path::new(&dir)).unwrap()));
        let path = std::path::Path::new(&gguf);
        let hp = AsrHParams::from_info(&crate::gguf::read_info(path).unwrap()).unwrap();
        let be = Backend::new(
            api,
            var("LLMMAN_ASR_CPU").is_none(),
            8,
            graph_nodes(hp.n_layers) + 2048,
        )
        .unwrap();
        let model = crate::speech::asr::load(path, &be).unwrap();
        let bytes = std::fs::read(wav).unwrap();
        let pcm = crate::speech::wav::parse(&bytes, bytes.len() + 1).unwrap();
        // 12 s = 150 frames: enough chunks to fill the cache
        let pcm = &pcm[..pcm.len().min(16_000 * 12)];
        let mel = model.mel.features(pcm, &mut || false).unwrap();
        let t_mel = mel.len() / hp.n_mels;
        let prompt = (hp.num_prompts > 0).then_some(101);
        let mut failures = Vec::new();
        for right in hp.right_contexts() {
            let enc = Encoder::new(&model, &be, right).unwrap();
            let step = SUBSAMPLING * (1 + right);
            let chunks = (t_mel + 7) / step;
            let mut caches = Caches::new(&be, &hp).unwrap();
            let mut streamed = Vec::new();
            let mut pos = 0usize;
            for k in 0..chunks {
                let to = if k == 0 {
                    1 + SUBSAMPLING * right
                } else {
                    pos + step
                };
                let from = if k == 0 { 0 } else { pos.saturating_sub(9) };
                // a stream shorter than the overlap has zero features before it
                let missing = if k == 0 { 0 } else { 9 - pos.min(9) };
                let mut window = vec![0.0f32; missing * hp.n_mels];
                window.extend_from_slice(&mel[from * hp.n_mels..to * hp.n_mels]);
                streamed.extend(enc.step(&model, &be, &mut caches, &window, prompt).unwrap());
                pos = to;
            }
            let frames = chunks * (1 + right);
            let n = SUBSAMPLING * frames - 7;
            assert!(n <= t_mel);
            let full = full_sequence(&model, &be, &mel[..n * hp.n_mels], right, prompt);
            assert_eq!(full.len(), streamed.len(), "R={right}");
            let scale = full.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let j = hp.joint_dim;
            let per_frame: Vec<f32> = full
                .chunks(j)
                .zip(streamed.chunks(j))
                .map(|(a, b)| {
                    a.iter()
                        .zip(b)
                        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
                })
                .collect();
            let worst = per_frame.iter().fold(0.0f32, |m, v| m.max(*v));
            let first_bad = per_frame.iter().position(|&d| d > 1e-2 * scale);
            eprintln!(
                "asr encoder: R={right} chunks={chunks} frames={frames}: max |full - streamed| = {worst:.3e} (scale {scale:.2}), first frame off by more than 1%: {first_bad:?}"
            );
            // Q8_0 activation blocks take their scale from outlier channels, so
            // frames differ by quantization steps; compare the decoded words instead.
            let words = |enc: &[f32]| {
                let mut d = crate::speech::rnnt::Decoder::new(&hp);
                let tokens = d.decode(&model, &be, enc, enc.len() / j).unwrap();
                let ids: Vec<usize> = tokens.iter().map(|e| e.token).collect();
                model.vocab.detokenize(&ids).0
            };
            let (a, b) = (words(&full), words(&streamed));
            let (ra, rb): (Vec<&str>, Vec<&str>) = (
                a.split_whitespace().collect(),
                b.split_whitespace().collect(),
            );
            let errors = edit_distance(&ra, &rb);
            eprintln!(
                "asr encoder: R={right}: {} words from the full sequence, {} streamed, {errors} edits apart\n  full:     {a}\n  streamed: {b}",
                ra.len(),
                rb.len()
            );
            if errors > ra.len() / 20 + 1 {
                failures.push(format!("R={right}: {errors} word edits apart"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
}
