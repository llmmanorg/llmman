//! The RNN-T head of the Nemotron ASR models: the prediction network (embedding
//! plus stacked LSTM), the joint (`relu(enc + pred)`, then a linear to vocabulary
//! and blank) and NeMo's greedy frame-synchronous decoding: per encoder frame take
//! the joint's best output; a blank advances the frame, a token advances the
//! predictor and re-asks the same frame, at most `max_symbols` times.
//! The encoder graph already applies `joint.enc`; the predictor state lives on the host.
//! NeMo's start of sequence feeds the predictor zeros, and its state is kept only
//! once a token follows (`hidden_prime` in `RNNTGreedyInfer._greedy_decode`),
//! hence the pending step.

use anyhow::{bail, Result};

use super::asr::{AsrHParams, AsrModel};
use crate::mediagen::backend::{Backend, Graph};
use crate::mediagen::ffi::Tensor;

/// Nodes of one predictor + joint graph, with slack.
fn nodes(layers: usize) -> usize {
    256 + 64 * layers
}

/// A token and the encoder frame it was emitted at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Emitted {
    pub token: usize,
    /// Index of the 80 ms encoder frame in the whole stream.
    pub frame: usize,
}

/// A predictor step not yet kept: its state and projection.
#[derive(Debug, Clone)]
struct Pending {
    state: Vec<f32>,
    proj: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Decoder {
    layers: usize,
    hidden: usize,
    /// `h` and `c` of every layer, `[2 * layers][hidden]` flat.
    state: Vec<f32>,
    /// The last emitted token; `None` is the start of sequence.
    last: Option<usize>,
    pending: Option<Pending>,
    frame: usize,
}

impl Decoder {
    pub fn new(hp: &AsrHParams) -> Decoder {
        Decoder {
            layers: hp.pred_layers,
            hidden: hp.pred_hidden,
            state: vec![0.0; 2 * hp.pred_layers * hp.pred_hidden],
            last: None,
            pending: None,
            frame: 0,
        }
    }

    pub fn frames(&self) -> usize {
        self.frame
    }

    /// Decodes `frames` frames of `enc` (`[joint_dim]` each, frame-major).
    pub fn decode(
        &mut self,
        model: &AsrModel,
        be: &Backend,
        enc: &[f32],
        frames: usize,
    ) -> Result<Vec<Emitted>> {
        let hp = &model.hp;
        if enc.len() != frames * hp.joint_dim {
            bail!(
                "rnnt: {} values for {frames} frames of {}",
                enc.len(),
                hp.joint_dim
            );
        }
        let mut out = Vec::new();
        for column in enc.chunks_exact(hp.joint_dim) {
            for _ in 0..hp.max_symbols {
                let logits = match &self.pending {
                    Some(p) => joint(model, be, column, &p.proj)?,
                    None => {
                        let (pending, logits) = self.predict(model, be, column)?;
                        self.pending = Some(pending);
                        logits
                    }
                };
                let best = argmax(&logits);
                if best == hp.blank_id {
                    break;
                }
                out.push(Emitted {
                    token: best,
                    frame: self.frame,
                });
                if let Some(p) = self.pending.take() {
                    self.state = p.state;
                }
                self.last = Some(best);
            }
            self.frame += 1;
        }
        Ok(out)
    }

    /// The predictor over (`last`, `state`) and the joint over `column`, in one graph.
    fn predict(
        &self,
        model: &AsrModel,
        be: &Backend,
        column: &[f32],
    ) -> Result<(Pending, Vec<f32>)> {
        let hp = &model.hp;
        let (ph, layers) = (self.hidden as i64, self.layers);
        let w = |name: &str| model.weights.get(name);
        let g = Graph::new(be.api, nodes(layers))?;
        let token = g.input_i32(&[1], &[self.last.unwrap_or(0) as i32], "token");
        // start of sequence: zeros, not the embedding of token 0
        let live = g.input_f32(&[1], &[f32::from(u8::from(self.last.is_some()))], "live");
        let state = g.input_f32(&[ph, 2 * layers as i64], &self.state, "state");
        let enc = g.input_f32(&[hp.joint_dim as i64], column, "enc");

        let embed = w("decoder.prediction.embed.weight")?;
        let mut x = g.mul(g.reshape_2d(g.get_rows(embed, token), ph, 1), live);
        let nb = state.strides();
        let column_of = |i: usize| g.view_2d(state, ph, 1, nb[1], i * nb[1]);
        let mut new_state = Vec::with_capacity(2 * layers);
        for l in 0..layers {
            let (h, c) = (column_of(2 * l), column_of(2 * l + 1));
            let lw = |kind: &str, what: &str| {
                w(&format!(
                    "decoder.prediction.dec_rnn.lstm.{kind}_l{l}.{what}"
                ))
            };
            let bias = |kind: &str| -> Result<Tensor<'_>> {
                let b = lw(kind, "bias")?;
                Ok(g.reshape_2d(b, b.shape()[0], 1))
            };
            let gates = g.add(
                g.add(g.mul_mat(lw("ih", "weight")?, x), bias("ih")?),
                g.add(g.mul_mat(lw("hh", "weight")?, h), bias("hh")?),
            );
            let gnb = gates.strides();
            let gate = |k: usize| g.view_2d(gates, ph, 1, gnb[1], k * ph as usize * gnb[0]);
            let (i, f, cell, o) = (gate(0), gate(1), gate(2), gate(3));
            let c_new = g.add(g.mul(g.sigmoid(f), c), g.mul(g.sigmoid(i), g.tanh(cell)));
            let h_new = g.mul(g.sigmoid(o), g.tanh(c_new));
            new_state.push(h_new);
            new_state.push(c_new);
            x = h_new;
        }
        let proj = g.linear(x, w("joint.pred.weight")?, Some(w("joint.pred.bias")?));
        let logits = joint_graph(&g, model, g.reshape_2d(enc, hp.joint_dim as i64, 1), proj)?;
        let outs: Vec<usize> = new_state.iter().map(|&t| g.mark_output(t)).collect();
        let proj_out = g.mark_output(proj);
        let logits_out = g.mark_output(logits);
        g.compute(be)?;
        let mut state = Vec::with_capacity(self.state.len());
        for &i in &outs {
            state.extend(g.output_f32(g.output(i)));
        }
        Ok((
            Pending {
                state,
                proj: g.output_f32(g.output(proj_out)),
            },
            g.output_f32(g.output(logits_out)),
        ))
    }
}

/// `out(relu(enc + proj))` over `[joint_dim, 1]` projections.
fn joint_graph<'g>(
    g: &'g Graph<'g>,
    model: &'g AsrModel,
    enc: Tensor<'g>,
    proj: Tensor<'g>,
) -> Result<Tensor<'g>> {
    let w = |name: &str| model.weights.get(name);
    let z = g.relu(g.add(enc, proj));
    Ok(g.linear(
        z,
        w("joint.joint_net.2.weight")?,
        Some(w("joint.joint_net.2.bias")?),
    ))
}

fn joint(model: &AsrModel, be: &Backend, column: &[f32], proj: &[f32]) -> Result<Vec<f32>> {
    let j = model.hp.joint_dim as i64;
    let g = Graph::new(be.api, 64)?;
    let enc = g.input_f32(&[j, 1], column, "enc");
    let pred = g.input_f32(&[j, 1], proj, "pred");
    let logits = joint_graph(&g, model, enc, pred)?;
    let out = g.mark_output(logits);
    g.compute(be)?;
    Ok(g.output_f32(g.output(out)))
}

/// Index of the largest value (the first on a tie); NaN loses.
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] || v[best].is_nan() && !x.is_nan() {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::asr::tests::en_info;

    #[test]
    fn argmax_takes_the_first_largest_and_skips_nan() {
        assert_eq!(argmax(&[0.1, 0.5, 0.5, 0.2]), 1);
        assert_eq!(argmax(&[f32::NAN, 0.5, 0.7]), 2);
        assert_eq!(argmax(&[0.0]), 0);
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
    }

    #[test]
    fn a_new_decoder_starts_at_the_start_of_sequence() {
        let hp = AsrHParams::from_info(&en_info()).unwrap();
        let d = Decoder::new(&hp);
        assert_eq!(d.state.len(), 2 * 2 * 640);
        assert!(d.state.iter().all(|&v| v == 0.0));
        assert_eq!((d.last, d.frames()), (None, 0));
        assert!(d.pending.is_none());
    }

    #[test]
    fn node_budget_covers_the_predictor_layers() {
        assert!(nodes(2) >= 256 + 128);
    }
}
