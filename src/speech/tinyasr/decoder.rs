//! The transducer: a prediction network over the tokens so far, the joiner,
//! and the beam search over tokens and their durations (TDT). A pack without
//! a duration head is a plain RNN-T, where each step takes one frame.
use anyhow::{ensure, Result};
use std::{ops::Range, rc::Rc};

use super::{Config, Worker};
use crate::mediagen::{backend::Graph, ffi::Tensor};
use crate::speech::rnnt::argmax;

const BEAM: usize = 4;
/// Tokens in a row that may take no time, before one frame is forced.
const ROUNDS: usize = 5;
/// The same in the greedy search of an RNN-T, whose tokens take none.
const RNNT_ROUNDS: usize = 3;
const BLANK: usize = 0;
/// What every pack writes at the end of an utterance; not text.
const END_OF_TURN: usize = 12;

pub(super) const GRAPH_NODES: usize = 512;

/// The prediction network after some tokens: the LSTM's `h` and `c`, if the
/// pack has one, and the output projected for the joiner.
pub(super) struct Predicted {
    pub lstm: Vec<f32>,
    pub out: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct Hypothesis {
    pub tokens: Vec<usize>,
    pub score: f32,
    pub state: Rc<Predicted>,
    /// `state` lacks the last token.
    pub pending: bool,
}

/// Adds `hyp`, or its probability to the same text in the list.
pub(super) fn push(list: &mut Vec<Hypothesis>, hyp: Hypothesis) {
    match list.iter_mut().find(|h| h.tokens == hyp.tokens) {
        Some(same) => {
            let (a, b) = (same.score.max(hyp.score), same.score.min(hyp.score));
            same.score = a + (b - a).exp().ln_1p();
        }
        None => list.push(hyp),
    }
}

/// The [`BEAM`] best of `items`, best first.
pub(super) fn best<T>(items: impl IntoIterator<Item = (f32, T)>) -> Vec<(f32, T)> {
    let mut best: Vec<(f32, T)> = Vec::with_capacity(BEAM + 1);
    for (score, item) in items {
        if best.len() == BEAM && score.total_cmp(&best[BEAM - 1].0).is_le() {
            continue;
        }
        let at = best.partition_point(|b| b.0.total_cmp(&score).is_ge());
        best.insert(at, (score, item));
        best.truncate(BEAM);
    }
    best
}

/// The output rows one language may use.
pub(super) struct Outputs {
    pub ranges: Vec<Range<usize>>,
    /// Added to the logits: bars the tokens with letters of other languages.
    pub bar: Option<Vec<f32>>,
}

impl Outputs {
    pub fn new(cfg: &Config, language: usize) -> Self {
        let first = cfg.shared + if cfg.first_all { cfg.size } else { 0 };
        let own = cfg.shared + language * cfg.size;
        let ranges = vec![0..first, own.max(first)..own + cfg.size];
        let ranges: Vec<_> = ranges.into_iter().filter(|r| !r.is_empty()).collect();
        let barred = |&c: &char| {
            let has = |l: &super::Language| l.own.contains(c);
            cfg.languages.iter().any(has) && !has(&cfg.languages[language])
        };
        let bar = cfg.languages.iter().any(|l| !l.own.is_empty()).then(|| {
            let ids = ranges.iter().cloned().flatten();
            let bars = ids.map(|id| id != BLANK && cfg.pieces[id].chars().any(|c| barred(&c)));
            bars.map(|b| if b { f32::NEG_INFINITY } else { 0. })
                .collect()
        });
        Outputs { ranges, bar }
    }

    pub fn id(&self, mut row: usize) -> usize {
        for range in &self.ranges {
            if row < range.len() {
                return range.start + row;
            }
            row -= range.len();
        }
        BLANK
    }
}

impl Worker {
    /// The tokens of a clip, from the encoder's output.
    pub(super) fn search(&self, encoded: &[f32], language: usize) -> Result<Vec<usize>> {
        let outputs = Outputs::new(&self.cfg, language);
        let frames: Vec<_> = encoded.chunks_exact(self.cfg.joiner).collect();
        let mut start = [Hypothesis {
            tokens: Vec::new(),
            score: 0.,
            state: Rc::new(Predicted {
                lstm: vec![0.; 2 * self.cfg.lstm],
                out: Vec::new(),
            }),
            pending: true,
        }];
        self.advance(&mut start, language)?;
        let [start] = start;
        let beam = self.beam(&frames, start.clone(), language, &outputs)?;
        // The beam compares whole texts: where no spelling of the words
        // stands out, writing nothing can win over all of them.
        let greedy = self.greedy(&frames, start, language, &outputs)?;
        let mut tokens = if beam.len() * 2 < greedy.len() {
            greedy
        } else {
            beam
        };
        tokens.retain(|&t| t != END_OF_TURN);
        Ok(tokens)
    }

    fn beam(
        &self,
        frames: &[&[f32]],
        start: Hypothesis,
        language: usize,
        outputs: &Outputs,
    ) -> Result<Vec<usize>> {
        // The hypotheses at each frame; those past the last one are done.
        let end = frames.len();
        let mut at = vec![Vec::new(); end + 1];
        at[0].push(start);
        for (i, frame) in frames.iter().enumerate() {
            let mut now = std::mem::take(&mut at[i]);
            for _ in 0..=ROUNDS {
                if now.is_empty() {
                    break;
                }
                let mut hyps: Vec<_> = best(now.drain(..).map(|h| (h.score, h)))
                    .into_iter()
                    .map(|(_, h)| h)
                    .collect();
                self.advance(&mut hyps, language)?;
                let steps = self.join(frame, &hyps, outputs)?;
                for (hyp, (tokens, durations)) in hyps.iter().zip(steps) {
                    let ln = |p: f32| p.max(f32::MIN_POSITIVE).ln();
                    let tokens = best(tokens.into_iter().zip(0..));
                    let steps = tokens.into_iter().flat_map(|(p, row)| {
                        let token = outputs.id(row);
                        let score = hyp.score + ln(p);
                        let steps = durations.iter().enumerate();
                        let steps = steps.filter(move |&(d, _)| token != BLANK || d > 0);
                        steps.map(move |(d, &p)| (score + ln(p), (token, d)))
                    });
                    for (score, (token, duration)) in best(steps) {
                        let mut next = Hypothesis {
                            score,
                            ..hyp.clone()
                        };
                        if token != BLANK {
                            next.tokens.push(token);
                            next.pending = true;
                        }
                        let list = match duration {
                            0 => &mut now,
                            d => &mut at[(i + d).min(end)],
                        };
                        push(list, next);
                    }
                }
            }
            for hyp in now {
                push(&mut at[i + 1], hyp);
            }
        }
        let done = at.pop().unwrap_or_default();
        let best = done.into_iter().max_by(|a, b| a.score.total_cmp(&b.score));
        Ok(best.map(|h| h.tokens).unwrap_or_default())
    }

    fn greedy(
        &self,
        frames: &[&[f32]],
        start: Hypothesis,
        language: usize,
        outputs: &Outputs,
    ) -> Result<Vec<usize>> {
        let mut hyp = [start];
        let (mut i, mut run) = (0, 0);
        let rounds = if self.cfg.durations {
            ROUNDS
        } else {
            RNNT_ROUNDS
        };
        while let Some(frame) = frames.get(i) {
            let steps = self.join(frame, &hyp, outputs)?;
            let Some((tokens, durations)) = steps.into_iter().next() else {
                break;
            };
            let token = outputs.id(argmax(&tokens));
            if token == BLANK {
                i += 1 + argmax(&durations[1..]);
                run = 0;
                continue;
            }
            hyp[0].tokens.push(token);
            hyp[0].pending = true;
            self.advance(&mut hyp, language)?;
            let duration = match self.cfg.durations {
                true => argmax(&durations),
                false => 0,
            };
            run = if duration == 0 { run + 1 } else { 0 };
            if run == rounds {
                run = 0;
                i += 1;
            }
            i += duration;
        }
        let [hyp] = hyp;
        Ok(hyp.tokens)
    }

    /// Runs the prediction network for the hypotheses that need it.
    fn advance(&self, hyps: &mut [Hypothesis], language: usize) -> Result<()> {
        let mut hyps: Vec<_> = hyps.iter_mut().filter(|h| h.pending).collect();
        if hyps.is_empty() {
            return Ok(());
        }
        let cfg = &*self.cfg;
        let (batch, context, dim) = (hyps.len() as i64, cfg.context, cfg.decoder as i64);
        // Zeros stand before the blank that starts every text.
        let (mut ids, mut live) = (Vec::new(), Vec::new());
        for h in &hyps {
            for back in (0..context).rev() {
                let id = match h.tokens.len() {
                    n if back < n => Some(h.tokens[n - 1 - back]),
                    n => (back == n).then_some(BLANK),
                };
                ids.push(id.unwrap_or(BLANK) as i32);
                live.push(f32::from(u8::from(id.is_some())));
            }
        }
        let g = &Graph::new(self.small.api, GRAPH_NODES)?;
        let ids = g.input_i32(&[ids.len() as i64], &ids, "tokens");
        let live = g.input_f32(&[1, live.len() as i64], &live, "live");
        let embedding = self.matrix("decoder.embedding.weight", dim)?;
        let embedded = g.mul(g.get_rows(embedding, ids), live);
        let mut x = self.context_conv(g, g.reshape_3d(embedded, dim, context as i64, batch))?;
        let mut state = Vec::new();
        if cfg.lstm > 0 {
            let n = cfg.lstm as i64;
            let last: Vec<f32> = hyps.iter().flat_map(|h| h.state.lstm.clone()).collect();
            let last = g.input_f32(&[n, 2, batch], &last, "state");
            let nb = last.strides();
            let last = |i: usize| g.view_2d(last, n, batch, nb[2], i * nb[1]);
            let nb = embedded.strides();
            let token = g.view_2d(embedded, dim, batch, context * nb[1], (context - 1) * nb[1]);
            let gates = |x, kind: &str| {
                let w = self.matrix(&format!("decoder.lstm.weight_{kind}_l0"), x)?;
                ensure!(w.shape()[1] == 4 * n, "invalid LSTM weights");
                let bias = self.param(g, &format!("decoder.lstm.bias_{kind}_l0"), &[4 * n])?;
                Ok::<_, anyhow::Error>((w, bias))
            };
            let (wi, bi) = gates(dim, "ih")?;
            let (wh, bh) = gates(n, "hh")?;
            let sum = g.add(
                g.linear(g.cont(token), wi, Some(bi)),
                g.linear(g.cont(last(0)), wh, Some(bh)),
            );
            let nb = sum.strides();
            let gate = |i: usize| g.cont(g.view_2d(sum, n, batch, nb[1], i * n as usize * nb[0]));
            let input = g.mul(g.sigmoid(gate(0)), g.tanh(gate(2)));
            let c = g.add(g.mul(g.sigmoid(gate(1)), last(1)), input);
            let h = g.mul(g.sigmoid(gate(3)), g.tanh(c));
            state = vec![h, c];
            let h = self.linear_to(g, h, "decoder.lstm_proj", dim)?;
            x = g.add(x, g.scale(h, self.scalar("decoder.lstm_gate_m.g")?));
        }
        if self.weights.has("lang_dec.weight") {
            x = g.add(x, self.language_row(g, "lang_dec.weight", dim, language)?);
        }
        let out = self.linear_to(g, x, "joiner.decoder_proj", cfg.joiner as i64)?;
        for &t in state.iter().chain([&out]) {
            g.mark_output(t);
        }
        g.compute(&self.small)?;
        let out = g.output_f32(out);
        let state: Vec<_> = state.into_iter().map(|t| g.output_f32(t)).collect();
        for (i, h) in hyps.iter_mut().enumerate() {
            let row = |v: &[f32], n: usize| v[i * n..(i + 1) * n].to_vec();
            h.state = Rc::new(Predicted {
                lstm: state.iter().flat_map(|v| row(v, cfg.lstm)).collect(),
                out: row(&out, cfg.joiner),
            });
            h.pending = false;
        }
        Ok(())
    }

    /// The decoder's convolution in groups of four channels over the last
    /// tokens, `[dim, context, batch]`, and the second one of newer packs.
    fn context_conv<'g>(&'g self, g: &'g Graph<'g>, x: Tensor<'g>) -> Result<Tensor<'g>> {
        let [dim, context, batch, _] = x.shape();
        let windows = self.cfg.second_conv.max(1) as i64;
        let (taps, groups) = (context - windows + 1, dim / 4);
        let x = g.cont(g.permute(x, 1, 0, 2, 3));
        let kernel = self.param(g, "decoder.conv.weight", &[4 * taps, 4, groups])?;
        let nb = x.strides();
        let conv = |first: usize| {
            let x = g.view_3d(x, taps, dim, batch, nb[1], nb[2], first * nb[0]);
            let x = g.reshape_4d(g.cont(x), 4 * taps, 1, groups, batch);
            g.relu(g.reshape_2d(g.mul_mat(kernel, x), dim, batch))
        };
        if windows == 1 {
            return Ok(conv(0));
        }
        let kernel = self.param(g, "decoder.conv2_dw.weight", &[windows, dim])?;
        let kernel = g.cont(g.transpose(kernel));
        let nb = kernel.strides();
        let mut sum = self.param(g, "decoder.conv2_dw.bias", &[dim])?;
        let mut last = x;
        for w in 0..windows as usize {
            last = conv(w);
            let kernel = g.view_2d(kernel, dim, 1, nb[1], w * nb[1]);
            sum = g.add(g.mul(last, kernel), sum);
        }
        let h = self.linear_to(g, sum, "decoder.conv2_in", dim)?;
        let (half, nb) = (dim / 2, h.strides());
        let half = |i: usize| g.cont(g.view_2d(h, half, batch, nb[1], i * half as usize * nb[0]));
        let h = g.mul(half(0), g.silu(half(1)));
        let h = self.linear_to(g, h, "decoder.conv2_out", dim)?;
        Ok(g.add(last, g.scale(h, self.scalar("decoder.conv2_gate.g")?)))
    }

    /// For each hypothesis the probabilities of the language's tokens and of
    /// the durations at one frame.
    fn join(
        &self,
        frame: &[f32],
        hyps: &[Hypothesis],
        outputs: &Outputs,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let (n, batch) = (frame.len() as i64, hyps.len() as i64);
        let g = &Graph::new(self.small.api, GRAPH_NODES)?;
        let out: Vec<f32> = hyps.iter().flat_map(|h| h.state.out.clone()).collect();
        let out = g.input_f32(&[n, batch], &out, "predicted");
        let h = g.tanh(g.add(out, g.input_f32(&[n, 1], frame, "frame")));
        let weight = self.matrix("joiner.output_linear.weight", n)?;
        let rows = weight.shape()[1];
        let bias = self.param(g, "joiner.output_linear.bias", &[rows])?;
        let (nb, bias_nb) = (weight.strides(), bias.strides());
        let parts = outputs.ranges.iter().map(|r| {
            let len = r.len() as i64;
            let weight = g.view_2d(weight, n, len, nb[1], r.start * nb[1]);
            let bias = g.view_2d(bias, len, 1, bias_nb[1], r.start * bias_nb[0]);
            g.linear(h, weight, Some(bias))
        });
        let logits = parts.reduce(|a, b| g.concat(a, b, 0));
        let mut logits = logits.ok_or_else(|| anyhow::anyhow!("no output tokens"))?;
        if let Some(bar) = &outputs.bar {
            logits = g.add(logits, g.input_f32(&[bar.len() as i64, 1], bar, "bar"));
        }
        let tokens = g.soft_max_ext(logits, None, 1., 0.);
        g.mark_output(tokens);
        let mut durations = None;
        if self.cfg.durations {
            let logits = self.linear(g, h, "joiner.duration_linear")?;
            let p = g.soft_max_ext(logits, None, 1., 0.);
            g.mark_output(p);
            durations = Some(p);
        }
        g.compute(&self.small)?;
        let rows = |t| {
            let (values, n) = (g.output_f32(t), t.shape()[0] as usize);
            values
                .chunks_exact(n)
                .map(<[f32]>::to_vec)
                .collect::<Vec<_>>()
        };
        let durations = match durations {
            Some(p) => rows(p),
            // Every step takes one frame.
            None => vec![vec![0., 1.]; hyps.len()],
        };
        Ok(rows(tokens).into_iter().zip(durations).collect())
    }
}
