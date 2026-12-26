//! Whisper's fixed 30-second frontend and pre-LN encoder/decoder on the
//! same ggml backend as Canary.
use anyhow::{ensure, Result};

use super::model::{AUDIO_CTX, BINS, FFT, FRAMES, HEAD_DIM, HOP, TEXT_CTX};
use super::Worker;
use crate::mediagen::backend::{Graph, Resident};
use crate::mediagen::ffi::Tensor;
use crate::speech::{decoder, encoder::layer_norm};

/// A 400-point window does not fit the radix-2 FFT in speech::mel. Fold
/// the model's periodic Hann into the real and imaginary DFT matrices
/// once at load time, and project all nonempty frames in one mul_mat.
pub(super) fn basis(window: &[f32]) -> Vec<f32> {
    let mut table = vec![0.; 2 * BINS * FFT];
    for k in 0..BINS {
        for (i, &sample) in window.iter().enumerate() {
            let (sin, cos) = (-std::f64::consts::TAU * (i * k) as f64 / FFT as f64).sin_cos();
            table[k * FFT + i] = sample * cos as f32;
            table[(BINS + k) * FFT + i] = sample * sin as f32;
        }
    }
    table
}

fn frames(samples: &[i16]) -> Vec<f32> {
    // Whisper pads the clip to 30 s with silence, then reflects the STFT
    // edges. The final, centered frame at exactly 30 s is not used.
    const END: usize = FRAMES * HOP - 1;
    let n = (samples.len() + FFT / 2).div_ceil(HOP).min(FRAMES);
    let mut audio = Vec::with_capacity(n * FFT);
    for t in 0..n {
        for i in 0..FFT {
            let p = (t * HOP + i).abs_diff(FFT / 2);
            let p = if p > END { 2 * END - p } else { p };
            audio.push(f32::from(samples.get(p).copied().unwrap_or(0)) / 32768.);
        }
    }
    audio
}

/// The zero-padded frames take the same log floor as the rest of the
/// clip. The convolutions consume contiguous frames per mel channel.
fn log_mel(energy: &[f32], mels: usize) -> Option<Vec<f32>> {
    let mut out = vec![-10f32; mels * FRAMES];
    let mut peak = -10f32;
    for (t, row) in energy.chunks_exact(mels).enumerate() {
        for (bin, &v) in row.iter().enumerate() {
            let level = v.max(1e-10).log10();
            out[bin * FRAMES + t] = level;
            peak = peak.max(level);
        }
    }
    // A one-LSB impulse can have exactly the same features as silence.
    // Skip only the existing log floor, without a separate volume cutoff.
    if peak == -10. {
        return None;
    }
    for v in &mut out {
        *v = (v.max(peak - 8.) + 4.) / 4.;
    }
    Some(out)
}

impl Worker {
    pub(super) fn features(&self, samples: &[i16]) -> Result<Option<Vec<f32>>> {
        let g = Graph::new(self.be.api, 64)?;
        let audio = frames(samples);
        let n = (audio.len() / FFT) as i64;
        let basis = g.input_f32(&[FFT as i64, (2 * BINS) as i64], &self.basis, "dft");
        let pcm = g.input_f32(&[FFT as i64, n], &audio, "waveform");
        let sq = g.sqr(g.mul_mat(basis, pcm));
        let part = |k| g.view_2d(sq, BINS as i64, n, sq.strides()[1], k);
        let power = g.add(part(0), part(BINS * 4));
        let energy = g.mul_mat(self.weights.get("frontend.mel_filterbank")?, power);
        g.mark_output(energy);
        g.compute(&self.be)?;
        Ok(log_mel(&g.output_f32(energy), self.cfg.mels))
    }

    fn norm<'a>(&'a self, g: &'a Graph<'a>, x: Tensor<'a>, p: &str) -> Result<Tensor<'a>> {
        Ok(layer_norm(
            g,
            x,
            self.weights.get(&format!("{p}.weight"))?,
            self.weights.get(&format!("{p}.bias"))?,
        ))
    }

    fn linear<'a>(&'a self, g: &'a Graph<'a>, x: Tensor<'a>, p: &str) -> Result<Tensor<'a>> {
        Ok(g.linear(
            x,
            self.weights.get(&format!("{p}.weight"))?,
            self.weights.opt(&format!("{p}.bias")),
        ))
    }

    fn ffn<'a>(&'a self, g: &'a Graph<'a>, x: Tensor<'a>, p: &str) -> Result<Tensor<'a>> {
        let h = self.norm(g, x, &format!("{p}.norm_ffn"))?;
        let h = g.gelu_erf(self.linear(g, h, &format!("{p}.ffn.fc1"))?);
        Ok(g.add(x, self.linear(g, h, &format!("{p}.ffn.fc2"))?))
    }

    fn heads<'a>(&self, g: &'a Graph<'a>, x: Tensor<'a>) -> Tensor<'a> {
        g.reshape_3d(
            x,
            HEAD_DIM as i64,
            (self.cfg.dim / HEAD_DIM) as i64,
            x.shape()[1],
        )
    }

    pub(super) fn encode(&self, mel: &[f32]) -> Result<Vec<f32>> {
        let g = Graph::new(self.be.api, self.be.max_nodes())?;
        let mut x = g.input_f32(&[FRAMES as i64, self.cfg.mels as i64], mel, "mel");
        for (i, stride) in [1, 2].into_iter().enumerate() {
            let kernel = self.weights.get(&format!("enc.conv.{i}.weight"))?;
            let bias = self.weights.get(&format!("enc.conv.{i}.bias"))?;
            let h = g.conv_1d(kernel, x, stride, 1, 1);
            x = g.gelu_erf(g.add(h, g.reshape_2d(bias, 1, self.cfg.dim as i64)));
        }
        x = g.add(
            g.cont(g.transpose(x)),
            self.weights.get("enc.pos_emb.weight")?,
        );
        for i in 0..self.cfg.enc {
            let p = format!("enc.blocks.{i}");
            let h = self.norm(&g, x, &format!("{p}.norm_attn"))?;
            let proj = |name| self.linear(&g, h, &format!("{p}.attn.{name}"));
            let o = decoder::attention(
                &g,
                proj("q")?,
                self.heads(&g, proj("k")?),
                self.heads(&g, proj("v")?),
                None,
            );
            x = g.add(x, self.linear(&g, o, &format!("{p}.attn.out"))?);
            x = self.ffn(&g, x, &p)?;
        }
        x = self.norm(&g, x, "enc.final_norm")?;
        g.mark_output(x);
        g.compute(&self.be)?;
        Ok(g.output_f32(x))
    }

    fn cross_cache(&self, enc: &[f32]) -> Result<Resident> {
        let dims = [self.cfg.dim as i64, AUDIO_CTX as i64];
        let cross = decoder::resident_pairs(&self.be, self.cfg.dec, dims)?;
        let g = Graph::new(self.be.api, self.be.max_nodes())?;
        let x = g.input_f32(&dims, enc, "encoded");
        for i in 0..self.cfg.dec {
            for (j, k) in ["k", "v"].into_iter().enumerate() {
                let projection = self.linear(&g, x, &format!("dec.blocks.{i}.cross_attn.{k}"))?;
                g.store(projection, cross.tensor(2 * i + j));
            }
        }
        g.compute(&self.be)?;
        Ok(cross)
    }

    /// The same one-token graph serves both prompt and generated tokens.
    /// Cache rows are overwritten in order and masked past the current row.
    pub(super) fn decode(&self, enc: &[f32], language: Option<usize>) -> Result<String> {
        let cross = self.cross_cache(enc)?;
        let cache = decoder::resident_pairs(
            &self.be,
            self.cfg.dec,
            [self.cfg.dim as i64, TEXT_CTX as i64],
        )?;
        cache.clear();
        let g = Graph::new(self.be.api, self.be.max_nodes())?;
        let token = g.input_i32(&[1], &[0], "token");
        let pos = g.input_i32(&[1], &[0], "position");
        let mut mask = vec![0.; TEXT_CTX];
        let causal = g.input_f32(&[TEXT_CTX as i64, 1], &mask, "causal");
        let embed = self.weights.get("dec.token_embd.weight")?;
        let mut x = g.add(
            g.get_rows(embed, token),
            g.get_rows(self.weights.get("dec.pos_emb.weight")?, pos),
        );
        for i in 0..self.cfg.dec {
            let p = format!("dec.blocks.{i}");
            let h = self.norm(&g, x, &format!("{p}.norm_self"))?;
            let proj = |name| self.linear(&g, h, &format!("{p}.self_attn.{name}"));
            for (j, name) in ["k", "v"].into_iter().enumerate() {
                let updated = g
                    .set_rows(cache.tensor(2 * i + j), proj(name)?, pos)
                    .expect("ggml_set_rows checked at load");
                g.mark_output(updated);
            }
            let attend = |q, k, v, mask| {
                decoder::attention(&g, q, self.heads(&g, k), self.heads(&g, v), mask)
            };
            let o = attend(
                proj("q")?,
                cache.tensor(2 * i),
                cache.tensor(2 * i + 1),
                Some(causal),
            );
            x = g.add(x, self.linear(&g, o, &format!("{p}.self_attn.out"))?);
            let h = self.norm(&g, x, &format!("{p}.norm_cross"))?;
            let q = self.linear(&g, h, &format!("{p}.cross_attn.q"))?;
            let o = attend(q, cross.tensor(2 * i), cross.tensor(2 * i + 1), None);
            x = g.add(x, self.linear(&g, o, &format!("{p}.cross_attn.out"))?);
            x = self.ffn(&g, x, &p)?;
        }
        let logits = g.mul_mat(embed, self.norm(&g, x, "dec.final_norm")?);
        g.mark_output(logits);
        self.cfg.greedy(language, |i, id| {
            ensure!(!self.be.cancelled(), "Whisper transcription cancelled");
            decoder::step_mask(&mut mask, i);
            g.update_input_i32(0, &[id as i32]);
            g.update_input_i32(1, &[i as i32]);
            g.update_input_f32(2, &mask);
            g.compute(&self.be)?;
            Ok(g.output_f32(logits))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_frames_and_log_mel_match_whisper_stft() {
        let mut pcm = vec![0; 321];
        (pcm[0], pcm[1], pcm[160], pcm[320]) = (16384, -8192, 4096, -2048);
        let window: Vec<_> = (0..FFT)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / FFT as f32;
                (1. - a.cos()) / 2.
            })
            .collect();
        let dft = basis(&window);
        let mut energy = Vec::new();
        for frame in frames(&pcm).as_chunks::<FFT>().0 {
            // One-hot filterbank picking bins 0, 1, 50 and 200.
            let dot = |k: usize| {
                frame
                    .iter()
                    .zip(&dft[k * FFT..])
                    .map(|(x, y)| x * y)
                    .sum::<f32>()
            };
            for k in [0, 1, 50, 200] {
                energy.push(dot(k).powi(2) + dot(BINS + k).powi(2));
            }
        }
        // torch.stft after right-padding to 480000, periodic Hann, n_fft=400,
        // hop_length=160, center=True, pad_mode="reflect", last frame dropped.
        let expected = [
            [0.189233, 0.537786, 0.351919, -0.112078],
            [0.141888, 0.556752, 0.430160, -0.112078],
            [0.615660, 0.561940, 0.351919, -0.112078],
            [1.005116, 0.665762, 0.351919, -0.112078],
        ];
        let mel = log_mel(&energy, 4).unwrap();
        assert_eq!(mel.len(), 4 * FRAMES);
        for (row, want) in mel.as_chunks::<FRAMES>().0.iter().zip(expected) {
            for (a, b) in row.iter().zip(want) {
                assert!((a - b).abs() < 2e-5);
            }
            assert!(row[4..].iter().all(|v| (v + 0.994884).abs() < 2e-5));
        }
    }

    #[test]
    fn silence_depends_on_the_model_floor_not_exact_pcm_zeros() {
        assert!(log_mel(&[0., 1e-12, 1e-10], 3).is_none());
        let faint = log_mel(&[0., 1.01e-10, 0.], 3).unwrap();
        assert!(faint[FRAMES] > -1.5);
    }

    #[test]
    fn a_full_window_reflects_the_end_and_drops_the_last_frame() {
        let mut pcm = vec![0; FRAMES * HOP];
        pcm[479_959] = 2048;
        let frames = frames(&pcm);
        assert_eq!(frames.len(), FRAMES * FFT);
        assert_eq!(frames.last(), Some(&0.0625));
    }
}
