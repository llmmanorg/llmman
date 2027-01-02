//! Kaldi's log-mel filterbank, as the packs were trained on it.
use std::f64::consts::TAU;

use crate::speech::mel::{fft, twiddles, Complex};

pub(super) const BINS: usize = 80;
const WINDOW: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;

pub(super) struct Fbank {
    window: Vec<f64>,
    twiddles: Vec<Complex>,
    /// The first FFT bin of each mel bin, and the weights from there on.
    mel: Vec<(usize, Vec<f64>)>,
}

impl Fbank {
    pub fn new() -> Self {
        let scale = |hz: f64| 1127. * (1. + hz / 700.).ln();
        let (low, high) = (scale(20.), scale(7600.));
        let step = (high - low) / (BINS + 1) as f64;
        let mel = (0..BINS).map(|bin| {
            let left = low + bin as f64 * step;
            let weights: Vec<_> = (0..FFT / 2)
                .map(|i| (scale(i as f64 * 16_000. / FFT as f64) - left) / step)
                .map(|up| up.min(2. - up).max(0.))
                .collect();
            let start = weights.iter().position(|&w| w > 0.).unwrap_or(0);
            let end = weights.iter().rposition(|&w| w > 0.).map_or(0, |i| i + 1);
            (start, weights[start..end.max(start)].to_vec())
        });
        Fbank {
            // The Povey window.
            window: (0..WINDOW)
                .map(|i| (0.5 - 0.5 * (TAU * i as f64 / (WINDOW - 1) as f64).cos()).powf(0.85))
                .collect(),
            twiddles: twiddles(FFT),
            mel: mel.collect(),
        }
    }

    /// `BINS` values for every 10 ms of `pcm`; the ends are mirrored.
    pub fn features(&self, pcm: &[i16]) -> Vec<f32> {
        let n = pcm.len() as i64;
        let frames = (pcm.len() + HOP / 2) / HOP;
        let mut out = Vec::with_capacity(frames * BINS);
        let mut buf = vec![Complex::default(); FFT];
        for t in 0..frames {
            let start = (t * HOP + HOP / 2) as i64 - WINDOW as i64 / 2;
            buf.fill(Complex::default());
            for (i, c) in buf[..WINDOW].iter_mut().enumerate() {
                let mut at = start + i as i64;
                while !(0..n).contains(&at) {
                    at = if at < 0 { -at - 1 } else { 2 * n - 1 - at };
                }
                c.re = f64::from(pcm[at as usize]) / 32768.;
            }
            let mean = buf[..WINDOW].iter().map(|c| c.re).sum::<f64>() / WINDOW as f64;
            let mut last = buf[0].re - mean;
            for (c, w) in buf.iter_mut().zip(&self.window) {
                let v = c.re - mean;
                c.re = (v - 0.97 * last) * w;
                last = v;
            }
            fft(&mut buf, &self.twiddles);
            out.extend(self.mel.iter().map(|(start, weights)| {
                let bins = buf[*start..].iter().zip(weights);
                let energy: f64 = bins.map(|(c, w)| (c.re * c.re + c.im * c.im) * w).sum();
                energy.max(f32::EPSILON.into()).ln() as f32
            }));
        }
        out
    }
}
