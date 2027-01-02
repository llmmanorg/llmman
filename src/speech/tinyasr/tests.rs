use super::*;
use decoder::{best, push, Hypothesis, Outputs, Predicted};

fn config(languages: &[(&str, &str)], pieces: &[&str]) -> Config {
    let languages = languages.iter().map(|&(code, own)| Language {
        code: code.into(),
        own: own.into(),
    });
    Config {
        languages: languages.collect(),
        pieces: pieces.iter().map(|&p| p.into()).collect(),
        shared: 2,
        size: 2,
        first_all: true,
        stacks: Vec::new(),
        zap: None,
        pos_dim: 48,
        context: 2,
        second_conv: 0,
        decoder: 4,
        joiner: 4,
        lstm: 0,
        durations: true,
    }
}

#[test]
fn a_language_is_one_of_the_pack() {
    let cfg = config(&[("en", ""), ("zh-Hans", ""), ("zh-Hant", "")], &[]);
    let index = |code| cfg.language(Some(code)).ok();
    assert_eq!(index(" EN "), Some(0));
    assert_eq!(index("ZH_hant"), Some(2));
    assert_eq!(index("zh"), Some(1));
    assert_eq!(index("en-US"), None);
    for (language, says) in [
        (None, "cannot detect"),
        (Some(""), "cannot detect"),
        (Some("Auto"), "cannot detect"),
        (Some("de"), "unsupported language \"de\""),
    ] {
        match cfg.language(language) {
            Err(Error::Invalid(m)) => {
                assert!(
                    m.contains(says) && m.ends_with("en, zh-Hans, zh-Hant"),
                    "{m}"
                );
            }
            _ => panic!("{language:?} was not refused"),
        }
    }
    let one = config(&[("ko", "")], &[]);
    assert_eq!(one.language(None).ok(), Some(0));
    assert_eq!(one.language(Some("auto")).ok(), Some(0));
    assert!(one.language(Some("ja")).is_err());
}

#[test]
fn pieces_make_text() {
    let cfg = config(&[], &["<blk>", "▁He", "llo", "▁", "you", "."]);
    assert_eq!(cfg.text(&[1, 2, 3, 4, 5]), "Hello you.");
    assert_eq!(cfg.text(&[]), "");
}

#[test]
fn a_language_has_its_own_tokens() {
    let pieces = ["<blk>", ",", "a", "b", "ї", "c", "ы", "d"];
    let cfg = config(&[("en", ""), ("uk", "їі"), ("ru", "ы")], &pieces);
    let tokens = |language| {
        let o = Outputs::new(&cfg, language);
        let n: usize = o.ranges.iter().map(|r| r.len()).sum();
        let ids: Vec<_> = (0..n).map(|row| o.id(row)).collect();
        let bar = o.bar.unwrap().iter().map(|&b| b == 0.).collect::<Vec<_>>();
        (ids, bar)
    };
    assert_eq!(tokens(0), (vec![0, 1, 2, 3], vec![true; 4]));
    assert_eq!(tokens(1), (vec![0, 1, 2, 3, 4, 5], vec![true; 6]));
    assert_eq!(tokens(2), (vec![0, 1, 2, 3, 6, 7], vec![true; 6]));
    let swapped = config(&[("en", ""), ("uk", "ы"), ("ru", "ї")], &pieces);
    let bar = Outputs::new(&swapped, 1).bar.unwrap();
    assert_eq!(bar, [0., 0., 0., 0., f32::NEG_INFINITY, 0.]);
}

#[test]
fn the_beam_keeps_the_best_and_joins_equal_texts() {
    let top = best([
        (1., 'a'),
        (3., 'b'),
        (2., 'c'),
        (3., 'd'),
        (0., 'e'),
        (1., 'f'),
    ]);
    assert_eq!(top, [(3., 'b'), (3., 'd'), (2., 'c'), (1., 'a')]);

    let hyp = |tokens: &[usize], p: f32| Hypothesis {
        tokens: tokens.to_vec(),
        score: p.ln(),
        state: std::rc::Rc::new(Predicted {
            lstm: Vec::new(),
            out: Vec::new(),
        }),
        pending: false,
    };
    let mut list = Vec::new();
    for h in [hyp(&[5], 0.25), hyp(&[5, 6], 0.1), hyp(&[5], 0.5)] {
        push(&mut list, h);
    }
    assert_eq!(list.len(), 2);
    assert!((list[0].score.exp() - 0.75).abs() < 1e-6);
}

#[test]
fn long_audio_is_cut_in_its_longest_pause() {
    let second = SAMPLE_RATE;
    let mut pcm: Vec<i16> = (0..50 * second).map(|i| (i % 200) as i16 * 50).collect();
    assert_eq!(clip_len(&pcm[..CLIP]), CLIP);
    // A short gap between words and a pause; the next is out of reach.
    pcm[6 * second..6 * second + 1600].fill(0);
    pcm[9 * second..9 * second + 2 * PAUSE].fill(0);
    pcm[16 * second..19 * second].fill(0);
    let cut = clip_len(&pcm);
    assert!((9 * second..9 * second + 2 * PAUSE).contains(&cut), "{cut}");
    let mut rest = pcm.as_slice();
    while rest.len() > CLIP {
        let n = clip_len(rest);
        assert!((CUT.start..=CUT.end).contains(&n));
        rest = &rest[n..];
    }
}

#[test]
fn softplus_is_accurate() {
    for i in -4000..4000 {
        let x = i as f32 * 0.025;
        let want = f64::from(x).exp().ln_1p() as f32;
        let error = (encoder::softplus(x) - want).abs();
        assert!(error <= 4e-7 * want.max(1.), "{x}: {error:e}");
    }
}

/// Values of dkaraush/tinyasr for the same samples.
#[test]
fn features_match_the_reference() {
    let sample = |i: i64| ((i * i * 7 + i * 31) % 20001 - 10000) as i16;
    let pcm: Vec<i16> = (0..4000)
        .map(|i| if i < 2400 { sample(i) } else { 0 })
        .collect();
    let mel = fbank::Fbank::new().features(&pcm);
    assert_eq!(mel.len(), 25 * fbank::BINS);
    for (frame, want) in [
        (0, [-3.4184, -2.5633, 0.1583, 2.6423, 3.6691]),
        (7, [-7.2207, -6.0788, -1.8023, 3.8247, 4.1623]),
        (14, [-6.7027, -7.4583, -1.3938, 1.2508, 4.5739]),
        (24, [-15.9424f32; 5]),
    ] {
        for (bin, want) in [0, 1, 20, 50, 79].into_iter().zip(want) {
            let got = mel[frame * fbank::BINS + bin];
            assert!((got - want).abs() < 2e-3, "{frame} {bin}: {got} {want}");
        }
    }
}

#[test]
fn positions_mirror_around_the_frame_itself() {
    let (t, dim) = (5, 8);
    let table = encoder::compact_positions(t, dim);
    let band = encoder::band_positions(t);
    assert_eq!(table[4 * dim..5 * dim], [1., 0., 1., 0., 1., 0., 1., 1.]);
    let n = band.len() / (2 * t - 1);
    assert_eq!(
        band[4 * n..5 * n],
        [vec![1.; n / 2], vec![0.; n / 2]].concat()
    );
    for lag in 1..t {
        let row = |v: &[f32], n: usize, r: usize| v[r * n..(r + 1) * n].to_vec();
        let (a, b) = (row(&table, dim, 4 - lag), row(&table, dim, 4 + lag));
        for f in 0..dim - 1 {
            assert_eq!(a[f], if f % 2 == 0 { b[f] } else { -b[f] });
        }
        let (a, b) = (row(&band, n, 4 - lag), row(&band, n, 4 + lag));
        assert!(a[..n / 2] == b[..n / 2]);
        assert!(a[n / 2..].iter().zip(&b[n / 2..]).all(|(a, b)| *a == -b));
    }
}

/// A directory with `pack.tzf.gz`, `clip.wav`, its `language`, and what
/// dkaraush/tinyasr gives for them: `encoded.f32`, the encoder's output
/// after the joiner's projection, and `text`.
#[test]
fn a_real_pack_matches_the_reference() -> Result<()> {
    let var = |name: &str| std::env::var_os(name).map(std::path::PathBuf::from);
    let (Some(ggml), Some(dir)) = (var("LLMMAN_GGML_DIR"), var("LLMMAN_TINYASR_REF")) else {
        return Ok(());
    };
    let api = Box::leak(Box::new(Api::load(&ggml)?));
    let gguf = tempfile::NamedTempFile::new()?;
    let pack = crate::hf::tzf::to_gguf(&std::fs::read(dir.join("pack.tzf.gz"))?)?;
    std::fs::write(gguf.path(), pack)?;
    let mut worker = Worker::load(gguf.path(), api, 4)?;
    let wav = std::fs::read(dir.join("clip.wav"))?;
    let pcm = crate::speech::server::decode_wav(&wav, &crate::speech::salm_server::limits());
    let pcm = pcm.unwrap();
    let language = std::fs::read_to_string(dir.join("language"))?;
    let language = worker.cfg.language(Some(&language)).unwrap();

    let want: Vec<f32> = std::fs::read(dir.join("encoded.f32"))?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let got = worker.encode(&worker.fbank.features(&pcm), language)?;
    assert_eq!(got.len(), want.len());
    let power: f32 = want.iter().map(|v| v * v).sum();
    let error: f32 = want.iter().zip(&got).map(|(a, b)| (a - b).powi(2)).sum();
    let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs());
    let worst = worst.fold(0., f32::max);
    let error = (error / power).sqrt();
    eprintln!("encoder: relative error {error:.2e}, largest difference {worst:.2e}");
    let limit = std::env::var("LLMMAN_TINYASR_TOLERANCE");
    assert!(error < limit.map_or(2e-3, |v| v.parse().unwrap()));

    let gone = Arc::new(AtomicBool::new(false));
    let (clips, _) = worker.transcribe(&pcm, Some(language), gone).unwrap();
    let text = crate::speech::server::join_clips(&clips);
    eprintln!("{text}");
    assert_eq!(text, std::fs::read_to_string(dir.join("text"))?.trim());
    Ok(())
}
