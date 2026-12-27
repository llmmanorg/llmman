use super::*;
use crate::gguf::{Info, Value};

fn header() -> Info {
    let mut info = Info::default();
    let m = &mut info.metadata;
    let tokens = [
        "åħ¬",
        "åľ",
        "Ĵ",
        "æķ",
        "£",
        "æŃ¥",
        "!",
        "Ġ",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|zh|>",
        "<|translate|>",
        "<|transcribe|>",
        "<|notimestamps|>",
        "<|0.00|>",
    ];
    let string = |s: &str| Value::String(s.into());
    m.insert(
        "tokenizer.ggml.tokens".into(),
        Value::Array(tokens.map(string).into()),
    );
    m.insert("tokenizer.ggml.model".into(), string("gpt2"));
    m.insert("tokenizer.ggml.eos_token_id".into(), Value::U32(8));
    m.insert("general.architecture".into(), string("whisper"));
    for side in ["encoder", "decoder"] {
        for (key, v) in [
            ("d_model", 64),
            ("n_heads", 1),
            ("ffn_dim", 256),
            ("n_layers", 1),
        ] {
            m.insert(format!("stt.whisper.{side}.{key}"), Value::U32(v));
        }
        m.insert(format!("stt.whisper.{side}.activation"), string("gelu"));
    }
    for (key, v) in [
        ("whisper.encoder.max_source_positions", 1500),
        ("whisper.encoder.num_mel_bins", 80),
        ("whisper.decoder.max_target_positions", 448),
        ("whisper.decoder.vocab_size", 16),
        ("whisper.sot_token_id", 9),
        ("whisper.translate_token_id", 12),
        ("whisper.transcribe_token_id", 13),
        ("whisper.no_timestamps_token_id", 14),
        ("frontend.sample_rate", 16000),
        ("frontend.n_fft", 400),
        ("frontend.win_length", 400),
        ("frontend.hop_length", 160),
        ("frontend.num_mels", 80),
        ("frontend.nb_max_frames", 3000),
        ("frontend.n_samples", 480000),
    ] {
        m.insert(format!("stt.{key}"), Value::U32(v));
    }
    for (key, s) in [
        ("type", "mel"),
        ("window", "hann_periodic"),
        ("normalize", "whisper_logmel"),
        ("pad_mode", "reflect"),
    ] {
        m.insert(format!("stt.frontend.{key}"), string(s));
    }
    for key in ["dither", "pre_emphasis"] {
        m.insert(format!("stt.frontend.{key}"), Value::F32(0.));
    }
    m.insert("stt.frontend.center".into(), Value::Bool(true));
    m.insert(
        "stt.whisper.decoder.tie_word_embeddings".into(),
        Value::Bool(true),
    );
    m.insert(
        "stt.whisper.decoder.scale_embedding".into(),
        Value::Bool(false),
    );
    m.insert(
        "stt.whisper.suppress_tokens".into(),
        Value::Array(vec![Value::I32(6)]),
    );
    m.insert(
        "stt.whisper.begin_suppress_tokens".into(),
        Value::Array(vec![Value::I32(7), Value::I32(8)]),
    );
    info
}

#[test]
fn language_hints_must_resolve_to_a_token_in_the_model() {
    let cfg = Config::from_info(&header()).unwrap();
    for hint in ["zh-TW", " ZH_hant_tw ", "Chinese", "mandarin"] {
        assert_eq!(cfg.language(Some(hint)).unwrap(), Some(11), "{hint}");
    }
    for hint in ["en_US", "english"] {
        assert_eq!(cfg.language(Some(hint)).unwrap(), Some(10), "{hint}");
    }
    for hint in ["French", "fr-CA", "zh-", "zh--TW", "-en", "Chinese-TW"] {
        assert!(
            matches!(cfg.language(Some(hint)), Err(Error::Invalid(_))),
            "{hint}"
        );
    }
    assert_eq!(language_code("Norwegian"), Some("no"));
    assert_eq!(language_code("Nynorsk"), Some("nn"));
    assert_eq!(language_code("Cantonese"), Some("yue"));
}

#[test]
fn greedy_transcription_suppresses_tokens_and_joins_utf8_bytes_before_decoding() {
    let cfg = Config::from_info(&header()).unwrap();
    let zh = cfg.language(Some("ZH")).unwrap();
    assert_eq!(zh, Some(11));
    assert!(matches!(cfg.language(Some("fr")), Err(Error::Invalid(_))));
    let mut seen = vec![];
    let (text, id) = cfg
        .greedy(zh, |pos, id| {
            seen.push(id);
            let mut v = vec![-1.; 16];
            v[6] = 8.; // suppressed on every step
            v[15] = 9.; // timestamp
            if pos == 0 {
                v[10] = 1.;
            } // the explicit language wins
            if pos == 3 {
                v[7] = 4.;
                v[8] = 3.;
            } // suppress leading blank and EOT
            if pos >= 3 {
                v[[0, 1, 2, 3, 4, 5, 8][pos - 3]] = 1.;
            }
            Ok(v)
        })
        .unwrap();
    assert_eq!(seen, [9, 11, 13, 14, 0, 1, 2, 3, 4, 5]);
    assert_eq!(id, 11);
    assert_eq!(text, "公園散步");
}

#[test]
fn no_speech_requires_both_a_strong_prediction_and_a_weak_transcript() {
    for name in ["<|nospeech|>", "<|nocaptions|>"] {
        let mut cfg = Config::from_info(&header()).unwrap();
        cfg.tokens.insert(cfg.no_timestamps, name.into());
        cfg.no_timestamps += 1;
        let decode = |language, silence, end| {
            cfg.greedy(language, |pos, _| {
                // A large offset tests stability. Of 17 tokens only six can start text.
                let mut scores = vec![1000.; cfg.tokens.len()];
                match pos {
                    0 => scores[14] += silence,
                    3 => scores[6] += 10., // suppressed
                    4 => scores[cfg.eot] += end,
                    _ => {}
                }
                Ok(scores)
            })
            .unwrap()
            .0
        };
        assert_eq!(decode(None, 4., 0.1), "");
        assert_eq!(decode(Some(11), 4., 0.1), "");
        // The same weak first token followed by a confident end averages above -1.
        assert_eq!(decode(None, 4., 10.), "公");
        // No speech is still the most likely token, but below the 0.6 threshold.
        assert_eq!(decode(None, 3., 0.1), "公");
    }
}

#[test]
fn automatic_language_selects_only_language_tokens_and_stops_at_the_context_limit() {
    let mut cfg = Config::from_info(&header()).unwrap();
    cfg.tokens[..6].fill("x".to_owned());
    assert_eq!(
        cfg.language(None).unwrap(),
        cfg.language(Some("auto")).unwrap()
    );
    let mut seen = vec![];
    let (text, id) = cfg
        .greedy(None, |pos, id| {
            seen.push(id);
            let mut v = vec![0.; 16];
            v[10] = 8.;
            v[11] = 7.;
            v[15] = 10.;
            if pos >= 3 {
                // Vary token IDs so the repetition guard doesn't end this clip.
                v[(pos * pos * pos / 257) % 6] = 1.;
            }
            Ok(v)
        })
        .unwrap();
    assert_eq!(id, 10);
    assert_eq!(&seen[..4], [9, 10, 13, 14]);
    assert_eq!(seen.len(), TEXT_CTX - 1);
    assert_eq!(text.len(), TEXT_CTX - 4);
}

#[test]
fn rejects_incompatible_metadata_and_tensor_shapes_before_compute() {
    use crate::mediagen::{
        ffi::ty,
        weights::{Index, TensorDesc},
    };
    for (key, value) in [
        ("stt.whisper.decoder.n_heads", Value::U32(2)),
        ("stt.frontend.win_length", Value::U32(512)),
        (
            "stt.whisper.decoder.tie_word_embeddings",
            Value::Bool(false),
        ),
        ("stt.whisper.sot_token_id", Value::U32(999)),
        (
            "stt.whisper.suppress_tokens",
            Value::Array(vec![Value::I32(-1)]),
        ),
    ] {
        let mut info = header();
        info.metadata.insert(key.into(), value);
        assert!(Config::from_info(&info).is_err(), "{key}");
    }
    let cfg = Config::from_info(&header()).unwrap();
    let mut idx = Index::default();
    idx.tensors.push(TensorDesc {
        name: "frontend.mel_filterbank".into(),
        ty: ty::F32,
        ne: vec![80, 201],
        offset: 0,
        nbytes: 0,
    });
    assert!(cfg.check(&idx).unwrap_err().to_string().contains("shape"));
    idx.tensors[0].ne.reverse();
    idx.tensors[0].ty = ty::Q8_0;
    assert!(cfg.check(&idx).unwrap_err().to_string().contains("type"));
}

#[test]
fn a_quiet_cut_avoids_mid_word_splits_without_adding_an_extra_clip() {
    let rate = server::SAMPLE_RATE;
    let max = server::CLIP_SECONDS * rate;
    let mut pcm = vec![1024; 3 * max + 1];
    pcm[14 * rate..14 * rate + rate / 50].fill(0);
    assert_eq!(clip_len(&pcm[..max]), max);
    assert_eq!(clip_len(&pcm[..max + 1]), 14 * rate);
    // The natural pause wins over an earlier, completely silent frame.
    pcm[15 * rate - rate / 50..15 * rate].fill(12);
    assert_eq!(clip_len(&pcm[..max + 1]), 15 * rate);
    for len in [max + 1, 2 * max - 1, 2 * max, 2 * max + 1, 3 * max + 1] {
        let mut rest = &pcm[..len];
        let mut count = 0;
        while !rest.is_empty() {
            let n = clip_len(rest);
            assert!((1..=max).contains(&n));
            rest = &rest[n..];
            count += 1;
        }
        assert_eq!(count, len.div_ceil(max));
    }
}

#[test]
fn quiet_cuts_and_silence_keep_their_time_in_the_transcript() {
    let cfg = Config::from_info(&header()).unwrap();
    let rate = server::SAMPLE_RATE;
    let mut pcm = vec![1024; server::CLIP_SECONDS * rate + 1];
    pcm[14 * rate..14 * rate + rate / 50].fill(0);
    let (clips, language) = cfg
        .clips(&pcm, None, |samples| {
            Ok((samples.len() != 14 * rate).then(|| ("你好".into(), 11)))
        })
        .unwrap();
    assert_eq!(language, "zh");
    assert_eq!(clips.len(), 2);
    assert_eq!(clips[0].end, 14 * rate);
    assert!(clips[0].text.is_empty());
    assert_eq!(clips[1].end, pcm.len());
    assert_eq!(server::join_clips(&clips), "你好");

    let mut ids = [10, 11].into_iter();
    let (_, first) = cfg
        .clips(&pcm, None, |_| Ok(ids.next().map(|id| ("a".into(), id))))
        .unwrap();
    assert_eq!(first, cfg.languages.iter().find(|l| l.1 == 10).unwrap().0);
    let (_, auto) = cfg
        .clips(&pcm, None, |_| Ok(Some((String::new(), 10))))
        .unwrap();
    assert_eq!(auto, "und");
    let (_, forced) = cfg.clips(&pcm, Some(11), |_| Ok(None)).unwrap();
    assert_eq!(forced, "zh");
}

#[test]
fn transcribes_a_wav_on_a_real_model() -> Result<()> {
    let var = |name: &str| std::env::var(name).ok();
    let (Some(dir), Some(gguf), Some(wav)) = (
        var("LLMMAN_GGML_DIR"),
        var("LLMMAN_WHISPER_GGUF"),
        var("LLMMAN_WHISPER_WAV"),
    ) else {
        return Ok(());
    };
    let api = Box::leak(Box::new(Api::load(Path::new(&dir))?));
    let mut worker = Worker::load(Path::new(&gguf), api, 4)?;
    let pcm =
        server::decode_wav(&std::fs::read(wav)?, &crate::speech::salm_server::limits()).unwrap();
    let language = worker
        .cfg
        .language(var("LLMMAN_WHISPER_LANG").as_deref())
        .unwrap();
    let (clips, _) = worker
        .transcribe(&pcm, language, Arc::new(AtomicBool::new(false)))
        .unwrap();
    let text = server::join_clips(&clips);
    eprintln!("{text}");
    if let Some(expected) = var("LLMMAN_WHISPER_EXPECTED") {
        assert_eq!(text, expected);
    }
    Ok(())
}
