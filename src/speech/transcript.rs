//! Reply formats of the speech-LM worker's transcription routes (`json`, `text`,
//! `verbose_json`, `srt`, `vtt`). Times come from [`super::align`]; this only renders them.

use serde_json::{json, Value};

use super::align::{Segment, Word};

/// `response_format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl Format {
    pub const ALL: &'static str = "json, text, verbose_json, srt and vtt";

    pub fn parse(s: &str) -> Option<Format> {
        Some(match s {
            "json" => Format::Json,
            "text" => Format::Text,
            "verbose_json" => Format::VerboseJson,
            "srt" => Format::Srt,
            "vtt" => Format::Vtt,
            _ => return None,
        })
    }

    /// Whether the reply carries times, so the CTC alignment must run.
    pub fn needs_timing(self) -> bool {
        matches!(self, Format::VerboseJson | Format::Srt | Format::Vtt)
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Format::Json | Format::VerboseJson => "application/json",
            Format::Text => "text/plain; charset=utf-8",
            Format::Srt => "application/x-subrip; charset=utf-8",
            Format::Vtt => "text/vtt; charset=utf-8",
        }
    }
}

/// `timestamp_granularities[]`: segments by default, words when asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Granularity {
    pub word: bool,
    pub segment: bool,
}

impl Granularity {
    /// `Err` holds the first unknown value; no value means segments, as in OpenAI's API.
    pub fn parse(values: &[String]) -> Result<Granularity, String> {
        if values.is_empty() {
            return Ok(Granularity {
                word: false,
                segment: true,
            });
        }
        let mut g = Granularity {
            word: false,
            segment: false,
        };
        for v in values {
            match v.as_str() {
                "word" => g.word = true,
                "segment" => g.segment = true,
                other => {
                    return Err(format!(
                    "timestamp_granularities {other:?} is not supported, only word and segment are"
                ))
                }
            }
        }
        Ok(g)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Timing {
    pub words: Vec<Word>,
    pub segments: Vec<Segment>,
    pub duration: f64,
}

/// Seconds rounded to milliseconds.
fn secs(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// `spk:N`, a speaker's label in the replies.
pub fn speaker_label(n: u32) -> String {
    format!("spk:{n}")
}

/// OpenAI's `verbose_json`. `seek` is always 0 (no 30 s seeks); token ids,
/// log-probabilities and no-speech probabilities are omitted, the model has none.
pub fn verbose_json(
    task: &str,
    language: &str,
    text: &str,
    timing: &Timing,
    gran: Granularity,
) -> Value {
    let mut out = json!({
        "task": task,
        "language": language,
        "duration": secs(timing.duration),
        "text": text,
    });
    if gran.word {
        out["words"] = Value::Array(
            timing
                .words
                .iter()
                .map(|w| {
                    let mut v = json!({"word": w.text, "start": secs(w.start), "end": secs(w.end)});
                    if let Some(n) = w.speaker {
                        v["speaker"] = json!(speaker_label(n));
                    }
                    v
                })
                .collect(),
        );
    }
    if gran.segment {
        out["segments"] = Value::Array(
            timing
                .segments
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let mut v = json!({
                        "id": i, "seek": 0, "start": secs(s.start), "end": secs(s.end),
                        "text": s.text,
                    });
                    if let Some(n) = s.speaker {
                        v["speaker"] = json!(speaker_label(n));
                    }
                    v
                })
                .collect(),
        );
    }
    out
}

fn clock(x: f64, sep: char) -> String {
    let ms = (x.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{sep}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// SubRip cues, one per segment; a speaker is a `spk:N: ` prefix.
pub fn srt(segments: &[Segment]) -> String {
    let mut out = String::new();
    for (i, s) in segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}{}\n\n",
            i + 1,
            clock(s.start, ','),
            clock(s.end, ','),
            s.speaker
                .map(|n| format!("{}: ", speaker_label(n)))
                .unwrap_or_default(),
            s.text
        ));
    }
    out
}

/// WebVTT cues, one per segment; a speaker is a voice span `<v spk:N>`.
pub fn vtt(segments: &[Segment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for s in segments {
        let text = s
            .text
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace("-->", "--&gt;");
        let text = match s.speaker {
            Some(n) => format!("<v {}>{text}", speaker_label(n)),
            None => text,
        };
        out.push_str(&format!(
            "{} --> {}\n{text}\n\n",
            clock(s.start, '.'),
            clock(s.end, '.')
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing() -> Timing {
        let words = vec![
            Word {
                text: "Hi".into(),
                start: 0.1234,
                end: 0.5,
                speaker: Some(0),
            },
            Word {
                text: "there.".into(),
                start: 0.6,
                end: 1.0,
                speaker: Some(0),
            },
            Word {
                text: "A&B".into(),
                start: 3725.5,
                end: 3726.0,
                speaker: None,
            },
        ];
        let segments = vec![
            Segment {
                text: "Hi there.".into(),
                start: 0.1234,
                end: 1.0,
                speaker: Some(0),
                words: 0..2,
            },
            Segment {
                text: "A&B".into(),
                start: 3725.5,
                end: 3726.0,
                speaker: None,
                words: 2..3,
            },
        ];
        Timing {
            words,
            segments,
            duration: 3726.0,
        }
    }

    #[test]
    fn formats_parse_and_say_which_need_times() {
        for (name, f) in [
            ("json", Format::Json),
            ("text", Format::Text),
            ("verbose_json", Format::VerboseJson),
            ("srt", Format::Srt),
            ("vtt", Format::Vtt),
        ] {
            assert_eq!(Format::parse(name), Some(f));
        }
        assert_eq!(Format::parse("diarized_json"), None);
        assert!(Format::Srt.needs_timing() && Format::VerboseJson.needs_timing());
        assert!(!Format::Json.needs_timing() && !Format::Text.needs_timing());
    }

    #[test]
    fn granularities_default_to_segments() {
        let g = Granularity::parse(&[]).unwrap();
        assert!(g.segment && !g.word);
        let g = Granularity::parse(&["word".into()]).unwrap();
        assert!(g.word && !g.segment);
        let g = Granularity::parse(&["word".into(), "segment".into()]).unwrap();
        assert!(g.word && g.segment);
        assert!(Granularity::parse(&["char".into()])
            .unwrap_err()
            .contains("char"));
    }

    #[test]
    fn verbose_json_has_what_was_asked_in_milliseconds() {
        let t = timing();
        let seg = verbose_json(
            "transcribe",
            "und",
            "Hi there. A&B",
            &t,
            Granularity::parse(&[]).unwrap(),
        );
        assert_eq!(seg["task"], "transcribe");
        assert_eq!(seg["language"], "und");
        assert_eq!(seg["duration"], 3726.0);
        assert!(seg.get("words").is_none());
        assert_eq!(seg["segments"][0]["start"], 0.123);
        assert_eq!(seg["segments"][0]["speaker"], "spk:0");
        assert!(seg["segments"][1].get("speaker").is_none());
        assert_eq!(seg["segments"][1]["id"], 1);
        let both = Granularity {
            word: true,
            segment: true,
        };
        let v = verbose_json("transcribe", "en", "x", &t, both);
        assert_eq!(v["words"][1]["word"], "there.");
        assert_eq!(v["words"][2]["start"], 3725.5);
        let words_only = Granularity {
            word: true,
            segment: false,
        };
        assert!(verbose_json("transcribe", "en", "x", &t, words_only)
            .get("segments")
            .is_none());
    }

    #[test]
    fn subtitles_use_each_formats_clock_and_speaker_marks() {
        let t = timing();
        let s = srt(&t.segments);
        assert!(
            s.starts_with("1\n00:00:00,123 --> 00:00:01,000\nspk:0: Hi there.\n\n2\n"),
            "{s}"
        );
        assert!(s.contains("01:02:05,500 --> 01:02:06,000\nA&B\n"), "{s}");
        let v = vtt(&t.segments);
        assert!(
            v.starts_with("WEBVTT\n\n00:00:00.123 --> 00:00:01.000\n<v spk:0>Hi there.\n\n"),
            "{v}"
        );
        assert!(v.contains("A&amp;B"), "{v}");
        let arrow = Segment {
            text: "up --> down".into(),
            ..t.segments[0].clone()
        };
        assert!(vtt(&[arrow]).contains("up --&gt; down"));
        assert_eq!(srt(&[]), "");
    }
}
