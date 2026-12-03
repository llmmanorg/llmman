//! Word times from the CTC head's output and the decoder's transcript: the
//! words as CTC targets, a max-sum forced alignment over the frames, then
//! word and segment rows. The method is NeMo's `ctc_timestamp_utils`, as
//! NeMo-Speech.cpp ports it (Apache-2.0). NeMo bands the search around
//! anchors (unique token trigrams shared by the head's greedy output and
//! the transcript); here the anchors cut it into the rectangles between
//! them, which bounds the cells for an hour of audio.

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{bail, Result};

use super::bpe::Bpe;

/// Frames of slack on each side of an anchor interval: 1 s at 40 ms.
const MARGIN: usize = 25;
/// Cells (frames x states) one alignment may search: 4 bytes of emission and
/// one of back-pointer each.
pub const MAX_CELLS: usize = 150_000_000;
/// Seconds a word runs on past its last token (the head places a token where
/// its sound starts), but never past the next word's start.
const TAIL: f64 = 0.15;
/// A path score of this is "no path".
const NEG: f32 = f32::NEG_INFINITY;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    pub text: String,
    pub speaker: Option<u32>,
    /// The word's labels in [`Targets::labels`]; empty if none of its
    /// characters is in the vocabulary.
    pub tokens: Range<usize>,
    /// `tokens` without punctuation-only ones at either end (the head places
    /// those in the silence around the word); all of `tokens` for a
    /// punctuation-only word. The word's times are this range's.
    pub core: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Targets {
    pub units: Vec<Unit>,
    pub labels: Vec<u32>,
}

pub fn speaker_tag(word: &str) -> Option<u32> {
    let lower = word.to_ascii_lowercase();
    let n = lower.strip_prefix("<spk:")?.strip_suffix('>')?;
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    n.parse().ok()
}

/// Words and their speakers: whitespace splits, a `<spk:N>` tag starts a turn
/// and is not a word.
pub fn parse_words(transcript: &str) -> Vec<(String, Option<u32>)> {
    let mut speaker = None;
    let mut out = Vec::new();
    for w in transcript.split_whitespace() {
        match speaker_tag(w) {
            Some(n) => speaker = Some(n),
            None => out.push((w.to_owned(), speaker)),
        }
    }
    out
}

/// Each word is tokenized alone with its word start; an event tag that is a
/// user-defined piece stays that piece; characters outside the vocabulary
/// are dropped.
pub fn targets(bpe: &Bpe, transcript: &str) -> Targets {
    let mut units = Vec::new();
    let mut labels = Vec::new();
    for (text, speaker) in parse_words(transcript) {
        let start = labels.len();
        match bpe.user_piece(&text) {
            Some(id) => labels.push(id),
            None => labels.extend(bpe.encode(&text).into_iter().filter(|&t| t != bpe.unk())),
        }
        let mut core = start..labels.len();
        while core.len() > 1 && bpe.is_punctuation(labels[core.end - 1]) {
            core.end -= 1;
        }
        while core.len() > 1 && bpe.is_punctuation(labels[core.start]) {
            core.start += 1;
        }
        units.push(Unit {
            text,
            speaker,
            tokens: start..labels.len(),
            core,
        });
    }
    Targets { units, labels }
}

/// The non-blank tokens of a greedy output, collapsed as CTC does, with their start frames.
pub fn greedy_tokens(greedy: &[u32], blank: u32) -> Vec<(u32, usize)> {
    let mut out = Vec::new();
    let mut prev = blank;
    for (t, &id) in greedy.iter().enumerate() {
        if id != blank && id != prev {
            out.push((id, t));
        }
        prev = id;
    }
    out
}

/// `(target token, frame)` pairs from the unique trigrams the greedy tokens
/// and the target share, increasing in both.
pub fn anchors(greedy: &[(u32, usize)], labels: &[u32]) -> Vec<(usize, usize)> {
    fn count(seq: &[u32]) -> HashMap<[u32; 3], (usize, usize)> {
        let mut m: HashMap<[u32; 3], (usize, usize)> = HashMap::new();
        for (i, w) in seq.windows(3).enumerate() {
            m.entry([w[0], w[1], w[2]])
                .and_modify(|e| e.0 += 1)
                .or_insert((1, i));
        }
        m
    }
    let g_ids: Vec<u32> = greedy.iter().map(|g| g.0).collect();
    let (gm, tm) = (count(&g_ids), count(labels));
    let mut pairs: Vec<(usize, usize)> = gm
        .iter()
        .filter(|(_, v)| v.0 == 1)
        .filter_map(|(k, v)| tm.get(k).filter(|t| t.0 == 1).map(|t| (v.1, t.1)))
        .collect();
    pairs.sort_unstable();
    let mut tails: Vec<usize> = Vec::new(); // index into pairs of each length's best tail
    let mut prev: Vec<Option<usize>> = vec![None; pairs.len()];
    for i in 0..pairs.len() {
        let pos = tails.partition_point(|&j| pairs[j].1 < pairs[i].1);
        prev[i] = pos.checked_sub(1).map(|p| tails[p]);
        if pos == tails.len() {
            tails.push(i);
        } else {
            tails[pos] = i;
        }
    }
    let mut chain = Vec::new();
    let mut at = tails.last().copied();
    while let Some(i) = at {
        chain.push(pairs[i]);
        at = prev[i];
    }
    chain.reverse();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (g, n) in chain {
        for k in 0..3 {
            let a = (n + k, greedy[g + k].1);
            if out.last().is_none_or(|l| a.0 > l.0 && a.1 >= l.1) {
                out.push(a);
            }
        }
    }
    out
}

/// The cells the search visits: per frame a contiguous range of states
/// `lo[t]..=hi[t]` of the blank-expanded target (state `2n + 1` is token `n`,
/// even states are blanks), stored back to back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Band {
    pub states: usize,
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub start: Vec<usize>,
    pub cells: usize,
}

impl Band {
    pub fn cell(&self, t: usize, s: usize) -> Option<usize> {
        (s >= self.lo[t] as usize && s <= self.hi[t] as usize)
            .then(|| self.start[t] + s - self.lo[t] as usize)
    }

    pub fn frames(&self) -> usize {
        self.lo.len()
    }

    fn from_ranges(states: usize, lo: Vec<u32>, hi: Vec<u32>) -> Result<Band> {
        let mut start = Vec::with_capacity(lo.len());
        let mut cells = 0usize;
        for (l, h) in lo.iter().zip(&hi) {
            start.push(cells);
            cells += (*h - *l) as usize + 1;
        }
        if cells > MAX_CELLS {
            bail!("the alignment needs {cells} cells, the limit is {MAX_CELLS}");
        }
        Ok(Band {
            states,
            lo,
            hi,
            start,
            cells,
        })
    }
}

/// The rectangles between consecutive `anchors` (with [`MARGIN`] frames of
/// slack), or the whole lattice without anchors when it fits, else NeMo's
/// diagonal band of half-width `max(100, 0.1 * states)`, narrowed to fit
/// [`MAX_CELLS`].
pub fn plan_band(frames: usize, n_labels: usize, anchors: &[(usize, usize)]) -> Result<Band> {
    let states = 2 * n_labels + 1;
    if frames == 0 {
        bail!("no frames");
    }
    if frames < n_labels {
        bail!("{frames} frames cannot hold {n_labels} tokens");
    }
    let mut lo = vec![u32::MAX; frames];
    let mut hi = vec![0u32; frames];
    let mut cover = |f0: usize, f1: usize, s0: usize, s1: usize| {
        for t in f0.min(frames)..(f1 + 1).min(frames) {
            lo[t] = lo[t].min(s0 as u32);
            hi[t] = hi[t].max(s1 as u32);
        }
    };
    if !anchors.is_empty() {
        let mut points = vec![(0usize, 0usize)];
        points.extend(anchors.iter().map(|&(n, f)| (2 * n + 1, f)));
        points.push((states - 1, frames - 1));
        for w in points.windows(2) {
            let ((sa, fa), (sb, fb)) = (w[0], w[1]);
            cover(fa.saturating_sub(MARGIN), fb + MARGIN, sa, sb);
        }
    } else if frames.saturating_mul(states) <= MAX_CELLS {
        cover(0, frames - 1, 0, states - 1);
    } else {
        let half = (states / 10)
            .max(100)
            .min(MAX_CELLS / (2 * frames + 1))
            .max(16);
        for t in 0..frames {
            let c = t * states / frames;
            lo[t] = c.saturating_sub(half) as u32;
            hi[t] = (c + half).min(states - 1) as u32;
        }
        lo[0] = 0;
        hi[frames - 1] = (states - 1) as u32;
    }
    Band::from_ranges(states, lo, hi)
}

/// Max-sum path through the band: the state of every frame, or `None` if
/// there is no path. `emission` holds the log-probability of each cell (see
/// [`Band::cell`]). Ties prefer staying, then stepping, then skipping.
pub fn viterbi(band: &Band, labels: &[u32], emission: &[f32]) -> Option<Vec<u32>> {
    let frames = band.frames();
    let states = band.states;
    let mut bp = vec![0u8; band.cells];
    let width = |t: usize| (band.hi[t] - band.lo[t]) as usize + 1;
    let mut prev = vec![NEG; width(0)];
    for s in band.lo[0] as usize..=band.hi[0] as usize {
        if s <= 1 {
            prev[s - band.lo[0] as usize] = emission[band.start[0] + s - band.lo[0] as usize];
        }
    }
    for t in 1..frames {
        let (lo, hi) = (band.lo[t] as usize, band.hi[t] as usize);
        let (plo, phi) = (band.lo[t - 1] as usize, band.hi[t - 1] as usize);
        let at = |s: usize| (s >= plo && s <= phi).then(|| prev[s - plo]);
        let mut cur = vec![NEG; hi - lo + 1];
        for s in lo..=hi {
            let mut best = at(s).unwrap_or(NEG);
            let mut code = 0u8;
            if s >= 1 {
                if let Some(v) = at(s - 1).filter(|&v| v > best) {
                    best = v;
                    code = 1;
                }
            }
            if s >= 3 && s % 2 == 1 {
                let n = (s - 1) / 2;
                if labels[n] != labels[n - 1] {
                    if let Some(v) = at(s - 2).filter(|&v| v > best) {
                        best = v;
                        code = 2;
                    }
                }
            }
            let i = s - lo;
            bp[band.start[t] + i] = code;
            cur[i] = if best == NEG {
                NEG
            } else {
                best + emission[band.start[t] + i]
            };
        }
        prev = cur;
    }
    let last = frames - 1;
    let (lo, hi) = (band.lo[last] as usize, band.hi[last] as usize);
    let mut s = None;
    let mut best = NEG;
    for cand in [states - 1, states.saturating_sub(2)] {
        if cand >= lo && cand <= hi && prev[cand - lo] > best {
            best = prev[cand - lo];
            s = Some(cand);
        }
    }
    let mut s = s?;
    let mut path = vec![0u32; frames];
    for t in (0..frames).rev() {
        path[t] = s as u32;
        if t > 0 {
            s -= match bp[band.start[t] + s - band.lo[t] as usize] {
                0 => 0,
                1 => 1,
                _ => 2,
            };
        }
    }
    Some(path)
}

/// The path through the anchored band, else through the unanchored one: a
/// misplaced anchor can leave the anchored band without a path or over the
/// cell cap. `emission` computes a band's cell values.
pub fn forced_path(
    frames: usize,
    labels: &[u32],
    anchors: &[(usize, usize)],
    mut emission: impl FnMut(&Band) -> Result<Vec<f32>>,
) -> Result<Vec<u32>> {
    if !anchors.is_empty() {
        if let Ok(band) = plan_band(frames, labels.len(), anchors) {
            if let Some(path) = viterbi(&band, labels, &emission(&band)?) {
                return Ok(path);
            }
        }
    }
    let band = plan_band(frames, labels.len(), &[])?;
    viterbi(&band, labels, &emission(&band)?).ok_or_else(|| {
        anyhow::anyhow!("no alignment of {} tokens to {frames} frames", labels.len())
    })
}

pub fn token_spans(path: &[u32], n_labels: usize) -> Vec<Range<usize>> {
    let unseen = Range {
        start: usize::MAX,
        end: 0,
    };
    let mut spans = vec![unseen; n_labels];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let n = (s as usize - 1) / 2;
            spans[n].start = spans[n].start.min(t);
            spans[n].end = t + 1;
        }
    }
    spans
}

#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<u32>,
}

/// A word runs from its first token's first frame to its last token's last
/// frame (plus [`TAIL`]); one without tokens takes the instant its
/// neighbours meet. `step` is seconds per frame, `duration` the ceiling of
/// every time.
pub fn word_rows(targets: &Targets, spans: &[Range<usize>], step: f64, duration: f64) -> Vec<Word> {
    let time = |f: usize| (f as f64 * step).min(duration);
    let mut words: Vec<Word> = targets
        .units
        .iter()
        .map(|u| {
            let (start, end) = if u.tokens.is_empty() {
                (0.0, 0.0)
            } else {
                (
                    time(spans[u.core.start].start),
                    time(spans[u.core.end - 1].end),
                )
            };
            Word {
                text: u.text.clone(),
                start,
                end,
                speaker: u.speaker,
            }
        })
        .collect();
    let mut next_start = duration;
    for (w, u) in words.iter_mut().zip(&targets.units).rev() {
        if !u.tokens.is_empty() {
            let grown = (w.end + TAIL).min(next_start).min(duration);
            w.end = grown.max(w.end.min(next_start));
            next_start = w.start;
        }
    }
    let mut prev_end = 0.0f64;
    for i in 0..words.len() {
        if targets.units[i].tokens.is_empty() {
            let next = words[i..]
                .iter()
                .zip(&targets.units[i..])
                .find(|(_, u)| !u.tokens.is_empty())
                .map_or(duration, |(w, _)| w.start);
            let at = prev_end.min(next);
            words[i].start = at;
            words[i].end = at;
        }
        prev_end = words[i].end;
    }
    words
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<u32>,
    pub words: Range<usize>,
}

/// Abbreviations whose period does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "no", "fig",
];

/// Final `.`, `?`, `!`, `…`, `。！？` (closing quotes and brackets skipped),
/// but not an abbreviation or an initial.
pub fn ends_sentence(word: &str) -> bool {
    let w = word.trim_end_matches(['"', '\'', ')', ']', '”', '’', '»']);
    let Some(last) = w.chars().last() else {
        return false;
    };
    if matches!(last, '?' | '!' | '…' | '。' | '？' | '！') {
        return true;
    }
    if last != '.' {
        return false;
    }
    let stem = w.trim_end_matches('.');
    let lower = stem.to_lowercase();
    let initial = stem.chars().count() == 1 && stem.chars().all(char::is_uppercase);
    !(initial || ABBREVIATIONS.contains(&lower.as_str()) || stem.contains('.'))
}

pub fn segments(words: &[Word]) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut from = 0;
    for (i, w) in words.iter().enumerate() {
        let last = i + 1 == words.len();
        let turn = !last && words[i + 1].speaker != w.speaker;
        if last || turn || ends_sentence(&w.text) {
            let run = &words[from..=i];
            out.push(Segment {
                text: run
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
                start: run[0].start,
                end: w.end,
                speaker: run[0].speaker,
                words: from..i + 1,
            });
            from = i + 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(ids: &[u32]) -> Vec<(u32, usize)> {
        ids.iter().enumerate().map(|(i, &t)| (t, i * 3)).collect()
    }

    #[test]
    fn speaker_tags_are_not_words() {
        assert_eq!(speaker_tag("<spk:0>"), Some(0));
        assert_eq!(speaker_tag("<SPK:12>"), Some(12));
        for no in ["<spk:>", "<spk:a>", "spk:1", "<ev:laughter>", "<spk:1>x"] {
            assert_eq!(speaker_tag(no), None, "{no}");
        }
        let words = parse_words("hello <spk:0> hi there <spk:1> yes");
        assert_eq!(
            words,
            vec![
                ("hello".into(), None),
                ("hi".into(), Some(0)),
                ("there".into(), Some(0)),
                ("yes".into(), Some(1)),
            ]
        );
    }

    #[test]
    fn greedy_output_collapses_repeats_and_blanks() {
        let g = [9, 1, 1, 9, 1, 2, 2, 9, 9, 3];
        assert_eq!(greedy_tokens(&g, 9), vec![(1, 1), (1, 4), (2, 5), (3, 9)]);
    }

    #[test]
    fn anchors_are_unique_shared_trigrams_in_increasing_order() {
        let target = [10, 11, 12, 20, 21, 22, 10, 11, 12, 30, 31, 32];
        let greedy = toks(&target);
        let a = anchors(&greedy, &target);
        // the repeated trigram (10 11 12) is no anchor
        let idx: Vec<usize> = a.iter().map(|x| x.0).collect();
        assert_eq!(idx, (1..=11).collect::<Vec<_>>());
        assert!(a.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
        // a greedy output with an error in the middle still anchors the rest
        let mut bad = target.to_vec();
        bad[4] = 99;
        let a = anchors(&toks(&bad), &target);
        let idx: Vec<usize> = a.iter().map(|x| x.0).collect();
        assert_eq!(idx, vec![1, 2, 3, 5, 6, 7, 8, 9, 10, 11]);
        assert!(anchors(&[], &target).is_empty());
    }

    /// Spikes for token `n` at frame `at[n]`, blanks elsewhere, in the band's cell layout.
    fn spiky(band: &Band, labels: &[u32], at: &[usize]) -> Vec<f32> {
        let mut em = vec![-20.0f32; band.cells];
        for t in 0..band.frames() {
            for s in band.lo[t] as usize..=band.hi[t] as usize {
                let i = band.cell(t, s).unwrap();
                em[i] = if s % 2 == 0 {
                    if at.contains(&t) {
                        -20.0
                    } else {
                        -0.01
                    }
                } else {
                    let n = (s - 1) / 2;
                    if at[n] == t {
                        -0.01
                    } else {
                        -20.0
                    }
                };
            }
        }
        let _ = labels;
        em
    }

    #[test]
    fn the_full_lattice_places_each_token_at_its_spike() {
        let labels = [5, 6, 6, 7];
        let at = [3, 8, 12, 20];
        let band = plan_band(30, labels.len(), &[]).unwrap();
        assert_eq!(band.cells, 30 * 9);
        let em = spiky(&band, &labels, &at);
        let path = viterbi(&band, &labels, &em).unwrap();
        let spans = token_spans(&path, labels.len());
        for (n, f) in at.iter().enumerate() {
            assert_eq!(spans[n], *f..f + 1, "token {n}");
        }
    }

    #[test]
    fn anchors_give_the_same_path_in_a_fraction_of_the_cells() {
        let labels: Vec<u32> = (0..40).collect();
        let at: Vec<usize> = (0..40).map(|n| 10 + n * 7).collect();
        let frames = 320;
        let full = plan_band(frames, labels.len(), &[]).unwrap();
        let anchors: Vec<(usize, usize)> = (0..40).step_by(3).map(|n| (n, at[n])).collect();
        let narrow = plan_band(frames, labels.len(), &anchors).unwrap();
        assert!(
            narrow.cells * 2 < full.cells,
            "{} vs {}",
            narrow.cells,
            full.cells
        );
        let a = viterbi(&full, &labels, &spiky(&full, &labels, &at)).unwrap();
        let b = viterbi(&narrow, &labels, &spiky(&narrow, &labels, &at)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn a_misplaced_anchor_falls_back_to_the_unanchored_band() {
        let labels: Vec<u32> = (0..100).collect();
        let at: Vec<usize> = (0..100).map(|n| 2 + n).collect();
        let bad = [(97, 0), (98, 1), (99, 2)];
        let frames = 150;
        let band = plan_band(frames, labels.len(), &bad).unwrap();
        assert!(viterbi(&band, &labels, &spiky(&band, &labels, &at)).is_none());
        let path = forced_path(frames, &labels, &bad, |b| Ok(spiky(b, &labels, &at))).unwrap();
        let spans = token_spans(&path, labels.len());
        assert_eq!(spans[0], 2..3);
        assert_eq!(spans[99], 101..102);
        // without a path anywhere the error says so
        assert!(forced_path(2, &[4, 4], &[], |b| Ok(vec![-0.1; b.cells])).is_err());
    }

    #[test]
    fn too_few_frames_have_no_path() {
        let labels = [4, 4];
        let band = plan_band(2, 2, &[]).unwrap();
        let em = vec![-0.1; band.cells];
        assert!(viterbi(&band, &labels, &em).is_none());
        assert!(plan_band(1, 2, &[]).is_err());
        assert!(plan_band(0, 0, &[]).is_err());
    }

    #[test]
    fn the_diagonal_band_covers_the_ends_and_stays_within_the_cap() {
        // a lattice larger than the cap falls back to the diagonal
        let frames = 40_000;
        let labels = 20_000;
        let band = plan_band(frames, labels, &[]).unwrap();
        assert!(band.cells <= MAX_CELLS);
        assert_eq!(band.lo[0], 0);
        assert_eq!(band.hi[frames - 1] as usize, 2 * labels);
    }

    #[test]
    fn words_span_their_tokens_and_untokenized_words_sit_between() {
        let t = Targets {
            units: vec![
                Unit {
                    text: "a".into(),
                    speaker: None,
                    tokens: 0..2,
                    core: 0..2,
                },
                Unit {
                    text: "¿".into(),
                    speaker: None,
                    tokens: 2..2,
                    core: 2..2,
                },
                Unit {
                    text: "b".into(),
                    speaker: Some(1),
                    tokens: 2..3,
                    core: 2..3,
                },
            ],
            labels: vec![1, 2, 3],
        };
        let spans = [10..11, 14..15, 30..31];
        let w = word_rows(&t, &spans, 0.04, 2.0);
        assert!((w[0].start - 0.4).abs() < 1e-9 && (w[0].end - 0.75).abs() < 1e-9);
        assert!((w[2].start - 1.2).abs() < 1e-9 && w[2].speaker == Some(1));
        assert!(w[1].start >= w[0].end - 1e-9 && w[1].end <= w[2].start + 1e-9);
        let w = word_rows(&t, &[10..11, 14..15, 90..91], 0.04, 2.0);
        assert!(w[2].start <= 2.0 && w[2].end <= 2.0);
    }

    #[test]
    fn a_words_times_leave_out_its_punctuation_tokens() {
        let t = Targets {
            units: vec![Unit {
                text: "well.".into(),
                speaker: None,
                tokens: 0..3,
                core: 0..2,
            }],
            labels: vec![1, 2, 3],
        };
        // the full stop is spiked 0.4 s after the word
        let w = word_rows(&t, &[10..11, 12..13, 22..23], 0.04, 2.0);
        assert!((w[0].start - 0.4).abs() < 1e-9);
        assert!((w[0].end - (0.52 + TAIL)).abs() < 1e-9, "{}", w[0].end);
    }

    #[test]
    fn sentences_end_at_terminal_punctuation_but_not_abbreviations() {
        for yes in ["well.", "why?", "no!", "done.\"", "so…", "end.)"] {
            assert!(ends_sentence(yes), "{yes}");
        }
        for no in ["Dr.", "Mr.", "e.g.", "U.S.", "J.", "comma,", "3.5", "plain"] {
            assert!(!ends_sentence(no), "{no}");
        }
    }

    #[test]
    fn segments_split_at_sentences_and_speaker_turns() {
        let w = |text: &str, start: f64, speaker: Option<u32>| Word {
            text: text.into(),
            start,
            end: start + 0.5,
            speaker,
        };
        let words = vec![
            w("Hi", 0.0, Some(0)),
            w("there.", 0.6, Some(0)),
            w("How", 1.5, Some(0)),
            w("are", 2.1, Some(1)),
            w("you?", 2.7, Some(1)),
        ];
        let seg = segments(&words);
        let texts: Vec<&str> = seg.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, vec!["Hi there.", "How", "are you?"]);
        assert_eq!(seg[0].words, 0..2);
        assert_eq!(seg[2].speaker, Some(1));
        assert!((seg[2].end - 3.2).abs() < 1e-9);
        assert!(segments(&[]).is_empty());
    }
}
