//! Repeat-loop guard of the speech-LM decode: ends a generation stuck in a cycle
//! before it runs to the token budget. Rules follow NVIDIA's NeMo-Speech.cpp
//! (Apache-2.0, `salm_guards`): a short-period rule on the last tokens and a replay
//! rule over 16-token n-grams. A logit repetition penalty is not used: it would
//! corrupt transcripts of speech that repeats words itself.
//!
//! The replay rule stays silent until the decode is `replay_after` tokens
//! (see [`super::salm::replay_floor`]): a chorus is legitimate, only text beyond
//! what the audio can hold is a runaway. The period rule is not gated.
//! On a hit the caller stops and keeps [`LoopGuard::keep`] tokens.

use std::collections::{HashSet, VecDeque};

/// Longest period the cycle rule looks for.
const PERIOD_MAX: usize = 32;
const SPAN: usize = 32;
const MIN_REPEATS: usize = 4;
/// Phrase periods (4 to 12 tokens) need four repeats within 15 tokens: speech
/// says a phrase three times, a loop does not stop.
const SHORT_PERIOD: std::ops::RangeInclusive<usize> = 4..=12;
const SHORT_SPAN: usize = 15;
const MIN_WINDOW: usize = SHORT_SPAN;
const EVERY: usize = 4;
/// Replay rule: n-gram length, window of n-grams, share of the window already seen.
const REPLAY_NGRAM: usize = 16;
const REPLAY_WINDOW: usize = 256;
const REPLAY_FRACTION: f64 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cycle {
    Period(usize),
    Replay,
}

fn periodic(t: &[i32], base: usize, n: usize, p: usize) -> bool {
    (base..n.saturating_sub(p)).all(|i| t[i] == t[i + p])
}

/// The smallest period (1..=32) the last tokens of `t[..n]` repeat with. Window:
/// `max(15, 4p)` tokens for phrase periods (skipped if a divisor period explains
/// it), `max(32, 4p)` for the rest.
pub fn loop_period(t: &[i32], n: usize) -> Option<usize> {
    if n < MIN_WINDOW {
        return None;
    }
    let last = t[n - 1];
    for p in 1..=PERIOD_MAX {
        let short = SHORT_PERIOD.contains(&p);
        let need = if short {
            SHORT_SPAN.max(p * MIN_REPEATS)
        } else {
            SPAN.max(p * MIN_REPEATS)
        };
        if n < need || n < p + 1 || t[n - 1 - p] != last {
            continue;
        }
        let base = n - need;
        if !periodic(t, base, n, p) {
            continue;
        }
        if short && (1..p).any(|q| p % q == 0 && periodic(t, base, n, q)) {
            // a shorter period explains the window and declined it
            continue;
        }
        return Some(p);
    }
    None
}

#[derive(Debug, Default)]
pub struct LoopGuard {
    replay_after: usize,
    tokens: Vec<i32>,
    last_check: usize,
    fired: Option<(Cycle, usize)>,
    hashes: Vec<u64>,
    seen: HashSet<u64>,
    recent: VecDeque<bool>,
    repeats: usize,
    scanned: usize,
}

impl LoopGuard {
    pub fn new(replay_after: usize) -> LoopGuard {
        LoopGuard {
            replay_after,
            ..LoopGuard::default()
        }
    }

    /// Commits `t`; true when the sequence must end. The check covers the tokens
    /// before `t`, so the newest token is kept; once fired it stays fired.
    pub fn push(&mut self, t: i32) -> bool {
        if self.fired.is_none() {
            self.fired = self.check(self.tokens.len());
        }
        self.tokens.push(t);
        self.fired.is_some()
    }

    pub fn cycle(&self) -> Option<Cycle> {
        self.fired.map(|(c, _)| c)
    }

    /// Tokens to keep: all, except one copy of the cycle after a period hit.
    pub fn keep(&self) -> usize {
        match self.fired {
            Some((Cycle::Period(_), keep)) => keep.min(self.tokens.len()),
            _ => self.tokens.len(),
        }
    }

    fn check(&mut self, n: usize) -> Option<(Cycle, usize)> {
        if n > self.scanned && self.replay(n) && n >= self.replay_after {
            return Some((Cycle::Replay, n));
        }
        if n < MIN_WINDOW || n - self.last_check < EVERY {
            return None;
        }
        self.last_check = n;
        let p = loop_period(&self.tokens, n)?;
        // the cycle starts where the periodicity ends going backwards
        let mut base = n - 1 - p;
        while base > 0 && self.tokens[base - 1] == self.tokens[base - 1 + p] {
            base -= 1;
        }
        Some((Cycle::Period(p), base + p))
    }

    fn replay(&mut self, n: usize) -> bool {
        for i in self.scanned..n {
            if i + 1 < REPLAY_NGRAM {
                self.hashes.push(0);
                continue;
            }
            let mut h: u64 = 1469598103934665603;
            for &tok in &self.tokens[i + 1 - REPLAY_NGRAM..=i] {
                h ^= u64::from(tok as u32);
                h = h.wrapping_mul(1099511628211);
            }
            self.hashes.push(h);
            // newest n-gram not overlapping this one
            if i >= REPLAY_NGRAM && i + 1 - REPLAY_NGRAM >= REPLAY_NGRAM {
                self.seen.insert(self.hashes[i - REPLAY_NGRAM]);
            }
            let seen = self.seen.contains(&h);
            self.recent.push_back(seen);
            self.repeats += usize::from(seen);
            if self.recent.len() > REPLAY_WINDOW {
                self.repeats -= usize::from(self.recent.pop_front().unwrap_or(false));
            }
        }
        self.scanned = self.scanned.max(n);
        self.recent.len() >= REPLAY_WINDOW
            && self.repeats as f64 / REPLAY_WINDOW as f64 >= REPLAY_FRACTION
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(g: &mut LoopGuard, tokens: &[i32]) -> Option<usize> {
        tokens.iter().position(|&t| g.push(t))
    }

    /// Varied, non-repeating tokens (no 16-gram repeats).
    fn prose(n: usize) -> Vec<i32> {
        (0..n as i32).map(|i| 1000 + i).collect()
    }

    #[test]
    fn a_phrase_repeated_four_times_is_a_cycle_but_three_times_is_speech() {
        let phrase = [11, 12, 13, 14, 15];
        let mut three: Vec<i32> = prose(10);
        for _ in 0..3 {
            three.extend_from_slice(&phrase);
        }
        assert_eq!(loop_period(&three, three.len()), None);
        let mut many = prose(10);
        for _ in 0..5 {
            many.extend_from_slice(&phrase);
        }
        assert_eq!(loop_period(&many, many.len()), Some(5));
    }

    #[test]
    fn short_repeats_need_a_longer_span_than_phrases() {
        // 20 identical tokens: not yet a period-1 loop (32 needed)
        assert_eq!(loop_period(&[7; 20], 20), None);
        assert_eq!(loop_period(&[7; 32], 32), Some(1));
        let sixteen = [1, 2].repeat(8);
        assert_eq!(loop_period(&sixteen, sixteen.len()), None);
        let p2 = [1, 2].repeat(16);
        assert_eq!(loop_period(&p2, p2.len()), Some(2));
    }

    #[test]
    fn a_cycle_ends_the_sequence_and_keeps_one_copy() {
        let mut g = LoopGuard::new(0);
        let mut t = prose(40);
        let head = t.len();
        let cycle = [5, 6, 7, 8, 9, 10];
        for _ in 0..12 {
            t.extend_from_slice(&cycle);
        }
        let hit = feed(&mut g, &t).expect("the loop is detected");
        assert!(hit < t.len() - 6, "stopped at {hit} of {}", t.len());
        assert_eq!(g.cycle(), Some(Cycle::Period(6)));
        assert_eq!(g.keep(), head + 6);
        assert!(g.push(1));
    }

    #[test]
    fn ordinary_text_never_fires() {
        let mut g = LoopGuard::new(0);
        assert_eq!(feed(&mut g, &prose(5000)), None);
        assert_eq!(g.cycle(), None);
        assert_eq!(g.keep(), 5000);
    }

    #[test]
    fn replaying_earlier_output_fires_the_replay_rule() {
        let mut g = LoopGuard::new(0);
        let block = prose(400);
        let mut t = block.clone();
        // the same 400 tokens again, with a stride the period rule misses
        t.extend_from_slice(&block);
        t.extend_from_slice(&block);
        let hit = feed(&mut g, &t).expect("the replay is detected");
        assert!(hit > 400, "stopped at {hit}");
        assert_eq!(g.cycle(), Some(Cycle::Replay));
        assert_eq!(g.keep(), hit + 1);
    }

    #[test]
    fn the_replay_rule_waits_until_the_decode_is_ahead_of_its_audio() {
        let block = prose(400);
        let t = [block.clone(), block.clone(), block].concat();
        let mut late = LoopGuard::new(1000);
        let hit = feed(&mut late, &t).expect("fires once past the floor");
        assert!(hit >= 1000, "stopped at {hit}");
        let mut never = LoopGuard::new(5000);
        assert_eq!(feed(&mut never, &t), None);
    }

    #[test]
    fn a_passage_repeated_once_is_not_a_replay() {
        let mut g = LoopGuard::new(0);
        let block = prose(150);
        let mut t = block.clone();
        t.extend(prose(300).iter().map(|x| x + 5000));
        t.extend_from_slice(&block);
        assert_eq!(feed(&mut g, &t), None);
    }
}
