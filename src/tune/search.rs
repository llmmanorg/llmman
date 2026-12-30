//! The search: one change at a time from the best settings so far, each
//! measured in turns with it, so load that comes and goes hits both sides.

use std::time::Duration;

use super::{Candidate, Engine, KvCacheType, MeasuredLevel, Objective, Settings, Speculative};

/// A smaller mean gain is not worth a profile, however sure it is, and a
/// loss the last check cannot rule out must be smaller.
const MIN_GAIN: f64 = 0.03;
const MIN_ROUNDS: usize = 3;
const MAX_ROUNDS: usize = 5;
/// Fresh rounds of the winner against the defaults, after the search.
const CONFIRM_ROUNDS: usize = 6;
/// Comparisons in a row the spread decides before the search gives up.
const MAX_NOISY: usize = 2;
/// Rounds of a run lost to a shortage of memory before it gives up.
const MAX_SHORTAGES: usize = 3;

/// One concurrency level of one measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub toks_per_sec: f64,
    pub ttft_p95_ms: f64,
    /// From sending a request to the end of its reply.
    pub reply_p50_ms: f64,
    pub reply_p95_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// This candidate cannot be measured here.
    Candidate(String),
    /// The machine was short of memory, so what was measured says nothing.
    ShortOfMemory(String),
    /// The user stopped the run.
    Stopped,
}

/// What runs the candidates: the engines, or a test's fixed speeds.
pub trait Rig {
    /// One sample per entry of `sessions`, all from the same load. `round`
    /// alone chooses the texts: both sides of one are sent the same, and no
    /// other round is.
    fn measure(
        &mut self,
        candidate: &Candidate,
        sessions: &[usize],
        round: usize,
    ) -> Result<Vec<Sample>, Failure>;
    /// Time since the run began.
    fn elapsed(&self) -> Duration;
    fn report(&mut self, line: &str);
}

/// One change to the best candidate so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Change {
    /// Another engine, with its own defaults.
    Engine(Engine),
    Parallel(u32),
    Ubatch(u32),
    KvCacheType(KvCacheType),
    Speculative(Speculative),
    TensorParallel(u32),
}

impl Change {
    /// `None` when the engine has no such setting.
    fn apply(&self, best: &Candidate) -> Option<Candidate> {
        let mut next = best.clone();
        let s = &mut next.settings;
        match self {
            Change::Engine(engine) => {
                next = Candidate {
                    engine: *engine,
                    settings: Settings::default(),
                }
            }
            Change::Parallel(n) => s.parallel = Some(*n),
            Change::Ubatch(n) => {
                s.ubatch = Some(*n);
                // llama-server caps the physical batch at the logical one,
                // 2048 unless told otherwise.
                s.batch = Some((*n).max(2048));
            }
            Change::KvCacheType(kv) => s.kv_cache_type = Some(*kv),
            Change::Speculative(speculative) => s.speculative = Some(speculative.clone()),
            Change::TensorParallel(n) => s.tensor_parallel = Some(*n),
        }
        (next != *best && next.settings.validate(next.engine).is_ok()).then_some(next)
    }
}

/// Changes to try in order; the first that does not help ends the ladder.
pub type Ladder = Vec<Change>;

/// The levels whose speed `objective` is about, `concurrency` being "several".
pub fn levels(objective: Objective, concurrency: usize) -> Vec<usize> {
    match objective {
        Objective::Latency => vec![1],
        Objective::Throughput => vec![concurrency],
        Objective::Balanced if concurrency <= 1 => vec![1],
        Objective::Balanced => vec![1, concurrency],
    }
}

/// The levels the last check measures whatever the objective, as a profile
/// applies to every load: one agent, several, and twice as many, who wait for
/// each other.
pub fn check_levels(concurrency: usize) -> Vec<usize> {
    let mut levels = vec![1, concurrency, 2 * concurrency];
    levels.dedup();
    levels
}

#[derive(Debug, Clone, PartialEq)]
pub struct Win {
    pub candidate: Candidate,
    pub levels: Vec<MeasuredLevel>,
    pub gain_percent: f64,
    pub gain_at_least_percent: f64,
    pub rounds: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Improved(Win),
    /// Nothing beat the engine's defaults by more than the noise.
    DefaultIsBest,
    /// The rounds differ too much to say whether anything did.
    TooNoisy,
    /// The machine kept running short of memory.
    ShortOfMemory,
    /// The budget ended before anything could be decided.
    OutOfTime,
}

/// Measures the `ladders` against `default` within `budget`, at the levels in
/// `objective`. The result is `Improved` only after fresh rounds against
/// `default` agree, and show no loss at any level in `check`, which has those
/// of `objective` too.
pub fn run(
    rig: &mut impl Rig,
    default: &Candidate,
    ladders: &[Ladder],
    objective: &[usize],
    check: &[usize],
    budget: Duration,
) -> Result<Outcome, Failure> {
    let mut search = Search {
        rig,
        objective,
        budget,
        rounds: 0,
        shortages: 0,
        measurements: 0,
        started: Duration::ZERO,
        check_takes: Duration::ZERO,
    };
    // Shows early that the defaults run at every level, and how much time to
    // keep for the last check.
    search.rig.report(&format!("timing {default}"));
    loop {
        let started = search.rig.elapsed();
        match search.measure(default, check) {
            Ok(_) => {
                search.started = search.rig.elapsed();
                search.measurements = 0;
                search.check_takes = search.started.saturating_sub(started);
                let keep = search.check_takes * 2 * CONFIRM_ROUNDS as u32;
                search.rig.report(&format!(
                    "  the last check needs about {} minutes of the budget",
                    keep.as_secs().div_ceil(60)
                ));
                break;
            }
            Err(Failure::ShortOfMemory(why)) if search.may_repeat(&why) => search.rounds += 1,
            Err(Failure::ShortOfMemory(_)) => return Ok(Outcome::ShortOfMemory),
            Err(Failure::Candidate(why)) => {
                return Err(Failure::Candidate(format!("{default}: {why}")))
            }
            Err(Failure::Stopped) => return Err(Failure::Stopped),
        }
    }
    let mut best = default.clone();
    let (mut decided, mut noisy_in_a_row, mut out_of_time) = (0, 0, false);
    'search: for ladder in ladders {
        for change in ladder {
            let Some(next) = change.apply(&best) else {
                continue;
            };
            search.rig.report(&format!("trying {next}"));
            let verdict = search.compare(&best, &next, objective, MIN_ROUNDS, MAX_ROUNDS)?;
            search.rig.report(&format!("  {verdict}"));
            match verdict {
                Verdict::Better { .. } => {
                    (decided, noisy_in_a_row) = (decided + 1, 0);
                    best = next;
                }
                Verdict::NotBetter { .. } | Verdict::Failed(_) => {
                    (decided, noisy_in_a_row) = (decided + 1, 0);
                    break;
                }
                Verdict::TooNoisy(_) => {
                    noisy_in_a_row += 1;
                    if noisy_in_a_row == MAX_NOISY {
                        break 'search;
                    }
                    break;
                }
                Verdict::ShortOfMemory => return Ok(Outcome::ShortOfMemory),
                Verdict::OutOfTime => {
                    out_of_time = true;
                    break 'search;
                }
            }
        }
    }
    if best == *default {
        return Ok(match (noisy_in_a_row, out_of_time, decided) {
            (1.., _, _) => Outcome::TooNoisy,
            (0, true, 0) => Outcome::OutOfTime,
            _ => Outcome::DefaultIsBest,
        });
    }
    search
        .rig
        .report(&format!("checking {best} against the defaults"));
    // The search kept time for this, so it is not cut short.
    search.budget = Duration::MAX;
    let mut verdict = search.compare(default, &best, check, CONFIRM_ROUNDS, CONFIRM_ROUNDS)?;
    if let Verdict::Better { comparison, .. } = &verdict {
        if let Some(what) = comparison.possible_loss() {
            verdict = Verdict::NotBetter {
                comparison: comparison.clone(),
                slower: Some(what),
            };
        }
    }
    search.rig.report(&format!("  {verdict}"));
    Ok(match verdict {
        Verdict::Better { comparison: c, .. } => Outcome::Improved(Win {
            gain_percent: percent(c.gain.mean),
            gain_at_least_percent: percent(c.gain.low()),
            rounds: c.rounds.len(),
            levels: c.levels(),
            candidate: best,
        }),
        Verdict::TooNoisy(_) => Outcome::TooNoisy,
        Verdict::ShortOfMemory => Outcome::ShortOfMemory,
        _ => Outcome::DefaultIsBest,
    })
}

fn percent(log_ratio: f64) -> f64 {
    (log_ratio.exp() - 1.0) * 100.0
}

/// The mean of paired log ratios and the half width of its 95% interval.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Estimate {
    mean: f64,
    half_width: f64,
}

impl Estimate {
    fn of(values: &[f64]) -> Self {
        /// Student's t, 97.5%, for 1 to 7 degrees of freedom.
        const T: [f64; 7] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365];
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        if values.len() < 2 {
            return Self {
                mean,
                half_width: f64::INFINITY,
            };
        }
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        let t = T[(values.len() - 2).min(T.len() - 1)];
        Self {
            mean,
            half_width: t * (variance / n).sqrt(),
        }
    }

    fn low(&self) -> f64 {
        self.mean - self.half_width
    }

    fn high(&self) -> f64 {
        self.mean + self.half_width
    }

    /// Above zero by more than the spread, and by enough to matter.
    fn clearly_up(&self) -> bool {
        self.low() > 0.0 && self.mean >= MIN_GAIN.ln_1p()
    }

    fn negated(self) -> Self {
        Self {
            mean: -self.mean,
            ..self
        }
    }
}

impl std::fmt::Display for Estimate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:+.1}% ({:+.1}% to {:+.1}%)",
            percent(self.mean),
            percent(self.low()),
            percent(self.high())
        )
    }
}

type Round = (Vec<Sample>, Vec<Sample>);

#[derive(Debug, Clone, PartialEq)]
struct Comparison {
    /// The base's and the candidate's samples, one per level.
    rounds: Vec<Round>,
    /// The levels, and the mean gain over those of the objective.
    sessions: Vec<usize>,
    gain: Estimate,
}

impl Comparison {
    fn of(rounds: Vec<Round>, sessions: &[usize], objective: &[usize]) -> Self {
        let gains: Vec<f64> = rounds
            .iter()
            .map(|(base, next)| {
                let counted: Vec<f64> = sessions
                    .iter()
                    .zip(base.iter().zip(next))
                    .filter(|(level, _)| objective.contains(level))
                    .map(|(_, (b, n))| (n.toks_per_sec / b.toks_per_sec).ln())
                    .collect();
                counted.iter().sum::<f64>() / counted.len() as f64
            })
            .collect();
        Self {
            gain: Estimate::of(&gains),
            sessions: sessions.to_vec(),
            rounds,
        }
    }

    fn level(&self, level: usize, value: impl Fn(&Sample) -> f64) -> Estimate {
        let ratios: Vec<f64> = self
            .rounds
            .iter()
            .map(|(base, next)| (value(&next[level]) / value(&base[level])).ln())
            .collect();
        Estimate::of(&ratios)
    }

    /// Where the candidate is clearly slower. A later first token is not, as
    /// long as whole replies take no longer: see [`Self::later_first_token`].
    fn regression(&self) -> Option<String> {
        type Value = fn(&Sample) -> f64;
        const REPLY: [(&str, Value); 2] = [
            ("median reply time", |s| s.reply_p50_ms),
            ("p95 reply time", |s| s.reply_p95_ms),
        ];
        self.sessions.iter().enumerate().find_map(|(i, n)| {
            let speed = self.level(i, |s| s.toks_per_sec);
            if speed.negated().clearly_up() {
                return Some(format!("output speed at concurrency {n} {speed}"));
            }
            REPLY.iter().find_map(|(what, value)| {
                let change = self.level(i, value);
                change
                    .clearly_up()
                    .then(|| format!("{what} at concurrency {n} {change}"))
            })
        })
    }

    /// The first level whose rounds do not rule out slower output. A mean over
    /// levels, or rounds too spread to show a loss, would hide it.
    fn possible_loss(&self) -> Option<String> {
        self.sessions.iter().enumerate().find_map(|(i, n)| {
            let speed = self.level(i, |s| s.toks_per_sec);
            (speed.low() <= -MIN_GAIN.ln_1p())
                .then(|| format!("output speed at concurrency {n} not ruled out, {speed}"))
        })
    }

    /// What a faster candidate costs, for the user to weigh.
    fn later_first_token(&self) -> String {
        let later: Vec<String> = self
            .sessions
            .iter()
            .enumerate()
            .map(|(i, n)| (n, self.level(i, |s| s.ttft_p95_ms)))
            .filter(|(_, change)| change.clearly_up())
            .map(|(n, change)| format!("; p95 first token at concurrency {n} {change}"))
            .collect();
        later.concat()
    }

    fn levels(&self) -> Vec<MeasuredLevel> {
        let median = |values: Vec<f64>| crate::bench::median_p95(values).0;
        let side = |i: usize, next: bool, value: fn(&Sample) -> f64| {
            median(
                self.rounds
                    .iter()
                    .map(|r| value(if next { &r.1[i] } else { &r.0[i] }))
                    .collect(),
            )
        };
        self.sessions
            .iter()
            .enumerate()
            .map(|(i, &sessions)| MeasuredLevel {
                sessions,
                default_toks_per_sec: side(i, false, |s| s.toks_per_sec),
                tuned_toks_per_sec: side(i, true, |s| s.toks_per_sec),
                default_ttft_p95_ms: side(i, false, |s| s.ttft_p95_ms),
                tuned_ttft_p95_ms: side(i, true, |s| s.ttft_p95_ms),
                default_reply_ms: side(i, false, |s| s.reply_p50_ms),
                tuned_reply_ms: side(i, true, |s| s.reply_p50_ms),
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Verdict {
    Better {
        comparison: Comparison,
        /// [`Comparison::later_first_token`]
        cost: String,
    },
    NotBetter {
        comparison: Comparison,
        slower: Option<String>,
    },
    TooNoisy(Comparison),
    Failed(String),
    ShortOfMemory,
    OutOfTime,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gain = |c: &Comparison| format!("output speed {}, {} rounds", c.gain, c.rounds.len());
        match self {
            Verdict::Better { comparison, cost } => {
                write!(f, "better: {}{cost}", gain(comparison))
            }
            Verdict::NotBetter {
                comparison,
                slower: Some(what),
            } => write!(f, "rejected, slower {what}; {}", gain(comparison)),
            Verdict::NotBetter { comparison, .. } => {
                write!(f, "no clear gain: {}", gain(comparison))
            }
            Verdict::TooNoisy(c) => write!(f, "rounds too different to tell: {}", gain(c)),
            Verdict::Failed(why) => write!(f, "cannot run: {why}"),
            Verdict::ShortOfMemory => write!(f, "short of memory too often"),
            Verdict::OutOfTime => write!(f, "out of time"),
        }
    }
}

struct Search<'a, R> {
    rig: &'a mut R,
    objective: &'a [usize],
    budget: Duration,
    /// The number of the current round, over all comparisons.
    rounds: usize,
    /// Rounds lost to a shortage of memory.
    shortages: usize,
    /// Since `started`.
    measurements: u32,
    started: Duration,
    /// One measurement of the last check.
    check_takes: Duration,
}

impl<R: Rig> Search<'_, R> {
    fn measure(
        &mut self,
        candidate: &Candidate,
        sessions: &[usize],
    ) -> Result<Vec<Sample>, Failure> {
        let samples = self.rig.measure(candidate, sessions, self.rounds)?;
        self.measurements += 1;
        let good = |v: f64| v.is_finite() && v > 0.0;
        if samples.len() != sessions.len()
            || !samples
                .iter()
                .flat_map(|s| {
                    [
                        s.toks_per_sec,
                        s.ttft_p95_ms,
                        s.reply_p50_ms,
                        s.reply_p95_ms,
                    ]
                })
                .all(good)
        {
            return Err(Failure::Candidate("it answered nothing to measure".into()));
        }
        Ok(samples)
    }

    /// Reports a round lost to a shortage, and whether to run another for it.
    fn may_repeat(&mut self, why: &str) -> bool {
        self.shortages += 1;
        self.rig
            .report(&format!("  this round does not count: {why}"));
        self.shortages < MAX_SHORTAGES
    }

    /// Whether another round fits before the time kept for the last check.
    fn time_for_a_round(&self) -> bool {
        let elapsed = self.rig.elapsed();
        // Before the first, the check's, which has as many levels or more.
        let takes = match self.measurements {
            0 => self.check_takes,
            n => elapsed.saturating_sub(self.started) / n,
        };
        let left = self.budget.saturating_sub(elapsed);
        left >= takes * 2 + self.check_takes * 2 * CONFIRM_ROUNDS as u32
    }

    fn compare(
        &mut self,
        base: &Candidate,
        next: &Candidate,
        sessions: &[usize],
        min_rounds: usize,
        max_rounds: usize,
    ) -> Result<Verdict, Failure> {
        let mut rounds: Vec<Round> = Vec::new();
        'round: loop {
            if !self.time_for_a_round() {
                return Ok(Verdict::OutOfTime);
            }
            // Alternating which side goes first saves every second load and
            // cancels a steady drift.
            let base_first = rounds.len().is_multiple_of(2);
            let mut sides = [None, None];
            self.rounds += 1;
            for is_base in [base_first, !base_first] {
                match self.measure(if is_base { base } else { next }, sessions) {
                    Ok(samples) => sides[usize::from(!is_base)] = Some(samples),
                    // Nothing can be compared with a base that does not run.
                    Err(Failure::Candidate(why)) if is_base => {
                        return Err(Failure::Candidate(format!("{base}: {why}")));
                    }
                    Err(Failure::Candidate(why)) => return Ok(Verdict::Failed(why)),
                    Err(Failure::ShortOfMemory(why)) if self.may_repeat(&why) => continue 'round,
                    Err(Failure::ShortOfMemory(_)) => return Ok(Verdict::ShortOfMemory),
                    Err(Failure::Stopped) => return Err(Failure::Stopped),
                }
            }
            let [Some(b), Some(n)] = sides else {
                unreachable!("both sides were measured")
            };
            rounds.push((b, n));
            if rounds.len() < min_rounds {
                continue;
            }
            let last = rounds.len() >= max_rounds;
            let comparison = Comparison::of(std::mem::take(&mut rounds), sessions, self.objective);
            if let slower @ Some(_) = comparison.regression() {
                return Ok(Verdict::NotBetter { comparison, slower });
            }
            let floor = MIN_GAIN.ln_1p();
            if comparison.gain.clearly_up() {
                let cost = comparison.later_first_token();
                return Ok(Verdict::Better { comparison, cost });
            }
            if comparison.gain.high() < floor || (last && comparison.gain.half_width <= floor) {
                return Ok(Verdict::NotBetter {
                    comparison,
                    slower: None,
                });
            }
            if last {
                return Ok(Verdict::TooNoisy(comparison));
            }
            rounds = comparison.rounds;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: Duration = Duration::from_secs(60);

    /// Where a fake engine is asked for its speed: the level, the round, which
    /// stands for its texts, and how many measurements came before.
    #[derive(Clone, Copy)]
    struct At {
        sessions: usize,
        round: usize,
        nth: usize,
    }

    /// An engine whose speed is a function of the settings and [`At`], on a
    /// clock that only it moves.
    struct Fake<F> {
        speed: F,
        clock: Duration,
        measured: Vec<Candidate>,
        rounds: Vec<usize>,
        lines: Vec<String>,
    }

    impl<F: Fn(&Candidate, At) -> Result<Sample, Failure>> Fake<F> {
        fn new(speed: F) -> Self {
            Self {
                speed,
                clock: Duration::ZERO,
                measured: Vec::new(),
                rounds: Vec::new(),
                lines: Vec::new(),
            }
        }

        fn run(&mut self, ladders: &[Ladder], sessions: &[usize], budget: Duration) -> Outcome {
            run(self, &default(), ladders, sessions, sessions, budget).unwrap()
        }
    }

    impl<F: Fn(&Candidate, At) -> Result<Sample, Failure>> Rig for Fake<F> {
        fn measure(
            &mut self,
            candidate: &Candidate,
            sessions: &[usize],
            round: usize,
        ) -> Result<Vec<Sample>, Failure> {
            let nth = self.measured.len();
            self.measured.push(candidate.clone());
            self.rounds.push(round);
            self.clock += MINUTE;
            sessions
                .iter()
                .map(|&sessions| {
                    let at = At {
                        sessions,
                        round,
                        nth,
                    };
                    (self.speed)(candidate, at)
                })
                .collect()
        }

        fn elapsed(&self) -> Duration {
            self.clock
        }

        fn report(&mut self, line: &str) {
            self.lines.push(line.into());
        }
    }

    fn default() -> Candidate {
        Candidate {
            engine: Engine::LlamaServer,
            settings: Settings::default(),
        }
    }

    /// Replies of 100 tokens, `toks_per_sec` counting the first token's time.
    fn at_speed(toks_per_sec: f64) -> Result<Sample, Failure> {
        reply(100.0, 1e5 / toks_per_sec)
    }

    fn reply(ttft_ms: f64, total_ms: f64) -> Result<Sample, Failure> {
        Ok(Sample {
            toks_per_sec: 1e5 / total_ms,
            ttft_p95_ms: ttft_ms,
            reply_p50_ms: total_ms,
            reply_p95_ms: total_ms,
        })
    }

    fn mtp(tokens: u32) -> Change {
        Change::Speculative(Speculative::Mtp { tokens })
    }

    fn tokens(c: &Candidate) -> u32 {
        c.settings.speculative.as_ref().map_or(0, |s| s.tokens())
    }

    fn day() -> Duration {
        MINUTE * 60 * 24
    }

    #[test]
    fn it_climbs_each_ladder_from_the_best_so_far() {
        // 2 tokens beat 1, 4 are too many; a larger batch helps on top.
        let mut fake = Fake::new(|c: &Candidate, _| {
            let speculative = [1.0, 1.2, 1.5, 1.4, 1.3][tokens(c) as usize];
            let batch = if c.settings.ubatch == Some(1024) {
                1.1
            } else {
                1.0
            };
            at_speed(50.0 * speculative * batch)
        });
        let ladders = [
            vec![mtp(1), mtp(2), mtp(4)],
            vec![Change::Ubatch(1024), Change::Ubatch(2048)],
        ];
        let Outcome::Improved(win) = fake.run(&ladders, &[1, 4], day()) else {
            panic!("{:?}", fake.lines);
        };
        assert_eq!(tokens(&win.candidate), 2);
        assert_eq!(win.candidate.settings.ubatch, Some(1024));
        assert_eq!(win.candidate.settings.batch, Some(2048));
        assert!((win.gain_percent - 65.0).abs() < 1e-6);
        assert_eq!(win.rounds, CONFIRM_ROUNDS);
        assert_eq!(win.levels.len(), 2);
        assert!((win.levels[1].default_toks_per_sec - 50.0).abs() < 1e-9);
        assert!((win.levels[1].tuned_toks_per_sec - 82.5).abs() < 1e-9);
    }

    #[test]
    fn a_failing_step_ends_its_ladder_and_not_the_search() {
        let mut fake = Fake::new(|c: &Candidate, _| match tokens(c) {
            0 if c.settings.parallel.is_some() => at_speed(60.0),
            0 => at_speed(50.0),
            _ => Err(Failure::Candidate("out of memory".into())),
        });
        let ladders = [vec![mtp(1), mtp(2)], vec![Change::Parallel(8)]];
        let Outcome::Improved(win) = fake.run(&ladders, &[4], day()) else {
            panic!("{:?}", fake.lines);
        };
        assert_eq!(win.candidate.settings.parallel, Some(8));
        assert_eq!(win.candidate.settings.speculative, None);
        assert!(fake.lines.iter().any(|l| l.contains("out of memory")));
        assert!(!fake.measured.iter().any(|c| tokens(c) == 2));
    }

    #[test]
    fn equal_or_barely_better_settings_keep_the_defaults() {
        for gain in [0.9, 1.0, 1.02] {
            let mut fake = Fake::new(|c: &Candidate, _| {
                at_speed(if tokens(c) > 0 { 50.0 * gain } else { 50.0 })
            });
            assert_eq!(
                fake.run(&[vec![mtp(1), mtp(2)]], &[1], day()),
                Outcome::DefaultIsBest
            );
            assert_eq!(fake.measured.len(), 1 + 2 * MIN_ROUNDS, "{gain}");
        }
    }

    #[test]
    fn load_that_swings_more_than_the_gain_saves_nothing() {
        // 10% better, on a machine whose speed jumps by a factor of two.
        let swing = [1.0, 0.5, 0.9, 0.6, 0.5, 1.0, 0.55, 0.95, 0.7, 0.5, 1.0];
        let mut fake = Fake::new(|c: &Candidate, At { nth, .. }| {
            at_speed(50.0 * swing[nth % swing.len()] * if tokens(c) > 0 { 1.1 } else { 1.0 })
        });
        let ladders = [vec![mtp(1)], vec![mtp(2)], vec![mtp(3)]];
        assert_eq!(fake.run(&ladders, &[1], day()), Outcome::TooNoisy);
        assert!(fake
            .lines
            .iter()
            .any(|l| l.contains("too different to tell")));
        // Two undecided comparisons in a row are enough.
        assert!(!fake.measured.iter().any(|c| tokens(c) == 3));
    }

    #[test]
    fn a_steady_slowdown_of_the_machine_does_not_look_like_a_result() {
        // The machine loses 2% with every measurement; the settings do nothing.
        let mut fake =
            Fake::new(|_: &Candidate, At { nth, .. }| at_speed(50.0 * 0.98f64.powi(nth as i32)));
        assert_eq!(
            fake.run(&[vec![mtp(1)]], &[1], day()),
            Outcome::DefaultIsBest
        );
        // A real 30% is still found.
        let mut fake = Fake::new(|c: &Candidate, At { nth, .. }| {
            at_speed(50.0 * 0.98f64.powi(nth as i32) * if tokens(c) > 0 { 1.3 } else { 1.0 })
        });
        assert!(matches!(
            fake.run(&[vec![mtp(1)]], &[1], day()),
            Outcome::Improved(_)
        ));
    }

    #[test]
    fn a_lucky_search_is_undone_by_the_last_check() {
        // Faster only while the search looks at it.
        let mut fake = Fake::new(|c: &Candidate, At { nth, .. }| {
            at_speed(if tokens(c) > 0 && nth <= 2 * MIN_ROUNDS {
                80.0
            } else {
                50.0
            })
        });
        assert_eq!(
            fake.run(&[vec![mtp(1)]], &[1], day()),
            Outcome::DefaultIsBest
        );
        assert_eq!(fake.measured.len(), 1 + 2 * (MIN_ROUNDS + CONFIRM_ROUNDS));
    }

    #[test]
    fn a_gain_that_depends_on_the_text_is_not_saved() {
        // Drafts that suit one text and not the next: +60%, then -30%.
        let gain = |round: usize| if round.is_multiple_of(2) { 0.7 } else { 1.6 };
        let speed = |c: &Candidate, at: At| {
            at_speed(if tokens(c) > 0 {
                50.0 * gain(at.round)
            } else {
                50.0
            })
        };
        let mut fake = Fake::new(speed);
        let outcome = fake.run(&[vec![mtp(1)]], &[1], day());
        assert_eq!(outcome, Outcome::TooNoisy, "{:?}", fake.lines);

        // The search's few texts all suited it.
        let mut fake = Fake::new(|c: &Candidate, at: At| match at.round <= MIN_ROUNDS {
            true if tokens(c) > 0 => at_speed(80.0),
            _ => speed(c, at),
        });
        let outcome = fake.run(&[vec![mtp(1)]], &[1], day());
        assert_eq!(outcome, Outcome::TooNoisy, "{:?}", fake.lines);

        // Faster on every text, if not by as much.
        let mut fake = Fake::new(|c: &Candidate, at: At| {
            let gain = [1.6, 1.3, 1.45, 1.35][at.round % 4];
            at_speed(if tokens(c) > 0 { 50.0 * gain } else { 50.0 })
        });
        let Outcome::Improved(win) = fake.run(&[vec![mtp(1)]], &[1], day()) else {
            panic!("{:?}", fake.lines);
        };
        assert!(win.gain_at_least_percent > 20.0, "{win:?}");
    }

    #[test]
    fn a_loss_at_a_level_the_search_left_out_is_not_saved() {
        // At 8, on average no slower, but no better than the noise allows.
        for at_eight in [[0.8, 0.8], [0.7, 1.45]] {
            let mut fake = Fake::new(|c: &Candidate, at: At| {
                at_speed(match (tokens(c) > 0, at.sessions) {
                    (false, _) => 50.0,
                    (true, 8) => 50.0 * at_eight[at.round % 2],
                    (true, _) => 100.0,
                })
            });
            let ladders = [vec![mtp(1)]];
            let outcome = run(&mut fake, &default(), &ladders, &[1, 4], &[1, 4, 8], day());
            assert_eq!(outcome, Ok(Outcome::DefaultIsBest), "{:?}", fake.lines);
            let slower = "slower output speed at concurrency 8";
            assert!(
                fake.lines.iter().any(|l| l.contains(slower)),
                "{:?}",
                fake.lines
            );
        }
    }

    #[test]
    fn the_gain_is_the_objectives_and_the_table_has_every_level() {
        let mut fake = Fake::new(|c: &Candidate, at: At| {
            at_speed(match (tokens(c) > 0, at.sessions) {
                (true, 1) => 100.0,
                _ => 50.0,
            })
        });
        let ladders = [vec![mtp(1)]];
        let outcome = run(&mut fake, &default(), &ladders, &[1], &[1, 4, 8], day());
        let Ok(Outcome::Improved(win)) = outcome else {
            panic!("{:?}", fake.lines);
        };
        assert!((win.gain_percent - 100.0).abs() < 1e-6);
        let measured: Vec<usize> = win.levels.iter().map(|l| l.sessions).collect();
        assert_eq!(measured, [1, 4, 8]);
    }

    #[test]
    fn a_round_short_of_memory_is_run_again_with_other_texts() {
        let speed = |c: &Candidate| at_speed(if tokens(c) > 0 { 80.0 } else { 50.0 });
        let short = || Err(Failure::ShortOfMemory("swapping".into()));
        // The first measurement, and the second half of a round.
        let mut fake = Fake::new(|c: &Candidate, at: At| match at.nth {
            0 | 3 => short(),
            _ => speed(c),
        });
        let outcome = fake.run(&[vec![mtp(1)]], &[1], day());
        assert!(matches!(outcome, Outcome::Improved(_)), "{:?}", fake.lines);
        assert_eq!(fake.rounds[..8], [0, 1, 2, 2, 3, 3, 4, 4]);
        let note = "does not count: swapping";
        assert_eq!(fake.lines.iter().filter(|l| l.contains(note)).count(), 2);

        // From the start, in the search, and in the last check.
        for from in [0, 3, 1 + 2 * MIN_ROUNDS + 4] {
            let mut fake = Fake::new(|c: &Candidate, at: At| match at.nth {
                nth if nth >= from => short(),
                _ => speed(c),
            });
            let outcome = fake.run(&[vec![mtp(1)]], &[1], day());
            assert_eq!(outcome, Outcome::ShortOfMemory, "{:?}", fake.lines);
            assert_eq!(fake.measured.len(), from + MAX_SHORTAGES);
        }
    }

    #[test]
    fn a_gain_for_many_at_the_cost_of_one_is_rejected() {
        let mut fake = Fake::new(|c: &Candidate, At { sessions, .. }| {
            at_speed(match (tokens(c) > 0, sessions) {
                (false, _) => 50.0,
                (true, 1) => 45.0,
                (true, _) => 100.0,
            })
        });
        assert_eq!(
            fake.run(&[vec![mtp(1)]], &[1, 4], day()),
            Outcome::DefaultIsBest
        );
        let worse = "slower output speed at concurrency 1 -10.0%";
        assert!(
            fake.lines.iter().any(|l| l.contains(worse)),
            "{:?}",
            fake.lines
        );
    }

    #[test]
    fn a_later_first_token_is_a_cost_to_show_and_no_veto() {
        // Twice the time to the first token, half of it to the last.
        let mut fake = Fake::new(|c: &Candidate, _| match tokens(c) {
            0 => reply(1000.0, 8000.0),
            _ => reply(2000.0, 4000.0),
        });
        let Outcome::Improved(win) = fake.run(&[vec![mtp(1)]], &[1, 4], day()) else {
            panic!("{:?}", fake.lines);
        };
        assert!((win.gain_percent - 100.0).abs() < 1e-6);
        let level = &win.levels[0];
        assert_eq!(
            (level.default_ttft_p95_ms, level.tuned_ttft_p95_ms),
            (1000.0, 2000.0)
        );
        assert_eq!(
            (level.default_reply_ms, level.tuned_reply_ms),
            (8000.0, 4000.0)
        );
        let cost = "p95 first token at concurrency 1 +100.0%";
        assert!(
            fake.lines.iter().any(|l| l.contains(cost)),
            "{:?}",
            fake.lines
        );

        // The same first token, and replies that end no sooner.
        let mut fake = Fake::new(|c: &Candidate, _| match tokens(c) {
            0 => reply(1000.0, 8000.0),
            _ => reply(2000.0, 8000.0),
        });
        assert_eq!(
            fake.run(&[vec![mtp(1)]], &[1, 4], day()),
            Outcome::DefaultIsBest
        );
    }

    #[test]
    fn faster_output_with_slower_replies_is_rejected() {
        type Slow = fn(&mut Sample);
        let slow: [(&str, Slow); 2] = [
            ("slower median reply time at concurrency 4", |s| {
                s.reply_p50_ms = 3000.0
            }),
            ("slower p95 reply time at concurrency 4", |s| {
                s.reply_p95_ms = 3000.0
            }),
        ];
        for (reason, slow) in slow {
            let mut fake = Fake::new(|c: &Candidate, At { sessions, .. }| {
                let mut sample = at_speed(if tokens(c) > 0 { 80.0 } else { 50.0 })?;
                if tokens(c) > 0 && sessions == 4 {
                    slow(&mut sample);
                }
                Ok(sample)
            });
            assert_eq!(
                fake.run(&[vec![mtp(1)]], &[1, 4], day()),
                Outcome::DefaultIsBest
            );
            assert!(
                fake.lines.iter().any(|l| l.contains(reason)),
                "{:?}",
                fake.lines
            );
        }
    }

    #[test]
    fn the_budget_keeps_time_for_the_last_check() {
        let speed = |c: &Candidate, _: At| at_speed(50.0 * 1.2f64.powi(tokens(c).min(20) as i32));
        let ladder: Ladder = (1..=20).map(mtp).collect();
        // Room for two comparisons and the check, at a minute a measurement.
        let budget = MINUTE * (1 + 4 * MIN_ROUNDS + 2 * CONFIRM_ROUNDS) as u32;
        let mut fake = Fake::new(speed);
        let Outcome::Improved(win) = fake.run(std::slice::from_ref(&ladder), &[1], budget) else {
            panic!("{:?}", fake.lines);
        };
        assert_eq!(tokens(&win.candidate), 2);
        assert!(fake.clock <= budget, "{:?}", fake.clock);
        assert!(fake.lines[1].contains("needs about 12 minutes"));

        let mut fake = Fake::new(speed);
        assert_eq!(fake.run(&[ladder], &[1], MINUTE * 3), Outcome::OutOfTime);
        assert_eq!(fake.measured.len(), 1);
    }

    #[test]
    fn rounds_alternate_which_side_goes_first() {
        let mut fake = Fake::new(|_: &Candidate, _| at_speed(50.0));
        fake.run(&[vec![mtp(1)]], &[1], day());
        let order: Vec<u32> = fake.measured.iter().map(tokens).collect();
        assert_eq!(order, [0, 0, 1, 1, 0, 0, 1]);
        assert_eq!(fake.rounds, [0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn a_stop_and_broken_defaults_end_the_run() {
        for (failure, expected) in [
            (Failure::Stopped, Failure::Stopped),
            (
                Failure::Candidate("no GPU".into()),
                Failure::Candidate("llama-server: default settings: no GPU".into()),
            ),
        ] {
            let mut fake = Fake::new(|_: &Candidate, _| Err(failure.clone()));
            assert_eq!(
                run(&mut fake, &default(), &[vec![mtp(1)]], &[1], &[1], day()),
                Err(expected)
            );
            assert_eq!(fake.measured.len(), 1);
        }
    }

    #[test]
    fn a_change_the_engine_does_not_have_is_not_tried() {
        let sglang = Change::Engine(Engine::Sglang).apply(&default()).unwrap();
        assert_eq!(sglang.settings, Settings::default());
        assert_eq!(Change::Ubatch(1024).apply(&sglang), None);
        assert_eq!(Change::Engine(Engine::Sglang).apply(&sglang), None);
        assert!(Change::TensorParallel(2).apply(&sglang).is_some());
    }

    #[test]
    fn objectives_name_their_levels() {
        assert_eq!(levels(Objective::Balanced, 4), [1, 4]);
        assert_eq!(levels(Objective::Balanced, 1), [1]);
        assert_eq!(levels(Objective::Latency, 4), [1]);
        assert_eq!(levels(Objective::Throughput, 8), [8]);
        for objective in [
            Objective::Balanced,
            Objective::Latency,
            Objective::Throughput,
        ] {
            for n in [1, 4] {
                let check = check_levels(n);
                assert!(levels(objective, n).iter().all(|l| check.contains(l)));
            }
        }
        assert_eq!(check_levels(4), [1, 4, 8]);
        assert_eq!(check_levels(1), [1, 2]);
    }
}
