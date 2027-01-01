//! What the manatee does and when: still at rest, with a short move now and
//! then, and swimming while the server starts.

use std::f32::consts::{PI, TAU};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{Duration, Instant};

/// Time between two pictures of a move: 13 a second.
const FRAME: Duration = Duration::from_millis(75);
/// Seconds from rest to a full swim, and back.
const RAMP: f32 = 0.6;
/// Seconds of one tail beat.
const STROKE: f32 = 1.2;
/// The shortest and the longest rest between two moves.
const REST_MS: std::ops::Range<u64> = 4_000..12_000;

/// How the mark is bent. Angles are in radians, clockwise; lengths are in
/// pixels of the mark.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    pub tail: f32,
    /// The flipper under the chin.
    pub front: f32,
    /// How far the tip of the near flipper is swung forward.
    pub near: f32,
    pub tilt: f32,
    pub down: f32,
    /// How much smaller the whole mark is, as a share: it makes room for a move.
    pub shrink: f32,
    /// 0 is open, 1 closed.
    pub blink: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    Blink,
    Tail,
    Wave,
    Sway,
    Roll,
}

impl Move {
    /// Each with its share of the draw.
    const ALL: [(Move, u64); 5] = [
        (Move::Blink, 5),
        (Move::Tail, 4),
        (Move::Wave, 3),
        (Move::Sway, 3),
        (Move::Roll, 1),
    ];

    fn seconds(self) -> f32 {
        match self {
            Move::Blink => 0.9,
            Move::Tail => 1.6,
            Move::Wave => 1.8,
            Move::Sway => 2.2,
            Move::Roll => 3.2,
        }
    }

    /// The pose at `t`, from 0 to 1; both ends are the rest pose.
    fn pose(self, t: f32) -> Pose {
        let rest = Pose::default();
        // Up from 0 and back, and the same with a hold in between.
        let hump = (PI * t).sin().powi(2);
        let hold = smooth(t / 0.3) * smooth((1.0 - t) / 0.3);
        match self {
            // With a nod: at 16 px the eye is one pixel.
            Move::Blink => Pose {
                blink: hold,
                tilt: 0.09 * hump,
                down: 9.0 * hump,
                ..rest
            },
            Move::Tail => {
                let beat = (2.0 * TAU * t).sin() * hold;
                Pose {
                    tail: 0.45 * beat + 0.08 * hold,
                    tilt: -0.06 * beat,
                    shrink: 0.06 * hold,
                    ..rest
                }
            }
            Move::Wave => Pose {
                front: hold * (-0.8 + 0.35 * (3.0 * TAU * t).sin()),
                tilt: -0.08 * hold,
                ..rest
            },
            Move::Sway => {
                let sway = (TAU * t).sin() * hold;
                Pose {
                    tilt: 0.16 * sway,
                    tail: -0.2 * sway,
                    near: 12.0 * sway,
                    shrink: 0.03 * hold,
                    ..rest
                }
            }
            // Backwards, and moved up so that it turns inside the square.
            Move::Roll => Pose {
                tilt: (-TAU * smooth(t)) % TAU,
                tail: 0.25 * (TAU * t).sin() * hold,
                down: -23.0 * hold,
                shrink: 0.07 * hold,
                blink: hold,
                ..rest
            },
        }
    }
}

/// Swimming at `t` seconds, `level` from 0 (rest) to 1.
fn swim(t: f32, level: f32) -> Pose {
    let phase = TAU * t / STROKE;
    let level = smooth(level);
    Pose {
        tail: (0.08 + 0.38 * phase.sin()) * level,
        front: (-0.3 + 0.35 * phase.cos()) * level,
        near: (6.0 + 14.0 * phase.sin()) * level,
        tilt: -0.06 * (phase - 0.8).sin() * level,
        down: 10.0 * (phase / 2.0).sin() * level,
        shrink: 0.07 * level,
        ..Pose::default()
    }
}

/// From 0 to 1, flat at both ends.
pub fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Rest,
    /// A move, and the seconds it has run.
    Moving(Move, f32),
    /// The seconds swum, and the level.
    Swimming(f32, f32),
}

pub struct Motion {
    state: State,
    starting: bool,
    /// The last step.
    last: Instant,
    /// When `step` has something to do again.
    next: Instant,
    random: u64,
}

impl Motion {
    pub fn new(now: Instant) -> Self {
        let mut motion = Self {
            state: State::Rest,
            starting: false,
            last: now,
            next: now,
            random: RandomState::new().build_hasher().finish(),
        };
        motion.rest(now);
        motion
    }

    /// Sleep until then.
    pub fn next(&self) -> Instant {
        self.next
    }

    /// Whether the server is starting. A move under way ends first.
    pub fn set_starting(&mut self, starting: bool, now: Instant) {
        self.starting = starting;
        if self.state == State::Rest {
            self.next = now;
            self.rest(now);
        }
    }

    /// The pose to draw, if it is time for one.
    pub fn step(&mut self, now: Instant) -> Option<Pose> {
        if now < self.next {
            return None;
        }
        // After a stall it goes on where it was, without a jump.
        let passed = match self.state {
            State::Rest => FRAME,
            _ => now.duration_since(self.last).min(2 * FRAME),
        }
        .as_secs_f32();
        self.last = now;
        self.next = now + FRAME;
        if self.state == State::Rest {
            self.state = if self.starting {
                State::Swimming(0.0, 0.0)
            } else {
                State::Moving(self.draw(), 0.0)
            };
        }
        match self.state {
            State::Moving(m, t) if t + passed < m.seconds() => {
                let t = t + passed;
                self.state = State::Moving(m, t);
                return Some(m.pose(t / m.seconds()));
            }
            State::Swimming(t, level) => {
                let change = if self.starting { passed } else { -passed };
                let level = (level + change / RAMP).min(1.0);
                if level > 0.0 {
                    let t = (t + passed) % (2.0 * STROKE);
                    self.state = State::Swimming(t, level);
                    return Some(swim(t, level));
                }
            }
            _ => {}
        }
        self.rest(now);
        Some(Pose::default())
    }

    fn rest(&mut self, now: Instant) {
        self.state = State::Rest;
        if !self.starting {
            let ms = REST_MS.start + self.random(REST_MS.end - REST_MS.start);
            self.next = now + Duration::from_millis(ms);
        }
    }

    fn draw(&mut self) -> Move {
        let mut ticket = self.random(Move::ALL.iter().map(|(_, share)| share).sum());
        for (m, share) in Move::ALL {
            if ticket < share {
                return m;
            }
            ticket -= share;
        }
        unreachable!("the ticket is below the sum of the shares")
    }

    /// Below `end` (splitmix64).
    fn random(&mut self, end: u64) -> u64 {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % end
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::icon::Painter;

    const STEPS: u8 = 40;

    /// Every move from its start to its end.
    fn moves() -> impl Iterator<Item = (Move, Vec<Pose>)> {
        Move::ALL.into_iter().map(|(m, _)| {
            let pose = |i| m.pose(f32::from(i) / f32::from(STEPS));
            (m, (0..=STEPS).map(pose).collect())
        })
    }

    /// Pixels that differ clearly between two pictures.
    fn changed(a: &[u8], b: &[u8]) -> usize {
        let clearly = |(a, b): (&[u8], &[u8])| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 48);
        a.chunks(4).zip(b.chunks(4)).filter(|p| clearly(*p)).count()
    }

    #[test]
    fn every_move_is_seen_at_32_px_and_starts_and_ends_at_rest() {
        let mut painter = Painter::new(32);
        let rest = painter.draw(&Pose::default());
        for (m, poses) in moves() {
            let pictures: Vec<_> = poses.iter().map(|pose| painter.draw(pose)).collect();
            assert!(pictures[0] == rest, "{m:?} starts at rest");
            assert!(pictures[STEPS as usize] == rest, "{m:?} ends at rest");
            let most = pictures.iter().map(|p| changed(&rest, p)).max();
            assert!(most > Some(40), "{m:?} changes {most:?} pixels");
        }
        assert!(painter.draw(&Pose::default()) == rest);
    }

    #[test]
    fn no_pose_touches_the_edge() {
        let swum = (0..=2 * STEPS).map(|i| swim(f32::from(i) * STROKE / f32::from(STEPS), 1.0));
        let poses: Vec<_> = moves().flat_map(|(_, poses)| poses).chain(swum).collect();
        for side in [32, 64] {
            let mut painter = Painter::new(side);
            for pose in &poses {
                let picture = painter.draw(pose);
                for (i, px) in picture.chunks(4).enumerate() {
                    let (x, y) = (i % side, i / side);
                    let edge = x == 0 || y == 0 || x == side - 1 || y == side - 1;
                    assert!(!edge || px[3] == 0, "{side} px, {x} {y}: {pose:?}");
                }
            }
        }
    }

    #[test]
    fn sleeps_between_moves() {
        let start = Instant::now();
        let mut motion = Motion::new(start);
        for _ in 0..50 {
            let rested = motion.next();
            assert_eq!(motion.state, State::Rest);
            assert_eq!(motion.step(rested - Duration::from_millis(1)), None);
            let mut last = rested;
            let mut pose = motion.step(rested).expect("a move begins");
            assert_ne!(pose, Pose::default(), "the first picture is a new one");
            while motion.state != State::Rest {
                assert_eq!(motion.next(), last + FRAME);
                last = motion.next();
                pose = motion.step(last).expect("a move goes on");
            }
            assert_eq!(pose, Pose::default());
            assert!(last - rested < Duration::from_secs(4));
            let rest = (motion.next() - last).as_millis() as u64;
            assert!(REST_MS.contains(&rest), "{rest} ms");
        }
    }

    #[test]
    fn swims_while_starting_and_comes_to_rest() {
        let mut now = Instant::now();
        let mut motion = Motion::new(now);
        motion.set_starting(true, now);
        let mut last = Pose::default();
        let (mut left, mut right) = (0.0_f32, 0.0_f32);
        for i in 0..1000 {
            if i == 900 {
                assert!(left < -0.2 && right > 0.3, "the tail: {left} to {right}");
                motion.set_starting(false, now);
            }
            assert!(i >= 900 || motion.next() <= now + FRAME, "no pause");
            now = motion.next();
            let pose = motion.step(now).expect("a stroke");
            assert!((pose.tail - last.tail).abs() < 0.25, "no jump");
            assert!((pose.down - last.down).abs() < 4.0, "no jump");
            last = pose;
            (left, right) = (left.min(pose.tail), right.max(pose.tail));
            if motion.state == State::Rest {
                assert!((900..920).contains(&i), "rests after {i}");
                assert_eq!(pose, Pose::default());
                assert!(motion.next() > now + FRAME);
                return;
            }
        }
        panic!("still swimming");
    }

    #[test]
    fn a_move_ends_before_the_swim() {
        let mut now = Instant::now();
        let mut motion = Motion::new(now);
        now = motion.next();
        motion.step(now);
        let State::Moving(m, mut ran) = motion.state else {
            panic!("no move: {:?}", motion.state);
        };
        motion.set_starting(true, now);
        loop {
            now = motion.next();
            let pose = motion.step(now).expect("a move goes on");
            if motion.state == State::Rest {
                assert_eq!(pose, Pose::default());
                break;
            }
            ran += FRAME.as_secs_f32();
            assert_eq!(motion.state, State::Moving(m, ran));
        }
        assert!(ran + FRAME.as_secs_f32() >= m.seconds(), "{m:?} cut short");
        now = motion.next();
        motion.step(now);
        assert!(matches!(motion.state, State::Swimming(..)));
        // A server that is up at once does not set off a move.
        let mut motion = Motion::new(now);
        motion.set_starting(true, now);
        motion.set_starting(false, now);
        assert_eq!(motion.step(now), None);
    }
}
