//! The manatee mark (build.rs downloads it), bent into a pose.

use crate::motion::{Pose, smooth};

const MARK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/llmman-mark.png"));

/// The share of the square's width that the mark takes at rest. The margin is
/// for the moves.
const WIDTH: f32 = 0.9;

/// The eye in the mark: its centre, and a radius that covers it.
const EYE: (f32, f32) = (199.5, 54.0);
const EYE_RADIUS: f32 = 10.0;

/// Premultiplied RGBA, from 0 to 255.
type Pixel = [f32; 4];

/// Draws the mark at one size.
pub struct Painter {
    side: usize,
    /// The mark at rest, in a square of twice the side: every pixel drawn is
    /// the mean of four samples.
    source: Vec<Pixel>,
    /// The pixels of `source` at the eye: index, open, closed.
    eye: Vec<(usize, Pixel, Pixel)>,
    /// Pixels of the mark per pixel of `source`.
    scale: f32,
    /// The middle of the mark.
    middle: (f32, f32),
}

impl Painter {
    pub fn new(side: usize) -> Self {
        let (rgba, width, height) = decode(MARK);
        let middle = (width as f32 / 2.0, height as f32 / 2.0);
        let scale = width as f32 / (WIDTH * 2.0 * side as f32);
        let mut mark: Vec<Pixel> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| {
                let [r, g, b, a] = px.map(f32::from);
                [r * a / 255.0, g * a / 255.0, b * a / 255.0, a]
            })
            .collect();
        let shrink = |mark: &[Pixel]| shrink(mark, width, height, 2 * side, scale);
        let source = shrink(&mark);
        close_eye(&mut mark, width);
        let eye = shrink(&mark)
            .into_iter()
            .zip(&source)
            .enumerate()
            .filter(|(_, (closed, open))| closed != *open)
            .map(|(i, (closed, open))| (i, *open, closed))
            .collect();
        Self {
            side,
            source,
            eye,
            scale,
            middle,
        }
    }

    pub fn side(&self) -> u32 {
        self.side as u32
    }

    /// RGBA pixels.
    pub fn draw(&mut self, pose: &Pose) -> Vec<u8> {
        for &(i, open, closed) in &self.eye {
            self.source[i] = mix(open, closed, pose.blink);
        }
        let bend = Bend::new(pose, self.middle);
        let half = self.side as f32;
        // The samples sit half a pixel of `source` from the middle of a pixel.
        let (sin, cos) = (bend.turn.0 * bend.zoom / 2.0, bend.turn.1 * bend.zoom / 2.0);
        let samples = [
            (-cos + sin, -sin - cos),
            (cos + sin, sin - cos),
            (-cos - sin, -sin + cos),
            (cos - sin, sin + cos),
        ];
        let mut out = vec![0; self.side * self.side * 4];
        let (pixels, _) = out.as_chunks_mut::<4>();
        for (i, px) in pixels.iter_mut().enumerate() {
            // From the middle of the square, in pixels of the mark.
            let at = |i: usize| (2 * i + 1) as f32 * self.scale - half * self.scale;
            let (x, y, shown) = bend.source(at(i % self.side), at(i / self.side));
            if shown == 0.0 {
                continue;
            }
            let x = (x - self.middle.0) / self.scale + half - 0.5;
            let y = (y - self.middle.1) / self.scale + half - 0.5;
            let mut sum = [0.0; 4];
            for (dx, dy) in samples {
                for (sum, c) in sum.iter_mut().zip(self.sample(x + dx, y + dy)) {
                    *sum += c;
                }
            }
            let [r, g, b, a] = sum;
            if a > 0.0 {
                let colour = |c: f32| (c * 255.0 / a + 0.5) as u8;
                *px = [
                    colour(r),
                    colour(g),
                    colour(b),
                    (a * shown / 4.0 + 0.5) as u8,
                ];
            }
        }
        out
    }

    /// `source` between its pixels; nothing outside.
    fn sample(&self, x: f32, y: f32) -> Pixel {
        let last = (2 * self.side - 1) as f32;
        if !(x >= 0.0 && y >= 0.0 && x < last && y < last) {
            return [0.0; 4];
        }
        let (fx, fy) = (x.fract(), y.fract());
        let i = y as usize * 2 * self.side + x as usize;
        let below = i + 2 * self.side;
        mix(
            mix(self.source[i], self.source[i + 1], fx),
            mix(self.source[below], self.source[below + 1], fx),
            fy,
        )
    }
}

fn mix(a: Pixel, b: Pixel, share: f32) -> Pixel {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * share)
}

/// Finds the place in the mark that a pose shows at a place in the square, and
/// how much of it: nothing where a part turned away and another would follow.
struct Bend<'a> {
    pose: &'a Pose,
    turn: (f32, f32),
    zoom: f32,
    middle: (f32, f32),
}

impl<'a> Bend<'a> {
    /// What a roll turns around: the middle of the smallest circle around the mark.
    const HUB: (f32, f32) = (149.0, 130.0);

    fn new(pose: &'a Pose, middle: (f32, f32)) -> Self {
        Self {
            pose,
            turn: (-pose.tilt).sin_cos(),
            zoom: 1.0 / (1.0 - pose.shrink),
            middle,
        }
    }

    fn source(&self, x: f32, y: f32) -> (f32, f32, f32) {
        let pose = self.pose;
        let hub = (Self::HUB.0 - self.middle.0, Self::HUB.1 - self.middle.1);
        let (x, y) = ((x - hub.0) * self.zoom, (y - pose.down - hub.1) * self.zoom);
        let (sin, cos) = self.turn;
        let (x, y) = (
            x * cos - y * sin + Self::HUB.0,
            x * sin + y * cos + Self::HUB.1,
        );
        // Each part moves fully at its tip and not at all where it joins the body.
        let tail =
            smooth(((x - 75.0) * -0.55 + (y - 132.0) * 0.83) / 45.0) * smooth((108.0 - x) / 24.0);
        let (x, y) = turn(x, y, (75.0, 135.0), -pose.tail * tail);
        let mut shown = 1.0;
        if tail > 0.0 {
            // Not the near flipper.
            shown = ((104.0 - x) / 8.0).max((166.0 - y) / 6.0).clamp(0.0, 1.0);
        }
        // How far a place is below the line from the chin to the belly.
        let below = |(x, y): (f32, f32)| (x - 250.0) * 0.635 + (y - 118.0) * 0.77;
        let front = smooth((below((x, y)) - 3.0) / 14.0)
            * smooth((y - 106.0) / 16.0)
            * smooth((x - 196.0) / 8.0);
        let (x, y) = turn(x, y, (238.0, 125.0), -pose.front * front);
        if front > 0.0 {
            // Not the body or the near flipper; the dark belly line is the edge.
            // A raised flipper loses the corner that the belly hid.
            let corner = 16.0 * smooth((232.0 - x) / 28.0) * smooth(pose.front.abs());
            let edge = (below((x, y)) + 6.0 - corner) / 7.0;
            shown *= edge.min((x - 198.0) / 7.0).clamp(0.0, 1.0);
        }
        let near =
            smooth((y - 120.0) / 70.0) * smooth((x - 84.0) / 34.0) * smooth((212.0 - x) / 34.0);
        (x - pose.near * near, y, shown)
    }
}

fn turn(x: f32, y: f32, around: (f32, f32), angle: f32) -> (f32, f32) {
    if angle == 0.0 {
        return (x, y);
    }
    let (sin, cos) = angle.sin_cos();
    let (x, y) = (x - around.0, y - around.1);
    (x * cos - y * sin + around.0, x * sin + y * cos + around.1)
}

/// Paints the eye over with skin and a happy, closed lid.
fn close_eye(mark: &mut [Pixel], width: usize) {
    let (ex, ey) = EYE;
    let at = |x: f32, y: f32| y as usize * width + x as usize;
    let skin = mark[at(ex, ey - EYE_RADIUS - 2.0)];
    let dark = mark[at(ex, ey)];
    let reach = EYE_RADIUS as i32 + 3;
    for dy in -reach..=reach {
        for dx in -reach..=reach {
            let (dx, dy) = (dx as f32, dy as f32);
            let px = &mut mark[at(ex + dx, ey + dy)];
            *px = mix(*px, skin, smooth(EYE_RADIUS + 1.0 - dx.hypot(dy)));
            // An arch: the upper part of a ring.
            let ring = (dx.hypot(dy - 4.0) - 8.0).abs();
            if dy < 3.0 {
                *px = mix(*px, dark, (3.2 - ring).clamp(0.0, 1.0));
            }
        }
    }
}

/// The mark in the middle of a square, each pixel the mean of the `scale` by
/// `scale` pixels it covers.
fn shrink(mark: &[Pixel], width: usize, height: usize, side: usize, scale: f32) -> Vec<Pixel> {
    // The pixels covered along one axis, with their shares.
    let cover = |i: usize, len: usize| {
        let from = (i as f32 - side as f32 / 2.0) * scale + len as f32 / 2.0;
        let to = from + scale;
        (from.max(0.0) as usize..(to.ceil().max(0.0) as usize).min(len)).map(move |j| {
            let share = (to.min(j as f32 + 1.0) - from.max(j as f32)).max(0.0) / scale;
            (j, share)
        })
    };
    let mut out = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let mut sum = [0.0; 4];
            for (j, high) in cover(y, height) {
                for (i, wide) in cover(x, width) {
                    for (sum, px) in sum.iter_mut().zip(mark[j * width + i]) {
                        *sum += px * high * wide;
                    }
                }
            }
            out.push(sum);
        }
    }
    out
}

/// RGBA pixels, width and height. Panics on a bad PNG; a test decodes ours.
fn decode(png: &[u8]) -> (Vec<u8>, usize, usize) {
    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .expect("embedded PNG header");
    let mut rgba = vec![0; reader.output_buffer_size().expect("embedded PNG size")];
    let info = reader.next_frame(&mut rgba).expect("embedded PNG data");
    assert_eq!(
        (info.color_type, info.bit_depth),
        (png::ColorType::Rgba, png::BitDepth::Eight)
    );
    rgba.truncate(info.buffer_size());
    (rgba, info.width as usize, info.height as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_mark_decodes() {
        let (rgba, width, height) = decode(MARK);
        assert_eq!((width, height), (294, 213));
        assert_eq!(rgba.len(), width * height * 4);
        let eye = (EYE.1 as usize * width + EYE.0 as usize) * 4;
        assert_eq!(rgba[eye + 3], 255, "the eye is opaque");
        assert!(rgba[eye] < 100, "the eye is dark");
    }
}
