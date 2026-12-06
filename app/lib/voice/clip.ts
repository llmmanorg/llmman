// The speech part of a recording, using the Live loop's loudness test (vad.ts); a model asked to
// transcribe silence makes something up, so a clip with no speech is not sent.

import { MIN_RECORD_MS } from "@/lib/voice/recorder";
import { encodeWav, pcm16Level, SAMPLE_RATE } from "@/lib/voice/wav";

export interface ClipOptions {
  padMs: number;
  frameMs: number;
  minSpeechMs: number;
  joinMs: number;
  floor: number;
  ratio: number;
  /** Caps the clip's own quiet, so loud speech with no pauses is still kept. */
  noiseCap: number;
}

export const CLIP: ClipOptions = {
  padMs: 300,
  frameMs: 20,
  minSpeechMs: 150,
  joinMs: 300,
  floor: 0.01,
  ratio: 3,
  noiseCap: 0.01,
};

/** Null when there is no speech. */
export function trimToSpeech(
  samples: Int16Array,
  rate = SAMPLE_RATE,
  options: Partial<ClipOptions> = {},
): Int16Array | null {
  const o = { ...CLIP, ...options };
  const size = Math.max(1, Math.round((rate * o.frameMs) / 1000));
  const frames = Math.floor(samples.length / size);
  if (frames === 0) return null;
  const levels = new Float64Array(frames);
  for (let i = 0; i < frames; i++) levels[i] = pcm16Level(samples.subarray(i * size, (i + 1) * size));
  const quiet = Array.from(levels).sort((a, b) => a - b)[Math.floor(frames / 10)]!;
  const threshold = Math.max(o.floor, Math.min(quiet, o.noiseCap) * o.ratio);

  const join = Math.max(1, Math.round(o.joinMs / o.frameMs));
  const minLoud = Math.max(1, Math.round(o.minSpeechMs / o.frameMs));
  let first = -1;
  let last = -1;
  let runStart = -1;
  let runEnd = -1;
  let runLoud = 0;
  const close = () => {
    if (runLoud >= minLoud) {
      if (first < 0) first = runStart;
      last = runEnd;
    }
    runStart = -1;
    runLoud = 0;
  };
  for (let i = 0; i < frames; i++) {
    if (levels[i]! > threshold) {
      if (runStart >= 0 && i - runEnd > join) close();
      if (runStart < 0) runStart = i;
      runEnd = i;
      runLoud++;
    }
  }
  if (runStart >= 0) close();
  if (first < 0) return null;

  const pad = Math.round((rate * o.padMs) / 1000);
  const from = Math.max(0, first * size - pad);
  const to = Math.min(samples.length, (last + 1) * size + pad);
  return samples.slice(from, to);
}

/** Null when the take is too short to hold a word or has no speech. */
export function clipToWav(samples: Int16Array, rate = SAMPLE_RATE): Uint8Array | null {
  if ((samples.length / rate) * 1000 < MIN_RECORD_MS) return null;
  const speech = trimToSpeech(samples, rate);
  return speech ? encodeWav(speech, rate) : null;
}
