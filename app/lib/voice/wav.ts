// 16 kHz mono PCM16 WAV, which llama.cpp and llmman's speech workers (Nemotron, Canary) all decode.

import { bytesFromBase64 } from "@/api/media";

/** Nemotron wants exactly this. */
export const SAMPLE_RATE = 16000;

export function floatToPcm16(input: ArrayLike<number>): Int16Array {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]!));
    out[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
  }
  return out;
}

export function pcm16FromBytes(bytes: Uint8Array): Int16Array {
  const n = bytes.length >> 1;
  const out = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const v = bytes[2 * i]! | (bytes[2 * i + 1]! << 8);
    out[i] = v >= 0x8000 ? v - 0x10000 : v;
  }
  return out;
}

export function pcm16FromBase64(b64: string): Int16Array {
  return pcm16FromBytes(bytesFromBase64(b64));
}

export function concatSamples<T extends Int16Array | Float32Array>(
  chunks: readonly T[],
  alloc: (length: number) => T,
): T {
  const out = alloc(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

export const concatPcm = (chunks: readonly Int16Array[]) => concatSamples(chunks, (n) => new Int16Array(n));

/** Down: a box filter, enough for clean recognition. Up: linear interpolation. */
export function resample(input: Float32Array, from: number, to: number): Float32Array {
  if (from === to || input.length === 0) return input;
  const ratio = from / to;
  const length = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(length);
  if (ratio <= 1) {
    for (let i = 0; i < length; i++) {
      const pos = i * ratio;
      const a = Math.floor(pos);
      const b = Math.min(input.length - 1, a + 1);
      const frac = pos - a;
      out[i] = input[a]! * (1 - frac) + input[b]! * frac;
    }
    return out;
  }
  for (let i = 0; i < length; i++) {
    const start = i * ratio;
    const end = Math.min(input.length, start + ratio);
    let sum = 0;
    let weight = 0;
    for (let k = Math.floor(start); k < end; k++) {
      const w = Math.min(k + 1, end) - Math.max(k, start);
      if (w <= 0) continue;
      sum += input[k]! * w;
      weight += w;
    }
    out[i] = weight ? sum / weight : 0;
  }
  return out;
}

export function encodeWav(samples: Int16Array, sampleRate = SAMPLE_RATE): Uint8Array {
  const dataBytes = samples.length * 2;
  const out = new Uint8Array(44 + dataBytes);
  const view = new DataView(out.buffer);
  const tag = (at: number, text: string) => {
    for (let i = 0; i < text.length; i++) out[at + i] = text.charCodeAt(i);
  };
  tag(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  tag(36, "data");
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < samples.length; i++) view.setInt16(44 + 2 * i, samples[i]!, true);
  return out;
}

/** Root mean square, 0 (silence) to 1 (full scale). */
export function rms(samples: ArrayLike<number>, scale = 1): number {
  if (!samples.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i]! / scale;
    sum += v * v;
  }
  return Math.sqrt(sum / samples.length);
}

export function pcm16Level(samples: Int16Array): number {
  return rms(samples, 0x8000);
}
