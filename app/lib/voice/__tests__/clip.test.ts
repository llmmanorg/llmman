import { CLIP, clipToWav, trimToSpeech } from "@/lib/voice/clip";
import { SAMPLE_RATE } from "@/lib/voice/wav";

const MS = SAMPLE_RATE / 1000;

/** A steady tone standing in for speech. */
function tone(ms: number, amp = 0.3): Int16Array {
  const out = new Int16Array(Math.round(ms * MS));
  for (let i = 0; i < out.length; i++)
    out[i] = Math.round(amp * 0x7fff * Math.sin((2 * Math.PI * 220 * i) / SAMPLE_RATE));
  return out;
}

/** Deterministic pseudo-random hiss. */
function room(ms: number, amp = 0.002): Int16Array {
  const out = new Int16Array(Math.round(ms * MS));
  let x = 12345;
  for (let i = 0; i < out.length; i++) {
    x = (x * 1103515245 + 12345) & 0x7fffffff;
    out[i] = Math.round((x / 0x7fffffff - 0.5) * 2 * amp * 0x7fff);
  }
  return out;
}

const join = (...parts: Int16Array[]) => {
  const out = new Int16Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
};
const ms = (s: Int16Array) => s.length / MS;

describe("trimToSpeech", () => {
  it("cuts the silence before and after the speech and keeps 300 ms on each side", () => {
    const clip = join(room(2000), tone(1000), room(3000));
    const out = trimToSpeech(clip)!;
    expect(ms(out)).toBeGreaterThanOrEqual(1000 + 2 * CLIP.padMs - 25);
    expect(ms(out)).toBeLessThanOrEqual(1000 + 2 * CLIP.padMs + 25);
    expect(Math.abs(out[Math.round(100 * MS)]!)).toBeLessThan(200);
    expect(
      Math.max(...Array.from(out.subarray(Math.round(400 * MS), Math.round(1200 * MS))).map(Math.abs)),
    ).toBeGreaterThan(5000);
  });

  it("keeps all of a recording that is speech from the start to the end", () => {
    const clip = tone(1500);
    expect(ms(trimToSpeech(clip)!)).toBe(1500);
  });

  it("keeps a pause inside the speech whole", () => {
    const clip = join(room(1000), tone(500), room(250), tone(500), room(1000));
    expect(ms(trimToSpeech(clip)!)).toBeGreaterThan(500 + 250 + 500 + 2 * CLIP.padMs - 25);
    const longPause = join(room(1000), tone(500), room(1500), tone(500), room(1000));
    expect(ms(trimToSpeech(longPause)!)).toBeGreaterThan(500 + 1500 + 500);
  });

  it("is null for digital silence, a quiet room, and a click", () => {
    expect(trimToSpeech(new Int16Array(SAMPLE_RATE * 3))).toBeNull();
    expect(trimToSpeech(room(3000))).toBeNull();
    expect(trimToSpeech(join(room(1500), tone(60), room(1500)))).toBeNull();
  });

  it("is null for nothing at all", () => {
    expect(trimToSpeech(new Int16Array(0))).toBeNull();
    expect(trimToSpeech(new Int16Array(10))).toBeNull();
  });

  it("hears a quiet voice over a hissy room", () => {
    const clip = join(room(1500, 0.004), tone(800, 0.05), room(1500, 0.004));
    expect(trimToSpeech(clip)).not.toBeNull();
  });

  it("does not clip the edges of the first and last words at the clip's ends", () => {
    const out = trimToSpeech(join(tone(400), room(2000)))!;
    expect(ms(out)).toBeCloseTo(400 + CLIP.padMs, -1);
  });
});

describe("clipToWav", () => {
  const view = (b: Uint8Array) => new DataView(b.buffer, b.byteOffset, b.byteLength);
  const tag = (b: Uint8Array, at: number) => String.fromCharCode(...b.subarray(at, at + 4));

  it("makes a 16 kHz mono PCM16 WAV of just the speech", () => {
    const wav = clipToWav(join(room(2000), tone(1000), room(2000)))!;
    expect(tag(wav, 0)).toBe("RIFF");
    expect(tag(wav, 8)).toBe("WAVE");
    expect(view(wav).getUint32(24, true)).toBe(16000);
    expect(view(wav).getUint16(22, true)).toBe(1);
    const seconds = view(wav).getUint32(40, true) / 2 / SAMPLE_RATE;
    expect(seconds).toBeGreaterThan(1.5);
    expect(seconds).toBeLessThan(1.7);
    expect(wav.length).toBe(44 + view(wav).getUint32(40, true));
  });

  it("makes nothing from silence, a short tap, or a click", () => {
    expect(clipToWav(room(4000))).toBeNull();
    expect(clipToWav(tone(200))).toBeNull();
    expect(clipToWav(join(room(2000), tone(40), room(2000)))).toBeNull();
  });
});
