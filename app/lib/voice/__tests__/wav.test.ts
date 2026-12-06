import {
  concatPcm,
  encodeWav,
  floatToPcm16,
  pcm16FromBase64,
  pcm16FromBytes,
  pcm16Level,
  resample,
  rms,
  SAMPLE_RATE,
} from "@/lib/voice/wav";
import { wavSeconds } from "@/lib/media";

const ascii = (b: Uint8Array, at: number, n: number) => String.fromCharCode(...b.slice(at, at + n));

describe("encodeWav", () => {
  const wav = encodeWav(Int16Array.from([0, 1, -1, 32767, -32768]), 16000);
  const view = new DataView(wav.buffer);

  it("writes a 44-byte header for 16 kHz mono PCM16, which is what Nemotron takes", () => {
    expect(wav.length).toBe(44 + 10);
    expect(ascii(wav, 0, 4)).toBe("RIFF");
    expect(ascii(wav, 8, 4)).toBe("WAVE");
    expect(ascii(wav, 12, 4)).toBe("fmt ");
    expect(view.getUint32(4, true)).toBe(36 + 10);
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint32(28, true)).toBe(32000);
    expect(view.getUint16(32, true)).toBe(2);
    expect(view.getUint16(34, true)).toBe(16);
    expect(ascii(wav, 36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(10);
  });

  it("writes the samples little-endian", () => {
    expect([...new Int16Array(wav.buffer.slice(44))]).toEqual([0, 1, -1, 32767, -32768]);
  });

  it("is a file the app's own reader measures", () => {
    const second = encodeWav(new Int16Array(SAMPLE_RATE));
    expect(wavSeconds(second)).toBeCloseTo(1, 3);
  });

  it("an empty recording is a valid header", () => {
    expect(encodeWav(new Int16Array(0)).length).toBe(44);
  });
});

describe("floatToPcm16", () => {
  it("scales and clips", () => {
    expect([...floatToPcm16([0, 0.5, -0.5, 1, -1, 2, -2])]).toEqual([
      0, 16384, -16384, 32767, -32768, 32767, -32768,
    ]);
  });
});

describe("pcm16 from bytes", () => {
  it("reads little-endian signed samples and drops an odd byte", () => {
    expect([...pcm16FromBytes(Uint8Array.from([0xff, 0x7f, 0x00, 0x80, 0x01, 0x00, 0x09]))]).toEqual([
      32767, -32768, 1,
    ]);
  });
  it("reads a recorder's base64 chunk", () => {
    expect([...pcm16FromBase64(btoa(String.fromCharCode(1, 0, 255, 255)))]).toEqual([1, -1]);
  });
});

it("concatPcm joins chunks", () => {
  expect([...concatPcm([Int16Array.of(1, 2), new Int16Array(0), Int16Array.of(3)])]).toEqual([1, 2, 3]);
});

describe("resample", () => {
  const sine = (rate: number, hz: number, seconds: number) =>
    Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) =>
      Math.sin((2 * Math.PI * hz * i) / rate),
    );

  it("keeps the length in seconds", () => {
    expect(resample(sine(48000, 440, 1), 48000, 16000).length).toBe(16000);
    expect(resample(sine(44100, 440, 1), 44100, 16000).length).toBe(16000);
    expect(resample(sine(8000, 440, 1), 8000, 16000).length).toBe(16000);
  });

  it("returns the input when the rates match", () => {
    const a = sine(16000, 100, 0.1);
    expect(resample(a, 16000, 16000)).toBe(a);
  });

  it("keeps a tone's loudness going down", () => {
    const out = resample(sine(48000, 300, 0.5), 48000, 16000);
    expect(rms(out)).toBeCloseTo(Math.SQRT1_2, 1);
  });

  it("averages a constant to the same constant", () => {
    const out = resample(new Float32Array(441).fill(0.25), 44100, 16000);
    expect(Math.min(...out)).toBeCloseTo(0.25, 5);
    expect(Math.max(...out)).toBeCloseTo(0.25, 5);
  });
});

describe("loudness", () => {
  it("is 0 for silence and for nothing, 1 at full scale", () => {
    expect(rms([])).toBe(0);
    expect(rms([0, 0, 0])).toBe(0);
    expect(pcm16Level(Int16Array.of(-32768, -32768))).toBe(1);
    expect(pcm16Level(Int16Array.of(16384, -16384))).toBeCloseTo(0.5, 5);
  });
});
