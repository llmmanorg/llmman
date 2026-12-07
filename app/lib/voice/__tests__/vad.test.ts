import { LIVE_VAD, orbLevel, Vad, type VadState } from "@/lib/voice/vad";

const BLOCK = 100;

function feed(vad: Vad, level: number, ms: number): VadState {
  let state: VadState = vad.state;
  for (let t = 0; t < ms; t += BLOCK) state = vad.push(level, BLOCK);
  return state;
}

describe("Vad", () => {
  it("waits through quiet, hears speech, and ends the turn after 1.2 s of silence", () => {
    const vad = new Vad();
    expect(feed(vad, 0.003, 2000)).toBe("waiting");
    expect(feed(vad, 0.2, 1000)).toBe("speaking");
    expect(feed(vad, 0.003, 1100)).toBe("speaking");
    expect(feed(vad, 0.003, 200)).toBe("ended");
  });

  it("a pause shorter than the silence does not end the turn", () => {
    const vad = new Vad();
    feed(vad, 0.2, 800);
    expect(feed(vad, 0.003, 800)).toBe("speaking");
    expect(feed(vad, 0.2, 500)).toBe("speaking");
    expect(feed(vad, 0.003, 1000)).toBe("speaking");
    expect(feed(vad, 0.003, 300)).toBe("ended");
  });

  it("ignores a click shorter than the minimum speech", () => {
    const vad = new Vad();
    feed(vad, 0.003, 500);
    expect(vad.push(0.5, 100)).toBe("waiting");
    expect(feed(vad, 0.003, 2000)).toBe("waiting");
  });

  it("gives up when nobody speaks for a long while", () => {
    const vad = new Vad();
    expect(feed(vad, 0.002, LIVE_VAD.timeoutMs - BLOCK)).toBe("waiting");
    expect(vad.push(0.002, BLOCK)).toBe("timeout");
  });

  it("stays ended once ended", () => {
    const vad = new Vad();
    feed(vad, 0.3, 600);
    feed(vad, 0, 1300);
    expect(vad.state).toBe("ended");
    expect(vad.push(0.9, 100)).toBe("ended");
  });

  it("ends a turn that never stops at the cap", () => {
    const vad = new Vad({ maxTurnMs: 5000 });
    expect(feed(vad, 0.3, 4900)).toBe("speaking");
    expect(feed(vad, 0.3, 200)).toBe("ended");
  });

  it("adapts to a noisy room: steady noise is not speech, and speech above it is", () => {
    const vad = new Vad();
    feed(vad, 0.04, 1500);
    expect(vad.state).toBe("waiting");
    expect(vad.threshold).toBeGreaterThan(0.1);
    expect(feed(vad, 0.4, 600)).toBe("speaking");
  });

  it("never takes less than the floor for speech, in a silent room", () => {
    const vad = new Vad();
    feed(vad, 0, 500);
    expect(vad.threshold).toBe(LIVE_VAD.floor);
  });
});

it("orbLevel keeps to 0..1", () => {
  expect(orbLevel(-1)).toBe(0);
  expect(orbLevel(0.1)).toBeCloseTo(0.4);
  expect(orbLevel(5)).toBe(1);
});
