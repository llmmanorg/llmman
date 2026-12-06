// Voice activity detection for the hands-free loop, from the recorder's loudness alone (no model).

export interface VadOptions {
  silenceMs: number;
  /** Shorter speech is a cough or a click. */
  minSpeechMs: number;
  /** Listening gives up after this much silence with no speech. */
  timeoutMs: number;
  maxTurnMs: number;
  floor: number;
  ratio: number;
  /** The first moments only measure the room's noise. */
  calibrationMs: number;
  noiseCap: number;
}

export const LIVE_VAD: VadOptions = {
  silenceMs: 1200,
  minSpeechMs: 250,
  timeoutMs: 12_000,
  maxTurnMs: 90_000,
  floor: 0.015,
  ratio: 3,
  calibrationMs: 200,
  noiseCap: 0.05,
};

export type VadState = "waiting" | "speaking" | "ended" | "timeout";

/** Once `ended` or `timeout`, `state` stays there. */
export class Vad {
  private readonly opts: VadOptions;
  private noise = 0;
  private elapsed = 0;
  private speechMs = 0;
  private quietMs = 0;
  private heard = false;
  state: VadState = "waiting";

  constructor(opts: Partial<VadOptions> = {}) {
    this.opts = { ...LIVE_VAD, ...opts };
  }

  get threshold(): number {
    return Math.max(this.opts.floor, this.noise * this.opts.ratio);
  }

  push(level: number, ms: number): VadState {
    if (this.state === "ended" || this.state === "timeout") return this.state;
    this.elapsed += ms;
    if (this.elapsed <= this.opts.calibrationMs) {
      const seen = Math.min(level, this.opts.noiseCap);
      this.noise = this.noise === 0 ? seen : Math.min(this.noise, seen);
      return this.state;
    }
    const loud = level > this.threshold;
    if (!loud) {
      this.noise = this.noise === 0 ? level : level < this.noise ? level : this.noise * 0.98 + level * 0.02;
    }
    if (loud) {
      this.speechMs += ms;
      this.quietMs = 0;
      if (this.speechMs >= this.opts.minSpeechMs) {
        this.heard = true;
        this.state = "speaking";
      }
    } else {
      this.quietMs += ms;
      if (!this.heard) this.speechMs = 0;
    }
    if (this.heard && this.quietMs >= this.opts.silenceMs) this.state = "ended";
    else if (this.elapsed >= this.opts.maxTurnMs) this.state = this.heard ? "ended" : "timeout";
    else if (!this.heard && this.elapsed >= this.opts.timeoutMs) this.state = "timeout";
    return this.state;
  }
}

/** Speech is rarely above 0.3, so the orb scales up from there. */
export function orbLevel(level: number): number {
  return Math.max(0, Math.min(1, level * 4));
}
