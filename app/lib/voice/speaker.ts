// Speaks utterances in turn with the device's voice or the server's text-to-speech model; the next
// one is made while the current plays, so a streaming reply has no gaps.

import * as Speech from "expo-speech";

import { synthesizeSpeech } from "@/api/audio";
import type { ApiClient } from "@/api/client";
import { playAudio, routeToSpeaker } from "@/lib/voice/playback";
import { playing, type Playing } from "@/lib/voice/playing";

export type SpeakEngine =
  | { kind: "device"; language?: string }
  | {
      kind: "model";
      client: ApiClient;
      model: string;
      voice?: string;
      /** Language for the device voice used as a fallback when the model fails. */
      language?: string;
    };

interface Utterance {
  text: string;
  ready: Promise<{ play(): Playing } | null>;
}

function deviceVoice(text: string, language?: string): { play(): Playing } {
  return {
    play() {
      let cancelled = false;
      // A voice that never reports done (none installed, a browser dropping the event) must not stall Live.
      const limit = setTimeout(() => voice.end(), Math.max(8000, text.length * 150));
      const voice = playing(() => clearTimeout(limit));
      void routeToSpeaker().then(() => {
        if (cancelled) return;
        Speech.speak(text, {
          ...(language ? { language } : {}),
          onDone: voice.end,
          onStopped: voice.end,
          onError: voice.end,
        });
      });
      return {
        done: voice.done,
        cancel() {
          cancelled = true;
          void Speech.stop();
          voice.end();
        },
      };
    },
  };
}

export class Speaker {
  private queue: Utterance[] = [];
  private current: Playing | null = null;
  private running = false;
  private generation = 0;
  private abort = new AbortController();
  private waiting: (() => void)[] = [];

  constructor(
    private readonly engine: SpeakEngine,
    private readonly onSpeaking?: (speaking: boolean) => void,
  ) {}

  say(text: string): void {
    const t = text.trim();
    if (!t) return;
    this.queue.push({ text: t, ready: this.make(t, this.abort.signal) });
    void this.drain();
  }

  stop(): void {
    this.generation++;
    this.abort.abort();
    this.abort = new AbortController();
    this.queue = [];
    this.current?.cancel();
    this.current = null;
    void Speech.stop();
    if (this.running) this.onSpeaking?.(false);
    this.running = false;
    this.flushWaiters();
  }

  get speaking(): boolean {
    return this.running || this.queue.length > 0;
  }

  whenIdle(): Promise<void> {
    return this.speaking ? new Promise((resolve) => this.waiting.push(resolve)) : Promise.resolve();
  }

  private flushWaiters() {
    if (this.speaking) return;
    const w = this.waiting;
    this.waiting = [];
    for (const f of w) f();
  }

  private async make(text: string, signal: AbortSignal): Promise<{ play(): Playing } | null> {
    if (this.engine.kind === "device") return deviceVoice(text, this.engine.language);
    try {
      const { bytes, mime } = await synthesizeSpeech(this.engine.client, {
        model: this.engine.model,
        input: text,
        voice: this.engine.voice,
        signal,
      });
      return { play: () => playAudio(bytes, mime) };
    } catch {
      if (signal.aborted) return null;
      // Fall back to the device voice so the reply is never silent.
      return deviceVoice(text, this.engine.language);
    }
  }

  private async drain() {
    if (this.running) return;
    this.running = true;
    this.onSpeaking?.(true);
    const generation = this.generation;
    try {
      while (this.queue.length && generation === this.generation) {
        const next = this.queue.shift()!;
        const voice = await next.ready;
        if (!voice || generation !== this.generation) break;
        this.current = voice.play();
        await this.current.done;
        if (generation === this.generation) this.current = null;
      }
    } finally {
      // After a stop() the state is already reset, and may be a new drain's.
      if (generation === this.generation) {
        this.running = false;
        this.onSpeaking?.(false);
        this.flushWaiters();
      }
    }
  }
}
