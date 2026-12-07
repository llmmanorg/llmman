// The browser microphone: getUserMedia into an AudioWorklet (ScriptProcessor fallback), resampled
// to the same 16 kHz WAV a phone makes. Needs a secure context.

import { useCallback, useMemo, useRef } from "react";

import { clipToWav } from "@/lib/voice/clip";
import { MAX_RECORD_MS, type MicRecorder, type RecordStart } from "@/lib/voice/recorder";
import { concatSamples, floatToPcm16, resample, rms, SAMPLE_RATE } from "@/lib/voice/wav";

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buf = []; this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      this.buf.push(new Float32Array(ch));
      this.n += ch.length;
      if (this.n >= 2048) {
        const out = new Float32Array(this.n);
        let at = 0;
        for (const b of this.buf) { out.set(b, at); at += b.length; }
        this.port.postMessage(out, [out.buffer]);
        this.buf = []; this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("llmman-capture", Capture);
`;

interface Session {
  stream: MediaStream;
  context: AudioContext;
  chunks: Float32Array[];
  teardown: () => void;
}

export function useMicRecorder(): MicRecorder {
  const session = useRef<Session | null>(null);
  const limit = useRef<ReturnType<typeof setTimeout> | null>(null);

  const start = useCallback(async (opts: RecordStart = {}) => {
    if (session.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        window.isSecureContext
          ? "This browser cannot record audio."
          : "The microphone needs a secure page. Open llmman at localhost or over https.",
      );
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (e) {
      const denied =
        e instanceof DOMException && (e.name === "NotAllowedError" || e.name === "SecurityError");
      throw new Error(
        denied
          ? "The microphone is blocked. Allow it in the browser's site settings, then try again."
          : "No microphone could be opened.",
      );
    }
    const context = new AudioContext();
    const chunks: Float32Array[] = [];
    const source = context.createMediaStreamSource(stream);
    const take = (samples: Float32Array) => {
      chunks.push(samples);
      opts.onLevel?.(rms(samples), (samples.length / context.sampleRate) * 1000);
    };
    let teardown: () => void;
    try {
      if (!context.audioWorklet) throw new Error("no worklet");
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      try {
        await context.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      const node = new AudioWorkletNode(context, "llmman-capture");
      node.port.onmessage = (e: MessageEvent<Float32Array>) => take(e.data);
      source.connect(node);
      teardown = () => {
        node.port.onmessage = null;
        source.disconnect();
        node.disconnect();
      };
    } catch {
      // No worklet support: the older node runs on the page's thread.
      const node = context.createScriptProcessor(4096, 1, 1);
      node.onaudioprocess = (e) => take(new Float32Array(e.inputBuffer.getChannelData(0)));
      source.connect(node);
      node.connect(context.destination);
      teardown = () => {
        node.onaudioprocess = null;
        source.disconnect();
        node.disconnect();
      };
    }
    session.current = { stream, context, chunks, teardown };
    limit.current = setTimeout(() => opts.onLimit?.(), MAX_RECORD_MS);
  }, []);

  const finish = useCallback(async (keep: boolean): Promise<Uint8Array | null> => {
    const s = session.current;
    if (!s) return null;
    session.current = null;
    if (limit.current) clearTimeout(limit.current);
    limit.current = null;
    s.teardown();
    s.stream.getTracks().forEach((t) => t.stop());
    const rate = s.context.sampleRate;
    void s.context.close().catch(() => {});
    if (!keep) return null;
    const joined = concatSamples(s.chunks, (n) => new Float32Array(n));
    return clipToWav(floatToPcm16(resample(joined, rate, SAMPLE_RATE)), SAMPLE_RATE);
  }, []);

  return useMemo(
    () => ({
      start,
      stop: () => finish(true),
      cancel: async () => void (await finish(false)),
    }),
    [start, finish],
  );
}
