// The phone microphone via @siteed/audio-studio (16 kHz mono PCM16); expo-audio alone records only
// compressed formats on Android, which the server cannot read.

import { useAudioRecorder, type AudioDataEvent } from "@siteed/audio-studio";
import { useCallback, useEffect, useMemo, useRef } from "react";

import { clipToWav } from "@/lib/voice/clip";
import { MAX_RECORD_MS, type MicRecorder, type RecordStart } from "@/lib/voice/recorder";
import { concatPcm, floatToPcm16, pcm16FromBase64, pcm16Level, SAMPLE_RATE } from "@/lib/voice/wav";

function samplesOf(event: Pick<AudioDataEvent, "data">): Int16Array {
  const { data } = event;
  if (typeof data === "string") return pcm16FromBase64(data);
  if (data instanceof Int16Array) return data;
  return floatToPcm16(data);
}

/** The last chunk can arrive just after `stopRecording` resolves. */
const TAIL_MS = 120;

export function useMicRecorder(): MicRecorder {
  const recorder = useAudioRecorder();
  const chunks = useRef<Int16Array[]>([]);
  const options = useRef<RecordStart>({});
  const active = useRef(false);
  const limit = useRef<ReturnType<typeof setTimeout> | null>(null);
  const api = useRef(recorder);
  useEffect(() => {
    api.current = recorder;
  });

  const clearLimit = () => {
    if (limit.current) clearTimeout(limit.current);
    limit.current = null;
  };

  const start = useCallback(async (opts: RecordStart = {}) => {
    if (active.current) return;
    chunks.current = [];
    options.current = opts;
    active.current = true;
    try {
      await api.current.startRecording({
        sampleRate: SAMPLE_RATE,
        channels: 1,
        encoding: "pcm_16bit",
        interval: 100,
        keepAwake: false,
        showNotification: false,
        output: { primary: { enabled: false } },
        onAudioStream: async (event) => {
          if (!active.current) return;
          const samples = samplesOf(event);
          if (!samples.length) return;
          chunks.current.push(samples);
          options.current.onLevel?.(pcm16Level(samples), (samples.length / SAMPLE_RATE) * 1000);
        },
      });
    } catch (e) {
      active.current = false;
      throw new Error(
        e instanceof Error && e.message
          ? `Could not start recording: ${e.message}`
          : "Could not start recording.",
      );
    }
    limit.current = setTimeout(() => options.current.onLimit?.(), MAX_RECORD_MS);
  }, []);

  const finish = useCallback(async (keep: boolean): Promise<Uint8Array | null> => {
    if (!active.current) return null;
    clearLimit();
    try {
      await api.current.stopRecording();
    } catch {
      // Already stopped by the system.
    }
    await new Promise((r) => setTimeout(r, TAIL_MS));
    active.current = false;
    const samples = concatPcm(chunks.current);
    chunks.current = [];
    return keep ? clipToWav(samples, SAMPLE_RATE) : null;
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
