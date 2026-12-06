// Dictation into the prompt bar; the recording is sent to the server's transcription model and never written to disk.

import { useFocusEffect } from "expo-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { Platform } from "react-native";

import { isAbort } from "@/api/client";
import { alert } from "@/lib/alert";
import { errorText } from "@/lib/errorText";
import { NOT_HEARD } from "@/lib/voice/heard";
import { getMicStatus, openMicSettings, requestMic } from "@/lib/voice/permission";
import { useMicRecorder } from "@/lib/voice/useMicRecorder";
import { useTranscriber } from "@/lib/voice/useTranscriber";

export type DictationState = "idle" | "recording" | "transcribing";

function explainMic(status: Awaited<ReturnType<typeof getMicStatus>>): void {
  if (status.state === "unsupported") {
    alert("Microphone not available", status.reason ?? "This device cannot record audio here.");
    return;
  }
  const buttons =
    Platform.OS === "web"
      ? [{ text: "OK" }]
      : [
          { text: "Not now", style: "cancel" as const },
          { text: "Open Settings", onPress: openMicSettings },
        ];
  alert(
    "Microphone access is off",
    Platform.OS === "web"
      ? "llmman needs the microphone to hear you. Allow it in the browser's site settings (the icon next to the address), then try again."
      : "llmman needs the microphone to hear you; it is only on while you dictate or talk in Live, and nothing is recorded to the device. Turn it on in Settings.",
    buttons,
  );
}

/** False, after telling the user why, when the microphone cannot be used. */
export async function ensureMic(): Promise<boolean> {
  let status = await getMicStatus();
  if (status.state === "undetermined") status = await requestMic();
  if (status.state === "granted") return true;
  explainMic(status);
  return false;
}

export interface Dictation {
  state: DictationState;
  elapsedMs: number;
  /** Shown after a recording with no speech. */
  notice: string | null;
  /** Loudness readings (0 to 1), newest last. */
  levels: number[];
  toggle(): Promise<void>;
  cancel(): Promise<void>;
}

const BARS = 24;
const NOTICE_MS = 5000;

export function useDictation(onText: (text: string) => void): Dictation {
  const mic = useMicRecorder();
  const transcriber = useTranscriber();
  const [state, setState] = useState<DictationState>("idle");
  const [elapsedMs, setElapsedMs] = useState(0);
  const [levels, setLevels] = useState<number[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const started = useRef(0);
  const stateRef = useRef(state);
  const onTextRef = useRef(onText);
  useEffect(() => {
    stateRef.current = state;
    onTextRef.current = onText;
  });
  const abort = useRef<AbortController | null>(null);
  // Bumped on cancel so a start still awaiting the permission or the model does not record.
  const attempt = useRef(0);

  useEffect(() => {
    if (state !== "recording") return;
    const timer = setInterval(() => setElapsedMs(Date.now() - started.current), 250);
    return () => clearInterval(timer);
  }, [state]);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), NOTICE_MS);
    return () => clearTimeout(timer);
  }, [notice]);

  const finish = useCallback(async () => {
    setState("transcribing");
    const controller = new AbortController();
    abort.current = controller;
    try {
      const wav = await mic.stop();
      const text = wav ? await transcriber.run(wav, controller.signal) : "";
      if (text) onTextRef.current(text);
      else setNotice(NOT_HEARD);
    } catch (e) {
      if (!isAbort(e)) alert("Could not transcribe", errorText(e));
    } finally {
      abort.current = null;
      setState("idle");
      setLevels([]);
    }
  }, [mic, transcriber]);

  const toggle = useCallback(async () => {
    if (stateRef.current === "transcribing") return;
    if (stateRef.current === "recording") return finish();
    setNotice(null);
    const mine = attempt.current;
    if (!(await ensureMic()) || attempt.current !== mine) return;
    try {
      await transcriber.model();
    } catch (e) {
      if (attempt.current === mine) alert("Dictation is not set up", errorText(e));
      return;
    }
    if (attempt.current !== mine) return;
    try {
      started.current = Date.now();
      setElapsedMs(0);
      setLevels([]);
      await mic.start({
        onLevel: (level) => setLevels((l) => [...l.slice(-(BARS - 1)), Math.min(1, level * 6)]),
        onLimit: () => void finish(),
      });
      if (attempt.current !== mine) return void (await mic.cancel());
      setState("recording");
    } catch (e) {
      alert("Could not start recording", errorText(e));
    }
  }, [mic, transcriber, finish]);

  const cancel = useCallback(async () => {
    attempt.current++;
    abort.current?.abort();
    if (stateRef.current === "recording") await mic.cancel();
    setState("idle");
    setLevels([]);
  }, [mic]);

  // Also fires when another page opens over the screen.
  const cancelRef = useRef(cancel);
  useEffect(() => {
    cancelRef.current = cancel;
  });
  useFocusEffect(useCallback(() => () => void cancelRef.current(), []));

  return { state, elapsedMs, notice, levels, toggle, cancel };
}
