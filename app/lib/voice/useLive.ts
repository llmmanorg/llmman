// Live: hands-free turns of listen, transcribe, send as a normal chat turn, speak the reply, repeat.
// Half duplex, so the microphone never hears the voice; works with any text chat model.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { getConversationState, send, stop, subscribe } from "@/lib/chatStore";
import { useModels } from "@/lib/ModelsContext";
import { useServers } from "@/lib/ServersContext";
import { errorText } from "@/lib/errorText";
import { NOT_HEARD } from "@/lib/voice/heard";
import { ensureMic } from "@/lib/voice/useDictation";
import { Speaker } from "@/lib/voice/speaker";
import { useSpeakEngine } from "@/lib/voice/useSpeakEngine";
import { useMicRecorder } from "@/lib/voice/useMicRecorder";
import { useTranscriber } from "@/lib/voice/useTranscriber";
import { LIVE_VAD, Vad } from "@/lib/voice/vad";
import { SpeechStream } from "@/lib/voice/speech";
import { useVoicePrefs } from "@/lib/voicePrefs";

export type LivePhase =
  | "starting"
  | "listening"
  /** Transcribing, then waiting for the reply to begin. */
  | "thinking"
  | "speaking"
  /** Written out without a voice (Live is set not to speak). */
  | "replying"
  | "idle"
  | "muted"
  | "error";

export interface LiveState {
  phase: LivePhase;
  heard: string;
  reply: string;
  /** 0 to 1, while listening. */
  level: number;
  /** Why it is idle, or what went wrong. */
  note: string;
}

export interface Live extends LiveState {
  /** While listening: done talking. Otherwise: cut off the voice and listen. */
  tap(): void;
  mute(): void;
  unmute(): void;
  muted: boolean;
  end(): void;
}

const START: LiveState = { phase: "starting", heard: "", reply: "", level: 0, note: "" };

export function useLive(conversation: string): Live {
  const mic = useMicRecorder();
  const transcriber = useTranscriber();
  const { client, active } = useServers();
  const models = useModels();
  const voice = useVoicePrefs();
  const [state, setState] = useState<LiveState>(START);
  const [muted, setMuted] = useState(false);

  // The loop runs across many renders, so it reads refs.
  const live = useRef({ mic, transcriber, client, active, models, voice });
  useEffect(() => {
    live.current = { mic, transcriber, client, active, models, voice };
  });
  const epoch = useRef(0);
  const ended = useRef(false);
  const mutedRef = useRef(false);
  const speaker = useRef<Speaker | null>(null);
  const finishTurn = useRef<(() => void) | null>(null);
  const patch = useCallback((p: Partial<LiveState>) => setState((s) => ({ ...s, ...p })), []);

  const engine = useSpeakEngine();

  const quiet = useCallback(async () => {
    epoch.current++;
    speaker.current?.stop();
    await live.current.mic.cancel();
  }, []);

  const run = useCallback(async (): Promise<void> => {
    const mine = ++epoch.current;
    const alive = () => !ended.current && epoch.current === mine;
    const fail = (e: unknown) => alive() && patch({ phase: "error", level: 0, note: errorText(e) });

    let missed = false;
    /** Null when the turn is over; "" when nothing was said. */
    const hear = async (): Promise<string | null> => {
      patch({ phase: "listening", level: 0, note: missed ? NOT_HEARD : "" });
      const vad = new Vad(LIVE_VAD);
      let done: (r: "ended" | "timeout") => void = () => {};
      const turn = new Promise<"ended" | "timeout">((resolve) => (done = resolve));
      finishTurn.current = () => done("ended");
      try {
        await live.current.mic.start({
          onLevel: (level, ms) => {
            if (!alive()) return;
            patch({ level });
            const s = vad.push(level, ms);
            if (s === "ended" || s === "timeout") done(s);
          },
          onLimit: () => done("ended"),
        });
      } catch (e) {
        fail(e);
        return null;
      }
      const result = await turn;
      finishTurn.current = null;
      if (!alive()) return null;
      if (result === "timeout") {
        await live.current.mic.cancel();
        patch({ phase: "idle", level: 0, note: "Tap the orb when you want to talk." });
        return null;
      }
      patch({ phase: "thinking", level: 0 });
      const wav = await live.current.mic.stop();
      if (!alive()) return null;
      if (!wav) {
        missed = true;
        return "";
      }
      try {
        const text = (await live.current.transcriber.run(wav)).trim();
        missed = !text;
        return alive() ? text : null;
      } catch (e) {
        fail(e);
        return null;
      }
    };

    /** False when the turn ended early. */
    const answer = async (text: string): Promise<boolean> => {
      const { client: c, active: server, models: m, voice: v } = live.current;
      const conv = getConversationState(conversation).conv;
      if (!c || !conv) {
        fail(new Error("There is no chat to talk in."));
        return false;
      }
      const out = v.speakInLive
        ? new Speaker(engine(), (on) => alive() && on && patch({ phase: "speaking" }))
        : null;
      speaker.current = out;
      const stream = new SpeechStream();
      const at = conv.messages.length + 1;
      let spoken = 0;
      patch({ heard: text, reply: "", phase: "thinking", note: "" });
      const follow = () => {
        if (!alive()) return;
        const content = getConversationState(conversation).conv?.messages[at]?.content ?? "";
        if (content.length <= spoken) return;
        const delta = content.slice(spoken);
        spoken = content.length;
        patch({ reply: content, ...(out ? {} : { phase: "replying" as const }) });
        for (const sentence of stream.push(delta)) out?.say(sentence);
      };
      const off = subscribe(follow);
      try {
        await send(
          c,
          conversation,
          text,
          {
            loaded: m.isLoaded(conv.model),
            server: server ? { name: server.name, url: server.url } : undefined,
          },
          [],
          { voice: true },
        );
        m.markLoaded(conv.model);
      } finally {
        off();
      }
      if (!alive()) return false;
      follow();
      for (const sentence of stream.flush()) out?.say(sentence);
      const failed = getConversationState(conversation).conv?.messages[at]?.error;
      if (failed) {
        out?.stop();
        fail(new Error(failed));
        return false;
      }
      await out?.whenIdle();
      return alive();
    };

    while (alive()) {
      if (mutedRef.current) {
        patch({ phase: "muted", level: 0, note: "" });
        return;
      }
      const text = await hear();
      if (text === null) return;
      if (text && !(await answer(text))) return;
    }
  }, [conversation, engine, patch]);

  const start = useCallback(async () => {
    if (!(await ensureMic())) {
      patch({ phase: "error", note: "Live needs the microphone." });
      return;
    }
    try {
      await live.current.transcriber.model();
    } catch (e) {
      patch({ phase: "error", note: errorText(e) });
      return;
    }
    void run();
  }, [run, patch]);

  useEffect(() => {
    ended.current = false;
    // Deferred so the loop reads the refs after this render's effects.
    const timer = setTimeout(() => void start(), 0);
    return () => {
      clearTimeout(timer);
      ended.current = true;
      void quiet();
    };
    // Once, when Live opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const tap = useCallback(() => {
    const phase = state.phase;
    if (phase === "starting") return;
    if (phase === "listening") {
      finishTurn.current?.();
      return;
    }
    if (phase === "error") {
      void start();
      return;
    }
    if (mutedRef.current) return;
    void (async () => {
      stop(conversation);
      await quiet();
      void run();
    })();
  }, [state.phase, conversation, quiet, run, start]);

  const mute = useCallback(() => {
    mutedRef.current = true;
    setMuted(true);
    // Only the microphone is muted: a reply in progress goes on.
    if (state.phase === "listening" || state.phase === "idle") {
      void (async () => {
        await quiet();
        patch({ phase: "muted", level: 0, note: "" });
      })();
    }
  }, [state.phase, quiet, patch]);

  const unmute = useCallback(() => {
    mutedRef.current = false;
    setMuted(false);
    if (state.phase === "muted" || state.phase === "idle") void run();
  }, [state.phase, run]);

  const end = useCallback(() => {
    ended.current = true;
    stop(conversation);
    void quiet();
  }, [conversation, quiet]);

  return useMemo(() => ({ ...state, muted, tap, mute, unmute, end }), [state, muted, tap, mute, unmute, end]);
}
