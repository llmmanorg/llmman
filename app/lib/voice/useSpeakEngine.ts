import { useCallback, useEffect, useRef } from "react";

import { useModels } from "@/lib/ModelsContext";
import { useServers } from "@/lib/ServersContext";
import { pickSpeaker } from "@/lib/voice/models";
import type { SpeakEngine } from "@/lib/voice/speaker";
import { useVoicePrefs } from "@/lib/voicePrefs";

/** Stable getter that reads current values when called, so long loops do not use stale ones. */
export function useSpeakEngine(): () => SpeakEngine {
  const { client } = useServers();
  const { local, providers } = useModels();
  const voice = useVoicePrefs();
  const now = useRef({ client, local, providers, voice });
  useEffect(() => {
    now.current = { client, local, providers, voice };
  });
  return useCallback((): SpeakEngine => {
    const { client: c, local: l, providers: p, voice: v } = now.current;
    const pick = pickSpeaker(v, l, p);
    const language = pick.language ? { language: pick.language } : {};
    return pick.kind === "model" && c
      ? { kind: "model", client: c, model: pick.model, ...language }
      : { kind: "device", ...language };
  }, []);
}
