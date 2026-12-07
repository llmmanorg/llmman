// Device-wide voice settings. A model named here is used only when the server offers it; empty
// means "pick for me" (lib/voice/models.ts).

import { createPersistedStore, useStore } from "@/lib/store";

export type SpeakEngineChoice = "device" | "model";

export interface VoicePrefs {
  inputModel: string;
  speakEngine: SpeakEngineChoice;
  speakModel: string;
  /** A hint like "en" or "fr-CA"; empty is automatic. */
  language: string;
  speakInLive: boolean;
}

export const DEFAULT_VOICE: VoicePrefs = {
  inputModel: "",
  speakEngine: "device",
  speakModel: "",
  language: "",
  speakInLive: true,
};

export function parseVoicePrefs(raw: string | null): VoicePrefs {
  let o: Record<string, unknown> = {};
  try {
    const parsed = raw ? JSON.parse(raw) : {};
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) o = parsed;
  } catch {}
  const str = (v: unknown) => (typeof v === "string" ? v.trim() : "");
  return {
    inputModel: str(o.inputModel),
    speakEngine: o.speakEngine === "model" ? "model" : "device",
    speakModel: str(o.speakModel),
    language: str(o.language),
    speakInLive: o.speakInLive !== false,
  };
}

const voice = createPersistedStore("llmman.voice", parseVoicePrefs, DEFAULT_VOICE);

export const loadVoicePrefs = voice.load;
export const getVoicePrefs = voice.get;
export const setVoicePrefs = (patch: Partial<VoicePrefs>): Promise<void> =>
  voice.save(parseVoicePrefs(JSON.stringify({ ...voice.get(), ...patch })));
export const useVoicePrefs = (): VoicePrefs => useStore(voice);
