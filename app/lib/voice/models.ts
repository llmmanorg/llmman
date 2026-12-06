// Picks the models that transcribe and speak. The daemon cannot tell a speech-to-text model from a
// text-to-speech one by capabilities, so one without images or video is offered for both jobs.

import { remoteRef, type ApiClient } from "@/api/client";
import type { HostedProvider, LocalChatModel } from "@/lib/ModelsContext";
import { isAvailable } from "@/lib/modelName";
import type { VoicePrefs } from "@/lib/voicePrefs";

type Caps = Pick<LocalChatModel, "id" | "capabilities"> & { size?: number };

const HOSTED_STT = /(whisper|transcri|speech-to-text|\bstt\b|\basr\b|parakeet|canary|scribe)/i;
const HOSTED_TTS = /(\btts\b|text-to-speech|speech|voice|kokoro|orpheus|bark)/i;

// Whole word only: `asr` in `qwen-asr`, not in `casrole`.
const word = (w: string) => `(?:^|[^a-z0-9])(?:${w})(?:[^a-z0-9]|$)`;
/** Matches by name whatever /api/show lists. */
const LOCAL_STT = new RegExp(
  [
    "whisper|transcri|speech-to-text|voxtral|moonshine|wav2vec|sensevoice|paraformer|parakeet|canary",
    word("asr|stt|scribe"),
    "lfm\\d*[-_. ]?audio|qwen\\d*(?:\\.\\d+)?[-_. ]?(?:asr|audio)|granite[-_. ]?(?:\\d+[-_. ])*speech",
  ].join("|"),
  "i",
);
/** Families that also make text models: counts only with the audio capability. */
const LOCAL_STT_IF_AUDIO = /nemotron/i;
const LOCAL_TTS = new RegExp(
  `${word("tts|bark|yue|dia")}|text-to-speech|kokoro|orpheus|parler|xtts|outetts|musicgen|audiogen|stable-audio`,
  "i",
);

const hasAudio = (m: Pick<LocalChatModel, "capabilities">) => !!m.capabilities?.includes("audio");
const makesPictures = (m: Pick<LocalChatModel, "capabilities">) =>
  !!m.capabilities?.some((c) => c === "image" || c === "video");
const isChat = (m: Pick<LocalChatModel, "capabilities">) => !!m.capabilities?.includes("completion");

/** Billions of parameters from a name (`12b`, `e4b`, `135M`); null when it states none. */
export function paramsFromName(id: string): number | null {
  const hit = /(?:^|[^a-z0-9.])e?(\d+(?:\.\d+)?)([bm])(?![a-z0-9])/i.exec(id);
  if (!hit) return null;
  const n = Number(hit[1]);
  return hit[2]!.toLowerCase() === "m" ? n / 1000 : n;
}

/** For ordering: bytes on disk, else the name's parameters at about 4 bits, else unknown. */
function weight(m: Caps): number {
  if (m.size) return m.size;
  const b = paramsFromName(m.id);
  return b === null ? Infinity : b * 0.6e9;
}

// Best first for Automatic: speech-named, speech-only, audio chat models (they may answer instead of
// transcribing), then TTS-named; smaller first within a tier.
export function transcriptionModels(local: readonly Caps[]): Caps[] {
  const tier = (m: Caps): number | null => {
    if (makesPictures(m)) return null;
    const tts = LOCAL_TTS.test(m.id);
    const named = LOCAL_STT.test(m.id) || (hasAudio(m) && LOCAL_STT_IF_AUDIO.test(m.id));
    if (named && !tts) return 0;
    if (!hasAudio(m)) return null;
    if (tts) return 3;
    return isChat(m) ? 2 : 1;
  };
  return local
    .map((m, i) => ({ m, i, t: tier(m), w: weight(m) }))
    .filter((x): x is typeof x & { t: number } => x.t !== null)
    .sort((a, b) => a.t - b.t || (a.w === b.w ? 0 : a.w < b.w ? -1 : 1) || a.i - b.i)
    .map((x) => x.m);
}

export function speechModels(local: readonly Caps[]): Caps[] {
  return local.filter((m) => hasAudio(m) && !makesPictures(m));
}

export function looksLikeTranscriptionModel(id: string): boolean {
  return HOSTED_STT.test(id);
}

export function looksLikeSpeechModel(id: string): boolean {
  return HOSTED_TTS.test(id) && !HOSTED_STT.test(id);
}

/** Null when no local model can, so a hosted one is tried next (`findHostedTranscriber`). */
export function pickTranscriptionModel(
  local: readonly Caps[],
  providers: readonly { id: string }[],
  preferred: string,
): string | null {
  if (preferred && isAvailable(preferred, local, providers)) return preferred;
  // A TTS model would otherwise be picked for want of another.
  return transcriptionModels(local).find((m) => !LOCAL_TTS.test(m.id))?.id ?? null;
}

export async function findHostedTranscriber(
  client: Pick<ApiClient, "providerModels">,
  providers: readonly Pick<HostedProvider, "id" | "models">[],
): Promise<string | null> {
  for (const p of providers) {
    let models = p.models;
    if (!models) models = await client.providerModels(p.id).catch(() => []);
    const hit = models.find((m) => looksLikeTranscriptionModel(m.id));
    if (hit) return remoteRef(p.id, hit.id);
  }
  return null;
}

export type SpeakChoice =
  { kind: "device"; language?: string } | { kind: "model"; model: string; language?: string };

export function pickSpeaker(
  prefs: Pick<VoicePrefs, "speakEngine" | "speakModel" | "language">,
  local: readonly Caps[],
  providers: readonly { id: string }[],
): SpeakChoice {
  const language = prefs.language || undefined;
  if (prefs.speakEngine === "model" && isAvailable(prefs.speakModel, local, providers))
    return { kind: "model", model: prefs.speakModel, ...(language ? { language } : {}) };
  return { kind: "device", ...(language ? { language } : {}) };
}
