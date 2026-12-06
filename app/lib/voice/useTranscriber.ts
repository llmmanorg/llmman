// Transcribes a recording via /v1/audio/transcriptions: the chosen model, else the first local one,
// else a hosted provider's. The audio is never kept.

import { useCallback } from "react";

import { transcribe } from "@/api/audio";
import { isAbort } from "@/api/client";
import { explain } from "@/api/errors";
import { useModels } from "@/lib/ModelsContext";
import { useServers } from "@/lib/ServersContext";
import { heardText } from "@/lib/voice/heard";
import { findHostedTranscriber, pickTranscriptionModel } from "@/lib/voice/models";
import { useVoicePrefs } from "@/lib/voicePrefs";

/** Keyed by server and providers so the catalogs are asked once. */
const hosted = new Map<string, Promise<string | null>>();

const NO_TRANSCRIBER =
  "This server has no model that can turn speech into text. Pull a speech model (for example Nemotron Transcribe) on the computer, or connect a provider with one, then choose it in Settings → Voice.";

export interface Transcriber {
  /** Throws a plain-words error when there is none. */
  model(): Promise<string>;
  /** "" when there was no speech (lib/voice/heard.ts). */
  run(wav: Uint8Array, signal?: AbortSignal): Promise<string>;
}

export function useTranscriber(): Transcriber {
  const { client, active } = useServers();
  const models = useModels();
  const voice = useVoicePrefs();
  const { local, providers } = models;

  const model = useCallback(async (): Promise<string> => {
    if (!client) throw new Error("There is no server to send the recording to.");
    const found = pickTranscriptionModel(local, providers, voice.inputModel);
    if (found) return found;
    const key = `${client.url}\n${providers
      .map((p) => p.id)
      .sort()
      .join(",")}`;
    let search = hosted.get(key);
    if (!search) {
      search = findHostedTranscriber(client, providers).catch(() => null);
      hosted.set(key, search);
    }
    const remote = await search;
    // Do not cache a miss: a provider may be added later.
    if (!remote) hosted.delete(key);
    if (!remote) throw new Error(NO_TRANSCRIBER);
    return remote;
  }, [client, local, providers, voice.inputModel]);

  const run = useCallback(
    async (wav: Uint8Array, signal?: AbortSignal): Promise<string> => {
      if (!client) throw new Error("There is no server to send the recording to.");
      const chosen = await model();
      try {
        return heardText(await transcribe(client, { model: chosen, wav, language: voice.language, signal }));
      } catch (e) {
        if (isAbort(e)) throw e;
        throw new Error(explain(e, active ?? { url: client.url }).title);
      }
    },
    [client, active, model, voice.language],
  );

  return { model, run };
}
