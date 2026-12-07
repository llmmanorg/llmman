// Plays server-made speech in the browser.

import { playing, type Playing } from "@/lib/voice/playing";

export type { Playing };

export async function routeToSpeaker(): Promise<void> {}

export function playAudio(bytes: Uint8Array, mime = "audio/wav"): Playing {
  const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type: mime }));
  const audio = new Audio(url);
  const { done, cancel, end } = playing(() => {
    audio.pause();
    URL.revokeObjectURL(url);
  });
  audio.onended = end;
  audio.onerror = end;
  audio.play().catch(end);
  return { done, cancel };
}
