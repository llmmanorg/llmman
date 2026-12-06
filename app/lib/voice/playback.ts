// Plays server-made speech and reports when it ends.

import { createAudioPlayer, setAudioModeAsync } from "expo-audio";
import { File, Paths } from "expo-file-system";

import { playing, type Playing } from "@/lib/voice/playing";

export type { Playing };

let counter = 0;

export async function routeToSpeaker(): Promise<void> {
  await setAudioModeAsync({
    playsInSilentMode: true,
    allowsRecording: false,
    shouldRouteThroughEarpiece: false,
    interruptionMode: "duckOthers",
  }).catch(() => {});
}

export function playAudio(bytes: Uint8Array, mime = "audio/wav"): Playing {
  const ext = mime.includes("mpeg") || mime.includes("mp3") ? "mp3" : mime.includes("flac") ? "flac" : "wav";
  const file = new File(Paths.cache, `llmman-speech-${Date.now()}-${counter++}.${ext}`);
  let player: ReturnType<typeof createAudioPlayer> | null = null;
  const { done, cancel, end, ended } = playing(() => {
    try {
      player?.remove();
    } catch {
      // Already released.
    }
    try {
      if (file.exists) file.delete();
    } catch {
      // The system clears the cache anyway.
    }
  });
  void (async () => {
    try {
      await routeToSpeaker();
      if (ended()) return;
      file.create();
      file.write(bytes);
      player = createAudioPlayer({ uri: file.uri });
      player.addListener("playbackStatusUpdate", (s) => {
        if (s.didJustFinish) end();
      });
      player.play();
    } catch {
      end();
    }
  })();
  return { done, cancel };
}
