// "Read aloud" on a reply, one voice at a time. Replies are spoken sentence by sentence so a
// text-to-speech model starts at once.

import { createStore, useStore } from "@/lib/store";
import { Speaker, type SpeakEngine } from "@/lib/voice/speaker";
import { SpeechStream } from "@/lib/voice/speech";

let speaker: Speaker | null = null;
const reading = createStore<string | null>(null);

export const useReading = (): string | null => useStore(reading);

export function stopReading(): void {
  speaker?.stop();
  speaker = null;
  reading.set(null);
}

export function toggleReading(key: string, markdown: string, engine: SpeakEngine): void {
  if (reading.get() === key) {
    stopReading();
    return;
  }
  stopReading();
  const mine = new Speaker(engine);
  speaker = mine;
  reading.set(key);
  const stream = new SpeechStream();
  for (const sentence of [...stream.push(markdown), ...stream.flush()]) mine.say(sentence);
  void mine.whenIdle().then(() => {
    if (speaker === mine) {
      speaker = null;
      reading.set(null);
    }
  });
}
