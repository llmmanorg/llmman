import type { Dictation } from "@/lib/voice/useDictation";

export const idleDictation: Dictation = {
  state: "idle",
  elapsedMs: 0,
  notice: null,
  levels: [],
  toggle: jest.fn(async () => {}),
  cancel: jest.fn(async () => {}),
};
