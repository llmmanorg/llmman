// The temporary chat: one at a time, in memory only (saveConversation skips it).

import { dropConversation } from "@/lib/chatStore";
import { createStore, useStore } from "@/lib/store";

const on = createStore(false);
let current: string | null = null;

export function adoptTemporary(id: string | null) {
  current = id;
}

export function setTemporary(next: boolean) {
  if (on.get() === next) return;
  if (next) on.set(true);
  else endTemporary();
}

export function endTemporary() {
  const id = current;
  current = null;
  if (id) dropConversation(id);
  on.set(false);
}

export const useTemporary = (): boolean => useStore(on);
