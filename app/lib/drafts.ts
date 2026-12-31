// Unsent messages live only in memory while switching between chats.
import { useSyncExternalStore } from "react";

import type { AttachedFile } from "@/lib/files";

interface Draft {
  text: string;
  images: string[];
  files: AttachedFile[];
}

const empty: Draft = { text: "", images: [], files: [] };
const drafts = new Map<string, Draft>();
const pending = new Map<string, { count: number }>();
const listeners = new Set<() => void>();

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => void listeners.delete(fn);
}

function notify() {
  for (const fn of listeners) fn();
}

export function getDraft(id: string) {
  return drafts.get(id);
}

export function useDraft(id: string) {
  const draft = useSyncExternalStore(subscribe, () => getDraft(id) ?? empty);
  const attaching = useSyncExternalStore(subscribe, () => pending.has(id));
  return { ...draft, attaching };
}

export function setDraft(id: string, changes: Partial<Draft>) {
  const draft = { ...empty, ...getDraft(id), ...changes };
  if (draft.text || draft.images.length || draft.files.length) drafts.set(id, draft);
  else drafts.delete(id);
  notify();
}

// A read belongs to the chat, even while its screen is gone. Sending or
// deleting that chat ends the batch, even if a new draft starts with the same id.
export async function attachToDraft<T>(
  id: string,
  load: () => Promise<T>,
  apply: (draft: Draft, result: T) => void,
) {
  const batch = pending.get(id) ?? { count: 0 };
  batch.count++;
  pending.set(id, batch);
  notify();
  try {
    const result = await load();
    if (pending.get(id) === batch) apply(getDraft(id) ?? empty, result);
  } catch (error) {
    if (pending.get(id) === batch) throw error;
  } finally {
    if (--batch.count === 0 && pending.get(id) === batch) {
      pending.delete(id);
      notify();
    }
  }
}

export function clearDraft(id: string) {
  pending.delete(id);
  drafts.delete(id);
  notify();
}
