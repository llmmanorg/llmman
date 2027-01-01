// Assistants live on the device under one key. Writes go through
// `updateAssistants`, which rereads storage and runs one at a time within this
// tab, so two edits here cannot drop one another. A failed read or write is
// reported rather than replaced with an empty list.

import AsyncStorage from "@react-native-async-storage/async-storage";

import { newId } from "@/lib/id";
import { createStore, useStore } from "@/lib/store";
import type { Assistant, AssistantDraft } from "@/lib/assistants/types";

const KEY = "llmman.assistants";

export type AssistantsStatus = "loading" | "ready" | "error";

export interface AssistantsState {
  status: AssistantsStatus;
  list: Assistant[];
  error?: string;
}

const store = createStore<AssistantsState>({ status: "loading", list: [] });
let queue: Promise<unknown> = Promise.resolve();
let loadPromise: Promise<Assistant[]> | null = null;

const errorMessage = (e: unknown) => (e instanceof Error && e.message ? e.message : "Storage unavailable.");

function isAssistant(v: unknown): v is Assistant {
  const a = v as Assistant;
  return (
    !!a &&
    typeof a.id === "string" &&
    typeof a.name === "string" &&
    typeof a.instructions === "string" &&
    typeof a.notes === "string" &&
    typeof a.model === "string" &&
    typeof a.createdAt === "number" &&
    typeof a.updatedAt === "number"
  );
}

export function parseAssistants(raw: string | null): Assistant[] {
  try {
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(isAssistant) : [];
  } catch {
    return [];
  }
}

async function readStored(): Promise<Assistant[]> {
  return parseAssistants(await AsyncStorage.getItem(KEY));
}

/** Reads the stored profiles once; a failed read leaves the status at "error" and can be retried. */
export async function loadAssistants(): Promise<Assistant[]> {
  const current = store.get();
  if (current.status === "ready") return current.list;
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    await queue;
    try {
      const list = await readStored();
      store.set({ status: "ready", list });
      return list;
    } catch (e) {
      store.set({ status: "error", list: [], error: errorMessage(e) });
      throw e;
    } finally {
      loadPromise = null;
    }
  })();
  return loadPromise;
}

export const getAssistants = (): Assistant[] => store.get().list;
export const getAssistantsState = (): AssistantsState => store.get();

/** `fn` gets the list as stored now; calls run one at a time. A failed read or write rejects and changes nothing. */
export function updateAssistants(fn: (assistants: Assistant[]) => Assistant[]): Promise<Assistant[]> {
  const next = queue.then(async () => {
    const assistants = fn(await readStored());
    await AsyncStorage.setItem(KEY, JSON.stringify(assistants));
    store.set({ status: "ready", list: assistants });
    return assistants;
  });
  queue = next.catch(() => {});
  return next;
}

export function updateAssistant(id: string, fn: (assistant: Assistant) => Assistant): Promise<Assistant[]> {
  return updateAssistants((assistants) => assistants.map((a) => (a.id === id ? fn(a) : a)));
}

function draftFields(draft: AssistantDraft) {
  return {
    name: draft.name.trim(),
    instructions: draft.instructions.trim(),
    notes: draft.notes.trim(),
    model: draft.model,
  };
}

export function createAssistant(draft: AssistantDraft, now = Date.now(), id = newId()): Assistant {
  return { id, ...draftFields(draft), createdAt: now, updatedAt: now };
}

export function editedAssistant(assistant: Assistant, draft: AssistantDraft, now = Date.now()): Assistant {
  return { ...assistant, ...draftFields(draft), updatedAt: now };
}

export const useAssistantsState = (): AssistantsState => useStore(store);
export const useAssistants = (): Assistant[] => useStore(store).list;

/** Used by tests: forget the loaded state and pending work. */
export function __resetAssistants(): void {
  queue = Promise.resolve();
  loadPromise = null;
  store.set({ status: "loading", list: [] });
}
