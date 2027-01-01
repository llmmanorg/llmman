// Conversations live on the device, per server: an index of summaries, and
// each conversation's messages under its own key, so the list loads without
// reading every chat. Where: AsyncStorage on a phone, IndexedDB on the web
// (lib/chatStorage.ts and .web.ts).

import { fromExport } from "@/lib/chatImport";
import type { ChatSettings } from "@/lib/chatSettings";
import type { AttachedFile } from "@/lib/files";
import { importWebUiChats as importFromWebUi, storage } from "@/lib/chatStorage";
import { errorText } from "@/lib/errorText";
import { newId } from "@/lib/id";
import type { GeneratedMedia, MediaOptions } from "@/lib/media";
import { removeConversationMedia } from "@/lib/mediaFiles";

export interface Message {
  role: "user" | "assistant";
  content: string;
  /** Images attached to a user message, as `data:` URLs (sent as OpenAI `image_url` parts). */
  images?: string[];
  /** Text files attached to a user message; their text goes to the model with it. */
  files?: AttachedFile[];
  /** A user message that was spoken (Live), transcribed on the server. */
  voice?: boolean;
  /** The model's reasoning, kept apart from the answer and shown collapsed. */
  reasoning?: string;
  /** How long the model reasoned before it answered. */
  thoughtMs?: number;
  /** The model that wrote an assistant message. */
  model?: string;
  /** How long an assistant message took, from the request to its last token. */
  durationMs?: number;
  at: number;
  finishReason?: string | null;
  /** Set when the reply failed: a plain headline (api/errors.ts explain). */
  error?: string;
  /** The raw error under the headline, shown small. */
  errorDetail?: string;
  /** llmman refused the phone's key: offer to update it rather than retry. */
  keyRejected?: boolean;
  /** The user pressed Stop. */
  stopped?: boolean;
  /** A user message that was a media generation prompt, not a chat turn. */
  generate?: boolean;
  /** A generated reply: the prompt it was made from. */
  prompt?: string;
  /** A generated reply: the options it was made with. */
  request?: MediaOptions;
  /** A generated reply: the picture, clip or sound. */
  media?: GeneratedMedia;
}

export interface Conversation {
  id: string;
  /** URL of the server the conversation belongs to. */
  server: string;
  title: string;
  model: string;
  /** The model's thinking level for this chat (`reasoning_effort`); unset: its default. */
  effort?: string;
  /** System prompt, temperature, max tokens; started from the server's defaults. */
  settings?: ChatSettings;
  /** The options of media generation runs, with a media generation model. */
  media?: MediaOptions;
  /** Kept at the top of the chat list. */
  pinned?: boolean;
  /** Never written to storage; gone when the chat is left. */
  temporary?: boolean;
  /** A task's run: the chat holds its result. */
  task?: string;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
}

export type ConversationSummary = Omit<Conversation, "messages"> & { preview: string };

export function newConversation(
  server: string,
  model: string,
  settings?: ChatSettings,
  extra: Partial<Pick<Conversation, "temporary" | "task" | "title">> = {},
): Conversation {
  const now = Date.now();
  return {
    id: newId(),
    server,
    title: "",
    model,
    ...(settings && Object.keys(settings).length ? { settings: { ...settings } } : {}),
    ...extra,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

/** A title from the first prompt: its first line without markdown markers, shortened at a word. */
export function titleFrom(text: string, max = 48): string {
  const line = text
    .trim()
    .split("\n")[0]!
    .replace(/^\s*(#{1,6}|>|[-*+]|\d+[.)])\s+/, "")
    .replace(/(\*\*|__|~~|`+|\*)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (line.length <= max) return line;
  const cut = line.slice(0, max);
  const space = cut.lastIndexOf(" ");
  return `${(space > max / 2 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

function summarize(conv: Conversation): ConversationSummary {
  const { messages, ...rest } = conv;
  const last = [...messages].reverse().find((m) => m.content.trim());
  return { ...rest, preview: last ? last.content.trim().slice(0, 120) : "" };
}

/** The stored index; a read that fails throws. */
async function readIndexStrict(): Promise<ConversationSummary[]> {
  const parsed = await storage.getIndex();
  return Array.isArray(parsed) ? parsed.filter((s) => s && typeof s.id === "string") : [];
}

/** The stored index for showing, empty when it can't be read. */
async function readIndex(): Promise<ConversationSummary[]> {
  try {
    return await readIndexStrict();
  } catch {
    return [];
  }
}

const indexListeners = new Set<() => void>();

// Other tabs of the web UI share this storage. They are told only that the
// list changed, never what a chat contains.
let conversationChannel: BroadcastChannel | undefined;

function getConversationChannel(): BroadcastChannel | undefined {
  if (!conversationChannel && typeof BroadcastChannel !== "undefined") {
    conversationChannel = new BroadcastChannel("llmman-conversations");
    // Node keeps its process alive for an open channel; browsers have no unref.
    (conversationChannel as BroadcastChannel & { unref?: () => void }).unref?.();
    conversationChannel.onmessage = () => {
      // Only local listeners: posting again would send it back and forth forever.
      for (const l of indexListeners) l();
    };
  }
  return conversationChannel;
}

function conversationsChanged() {
  for (const l of indexListeners) l();
  getConversationChannel()?.postMessage(null);
}

/** Calls `fn` after the conversation list changes (the drawer's list); returns an unsubscribe. */
export function onConversationsChanged(fn: () => void): () => void {
  getConversationChannel();
  indexListeners.add(fn);
  return () => indexListeners.delete(fn);
}

// Index writes are serialized: two chats saving at once must not drop one.
// An index that can't be read fails the write: writing over it would leave
// only the chat being saved.
let indexQueue: Promise<unknown> = Promise.resolve();
function queueIndexWrite(write: () => Promise<void>): Promise<void> {
  const next = indexQueue.then(write);
  indexQueue = next.catch(() => {});
  return next;
}

function updateIndex(fn: (index: ConversationSummary[]) => ConversationSummary[]): Promise<void> {
  return queueIndexWrite(async () => {
    await storage.setIndex(fn(await readIndexStrict()));
    conversationsChanged();
  });
}

/** A server's conversations, newest first. */
export async function listConversations(server: string): Promise<ConversationSummary[]> {
  await indexQueue;
  return (await readIndex()).filter((s) => s.server === server).sort((a, b) => b.updatedAt - a.updatedAt);
}

export async function loadConversation(id: string): Promise<Conversation | null> {
  try {
    return await storage.getChat(id);
  } catch {
    return null;
  }
}

/** The chat itself was written, but the list in the drawer was not updated. */
export class ChatIndexError extends Error {}

/** Saves a conversation that has messages; an empty or temporary one is not kept. */
export async function saveConversation(conv: Conversation): Promise<void> {
  if (!conv.messages.length || conv.temporary) return;
  await storage.setChat(conv);
  const summary = summarize(conv);
  try {
    await updateIndex((index) => [summary, ...index.filter((s) => s.id !== conv.id)]);
  } catch (cause) {
    throw new ChatIndexError(errorText(cause ?? "") || "Storage unavailable.", { cause });
  }
}

/** Another tab may have changed or deleted the chat since its list update failed. */
export function retryConversationIndex(id: string): Promise<void> {
  return queueIndexWrite(async () => {
    if (storage.reindexChat) {
      if (!(await storage.reindexChat(id))) return;
    } else {
      // A failed read must keep the warning. Only a missing record means deletion.
      const stored = await storage.getChat(id);
      const index = await readIndexStrict();
      const rest = index.filter((s) => s.id !== id);
      if (!stored && rest.length === index.length) return;
      await storage.setIndex(stored ? [summarize(stored), ...rest] : rest);
    }
    conversationsChanged();
  });
}

export async function deleteConversation(id: string): Promise<void> {
  await storage.removeChats([id]);
  await updateIndex((index) => index.filter((s) => s.id !== id));
  await removeConversationMedia([id]);
}

/** Removes a server's conversations; returns their ids. */
export async function deleteServerConversations(server: string): Promise<string[]> {
  await indexQueue;
  const ids = (await readIndex()).filter((s) => s.server === server).map((s) => s.id);
  await storage.removeChats(ids);
  await updateIndex((index) => index.filter((s) => s.server !== server));
  await removeConversationMedia(ids);
  return ids;
}

/** Every conversation on this device, every server's, newest first (Settings → Export). */
export async function allConversations(): Promise<Conversation[]> {
  await indexQueue;
  const index = (await readIndex()).sort((a, b) => b.updatedAt - a.updatedAt);
  const out: Conversation[] = [];
  for (const s of index) {
    const conv = await loadConversation(s.id);
    if (conv) out.push(conv);
  }
  return out;
}

/**
 * The export file: every conversation as JSON, as the web UI's Export
 * writes it. Media is left out (it has no JSON form), marked as omitted:
 * attached images, and a generated result's bytes (a Blob on the web, a
 * file on a phone), whose kind, type and size stay.
 */
export function exportJson(convs: Conversation[]): string {
  const omitMedia = (key: string, value: unknown) => {
    if (key === "images" && value) return { omitted: true };
    if (typeof Blob !== "undefined" && value instanceof Blob) {
      return { type: value.type, size: value.size, omitted: true };
    }
    if (key === "media" && value && typeof value === "object" && "bytes" in value) {
      const { blob: _blob, path: _path, ...rest } = value as GeneratedMedia;
      return { ...rest, omitted: true };
    }
    return value;
  };
  return JSON.stringify(convs, omitMedia, 2);
}

/**
 * Adds the chats of an export file (exportJson) to `server`. A chat that is
 * already on this device, and a record that is not a chat, are skipped. A
 * file that is not an export throws, and then nothing is added.
 */
export function importJson(text: string, server: string): Promise<{ added: number; skipped: number }> {
  // In the index queue, as importWebUiChats below.
  const next = indexQueue.then(async () => {
    let records: unknown;
    try {
      records = JSON.parse(text.replace(/^\uFEFF/, ""));
    } catch {
      // Said below.
    }
    const chats = Array.isArray(records) ? records.map((r) => fromExport(r, server)) : [];
    if (!Array.isArray(records) || (records.length && !chats.some((c) => c))) {
      throw new Error("This file is not an export of llmman chats.");
    }
    const index = await readIndexStrict();
    const have = new Set(index.map((s) => s.id));
    const fresh: Conversation[] = [];
    for (const conv of chats) {
      if (!conv || have.has(conv.id)) continue;
      have.add(conv.id);
      fresh.push(conv);
    }
    if (fresh.length) {
      try {
        for (const conv of fresh) await storage.setChat(conv);
        await storage.setIndex([...fresh.map(summarize), ...index]);
      } catch (e) {
        // Storage is full, say: a chat the list does not have could never be deleted.
        await storage.removeChats(fresh.map((conv) => conv.id)).catch(() => {});
        throw e;
      }
      conversationsChanged();
    }
    return { added: fresh.length, skipped: chats.length - fresh.length };
  });
  indexQueue = next.catch(() => {});
  return next;
}

/**
 * Imports the chats of llmman's built-in web UI on this origin onto
 * `server`, once (the web only); returns how many were added.
 */
export function importWebUiChats(server: string): Promise<number> {
  // In the index queue: a chat saved meanwhile must not drop an import.
  const next = indexQueue.then(async () => {
    const added = await importFromWebUi(server);
    if (added) conversationsChanged();
    return added;
  });
  indexQueue = next.catch(() => {});
  return next;
}

/** Removes every conversation on this device; returns their ids. */
export async function deleteAllConversations(): Promise<string[]> {
  await indexQueue;
  const ids = (await readIndex()).map((s) => s.id);
  await storage.removeChats(ids);
  await updateIndex(() => []);
  await removeConversationMedia(ids);
  return ids;
}
