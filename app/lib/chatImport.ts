// Reads back the file that Settings → Export writes (conversations.ts
// exportJson). It may come from another version or have been edited, so
// every field is checked. Images and generated media are not in it, only
// marked as omitted: they are left out and the text is kept.

import { toInput, parseSettings, type ChatSettings } from "@/lib/chatSettings";
import type { Conversation, Message } from "@/lib/conversations";
import type { AttachedFile } from "@/lib/files";
import {
  MEDIA_KINDS,
  normalizeOptions,
  parseMediaOptions,
  toMediaInput,
  type MediaOptions,
} from "@/lib/media";

type Fields = Record<string, unknown>;
const isObject = (v: unknown): v is Fields => !!v && typeof v === "object" && !Array.isArray(v);
const str = (v: unknown): string | undefined => (typeof v === "string" ? v : undefined);
const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);

const isFile = (v: unknown): v is AttachedFile =>
  isObject(v) && typeof v.name === "string" && typeof v.text === "string" && num(v.bytes) !== undefined;

/** Media options; those outside the form's limits are the model's defaults. */
function optionsFrom(raw: unknown): MediaOptions | undefined {
  const kind = isObject(raw) ? MEDIA_KINDS.find((k) => k === raw.kind) : undefined;
  const parsed = kind && parseMediaOptions(toMediaInput(normalizeOptions(raw)), kind);
  return parsed?.ok ? parsed.value : kind && { kind };
}

function messageFrom(raw: unknown): Message | null {
  if (!isObject(raw) || (raw.role !== "user" && raw.role !== "assistant")) return null;
  const m: Message = { role: raw.role, content: str(raw.content) ?? "", at: num(raw.at) ?? 0 };
  // A picture sent without a word: an empty turn is refused by some providers.
  if (m.role === "user" && !m.content && raw.images) m.content = "[image]";
  if (Array.isArray(raw.files)) {
    const files = raw.files.filter(isFile);
    if (files.length) m.files = files;
  }
  for (const k of ["reasoning", "model", "finishReason", "error", "errorDetail"] as const) {
    const v = str(raw[k]);
    if (v) m[k] = v;
  }
  for (const k of ["thoughtMs", "durationMs"] as const) {
    const v = num(raw[k]);
    if (v !== undefined) m[k] = v;
  }
  for (const k of ["voice", "stopped", "generate"] as const) if (raw[k] === true) m[k] = true;
  if (typeof raw.prompt === "string") m.prompt = raw.prompt;
  const request = optionsFrom(raw.request);
  if (request && m.role === "assistant") m.request = request;
  return m;
}

/** Settings the chat settings form would take; undefined for others. */
function settingsFrom(raw: unknown): ChatSettings | undefined {
  if (!isObject(raw)) return undefined;
  const [temperature, maxTokens] = [num(raw.temperature), num(raw.maxTokens)];
  const parsed = parseSettings(toInput({ systemPrompt: str(raw.systemPrompt), temperature, maxTokens }));
  return parsed.ok && Object.keys(parsed.value).length ? parsed.value : undefined;
}

/** One exported conversation, put on `server`; null for a record that is not a chat. */
export function fromExport(raw: unknown, server: string): Conversation | null {
  if (!isObject(raw) || !Array.isArray(raw.messages)) return null;
  const id = str(raw.id);
  // On a phone the id names the folder that is removed with the chat: nothing that is a path.
  if (!id || !/^[\w-]+$/.test(id)) return null;
  const messages = raw.messages.map(messageFrom).filter((m): m is Message => m !== null);
  if (!messages.length) return null;
  const settings = settingsFrom(raw.settings);
  const media = optionsFrom(raw.media);
  const createdAt = num(raw.createdAt) ?? messages[0]!.at;
  const assistant = str(raw.assistant);
  return {
    id,
    server,
    title: str(raw.title) ?? "",
    model: str(raw.model) ?? "",
    ...(raw.effort && typeof raw.effort === "string" ? { effort: raw.effort } : {}),
    ...(assistant ? { assistant } : {}),
    ...(settings ? { settings } : {}),
    ...(media ? { media } : {}),
    ...(raw.pinned === true ? { pinned: true } : {}),
    createdAt,
    updatedAt: num(raw.updatedAt) ?? createdAt,
    messages,
  };
}
