// Chat search: a chat matches when the query is in its title, a message or a file name, any case.

import {
  listConversations,
  loadConversation,
  type Conversation,
  type ConversationSummary,
} from "@/lib/conversations";

export interface ChatHit {
  chat: ConversationSummary;
  /** A line of the chat around the match, when the title did not match. */
  snippet?: string;
}

const norm = (s: string) => s.toLocaleLowerCase();

/** A line of `text` around the first match of `q` (already lower case), with ellipses where cut. */
export function snippetAround(text: string, q: string, radius = 36): string {
  const flat = text.replace(/\s+/g, " ").trim();
  const at = norm(flat).indexOf(q);
  if (at < 0) return flat.slice(0, radius * 2);
  const start = Math.max(0, at - radius);
  const end = Math.min(flat.length, at + q.length + radius);
  return `${start > 0 ? "…" : ""}${flat.slice(start, end)}${end < flat.length ? "…" : ""}`;
}

/** What a chat matched `query` on, or null: its title, else the first message text or file name that has it. */
export function matchConversation(
  conv: Pick<Conversation, "title" | "messages">,
  query: string,
): { snippet?: string } | null {
  const q = norm(query.trim());
  if (!q) return null;
  if (norm(conv.title).includes(q)) return {};
  for (const m of conv.messages) {
    if (norm(m.content).includes(q)) return { snippet: snippetAround(m.content, q) };
    const file = m.files?.find((f) => norm(f.name).includes(q) || norm(f.text).includes(q));
    if (file) return { snippet: file.name };
  }
  return null;
}

const BATCH = 16;

/** The server's chats that match `query`, newest first. An empty query matches nothing. */
export async function searchConversations(
  server: string,
  query: string,
  signal?: { cancelled: boolean },
): Promise<ChatHit[]> {
  if (!query.trim()) return [];
  const all = await listConversations(server);
  const hits: ChatHit[] = [];
  for (let i = 0; i < all.length; i += BATCH) {
    if (signal?.cancelled) return [];
    const batch = await Promise.all(all.slice(i, i + BATCH).map((s) => loadConversation(s.id)));
    batch.forEach((conv, k) => {
      const summary = all[i + k]!;
      const m = matchConversation(conv ?? { title: summary.title, messages: [] }, query);
      if (m) hits.push({ chat: summary, ...(m.snippet ? { snippet: m.snippet } : {}) });
    });
  }
  return hits;
}
