// One chat, or one reply, as plain text to share.

import type { Conversation, Message } from "@/lib/conversations";

/** A file name for the chat: its title made safe, with `.txt`. */
export function exportName(title: string, at = Date.now()): string {
  const base = title
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return `${base || `llmman-chat-${new Date(at).toISOString().slice(0, 10)}`}.txt`;
}

function speaker(m: Message, name: (ref: string) => string): string {
  return m.role === "user" ? "You" : m.model ? name(m.model) : "llmman";
}

/** The chat as text: its title, then each turn under who spoke it. Reasoning and media are left out. */
export function conversationText(conv: Conversation, name: (ref: string) => string = (r) => r): string {
  const turns = conv.messages
    .filter((m) => m.content.trim() || m.files?.length)
    .map((m) => {
      const attached = (m.files ?? []).map((f) => `[Attached: ${f.name}]`);
      return `${speaker(m, name)}:\n${[m.content.trim(), ...attached].filter(Boolean).join("\n")}`;
    });
  return [conv.title.trim(), ...turns].filter(Boolean).join("\n\n");
}
