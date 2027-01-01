// The system prompt of a chat started with an assistant: its instructions and
// notes, after any server default system prompt, copied once when it starts.

import type { ChatSettings } from "@/lib/chatSettings";
import type { Assistant } from "@/lib/assistants/types";

/** The system prompt combining a server default (if any) with the assistant's instructions and notes. */
export function assistantPrompt(assistant: Pick<Assistant, "instructions" | "notes">, base?: string): string {
  const parts: string[] = [];
  const basePrompt = base?.trim();
  if (basePrompt) parts.push(basePrompt);
  const instructions = assistant.instructions.trim();
  if (instructions) parts.push(instructions);
  const notes = assistant.notes.trim();
  if (notes) parts.push(`Notes:\n${notes}`);
  return parts.join("\n\n");
}

/** Chat defaults for a chat started with an assistant, with the assistant text copied into `systemPrompt`. */
export function assistantChatSettings(
  assistant: Pick<Assistant, "instructions" | "notes">,
  defaults?: ChatSettings,
): ChatSettings | undefined {
  const { systemPrompt: base, ...rest } = defaults ?? {};
  const prompt = assistantPrompt(assistant, base);
  const settings: ChatSettings = { ...rest, ...(prompt ? { systemPrompt: prompt } : {}) };
  return Object.keys(settings).length ? settings : undefined;
}
