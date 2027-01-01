// A new assistant starts with a chat-capable model, never an image, video or
// audio generation model.

import type { ModelsState } from "@/lib/ModelsContext";

export function defaultChatModel(models: Pick<ModelsState, "selected" | "local">): string {
  const { selected, local } = models;
  if (selected) {
    const localSelected = local.find((m) => m.id === selected);
    // A hosted ref, or a local model that chats, is already the right kind.
    if (!localSelected || !localSelected.kinds.length) return selected;
  }
  const chat = local.filter((m) => !m.kinds.length);
  return (chat.find((m) => m.loaded) ?? chat[0])?.id ?? "";
}
