// A new conversation for an assistant: its model, and its instructions and
// notes copied into the system prompt now, so later profile edits do not
// change this chat.

import { newConversation, type Conversation } from "@/lib/conversations";
import type { Server } from "@/lib/servers";
import { assistantChatSettings } from "@/lib/assistants/prompt";
import type { Assistant } from "@/lib/assistants/types";

export function conversationForAssistant(
  assistant: Assistant,
  server: Pick<Server, "url" | "chatDefaults">,
  fallbackModel = "",
): Conversation {
  return newConversation(
    server.url,
    assistant.model || fallbackModel,
    assistantChatSettings(assistant, server.chatDefaults),
    { assistant: assistant.id },
  );
}
