// Start a new conversation with an assistant chosen: its model, instructions
// and notes apply when home creates the chat. Leaving a temporary chat this way
// drops it.

import { router } from "expo-router";
import { useCallback } from "react";

import type { Assistant } from "@/lib/assistants/types";
import { useModels } from "@/lib/ModelsContext";
import { requestNewChat } from "@/lib/newChat";
import { endTemporary } from "@/lib/temporaryChat";

export function useOpenAssistantChat(): (assistant: Assistant) => void {
  const { select } = useModels();
  return useCallback(
    (assistant: Assistant) => {
      if (assistant.model) select(assistant.model);
      endTemporary();
      requestNewChat({ assistant: assistant.id });
      router.navigate("/");
    },
    [select],
  );
}
