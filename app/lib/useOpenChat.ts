// Start a new conversation, optionally with a given model chosen (the
// Models screen's "Chat" action): home is always a new chat. Leaving a
// temporary chat this way drops it.

import { router } from "expo-router";
import { useCallback } from "react";

import { useModels } from "@/lib/ModelsContext";
import { requestPlainChat } from "@/lib/newChat";
import { endTemporary } from "@/lib/temporaryChat";

export function useOpenChat(): (model?: string) => void {
  const { select } = useModels();
  return useCallback(
    (model?: string) => {
      if (model) select(model);
      endTemporary();
      requestPlainChat();
      router.navigate("/");
    },
    [select],
  );
}
