// llmman://new?prompt=…[&send=1][&gem=<id>]: opens a new chat, e.g. from an iOS Shortcut or Android launcher shortcut.

import { router, useLocalSearchParams } from "expo-router";
import { useEffect } from "react";

import { requestNewChat } from "@/lib/newChat";
import { endTemporary } from "@/lib/temporaryChat";

export default function NewChatLink() {
  const params = useLocalSearchParams<{ prompt?: string; send?: string; gem?: string }>();
  useEffect(() => {
    endTemporary();
    const prompt = typeof params.prompt === "string" ? params.prompt : undefined;
    requestNewChat({
      ...(prompt ? { prompt } : {}),
      ...(prompt && (params.send === "1" || params.send === "true") ? { send: true } : {}),
      ...(typeof params.gem === "string" && params.gem ? { gem: params.gem } : {}),
    });
    router.replace("/");
    // Once, for the link that opened it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return null;
}
