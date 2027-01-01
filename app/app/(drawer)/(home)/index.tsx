// Home: a new chat. Once it has a message it moves to /c/<id> and home starts another; a temporary chat stays, as it is never saved.

import { router } from "expo-router";
import { useIsFocused } from "expo-router/react-navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { View } from "react-native";

import { ChatScreen } from "@/components/chat/ChatScreen";
import { conversationForAssistant } from "@/lib/assistants/chat";
import { getAssistants } from "@/lib/assistants/store";
import {
  getConversationState,
  openConversation,
  setModel,
  subscribe,
  useConversation,
} from "@/lib/chatStore";
import { newConversation } from "@/lib/conversations";
import { useModels } from "@/lib/ModelsContext";
import { consumeRequest, isPendingRequest, setHomeCustom, useNewChatRequest } from "@/lib/newChat";
import { useServers } from "@/lib/ServersContext";
import { adoptTemporary, useTemporary } from "@/lib/temporaryChat";
import { useTheme } from "@/lib/theme";

export default function Home() {
  const c = useTheme();
  const { active } = useServers();
  const { selected } = useModels();
  const request = useNewChatRequest();
  const temporary = useTemporary();
  const [id, setId] = useState<string | null>(null);
  const [round, setRound] = useState(0);
  const { conv } = useConversation(id ?? undefined);
  const focused = useIsFocused();
  const [launch, setLaunch] = useState<{ prompt?: string; send?: boolean }>({});
  // "New chat" only takes back a home chat that is customised (link prompt, temporary, Task mode).
  const custom = useRef({ chat: false, task: false });
  const taskMode = useCallback((task: boolean) => {
    custom.current.task = task;
    setHomeCustom(custom.current.chat || task);
  }, []);

  // A fresh conversation for the active server (it is only saved once it has
  // a message), and another when the server's chat defaults change, so the
  // next chat starts with the ones just saved.
  const defaults = JSON.stringify(active?.chatDefaults ?? {});
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const isRequest = isPendingRequest(request);
    void (async () => {
      const assistantId = isRequest ? request.assistant : undefined;
      const assistant = assistantId ? getAssistants().find((a) => a.id === assistantId) : undefined;
      const fresh = assistant
        ? conversationForAssistant(assistant, active, selected)
        : newConversation(active.url, selected, active.chatDefaults, temporary ? { temporary: true } : {});
      await openConversation(fresh.id, fresh);
      if (cancelled) return;
      consumeRequest(request);
      adoptTemporary(!assistant && temporary ? fresh.id : null);
      const prompt = isRequest ? request.prompt : undefined;
      custom.current = { chat: temporary || !!prompt || !!assistant, task: false };
      setHomeCustom(custom.current.chat);
      setLaunch(prompt ? { prompt, send: request.send } : {});
      setId(fresh.id);
    })();
    return () => {
      cancelled = true;
    };
    // Only a new server, new defaults, a request, the toggle or a sent chat starts another; the model follows below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active?.url, defaults, round, request.id, temporary]);

  // Until it has a message, a plain new chat uses the last chosen model. An
  // assistant's chat keeps the model copied from its profile.
  const empty = !conv?.messages.length;
  const assistantChat = !!conv?.assistant;
  useEffect(() => {
    if (id && selected && empty && !assistantChat) setModel(id, selected);
  }, [id, selected, empty, assistantChat]);

  // Not while another screen (Live) is over home: the move waits until it closes.
  useEffect(() => {
    if (!id || !focused) return;
    const check = () => {
      const now = getConversationState(id).conv;
      if (!now?.messages.length || now.temporary) return false;
      router.navigate({ pathname: "/c/[id]", params: { id } });
      setRound((r) => r + 1);
      return true;
    };
    // A message may already be there (sent from Live), so check now as well as on each change.
    let off = () => {};
    const timer = setTimeout(() => {
      if (!check()) off = subscribe(() => check() && off());
    }, 0);
    return () => {
      clearTimeout(timer);
      off();
    };
  }, [id, focused]);

  if (!id) return <View style={{ flex: 1, backgroundColor: c.background }} />;
  return (
    <ChatScreen
      key={id}
      id={id}
      initialDraft={launch.prompt}
      autoSend={!!launch.send}
      onTaskMode={taskMode}
    />
  );
}
