/** @jest-environment node */

import AsyncStorage from "@react-native-async-storage/async-storage";

import { ApiClient } from "@/api/client";
import { conversationForAssistant } from "@/lib/assistants/chat";
import type { Assistant } from "@/lib/assistants/types";
import { __resetChatStore, openConversation, send } from "@/lib/chatStore";
import { loadConversation } from "@/lib/conversations";
import { fakeFetch, fixture, response } from "@/test/fakeFetch";

jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `c-${++n}` };
});

const URL = "http://10.0.0.5:17434";
const assistant: Assistant = {
  id: "assistant-1",
  name: "Editor",
  instructions: "Keep answers concise.",
  notes: "Prefers primary sources.",
  model: "m",
  createdAt: 1,
  updatedAt: 1,
};

beforeEach(async () => {
  __resetChatStore();
  await AsyncStorage.clear();
});

it("sends the copied assistant prompt and keeps the assistant on the saved chat", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const conv = conversationForAssistant(assistant, { url: URL });
  await openConversation(conv.id, conv);
  await send(new ApiClient({ url: URL }, fetch), conv.id, "Summarize this");

  expect(JSON.parse(calls[0]!.init.body!).messages).toEqual([
    {
      role: "system",
      content: "Keep answers concise.\n\nNotes:\nPrefers primary sources.",
    },
    { role: "user", content: "Summarize this" },
  ]);
  const saved = await loadConversation(conv.id);
  expect(saved).toMatchObject({
    assistant: "assistant-1",
    settings: { systemPrompt: "Keep answers concise.\n\nNotes:\nPrefers primary sources." },
  });
});
