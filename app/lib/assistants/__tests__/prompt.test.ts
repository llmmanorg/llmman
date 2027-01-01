import { conversationForAssistant } from "@/lib/assistants/chat";
import { assistantChatSettings, assistantPrompt } from "@/lib/assistants/prompt";
import type { Assistant } from "@/lib/assistants/types";

const base: Assistant = {
  id: "a1",
  name: "Editor",
  instructions: "Keep answers concise.",
  notes: "Prefers primary sources.",
  model: "assistant-model",
  createdAt: 1,
  updatedAt: 1,
};

it("copies instructions and notes into the system prompt, keeping a server default first", () => {
  expect(assistantPrompt(base, "Default rules.")).toBe(
    "Default rules.\n\nKeep answers concise.\n\nNotes:\nPrefers primary sources.",
  );
});

it("leaves out empty sections", () => {
  expect(assistantPrompt({ instructions: "Only instructions", notes: "" })).toBe("Only instructions");
  expect(assistantPrompt({ instructions: "", notes: "Only notes" })).toBe("Notes:\nOnly notes");
  expect(assistantPrompt({ instructions: " ", notes: " " })).toBe("");
  expect(assistantPrompt({ instructions: "", notes: "" }, "Default rules.")).toBe("Default rules.");
});

it("keeps server defaults such as temperature and max tokens alongside the copied prompt", () => {
  expect(
    assistantChatSettings(base, { systemPrompt: "Default rules.", temperature: 0.4, maxTokens: 64 }),
  ).toEqual({
    systemPrompt: "Default rules.\n\nKeep answers concise.\n\nNotes:\nPrefers primary sources.",
    temperature: 0.4,
    maxTokens: 64,
  });
  expect(assistantChatSettings({ instructions: "", notes: "" })).toBeUndefined();
});

it("builds a new chat with the assistant's model, copied prompt and id", () => {
  const conv = conversationForAssistant(
    base,
    {
      url: "http://127.0.0.1:17434",
      chatDefaults: { systemPrompt: "Default rules.", temperature: 0.2 },
    },
    "fallback-model",
  );
  expect(conv).toMatchObject({
    server: "http://127.0.0.1:17434",
    model: "assistant-model",
    assistant: "a1",
    settings: {
      systemPrompt: "Default rules.\n\nKeep answers concise.\n\nNotes:\nPrefers primary sources.",
      temperature: 0.2,
    },
  });

  // The prompt is copied when the chat starts: editing the profile later does not change it.
  base.instructions = "Changed later.";
  expect(conv.settings?.systemPrompt).not.toContain("Changed later");
});

it("falls back to the model in use when a profile has no model", () => {
  const conv = conversationForAssistant({ ...base, model: "" }, { url: "http://s:1" }, "fallback-model");
  expect(conv.model).toBe("fallback-model");
});
