import { conversationText, exportName } from "@/lib/chatExport";
import { newConversation } from "@/lib/conversations";

it("writes a chat as text, turn by turn", () => {
  const conv = {
    ...newConversation("s", "m"),
    title: "Trip",
    messages: [
      {
        role: "user" as const,
        content: " Plan it ",
        at: 1,
        files: [{ name: "a.txt", text: "x", bytes: 1, truncated: false }],
      },
      { role: "assistant" as const, content: "Day 1: **walk**", reasoning: "thinking", model: "m", at: 2 },
      { role: "assistant" as const, content: "", error: "boom", at: 3 },
    ],
  };
  expect(conversationText(conv, (r) => `Model ${r}`)).toBe(
    "Trip\n\nYou:\nPlan it\n[Attached: a.txt]\n\nModel m:\nDay 1: **walk**",
  );
});

it("names the file from the title, or the date", () => {
  expect(exportName("Trip: Lisbon & Porto!")).toBe("Trip-Lisbon-Porto.txt");
  expect(exportName("???", Date.UTC(2026, 11, 6))).toBe("llmman-chat-2026-12-06.txt");
});
