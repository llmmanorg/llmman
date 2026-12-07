import AsyncStorage from "@react-native-async-storage/async-storage";

import { matchConversation, searchConversations, snippetAround } from "@/lib/chatSearch";
import { groupChats } from "@/lib/chatGroups";
import {
  newConversation,
  saveConversation,
  listConversations,
  loadConversation,
  type Conversation,
} from "@/lib/conversations";
import { __resetChatStore, openConversation, setPinned, getConversationState } from "@/lib/chatStore";

jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `c-${++n}` };
});

const msg = (role: "user" | "assistant", content: string) => ({ role, content, at: 1 });

function chat(
  server: string,
  title: string,
  texts: string[],
  extra: Partial<Conversation> = {},
): Conversation {
  return {
    ...newConversation(server, "m"),
    title,
    messages: texts.map((t, i) => msg(i % 2 ? "assistant" : "user", t)),
    ...extra,
  };
}

beforeEach(async () => {
  await AsyncStorage.clear();
  __resetChatStore();
});

describe("matchConversation", () => {
  it("matches the title, ignoring case", () => {
    expect(matchConversation(chat("s", "Trip to Lisbon", []), "lisbon")).toEqual({});
  });
  it("matches message text of either side, with a snippet", () => {
    const m = matchConversation(
      chat("s", "t", ["hello", "The answer is FORTY-TWO, of course."]),
      "forty-two",
    )!;
    expect(m.snippet).toContain("FORTY-TWO");
  });
  it("matches a file's name or text", () => {
    const c = chat("s", "t", ["see"]);
    c.messages[0]!.files = [{ name: "notes.md", text: "alpha", bytes: 5, truncated: false }];
    expect(matchConversation(c, "notes.md")).toEqual({ snippet: "notes.md" });
    expect(matchConversation(c, "ALPHA")).not.toBeNull();
  });
  it("does not match what is not there, or an empty query", () => {
    expect(matchConversation(chat("s", "t", ["abc"]), "zzz")).toBeNull();
    expect(matchConversation(chat("s", "t", ["abc"]), "  ")).toBeNull();
  });
});

it("snippets show the match with ellipses where cut", () => {
  const text = `${"a ".repeat(40)}needle${" b".repeat(40)}`;
  const s = snippetAround(text, "needle");
  expect(s.startsWith("…")).toBe(true);
  expect(s.endsWith("…")).toBe(true);
  expect(s).toContain("needle");
});

describe("searchConversations", () => {
  it("finds chats by title and text on one server only", async () => {
    await saveConversation(chat("http://a", "Pasta night", ["how to boil", "salt the water"]));
    await saveConversation(chat("http://a", "Taxes", ["deadline", "April"]));
    await saveConversation(chat("http://b", "Pasta elsewhere", ["x"]));
    const byTitle = await searchConversations("http://a", "pasta");
    expect(byTitle.map((h) => h.chat.title)).toEqual(["Pasta night"]);
    const byText = await searchConversations("http://a", "SALT");
    expect(byText.map((h) => h.chat.title)).toEqual(["Pasta night"]);
    expect(byText[0]!.snippet).toContain("salt");
    expect(await searchConversations("http://a", "")).toEqual([]);
    expect(await searchConversations("http://b", "pasta")).toHaveLength(1);
  });

  it("stops when cancelled", async () => {
    await saveConversation(chat("http://a", "x", ["x"]));
    expect(await searchConversations("http://a", "x", { cancelled: true })).toEqual([]);
  });
});

describe("pinning", () => {
  it("pins and unpins a stored chat, keeping its time", async () => {
    const c = chat("http://a", "Old", ["a", "b"], { updatedAt: 5 });
    await saveConversation(c);
    await setPinned(c.id, true);
    expect((await listConversations("http://a"))[0]).toMatchObject({ id: c.id, pinned: true, updatedAt: 5 });
    expect((await loadConversation(c.id))!.pinned).toBe(true);
    expect(getConversationState(c.id).conv!.pinned).toBe(true);
    await setPinned(c.id, false);
    expect((await loadConversation(c.id))!.pinned).toBeUndefined();
    expect((await listConversations("http://a"))[0]!.pinned).toBeUndefined();
  });

  it("lists pinned chats first, in their own group", () => {
    const now = new Date(2026, 9, 7, 15).getTime();
    const items = [
      { id: 1, updatedAt: now },
      { id: 2, updatedAt: now - 40 * 86400_000, pinned: true },
      { id: 3, updatedAt: now - 86400_000 },
    ];
    const groups = groupChats(items, now);
    expect(groups.map((g) => [g.title, g.data.map((i) => i.id)])).toEqual([
      ["Pinned", [2]],
      ["Today", [1]],
      ["Yesterday", [3]],
    ]);
  });
});

describe("temporary chats", () => {
  it("are never written to storage", async () => {
    const c = chat("http://a", "Secret", ["a", "b"], { temporary: true });
    await saveConversation(c);
    expect(await listConversations("http://a")).toEqual([]);
    expect(await loadConversation(c.id)).toBeNull();
    // But the store holds it for the screen.
    expect((await openConversation(c.id, c))!.temporary).toBe(true);
  });
});
