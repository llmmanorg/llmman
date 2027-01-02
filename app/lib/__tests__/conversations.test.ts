import AsyncStorage from "@react-native-async-storage/async-storage";

import {
  allConversations,
  deleteAllConversations,
  deleteConversation,
  deleteServerConversations,
  exportJson,
  importJson,
  listConversations,
  loadConversation,
  newConversation,
  saveConversation,
  titleFrom,
  type Conversation,
} from "../conversations";

jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `c-${++n}` };
});

beforeEach(() => AsyncStorage.clear());

describe("titleFrom", () => {
  it.each([
    ["Hello there", "Hello there"],
    ["  first line\nsecond", "first line"],
    ["Write **bold** and `code`", "Write bold and code"],
    ["# Heading", "Heading"],
    ["- item one", "item one"],
    ["word ".repeat(20), "word word word word word word word word word…"],
  ])("%j → %j", (input, title) => {
    expect(titleFrom(input)).toBe(title);
  });
});

it("keeps conversations per server, newest first, and does not save empty ones", async () => {
  const a = newConversation("http://a:1", "m");
  await saveConversation(a);
  expect(await listConversations("http://a:1")).toEqual([]);

  a.messages.push({ role: "user", content: "hi", at: 1 });
  a.updatedAt = 10;
  await saveConversation(a);
  const b = { ...newConversation("http://a:1", "m"), updatedAt: 20 };
  b.messages.push({ role: "user", content: "second", at: 2 });
  await saveConversation(b);
  const other = newConversation("http://b:2", "m");
  other.messages.push({ role: "user", content: "x", at: 3 });
  await saveConversation(other);

  const list = await listConversations("http://a:1");
  expect(list.map((s) => s.id)).toEqual([b.id, a.id]);
  expect(list[0]).toMatchObject({ preview: "second" });
  expect(list[0]).not.toHaveProperty("messages");
  expect(await loadConversation(a.id)).toEqual(a);
});

it("saves concurrently without losing an index entry", async () => {
  const convs = Array.from({ length: 5 }, (_, i) => {
    const c = newConversation("http://a:1", "m");
    c.messages.push({ role: "user", content: String(i), at: i });
    return c;
  });
  await Promise.all(convs.map(saveConversation));
  expect(await listConversations("http://a:1")).toHaveLength(5);
});

it("deletes a conversation and its messages", async () => {
  const a = newConversation("http://a:1", "m");
  a.messages.push({ role: "user", content: "hi", at: 1 });
  await saveConversation(a);
  await deleteConversation(a.id);
  expect(await listConversations("http://a:1")).toEqual([]);
  expect(await loadConversation(a.id)).toBeNull();
});

it("starts a chat from the server's defaults, as a copy", () => {
  const defaults = { systemPrompt: "x", maxTokens: 5 };
  const c = newConversation("http://a:1", "m", defaults);
  expect(c.settings).toEqual(defaults);
  expect(c.settings).not.toBe(defaults);
  expect(newConversation("http://a:1", "m", {})).not.toHaveProperty("settings");
});

it("deletes only the removed server's conversations", async () => {
  const mk = async (server: string) => {
    const c = newConversation(server, "m");
    c.messages.push({ role: "user", content: "hi", at: 1 });
    await saveConversation(c);
    return c;
  };
  const a1 = await mk("http://a:1");
  const a2 = await mk("http://a:1");
  const b = await mk("http://b:2");
  expect((await deleteServerConversations("http://a:1")).sort()).toEqual([a1.id, a2.id].sort());
  expect(await listConversations("http://a:1")).toEqual([]);
  expect(await loadConversation(a1.id)).toBeNull();
  expect((await listConversations("http://b:2")).map((s) => s.id)).toEqual([b.id]);
});

describe("export and delete all", () => {
  it("exports every server's chats newest first, leaving media out, then deletes them all", async () => {
    const {
      allConversations,
      deleteAllConversations,
      exportJson,
      listConversations,
      newConversation,
      saveConversation,
    } = jest.requireActual<typeof import("../conversations")>("../conversations");
    const a = {
      ...newConversation("http://a", "m"),
      updatedAt: 1,
      messages: [{ role: "user" as const, content: "hi", at: 1 }],
    };
    const b = {
      ...newConversation("http://b", "m"),
      updatedAt: 2,
      messages: [{ role: "user" as const, content: "look", at: 2, images: ["data:image/jpeg;base64,AAA"] }],
    };
    await saveConversation(a);
    await saveConversation(b);
    const all = await allConversations();
    expect(all.map((c) => c.server)).toEqual(["http://b", "http://a"]);
    const json = exportJson(all);
    expect(json).not.toContain("base64");
    expect(JSON.parse(json)[0].messages[0].images).toEqual({ omitted: true });

    await deleteAllConversations();
    expect(await allConversations()).toEqual([]);
    expect(await listConversations("http://a")).toEqual([]);
  });
});

it("fails a save when the index can't be read, leaving the index as it was", async () => {
  const a = newConversation("http://a:1", "m");
  a.messages.push({ role: "user", content: "a", at: 1 });
  await saveConversation(a);
  const stored = await AsyncStorage.getItem("llmman.chats");

  const b = newConversation("http://a:1", "m");
  b.messages.push({ role: "user", content: "b", at: 2 });
  jest.mocked(AsyncStorage.getItem).mockRejectedValueOnce(new Error("busy"));
  await expect(saveConversation(b)).rejects.toThrow("busy");

  expect(await AsyncStorage.getItem("llmman.chats")).toBe(stored);
  expect((await listConversations("http://a:1")).map((s) => s.id)).toEqual([a.id]);
});

describe("importJson", () => {
  const SERVER = "http://a:1";
  const hi = { role: "user" as const, content: "hi", at: 1 };
  const plain = { createdAt: 1, updatedAt: 2, messages: [hi] };
  const chat = (id: string, extra: object = {}): Conversation =>
    Object.assign(newConversation(SERVER, "m"), { id, title: id, ...plain, ...extra });
  const ids = async () => (await allConversations()).map((c) => c.id).sort();

  it("brings back every exported chat as it was, without omitted images and media", async () => {
    const file = { name: "a.md", text: "# A", bytes: 3, truncated: false };
    const reply = {
      role: "assistant",
      content: "half",
      at: 2,
      reasoning: "hm",
      thoughtMs: 0,
      model: "m2",
      tokensPerSecond: 42,
    };
    const request = { kind: "image", steps: 4 };
    const cat = { role: "assistant", content: "", at: 4, prompt: "a cat", request };
    const full = {
      effort: "high",
      pinned: true,
      settings: { systemPrompt: "Be brief", temperature: 0, maxTokens: 64 },
      media: { kind: "video", seconds: 2 },
    };
    const messages = [
      { ...hi, voice: true, files: [file] },
      { ...reply, durationMs: 1200, finishReason: "length", stopped: true },
      { ...hi, generate: true },
      cat,
      { ...hi, content: "[image]" },
    ];
    const images = ["data:image/png;base64,AAA"];
    const media = { kind: "image", mime: "image/png", bytes: 3, path: "media/full/1.png" };
    const pictures = [
      { ...cat, media },
      { ...hi, content: "", images },
    ];
    const stored = [{ ...messages[0], images }, ...messages.slice(1, 3), ...pictures];
    await saveConversation(chat("full", { ...full, messages: stored }));
    await saveConversation(chat("old", { server: "http://old:1" }));
    const json = exportJson(await allConversations());
    expect(json.match(/"omitted": true/g)).toHaveLength(3);

    await deleteAllConversations();
    expect(await importJson(json, SERVER)).toEqual({ added: 2, skipped: 0 });
    expect(await loadConversation("full")).toEqual(chat("full", { ...full, messages }));
    expect(await listConversations(SERVER)).toHaveLength(2);
  });

  it("skips chats that are already here, leaving them as they are", async () => {
    const json = exportJson([chat("one"), chat("two"), chat("two")]);
    await saveConversation(chat("one", { title: "Renamed" }));
    expect(await importJson(json, SERVER)).toEqual({ added: 1, skipped: 2 });
    expect(await importJson(json, SERVER)).toEqual({ added: 0, skipped: 3 });
    expect((await loadConversation("one"))?.title).toBe("Renamed");
    expect(await listConversations(SERVER)).toHaveLength(2);
  });

  it.each([
    ["nothing", null],
    ["no id", chat("x", { id: 7 })],
    ["an id that is a path", chat("../x")],
    ["no usable message", chat("x", { messages: [null, { role: "system", content: "hi" }] })],
  ])("skips a broken record between two good ones: %s", async (_why, broken) => {
    const json = JSON.stringify([chat("one"), broken, chat("two")]);
    expect(await importJson(json, SERVER)).toEqual({ added: 2, skipped: 1 });
    expect(await ids()).toEqual(["one", "two"]);
  });

  it("leaves out fields of the wrong type", async () => {
    const messages = [{ ...hi, files: [{ name: "a" }, 3], voice: 1, model: {}, request: {} }];
    const media = { kind: "image", width: -5, steps: 1e9 };
    const odd = chat("odd", { effort: {}, pinned: "yes", settings: { temperature: 9 }, media, messages });
    await importJson(JSON.stringify([odd]), SERVER);
    expect(await loadConversation("odd")).toEqual(chat("odd", { media: { kind: "image" } }));
  });

  it.each(["not json", "{}", '["a", 1]'])("refuses %s and changes nothing", async (text) => {
    await saveConversation(chat("here"));
    await expect(importJson(text, SERVER)).rejects.toThrow("not an export");
    expect(await ids()).toEqual(["here"]);
  });

  it("adds nothing when the storage fails halfway", async () => {
    const write = jest.mocked(AsyncStorage.setItem).getMockImplementation()!;
    jest.mocked(AsyncStorage.setItem).mockImplementationOnce(write).mockRejectedValueOnce(new Error("full"));
    await expect(importJson(exportJson([chat("one"), chat("two")]), SERVER)).rejects.toThrow("full");
    expect(await AsyncStorage.getAllKeys()).toEqual([]);
  });
});
