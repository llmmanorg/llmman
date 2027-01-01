/** @jest-environment node */

import AsyncStorage from "@react-native-async-storage/async-storage";

import { ApiClient } from "@/api/client";
import { fakeFetch, fixture, llmman401, response } from "@/test/fakeFetch";
import {
  __resetChatStore,
  cutAt,
  dropConversation,
  dropConversations,
  editFrom,
  getConversationState as state,
  historyFor,
  openConversation,
  retry,
  retrySave,
  send,
  setEffort,
  setModel,
  setPinned,
  setSettings,
  stop,
} from "../chatStore";
import { storage } from "../chatStorage";
import {
  listConversations,
  loadConversation,
  newConversation,
  onConversationsChanged,
} from "../conversations";
import { getDraft, setDraft } from "../drafts";
import { adoptTemporary, endTemporary } from "../temporaryChat";

jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `c-${++n}` };
});

const URL = "http://10.0.0.5:17434";

beforeEach(async () => {
  __resetChatStore();
  await AsyncStorage.clear();
});

afterEach(() => jest.restoreAllMocks());

async function fresh(model = "m") {
  const conv = newConversation(URL, model);
  await openConversation(conv.id, conv);
  return conv.id;
}

it("forgets drafts when deleting chats or ending a temporary chat", async () => {
  const a = await fresh();
  const b = await fresh();
  const temp = newConversation(URL, "m", undefined, { temporary: true });
  await openConversation(temp.id, temp);
  adoptTemporary(temp.id);
  for (const id of [a, b, temp.id]) setDraft(id, { text: "unsent", images: [], files: [] });
  dropConversation(a);
  expect(getDraft(a)).toBeUndefined();
  endTemporary();
  expect(getDraft(temp.id)).toBeUndefined();
  expect(getDraft(b)?.text).toBe("unsent");
  dropConversations([b]);
  expect(getDraft(b)).toBeUndefined();
});

it("sends, streams the reply, titles and saves the conversation", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "Say hello");
  const { conv, phase } = state(id);
  expect(phase).toBe("idle");
  expect(conv!.title).toBe("Say hello");
  expect(conv!.messages).toEqual([
    expect.objectContaining({ role: "user", content: "Say hello" }),
    expect.objectContaining({ role: "assistant", content: "Hello!", finishReason: "stop", model: "m" }),
  ]);
  expect(JSON.parse(calls[0]!.init.body!).messages).toEqual([{ role: "user", content: "Say hello" }]);
  expect(await loadConversation(id)).toEqual(conv);
});

it("keeps the reply and warns only this chat until a later save succeeds", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const other = await fresh();
  jest
    .spyOn(storage, "setChat")
    .mockRejectedValueOnce(new Error("Storage blocked"))
    .mockRejectedValueOnce(new Error("Disk full"));
  await send(new ApiClient({ url: URL }, fetch), id, "hello");
  expect(state(id).conv!.messages[1]).toMatchObject({ content: "Hello!", finishReason: "stop" });
  expect(state(id).saveError).toBe("Disk full");
  expect(state(other).saveError).toBeUndefined();

  await setPinned(id, true);
  expect(state(id).saveError).toBeUndefined();
  expect(await loadConversation(id)).toEqual(state(id).conv);
});

it("retries saving the reply without sending a message or touching the draft", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const write = jest.spyOn(storage, "setChat").mockRejectedValue(new Error("Disk full"));
  await send(new ApiClient({ url: URL }, fetch), id, "hello");
  const chat = state(id).conv;
  setDraft(id, { text: "next question" });
  expect(state(id).saveError).toBe("Disk full");

  write.mockRejectedValueOnce(new Error("Still full"));
  await retrySave(id);
  expect(state(id).saveError).toBe("Still full");
  expect(await loadConversation(id)).toBeNull();

  write.mockRestore();
  await retrySave(id);
  expect(state(id).saveError).toBeUndefined();
  expect(await loadConversation(id)).toEqual(chat);
  expect(state(id).conv!.messages.map((m) => m.content)).toEqual(["hello", "Hello!"]);
  expect(getDraft(id)?.text).toBe("next question");
  expect(calls).toHaveLength(1);
});

it("retries just the list if the chat is already saved", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const index = jest.spyOn(storage, "setIndex").mockRejectedValue(new Error("Index busy"));
  await send(new ApiClient({ url: URL }, fetch), id, "hello");
  expect(await listConversations(URL)).toEqual([]);
  index.mockRestore();
  jest.spyOn(storage, "setChat").mockRejectedValue(new Error("No space to rewrite the chat"));
  jest.spyOn(storage, "getChat").mockRejectedValueOnce(new Error("Read busy"));

  await retrySave(id);
  expect(state(id).indexError).toBe("Read busy");
  expect(state(id).saveError).toBeUndefined();
  expect(await listConversations(URL)).toEqual([]);

  await retrySave(id);
  expect(state(id).indexError).toBeUndefined();
  expect(state(id).saveError).toBeUndefined();
  expect(await listConversations(URL)).toMatchObject([{ id, preview: "Hello!" }]);
});

it("retries removing a deleted chat's stale summary without touching other chats", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const client = new ApiClient({ url: URL }, fetch);
  const other = await fresh();
  const id = await fresh();
  await send(client, other, "keep");
  await send(client, id, "remove");
  const index = jest.spyOn(storage, "setIndex").mockRejectedValue(new Error("Index busy"));
  await expect(setPinned(id, true)).rejects.toThrow("Index busy");
  await storage.removeChats([id]);

  const changed = jest.fn();
  const unsubscribe = onConversationsChanged(changed);
  await retrySave(id);
  expect(state(id).indexError).toBe("Index busy");
  expect(changed).not.toHaveBeenCalled();
  index.mockRestore();
  await retrySave(id);
  unsubscribe();

  expect(state(id).indexError).toBeUndefined();
  expect(await loadConversation(id)).toBeNull();
  expect(await listConversations(URL)).toMatchObject([{ id: other }]);
  expect(changed).toHaveBeenCalledTimes(1);
});

it("distinguishes a failed list update from a lost reply and clears it on recovery", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const index = jest.spyOn(storage, "setIndex").mockRejectedValue(new Error("Index busy"));
  await send(new ApiClient({ url: URL }, fetch), id, "hello");
  expect(await loadConversation(id)).toEqual(state(id).conv);
  expect(state(id).saveError).toBeUndefined();
  expect(state(id).indexError).toBe("Index busy");
  index.mockRestore();
  await setPinned(id, true);
  expect(state(id).indexError).toBeUndefined();
});

async function startSavingReply(id: string) {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const started = Promise.withResolvers<void>();
  const pending = Promise.withResolvers<void>();
  const write = jest
    .spyOn(storage, "setChat")
    .mockResolvedValueOnce(undefined)
    .mockImplementationOnce(() => {
      started.resolve();
      return pending.promise;
    });
  const sending = send(new ApiClient({ url: URL }, fetch), id, "hello");
  await started.promise;
  return { sending, write, pending };
}

it("ignores repeated taps until the save finishes", async () => {
  const id = await fresh();
  const { sending, write, pending } = await startSavingReply(id);
  pending.reject(new Error("Disk full"));
  await sending;

  const again = Promise.withResolvers<void>();
  write.mockImplementationOnce(() => again.promise);
  const saving = retrySave(id);
  await retrySave(id);
  expect(state(id).saving).toBe(true);
  expect(state(id).saveError).toBe("Disk full");
  again.reject(new Error("Blocked"));
  await saving;
  expect(state(id).saving).toBeFalsy();
  expect(state(id).saveError).toBe("Blocked");
});

it.each([true, false])("handles a pin while the reply is saving (pin succeeds: %s)", async (succeeds) => {
  const id = await fresh();
  const { sending, write, pending } = await startSavingReply(id);
  if (succeeds) await setPinned(id, true);
  else {
    write.mockRejectedValueOnce(new Error("Disk full"));
    await expect(setPinned(id, true)).rejects.toThrow("Disk full");
  }
  pending.reject(new Error("Disk full"));
  await sending;
  expect(state(id).saveError).toBe(succeeds ? undefined : "Disk full");
});

it.each([true, false])(
  "handles a new turn while the reply is saving (next save succeeds: %s)",
  async (succeeds) => {
    const id = await fresh();
    const { sending, write, pending } = await startSavingReply(id);
    if (!succeeds) write.mockRejectedValueOnce(new Error("Disk full"));

    const started = Promise.withResolvers<void>();
    const reply = Promise.withResolvers<void>();
    const { fetch } = fakeFetch(async () => {
      started.resolve();
      await reply.promise;
      return response(fixture("chat-smollm.sse"));
    });
    const next = send(new ApiClient({ url: URL }, fetch), id, "again");
    await started.promise;
    pending.reject(new Error("Disk full"));
    await sending;
    const warning = state(id).saveError;
    // A retry during the new turn must not save an unfinished reply.
    await retrySave(id);
    expect(state(id).saveError).toBe(warning);
    reply.resolve();
    await next;

    expect(warning).toBe(succeeds ? undefined : "Disk full");
    expect(state(id).saveError).toBeUndefined();
  },
);

it("keeps Retry disabled until an older write settles without clearing the newer error", async () => {
  const id = await fresh();
  const { sending, write, pending } = await startSavingReply(id);
  write.mockRejectedValueOnce(new Error("Pin failed"));
  await expect(setPinned(id, true)).rejects.toThrow("Pin failed");
  expect(state(id).saving).toBe(true);
  await retrySave(id);
  expect(await loadConversation(id)).toBeNull();

  pending.resolve();
  await sending;
  expect(state(id).saving).toBe(false);
  expect(state(id).saveError).toBe("Pin failed");
  await retrySave(id);
  expect((await loadConversation(id))?.pinned).toBe(true);
  expect(state(id).saveError).toBeUndefined();
});

it("retries a failed removal after editing away the last message", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "only");
  jest.spyOn(storage, "removeChats").mockRejectedValueOnce(new Error("Storage busy"));
  await editFrom(id, 0);
  expect(state(id).saveError).toBe("Storage busy");
  expect(await loadConversation(id)).not.toBeNull();

  await retrySave(id);
  expect(await loadConversation(id)).toBeNull();
  expect(await listConversations(URL)).toEqual([]);
  expect(state(id).saveError).toBeUndefined();
  expect(calls).toHaveLength(1);
});

it("ignores a late failure after editing away the last message", async () => {
  const id = await fresh();
  const { sending, pending } = await startSavingReply(id);
  await editFrom(id, 0);
  pending.reject(new Error("Old write"));
  await sending;
  expect(state(id).saveError).toBeUndefined();
});

it.each(["settings", "edit"])(
  "warns when a change cannot be saved (%s) until a later save",
  async (change) => {
    const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
    const client = new ApiClient({ url: URL }, fetch);
    const id = await fresh();
    await send(client, id, "first");
    if (change === "edit") await send(client, id, "second");
    jest.spyOn(storage, "setChat").mockRejectedValueOnce(new Error("Disk full"));

    if (change === "edit") await editFrom(id, 2);
    else {
      setSettings(id, { maxTokens: 8 });
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
    expect(state(id).saveError).toContain("Disk full");
    await setPinned(id, true);
    expect(state(id).saveError).toBeUndefined();
    expect(await loadConversation(id)).toEqual(state(id).conv);
  },
);

it("uses a fallback when storage rejects without a reason", async () => {
  const id = await fresh();
  const { sending, pending } = await startSavingReply(id);
  pending.reject(null);
  await sending;
  expect(state(id).saveError).toBe("Storage unavailable.");
});

it("does not warn when the first save fails but the reply is saved", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  jest.spyOn(storage, "setChat").mockRejectedValueOnce(new Error("Busy"));
  await send(new ApiClient({ url: URL }, fetch), id, "hello");
  expect(state(id).saveError).toBeUndefined();
  expect(await loadConversation(id)).toEqual(state(id).conv);
});

it("never tries to save a temporary chat or shows a save warning for it", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const conv = newConversation(URL, "m", undefined, { temporary: true });
  await openConversation(conv.id, conv);
  const write = jest.spyOn(storage, "setChat").mockRejectedValue(new Error("Storage blocked"));
  await send(new ApiClient({ url: URL }, fetch), conv.id, "hello");
  expect(write).not.toHaveBeenCalled();
  expect(state(conv.id).saveError).toBeUndefined();
});

it("sends the chat's thinking level, and forgets it with another model", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh("llmman.provider/anthropic/claude-sonnet-5-5");
  setEffort(id, "xhigh");
  await send(new ApiClient({ url: URL }, fetch), id, "hi");
  expect(JSON.parse(calls[0]!.init.body!).reasoning_effort).toBe("xhigh");
  expect((await loadConversation(id))!.effort).toBe("xhigh");

  setModel(id, "m");
  expect(state(id).conv!.effort).toBeUndefined();
  await send(new ApiClient({ url: URL }, fetch), id, "again");
  expect(JSON.parse(calls[1]!.init.body!).reasoning_effort).toBeUndefined();
});

it("sends the chat's system prompt, temperature and max tokens", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const conv = newConversation(URL, "m", { systemPrompt: "Be brief.", temperature: 0.2, maxTokens: 32 });
  await openConversation(conv.id, conv);
  await send(new ApiClient({ url: URL }, fetch), conv.id, "hi");
  expect(JSON.parse(calls[0]!.init.body!)).toEqual({
    model: "m",
    stream: true,
    temperature: 0.2,
    max_tokens: 32,
    messages: [
      { role: "system", content: "Be brief." },
      { role: "user", content: "hi" },
    ],
  });
});

it("changes a chat's settings for its next message and saves them", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const client = new ApiClient({ url: URL }, fetch);
  const conv = newConversation(URL, "m", { temperature: 1 });
  await openConversation(conv.id, conv);
  await send(client, conv.id, "a");
  setSettings(conv.id, { maxTokens: 8 });
  await send(client, conv.id, "b");
  const second = JSON.parse(calls[1]!.init.body!);
  expect(second.max_tokens).toBe(8);
  expect(second).not.toHaveProperty("temperature");
  await new Promise((r) => setTimeout(r, 0));
  expect((await loadConversation(conv.id))!.settings).toEqual({ maxTokens: 8 });
  setSettings(conv.id, {});
  expect(state(conv.id).conv).not.toHaveProperty("settings");
});

it("keeps reasoning apart from the answer", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-qwen-reasoning.sse"), { chunk: 64 }));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "2+3?");
  const reply = state(id).conv!.messages[1]!;
  expect(reply.reasoning!.startsWith("Thinking Process:")).toBe(true);
  expect(reply.finishReason).toBe("length");
});

it("records a failure on the reply and keeps the prompt", async () => {
  const { fetch } = fakeFetch(() => response('{"error":"model not found"}', { status: 404 }));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "hi");
  expect(state(id).conv!.messages[1]).toMatchObject({ role: "assistant", error: "model not found" });
});

it("words a rejected key and a dead connection the way the Models tab does", async () => {
  const { fetch } = fakeFetch(() => llmman401());
  const id = await fresh();
  await send(new ApiClient({ url: URL, key: "old" }, fetch), id, "hi", {
    server: { name: "studio", url: URL },
  });
  expect(state(id).conv!.messages[1]).toMatchObject({
    error: "studio rejected this device's API key. Check it against LLMMAN_API_KEYS on the computer.",
    errorDetail: expect.stringMatching(/requires an API key/),
    keyRejected: true,
  });

  const down = async () => {
    throw new TypeError("UnexpectedException (at ExpoModulesCore/Promise.swift:56)");
  };
  const id2 = await fresh();
  await send(new ApiClient({ url: URL }, down), id2, "hi");
  const msg = state(id2).conv!.messages[1]!;
  expect(msg.error).toBe(
    "10.0.0.5:17434 isn't answering. Is llmman serve running there, and is this device on the same network?",
  );
  expect(msg.errorDetail).toMatch(/Promise\.swift/);
  expect(msg).not.toHaveProperty("keyRejected");
});

it("drops an empty reply when stopped before any token", async () => {
  const fetch = (_u: string, init?: { signal?: AbortSignal }) =>
    new Promise<never>((_, reject) =>
      init?.signal?.addEventListener("abort", () => {
        const e = new Error("aborted");
        e.name = "AbortError";
        reject(e);
      }),
    );
  const id = await fresh();
  const p = send(new ApiClient({ url: URL }, fetch), id, "hi");
  await new Promise((r) => setTimeout(r, 10));
  expect(state(id).phase).toBe("thinking");
  stop(id);
  await p;
  expect(state(id).conv!.messages).toEqual([expect.objectContaining({ role: "user" })]);
  expect(state(id).phase).toBe("idle");
});

it("keeps a partial reply marked stopped", async () => {
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      c.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"part"}}]}\n\n'));
    },
  });
  const id = await fresh();
  const client = new ApiClient({ url: URL }, async () => ({ ...response(""), body }));
  const p = send(client, id, "hi");
  await new Promise((r) => setTimeout(r, 100));
  stop(id);
  await p;
  expect(state(id).conv!.messages[1]).toMatchObject({ content: "part", stopped: true });
});

it("says so when the model returns nothing", async () => {
  const { fetch } = fakeFetch(() => response("data: [DONE]\n\n"));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "hi");
  expect(state(id).conv!.messages[1]).toMatchObject({ error: "The model returned nothing." });
});

it("retries by replacing the last reply, and sends only answered turns as history", async () => {
  let n = 0;
  const { fetch, calls } = fakeFetch(() =>
    n++ === 0 ? response('{"error":"busy"}', { status: 503 }) : response(fixture("chat-smollm.sse")),
  );
  const client = new ApiClient({ url: URL }, fetch);
  const id = await fresh();
  await send(client, id, "hi");
  await retry(client, id);
  expect(state(id).conv!.messages).toHaveLength(2);
  expect(state(id).conv!.messages[1]).toMatchObject({ content: "Hello!" });
  expect(JSON.parse(calls[1]!.init.body!).messages).toEqual([{ role: "user", content: "hi" }]);
});

it("retries an earlier reply by cutting the conversation after it", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const client = new ApiClient({ url: URL }, fetch);
  const id = await fresh();
  await send(client, id, "first");
  await send(client, id, "second");
  expect(state(id).conv!.messages).toHaveLength(4);
  await retry(client, id, {}, 1);
  const messages = state(id).conv!.messages;
  expect(messages.map((m) => [m.role, m.content])).toEqual([
    ["user", "first"],
    ["assistant", "Hello!"],
  ]);
  // Only what came before the retried reply is sent.
  expect(JSON.parse(calls[2]!.init.body!).messages).toEqual([{ role: "user", content: "first" }]);
  expect((await loadConversation(id))!.messages).toHaveLength(2);
});

it("times a reply", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "hi");
  expect(state(id).conv!.messages[1]!.durationMs).toEqual(expect.any(Number));
});

it("edits a user message: the conversation is cut there and its text comes back", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const client = new ApiClient({ url: URL }, fetch);
  const id = await fresh();
  await send(client, id, "first");
  await send(client, id, "second");
  expect(await editFrom(id, 2)).toEqual({ text: "second", images: [] });
  expect(state(id).conv!.messages.map((m) => m.content)).toEqual(["first", "Hello!"]);
  expect((await loadConversation(id))!.messages).toHaveLength(2);
  // Not a reply, and not past the end.
  expect(await editFrom(id, 1)).toBeNull();
  expect(await editFrom(id, 9)).toBeNull();
});

it("leaves the chat's own draft alone: the edited text is the screen's to show", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const images = ["data:image/png;base64,YQ=="];
  const files = [{ name: "note.txt", text: "abc", bytes: 3, truncated: false }];
  await send(new ApiClient({ url: URL }, fetch), id, "edit me", {}, images, { files });
  setDraft(id, { text: "typed" });
  expect(await editFrom(id, 0)).toEqual({ text: "edit me", images, files });
  expect(getDraft(id)).toEqual({ text: "typed", images: [], files: [] });
});

it("refuses a second edit or a send while an edit is being saved", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  const client = new ApiClient({ url: URL }, fetch);
  await send(client, id, "first");
  await send(client, id, "second");
  const saving = editFrom(id, 2);
  expect(await editFrom(id, 2)).toBeNull();
  await send(client, id, "third");
  await saving;
  expect(state(id).conv!.messages.map((m) => m.content)).toEqual(["first", "Hello!"]);
});

it("editing the first message leaves an empty chat, removed from storage", async () => {
  const { fetch } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const id = await fresh();
  await send(new ApiClient({ url: URL }, fetch), id, "only");
  expect(await editFrom(id, 0)).toEqual({ text: "only", images: [] });
  expect(state(id).conv!.messages).toEqual([]);
  expect(await loadConversation(id)).toBeNull();
});

it("cutAt keeps what is before the index", () => {
  const m = [0, 1, 2].map((i) => ({ role: "user" as const, content: String(i), at: i }));
  expect(cutAt(m, 1)).toEqual({ kept: [m[0]], dropped: [m[1], m[2]] });
  expect(cutAt(m, 0).kept).toEqual([]);
});

it("ignores a second send while one is running", async () => {
  const { fetch, calls } = fakeFetch(() => response(fixture("chat-smollm.sse")));
  const client = new ApiClient({ url: URL }, fetch);
  const id = await fresh();
  await Promise.all([send(client, id, "a"), send(client, id, "b")]);
  expect(calls).toHaveLength(1);
});

it("historyFor skips failed and empty replies", () => {
  expect(
    historyFor([
      { role: "user", content: "a", at: 1 },
      { role: "assistant", content: "", error: "x", at: 2 },
      { role: "user", content: "b", at: 3 },
      { role: "assistant", content: "ok", at: 4 },
    ]),
  ).toEqual([
    { role: "user", content: "a" },
    { role: "user", content: "b" },
    { role: "assistant", content: "ok" },
  ]);
});
