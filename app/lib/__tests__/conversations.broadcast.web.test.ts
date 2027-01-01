/** @jest-environment node */

import "fake-indexeddb/auto";

jest.mock("@/lib/chatStorage", () => require("@/lib/chatStorage.web"));
jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `b-${++n}` };
});

class FakeBroadcastChannel {
  static instances: FakeBroadcastChannel[] = [];
  onmessage: ((event: { data: unknown }) => void) | null = null;
  private handlers: ((event: { data: unknown }) => void)[] = [];
  posted: unknown[] = [];
  constructor(public name: string) {
    FakeBroadcastChannel.instances.push(this);
  }
  postMessage(data: unknown) {
    this.posted.push(data);
  }
  addEventListener(type: string, fn: (event: { data: unknown }) => void) {
    if (type === "message") this.handlers.push(fn);
  }
  receive() {
    this.onmessage?.({ data: null });
    for (const fn of this.handlers) fn({ data: null });
  }
  close() {}
}

const original = Object.getOwnPropertyDescriptor(globalThis, "BroadcastChannel");
function setChannel(value: unknown) {
  Object.defineProperty(globalThis, "BroadcastChannel", {
    configurable: true,
    writable: true,
    value,
  });
}

setChannel(FakeBroadcastChannel);
// Load the module only after installing the fake channel.
const conversations: typeof import("../conversations") = require("../conversations");

const SERVER = "http://127.0.0.1:17434";
type Api = typeof conversations;

function chat(api: Api) {
  const c = api.newConversation(SERVER, "m");
  c.messages.push({ role: "user", content: "private chat content", at: 1 });
  return c;
}
function posted() {
  return FakeBroadcastChannel.instances.flatMap((c) => c.posted);
}
function postedCount() {
  return posted().length;
}

afterAll(() => {
  if (original) Object.defineProperty(globalThis, "BroadcastChannel", original);
  else Reflect.deleteProperty(globalThis, "BroadcastChannel");
});

describe("conversation changes across browser tabs (#1107)", () => {
  it("broadcasts saves and deletes without sending chat content", async () => {
    const c = chat(conversations);
    const local = jest.fn();
    const off = conversations.onConversationsChanged(local);
    const before = postedCount();

    await conversations.saveConversation(c);
    expect(postedCount()).toBe(before + 1);
    expect(local).toHaveBeenCalledTimes(1);

    await conversations.deleteConversation(c.id);
    expect(postedCount()).toBe(before + 2);
    expect(local).toHaveBeenCalledTimes(2);
    expect(FakeBroadcastChannel.instances).toHaveLength(1);
    expect(FakeBroadcastChannel.instances[0]!.name).toBe("llmman-conversations");
    expect(JSON.stringify(posted())).not.toContain("private chat content");
    off();
  });

  it("notifies local listeners when another tab changes chats, without reposting", () => {
    const local = jest.fn();
    const off = conversations.onConversationsChanged(local);
    const before = postedCount();
    const channel = FakeBroadcastChannel.instances[0];
    expect(channel).toBeDefined();
    channel!.receive();
    expect(local).toHaveBeenCalledTimes(1);
    expect(postedCount()).toBe(before);
    off();
    channel!.receive();
    expect(local).toHaveBeenCalledTimes(1);
  });

  it("works where BroadcastChannel is unavailable", async () => {
    setChannel(undefined);
    try {
      let mobile!: Api;
      jest.isolateModules(() => {
        mobile = require("../conversations");
      });
      const local = jest.fn();
      const off = mobile.onConversationsChanged(local);
      const before = postedCount();
      const c = chat(mobile);
      await mobile.saveConversation(c);
      await mobile.deleteConversation(c.id);
      expect(local).toHaveBeenCalledTimes(2);
      expect(postedCount()).toBe(before);
      off();
    } finally {
      setChannel(FakeBroadcastChannel);
    }
  });
});
