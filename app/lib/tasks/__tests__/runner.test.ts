import AsyncStorage from "@react-native-async-storage/async-storage";

import { __resetChatStore } from "@/lib/chatStore";
import { loadConversation, listConversations } from "@/lib/conversations";
import { loadGems, saveGems, addGem, EMPTY_STORE } from "@/lib/gems";
import { runDueTasks, runTaskNow } from "@/lib/tasks/runner";
import { createTask, getTasks, loadTasks, updateTasks } from "@/lib/tasks/store";
import { fixture, response } from "@/test/fakeFetch";

const URL = "http://10.0.0.5:17434";

jest.mock("expo-crypto", () => {
  let n = 0;
  return { randomUUID: () => `id-${++n}` };
});

const mockNotify = {
  notifyResult: jest.fn(),
  scheduleTaskNotification: jest.fn(),
  cancelTaskNotification: jest.fn(),
};
jest.mock("@/lib/tasks/notify", () => ({
  notifyResult: (...a: unknown[]) => mockNotify.notifyResult(...a),
  scheduleTaskNotification: (...a: unknown[]) => mockNotify.scheduleTaskNotification(...a),
  cancelTaskNotification: (...a: unknown[]) => mockNotify.cancelTaskNotification(...a),
}));

let mockReply: (url: string, init: { body?: string | Uint8Array }) => ReturnType<typeof response>;
jest.mock("@/lib/clientFor", () => {
  const { ApiClient: Client } = jest.requireActual("@/api/client");
  return {
    clientFor: async (server: { url: string }) =>
      new Client({ url: server.url }, (url: string, init?: { body?: string }) =>
        Promise.resolve(mockReply(url, init ?? {})),
      ),
  };
});

const DAILY = { kind: "daily" as const, time: "08:00" };
const dueTask = (over = {}) => ({
  ...createTask(
    { title: "News", prompt: "Summarize today", model: "m", server: URL, schedule: DAILY, enabled: true },
    0,
    "task1",
  ),
  nextRunAt: Date.now() - 1000,
  ...over,
});

beforeEach(async () => {
  await AsyncStorage.clear();
  __resetChatStore();
  await AsyncStorage.setItem("llmman.servers", JSON.stringify([{ id: "s1", url: URL, addedAt: 1 }]));
  await loadGems();
  await loadTasks();
  Object.values(mockNotify).forEach((f) => f.mockClear());
  mockReply = (url) =>
    url.endsWith("/api/version")
      ? response('{"version":"1.0"}')
      : response(fixture("chat-smollm.sse"), { contentType: "text/event-stream" });
});

it("runs a due task as a chat titled '<task> · <date>' and schedules the next run", async () => {
  await updateTasks(() => [dueTask()]);
  expect(await runDueTasks()).toBe(1);
  const [chat] = await listConversations(URL);
  expect(chat!.title).toMatch(/^News · /);
  const conv = (await loadConversation(chat!.id))!;
  expect(conv.messages.map((m) => m.role)).toEqual(["user", "assistant"]);
  expect(conv.messages[0]!.content).toBe("Summarize today");
  expect(conv.task).toBe("task1");
  const t = getTasks()[0]!;
  expect(t).toMatchObject({ lastStatus: "ok", lastChatId: chat!.id, enabled: true });
  expect(t.nextRunAt!).toBeGreaterThan(Date.now());
  expect(t.runningSince).toBeUndefined();
  expect(mockNotify.notifyResult).toHaveBeenCalledWith(
    expect.objectContaining({ id: "task1" }),
    expect.objectContaining({ status: "ok" }),
    expect.any(String),
  );
  expect(mockNotify.scheduleTaskNotification).toHaveBeenCalled();
});

it("does not run what is not due", async () => {
  await updateTasks(() => [dueTask({ nextRunAt: Date.now() + 3_600_000 })]);
  expect(await runDueTasks()).toBe(0);
  expect(await listConversations(URL)).toEqual([]);
});

it("applies the Gem's instructions as the system prompt", async () => {
  const { store, gem } = addGem(
    EMPTY_STORE,
    { name: "Poet", description: "", instructions: "Rhyme always." },
    "gem1",
  );
  await saveGems(store);
  let sent: { messages: { role: string; content: string }[] } | undefined;
  mockReply = (url, init) => {
    if (url.endsWith("/api/version")) return response('{"version":"1"}');
    sent = JSON.parse(init.body as string);
    return response(fixture("chat-smollm.sse"), { contentType: "text/event-stream" });
  };
  await updateTasks(() => [dueTask({ gemId: gem.id })]);
  await runDueTasks();
  expect(sent!.messages[0]).toEqual({ role: "system", content: "Rhyme always." });
  const conv = (await loadConversation((await listConversations(URL))[0]!.id))!;
  expect(conv.gem).toEqual({ id: "gem1", name: "Poet" });
});

describe("a server that cannot be reached", () => {
  beforeEach(() => {
    mockReply = () => {
      throw new Error("connection refused");
    };
  });

  it("is recorded without losing the task or writing a chat, and not retried at once", async () => {
    const t0 = dueTask();
    await updateTasks(() => [t0]);
    expect(await runDueTasks()).toBe(1);
    expect(await listConversations(URL)).toEqual([]);
    const t = getTasks()[0]!;
    expect(t).toMatchObject({ lastStatus: "unreachable", lastError: "server not reachable", enabled: true });
    expect(t.nextRunAt).toBe(t0.nextRunAt);
    expect(t.retryAt!).toBeGreaterThan(Date.now());
    expect(mockNotify.notifyResult).not.toHaveBeenCalled();
    // The retry waits.
    expect(await runDueTasks()).toBe(0);
  });

  it("then runs once the server is back and the wait is over", async () => {
    await updateTasks(() => [dueTask({ retryAt: Date.now() - 1, attempts: 2, lastStatus: "unreachable" })]);
    mockReply = (url) =>
      url.endsWith("/api/version")
        ? response('{"version":"1"}')
        : response(fixture("chat-smollm.sse"), { contentType: "text/event-stream" });
    expect(await runDueTasks()).toBe(1);
    expect(getTasks()[0]).toMatchObject({ lastStatus: "ok" });
    expect(getTasks()[0]!.retryAt).toBeUndefined();
  });
});

it("records a failed run with its error and the chat that shows it", async () => {
  mockReply = (url) =>
    url.endsWith("/api/version")
      ? response('{"version":"1"}')
      : response('{"error":{"message":"model not found"}}', { status: 404 });
  await updateTasks(() => [dueTask()]);
  await runDueTasks();
  const t = getTasks()[0]!;
  expect(t.lastStatus).toBe("failed");
  expect(t.lastError).toBe("model not found");
  expect(t.lastChatId).toBeDefined();
  expect(t.nextRunAt!).toBeGreaterThan(Date.now());
  expect(mockNotify.notifyResult).toHaveBeenCalledWith(
    expect.anything(),
    expect.objectContaining({ status: "failed" }),
    "",
  );
});

it("fails a task whose server was removed", async () => {
  await AsyncStorage.setItem("llmman.servers", JSON.stringify([]));
  await updateTasks(() => [dueTask()]);
  await runDueTasks();
  expect(getTasks()[0]).toMatchObject({ lastStatus: "failed" });
  expect(getTasks()[0]!.lastError).toMatch(/no longer/);
});

it("Run now runs a task that is not due and leaves its schedule", async () => {
  const future = Date.now() + 5 * 3_600_000;
  await updateTasks(() => [dueTask({ nextRunAt: future })]);
  const outcome = await runTaskNow("task1");
  expect(outcome).toMatchObject({ status: "ok" });
  const t = getTasks()[0]!;
  expect(t.nextRunAt).toBe(future);
  expect(t.lastStatus).toBe("ok");
  expect(mockNotify.notifyResult).not.toHaveBeenCalled();
  expect(await runTaskNow("missing")).toBeNull();
});

it("a missed task runs once however many occurrences it missed", async () => {
  await updateTasks(() => [dueTask({ nextRunAt: Date.now() - 5 * 86_400_000 })]);
  expect(await runDueTasks()).toBe(1);
  expect((await listConversations(URL)).length).toBe(1);
  expect(await runDueTasks()).toBe(0);
});

it("does not run a task another tab has already taken", async () => {
  await updateTasks(() => [dueTask({ runningSince: Date.now() })]);
  expect(await runDueTasks()).toBe(0);
  expect(await runTaskNow("task1")).toBeNull();
  expect(await listConversations(URL)).toEqual([]);
});

it("leaves the schedule of a task edited during its run alone", async () => {
  const once = { kind: "once" as const, at: Date.now() + 86_400_000 };
  await updateTasks(() => [dueTask()]);
  mockReply = (url) => {
    if (url.endsWith("/api/version")) {
      // The edit arrives while the run waits for the server.
      void updateTasks((tasks) =>
        tasks.map((t) => ({ ...t, schedule: once, nextRunAt: once.at, runningSince: undefined })),
      );
      return response('{"version":"1.0"}');
    }
    return response(fixture("chat-smollm.sse"), { contentType: "text/event-stream" });
  };
  await runDueTasks();
  expect(getTasks()[0]).toMatchObject({ enabled: true, nextRunAt: once.at, lastStatus: "ok" });
});
