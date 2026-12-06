import AsyncStorage from "@react-native-async-storage/async-storage";

import {
  createTask,
  editedTask,
  getTasks,
  loadTasks,
  parseTasks,
  updateTask,
  updateTasks,
} from "@/lib/tasks/store";

const draft = {
  title: " Morning news ",
  prompt: " Summarize the headlines ",
  model: "m",
  server: "http://s:1",
  schedule: { kind: "daily" as const, time: "08:00" },
  enabled: true,
};

beforeEach(async () => {
  await AsyncStorage.clear();
  await loadTasks();
});

it("creates a trimmed task armed for its first run", () => {
  const now = new Date(2026, 11, 6, 9, 0).getTime();
  const t = createTask(draft, now, "t1");
  expect(t).toMatchObject({ id: "t1", title: "Morning news", prompt: "Summarize the headlines" });
  expect(t.nextRunAt).toBe(new Date(2026, 11, 7, 8, 0).getTime());
});

it("a disabled task has no next run", () => {
  expect(createTask({ ...draft, enabled: false }, 0, "t").nextRunAt).toBeNull();
});

it("saves, reloads and edits", async () => {
  await updateTasks((l) => [...l, createTask(draft, 1000, "a")]);
  expect(JSON.parse((await AsyncStorage.getItem("llmman.tasks"))!)).toHaveLength(1);
  await loadTasks();
  expect(getTasks().map((t) => t.id)).toEqual(["a"]);
  await updateTask("a", (t) => ({ ...t, lastStatus: "ok" }));
  expect(getTasks()[0]!.lastStatus).toBe("ok");
  // A write made while another is pending is not lost.
  await Promise.all([
    updateTasks((l) => [...l, createTask(draft, 1000, "b")]),
    updateTask("a", (t) => ({ ...t, lastError: "x" })),
  ]);
  expect(getTasks().map((t) => t.id)).toEqual(["a", "b"]);
  expect(getTasks()[0]!.lastError).toBe("x");
});

it("editing keeps the last run and re-arms", () => {
  const t = { ...createTask(draft, 0, "a"), lastStatus: "ok" as const, lastRunAt: 5, retryAt: 9 };
  const e = editedTask(t, { ...draft, title: "New", schedule: { kind: "daily", time: "10:00" } }, 100);
  expect(e).toMatchObject({ title: "New", lastStatus: "ok", lastRunAt: 5 });
  expect(e.retryAt).toBeUndefined();
});

it("drops stored values that are not tasks", async () => {
  expect(parseTasks("not json")).toEqual([]);
  expect(parseTasks(JSON.stringify([{ id: 1 }, createTask(draft, 0, "ok")]))).toHaveLength(1);
  await AsyncStorage.setItem("llmman.tasks", JSON.stringify([{ nope: true }]));
  expect(await loadTasks()).toEqual([]);
});
