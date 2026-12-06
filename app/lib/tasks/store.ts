// Tasks live on the device under one key. Writes go through `updateTasks`, which rereads storage so a finishing run does not drop a concurrent edit.

import { newId } from "@/lib/id";
import { createPersistedStore, useStore } from "@/lib/store";
import { armed, type Schedule, type Task } from "@/lib/tasks/schedule";

let queue: Promise<unknown> = Promise.resolve();

function isTask(v: unknown): v is Task {
  const t = v as Task;
  return (
    !!t &&
    typeof t.id === "string" &&
    typeof t.title === "string" &&
    typeof t.prompt === "string" &&
    typeof t.model === "string" &&
    typeof t.server === "string" &&
    typeof t.enabled === "boolean" &&
    !!t.schedule &&
    typeof t.schedule === "object" &&
    (t.nextRunAt === null || typeof t.nextRunAt === "number")
  );
}

export function parseTasks(raw: string | null): Task[] {
  try {
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(isTask) : [];
  } catch {
    return [];
  }
}

const store = createPersistedStore("llmman.tasks", parseTasks, [] as Task[]);

export async function loadTasks(): Promise<Task[]> {
  await queue;
  return store.load();
}

export const getTasks = store.get;

/** `fn` gets the list as stored now; calls run one at a time. */
export function updateTasks(fn: (tasks: Task[]) => Task[]): Promise<Task[]> {
  const next = queue.then(async () => {
    const tasks = fn(await store.read());
    await store.save(tasks);
    return tasks;
  });
  queue = next.catch(() => {});
  return next;
}

export function updateTask(id: string, fn: (task: Task) => Task): Promise<Task[]> {
  return updateTasks((tasks) => tasks.map((t) => (t.id === id ? fn(t) : t)));
}

export interface TaskDraft {
  title: string;
  prompt: string;
  gemId?: string;
  model: string;
  server: string;
  schedule: Schedule;
  enabled: boolean;
}

function draftFields(draft: TaskDraft) {
  return {
    title: draft.title.trim(),
    prompt: draft.prompt.trim(),
    ...(draft.gemId ? { gemId: draft.gemId } : {}),
    model: draft.model,
    server: draft.server,
    schedule: draft.schedule,
    enabled: draft.enabled,
  };
}

export function createTask(draft: TaskDraft, now = Date.now(), id = newId()): Task {
  return armed({ id, ...draftFields(draft), createdAt: now, nextRunAt: null }, now);
}

export function editedTask(task: Task, draft: TaskDraft, now = Date.now()): Task {
  const { gemId: _gem, ...rest } = task;
  return armed({ ...rest, ...draftFields(draft) }, now);
}

export const useTasks = (): Task[] => useStore(store);
