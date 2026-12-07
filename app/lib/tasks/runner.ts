// Runs due tasks (foreground or background slot) and "Run now" as a normal chat turn, so results land in chat history.
// No UI here: the background task calls it.

import { ApiError } from "@/api/client";
import { explain } from "@/api/errors";
import { getConversationState, openConversation, send } from "@/lib/chatStore";
import { clientFor } from "@/lib/clientFor";
import { newConversation } from "@/lib/conversations";
import { errorText } from "@/lib/errorText";
import { ensureGems, findGem, gemSettings } from "@/lib/gems";
import { loadServers } from "@/lib/servers";
import { cancelTaskNotification, notifyResult, scheduleTaskNotification } from "@/lib/tasks/notify";
import {
  dueTasks,
  finishManualRun,
  finishRun,
  isBusy,
  isDue,
  started,
  type RunOutcome,
  type Task,
} from "@/lib/tasks/schedule";
import { getTasks, loadTasks, updateTask } from "@/lib/tasks/store";
import { previewOf, runTitle } from "@/lib/tasks/text";

const REACH_TIMEOUT_MS = 8000;

interface Executed extends RunOutcome {
  preview: string;
}

const failed = (error: string): Executed => ({ status: "failed", error, preview: "" });

/** Never throws. */
async function execute(task: Task, at: number): Promise<Executed> {
  try {
    const server = (await loadServers()).servers.find((s) => s.url === task.server);
    if (!server) return failed("The server this task ran on is no longer in the app.");
    const client = await clientFor(server);
    try {
      await client.version({ timeoutMs: REACH_TIMEOUT_MS });
    } catch (e) {
      if (e instanceof ApiError && (e.kind === "network" || e.kind === "timeout"))
        return { status: "unreachable", error: "server not reachable", preview: "" };
      return failed(explain(e, server).title);
    }
    const gem = findGem(await ensureGems(), task.gemId);
    const settings = gem ? gemSettings(gem, server.chatDefaults) : server.chatDefaults;
    const conv = newConversation(server.url, task.model, settings, {
      title: runTitle(task, at),
      task: task.id,
      ...(gem ? { gem: { id: gem.id, name: gem.name } } : {}),
    });
    await openConversation(conv.id, conv);
    await send(client, conv.id, task.prompt, { loaded: false, server });
    const reply = getConversationState(conv.id).conv?.messages.findLast((m) => m.role === "assistant");
    if (!reply || reply.error)
      return { ...failed(reply?.error ?? "The model returned nothing."), chatId: conv.id };
    return { status: "ok", chatId: conv.id, preview: previewOf(reply.content) };
  } catch (e) {
    return failed(errorText(e));
  }
}

const running = new Set<string>();

// Judged on the stored task so a run another tab began is seen.
async function claim(id: string, at: number, manual: boolean): Promise<Task | null> {
  let claimed = null as Task | null;
  await updateTask(id, (t) => {
    if (manual ? isBusy(t, at) : !isDue(t, at)) return t;
    claimed = t;
    return started(t, at);
  });
  return claimed;
}

async function runOne(id: string, manual: boolean): Promise<RunOutcome | null> {
  const at = Date.now();
  running.add(id);
  try {
    const task = await claim(id, at, manual);
    if (!task) return null;
    await cancelTaskNotification(task);
    const { preview, ...outcome } = await execute(task, at);
    const done = Date.now();
    await updateTask(id, (t) =>
      // An edit clears runningSince: the task is a new one, whose schedule this run did not use.
      manual || t.runningSince !== at ? finishManualRun(t, outcome, done) : finishRun(t, outcome, done),
    );
    const after = getTasks().find((t) => t.id === id);
    if (after) {
      if (!manual && outcome.status !== "unreachable") await notifyResult(after, outcome, preview);
      await scheduleTaskNotification(after, done);
    }
    return outcome;
  } finally {
    running.delete(id);
  }
}

let flight: Promise<number> | null = null;

/** Returns how many ran or tried; a task that missed several times runs once, and overlapping calls join. */
export function runDueTasks(now = Date.now()): Promise<number> {
  flight ??= (async () => {
    const tasks = await loadTasks();
    let count = 0;
    for (const task of dueTasks(tasks, now)) {
      // runOne rechecks it as stored: an edit or another tab may have changed it.
      if (running.has(task.id)) continue;
      if (await runOne(task.id, false)) count++;
    }
    return count;
  })().finally(() => {
    flight = null;
  });
  return flight;
}

/** Runs once whatever the schedule, leaving the schedule as it was. */
export async function runTaskNow(id: string): Promise<RunOutcome | null> {
  if (running.has(id)) return null;
  return runOne(id, true);
}

export function isRunning(id: string): boolean {
  return running.has(id);
}
