// Pure schedule arithmetic: wall-clock times that keep their hour through DST; `tz` (IANA) pins a zone for tests.
// A skipped hour runs after the gap (02:30 becomes 03:30), a repeated one the first time.

export type Schedule =
  | { kind: "once"; at: number }
  | { kind: "daily"; time: string }
  | { kind: "weekly"; time: string; days: number[] };

export type TaskStatus = "ok" | "failed" | "unreachable";

/** A scheduled prompt and what its last run left. */
export interface Task {
  id: string;
  title: string;
  prompt: string;
  gemId?: string;
  /** A model ref, local or hosted, as the model picker has them. */
  model: string;
  /** URL of the server the task runs on. */
  server: string;
  schedule: Schedule;
  enabled: boolean;
  createdAt: number;
  /** The next occurrence not yet run; null when there is none (a one-time task that ran, or is off). */
  nextRunAt: number | null;
  lastRunAt?: number;
  lastStatus?: TaskStatus;
  lastError?: string;
  /** The conversation the last run wrote. */
  lastChatId?: string;
  /** The last run that could not reach the server will be tried again from this time. */
  retryAt?: number;
  /** Failed attempts in a row, for the retry delay. */
  attempts?: number;
  /** A run began at this time and has not finished (it is ignored once stale). */
  runningSince?: number;
}

export const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const;
const HOUR = 3_600_000;
const MINUTE = 60_000;
const DAY = 86_400_000;

/** A run that began this long ago and never finished is taken to have died with the app. */
export const STALE_RUN_MS = 10 * MINUTE;
/** The first retry after "server not reachable"; it doubles up to the cap. */
export const RETRY_MS = 5 * MINUTE;
export const RETRY_CAP_MS = 2 * HOUR;

/** `"08:30"` as hours and minutes, or null when it is not a time. */
export function parseTime(text: string): { h: number; m: number } | null {
  const m = /^(\d{1,2}):(\d{2})$/.exec(text.trim());
  if (!m) return null;
  const h = Number(m[1]);
  const min = Number(m[2]);
  return h <= 23 && min <= 59 ? { h, m: min } : null;
}

export function formatTime(h: number, m: number): string {
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

// ---- Wall clock and instants ----------------------------------------------

interface Parts {
  y: number;
  mo: number;
  d: number;
  h: number;
  mi: number;
  dow: number;
}

const formats = new Map<string, Intl.DateTimeFormat>();

function formatter(tz: string): Intl.DateTimeFormat {
  let f = formats.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat("en-US", {
      timeZone: tz,
      hourCycle: "h23",
      year: "numeric",
      month: "numeric",
      day: "numeric",
      hour: "numeric",
      minute: "numeric",
      second: "numeric",
    });
    formats.set(tz, f);
  }
  return f;
}

/** The wall clock at `epoch` in `tz` (the device's zone without one). */
export function localParts(epoch: number, tz?: string): Parts {
  if (!tz) {
    const d = new Date(epoch);
    return {
      y: d.getFullYear(),
      mo: d.getMonth() + 1,
      d: d.getDate(),
      h: d.getHours(),
      mi: d.getMinutes(),
      dow: d.getDay(),
    };
  }
  const get: Record<string, number> = {};
  for (const p of formatter(tz).formatToParts(epoch)) if (p.type !== "literal") get[p.type] = Number(p.value);
  const dow = new Date(Date.UTC(get.year!, get.month! - 1, get.day!)).getUTCDay();
  return { y: get.year!, mo: get.month!, d: get.day!, h: get.hour! % 24, mi: get.minute!, dow };
}

/** Minutes east of UTC of `tz` at `epoch`. */
function offset(epoch: number, tz: string): number {
  const p = localParts(Math.floor(epoch / 1000) * 1000, tz);
  const asUtc = Date.UTC(p.y, p.mo - 1, p.d, p.h, p.mi, 0);
  return Math.round((asUtc - Math.floor(epoch / MINUTE) * MINUTE) / MINUTE);
}

/** The instant of a wall-clock time (`mo` is 1 to 12) in `tz`, or the device's zone. */
export function zonedEpoch(y: number, mo: number, d: number, h: number, mi: number, tz?: string): number {
  if (!tz) return new Date(y, mo - 1, d, h, mi).getTime();
  const guess = Date.UTC(y, mo - 1, d, h, mi);
  // The offsets a day either side bracket any change of offset near the time.
  const before = offset(guess - DAY, tz);
  const after = offset(guess + DAY, tz);
  const candidates = [guess - before * MINUTE, guess - after * MINUTE].filter(
    (c, i, all) => all.indexOf(c) === i,
  );
  const real = candidates.filter((c) => {
    const p = localParts(c, tz);
    return p.y === y && p.mo === mo && p.d === d && p.h === h && p.mi === mi;
  });
  if (real.length) return Math.min(...real);
  // In the gap: the time after it, as the clock reads past the jump.
  return guess - before * MINUTE;
}

/** The instant at `time` ("08:30") on the local day `days` after the day of `y`-`mo`-`d`. */
function atDay(y: number, mo: number, d: number, days: number, time: { h: number; m: number }, tz?: string) {
  const shifted = new Date(Date.UTC(y, mo - 1, d + days));
  return zonedEpoch(
    shifted.getUTCFullYear(),
    shifted.getUTCMonth() + 1,
    shifted.getUTCDate(),
    time.h,
    time.m,
    tz,
  );
}

// ---- Next run -----------------------------------------------------------------

/** The first run of `schedule` strictly after `after`, or null when there is none. */
export function nextRun(schedule: Schedule, after: number, tz?: string): number | null {
  if (schedule.kind === "once") return schedule.at > after ? schedule.at : null;
  const time = parseTime(schedule.time);
  if (!time) return null;
  const days = schedule.kind === "weekly" ? new Set(schedule.days) : null;
  if (days && !days.size) return null;
  const today = localParts(after, tz);
  // Eight days reach the same weekday next week, even when today's slot has passed.
  for (let k = 0; k <= 8; k++) {
    if (days && !days.has((today.dow + k) % 7)) continue;
    const at = atDay(today.y, today.mo, today.d, k, time, tz);
    if (at > after) return at;
  }
  return null;
}

/** Why a schedule cannot be saved, or null when it can; `now` is when it is saved. */
export function scheduleProblem(schedule: Schedule, now: number): string | null {
  if (schedule.kind === "once") return schedule.at > now ? null : "Pick a time in the future.";
  if (!parseTime(schedule.time)) return "Enter the time as hours and minutes, like 08:30.";
  if (schedule.kind === "weekly" && !schedule.days.length) return "Pick at least one day.";
  return null;
}

// ---- Due, and what a run leaves ---------------------------------------------------

/** Whether a run of the task is under way (one that began long ago is taken to be dead). */
export function isBusy(task: Task, now: number): boolean {
  return task.runningSince !== undefined && now - task.runningSince < STALE_RUN_MS;
}

/** Whether a task should run now: on, past its time, not waiting to retry, not already running. */
export function isDue(task: Task, now: number): boolean {
  if (!task.enabled || task.nextRunAt === null || task.nextRunAt > now) return false;
  if (task.retryAt !== undefined && task.retryAt > now) return false;
  return !isBusy(task, now);
}

/** The tasks to run at `now`, longest waiting first; several missed occurrences count once (see `finishRun`). */
export function dueTasks(tasks: readonly Task[], now: number): Task[] {
  return tasks.filter((t) => isDue(t, now)).sort((a, b) => a.nextRunAt! - b.nextRunAt!);
}

/** A task's state when it is created or edited: its next run, from now. */
export function armed(task: Task, now: number, tz?: string): Task {
  const { retryAt: _retry, attempts: _attempts, runningSince: _running, ...rest } = task;
  return { ...rest, nextRunAt: task.enabled ? nextRun(task.schedule, now - 1, tz) : null };
}

/** A task switched on or off; on, its next run is worked out from `now`. */
export function toggled(task: Task, enabled: boolean, now: number, tz?: string): Task {
  return armed({ ...task, enabled }, now, tz);
}

export function started(task: Task, now: number): Task {
  return { ...task, runningSince: now };
}

export interface RunOutcome {
  status: TaskStatus;
  error?: string;
  chatId?: string;
}

/** A finished run moves a repeating task past `now` and turns a one-time one off; "unreachable" retries later. */
export function finishRun(task: Task, outcome: RunOutcome, now: number, tz?: string): Task {
  const { runningSince: _running, ...rest } = task;
  if (outcome.status === "unreachable") {
    const attempts = (task.attempts ?? 0) + 1;
    return {
      ...rest,
      attempts,
      retryAt: now + Math.min(RETRY_CAP_MS, RETRY_MS * 2 ** (attempts - 1)),
      lastStatus: "unreachable",
      lastError: outcome.error ?? "server not reachable",
    };
  }
  const { retryAt: _retry, attempts: _attempts, lastError: _error, ...clean } = rest;
  const once = task.schedule.kind === "once";
  return {
    ...clean,
    lastRunAt: now,
    lastStatus: outcome.status,
    ...(outcome.error ? { lastError: outcome.error } : {}),
    ...(outcome.chatId ? { lastChatId: outcome.chatId } : {}),
    enabled: once ? false : task.enabled,
    nextRunAt: once ? null : nextRun(task.schedule, now, tz),
  };
}

/** A run the user asked for ("Run now"): what it left, without touching the schedule. */
export function finishManualRun(task: Task, outcome: RunOutcome, now: number): Task {
  const { runningSince: _running, lastError: _error, ...rest } = task;
  return {
    ...rest,
    ...(outcome.status === "unreachable" ? {} : { lastRunAt: now }),
    lastStatus: outcome.status,
    ...(outcome.status === "unreachable"
      ? { lastError: outcome.error ?? "server not reachable" }
      : outcome.error
        ? { lastError: outcome.error }
        : {}),
    ...(outcome.chatId ? { lastChatId: outcome.chatId } : {}),
  };
}

// ---- Words ---------------------------------------------------------------------

function clock(time: string, locale?: string): string {
  const t = parseTime(time);
  if (!t) return time;
  return new Date(2000, 0, 1, t.h, t.m).toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit" });
}

/** "Every day at 8:00 AM", "Mon, Wed at 6:30 PM", "Once, Dec 7, 8:00 AM". */
export function describeSchedule(schedule: Schedule, locale?: string): string {
  switch (schedule.kind) {
    case "once":
      return `Once, ${new Date(schedule.at).toLocaleString(locale, {
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
      })}`;
    case "daily":
      return `Every day at ${clock(schedule.time, locale)}`;
    case "weekly": {
      const days = [...new Set(schedule.days)].sort((a, b) => a - b).map((d) => DAYS[d]);
      return `${days.join(", ")} at ${clock(schedule.time, locale)}`;
    }
  }
}

/** The "next run" line: when, in the user's words; "Off" or "Done" when there is none. */
export function describeNext(task: Task, now: number, locale?: string): string {
  if (task.nextRunAt === null) return task.schedule.kind === "once" && task.lastRunAt ? "Done" : "Off";
  const same = localParts(task.nextRunAt).d === localParts(now).d && task.nextRunAt - now < DAY;
  const when = new Date(task.nextRunAt);
  const time = when.toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit" });
  if (task.nextRunAt <= now) return task.retryAt && task.retryAt > now ? "Waiting for the server" : "Due now";
  return same
    ? `Today, ${time}`
    : `${when.toLocaleDateString(locale, { weekday: "short", month: "short", day: "numeric" })}, ${time}`;
}
