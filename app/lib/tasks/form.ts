// The task editor's fields as text, and the schedule they make.

import {
  formatTime,
  localParts,
  parseTime,
  scheduleProblem,
  zonedEpoch,
  type Schedule,
} from "@/lib/tasks/schedule";

export type ScheduleKind = Schedule["kind"];

export interface ScheduleFields {
  kind: ScheduleKind;
  /** `2026-12-07`, for a one-time task. */
  date: string;
  /** `08:30`. */
  time: string;
  /** 0 (Sunday) to 6, for a weekly task. */
  days: number[];
}

/** A calendar date typed as `2026-12-07`, or null when it is not one (no 30 February). */
export function parseDate(text: string): { y: number; m: number; d: number } | null {
  const m = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(text.trim());
  if (!m) return null;
  const [y, mo, d] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const check = new Date(Date.UTC(y, mo - 1, d));
  return check.getUTCFullYear() === y && check.getUTCMonth() === mo - 1 && check.getUTCDate() === d
    ? { y, m: mo, d }
    : null;
}

/** The local date of an instant as `2026-12-07`. */
export function dateText(epoch: number): string {
  const p = localParts(epoch);
  return `${p.y}-${String(p.mo).padStart(2, "0")}-${String(p.d).padStart(2, "0")}`;
}

/** The local date `days` after `epoch`'s, as text (for "Today" and "Tomorrow"). */
export function dateTextAfter(epoch: number, days: number): string {
  const p = localParts(epoch);
  const d = new Date(p.y, p.mo - 1, p.d + days);
  return dateText(d.getTime());
}

/** The fields of an existing schedule. */
export function fieldsOf(schedule: Schedule, now: number): ScheduleFields {
  if (schedule.kind === "once") {
    const p = localParts(schedule.at);
    return { kind: "once", date: dateText(schedule.at), time: formatTime(p.h, p.mi), days: [] };
  }
  return {
    kind: schedule.kind,
    date: dateTextAfter(now, 1),
    time: schedule.time,
    days: schedule.kind === "weekly" ? schedule.days : [],
  };
}

/** Fields for a new task: tomorrow at 08:00, weekdays when weekly. */
export function defaultFields(now: number): ScheduleFields {
  return { kind: "daily", date: dateTextAfter(now, 1), time: "08:00", days: [1, 2, 3, 4, 5] };
}

/** The schedule the fields make, or why they cannot: a plain sentence. */
export function buildSchedule(
  f: ScheduleFields,
  now: number,
): { ok: true; schedule: Schedule } | { ok: false; error: string } {
  const time = parseTime(f.time);
  if (!time) return { ok: false, error: "Enter the time as hours and minutes, like 08:30." };
  const normal = formatTime(time.h, time.m);
  let schedule: Schedule;
  if (f.kind === "once") {
    const date = parseDate(f.date);
    if (!date) return { ok: false, error: "Enter the date as year-month-day, like 2026-12-07." };
    schedule = { kind: "once", at: zonedEpoch(date.y, date.m, date.d, time.h, time.m) };
  } else if (f.kind === "daily") {
    schedule = { kind: "daily", time: normal };
  } else {
    schedule = { kind: "weekly", time: normal, days: [...new Set(f.days)].sort((a, b) => a - b) };
  }
  const problem = scheduleProblem(schedule, now);
  return problem ? { ok: false, error: problem } : { ok: true, schedule };
}

const TITLE_WORDS = 6;
const TITLE_CHARS = 40;

/** A title for a task from its prompt's first words. */
export function suggestTitle(prompt: string): string {
  const words = prompt.trim().split(/\s+/).slice(0, TITLE_WORDS);
  let title = "";
  for (const w of words) {
    const next = title ? `${title} ${w}` : w;
    if (next.length > TITLE_CHARS) break;
    title = next;
  }
  // A single very long word is cut rather than dropped.
  if (!title) title = (words[0] ?? "").slice(0, TITLE_CHARS);
  title = title.replace(/[\s.,;:!?\u2013\u2014-]+$/u, "");
  return title.charAt(0).toUpperCase() + title.slice(1);
}
