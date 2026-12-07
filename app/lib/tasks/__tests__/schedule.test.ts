import {
  armed,
  describeNext,
  describeSchedule,
  dueTasks,
  finishManualRun,
  finishRun,
  isDue,
  localParts,
  nextRun,
  parseTime,
  RETRY_CAP_MS,
  RETRY_MS,
  scheduleProblem,
  started,
  STALE_RUN_MS,
  toggled,
  zonedEpoch,
  type Schedule,
  type Task,
} from "@/lib/tasks/schedule";

const NY = "America/New_York";
const BERLIN = "Europe/Berlin";
const MIN = 60_000;
const HOUR = 60 * MIN;
const DAY = 24 * HOUR;

/** The instant of a wall clock in `tz`. */
const at = (tz: string, y: number, mo: number, d: number, h = 0, mi = 0) => zonedEpoch(y, mo, d, h, mi, tz);
/** The wall clock of an instant, "2026-03-08 03:30". */
const wall = (epoch: number | null, tz: string) => {
  if (epoch === null) return null;
  const p = localParts(epoch, tz);
  const z = (n: number) => String(n).padStart(2, "0");
  return `${p.y}-${z(p.mo)}-${z(p.d)} ${z(p.h)}:${z(p.mi)}`;
};

describe("parseTime", () => {
  it("reads hours and minutes", () => {
    expect(parseTime("08:30")).toEqual({ h: 8, m: 30 });
    expect(parseTime(" 7:05 ")).toEqual({ h: 7, m: 5 });
    expect(parseTime("23:59")).toEqual({ h: 23, m: 59 });
  });
  it("refuses what is not a time", () => {
    for (const t of ["24:00", "12:60", "8", "ab:cd", "", "12:5"]) expect(parseTime(t)).toBeNull();
  });
});

describe("zones", () => {
  it("converts a wall clock to an instant and back, with the zone's offset", () => {
    expect(at(NY, 2026, 1, 15, 8, 0)).toBe(Date.UTC(2026, 0, 15, 13, 0));
    expect(at(NY, 2026, 7, 15, 8, 0)).toBe(Date.UTC(2026, 6, 15, 12, 0));
    expect(at("Asia/Kolkata", 2026, 7, 15, 8, 0)).toBe(Date.UTC(2026, 6, 15, 2, 30));
    expect(at("Pacific/Auckland", 2026, 1, 15, 8, 0)).toBe(Date.UTC(2026, 0, 14, 19, 0));
    expect(wall(Date.UTC(2026, 0, 15, 13, 0), NY)).toBe("2026-01-15 08:00");
  });
  it("a time in the hour clocks skip is read as after the jump (02:30 is 03:30)", () => {
    const gap = at(NY, 2026, 3, 8, 2, 30);
    expect(wall(gap, NY)).toBe("2026-03-08 03:30");
    expect(gap).toBe(Date.UTC(2026, 2, 8, 7, 30));
    expect(wall(at(BERLIN, 2026, 3, 29, 2, 30), BERLIN)).toBe("2026-03-29 03:30");
  });
  it("a time that happens twice is the first one", () => {
    expect(at(NY, 2026, 11, 1, 1, 30)).toBe(Date.UTC(2026, 10, 1, 5, 30));
    expect(at(BERLIN, 2026, 10, 25, 2, 30)).toBe(Date.UTC(2026, 9, 25, 0, 30));
  });
  it("the device's own zone needs no Intl", () => {
    const e = zonedEpoch(2026, 6, 15, 8, 30);
    expect(localParts(e)).toMatchObject({ y: 2026, mo: 6, d: 15, h: 8, mi: 30 });
  });
});

describe("nextRun: once", () => {
  const s: Schedule = { kind: "once", at: 1000 };
  it("is the time while it is ahead, and nothing after", () => {
    expect(nextRun(s, 999)).toBe(1000);
    expect(nextRun(s, 1000)).toBeNull();
    expect(nextRun(s, 5000)).toBeNull();
  });
});

describe("nextRun: daily", () => {
  const s: Schedule = { kind: "daily", time: "08:00" };
  it("is today when the time is still ahead, else tomorrow", () => {
    expect(wall(nextRun(s, at(NY, 2026, 5, 10, 7, 59), NY), NY)).toBe("2026-05-10 08:00");
    expect(wall(nextRun(s, at(NY, 2026, 5, 10, 8, 0), NY), NY)).toBe("2026-05-11 08:00");
    expect(wall(nextRun(s, at(NY, 2026, 5, 10, 23, 59), NY), NY)).toBe("2026-05-11 08:00");
  });
  it("crosses month and year ends", () => {
    expect(wall(nextRun(s, at(NY, 2026, 12, 31, 9, 0), NY), NY)).toBe("2027-01-01 08:00");
    expect(wall(nextRun(s, at(NY, 2028, 2, 28, 9, 0), NY), NY)).toBe("2028-02-29 08:00");
  });
  it("keeps its hour through the spring change: 23 hours later, not 24", () => {
    const first = nextRun(s, at(NY, 2026, 3, 7, 9, 0), NY)!;
    expect(wall(first, NY)).toBe("2026-03-08 08:00");
    expect(first - at(NY, 2026, 3, 7, 8, 0)).toBe(23 * HOUR);
  });
  it("keeps its hour through the autumn change: 25 hours later", () => {
    const first = nextRun(s, at(NY, 2026, 10, 31, 9, 0), NY)!;
    expect(wall(first, NY)).toBe("2026-11-01 08:00");
    expect(first - at(NY, 2026, 10, 31, 8, 0)).toBe(25 * HOUR);
  });
  it("a daily time inside the skipped hour runs after the jump that day, and on its hour after", () => {
    const gapDay = nextRun({ kind: "daily", time: "02:30" }, at(NY, 2026, 3, 8, 0, 10), NY)!;
    expect(wall(gapDay, NY)).toBe("2026-03-08 03:30");
    expect(wall(nextRun({ kind: "daily", time: "02:30" }, gapDay, NY), NY)).toBe("2026-03-09 02:30");
  });
  it("a daily time in the repeated hour runs once, the first time", () => {
    const first = nextRun({ kind: "daily", time: "01:30" }, at(NY, 2026, 11, 1, 0, 10), NY)!;
    expect(first).toBe(Date.UTC(2026, 10, 1, 5, 30));
    // After the first 01:30 (EDT), the next is tomorrow's, not the repeated one.
    expect(wall(nextRun({ kind: "daily", time: "01:30" }, first, NY), NY)).toBe("2026-11-02 01:30");
  });
  it("works in the southern hemisphere and in a half-hour zone", () => {
    expect(
      wall(nextRun(s, at("Pacific/Auckland", 2026, 4, 5, 9, 0), "Pacific/Auckland"), "Pacific/Auckland"),
    ).toBe("2026-04-06 08:00");
    expect(nextRun(s, Date.UTC(2026, 6, 15, 3, 0), "Asia/Kolkata")).toBe(Date.UTC(2026, 6, 16, 2, 30));
  });
  it("an invalid time never runs", () => {
    expect(nextRun({ kind: "daily", time: "25:00" }, 0, NY)).toBeNull();
  });
});

describe("nextRun: weekly", () => {
  // Monday 2026-06-01 is a Monday.
  const mwf: Schedule = { kind: "weekly", time: "18:30", days: [1, 3, 5] };
  it("finds the next chosen weekday", () => {
    expect(wall(nextRun(mwf, at(NY, 2026, 6, 1, 9, 0), NY), NY)).toBe("2026-06-01 18:30");
    expect(wall(nextRun(mwf, at(NY, 2026, 6, 1, 19, 0), NY), NY)).toBe("2026-06-03 18:30");
    expect(wall(nextRun(mwf, at(NY, 2026, 6, 5, 19, 0), NY), NY)).toBe("2026-06-08 18:30");
  });
  it("a single day is a week later once today's time has passed", () => {
    const mon: Schedule = { kind: "weekly", time: "09:00", days: [1] };
    expect(wall(nextRun(mon, at(NY, 2026, 6, 1, 9, 0), NY), NY)).toBe("2026-06-08 09:00");
  });
  it("keeps the wall clock over a change of offset", () => {
    const sun: Schedule = { kind: "weekly", time: "09:00", days: [0] };
    expect(wall(nextRun(sun, at(NY, 2026, 3, 1, 10, 0), NY), NY)).toBe("2026-03-08 09:00");
    expect(wall(nextRun(sun, at(NY, 2026, 3, 8, 10, 0), NY), NY)).toBe("2026-03-15 09:00");
  });
  it("no days, no runs", () => {
    expect(nextRun({ kind: "weekly", time: "09:00", days: [] }, 0, NY)).toBeNull();
  });
  it("duplicate days do no harm", () => {
    expect(
      wall(nextRun({ kind: "weekly", time: "09:00", days: [2, 2] }, at(NY, 2026, 6, 1, 0, 0), NY), NY),
    ).toBe("2026-06-02 09:00");
  });
});

describe("scheduleProblem", () => {
  it("accepts good schedules", () => {
    expect(scheduleProblem({ kind: "once", at: 2000 }, 1000)).toBeNull();
    expect(scheduleProblem({ kind: "daily", time: "08:00" }, 0)).toBeNull();
    expect(scheduleProblem({ kind: "weekly", time: "08:00", days: [1] }, 0)).toBeNull();
  });
  it("says what is wrong", () => {
    expect(scheduleProblem({ kind: "once", at: 1000 }, 1000)).toMatch(/future/);
    expect(scheduleProblem({ kind: "daily", time: "8am" }, 0)).toMatch(/hours and minutes/);
    expect(scheduleProblem({ kind: "weekly", time: "08:00", days: [] }, 0)).toMatch(/day/);
  });
});

// ---- Tasks -----------------------------------------------------------------

const base: Task = {
  id: "t",
  title: "T",
  prompt: "p",
  model: "m",
  server: "s",
  schedule: { kind: "daily", time: "08:00" },
  enabled: true,
  createdAt: 0,
  nextRunAt: null,
};
const T0 = at(NY, 2026, 5, 10, 12, 0);

describe("armed and toggled", () => {
  it("sets the next run from now", () => {
    expect(wall(armed(base, T0, NY).nextRunAt, NY)).toBe("2026-05-11 08:00");
  });
  it("a disabled task has none", () => {
    expect(armed({ ...base, enabled: false }, T0, NY).nextRunAt).toBeNull();
  });
  it("clears a pending retry and a stale run mark", () => {
    const t = armed({ ...base, retryAt: 5, attempts: 3, runningSince: 4 }, T0, NY);
    expect(t.retryAt).toBeUndefined();
    expect(t.attempts).toBeUndefined();
    expect(t.runningSince).toBeUndefined();
  });
  it("turning a task on starts from now, not from the occurrences it was off for", () => {
    const off = { ...base, enabled: false, nextRunAt: null };
    expect(wall(toggled(off, true, T0, NY).nextRunAt, NY)).toBe("2026-05-11 08:00");
    expect(toggled({ ...base, nextRunAt: 123 }, false, T0, NY).nextRunAt).toBeNull();
  });
});

describe("what is due", () => {
  const task = (over: Partial<Task>): Task => ({ ...base, nextRunAt: T0 - HOUR, ...over });

  it("a task past its time is due", () => {
    expect(isDue(task({}), T0)).toBe(true);
    expect(isDue(task({ nextRunAt: T0 }), T0)).toBe(true);
    expect(isDue(task({ nextRunAt: T0 + 1 }), T0)).toBe(false);
  });
  it("off, finished or waiting to retry is not due", () => {
    expect(isDue(task({ enabled: false }), T0)).toBe(false);
    expect(isDue(task({ nextRunAt: null }), T0)).toBe(false);
    expect(isDue(task({ retryAt: T0 + 1 }), T0)).toBe(false);
    expect(isDue(task({ retryAt: T0 }), T0)).toBe(true);
  });
  it("a run in progress is not due again, unless it began long ago and never ended", () => {
    expect(isDue(task({ runningSince: T0 - MIN }), T0)).toBe(false);
    expect(isDue(task({ runningSince: T0 - STALE_RUN_MS }), T0)).toBe(true);
  });
  it("lists the longest waiting first", () => {
    const a = task({ id: "a", nextRunAt: T0 - MIN });
    const b = task({ id: "b", nextRunAt: T0 - 3 * HOUR });
    const c = task({ id: "c", nextRunAt: T0 + HOUR });
    expect(dueTasks([a, c, b], T0).map((t) => t.id)).toEqual(["b", "a"]);
  });
});

describe("catching up", () => {
  it("a daily task missed for three days runs once, then waits for tomorrow", () => {
    const missed = { ...base, nextRunAt: at(NY, 2026, 5, 7, 8, 0) };
    const now = at(NY, 2026, 5, 10, 12, 0);
    expect(dueTasks([missed], now)).toHaveLength(1);
    const after = finishRun(started(missed, now), { status: "ok", chatId: "c" }, now, NY);
    expect(wall(after.nextRunAt, NY)).toBe("2026-05-11 08:00");
    expect(dueTasks([after], now)).toEqual([]);
    expect(dueTasks([after], now + 3 * DAY)).toHaveLength(1);
  });
  it("a weekly task missed for a month runs once", () => {
    const weekly: Task = {
      ...base,
      schedule: { kind: "weekly", time: "09:00", days: [1] },
      nextRunAt: at(NY, 2026, 5, 4, 9, 0),
    };
    const now = at(NY, 2026, 6, 3, 12, 0);
    const after = finishRun(weekly, { status: "ok" }, now, NY);
    expect(wall(after.nextRunAt, NY)).toBe("2026-06-08 09:00");
  });
  it("a one-time task that ran is done and off", () => {
    const once: Task = { ...base, schedule: { kind: "once", at: T0 - HOUR }, nextRunAt: T0 - HOUR };
    const after = finishRun(once, { status: "ok", chatId: "c" }, T0, NY);
    expect(after).toMatchObject({
      nextRunAt: null,
      enabled: false,
      lastStatus: "ok",
      lastChatId: "c",
      lastRunAt: T0,
    });
    expect(dueTasks([after], T0 + DAY)).toEqual([]);
    expect(describeNext(after, T0)).toBe("Done");
  });
});

describe("what a run leaves", () => {
  const due: Task = { ...base, nextRunAt: T0 - HOUR };

  it("a good run records its time, status and chat, and clears an old error", () => {
    const failedBefore = { ...due, lastError: "old", retryAt: 1, attempts: 2, runningSince: T0 - MIN };
    const t = finishRun(failedBefore, { status: "ok", chatId: "c1" }, T0, NY);
    expect(t).toMatchObject({ lastRunAt: T0, lastStatus: "ok", lastChatId: "c1" });
    expect(t.lastError).toBeUndefined();
    expect(t.retryAt).toBeUndefined();
    expect(t.attempts).toBeUndefined();
    expect(t.runningSince).toBeUndefined();
  });
  it("a failed run keeps its error and the chat that shows it, and moves on", () => {
    const t = finishRun(due, { status: "failed", error: "model gone", chatId: "c2" }, T0, NY);
    expect(t).toMatchObject({ lastStatus: "failed", lastError: "model gone", lastChatId: "c2" });
    expect(wall(t.nextRunAt, NY)).toBe("2026-05-11 08:00");
  });
  it("an unreachable server loses nothing: the task stays due and is retried later, with growing waits", () => {
    let t = finishRun(started(due, T0), { status: "unreachable" }, T0, NY);
    expect(t).toMatchObject({ lastStatus: "unreachable", lastError: "server not reachable", attempts: 1 });
    expect(t.nextRunAt).toBe(due.nextRunAt);
    expect(t.enabled).toBe(true);
    expect(t.retryAt).toBe(T0 + RETRY_MS);
    expect(t.runningSince).toBeUndefined();
    expect(isDue(t, T0 + RETRY_MS - 1)).toBe(false);
    expect(isDue(t, T0 + RETRY_MS)).toBe(true);
    t = finishRun(t, { status: "unreachable" }, T0 + RETRY_MS, NY);
    expect(t.retryAt).toBe(T0 + RETRY_MS + 2 * RETRY_MS);
    for (let i = 0; i < 10; i++) t = finishRun(t, { status: "unreachable" }, T0, NY);
    expect(t.retryAt).toBe(T0 + RETRY_CAP_MS);
  });
  it("an unreachable one-time task stays on until it can run", () => {
    const once: Task = { ...base, schedule: { kind: "once", at: T0 - HOUR }, nextRunAt: T0 - HOUR };
    const t = finishRun(once, { status: "unreachable" }, T0, NY);
    expect(t.enabled).toBe(true);
    expect(t.nextRunAt).toBe(T0 - HOUR);
  });
  it("Run now leaves the schedule alone", () => {
    const next = T0 + 5 * HOUR;
    const t = finishManualRun(
      { ...base, nextRunAt: next, runningSince: T0 },
      { status: "ok", chatId: "c" },
      T0,
    );
    expect(t).toMatchObject({ nextRunAt: next, lastStatus: "ok", lastRunAt: T0, lastChatId: "c" });
    expect(t.runningSince).toBeUndefined();
    const unreachable = finishManualRun(t, { status: "unreachable" }, T0 + 1);
    expect(unreachable).toMatchObject({
      lastStatus: "unreachable",
      lastError: "server not reachable",
      lastRunAt: T0,
    });
    expect(unreachable.nextRunAt).toBe(next);
  });
});

describe("words", () => {
  it("describes schedules", () => {
    expect(describeSchedule({ kind: "daily", time: "08:00" }, "en-US")).toBe("Every day at 8:00 AM");
    expect(describeSchedule({ kind: "weekly", time: "18:30", days: [3, 1] }, "en-US")).toBe(
      "Mon, Wed at 6:30 PM",
    );
    expect(describeSchedule({ kind: "once", at: new Date(2026, 11, 7, 8, 0).getTime() }, "en-US")).toBe(
      "Once, Dec 7, 8:00 AM",
    );
  });
  it("describes the next run", () => {
    const now = new Date(2026, 5, 10, 12, 0).getTime();
    expect(describeNext({ ...base, nextRunAt: new Date(2026, 5, 10, 18, 0).getTime() }, now, "en-US")).toBe(
      "Today, 6:00 PM",
    );
    expect(describeNext({ ...base, nextRunAt: new Date(2026, 5, 12, 8, 0).getTime() }, now, "en-US")).toBe(
      "Fri, Jun 12, 8:00 AM",
    );
    expect(describeNext({ ...base, nextRunAt: now - 1 }, now, "en-US")).toBe("Due now");
    expect(describeNext({ ...base, nextRunAt: now - 1, retryAt: now + 1 }, now, "en-US")).toBe(
      "Waiting for the server",
    );
    expect(describeNext({ ...base, nextRunAt: null }, now)).toBe("Off");
  });
});
