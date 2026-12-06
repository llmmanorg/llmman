import {
  buildSchedule,
  dateText,
  dateTextAfter,
  defaultFields,
  fieldsOf,
  parseDate,
  suggestTitle,
} from "@/lib/tasks/form";

const now = new Date(2026, 11, 6, 15, 30).getTime();

it("reads real calendar dates only", () => {
  expect(parseDate("2026-12-07")).toEqual({ y: 2026, m: 12, d: 7 });
  expect(parseDate(" 2028-2-29 ")).toEqual({ y: 2028, m: 2, d: 29 });
  for (const bad of ["2026-02-30", "2027-02-29", "2026-13-01", "26-1-1", "tomorrow", ""])
    expect(parseDate(bad)).toBeNull();
});

it("writes local dates, and the day after", () => {
  expect(dateText(now)).toBe("2026-12-06");
  expect(dateTextAfter(now, 1)).toBe("2026-12-07");
  expect(dateTextAfter(new Date(2026, 11, 31, 23, 0).getTime(), 1)).toBe("2027-01-01");
});

it("starts a new task tomorrow at eight, daily", () => {
  expect(defaultFields(now)).toMatchObject({ kind: "daily", date: "2026-12-07", time: "08:00" });
});

describe("buildSchedule", () => {
  const f = { kind: "daily" as const, date: "2026-12-07", time: "8:05", days: [3, 1, 3] };
  it("makes a daily schedule with a normal time", () => {
    expect(buildSchedule(f, now)).toEqual({ ok: true, schedule: { kind: "daily", time: "08:05" } });
  });
  it("makes a weekly schedule with sorted, distinct days", () => {
    expect(buildSchedule({ ...f, kind: "weekly" }, now)).toEqual({
      ok: true,
      schedule: { kind: "weekly", time: "08:05", days: [1, 3] },
    });
  });
  it("makes a one-time schedule at the local date and time", () => {
    const r = buildSchedule({ ...f, kind: "once" }, now);
    expect(r).toEqual({ ok: true, schedule: { kind: "once", at: new Date(2026, 11, 7, 8, 5).getTime() } });
  });
  it("says what is wrong", () => {
    expect(buildSchedule({ ...f, time: "25:00" }, now)).toMatchObject({
      ok: false,
      error: expect.stringContaining("hours and minutes"),
    });
    expect(buildSchedule({ ...f, kind: "once", date: "soon" }, now)).toMatchObject({
      ok: false,
      error: expect.stringContaining("year-month-day"),
    });
    expect(buildSchedule({ ...f, kind: "once", date: "2026-12-06", time: "09:00" }, now)).toMatchObject({
      ok: false,
      error: expect.stringContaining("future"),
    });
    expect(buildSchedule({ ...f, kind: "weekly", days: [] }, now)).toMatchObject({
      ok: false,
      error: expect.stringContaining("day"),
    });
  });
  it("round-trips through the fields", () => {
    const once = { kind: "once" as const, at: new Date(2026, 11, 7, 8, 5).getTime() };
    expect(fieldsOf(once, now)).toMatchObject({ kind: "once", date: "2026-12-07", time: "08:05" });
    const r = buildSchedule(fieldsOf(once, now), now);
    expect(r).toEqual({ ok: true, schedule: once });
    expect(fieldsOf({ kind: "weekly", time: "18:30", days: [2] }, now)).toMatchObject({
      kind: "weekly",
      time: "18:30",
      days: [2],
    });
  });
});

describe("suggestTitle", () => {
  it("takes the first words, capitalised, without trailing punctuation", () => {
    expect(suggestTitle("summarize the top tech news, then list three links")).toBe(
      "Summarize the top tech news, then",
    );
    expect(suggestTitle("  Water the plants!  ")).toBe("Water the plants");
    expect(suggestTitle("Check the build:\nand tell me")).toBe("Check the build: and tell me");
  });
  it("stays short, even with long words", () => {
    expect(suggestTitle("Give me an overview of internationalization and localization")).toBe(
      "Give me an overview of",
    );
    expect(suggestTitle("x".repeat(100))).toHaveLength(40);
  });
  it("is empty for an empty prompt", () => {
    expect(suggestTitle("   ")).toBe("");
  });
});
