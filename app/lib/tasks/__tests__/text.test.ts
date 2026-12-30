import { routeFor } from "@/lib/tasks/route";
import { dateLabel, previewOf, runTitle } from "@/lib/tasks/text";

it("titles a run '<task> · <date>'", () => {
  const date = new Date(2026, 11, 7, 8, 0);
  const at = date.getTime();
  const monthDay = { month: "short", day: "numeric" } as const;
  expect(runTitle({ title: "Morning news" }, at, at)).toBe(`Morning news · ${dateLabel(at, at)}`);
  // The label is in the system's language, so don't expect English here.
  expect(dateLabel(at, at)).toBe(date.toLocaleDateString(undefined, monthDay));
  expect(dateLabel(at, new Date(2027, 0, 1).getTime())).toBe(
    date.toLocaleDateString(undefined, { ...monthDay, year: "numeric" }),
  );
});

it("previews a reply as one plain line, cut with an ellipsis", () => {
  expect(previewOf("# Headlines\n\n- **One** thing\n- Another")).toBe("Headlines. One thing. Another.");
  const long = previewOf("word ".repeat(100), 20);
  expect(long.length).toBeLessThanOrEqual(20);
  expect(long.endsWith("…")).toBe(true);
});

it("opens the result chat or the Tasks page from a notification", () => {
  expect(routeFor({ chatId: "abc-1" })).toBe("/c/abc-1");
  expect(routeFor({ tasks: true, taskId: "x" })).toBe("/tasks");
  expect(routeFor({ chatId: "" })).toBeNull();
  expect(routeFor({})).toBeNull();
  expect(routeFor(undefined)).toBeNull();
});
