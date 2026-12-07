import { routeFor } from "@/lib/tasks/route";
import { dateLabel, previewOf, runTitle } from "@/lib/tasks/text";

it("titles a run '<task> · <date>'", () => {
  const at = new Date(2026, 11, 7, 8, 0).getTime();
  expect(runTitle({ title: "Morning news" }, at, at)).toBe(`Morning news · ${dateLabel(at, at)}`);
  expect(dateLabel(at, at)).toMatch(/Dec/);
  expect(dateLabel(at, new Date(2027, 0, 1).getTime())).toMatch(/2026/);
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
