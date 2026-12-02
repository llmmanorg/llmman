import { ago, deviceSeen } from "../relativeTime";

const now = new Date(2026, 9, 15, 15, 0, 0).getTime();
const at = (d: number, h: number, m = 0) => new Date(2026, 9, d, h, m).toISOString();

test.each([
  [at(15, 14, 59), "1 min ago"],
  [at(15, 15, 0), "just now"],
  [at(15, 12, 0), "3 h ago"],
  [at(14, 22, 0), "yesterday"],
  [at(12, 9, 0), "3 days ago"],
  [at(1, 9, 0), "on Oct 1"],
  [new Date(2025, 0, 2).toISOString(), "on Jan 2, 2025"],
  ["nonsense", ""],
])("%s", (iso, text) => {
  expect(ago(iso, now)).toBe(text);
});

test("a paired device reads as when it paired and was last active", () => {
  expect(deviceSeen(at(14, 20), at(15, 14, 58), now)).toBe("Paired yesterday · active 2 min ago");
  expect(deviceSeen(at(15, 14, 30), null, now)).toBe("Paired 30 min ago");
});
