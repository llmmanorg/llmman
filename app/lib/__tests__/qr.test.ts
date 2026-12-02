import { QUIET, qrRuns } from "@/lib/qr";

test("a pairing URI encodes with a quiet zone and the three finder patterns", () => {
  const { size, rows } = qrRuns("llmman://pair?url=http%3A%2F%2F10.0.0.77%3A17470&code=GM5307Z3&name=studio");
  const n = size - 2 * QUIET;
  expect(rows).toHaveLength(n);
  expect(n % 4).toBe(1); // 21, 25, 29…: 17 + 4 × version
  // Each finder pattern's top row is seven dark modules.
  expect(rows[0]![0]).toEqual([QUIET, 7]);
  expect(rows[0]![rows[0]!.length - 1]).toEqual([QUIET + n - 7, 7]);
  expect(rows[n - 7]![0]).toEqual([QUIET, 7]);
  // Runs stay inside the code.
  for (const row of rows) for (const [x, len] of row) expect(x + len).toBeLessThanOrEqual(QUIET + n);
});
