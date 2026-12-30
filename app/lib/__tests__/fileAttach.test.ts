import { fitTextFiles, readTextFiles } from "@/lib/fileAttach";
import { MAX_FILES, MAX_READ_BYTES, MAX_TOTAL_CHARS } from "@/lib/files";

jest.mock("expo-document-picker", () => ({ getDocumentAsync: jest.fn() }));
jest.mock("expo-file-system", () => ({ File: class {} }));

const file = (name: string, text: string, extra = {}) => ({
  name,
  size: text.length,
  text: async () => text,
  ...extra,
});

it("reads text files, names the ones it will not take, and says why", async () => {
  const out = await readTextFiles([
    file("a.md", "# Hi"),
    file("b.pdf", "%PDF"),
    file("c.txt", "x", { size: MAX_READ_BYTES + 1 }),
    file("d.txt", "bin\u0000ary"),
    file("e.json", "{}"),
  ]);
  expect(out.files.map((f) => f.name)).toEqual(["a.md", "e.json"]);
  expect(out.problems).toEqual([
    "b.pdf is not a text file.",
    "c.txt is too big to attach.",
    "d.txt is not a text file.",
  ]);
});

it("stops at the most files a message holds, counting the ones already there", async () => {
  const have = Array.from({ length: MAX_FILES - 1 }, (_, i) => ({
    name: `h${i}.txt`,
    text: "x",
    bytes: 1,
    truncated: false,
  }));
  const out = await readTextFiles([file("a.txt", "a"), file("b.txt", "b")], have);
  expect(out.files.map((f) => f.name)).toEqual(["a.txt"]);
  expect(out.problems[0]).toMatch(/files fit/);
});

it("cuts a file to what the message has room for, and marks it", async () => {
  const have = [{ name: "big.txt", text: "x".repeat(119_990), bytes: 1, truncated: false }];
  const out = await readTextFiles([file("a.txt", "y".repeat(100))], have);
  expect(out.files[0]).toMatchObject({ truncated: true });
  expect(out.files[0]!.text).toHaveLength(10);
});

it("refuses a file when there is no room at all", async () => {
  const have = [{ name: "big.txt", text: "x".repeat(120_000), bytes: 1, truncated: false }];
  const out = await readTextFiles([file("a.txt", "y")], have);
  expect(out.files).toEqual([]);
  expect(out.problems[0]).toMatch(/did not fit/);
});

it("reports a file that cannot be read", async () => {
  const out = await readTextFiles([
    {
      name: "a.txt",
      text: async () => {
        throw new Error("denied");
      },
    },
  ]);
  expect(out.problems).toEqual(["denied"]);
});

it("reports a file that no longer fits after a concurrent selection fills the last slot", async () => {
  const picked = await readTextFiles([file("a.txt", "a"), file("b.txt", "b")]);
  const have = Array(MAX_FILES - 1).fill({ name: "prior.txt", text: "x", bytes: 1, truncated: false });
  const out = fitTextFiles(picked, have);
  expect(out.files).toEqual([picked.files[0]]);
  expect(out.problems).toEqual([expect.stringMatching(/files fit/)]);
});

it("shares the remaining characters across the selected files and preserves read errors", async () => {
  const picked = await readTextFiles([
    file("bad.pdf", ""),
    file("a.txt", "a"),
    file("b.txt", "bc"),
    file("c.txt", "d"),
  ]);
  const have = [{ name: "prior.txt", text: "x".repeat(MAX_TOTAL_CHARS - 2), bytes: 1, truncated: false }];
  const out = fitTextFiles(picked, have);
  expect(out.files).toEqual([picked.files[0], { name: "b.txt", text: "b", bytes: 2, truncated: true }]);
  expect(out.problems).toEqual([
    expect.stringMatching(/bad.pdf/),
    expect.stringMatching(/c.txt did not fit/),
  ]);
});
