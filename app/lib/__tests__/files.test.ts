import {
  fileBlock,
  isTextFile,
  languageOf,
  MAX_FILE_CHARS,
  MAX_TOTAL_CHARS,
  prepareFile,
  promptWithFiles,
  roomLeft,
  sizeLabel,
} from "@/lib/files";
import { historyFor } from "@/lib/chatStore";

describe("isTextFile", () => {
  it("takes text, markdown, data, code and logs by name or type", () => {
    for (const n of [
      "a.txt",
      "README.md",
      "data.JSON",
      "t.csv",
      "main.rs",
      "App.tsx",
      "x.log",
      "Dockerfile",
      "a.yml",
    ])
      expect(isTextFile(n)).toBe(true);
    expect(isTextFile("noext", "text/plain")).toBe(true);
    expect(isTextFile("x", "application/json")).toBe(true);
  });
  it("refuses documents, pictures and archives", () => {
    for (const n of ["a.pdf", "b.png", "c.zip", "d.docx", "e.exe"]) expect(isTextFile(n)).toBe(false);
    expect(isTextFile("a.pdf", "application/pdf")).toBe(false);
  });
});

it("names the fence's language from the file", () => {
  expect(languageOf("a/b/main.py")).toBe("python");
  expect(languageOf("notes.txt")).toBe("");
  expect(languageOf("Makefile")).toBe("makefile");
  expect(languageOf("what.unknown")).toBe("");
});

describe("prepareFile", () => {
  it("keeps a small file whole and drops a byte order mark", () => {
    expect(prepareFile("a.txt", "\uFEFFhello", 5)).toEqual({
      name: "a.txt",
      text: "hello",
      bytes: 5,
      truncated: false,
    });
  });
  it("cuts a long file and says so", () => {
    const f = prepareFile("big.txt", "x".repeat(MAX_FILE_CHARS + 10), 99999);
    expect(f.text).toHaveLength(MAX_FILE_CHARS);
    expect(f.truncated).toBe(true);
    expect(fileBlock(f)).toContain(
      `only its first ${MAX_FILE_CHARS.toLocaleString("en-US")} characters are shown`,
    );
  });
  it("cuts to the room the message has left", () => {
    expect(prepareFile("a.txt", "abcdefgh", 8, 3)).toMatchObject({ text: "abc", truncated: true });
  });
  it("refuses a binary", () => {
    expect(() => prepareFile("a.txt", "ab\u0000cd", 5)).toThrow("not a text file");
  });
  it("counts the room left across files", () => {
    const a = prepareFile("a.txt", "x".repeat(40_000), 40_000);
    expect(roomLeft([a, a, a])).toBe(MAX_TOTAL_CHARS - 120_000 < 0 ? 0 : MAX_TOTAL_CHARS - 120_000);
    expect(roomLeft([a])).toBe(MAX_TOTAL_CHARS - 40_000);
  });
});

describe("fileBlock", () => {
  it("is the name, then the text fenced with its language", () => {
    expect(fileBlock({ name: "a.py", text: "print(1)\n", bytes: 9, truncated: false })).toBe(
      "File: a.py\n```python\nprint(1)\n```",
    );
  });
  it("uses a fence the file cannot close", () => {
    const text = "Use ```js\ncode\n``` and ````";
    const block = fileBlock({ name: "a.md", text, bytes: 1, truncated: false });
    expect(block.startsWith("File: a.md\n`````markdown\n")).toBe(true);
    expect(block.endsWith("\n`````")).toBe(true);
  });
});

describe("promptWithFiles", () => {
  const f = { name: "a.txt", text: "hi", bytes: 2, truncated: false };
  it("puts the message first, then each file", () => {
    expect(promptWithFiles("Summarize this", [f, { ...f, name: "b.txt" }])).toBe(
      "Summarize this\n\nFile: a.txt\n```\nhi\n```\n\nFile: b.txt\n```\nhi\n```",
    );
  });
  it("is the message alone without files, and the files alone without a message", () => {
    expect(promptWithFiles("x", undefined)).toBe("x");
    expect(promptWithFiles("x", [])).toBe("x");
    expect(promptWithFiles("", [f])).toBe("File: a.txt\n```\nhi\n```");
  });
  it("goes to the model in the same user message", () => {
    const history = historyFor([{ role: "user", content: "Look", files: [f], at: 1 }]);
    expect(history).toEqual([{ role: "user", content: "Look\n\nFile: a.txt\n```\nhi\n```" }]);
  });
  it("rides with an image as the text part", () => {
    const history = historyFor([
      { role: "user", content: "Look", files: [f], images: ["data:image/png;base64,AA"], at: 1 },
    ]);
    expect((history[0]!.content as { type: string; text?: string }[])[0]).toEqual({
      type: "text",
      text: "Look\n\nFile: a.txt\n```\nhi\n```",
    });
  });
});

it("labels sizes", () => {
  expect(sizeLabel(12)).toBe("12 B");
  expect(sizeLabel(2048)).toBe("2 KB");
  expect(sizeLabel(3 * 1024 * 1024)).toBe("3.0 MB");
});
