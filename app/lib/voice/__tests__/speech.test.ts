import { speechText, SpeechStream } from "@/lib/voice/speech";

describe("speechText", () => {
  it("reads the words, not the markdown", () => {
    expect(speechText("This is **bold**, *italic*, `code` and [a link](https://example.com/x).")).toBe(
      "This is bold, italic, code and a link.",
    );
  });

  it("leaves out code blocks, rules and images", () => {
    expect(
      speechText("Run this:\n\n```sh\nrm -rf /\n```\n\n---\n\nThen ![chart](https://x/y.png) done."),
    ).toBe("Run this:\nThen done.");
  });

  it("gives headings and list items a stop, so the voice pauses", () => {
    expect(speechText("# Title\n\n- one\n- two\n\n1. first\n2. second")).toBe(
      "Title.\none.\ntwo.\nfirst.\nsecond.",
    );
  });

  it("reads a table's rows", () => {
    expect(speechText("| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |")).toBe("1, 2.\n3, 4.");
  });

  it("drops emoji and extra blanks", () => {
    expect(speechText("Great 🎉   idea 👍")).toBe("Great idea");
  });

  it("reads quotes and nested lists", () => {
    expect(speechText("> quoted words\n\n- a\n  - b")).toContain("quoted words");
    expect(speechText("- a\n  - b")).toContain("a b.");
  });

  it("is empty for nothing to say", () => {
    expect(speechText("")).toBe("");
    expect(speechText("```\ncode only\n```")).toBe("");
  });
});

describe("SpeechStream", () => {
  const run = (pieces: string[]) => {
    const s = new SpeechStream();
    const out = pieces.flatMap((p) => s.push(p));
    return [...out, ...s.flush()];
  };

  it("speaks a sentence as soon as it is complete, not at the end", () => {
    const s = new SpeechStream();
    expect(s.push("The capital of France is Paris")).toEqual([]);
    expect(s.push(". It sits on the Seine ")).toEqual(["The capital of France is Paris."]);
    expect(s.push("and is very old.")).toEqual([]);
    expect(s.flush()).toEqual(["It sits on the Seine and is very old."]);
  });

  it("does not split a number or an abbreviation", () => {
    expect(run(["Pi is about 3.14159 and e.g. 2.71 is e. Next one here is longer."])).toEqual([
      "Pi is about 3.14159 and e.g. 2.71 is e.",
      "Next one here is longer.",
    ]);
  });

  it("holds a short fragment for the next sentence", () => {
    expect(run(["Yes. That works for me, and here is why."])).toEqual([
      "Yes. That works for me, and here is why.",
    ]);
  });

  it("ends a sentence at a question or exclamation mark", () => {
    expect(run(["Is this the first sentence here? Yes it surely is, so there!"])).toEqual([
      "Is this the first sentence here?",
      "Yes it surely is, so there!",
    ]);
  });

  it("splits at paragraph breaks and list items", () => {
    expect(
      run([
        "# A heading line without stop\n\nThen a paragraph of text that goes on.\n- one item here\n- another item",
      ]),
    ).toEqual([
      "A heading line without stop.",
      "Then a paragraph of text that goes on.",
      "one item here.",
      "another item.",
    ]);
  });

  it("skips fenced code, even when the fence arrives in pieces", () => {
    expect(
      run([
        "Here is the code you asked for, enjoy it.\n``",
        "`py\nprint(1)\n",
        "```\nIt prints one when you run it.",
      ]),
    ).toEqual(["Here is the code you asked for, enjoy it.", "It prints one when you run it."]);
  });

  it("drops an unclosed fence at the end", () => {
    expect(run(["Before the code comes this sentence.\n```js\nlet x = 1;"])).toEqual([
      "Before the code comes this sentence.",
    ]);
  });

  it("cuts a very long run at a comma", () => {
    const long = `${"word ".repeat(30)}, ${"more ".repeat(20)}`;
    const out = run([long]);
    expect(out.length).toBeGreaterThan(1);
    expect(
      out
        .join(" ")
        .replace(/[,\s]+/g, " ")
        .trim(),
    ).toBe(long.replace(/[,\s]+/g, " ").trim());
  });

  it("strips markdown in each sentence", () => {
    expect(run(["This is **really** important to know. And `this` too, as well."])).toEqual([
      "This is really important to know.",
      "And this too, as well.",
    ]);
  });
});
