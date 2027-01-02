import { columnWidths, isSafeUrl, MAX_DEPTH, parseInline, parseMarkdown, type Block } from "../markdown";

const types = (blocks: Block[]) => blocks.map((b) => b.type);

describe("blocks", () => {
  it("splits paragraphs, headings, rules, quotes, code and tables", () => {
    const src = [
      "# Title",
      "",
      "Para one",
      "still para",
      "",
      "---",
      "> quoted",
      "lazy",
      "",
      "```js",
      "const a = 1;",
      "```",
      "| a | b |",
      "|:--|--:|",
      "| 1 | 2 \\| 3 |",
    ].join("\n");
    const blocks = parseMarkdown(src);
    expect(types(blocks)).toEqual(["heading", "paragraph", "hr", "quote", "code", "table"]);
    expect(blocks[1]).toMatchObject({ text: "Para one\nstill para" });
    expect(blocks[3]).toMatchObject({ children: [{ type: "paragraph", text: "quoted\nlazy" }] });
    expect(blocks[4]).toMatchObject({ lang: "js", text: "const a = 1;" });
    expect(blocks[5]).toMatchObject({
      header: ["a", "b"],
      aligns: ["left", "right"],
      rows: [["1", "2 | 3"]],
    });
  });

  it("keeps an unclosed fence open to the end (streaming)", () => {
    const blocks = parseMarkdown("text\n```py\nprint(1)\n");
    expect(blocks[1]).toMatchObject({ type: "code", lang: "py", text: "print(1)\n" });
  });

  it("nests lists by indent and keeps ordered starts", () => {
    const blocks = parseMarkdown("3. three\n4. four\n   - sub a\n   - sub b\n\nafter");
    expect(blocks[0]).toMatchObject({ type: "list", ordered: true, start: 3 });
    const list = blocks[0] as Extract<Block, { type: "list" }>;
    expect(list.items).toHaveLength(2);
    expect(types(list.items[1]!)).toEqual(["paragraph", "list"]);
    expect(blocks[1]).toMatchObject({ type: "paragraph", text: "after" });
  });

  it("reads task list markers into checked states, leaving other markers alone", () => {
    const source = "- [x] done\n- [ ] open\n- plain\n  - [X] nested ticked\n- [link](https://e.com)";
    const list = parseMarkdown(source)[0] as Extract<Block, { type: "list" }>;
    expect(list.checked).toEqual([true, false, null, null]);
    expect((list.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("done");
    expect((list.items[1]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("open");
    // The nested list reads its own markers.
    const nested = list.items[2]![1] as Extract<Block, { type: "list" }>;
    expect(nested.checked).toEqual([true]);
    expect((nested.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("nested ticked");
    // `[link](...)` is a link, not a marker.
    expect((list.items[3]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("[link](https://e.com)");
    // Ordered lists keep their numbers and still read tasks.
    const ordered = parseMarkdown("1. [ ] one\n2. [x] two")[0] as Extract<Block, { type: "list" }>;
    expect(ordered.checked).toEqual([false, true]);
  });

  it("takes a tab or the end of the item after a task marker", () => {
    const list = parseMarkdown("- [x]\n- [ ]\ttwo\n- [ ]x not a marker")[0] as Extract<
      Block,
      { type: "list" }
    >;
    expect(list.checked).toEqual([true, false, null]);
    expect((list.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("");
    expect((list.items[1]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("two");
    expect((list.items[2]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("[ ]x not a marker");
  });

  it("keeps block reading out of a task marker's stripped text", () => {
    // The marker lives inside the item's paragraph, so what follows it stays
    // text rather than becoming a rule or a nested list (issue #1436 review).
    const rule = parseMarkdown("- [ ] ---")[0] as Extract<Block, { type: "list" }>;
    expect(rule.checked).toEqual([false]);
    expect((rule.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("---");
    const num = parseMarkdown("- [x] 1. call support")[0] as Extract<Block, { type: "list" }>;
    expect(num.checked).toEqual([true]);
    expect(types(num.items[0]!)).toEqual(["paragraph"]);
    expect((num.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("1. call support");
    for (const source of ["- [x] \ncontinues here", "- [x]\ncontinues here", "- [x]\n  continues here"]) {
      const lone = parseMarkdown(source)[0] as Extract<Block, { type: "list" }>;
      expect(lone.checked).toEqual([true]);
      expect(lone.items).toHaveLength(1);
      expect((lone.items[0]![0] as Extract<Block, { type: "paragraph" }>).text).toBe("continues here");
    }
  });

  it("gives each block its raw source so unchanged blocks can be reused", () => {
    const a = parseMarkdown("one\n\ntwo");
    const b = parseMarkdown("one\n\ntwo and more");
    expect(a[0]!.raw).toBe(b[0]!.raw);
    expect(a[1]!.raw).not.toBe(b[1]!.raw);
  });

  it("drops paragraph lines' leading spaces, as the web UI's <p> does", () => {
    expect(parseMarkdown("  one\n   two")[0]).toMatchObject({ type: "paragraph", text: "one\ntwo" });
  });

  it("treats raw HTML as text", () => {
    expect(parseMarkdown("<script>alert(1)</script>")).toEqual([
      { type: "paragraph", text: "<script>alert(1)</script>", raw: "<script>alert(1)</script>" },
    ]);
  });
});

describe("column widths", () => {
  it("uses the longest cell, with a minimum and maximum", () => {
    expect(columnWidths(["a", "b", "c"], [["short", "x".repeat(12), "y".repeat(50)]])).toEqual([
      90, 112, 260,
    ]);
  });

  it("measures visible inline text rather than markdown syntax or link destinations", () => {
    expect(columnWidths(["A"], [["[**abcdefghijkl**](https://example.com/" + "z".repeat(80) + ")"]])).toEqual(
      [112],
    );
  });

  it("counts full-width characters in headings, body text and inline code as two", () => {
    expect(
      columnWidths(["中文表格測試", "B", "C"], [["short", "`こんにちは世界`", "안녕하세요世界"]]),
    ).toEqual([112, 128, 128]);
  });

  it("keeps half-width text narrow and clamps long full-width cells", () => {
    expect(columnWidths(["A", "B", "C"], [["ｶ".repeat(12), "Ａ".repeat(20), "漢".repeat(12)]])).toEqual([
      112, 260, 208,
    ]);
  });

  it("handles short and extra cells without changing the number of columns", () => {
    expect(columnWidths(["A", "B"], [["short"], ["", "", "x".repeat(100)]])).toEqual([90, 90]);
  });
});

describe("inline", () => {
  it("parses emphasis, code and line breaks", () => {
    expect(parseInline("**b** *i* ~~s~~ `c`\nx")).toEqual([
      { type: "strong", children: [{ type: "text", text: "b" }] },
      { type: "text", text: " " },
      { type: "em", children: [{ type: "text", text: "i" }] },
      { type: "text", text: " " },
      { type: "del", children: [{ type: "text", text: "s" }] },
      { type: "text", text: " " },
      { type: "code", text: "c" },
      { type: "br" },
      { type: "text", text: "x" },
    ]);
  });

  it("leaves snake_case and lone markers alone", () => {
    expect(parseInline("a_b_c 2 * 3")).toEqual([{ type: "text", text: "a_b_c 2 * 3" }]);
  });

  it("shows <br> as a line break", () => {
    const broken = [{ type: "text", text: "a" }, { type: "br" }, { type: "text", text: "b" }];
    for (const src of ["a<br>b", "a<br/>b", "a<BR />b"]) expect(parseInline(src)).toEqual(broken);
    expect(parseInline("**a<br>b**")).toEqual([{ type: "strong", children: broken }]);
    const [table] = parseMarkdown("| x |\n|---|\n| a<br>b |") as Extract<Block, { type: "table" }>[];
    expect(parseInline(table!.rows[0]![0]!)).toEqual(broken);
    // An address after a break is a link, as at the start of a line.
    expect(parseInline("a<br>https://e.com/b").at(-1)).toMatchObject({
      type: "link",
      url: "https://e.com/b",
    });
  });

  it("shows common entities as their character, once", () => {
    expect(parseInline("a&nbsp;b &quot;c&quot; &#39;d&#39;")).toEqual([
      { type: "text", text: "a\u00a0b \"c\" 'd'" },
    ]);
    // The result is only text: no tag, no emphasis and no second entity.
    expect(parseInline("&lt;b&gt;")).toEqual([{ type: "text", text: "<b>" }]);
    expect(parseInline("&lt;br&gt; &amp;lt;")).toEqual([{ type: "text", text: "<br> &lt;" }]);
  });

  it("ends an address at an entity for a space or angle bracket", () => {
    for (const [src, rest] of [
      ["https://e.com/a&nbsp;for b", "\u00a0for b"],
      ["https://e.com/a&gt; b", "> b"],
    ] as const) {
      expect(parseInline(src)).toEqual([
        expect.objectContaining({ type: "link", url: "https://e.com/a" }),
        { type: "text", text: rest },
      ]);
    }
    expect(parseInline("https://e.com/?a=1&b=2")).toEqual([
      expect.objectContaining({ type: "link", url: "https://e.com/?a=1&b=2" }),
    ]);
  });

  it("starts an address after an entity for a space or opening bracket", () => {
    for (const [src, before, after] of [
      ["a&nbsp;https://e.com", "a\u00a0", ""],
      ["&lt;https://e.com&gt;", "<", ">"],
    ] as const) {
      expect(parseInline(src)).toEqual([
        { type: "text", text: before },
        expect.objectContaining({ type: "link", url: "https://e.com" }),
        ...(after ? [{ type: "text", text: after }] : []),
      ]);
    }
    expect(parseInline("a&amp;https://e.com")).toEqual([{ type: "text", text: "a&https://e.com" }]);
  });

  it("decodes entities in an address, its title and an image's label", () => {
    const url = "https://e.com/?a=1&b=2";
    for (const src of [
      "https://e.com/?a=1&amp;b=2",
      "<https://e.com/?a=1&amp;b=2>",
      "[x](https://e.com/?a=1&amp;b=2)",
      "[x](<https://e.com/?a=1&amp;b=2>)",
      "![x](https://e.com/?a=1&amp;b=2)",
    ]) {
      expect(parseInline(src)).toEqual([expect.objectContaining({ type: "link", url })]);
    }
    expect(parseInline("https://e.com/?a=1&amp;b=2")).toEqual([
      expect.objectContaining({ children: [{ type: "text", text: url }] }),
    ]);
    expect(parseInline('[x](https://e.com/\\&amp;q?a=1\\&b=2 "\\&lt;")')).toEqual([
      expect.objectContaining({ url: "https://e.com/&amp;q?a=1&b=2", title: "&lt;" }),
    ]);
    for (const [src, url] of [
      ["[x](https://e.com/?q=&amp\\;b=2)", "https://e.com/?q=&amp;b=2"],
      ["[x](https://e.com/?q=&\\#39;)", "https://e.com/?q=&#39;"],
      ["[x](https://e.com/?q=1&b=2&copy;)", "https://e.com/?q=1&b=2&copy;"],
      ["https://e.com/?a=1\\&amp;b=2", "https://e.com/?a=1\\&amp;b=2"],
      ["<https://e.com/?a=1\\&amp;b=2>", "https://e.com/?a=1\\&b=2"],
    ] as const) {
      expect(parseInline(src)).toEqual([expect.objectContaining({ type: "link", url })]);
    }
    expect(parseInline('![R&amp;D](https://e.com "a &quot;b&quot;")')).toEqual([
      expect.objectContaining({ title: 'a "b"', children: [{ type: "text", text: "Image: R&D" }] }),
    ]);
    // Once only, and never into an address the app may not open.
    expect(parseInline("[x](https://e.com/?a=&amp;lt;)")).toEqual([
      expect.objectContaining({ url: "https://e.com/?a=&lt;" }),
    ]);
    expect(parseInline("[x](data:text/html,&lt;b&gt;)")).toEqual([{ type: "text", text: "x" }]);
  });

  it("leaves an entity after an address to the sentence", () => {
    for (const [src, rest] of [
      ["https://e.com/a&quot;", '"'],
      ["https://e.com/a&#39;.", "'."],
      ["https://e.com/a&amp; b", "& b"],
    ] as const) {
      expect(parseInline(src)).toEqual([
        expect.objectContaining({ type: "link", url: "https://e.com/a" }),
        { type: "text", text: rest },
      ]);
    }
  });

  it("leaves other HTML and code as written", () => {
    for (const src of ["<b>x</b>", "<br", "<brx>", "<br class=x>", "&copy; &amp", "R&D"]) {
      expect(parseInline(src)).toEqual([{ type: "text", text: src }]);
    }
    expect(parseInline("`<br>&lt;`")).toEqual([{ type: "code", text: "<br>&lt;" }]);
    expect(parseMarkdown("```\n<br>&lt;\n```")[0]).toMatchObject({ type: "code", text: "<br>&lt;" });
  });

  it("makes links and autolinks", () => {
    expect(parseInline('[site](https://e.com "T") and https://x.org/a.')).toEqual([
      {
        type: "link",
        url: "https://e.com",
        title: "T",
        image: false,
        children: [{ type: "text", text: "site" }],
      },
      { type: "text", text: " and " },
      {
        type: "link",
        url: "https://x.org/a",
        title: "",
        image: false,
        children: [{ type: "text", text: "https://x.org/a" }],
      },
      { type: "text", text: "." },
    ]);

    const link = (url: string) => ({
      type: "link",
      url,
      title: "",
      image: false,
      children: [{ type: "text", text: url }],
    });
    expect(parseInline("https://e.com/a_(b)")).toEqual([link("https://e.com/a_(b)")]);
    expect(parseInline("(see https://e.com/a)")).toEqual([
      { type: "text", text: "(see " },
      link("https://e.com/a"),
      { type: "text", text: ")" },
    ]);
    expect(parseInline("(https://e.com/a_(b)).")).toEqual([
      { type: "text", text: "(" },
      link("https://e.com/a_(b)"),
      { type: "text", text: ")." },
    ]);
    expect(parseInline("<https://e.com/a>")).toEqual([link("https://e.com/a")]);
    expect(parseInline('See <details> <https://e.com/a_(b(c))>, https://e.com/x.)"')).toEqual([
      { type: "text", text: "See <details> " },
      link("https://e.com/a_(b(c))"),
      { type: "text", text: ", " },
      link("https://e.com/x"),
      { type: "text", text: '.)"' },
    ]);
    expect(parseInline("<https://e.com/search?q=hello!>")).toEqual([link("https://e.com/search?q=hello!")]);
    expect(parseInline("<https://e.com/a)>")).toEqual([link("https://e.com/a)")]);
    expect(parseInline("(https://e.com/a)—next")).toEqual([
      { type: "text", text: "(" },
      link("https://e.com/a"),
      { type: "text", text: ")—next" },
    ]);
    expect(parseInline("(https://e.com/a),(https://e.com/b)")).toEqual([
      { type: "text", text: "(" },
      link("https://e.com/a"),
      { type: "text", text: "),(" },
      link("https://e.com/b"),
      { type: "text", text: ")" },
    ]);
    const empty = "<https://> http://... https://))";
    expect(parseInline(empty)).toEqual([{ type: "text", text: empty }]);
  });

  it("turns images into links and never into image nodes", () => {
    expect(parseInline("![cat](https://e.com/cat.png)")).toEqual([
      {
        type: "link",
        url: "https://e.com/cat.png",
        title: "",
        image: true,
        children: [{ type: "text", text: "Image: cat" }],
      },
    ]);
  });

  it("drops unsafe link schemes, keeping the label as text", () => {
    expect(parseInline("[click](javascript:alert(1)) [f](file:///etc/passwd)")).toEqual([
      { type: "text", text: "click" },
      { type: "text", text: " " },
      { type: "text", text: "f" },
    ]);
    expect(isSafeUrl("mailto:a@b.c")).toBe(true);
    expect(isSafeUrl("data:text/html,x")).toBe(false);
  });

  it("stays fast on pathological input", () => {
    const start = Date.now();
    parseInline("[".repeat(20000) + "*_~".repeat(5000));
    parseInline("https://e.com/a_(b)" + ")".repeat(20000));
    parseInline("(https://e.com/a),".repeat(2000));
    expect(Date.now() - start).toBeLessThan(2000);
  });
});

describe("nesting", () => {
  /** How deep quotes and lists go in `blocks`. */
  const depth = (blocks: Block[]): number =>
    Math.max(
      0,
      ...blocks.map((b) =>
        b.type === "quote"
          ? 1 + depth(b.children)
          : b.type === "list"
            ? 1 + Math.max(0, ...b.items.map(depth))
            : 0,
      ),
    );

  it.each([
    ["quotes", ">".repeat(3000) + " deep"],
    ["lists", Array.from({ length: 3000 }, (_, i) => " ".repeat(i * 2) + "- deep").join("\n")],
  ])("stops at MAX_DEPTH for thousands of nested %s, keeping the rest as text", (_, source) => {
    const blocks = parseMarkdown(source);
    expect(depth(blocks)).toBe(MAX_DEPTH + 1);
    expect(JSON.stringify(blocks)).toContain("deep");
  });
});
