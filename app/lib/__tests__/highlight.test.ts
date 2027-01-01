import { highlight, type Piece } from "../highlight";
import { dark, light } from "../theme";

const join = (pieces: Piece[]) => pieces.map((p) => p.text).join("");

/** The coloured pieces in order, without plain runs. */
const coloured = (text: string, lang: string) =>
  highlight(text, lang)
    .filter((p) => p.kind !== "plain")
    .map((p) => [p.kind, p.text]);

describe("highlight", () => {
  it("gives one plain piece for an unknown or missing language", () => {
    const source = "const a = 1; // looks like js";
    expect(highlight(source, "")).toEqual([{ text: source, kind: "plain" }]);
    expect(highlight(source, "not-a-language")).toEqual([{ text: source, kind: "plain" }]);
    expect(highlight("", "js")).toEqual([{ text: "", kind: "plain" }]);
  });

  it("treats prototype property names as unknown language labels", () => {
    const source = "const x = 1; // text";
    for (const lang of ["constructor", "__proto__", "toString", "hasOwnProperty", "valueOf"]) {
      const pieces = highlight(source, lang);
      expect(pieces).toEqual([{ text: source, kind: "plain" }]);
      expect(join(pieces)).toBe(source);
    }
  });

  it("always joins back to the exact input", () => {
    const sources = [
      'const s = "a\\"b"; // c',
      "def f():\n    return '''x\ny'''",
      "/* unterminated\ncomment",
      "let t = `a ${b}\n c`;",
      "'unclosed string\nnext line",
      '#!/bin/sh\necho "$HOME" # done',
      "fn f<'a>(x: &'a str) -> &'a str { \"ok\" }",
      "s := `raw\nfunc string`",
      "int main() { return 0x1F; /* end */ }",
      "0x 0b 0o .5 1.2e-3 123abc a1 _2 $9",
      "",
    ];
    const langs = ["python", "js", "ts", "json", "sh", "rs", "go", "cpp", "unknown", ""];
    for (const lang of langs) {
      for (const source of sources) {
        expect(join(highlight(source, lang))).toBe(source);
      }
    }
  });

  it("colours Python comments, strings, numbers and keywords", () => {
    const src = 'def greet(name):  # say hi\n    return "hi # not a comment" + str(42)\n';
    expect(coloured(src, "py")).toEqual([
      ["keyword", "def"],
      ["comment", "# say hi"],
      ["keyword", "return"],
      ["string", '"hi # not a comment"'],
      ["number", "42"],
    ]);

    const doc = '"""doc\nreturn def 1\n"""\nx = 0xFF + 3.14';
    expect(highlight(doc, "python").slice(0, 1)).toEqual([
      { text: '"""doc\nreturn def 1\n"""', kind: "string" },
    ]);
    expect(coloured(doc, "python")).toEqual([
      ["string", '"""doc\nreturn def 1\n"""'],
      ["number", "0xFF"],
      ["number", "3.14"],
    ]);
  });

  it("colours JavaScript and TypeScript, including templates", () => {
    const src = '// note\nconst x = 1; // end\nconst s = "const not keyword // no";';
    expect(coloured(src, "js")).toEqual([
      ["comment", "// note"],
      ["keyword", "const"],
      ["number", "1"],
      ["comment", "// end"],
      ["keyword", "const"],
      ["string", '"const not keyword // no"'],
    ]);

    const template = "let t = `line one\nreturn const ${x}`;";
    expect(highlight(template, "javascript")[0]).toEqual({ text: "let", kind: "keyword" });
    expect(highlight(template, "js").find((p) => p.kind === "string")).toEqual({
      text: "`line one\nreturn const ${x}`",
      kind: "string",
    });
    expect(highlight("interface A { x: number }", "ts")[0]).toEqual({
      text: "interface",
      kind: "keyword",
    });
    expect(coloured("interface A { x: number }", "ts")).toEqual([
      ["keyword", "interface"],
      ["keyword", "number"],
    ]);
  });

  it("colours JSON strings, numbers and literals without comments", () => {
    const src = '{\n  "key": "value // not a comment",\n  "n": 12.5,\n  "ok": true\n}';
    expect(coloured(src, "json")).toEqual([
      ["string", '"key"'],
      ["string", '"value // not a comment"'],
      ["string", '"n"'],
      ["number", "12.5"],
      ["string", '"ok"'],
      ["keyword", "true"],
    ]);
  });

  it("colours shell scripts, keeping quotes and comments apart", () => {
    const src = "#!/bin/bash\nif [ \"$HOME\" = \"/tmp/a#b\" ]; then\n  echo 'it''s' # done\nfi";
    expect(coloured(src, "sh")).toEqual([
      ["comment", "#!/bin/bash"],
      ["keyword", "if"],
      ["string", '"$HOME"'],
      ["string", '"/tmp/a#b"'],
      ["keyword", "then"],
      ["keyword", "echo"],
      ["string", "'it''s'"],
      ["comment", "# done"],
      ["keyword", "fi"],
    ]);
  });

  it("colours Rust, leaving lifetimes alone", () => {
    const src = "fn f<'a>(x: &'a str) -> &'a str { // hi\n    \"ok\" /* end */\n}";
    expect(coloured(src, "rs")).toEqual([
      ["keyword", "fn"],
      ["comment", "// hi"],
      ["string", '"ok"'],
      ["comment", "/* end */"],
    ]);
  });

  it("colours Go with raw strings over lines", () => {
    const src = "func main() {\n  s := `a\nfunc not keyword` // hi\n  return 1\n}";
    expect(coloured(src, "go")).toEqual([
      ["keyword", "func"],
      ["string", "`a\nfunc not keyword`"],
      ["comment", "// hi"],
      ["keyword", "return"],
      ["number", "1"],
    ]);
  });

  it("colours C and C++", () => {
    const src = 'int main() { // start\n  const char *s = "return // not";\n  return 0x1F; /* end */\n}';
    expect(coloured(src, "cpp")).toEqual([
      ["keyword", "int"],
      ["comment", "// start"],
      ["keyword", "const"],
      ["keyword", "char"],
      ["string", '"return // not"'],
      ["keyword", "return"],
      ["number", "0x1F"],
      ["comment", "/* end */"],
    ]);
    expect(coloured("class A { public: int x; };", "C++")).toEqual([
      ["keyword", "class"],
      ["keyword", "public"],
      ["keyword", "int"],
    ]);
  });

  it("accepts common short names and ignores case and spaces", () => {
    const cases: [string, string][] = [
      ["py", "def"],
      ["Python", "def"],
      [" js ", "const"],
      ["tsx", "interface"],
      ["json", "null"],
      ["bash", "fi"],
      ["rs", "fn"],
      ["golang", "func"],
      ["c", "int"],
      ["hpp", "return"],
    ];
    for (const [lang, word] of cases) {
      expect(highlight(`${word} x`, lang)[0]).toEqual({ text: word, kind: "keyword" });
    }
  });

  it("colours unfinished strings and comments while streaming", () => {
    expect(highlight('const s = "hel', "js").at(-1)).toEqual({ text: '"hel', kind: "string" });
    expect(highlight("/* still going", "js")).toEqual([{ text: "/* still going", kind: "comment" }]);
    expect(highlight("const a = 1; // tail", "js").at(-1)).toEqual({
      text: "// tail",
      kind: "comment",
    });
    expect(highlight("x = 'open\nreturn 1", "py")).toEqual([
      { text: "x = ", kind: "plain" },
      { text: "'open", kind: "string" },
      { text: "\n", kind: "plain" },
      { text: "return", kind: "keyword" },
      { text: " ", kind: "plain" },
      { text: "1", kind: "number" },
    ]);
    expect(highlight('echo "a # b', "sh")).toEqual([
      { text: "echo", kind: "keyword" },
      { text: " ", kind: "plain" },
      { text: '"a # b', kind: "string" },
    ]);
    // Python's triple quote spans lines and stays a string to the end while streaming.
    expect(highlight('"""start\nreturn 1', "py")).toEqual([{ text: '"""start\nreturn 1', kind: "string" }]);
  });

  it("does not colour keywords or numbers inside identifiers", () => {
    expect(highlight("my_class = 1", "py")).toEqual([
      { text: "my_class = ", kind: "plain" },
      { text: "1", kind: "number" },
    ]);
    expect(highlight("my_const x1 abc123", "js")).toEqual([{ text: "my_const x1 abc123", kind: "plain" }]);
    expect(highlight("my_fn", "rs")).toEqual([{ text: "my_fn", kind: "plain" }]);
    expect(highlight("foo_return", "py")).toEqual([{ text: "foo_return", kind: "plain" }]);
    expect(highlight("abc123", "py")).toEqual([{ text: "abc123", kind: "plain" }]);
    expect(highlight("const x1 = 42", "js")).toEqual([
      { text: "const", kind: "keyword" },
      { text: " x1 = ", kind: "plain" },
      { text: "42", kind: "number" },
    ]);
  });

  it("lets shell strings span lines", () => {
    const single = "echo 'line one\n# not a comment\nline three' && echo done";
    expect(coloured(single, "sh")).toEqual([
      ["keyword", "echo"],
      ["string", "'line one\n# not a comment\nline three'"],
      ["keyword", "echo"],
      ["keyword", "done"],
    ]);
    expect(join(highlight(single, "sh"))).toBe(single);

    const double = 'echo "line one\n# not a comment\nline three"; echo done';
    expect(coloured(double, "bash")).toEqual([
      ["keyword", "echo"],
      ["string", '"line one\n# not a comment\nline three"'],
      ["keyword", "echo"],
      ["keyword", "done"],
    ]);
    expect(join(highlight(double, "bash"))).toBe(double);

    const open = "echo 'open\n# still string";
    expect(highlight(open, "sh")).toEqual([
      { text: "echo", kind: "keyword" },
      { text: " ", kind: "plain" },
      { text: "'open\n# still string", kind: "string" },
    ]);
    expect(join(highlight(open, "sh"))).toBe(open);
  });

  it("starts shell comments only at word boundaries", () => {
    expect(coloured("echo foo#bar", "sh")).toEqual([["keyword", "echo"]]);
    expect(coloured("echo $#", "sh")).toEqual([["keyword", "echo"]]);
    expect(coloured("echo ${#var}", "sh")).toEqual([["keyword", "echo"]]);
    expect(coloured("echo \\#notcomment", "sh")).toEqual([["keyword", "echo"]]);
    expect(coloured("echo hi;#note", "sh")).toEqual([
      ["keyword", "echo"],
      ["comment", "#note"],
    ]);
    expect(coloured("echo hi # comment", "sh")).toEqual([
      ["keyword", "echo"],
      ["comment", "# comment"],
    ]);
    expect(highlight("echo \\#notcomment", "sh")).toEqual([
      { text: "echo", kind: "keyword" },
      { text: " \\#notcomment", kind: "plain" },
    ]);
  });

  it("recognises JavaScript and TypeScript regex literals", () => {
    const cls = "const re = /[//*'\"]+/gi;";
    expect(coloured(cls, "js")).toEqual([
      ["keyword", "const"],
      ["string", "/[//*'\"]+/gi"],
    ]);
    expect(join(highlight(cls, "js"))).toBe(cls);

    const group = "const ok = /[)]/.test(s);";
    expect(coloured(group, "ts")).toEqual([
      ["keyword", "const"],
      ["string", "/[)]/"],
    ]);

    const escaped = "const re = /a\\/\\/b\\/\\*c/;";
    expect(coloured(escaped, "js")).toEqual([
      ["keyword", "const"],
      ["string", "/a\\/\\/b\\/\\*c/"],
    ]);

    const division = "const x = a / b / c; // divide";
    expect(coloured(division, "js")).toEqual([
      ["keyword", "const"],
      ["comment", "// divide"],
    ]);
    expect(coloured("return /a\\/b/g;", "js")).toEqual([
      ["keyword", "return"],
      ["string", "/a\\/b/g"],
    ]);
  });

  it("does not read a JSX closing tag as a regex", () => {
    expect(coloured("return <p><b>hi</b> and <i>x</i></p>;", "jsx")).toEqual([["keyword", "return"]]);
  });

  it("scans C++ and Rust raw strings to their terminators", () => {
    const cpp = 'auto s = R"delim(line // not a comment "quote" /* not */)delim"; int n = 1;';
    expect(coloured(cpp, "cpp")).toEqual([
      ["keyword", "auto"],
      ["string", 'R"delim(line // not a comment "quote" /* not */)delim"'],
      ["keyword", "int"],
      ["number", "1"],
    ]);
    expect(join(highlight(cpp, "cpp"))).toBe(cpp);

    const encoded = 'auto s = u8R"x(a "b")x";';
    expect(coloured(encoded, "c++")).toEqual([
      ["keyword", "auto"],
      ["string", 'u8R"x(a "b")x"'],
    ]);

    const rust = 'let s = r"a // b";';
    expect(coloured(rust, "rs")).toEqual([
      ["keyword", "let"],
      ["string", 'r"a // b"'],
    ]);

    const hashed = 'let s = r#"a "quote" // not comment /* not */"#; let x = 1;';
    expect(coloured(hashed, "rs")).toEqual([
      ["keyword", "let"],
      ["string", 'r#"a "quote" // not comment /* not */"#'],
      ["keyword", "let"],
      ["number", "1"],
    ]);
    expect(join(highlight(hashed, "rs"))).toBe(hashed);

    const twoHashes = 'let s = r##"a "# not end"##;';
    expect(coloured(twoHashes, "rs")).toEqual([
      ["keyword", "let"],
      ["string", 'r##"a "# not end"##'],
    ]);

    const byteRaw = 'let b = br#"hi "raw" // no"#;';
    expect(coloured(byteRaw, "rs")).toEqual([
      ["keyword", "let"],
      ["string", 'br#"hi "raw" // no"#'],
    ]);
  });

  it("nests Rust block comments", () => {
    const src = "/* outer /* inner */ still outer */ let x = 1;";
    expect(coloured(src, "rs")).toEqual([
      ["comment", "/* outer /* inner */ still outer */"],
      ["keyword", "let"],
      ["number", "1"],
    ]);
    expect(join(highlight(src, "rs"))).toBe(src);
  });

  it("keeps Unicode identifiers whole", () => {
    expect(highlight("café1 naïve değişken", "py")).toEqual([
      { text: "café1 naïve değişken", kind: "plain" },
    ]);
    expect(coloured("değişken = 42 # yorum", "py")).toEqual([
      ["number", "42"],
      ["comment", "# yorum"],
    ]);
    expect(coloured("const café1 = 1;", "js")).toEqual([
      ["keyword", "const"],
      ["number", "1"],
    ]);
    expect(coloured("returné", "py")).toEqual([]);
  });

  it("colours leading-dot decimal numbers", () => {
    expect(highlight("x = .5", "js")).toEqual([
      { text: "x = ", kind: "plain" },
      { text: ".5", kind: "number" },
    ]);
    expect(coloured("y = .5e2 + 1.25", "py")).toEqual([
      ["number", ".5e2"],
      ["number", "1.25"],
    ]);
    expect(coloured("1.2.3", "js")).toEqual([["number", "1.2"]]);
  });

  it("does not colour keywords or numbers inside strings and comments", () => {
    expect(coloured('"return 42 const" # def 7', "py")).toEqual([
      ["string", '"return 42 const"'],
      ["comment", "# def 7"],
    ]);
    expect(coloured("const s = 'true 3 null';", "js")).toEqual([
      ["keyword", "const"],
      ["string", "'true 3 null'"],
    ]);
  });
});

describe("syntax colours", () => {
  const channel = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  const luminance = (hex: string) => {
    const [r, g, b] = [1, 3, 5].map((i) => channel(parseInt(hex.slice(i, i + 2), 16)));
    return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
  };
  const contrast = (a: string, b: string) => {
    const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (hi! + 0.05) / (lo! + 0.05);
  };

  it.each([
    ["light", light],
    ["dark", dark],
  ])("has at least 4.5:1 contrast on codeBackground in %s", (_, palette) => {
    for (const key of ["codeComment", "codeString", "codeNumber", "codeKeyword"] as const) {
      expect(contrast(palette[key], palette.codeBackground)).toBeGreaterThanOrEqual(4.5);
    }
  });
});
