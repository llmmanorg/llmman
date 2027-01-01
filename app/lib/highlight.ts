// Syntax colouring for fenced code blocks: comments, strings, numbers and
// keywords. One small scanner, with a table per language. The pieces always
// join back to the exact input, and no React lives here.

export type CodeKind = "plain" | "comment" | "string" | "number" | "keyword";

export interface Piece {
  text: string;
  kind: CodeKind;
}

interface Quote {
  open: string;
  close: string;
  /** Spans lines (template literals, raw strings, triple quotes). */
  multiline?: boolean;
  /** Backslash escapes the next character (the default). */
  escape?: boolean;
}

interface Language {
  lineComments: string[];
  lineCommentsAtWordStart: boolean;
  blockComments: [string, string][];
  nestedComments: boolean;
  quotes: Quote[];
  keywords: ReadonlySet<string>;
  regexLiterals: boolean;
  rawStrings?: "rust" | "cpp";
}

interface LanguageSpec {
  lineComments?: string[];
  lineCommentsAtWordStart?: boolean;
  blockComments?: [string, string][];
  nestedComments?: boolean;
  quotes?: Quote[];
  keywords: string;
  regexLiterals?: boolean;
  rawStrings?: "rust" | "cpp";
}

const LANGS = new Map<string, Language>();

function add(aliases: string[], spec: LanguageSpec): void {
  const lang: Language = {
    lineComments: spec.lineComments ?? [],
    lineCommentsAtWordStart: spec.lineCommentsAtWordStart ?? false,
    blockComments: spec.blockComments ?? [],
    nestedComments: spec.nestedComments ?? false,
    quotes: spec.quotes ?? [],
    keywords: new Set(spec.keywords.split(" ").filter(Boolean)),
    regexLiterals: spec.regexLiterals ?? false,
    rawStrings: spec.rawStrings,
  };
  for (const alias of aliases) LANGS.set(alias, lang);
}

const DOUBLE = { open: '"', close: '"' };
const SINGLE = { open: "'", close: "'" };
const BACKTICK = { open: "`", close: "`", multiline: true };
const TRIPLE_DOUBLE = { open: '"""', close: '"""', multiline: true };
const TRIPLE_SINGLE = { open: "'''", close: "'''", multiline: true };
const C_COMMENTS: [string, string][] = [["/*", "*/"]];

const JS_KEYWORDS =
  "as async await break case catch class const continue debugger default delete do else enum export extends false finally for from function get if implements import in instanceof interface let new null of package private protected public return set static super switch this throw true try typeof undefined var void while with yield";
const TS_KEYWORDS =
  JS_KEYWORDS +
  " abstract any asserts boolean constructor declare global infer is keyof module namespace never number object out override readonly requires satisfies string symbol type unique unknown using";
const C_KEYWORDS =
  "auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false final float for friend goto if inline int long mutable namespace new nullptr operator override private protected public register restrict return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while co_await co_return co_yield";

add(["python", "py", "python3", "py3"], {
  lineComments: ["#"],
  quotes: [TRIPLE_DOUBLE, TRIPLE_SINGLE, DOUBLE, SINGLE],
  keywords:
    "and as assert async await break case class continue def del elif else except False finally for from global if import in is lambda match None nonlocal not or pass raise return True try while with yield",
});

add(["javascript", "js", "jsx", "mjs", "cjs", "node"], {
  lineComments: ["//"],
  blockComments: C_COMMENTS,
  quotes: [DOUBLE, SINGLE, BACKTICK],
  keywords: JS_KEYWORDS,
  regexLiterals: true,
});

add(["typescript", "ts", "tsx", "mts", "cts"], {
  lineComments: ["//"],
  blockComments: C_COMMENTS,
  quotes: [DOUBLE, SINGLE, BACKTICK],
  keywords: TS_KEYWORDS,
  regexLiterals: true,
});

add(["json"], {
  quotes: [DOUBLE],
  keywords: "true false null",
});

add(["shell", "sh", "bash", "zsh", "fish", "shellscript", "console"], {
  lineComments: ["#"],
  lineCommentsAtWordStart: true,
  quotes: [
    { open: '"', close: '"', multiline: true },
    { open: "'", close: "'", multiline: true, escape: false },
  ],
  keywords:
    "if then else elif fi for while until do done case esac function in select time return exit break continue export local readonly declare typeset unset shift source alias eval exec trap wait set read echo print cd true false",
});

add(["rust", "rs"], {
  lineComments: ["//"],
  blockComments: C_COMMENTS,
  nestedComments: true,
  quotes: [DOUBLE],
  keywords:
    "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while yield union macro_rules",
  rawStrings: "rust",
});

add(["go", "golang"], {
  lineComments: ["//"],
  blockComments: C_COMMENTS,
  quotes: [
    DOUBLE,
    { open: "'", close: "'", multiline: false },
    { open: "`", close: "`", multiline: true, escape: false },
  ],
  keywords:
    "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var true false nil iota",
});

const C_STYLE: LanguageSpec = {
  lineComments: ["//"],
  blockComments: C_COMMENTS,
  quotes: [DOUBLE, SINGLE],
  keywords: C_KEYWORDS,
};
add(["c", "h", "objective-c"], C_STYLE);
add(["cpp", "c++", "cc", "cxx", "hpp", "hxx", "cplusplus"], {
  ...C_STYLE,
  rawStrings: "cpp",
});

const NUMBER =
  /(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?\d+)?|\.\d[\d_]*(?:[eE][+-]?\d+)?)/y;

function isWordChar(code: number): boolean {
  return (
    (code >= 48 && code <= 57) || // 0-9
    (code >= 65 && code <= 90) || // A-Z
    (code >= 97 && code <= 122) || // a-z
    code >= 0x80 || // non-ASCII letters and numbers
    code === 95 || // _
    code === 36 // $
  );
}

/** Index just past a quoted run starting at `at`, stopping before a newline when single-line. */
function scanQuote(text: string, at: number, quote: Quote): number {
  let i = at + quote.open.length;
  while (i < text.length) {
    const ch = text[i]!;
    if (quote.escape !== false && ch === "\\") {
      if (i + 1 >= text.length) return text.length;
      i += 2;
      continue;
    }
    if (text.startsWith(quote.close, i)) return i + quote.close.length;
    if (ch === "\n" && !quote.multiline) return i;
    i++;
  }
  return text.length;
}

/** Index just past a block comment, tracking nesting for languages like Rust. */
function scanBlockComment(text: string, at: number, open: string, close: string, nested: boolean): number {
  if (!nested) {
    const found = text.indexOf(close, at + open.length);
    return found < 0 ? text.length : found + close.length;
  }
  let depth = 1;
  let i = at + open.length;
  while (i < text.length) {
    if (text.startsWith(open, i)) {
      depth++;
      i += open.length;
    } else if (text.startsWith(close, i)) {
      depth--;
      i += close.length;
      if (depth === 0) return i;
    } else {
      i++;
    }
  }
  return text.length;
}

/** In shell, `#` starts a comment only at the start of a word. */
function atShellCommentStart(text: string, at: number): boolean {
  if (at === 0) return true;
  return " \t\r\n\f\v;|&()<>".includes(text[at - 1]!);
}

const CPP_RAW_PREFIXES = ['u8R"', 'uR"', 'UR"', 'LR"', 'R"'];

/** Index just past a C++ raw string literal, or null when this is not one. */
function scanCppRawString(text: string, at: number): number | null {
  const prefix = CPP_RAW_PREFIXES.find((p) => text.startsWith(p, at));
  if (!prefix) return null;
  let i = at + prefix.length;
  let delimiter = "";
  while (i < text.length && delimiter.length < 16 && text[i] !== "(") {
    const ch = text[i]!;
    if (" \t\r\n\\)".includes(ch)) return null;
    delimiter += ch;
    i++;
  }
  if (text[i] !== "(") return null;
  const close = `)${delimiter}"`;
  const found = text.indexOf(close, i + 1);
  return found < 0 ? text.length : found + close.length;
}

/** Index just past a Rust raw string literal, or null when this is not one. */
function scanRustRawString(text: string, at: number): number | null {
  let i = at;
  if (text.startsWith("br", i) || text.startsWith("cr", i)) i += 2;
  else if (text[i] === "r") i += 1;
  else return null;
  const hashesAt = i;
  while (text[i] === "#") i++;
  if (text[i] !== '"') return null;
  const close = `"${"#".repeat(i - hashesAt)}`;
  const found = text.indexOf(close, i + 1);
  return found < 0 ? text.length : found + close.length;
}

const REGEX_PREFIX_KEYWORDS = new Set([
  "await",
  "case",
  "delete",
  "do",
  "else",
  "in",
  "instanceof",
  "new",
  "of",
  "return",
  "throw",
  "typeof",
  "void",
  "yield",
]);

/** Heuristic: a `/` starts a regex literal where an expression can start, not after a value. */
function regexCanStart(text: string, at: number): boolean {
  let i = at - 1;
  while (i >= 0) {
    const code = text.charCodeAt(i);
    if (code === 32 || code === 9 || code === 10 || code === 13) i--;
    else break;
  }
  if (i < 0) return true;
  const prev = text[i]!;
  // Not after `<`: that is a closing tag, `</b>`.
  if ("([{=,:;!&|?+-*%^~>".includes(prev)) {
    if ((prev === "+" || prev === "-") && text[i - 1] === prev) return false;
    return true;
  }
  if (isWordChar(text.charCodeAt(i))) {
    let start = i;
    while (start >= 0 && isWordChar(text.charCodeAt(start))) start--;
    return REGEX_PREFIX_KEYWORDS.has(text.slice(start + 1, i + 1));
  }
  return false;
}

/** Index just past a single-line JavaScript regex literal, or null when it is not closed. */
function scanRegex(text: string, at: number): number | null {
  let i = at + 1;
  let inClass = false;
  while (i < text.length) {
    const ch = text[i]!;
    if (ch === "\n" || ch === "\r") return null;
    if (ch === "\\") {
      if (i + 1 >= text.length) return null;
      i += 2;
      continue;
    }
    if (ch === "[") inClass = true;
    else if (ch === "]") inClass = false;
    else if (ch === "/" && !inClass) {
      i++;
      while (i < text.length) {
        const code = text.charCodeAt(i);
        if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) i++;
        else break;
      }
      return i;
    }
    i++;
  }
  return null;
}

/** Pieces of `text` in `lang`. An unknown or missing language gives one plain piece. */
export function highlight(text: string, lang: string): Piece[] {
  const table = LANGS.get((lang || "").trim().toLowerCase());
  if (!table) return [{ text, kind: "plain" }];

  const pieces: Piece[] = [];
  const push = (kind: CodeKind, value: string) => {
    if (!value) return;
    const last = pieces[pieces.length - 1];
    if (last && last.kind === kind) last.text += value;
    else pieces.push({ text: value, kind });
  };

  let plainAt = 0;
  let i = 0;
  while (i < text.length) {
    let kind: CodeKind | null = null;
    let end = i;
    const ch = text[i]!;
    const prev = i > 0 ? text.charCodeAt(i - 1) : 0;

    // Comments come first: a marker inside a string is consumed by the
    // string when the scanner reaches the quote before the marker.
    for (const [open, close] of table.blockComments) {
      if (text.startsWith(open, i)) {
        end = scanBlockComment(text, i, open, close, table.nestedComments);
        kind = "comment";
        break;
      }
    }
    if (!kind) {
      for (const marker of table.lineComments) {
        if (text.startsWith(marker, i) && (!table.lineCommentsAtWordStart || atShellCommentStart(text, i))) {
          const nl = text.indexOf("\n", i + marker.length);
          end = nl < 0 ? text.length : nl;
          kind = "comment";
          break;
        }
      }
    }
    if (!kind && table.rawStrings === "cpp") {
      const rawEnd = scanCppRawString(text, i);
      if (rawEnd !== null) {
        end = rawEnd;
        kind = "string";
      }
    }
    if (!kind && table.rawStrings === "rust") {
      const rawEnd = scanRustRawString(text, i);
      if (rawEnd !== null) {
        end = rawEnd;
        kind = "string";
      }
    }
    if (!kind) {
      for (const quote of table.quotes) {
        if (text.startsWith(quote.open, i)) {
          end = scanQuote(text, i, quote);
          kind = "string";
          break;
        }
      }
    }
    if (!kind && table.regexLiterals && ch === "/" && regexCanStart(text, i)) {
      const regexEnd = scanRegex(text, i);
      if (regexEnd !== null) {
        end = regexEnd;
        kind = "string";
      }
    }
    const digit = ch >= "0" && ch <= "9";
    const nextCode = i + 1 < text.length ? text.charCodeAt(i + 1) : 0;
    const leadingDot = ch === "." && nextCode >= 48 && nextCode <= 57;
    if (!kind && (digit || leadingDot) && !isWordChar(prev) && prev !== 46) {
      NUMBER.lastIndex = i;
      const m = NUMBER.exec(text);
      const after = i + (m ? m[0].length : 0);
      const next = after < text.length ? text.charCodeAt(after) : 0;
      if (m && m[0].length > 0 && !isWordChar(next)) {
        end = after;
        kind = "number";
      }
    }
    if (!kind && isWordChar(text.charCodeAt(i))) {
      let j = i + 1;
      while (j < text.length && isWordChar(text.charCodeAt(j))) j++;
      const word = text.slice(i, j);
      if (table.keywords.has(word)) {
        kind = "keyword";
        end = j;
      } else {
        // Skip the whole identifier: a keyword or number inside it is not a token.
        i = j;
        continue;
      }
    }

    if (kind) {
      if (i > plainAt) push("plain", text.slice(plainAt, i));
      push(kind, text.slice(i, end));
      i = end;
      plainAt = i;
    } else {
      i++;
    }
  }
  if (plainAt < text.length) push("plain", text.slice(plainAt));
  return pieces.length ? pieces : [{ text, kind: "plain" }];
}
