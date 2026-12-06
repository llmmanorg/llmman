// Text files attached to a message: sent in the user message as fenced blocks named after the file.

/** Most characters of one file sent to the model; the rest is cut and the cut is said. */
export const MAX_FILE_CHARS = 48_000;
/** Most characters of all a message's files together. */
export const MAX_TOTAL_CHARS = 120_000;
/** At most this many files per message. */
export const MAX_FILES = 5;
/** Files bigger than this are not even read: they are no text file anyone means to send. */
export const MAX_READ_BYTES = 2 * 1024 * 1024;

export interface AttachedFile {
  name: string;
  /** The text sent to the model, cut at the limits. */
  text: string;
  /** Size of the whole file, in bytes. */
  bytes: number;
  /** The text was cut: the model sees `text`, not the whole file. */
  truncated: boolean;
}

/** Extension (lower case, no dot) to the language a fence names. An empty one is plain text. */
const LANGUAGES: Record<string, string> = {
  txt: "",
  text: "",
  log: "",
  md: "markdown",
  markdown: "markdown",
  rst: "",
  json: "json",
  jsonl: "json",
  ndjson: "json",
  csv: "csv",
  tsv: "",
  yaml: "yaml",
  yml: "yaml",
  toml: "toml",
  ini: "ini",
  cfg: "ini",
  conf: "",
  env: "",
  xml: "xml",
  html: "html",
  htm: "html",
  css: "css",
  scss: "scss",
  svg: "xml",
  js: "javascript",
  mjs: "javascript",
  cjs: "javascript",
  jsx: "jsx",
  ts: "typescript",
  tsx: "tsx",
  py: "python",
  rb: "ruby",
  go: "go",
  rs: "rust",
  java: "java",
  kt: "kotlin",
  kts: "kotlin",
  swift: "swift",
  c: "c",
  h: "c",
  cc: "cpp",
  cpp: "cpp",
  hpp: "cpp",
  cs: "csharp",
  php: "php",
  lua: "lua",
  pl: "perl",
  r: "r",
  scala: "scala",
  dart: "dart",
  sh: "bash",
  bash: "bash",
  zsh: "bash",
  fish: "fish",
  ps1: "powershell",
  sql: "sql",
  graphql: "graphql",
  proto: "protobuf",
  tf: "hcl",
  gradle: "groovy",
  make: "makefile",
  mk: "makefile",
  dockerfile: "dockerfile",
  tex: "latex",
  vue: "vue",
  svelte: "svelte",
  diff: "diff",
  patch: "diff",
  srt: "",
  vtt: "",
};

/** Names with no extension that are text. */
const NAMED: Record<string, string> = { dockerfile: "dockerfile", makefile: "makefile", readme: "" };

function extensionOf(name: string): string {
  const base = name.split(/[\\/]/).pop() ?? name;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : base.toLowerCase();
}

/** Whether a file is one this app reads as text, from its name and (when it has one) its type. */
export function isTextFile(name: string, mimeType?: string | null): boolean {
  if (
    mimeType &&
    (mimeType.startsWith("text/") || /^application\/(json|xml|x-yaml|yaml|toml)/.test(mimeType))
  )
    return true;
  const ext = extensionOf(name);
  return ext in LANGUAGES || ext in NAMED;
}

/** The info string for the fence around a file, from its name. */
export function languageOf(name: string): string {
  const ext = extensionOf(name);
  return LANGUAGES[ext] ?? NAMED[ext] ?? "";
}

/** The picker's one line about what it takes. */
export const FILES_NOTE =
  "Text files only (txt, md, json, csv, code, logs). PDFs and documents are not read.";

/** `raw` text cut to the per-file limit and `room`; throws on a NUL character (a binary). */
export function prepareFile(name: string, raw: string, bytes: number, room = MAX_TOTAL_CHARS): AttachedFile {
  if (raw.includes("\u0000")) throw new Error(`${name} is not a text file.`);
  const text = raw.replace(/^\uFEFF/, "");
  const limit = Math.max(0, Math.min(MAX_FILE_CHARS, room));
  return text.length > limit
    ? { name, text: text.slice(0, limit), bytes, truncated: true }
    : { name, text, bytes, truncated: false };
}

/** What is left of the message's character budget after `files`. */
export function roomLeft(files: readonly AttachedFile[]): number {
  return Math.max(0, MAX_TOTAL_CHARS - files.reduce((n, f) => n + f.text.length, 0));
}

/** A fence longer than any run of backticks in `text`, so the file cannot close it early. */
function fenceFor(text: string): string {
  const longest = Math.max(0, ...(text.match(/`+/g) ?? []).map((r) => r.length));
  return "`".repeat(Math.max(3, longest + 1));
}

/** One file as the model sees it: its name, then its text in a fenced block, with a note when cut. */
export function fileBlock(file: AttachedFile): string {
  const fence = fenceFor(file.text);
  const body = file.text.endsWith("\n") ? file.text.slice(0, -1) : file.text;
  const note = file.truncated
    ? `\n[The file is longer: only its first ${file.text.length.toLocaleString("en-US")} characters are shown.]`
    : "";
  return `File: ${file.name}\n${fence}${languageOf(file.name)}\n${body}\n${fence}${note}`;
}

/** The text of a user message with its files: the message first, then each file's block. */
export function promptWithFiles(text: string, files: readonly AttachedFile[] | undefined): string {
  if (!files?.length) return text;
  return [text.trim(), ...files.map(fileBlock)].filter(Boolean).join("\n\n");
}

/** "12 KB" for a chip. */
export function sizeLabel(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
