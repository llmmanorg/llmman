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

/** Extensions of well-known binary files: documents, images, audio, video, archives and programs. */
const BINARY_EXTENSIONS = new Set([
  "pdf",
  "doc",
  "docx",
  "docm",
  "dotx",
  "xls",
  "xlsx",
  "xlsm",
  "xlsb",
  "ppt",
  "pptx",
  "pptm",
  "pps",
  "ppsx",
  "odt",
  "ods",
  "odp",
  "odg",
  "png",
  "jpg",
  "jpeg",
  "gif",
  "webp",
  "bmp",
  "ico",
  "tif",
  "tiff",
  "heic",
  "heif",
  "avif",
  "psd",
  "mp3",
  "wav",
  "ogg",
  "oga",
  "opus",
  "flac",
  "aac",
  "m4a",
  "wma",
  "aiff",
  "aif",
  "mid",
  "midi",
  "mp4",
  "m4v",
  "mov",
  "avi",
  "mkv",
  "webm",
  "wmv",
  "flv",
  "mpg",
  "mpeg",
  "3gp",
  "3g2",
  "ogv",
  "zip",
  "rar",
  "7z",
  "tar",
  "gz",
  "gzip",
  "bz2",
  "bzip2",
  "xz",
  "lzma",
  "zst",
  "zstd",
  "lz4",
  "tgz",
  "tbz2",
  "txz",
  "jar",
  "war",
  "ear",
  "apk",
  "ipa",
  "deb",
  "rpm",
  "dmg",
  "iso",
  "cab",
  "exe",
  "dll",
  "so",
  "dylib",
  "com",
  "msi",
  "sys",
  "drv",
  "ocx",
  "cpl",
  "scr",
  "appimage",
  "class",
  "pyc",
  "pyo",
  "pyd",
  "wasm",
  "o",
  "a",
  "elf",
  "dex",
]);

/** Application MIME types that are binary. */
const BINARY_MIME_TYPES = new Set([
  "application/java-archive",
  "application/zip",
  "application/x-zip-compressed",
  "application/gzip",
  "application/x-gzip",
  "application/wasm",
  "application/x-msdownload",
  "application/x-msdos-program",
  "application/x-executable",
  "application/x-sharedlib",
  "application/x-mach-binary",
  "application/x-dosexec",
  "application/x-elf",
  "application/x-msi",
  "application/x-apple-diskimage",
  "application/x-iso9660-image",
  "application/x-rar-compressed",
  "application/x-rar",
  "application/x-7z-compressed",
  "application/x-bzip2",
  "application/x-xz",
  "application/x-tar",
  "application/x-compress",
  "application/zstd",
  "application/x-zstd",
  "application/x-pdf",
]);

function extensionOf(name: string): string {
  const base = name.split(/[\\/]/).pop() ?? name;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : base.toLowerCase();
}

/** Text MIME types that would otherwise match a broad binary media or vendor rule. */
const TEXT_MIME_TYPES = new Set([
  "application/vnd.apple.mpegurl",
  "application/x-mpegurl",
  "audio/mpegurl",
  "audio/x-mpegurl",
]);

function mimeOf(mimeType?: string | null): string {
  return (mimeType ?? "").split(";")[0]!.trim().toLowerCase();
}

function isBinaryMime(mimeType: string): boolean {
  if (!mimeType) return false;
  if (mimeType === "image/svg+xml") return false;
  if (/^(?:image|audio|video)\//.test(mimeType)) return true;
  if (mimeType === "application/pdf" || mimeType === "application/msword") return true;
  if (
    /^application\/vnd\.(?:ms-|openxmlformats-officedocument\.|oasis\.opendocument\.|apple\.|rar$|android\.package-archive$|microsoft\.portable-executable$)/.test(
      mimeType,
    )
  )
    return true;
  return BINARY_MIME_TYPES.has(mimeType);
}

function hasBinaryExtension(name: string): boolean {
  const base = name.split(/[\\/]/).pop() ?? name;
  return base.lastIndexOf(".") > 0 && BINARY_EXTENSIONS.has(extensionOf(name));
}

/** Whether a file's name or type says it is text. */
export function isKnownText(name: string, mimeType?: string | null): boolean {
  const ext = extensionOf(name);
  if (ext in LANGUAGES || ext in NAMED) return true;
  if (hasBinaryExtension(name)) return false;
  const mime = mimeOf(mimeType);
  return (
    mime.startsWith("text/") ||
    TEXT_MIME_TYPES.has(mime) ||
    /^application\/(json|xml|x-yaml|yaml|toml)/.test(mime)
  );
}

/** Whether a file may be read as text, from its name and (when it has one) its type. Unknown names pass so the content can decide. */
export function isTextFile(name: string, mimeType?: string | null): boolean {
  return isKnownText(name, mimeType) || (!hasBinaryExtension(name) && !isBinaryMime(mimeOf(mimeType)));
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
