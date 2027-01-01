// The Models tab's pure parts, as the web UI before this app had them, so
// the daemon's answers read the same way they always have. Nothing here knows a
// model name; everything comes from the daemon.

import type { PullProgress, RunningModel } from "@/api/client";
import type { Variant } from "@/api/search";

/** What the Models tab needs of a local model (`/v1/models`). */
export type LocalModel = { id: string; loaded?: boolean };

export type Registry = "hf" | "docker" | "other";

/** `docker.io/ai/qwen3.5:0.8b` → `docker.io/ai/qwen3.5`; a `.torrent` file path is itself. */
export function repoOf(ref: string): string {
  if (isTorrentFile(ref)) return ref;
  const slash = ref.lastIndexOf("/");
  const colon = ref.lastIndexOf(":");
  return colon > slash ? ref.slice(0, colon) : ref;
}

/** `docker.io/ai/qwen3.5:0.8b` → `0.8b`; a ref without a tag is itself. */
export function tagOf(ref: string): string {
  if (isMagnet(ref)) return magnetName(ref);
  if (isTorrentFile(ref)) return ref;
  const colon = ref.lastIndexOf(":");
  return colon > ref.lastIndexOf("/") ? ref.slice(colon + 1) : ref;
}

export function registryOf(name: string): Registry {
  if (name.startsWith("hf.co/")) return "hf";
  if (name.startsWith("docker.io/")) return "docker";
  return "other";
}

/** `hf.co/unsloth/Qwen3-GGUF` → `unsloth`. */
export function ownerOf(name: string): string {
  if (isTorrentFile(name)) return "";
  return name.split("/").at(-2) ?? "";
}

/** `hf.co/unsloth/Qwen3-GGUF` → `Qwen3-GGUF`; a magnet link → its `dn`; a `.torrent` path → its file name. */
export function shortName(name: string): string {
  if (isMagnet(name)) return magnetName(name);
  if (isTorrentFile(name)) return name.split(/[\\/]/).at(-1) ?? name;
  return name.split("/").at(-1) ?? name;
}

/** A magnet link: its `:`, `/`, `&` and `=` are not a registry or tag. */
function isMagnet(text: string): boolean {
  return /^magnet:\?/i.test(text);
}

/** An absolute `.torrent` path (`/m/x.torrent`, `C:\m\x.torrent`); its `:` is a drive, not a tag. */
function isTorrentFile(text: string): boolean {
  return /^(\/|[a-z]:[\\/]).*\.torrent$/i.test(text);
}

/** A magnet link's `dn` (display name), else "magnet link". */
function magnetName(link: string): string {
  const query = link.slice(link.indexOf("?") + 1);
  return new URLSearchParams(query).get("dn") || "magnet link";
}

/** A full reference (registry host, scheme or magnet link) to pull as typed, rather than a search. */
export function isReference(text: string): boolean {
  return (
    isMagnet(text) || text.includes("://") || /^[\w-]+(\.[\w-]+)+(:\d+)?\//.test(text) || isTorrentFile(text)
  );
}

/** Whether any tag of repository `name` is already in the local store. */
export function isPulled(name: string, local: readonly LocalModel[]): boolean {
  const repo = name.toLowerCase();
  return local.some((m) => {
    const id = m.id.toLowerCase();
    return id === repo || id.startsWith(`${repo}:`);
  });
}

/** The local model holding variant `v`: exact match, or the `:latest` a tagless pull is stored under. */
export function heldModel<M extends LocalModel>(v: Variant, local: readonly M[]): M | undefined {
  const want = v.name.toLowerCase();
  const exact = local.find((m) => m.id.toLowerCase() === want);
  if (exact || !v.default) return exact;
  const latest = `${repoOf(want)}:latest`;
  return local.find((m) => m.id.toLowerCase() === latest);
}

/** Whether the store holds variant `v`: exactly, or as the `:latest` a tagless pull is stored under. */
export function holds(v: Variant, local: readonly LocalModel[]): boolean {
  return !!heldModel(v, local);
}

/** Local models, one row per repo, with the tags this computer holds. */
export function localRepos<M extends LocalModel>(local: readonly M[]): { name: string; local: M[] }[] {
  const byRepo = new Map<string, { name: string; local: M[] }>();
  for (const m of local) {
    const repo = repoOf(m.id);
    let row = byRepo.get(repo);
    if (!row) byRepo.set(repo, (row = { name: repo, local: [] }));
    row.local.push(m);
  }
  return [...byRepo.values()];
}

/** The local models that are tags of repository `name`. */
export function localOf<M extends LocalModel>(name: string, local: readonly M[]): M[] {
  const repo = name.toLowerCase();
  return local.filter((m) => repoOf(m.id).toLowerCase() === repo);
}

/** The count and summed model size of this computer's local copies. */
export type LocalStorageSummary = {
  models: number;
  repos: number;
  bytes: number;
  /** Models whose reported size was known; less than `models` when a tag omitted it. */
  sized: number;
};

/** Summarises the `stored` map from `/llmman/node` (models physically in this computer's store). */
export function localStorageSummary(stored: Readonly<Record<string, number>>): LocalStorageSummary {
  const names = Object.keys(stored);
  let bytes = 0;
  let sized = 0;
  for (const name of names) {
    const size = stored[name];
    if (typeof size === "number" && Number.isFinite(size) && size > 0) {
      bytes += size;
      sized += 1;
    }
  }
  return { models: names.length, repos: new Set(names.map(repoOf)).size, bytes, sized };
}

/** A `Loaded` line summarises only this computer's `/api/ps` rows; peers are filtered out before this. */
export type LoadedSummary = {
  models: number;
  /** Engine-reported bytes in use when every loaded model's engine reported memory, else null. */
  memory: number | null;
  /** Engine-reported GPU bytes (0 for CPU only) when every engine reported memory, else null. */
  vram: number | null;
  /** Context windows used by loaded models when every one reports it, else empty. */
  contexts: number[];
};

/** Whether `/api/ps`'s processor text says the engine reported memory (see docs/api.md). */
function engineReportedMemory(model: RunningModel): boolean {
  return typeof model.processor === "string" && /, \d+% GPU$/.test(model.processor);
}

/** Summarises this computer's loaded rows from `/api/ps`. */
export function loadedSummary(running: readonly RunningModel[]): LoadedSummary {
  const nonnegative = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n) && n >= 0;
  const models = running.length;
  // Without the engine's `, N% GPU` suffix, `/api/ps`'s `size` is only the stored size.
  const reported = models > 0 && running.every(engineReportedMemory);
  const sum = (pick: (m: RunningModel) => number) => running.reduce((total, m) => total + pick(m), 0);
  return {
    models,
    memory: reported && running.every((m) => nonnegative(m.size) && m.size > 0) ? sum((m) => m.size!) : null,
    vram: reported && running.every((m) => nonnegative(m.size_vram)) ? sum((m) => m.size_vram!) : null,
    contexts:
      models > 0 && running.every((m) => nonnegative(m.context_length) && m.context_length > 0)
        ? [...new Set(running.map((m) => m.context_length as number))].sort((a, b) => a - b)
        : [],
  };
}

/** `16384` → `16K`; a positive number that is not reported as a dash. */
export function formatContext(tokens: number): string {
  if (!Number.isFinite(tokens) || tokens <= 0) return "—";
  if (tokens < 1024) return String(Math.round(tokens));
  const k = Math.round((tokens / 1024) * 10) / 10;
  return `${k}K`;
}

// ---- Fit ----------------------------------------------------------------

export type Fit = "ok" | "warn" | "bad";

export const FIT_WORDS: Record<Fit, string> = {
  ok: "Fits this computer (weights only)",
  warn: "Tight on this computer (weights only)",
  bad: "Too big for this computer (weights only)",
};

/** ok / tight / too big, against this computer's model memory; null when either is unknown. */
export function fitOf(size: number, memory: number): Fit | null {
  if (!size || !memory) return null;
  const share = size / memory;
  return share <= 0.6 ? "ok" : share <= 0.9 ? "warn" : "bad";
}

/** The line under the variant picker. */
export function fitSentence(v: Variant, memory: number): string {
  const fit = fitOf(v.size, memory);
  if (!fit) return v.size ? "" : "Size unknown until pulled.";
  return `${FIT_WORDS[fit]}: ${formatBytes(v.size)}, ${formatBytes(memory)} of model memory (context and runtime need more).`;
}

// ---- Variants -----------------------------------------------------------

/** Above this many variants the picker offers size chips and a filter. */
export const MANY_VARIANTS = 12;

/** Smallest first, sizes the registry did not report last; otherwise in the daemon's order. */
export function sortBySize(variants: readonly Variant[]): Variant[] {
  return [...variants].sort((a, b) => (a.size || Infinity) - (b.size || Infinity));
}

/** A tag's parameter-count prefix: `35b-a3b-int4` → `35b`, `Q4_K_M` → null. */
export function sizePrefix(tag: string): string | null {
  return /^(\d+(?:\.\d+)?[mb])(?:-|$)/i.exec(tag)?.[1]?.toLowerCase() ?? null;
}

function prefixValue(prefix: string): number {
  return parseFloat(prefix) * (prefix.endsWith("b") ? 1e9 : 1e6);
}

/** The size chips for a picker: each prefix once, smallest model first; none unless there are two. */
export function sizeGroups(variants: readonly Variant[]): string[] {
  const groups = new Set<string>();
  for (const v of variants) {
    const p = sizePrefix(v.tag);
    if (p) groups.add(p);
  }
  if (groups.size < 2) return [];
  return [...groups].sort((a, b) => prefixValue(a) - prefixValue(b));
}

/** The variants a chip (`group`, null for all) and the filter text leave. */
export function filterVariants(variants: readonly Variant[], group: string | null, text: string): Variant[] {
  const needle = text.trim().toLowerCase();
  return variants.filter(
    (v) => (!group || sizePrefix(v.tag) === group) && (!needle || v.tag.toLowerCase().includes(needle)),
  );
}

/**
 * The variant a card opens on: the one picked earlier, else the one a
 * tagless pull takes, else the largest that fits this computer comfortably,
 * else the smallest; builds this computer cannot run are skipped unless
 * nothing else is left.
 */
export function initialVariant(
  variants: readonly Variant[],
  memory: number,
  picked?: string | null,
): Variant | undefined {
  const runnable = variants.filter((v) => !v.unsupported);
  const bySize = sortBySize(runnable.length ? runnable : variants);
  return (
    (picked ? variants.find((v) => sameRef(v.name, picked)) : undefined) ??
    bySize.find((v) => v.default) ??
    bySize.filter((v) => fitOf(v.size, memory) === "ok").at(-1) ??
    bySize[0]
  );
}

/**
 * The version a card shows: as initialVariant, except that a picked
 * reference the registry does not list (a tag typed in the search bar) is
 * shown as itself, its size unknown until pulled.
 */
export function chosenVariant(
  variants: readonly Variant[],
  memory: number,
  picked?: string | null,
): Variant | undefined {
  if (picked && tagOf(picked) !== picked && !variants.some((v) => sameRef(v.name, picked))) {
    return { name: picked, tag: tagOf(picked), size: 0, default: false };
  }
  return initialVariant(variants, memory, picked);
}

function sameRef(a: string, b: string): boolean {
  return a.toLowerCase() === b.toLowerCase();
}

// ---- References typed in the search bar ---------------------------------

/**
 * Whether a typed reference opens its card (a registry the daemon can
 * search, so size and fit can be shown before pulling) rather than asking
 * to pull it as typed (ms://, s3://, another OCI registry…).
 */
export function referenceOpensCard(ref: string): boolean {
  return registryOf(ref) !== "other";
}

const BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/** An info hash (40 hex or 32 base32 characters) as lower-case hex; else null. */
function hexHash(text: string): string | null {
  if (/^[0-9a-f]{40}$/i.test(text)) return text.toLowerCase();
  if (!/^[a-z2-7]{32}$/i.test(text)) return null;
  let bits = 0;
  let value = 0;
  let hex = "";
  for (const c of text.toUpperCase()) {
    value = (value << 5) | BASE32.indexOf(c);
    bits += 5;
    if (bits >= 8) {
      bits -= 8;
      hex += ((value >> bits) & 0xff).toString(16).padStart(2, "0");
      value &= (1 << bits) - 1;
    }
  }
  return hex;
}

/** The info hash (lower-case hex) of a magnet link or `torrent://` reference; else null. */
export function infoHashOf(ref: string): string | null {
  if (isMagnet(ref)) {
    const query = new URLSearchParams(ref.slice(ref.indexOf("?") + 1));
    for (const [name, xt] of query) {
      if (name.toLowerCase() !== "xt") continue;
      const hash = /^urn:btih:(.+)$/i.exec(xt)?.[1];
      if (hash) return hexHash(hash);
    }
    return null;
  }
  const hash = /^torrent:\/\/([^/?#]+)/i.exec(ref)?.[1];
  return hash ? hexHash(hash) : null;
}

/**
 * Whether a typed reference is already here: that tag, or any tag of a tagless one.
 * A magnet link or `torrent://` reference is stored as `torrent://<hash>/<name>`, so it
 * matches by info hash, whatever name either carries.
 */
export function holdsRef(ref: string, local: readonly LocalModel[]): boolean {
  if (storedTorrent(ref, local)) return true;
  if (infoHashOf(ref)) return false;
  if (tagOf(ref) === ref) return isPulled(ref, local);
  return local.some((m) => sameRef(m.id, ref));
}

/** A `.torrent` URL as the daemon names it: without its userinfo, query and fragment. */
function redactedTorrentUrl(ref: string): string | null {
  const shown = ref.replace(/^(https?:\/\/)[^/?#]*@/i, "$1").replace(/[?#].*$/, "");
  return /^https?:\/\/.*\.torrent$/i.test(shown) ? shown : null;
}

/** The stored model a magnet link, `torrent://` reference or `.torrent` URL names, ignoring `dn` and credentials; else null. */
export function storedTorrent<M extends LocalModel>(ref: string, local: readonly M[]): M | null {
  const hash = infoHashOf(ref);
  if (hash) return local.find((m) => infoHashOf(m.id) === hash) ?? null;
  const shown = redactedTorrentUrl(ref);
  return (shown && local.find((m) => m.id === shown)) || null;
}

/** What a screen reader says for a version: `Q4_K_M, default, 17 GB, Fits this computer, on this computer`. */
export function variantLabel(v: Variant, local: readonly LocalModel[], memory: number): string {
  const fit = fitOf(v.size, memory);
  return [
    v.tag,
    v.default && "default",
    v.size ? formatBytes(v.size) : "size unknown",
    fit && FIT_WORDS[fit],
    holds(v, local) && "on this computer",
  ]
    .filter(Boolean)
    .join(", ");
}

// ---- Card text ----------------------------------------------------------

/** The card's tag chips: registry tags without the long `base_model:`/`dataset:` ones. */
export function cardTags(tags: readonly string[] | null | undefined): string[] {
  return (tags ?? []).filter((t) => !t.startsWith("base_model:") && !t.startsWith("dataset:")).slice(0, 14);
}

/**
 * A registry README as Markdown for the app's renderer: front matter and
 * comments dropped, and outside code blocks the HTML model cards are full
 * of reduced to what it says (links, headings, line breaks, text). Images
 * go: most are badges, and the app fetches nothing a README asks for.
 * The renderer still treats all of it as untrusted text. Relative links
 * point into the repo at `page`, when given.
 *
 * Text left from an HTML block (a line starting with a tag, to the next
 * blank line) loses the HTML's indentation, which a browser would collapse
 * but the app's renderer keeps; Markdown outside such blocks keeps its own
 * (nested lists), and fenced code stays byte for byte.
 */
export function readmeMarkdown(text: string, page: string): string {
  // Front matter, after any blank lines (Hugging Face reads it there too).
  const body = text.replace(/^\uFEFF?\s*---[ \t]*\r?\n[\s\S]*?\r?\n---[ \t]*\r?\n/, "");
  // Split on fenced code blocks; odd pieces are code and stay as written.
  const pieces = body.split(/(^```[\s\S]*?^```[^\n]*$)/m);
  const out = pieces.map((piece, i) => {
    if (i % 2) return piece;
    const lines = piece.replace(/<!--[\s\S]*?-->/g, "").split("\n");
    const parts: string[] = [];
    for (let k = 0; k < lines.length;) {
      const start = k;
      if (HTML_BLOCK.test(lines[k]!)) {
        while (k < lines.length && lines[k]!.trim()) k++;
        const reduced = reduceHtml(lines.slice(start, k).join("\n"), page);
        parts.push(
          reduced
            .split("\n")
            .map((l) => l.trim())
            .join("\n"),
        );
      } else {
        while (k < lines.length && !HTML_BLOCK.test(lines[k]!)) k++;
        parts.push(reduceHtml(lines.slice(start, k).join("\n"), page));
      }
    }
    return parts
      .join("\n")
      .replace(/^[ \t]+$/gm, "")
      .replace(/\n{3,}/g, "\n\n");
  });
  return out.join("").trim();
}

/** A line that opens an HTML block (CommonMark: a tag after at most three spaces). */
const HTML_BLOCK = /^ {0,3}<\/?[a-z]/i;

const ENTITIES: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'", nbsp: " " };

/** HTML in `s` reduced to the Markdown it says; see readmeMarkdown. */
function reduceHtml(s: string, page: string): string {
  const flat = (t: string) =>
    t
      .replace(/<[^>]+>/g, "")
      .replace(/\s+/g, " ")
      .trim();
  s = s.replace(/<img\b[^>]*>/gi, "");
  s = s.replace(/<br\s*\/?>/gi, "\n");
  s = s.replace(
    /<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi,
    (_, n: string, t: string) => `\n\n${"#".repeat(+n)} ${flat(t)}\n\n`,
  );
  s = s.replace(
    /<a\b[^>]*?href\s*=\s*["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>/gi,
    (_, href: string, t: string) => (flat(t) ? `[${flat(t)}](${href})` : ""),
  );
  s = s.replace(/<\/?(p|div|center|table|thead|tbody|tr|details|summary|ul|ol|li)\b[^>]*>/gi, "\n");
  s = s.replace(/<\/?[a-z][^>\n]*>/gi, "");
  s = s.replace(/&(amp|lt|gt|quot|#39|nbsp);/g, (_, e: string) => ENTITIES[e] ?? "");
  if (page) {
    s = s.replace(
      /\]\((?!https?:|mailto:|#)([^)\s]+)\)/g,
      (_, path: string) => `](${page}/blob/main/${path.replace(/^\.?\//, "")})`,
    );
  }
  return s;
}

// ---- Pull progress ------------------------------------------------------

/** Window of recent progress samples used to smooth pull speed. */
const SPEED_WINDOW_MS = 10_000;
/** Minimum elapsed span before reporting a speed estimate. */
const MIN_SPEED_SPAN_MS = 2_000;
/** Hide speed and ETA after this long without new bytes arriving. */
export const PULL_STALL_MS = 5_000;

export type PullSample = {
  at: number;
  completed: number;
};

export type PullState = {
  ref: string;
  status: string;
  /** Bytes for the whole model; 0 until the daemon knows. */
  total: number;
  completed: number;
  /** Recent `{ at, completed }` observations from the last ~10 seconds. */
  samples: PullSample[];
  /** The daemon's `{notice}` lines (verification), in order. */
  notices: string[];
};

export function startPull(ref: string): PullState {
  return { ref, status: "", total: 0, completed: 0, samples: [], notices: [] };
}

/**
 * Folds one `/api/pull` line into the state. llmman reports one total for
 * the whole model (no per-layer `digest`), so the latest counts replace the
 * last. `{error}` is the api layer's to throw.
 */
export function applyPullEvent(state: PullState, ev: PullProgress, at = Date.now()): PullState {
  const next = { ...state };
  if (ev.status) next.status = ev.status;
  if (ev.total) {
    const completed = Math.min(ev.completed ?? 0, ev.total);
    next.total = ev.total;
    next.completed = completed;
    const last = state.samples[state.samples.length - 1];
    // A resumed download can report 0 first, then jump to what is on disk:
    // the first count above 0 is the baseline.
    if (!last?.completed || completed < last.completed || at < last.at || at - last.at > PULL_STALL_MS) {
      next.samples = [{ at, completed }];
    } else if (completed > last.completed) {
      const cutoff = at - SPEED_WINDOW_MS;
      next.samples = [...state.samples, { at, completed }].filter((s) => s.at >= cutoff);
    }
  }
  if (ev.notice) next.notices = [...state.notices, ev.notice];
  return next;
}

/** Whole percent done, or null while the size is unknown. */
export function pullPercent(state: PullState): number | null {
  return state.total ? Math.floor((100 * state.completed) / state.total) : null;
}

/**
 * Bytes per second from the oldest and newest recent samples, or null when
 * the pull is complete, stalled, or has fewer than two seconds of samples.
 */
export function pullSpeed(state: PullState, now: number): number | null {
  if (!state.total || state.completed >= state.total || state.status === "success") return null;
  if (state.samples.length < 2) return null;
  const oldest = state.samples[0];
  const newest = state.samples[state.samples.length - 1];
  if (!oldest || !newest || now - newest.at > PULL_STALL_MS) return null;
  const span = newest.at - oldest.at;
  if (span < MIN_SPEED_SPAN_MS) return null;
  const bytes = newest.completed - oldest.completed;
  return bytes > 0 ? (bytes * 1000) / span : null;
}

/**
 * Rounded remaining time for a pull: `less than a minute left`,
 * `about 5 min left`, `about 1 h 20 min left`.
 */
export function formatTimeLeft(remainingBytes: number, bytesPerSec: number): string {
  if (
    !Number.isFinite(remainingBytes) ||
    !Number.isFinite(bytesPerSec) ||
    remainingBytes <= 0 ||
    bytesPerSec <= 0
  ) {
    return "";
  }
  const seconds = remainingBytes / bytesPerSec;
  if (seconds < 60) return "less than a minute left";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `about ${minutes} min left`;
  const hours = Math.floor(minutes / 60);
  const mins = minutes % 60;
  return mins === 0 ? `about ${hours} h left` : `about ${hours} h ${mins} min left`;
}

// ---- Formatting -----------------------------------------------------------

/** 1024-based, as the web UI and the CLI print sizes. */
export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${n < 10 && i > 0 ? n.toFixed(1) : Math.round(n)} ${units[i]}`;
}

/**
 * `1415492` → `1.4M`. By hand rather than Intl's compact notation, which
 * Hermes does not implement on every platform.
 */
export function formatCount(n: number): string {
  if (n < 1000) return String(n);
  const steps: [number, string][] = [
    [1e3, "K"],
    [1e6, "M"],
    [1e9, "B"],
    [1e12, "T"],
  ];
  for (const [size, suffix] of steps) {
    // Rounded first, so 999,960 moves on to 1M rather than reading 1000K.
    const scaled = Math.round((n / size) * 10) / 10;
    if (scaled < 1000 || suffix === "T") return `${scaled}${suffix}`;
  }
  return String(n);
}

/** `1 pull`, `1.4M pulls`: a count with its noun, for labels a screen reader speaks. */
export function counted(n: number, noun: string): string {
  return `${formatCount(n)} ${n === 1 ? noun : `${noun}s`}`;
}

/** The registry's name for people: `Hugging Face`, `Docker Hub`, or empty. */
export function registryName(name: string): string {
  return { hf: "Hugging Face", docker: "Docker Hub", other: "" }[registryOf(name)];
}

/** "3 months ago"; by hand for the same reason (Intl.RelativeTimeFormat). */
export function relativeTime(iso: string, now = Date.now()): string {
  const days = Math.round((Date.parse(iso) - now) / 86_400_000);
  if (!Number.isFinite(days)) return "";
  const say = (n: number, unit: string, last: string, next: string) => {
    if (n === -1) return last;
    if (n === 1) return next;
    const plural = `${Math.abs(n)} ${unit}${Math.abs(n) === 1 ? "" : "s"}`;
    return n < 0 ? `${plural} ago` : `in ${plural}`;
  };
  if (days === 0) return "today";
  if (Math.abs(days) < 31) return say(days, "day", "yesterday", "tomorrow");
  if (Math.abs(days) < 365) return say(Math.round(days / 30), "month", "last month", "next month");
  return say(Math.round(days / 365), "year", "last year", "next year");
}
