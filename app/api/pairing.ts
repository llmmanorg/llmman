// The URI a pairing QR code carries, as `llmman pair` draws it too
// (docs/api.md, "Pairing devices"):
//
//   llmman://pair?url=<base URL>&code=<one-time code>&name=<display name>
//
// No `URL` here: React Native's implementation is partial, so the parsing
// is explicit and tested.

import { normalizeServerUrl, type ParseResult } from "@/api/serverUrl";

export interface PairingInfo {
  url: string;
  /** The one-time code, as `normalizeCode` leaves it. */
  code: string;
  name?: string;
}

const PAIR_URI = /^llmman:\/\/pair\/?(?:\?(.*))?$/i;

/** Decodes one query component the way URLSearchParams does (`+` is a space). */
function decodeComponent(s: string): string {
  try {
    return decodeURIComponent(s.replace(/\+/g, " "));
  } catch {
    return s;
  }
}

function parseQuery(query: string): Map<string, string> {
  const params = new Map<string, string>();
  for (const part of query.split("&")) {
    if (!part) continue;
    const eq = part.indexOf("=");
    const name = decodeComponent(eq < 0 ? part : part.slice(0, eq));
    const value = eq < 0 ? "" : decodeComponent(part.slice(eq + 1));
    if (!params.has(name)) params.set(name, value);
  }
  return params;
}

/** Parses a scanned `llmman://pair?...` URI. */
export function parsePairUri(text: string): ParseResult<PairingInfo> {
  const m = PAIR_URI.exec(text.trim());
  if (!m) return { ok: false, error: "This QR code is not an llmman pairing code." };
  const params = parseQuery((m[1] ?? "").split("#")[0] ?? "");
  const url = normalizeServerUrl(params.get("url") ?? "");
  if (!url.ok) return { ok: false, error: `The code's server address is not usable: ${url.error}` };
  const code = normalizeCode(params.get("code") ?? "");
  if (!code)
    return { ok: false, error: "This pairing code has no code in it. Make a new one on the computer." };
  const name = params.get("name")?.trim();
  return { ok: true, value: { url: url.value, code, ...(name ? { name } : {}) } };
}

/** A pairing code as the daemon matches it: no dashes or spaces, upper case, I and L as 1, O as 0. */
export function normalizeCode(code: string): string {
  return code.replace(/[\s-]/g, "").toUpperCase().replace(/[IL]/g, "1").replace(/O/g, "0");
}

/** `llmman://pair` for `url`, each value percent-encoded and `url` without a trailing slash. */
export function pairUri(url: string, code: string, name?: string): string {
  const q = [`url=${encodeURIComponent(url.replace(/\/+$/, ""))}`, `code=${encodeURIComponent(code)}`];
  if (name) q.push(`name=${encodeURIComponent(name)}`);
  return `llmman://pair?${q.join("&")}`;
}

/** Whether `url` names this machine only (localhost, 127.x, ::1): no use to a phone. */
export function isLoopbackUrl(url: string): boolean {
  const m = /^https?:\/\/(\[[^\]]+\]|[^/:]+)/i.exec(url);
  const host = (m?.[1] ?? "").replace(/^\[|\]$/g, "").toLowerCase();
  return host === "localhost" || host === "::1" || /^127(\.\d{1,3}){3}$/.test(host);
}
