// The URI a pairing QR code carries, as `llmman pair` draws it too
// (docs/api.md, "Pairing devices"):
//
//   llmman://pair?url=<base URL>&code=<one-time code>&name=<display name>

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
