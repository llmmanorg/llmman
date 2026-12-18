// Downloads bytes, retrying only what is transient: a network error, a
// timeout, 408, 425, 429 or a 5xx. Any other status fails at once. The wait
// doubles from 2 s up to MAX_DELAY_MS; a longer Retry-After fails at once,
// a shorter one raises the wait. The body is read inside the loop, so a reset
// mid-body is retried too. When attempts run out the error names the last cause.

import { Buffer } from "node:buffer";
import { setTimeout as sleepMs } from "node:timers/promises";

const RETRYABLE_STATUS = new Set([408, 425, 429]);
const MAX_DELAY_MS = 60_000;

/** Milliseconds a Retry-After header asks for, or null if it is absent or unreadable. */
export function retryAfterMs(header, now = Date.now()) {
  if (header == null) return null;
  const value = header.trim();
  if (/^\d+$/.test(value)) return Number(value) * 1000;
  const at = Date.parse(value);
  return Number.isNaN(at) ? null : Math.max(0, at - now);
}

/**
 * @param {string} url
 * @param {{ attempts?: number, baseDelayMs?: number, timeoutMs?: number, sleep?: (ms: number) => Promise<unknown>, log?: (msg: string) => void }} [options]
 * @returns {Promise<Buffer>} the response body of an ok response
 */
export async function fetchRetry(url, options = {}) {
  const {
    attempts = 5,
    baseDelayMs = 2000,
    timeoutMs = 60_000,
    sleep = sleepMs,
    log = console.error,
  } = options;
  let last = "";
  for (let attempt = 1; attempt <= attempts; attempt++) {
    let wait = Math.min(baseDelayMs * 2 ** (attempt - 1), MAX_DELAY_MS);
    try {
      const r = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
      if (r.ok) return Buffer.from(await r.arrayBuffer());
      last = `${r.status} ${r.statusText}`.trim();
      if (r.status < 500 && !RETRYABLE_STATUS.has(r.status)) {
        throw new Error(`${url}: ${last}`);
      }
      const asked = retryAfterMs(r.headers.get("retry-after"));
      if (asked > MAX_DELAY_MS) {
        throw new Error(
          `${url}: ${last}; the server asked for a retry after ${asked / 1000} s, longer than the ${MAX_DELAY_MS / 1000} s this waits`,
        );
      }
      wait = Math.max(wait, asked ?? 0);
      await r.body?.cancel();
    } catch (e) {
      if (!(e instanceof TypeError) && e?.name !== "TimeoutError" && e?.name !== "AbortError") throw e;
      last = e.cause?.code ?? e.cause?.message ?? e.message;
    }
    if (attempt === attempts) break;
    log(`${url}: ${last} (attempt ${attempt}/${attempts}); retrying in ${wait / 1000} s`);
    await sleep(wait);
  }
  throw new Error(`${url}: ${last} after ${attempts} attempts`);
}
