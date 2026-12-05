// Connect flow: check the address and test it with the key, or trade a
// pairing code for this device's own token first. Nothing is saved here.

import { ApiClient, ApiError, isAbort, type FetchLike } from "@/api/client";
import { testConnection, type ConnectionProblem } from "@/api/connection";
import { normalizeCode } from "@/api/pairing";
import { normalizeServerUrl } from "@/api/serverUrl";

export type ConnectOutcome =
  | { ok: true; url: string; key?: string; version: string }
  | { ok: false; field: "address" | "key" | null; problem: ConnectionProblem | "invalid"; message: string };

export async function checkServer(
  input: { address: string; key?: string },
  opts: { signal?: AbortSignal; fetchImpl?: FetchLike } = {},
): Promise<ConnectOutcome> {
  const url = normalizeServerUrl(input.address);
  if (!url.ok) return { ok: false, field: "address", problem: "invalid", message: url.error };
  const key = input.key?.trim() || undefined;

  const result = await testConnection(url.value, key, opts);
  if (!result.ok) {
    const field =
      result.problem === "unauthorized" ? "key" : result.problem === "server-error" ? null : "address";
    return { ok: false, field, problem: result.problem, message: result.message };
  }
  return { ok: true, url: url.value, ...(key ? { key } : {}), version: result.version.version };
}

/**
 * Trades the one-time `code` for this device's token (`POST /llmman/pair`).
 * The server is not checked yet: the caller does that with the token
 * (`checkServer`), and keeps the token to try again if the check fails,
 * since the code works only once. Nothing is saved here.
 */
export async function redeemCode(
  input: { address: string; code: string; deviceName: string },
  opts: { signal?: AbortSignal; fetchImpl?: FetchLike } = {},
): Promise<RedeemOutcome> {
  const url = normalizeServerUrl(input.address);
  if (!url.ok) return { ok: false, field: "address", problem: "invalid", message: url.error };
  const code = normalizeCode(input.code);
  if (!code) return { ok: false, field: "key", problem: "invalid", message: "Enter the pairing code." };
  try {
    const { token } = await new ApiClient({ url: url.value }, opts.fetchImpl).redeemPairing(
      code,
      input.deviceName.trim() || "Phone",
      { signal: opts.signal, timeoutMs: 8000 },
    );
    return { ok: true, url: url.value, code, token };
  } catch (e) {
    if (isAbort(e) || !(e instanceof ApiError)) throw e;
    return pairingFailure(e, url.value);
  }
}

export type RedeemOutcome =
  { ok: true; url: string; code: string; token: string } | Extract<ConnectOutcome, { ok: false }>;

/** What a failed pairing means, in the words the screen shows. */
function pairingFailure(e: ApiError, url: string): Extract<ConnectOutcome, { ok: false }> {
  if (e.kind === "network" || e.kind === "timeout") {
    return {
      ok: false,
      field: "address",
      problem: e.kind === "network" ? "unreachable" : "timeout",
      message: `Nothing answered at ${url}. Check the address and that this device is on the same network.`,
    };
  }
  switch (e.status) {
    case 400:
    case 410:
      return {
        ok: false,
        field: "key",
        problem: "unauthorized",
        message:
          "That code is wrong or has expired (codes last 5 minutes and work once). Make a new one on the computer.",
      };
    case 429:
      return {
        ok: false,
        field: "key",
        problem: "unauthorized",
        message: "Too many wrong codes. Wait a few minutes, then try a new one.",
      };
    // A daemon without pairing: no route (404), or one that wants its API
    // key for every route, `/llmman/pair` included (llmman's own 401).
    case 401:
    case 404:
      return {
        ok: false,
        field: "key",
        problem: "not-llmman",
        message: "This llmman serve doesn't pair devices with codes. Sign in with its API key instead.",
      };
    default:
      return { ok: false, field: null, problem: "server-error", message: e.message };
  }
}
