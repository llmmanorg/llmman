// What went wrong with a request to a server that is already set up, in
// words a person can act on: one wording for the Chat and Models tabs. The
// raw message is kept as `detail` (shown small); the connection layer's
// internals (Swift file names, exception classes) and the daemon's CLI
// advice stay out of the headline. Testing a new address is a different
// job: see connection.ts.

import { ApiError } from "./client";
import { hostLabel } from "./serverUrl";

export interface Explained {
  /** One or two plain sentences. */
  title: string;
  /** The raw message, for whoever wants it; absent when the title already is it. */
  detail?: string;
  /** llmman itself refused the key: retrying cannot help, the key must change. */
  keyRejected: boolean;
}

/** Hugging Face refused a pull with a 401 or 403 (the daemon's wording; it never repeats the token). */
export function hfDenied(e: unknown): boolean {
  return e instanceof ApiError && /Hugging Face answered (401|403)\b/.test(e.message);
}

/** The daemon could not read a Hugging Face repo's card (401, 403 or 404): gated or private, so a token may help. */
export function hfCardUnreadable(e: unknown): boolean {
  return e instanceof ApiError && /\bHTTP (401|403|404)\b/.test(e.message);
}

function hfDeniedTitle(message: string): string {
  return message.includes("token given with this request")
    ? "Hugging Face refused the token you entered. Check that it is valid and that its account has access to this repository, then pull again."
    : "This Hugging Face repository is gated or private. If it is gated, accept its terms on huggingface.co, then enter an access token that can read it in the Hugging Face token field and pull again.";
}

export function explain(e: unknown, server: { name?: string; url: string }): Explained {
  const name = server.name || hostLabel(server.url);
  const message = e instanceof Error ? e.message : String(e);
  if (hfDenied(e)) return { title: hfDeniedTitle(message), detail: message, keyRejected: false };
  if (e instanceof ApiError) {
    if (e.unauthorized) {
      return {
        title: `${name} rejected this device's API key. Check it against LLMMAN_API_KEYS on the computer.`,
        detail: message,
        keyRejected: true,
      };
    }
    if (e.kind === "network") {
      return {
        title: `${name} isn't answering. Is llmman serve running there, and is this device on the same network?`,
        detail: message,
        keyRejected: false,
      };
    }
    if (e.kind === "timeout") {
      return {
        title: `${name} didn't answer in time. Is this device on the same network?`,
        detail: message,
        keyRejected: false,
      };
    }
  }
  // The daemon's own words (a provider's 401, a registry's 502, a pull's {error}).
  return { title: message, keyRejected: false };
}
