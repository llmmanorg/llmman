// A provider's credential in words, from what the daemon reports (kind and state, never a secret).

import type { Credential, Provider } from "@/api/client";

export type CredentialInfo = Pick<Provider, "key_set" | "key_usable" | "credential">;

export interface CredentialLine {
  text: string;
  tone: "ok" | "warn" | "none";
  signedIn: boolean;
}

const KINDS: Record<string, string> = {
  api_key: "API key",
  oauth: "OAuth",
  token: "token",
  env: "environment variable",
  config: "key in llmman.conf",
  command: "key command",
  file: "key file",
  cli_login: "reused login",
};

const REMOVABLE = new Set(["api_key", "oauth", "token", "config", "command", "file", "cli_login"]);

export function credentialLine(p: CredentialInfo): CredentialLine {
  const c: Credential | undefined = p.credential;
  if (!c && !p.key_set) return { text: "Not connected", tone: "none", signedIn: false };
  const kind = c ? (KINDS[c.kind] ?? c.kind.replace(/_/g, " ")) : "key";
  const signedIn = !!c && (!!c.stored || REMOVABLE.has(c.kind));
  if (c?.state === "expired") return { text: `Expired (${kind}), sign in again`, tone: "warn", signedIn };
  if (!p.key_usable) return { text: "Key set, not usable from here", tone: "warn", signedIn };
  return { text: `Connected (${kind})`, tone: "ok", signedIn };
}
