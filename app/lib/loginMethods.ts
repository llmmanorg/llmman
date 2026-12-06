// Layout of a provider's login methods: the first one, secret methods as tabs, other ways, then Advanced.

import type { LoginMethod } from "@/api/logins";
import { PROVIDER_HINTS } from "@/lib/providerLinks";

export interface Arranged {
  /** Shown open. Null when the provider has no method this client can use. */
  primary: LoginMethod | null;
  /** The pasted-secret methods (with `primary` first, when it is one) shown as tabs; empty or one means no tab bar. */
  tabs: LoginMethod[];
  /** "Other ways to sign in": a device code or the browser, or a paste when the primary is not one. */
  others: LoginMethod[];
  /** "Advanced": methods that read files or tools on the computer, and the ones every provider takes. */
  advanced: LoginMethod[];
}

const isAdvanced = (m: LoginMethod) => m.kind === "local" || m.advanced;

/** `methods` (the daemon's order, default first) as the screen shows them. */
export function arrangeMethods(providerId: string, methods: LoginMethod[]): Arranged {
  const preferred = PROVIDER_HINTS[providerId]?.preferred;
  const main = methods.filter((m) => !isAdvanced(m));
  const advanced = methods.filter(isAdvanced);
  // The provider's preferred way first; the rest keep the daemon's order.
  const ordered = [...main].sort((a, b) => Number(b.name === preferred) - Number(a.name === preferred));
  const primary = ordered[0] ?? null;
  if (!primary) return { primary: null, tabs: [], others: [], advanced };
  if (primary.kind === "secret") {
    const tabs = ordered.filter((m) => m.kind === "secret");
    return { primary, tabs, others: ordered.filter((m) => m.kind !== "secret"), advanced };
  }
  return { primary, tabs: [], others: ordered.slice(1), advanced };
}

const LABELS: Record<string, string> = {
  key: "API key",
  "setup-token": "Claude subscription",
  device: "Sign in with a code",
  oauth: "Sign in in the browser",
  browser: "Sign in in the browser",
  pkce: "Sign in in the browser",
  "import-claude": "Reuse Claude Code's login",
  "import-codex": "Reuse the Codex login",
  command: "A command that prints the key",
  "token-file": "A key file",
  "aws-chain": "The AWS credential chain",
  "aws-profile": "An AWS profile",
  adc: "Google Application Default Credentials",
  "service-account": "A service account key file",
  entra: "A Microsoft Entra client secret",
  "managed-identity": "A managed identity",
  federated: "A federated token file",
  cli: "The Azure CLI's login",
  "oauth-m2m": "A service principal",
  "service-key": "A service key",
  apikey: "An IBM Cloud API key",
  "client-credentials": "OAuth client credentials",
  "jwt-bearer": "A signed JWT",
};

/** A method's name for a person; the daemon's own summary says the rest. */
export function methodLabel(m: Pick<LoginMethod, "name">): string {
  return LABELS[m.name] ?? m.name.replace(/[-_]/g, " ").replace(/^./, (c) => c.toUpperCase());
}

/** A method's heading in a list: a sign-in names the provider it is for. */
export function methodTitle(m: Pick<LoginMethod, "name" | "kind">, provider: string): string {
  const label = methodLabel(m);
  return m.kind === "device" || m.kind === "browser" ? `${label} (${provider})` : label;
}

/** The daemon's one-line summary for a person: a capital to start with, and the command line's flags (`(--file)`) dropped. */
export function plainSummary(summary: string): string {
  const s = summary.replace(/\s*\((?:[^()]*\s)?--[a-z][^()]*\)/gi, "").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}
