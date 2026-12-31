// The first screen: Set up when the daemon has no usable provider and no local model, the home chat
// when it has either, Connect with no server.

import AsyncStorage from "@react-native-async-storage/async-storage";

import type { ApiClient, Provider } from "@/api/client";

/** How long the daemon has to answer before the app opens at home. */
const PROBE_MS = 8000;

/** A small model for a first run on the device. */
export const SMALL_MODEL = "smollm2";

export type FirstScreen = "connect" | "setup" | "home";

/** What a daemon has to chat with. */
export interface SetupProbe {
  providers: Pick<Provider, "key_usable" | "key_optional">[];
  localModels: number;
}

/** Whether there is nothing to chat with: no usable hosted credential or defined endpoint, no local model. */
export function nothingConfigured(probe: SetupProbe): boolean {
  // A provider defined in llmman.conf (key_optional) is the owner's own setup, key or none.
  return probe.localModels === 0 && !probe.providers.some((p) => p.key_usable || p.key_optional);
}

/** The screen to open first; a null `probe` (daemon down or key refused) opens home, which says so. */
export function firstScreen(input: {
  server: boolean;
  probe: SetupProbe | null;
  skipped: boolean;
}): FirstScreen {
  if (!input.server) return "connect";
  if (input.skipped || !input.probe) return "home";
  return nothingConfigured(input.probe) ? "setup" : "home";
}

/** What the daemon has, or null when it could not be told. */
export async function probeSetup(client: ApiClient): Promise<SetupProbe | null> {
  const [providers, local] = await Promise.allSettled([
    client.listProviders({ timeoutMs: PROBE_MS }),
    client.listLocal({ timeoutMs: PROBE_MS }),
  ]);
  const probe: SetupProbe = {
    providers: providers.status === "fulfilled" ? providers.value : [],
    localModels: local.status === "fulfilled" ? local.value.length : 0,
  };
  // Half an answer that finds something is enough; one that finds nothing proves nothing.
  if (!nothingConfigured(probe)) return probe;
  return providers.status === "fulfilled" && local.status === "fulfilled" ? probe : null;
}

const skippedKey = (server: string) => `llmman.setupSkipped:${server}`;

/** Whether the user chose "Skip for now" on this server's Set up screen. */
export async function isSetupSkipped(server: string): Promise<boolean> {
  return (await AsyncStorage.getItem(skippedKey(server)).catch(() => null)) === "1";
}

/** The first screen decided per server for this launch: Set up is offered once, not at every return to home. */
const settled = new Map<string, FirstScreen>();

export function settledScreen(server: string): FirstScreen | undefined {
  return settled.get(server);
}

export function settle(server: string, screen: FirstScreen): void {
  settled.set(server, screen);
}

/** Set up is over for this server (a provider works, or it was skipped; a skip is remembered). */
export function finishSetup(server: string, skipped: boolean): void {
  settled.set(server, "home");
  if (skipped) void AsyncStorage.setItem(skippedKey(server), "1").catch(() => {});
}

/** For tests. */
export function resetFirstRun(): void {
  settled.clear();
}
