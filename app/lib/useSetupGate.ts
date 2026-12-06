// The screen the drawer opens to the first time for a server: Connect, Set
// up, or the home chat (lib/firstRun.ts). Decided once per server per launch.

import { useEffect, useState } from "react";

import {
  firstScreen,
  isSetupSkipped,
  probeSetup,
  settle,
  settledScreen,
  type FirstScreen,
} from "@/lib/firstRun";
import { useServers } from "@/lib/ServersContext";

export function useSetupGate(): FirstScreen | "checking" {
  const { ready, active, client } = useServers();
  const [, setDecided] = useState(0);
  const url = active?.url;
  useEffect(() => {
    if (!url || !client || settledScreen(url)) return;
    let cancelled = false;
    void (async () => {
      const skipped = await isSetupSkipped(url);
      const probe = skipped ? null : await probeSetup(client).catch(() => null);
      if (cancelled) return;
      settle(url, firstScreen({ server: true, probe, skipped }));
      setDecided((n) => n + 1);
    })();
    return () => {
      cancelled = true;
    };
  }, [url, client]);
  if (!ready) return "checking";
  if (!active) return firstScreen({ server: false, probe: null, skipped: false });
  return settledScreen(active.url) ?? "checking";
}
