// A `LoginSession` (loginSession.ts) for the active server and one provider,
// as React state. A sign-in still waiting when the screen goes is cancelled.

import { useEffect, useMemo, useSyncExternalStore } from "react";

import { LoginSession, type SessionState } from "@/lib/loginSession";
import { useServers } from "@/lib/ServersContext";

const IDLE: SessionState = { phase: "idle" };
const none = () => () => {};

export function useLoginSession(providerId: string): { session: LoginSession | null; state: SessionState } {
  const { client, active } = useServers();
  const session = useMemo(
    () => (client && active ? new LoginSession(client, providerId, { server: active }) : null),
    [client, active, providerId],
  );
  useEffect(() => {
    session?.attach();
    return () => session?.dispose();
  }, [session]);
  const state = useSyncExternalStore(
    session?.subscribe ?? none,
    session?.getState ?? (() => IDLE),
    () => IDLE,
  );
  return { session, state };
}
