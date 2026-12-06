// Sign out also removes a key the older route put in llmman.conf, which would keep the provider connected.

import type { ApiClient } from "@/api/client";
import { explain } from "@/api/errors";
import { signOut, type SignOutResult } from "@/api/logins";
import { alert } from "@/lib/alert";

export async function signOutProvider(client: ApiClient, id: string): Promise<SignOutResult> {
  const result = await signOut(client, id);
  if (!result.config_key) return result;
  const key = await client.deleteProviderKey(id);
  return {
    ...result,
    config_key: false,
    key_usable: key.key_usable,
    key_env: key.key_env ?? result.key_env ?? null,
    env_override: key.env_override,
  };
}

export function confirmSignOut(o: {
  client: ApiClient | null;
  active: { name?: string; url: string } | null;
  id: string;
  label: string;
  where: string;
  onSignedOut: () => void;
  onBusy?: (busy: boolean) => void;
}): void {
  alert(
    `Sign out of ${o.label}?`,
    `The stored login is removed from ${o.where}. You can sign in again at any time.`,
    [
      { text: "Cancel", style: "cancel" },
      {
        text: "Sign out",
        style: "destructive",
        onPress: () => {
          if (!o.client) return;
          o.onBusy?.(true);
          signOutProvider(o.client, o.id)
            .then((r) => {
              o.onSignedOut();
              if (r.env_override && r.key_env) {
                alert(
                  "Signed out, but still in use",
                  `${r.key_env} is set on ${o.where} and is used instead.`,
                );
              }
            })
            .catch((e) => alert("Couldn't sign out", explain(e, o.active ?? { url: "" }).title))
            .finally(() => o.onBusy?.(false));
        },
      },
    ],
  );
}
