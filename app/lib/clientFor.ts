// An `ApiClient` for a server: the page's own daemon asks the page for its key, any other has it in the secure store.

import { ApiClient } from "@/api/client";
import { pageKeySource, pageUrl } from "@/lib/page";
import { getServerKey, type Server } from "@/lib/servers";

export function buildClient(server: Pick<Server, "url">, key: string | undefined): ApiClient {
  const keySource = server.url === pageUrl() ? pageKeySource : undefined;
  return new ApiClient({ url: server.url, key }, undefined, { keySource });
}

/** A client for `server`, its key read from the secure store; for code that runs outside a screen (tasks). */
export async function clientFor(server: Server): Promise<ApiClient> {
  return buildClient(server, await getServerKey(server).catch(() => undefined));
}
