// After a sign-in: the provider's model to start chatting with (its flagship if the catalogue marks one).

import { remoteRef, type ApiClient } from "@/api/client";
import { pickModel } from "@/lib/pickModel";

/** The model reference to start chatting with for provider `id`, or null when it lists no model. */
export async function modelAfterSignIn(client: ApiClient, id: string): Promise<string | null> {
  const models = await client.providerModels(id).catch(() => []);
  const model = pickModel(models);
  return model ? remoteRef(id, model) : null;
}
