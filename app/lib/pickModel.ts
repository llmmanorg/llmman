// Which of a provider's models a new chat starts with after signing in.

import type { ProviderModel } from "@/api/client";

/** The provider's current flagship if the catalogue marks one, else its first model that chats. */
export function pickModel(models: ProviderModel[]): string | null {
  const chat = models.filter((m) => m.chat !== false);
  const pool = chat.length ? chat : models;
  return (pool.find((m) => m.flagship) ?? pool[0])?.id ?? null;
}
