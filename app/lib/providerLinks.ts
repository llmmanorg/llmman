// The providers people sign in to first: names, where to get a key, which method to offer first.

export interface ProviderHints {
  /** The name people use, in place of the catalogue's. */
  label: string;
  /** Where a key is made, for providers that have a page for it. */
  keyPage?: { url: string; label: string };
  /** The login method to show first, when it is not the daemon's default (Anthropic's is a subscription token). */
  preferred?: string;
}

export const PROVIDER_HINTS: Record<string, ProviderHints> = {
  anthropic: {
    label: "Anthropic",
    keyPage: {
      url: "https://console.anthropic.com/settings/keys",
      label: "console.anthropic.com/settings/keys",
    },
    preferred: "key",
  },
  openai: {
    label: "OpenAI",
    keyPage: { url: "https://platform.openai.com/api-keys", label: "platform.openai.com/api-keys" },
  },
  google: {
    label: "Google",
    keyPage: { url: "https://aistudio.google.com/apikey", label: "aistudio.google.com/apikey" },
  },
};

/** The three the Set up screen offers by name, and the Providers list pins first. */
export const PINNED_PROVIDERS = ["anthropic", "openai", "google"] as const;

/** The provider's name as shown: the table's, else the catalogue's. */
export function providerLabel(id: string, name: string): string {
  return PROVIDER_HINTS[id]?.label ?? name;
}

/** Where to get a key for provider `id`, if there is a page for it. */
export function keyPage(id: string): ProviderHints["keyPage"] {
  return PROVIDER_HINTS[id]?.keyPage;
}
