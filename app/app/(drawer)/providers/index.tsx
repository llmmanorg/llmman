// Hosted providers (Anthropic, OpenAI, OpenRouter…): which ones the
// computer holds a login for, and a way to sign in or out. Logins live on the computer running llmman, never on this device.

import { ProviderList } from "@/components/providers/ProviderList";

export default function Providers() {
  return <ProviderList showSetup />;
}
