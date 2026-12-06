import type { Provider } from "@/api/client";

import { providerSections } from "../providerGroups";

const p = (id: string, name: string, extra: Partial<Provider> = {}): Provider => ({
  id,
  name,
  key_usable: false,
  ...extra,
});

test("connected, then popular, then the rest by name", () => {
  const list = [
    p("zeta", "Zeta"),
    p("openai", "OpenAI"),
    p("anthropic", "Anthropic"),
    p("groq", "Groq", { key_set: true, key_usable: true }),
    p("abacus", "Abacus"),
    p("local", "Local", { key_optional: true }),
  ];
  expect(providerSections(list, "").map((s) => [s.title, s.data.map((x) => x.id)])).toEqual([
    ["Main providers", ["anthropic", "openai"]],
    ["Connected", ["groq"]],
    ["All providers", ["abacus", "zeta"]],
  ]);
  expect(providerSections(list, "ab").map((s) => s.title)).toEqual(["Providers"]);
});

test("Anthropic, OpenAI and Google are pinned first, connected or not", () => {
  const list = [
    p("groq", "Groq", { key_set: true, key_usable: true }),
    p("google", "Google"),
    p("openai", "OpenAI", { key_set: true, key_usable: true }),
    p("anthropic", "Anthropic"),
    p("mistral", "Mistral"),
  ];
  const sections = providerSections(list, "");
  expect(sections[0]).toMatchObject({ title: "Main providers" });
  expect(sections[0]!.data.map((x) => x.id)).toEqual(["anthropic", "openai", "google"]);
  expect(sections.map((s) => s.title)).toEqual(["Main providers", "Connected", "Popular"]);
  // A query still finds them, in their place.
  expect(providerSections(list, "goo")[0]!.data.map((x) => x.id)).toEqual(["google"]);
});
