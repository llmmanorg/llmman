import { method } from "@/test/loginMethod";

import { arrangeMethods, methodLabel, methodTitle, plainSummary } from "../loginMethods";
import { keyPage, PINNED_PROVIDERS, providerLabel } from "../providerLinks";

test("Anthropic: the API key first, the subscription token as the second tab, local ones under Advanced", () => {
  const a = arrangeMethods("anthropic", [
    method("setup-token", "secret", { default: true }),
    method("import-claude", "local"),
    method("key", "secret"),
    method("command", "local"),
    method("jwt-bearer", "local", { advanced: true }),
  ]);
  expect(a.primary?.name).toBe("key");
  expect(a.tabs.map((x) => x.name)).toEqual(["key", "setup-token"]);
  expect(a.others).toEqual([]);
  expect(a.advanced.map((x) => x.name)).toEqual(["import-claude", "command", "jwt-bearer"]);
});

test("a provider's own secret methods are tabs, a device code goes under Other ways", () => {
  const a = arrangeMethods("openai", [
    method("key", "secret", { default: true }),
    method("device", "device"),
  ]);
  expect(a.primary?.name).toBe("key");
  expect(a.tabs.map((x) => x.name)).toEqual(["key"]);
  expect(a.others.map((x) => x.name)).toEqual(["device"]);
});

test("a device-code default is shown open, with the paste methods under Other ways", () => {
  const a = arrangeMethods("openai-chatgpt", [
    method("device", "device", { default: true }),
    method("oauth", "browser"),
  ]);
  expect(a.primary?.name).toBe("device");
  expect(a.tabs).toEqual([]);
  expect(a.others.map((x) => x.name)).toEqual(["oauth"]);
});

test("no usable method leaves nothing primary", () => {
  expect(arrangeMethods("x", [method("import-codex", "local")])).toMatchObject({ primary: null });
  expect(arrangeMethods("x", [])).toMatchObject({ primary: null, advanced: [] });
});

test("labels and titles", () => {
  expect(methodLabel({ name: "setup-token" })).toBe("Claude subscription");
  expect(methodLabel({ name: "some-new-one" })).toBe("Some new one");
  expect(methodTitle({ name: "device", kind: "device" }, "OpenAI")).toBe("Sign in with a code (OpenAI)");
  expect(methodTitle({ name: "key", kind: "secret" }, "OpenAI")).toBe("API key");
});

test("the provider table: the three main ones, with their key pages", () => {
  expect(PINNED_PROVIDERS).toEqual(["anthropic", "openai", "google"]);
  expect(keyPage("anthropic")?.url).toBe("https://console.anthropic.com/settings/keys");
  expect(keyPage("openai")?.url).toBe("https://platform.openai.com/api-keys");
  expect(keyPage("google")?.url).toBe("https://aistudio.google.com/apikey");
  expect(keyPage("mistral")).toBeUndefined();
  expect(providerLabel("google", "Google")).toBe("Google");
  expect(providerLabel("mistral", "Mistral")).toBe("Mistral");
});

test("a summary is made for a person: capitalised, without the command line's flags", () => {
  expect(plainSummary("sign in with a code at openai.com/device")).toBe(
    "Sign in with a code at openai.com/device",
  );
  expect(plainSummary("run a command for the key each time (--command)")).toBe(
    "Run a command for the key each time",
  );
  expect(plainSummary("a named AWS profile (--param profile=)")).toBe("A named AWS profile");
  expect(
    plainSummary("a signed JWT assertion at a token URL (--file key.pem, --param token_url= issuer=)"),
  ).toBe("A signed JWT assertion at a token URL");
  expect(plainSummary("paste the token `claude setup-token` prints")).toBe(
    "Paste the token `claude setup-token` prints",
  );
  expect(plainSummary("OAuth (the browser) sign-in")).toBe("OAuth (the browser) sign-in");
});
