import { ApiClient } from "@/api/client";
import { fakeFetch, json } from "@/test/fakeFetch";

import { signOutProvider } from "../signOut";

const reply = (over: object) => ({
  id: "anthropic",
  removed: true,
  key_usable: false,
  env_override: false,
  config_key: false,
  ...over,
});

test("signing out removes the login", async () => {
  const { fetch, calls } = fakeFetch(() => json(reply({})));
  const client = new ApiClient({ url: "http://d" }, fetch);
  const r = await signOutProvider(client, "anthropic");
  expect(r.removed).toBe(true);
  expect(calls.map((c) => `${c.init.method} ${c.url}`)).toEqual([
    "DELETE http://d/llmman/providers/anthropic/login",
  ]);
});

test("a key the older route put in llmman.conf goes too, so the provider is signed out", async () => {
  const { fetch, calls } = fakeFetch((url) =>
    url.endsWith("/login")
      ? json(reply({ config_key: true, key_usable: true }))
      : json({ id: "anthropic", key_usable: false, env_override: false }),
  );
  const client = new ApiClient({ url: "http://d" }, fetch);
  const r = await signOutProvider(client, "anthropic");
  expect(calls.map((c) => `${c.init.method} ${c.url}`)).toEqual([
    "DELETE http://d/llmman/providers/anthropic/login",
    "DELETE http://d/llmman/providers/anthropic/key",
  ]);
  expect(r).toMatchObject({ config_key: false, key_usable: false });
});
