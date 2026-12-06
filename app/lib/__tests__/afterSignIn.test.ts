import { ApiClient } from "@/api/client";
import { fakeFetch, json } from "@/test/fakeFetch";

import { modelAfterSignIn } from "../afterSignIn";

const client = (models: object[], status = 200) => {
  const { fetch } = fakeFetch(() => json({ id: "anthropic", models }, status));
  return new ApiClient({ url: "http://d" }, fetch);
};

test("the flagship the catalogue marks, as a model reference of the provider", async () => {
  const ref = await modelAfterSignIn(client([{ id: "old" }, { id: "big", flagship: true }]), "anthropic");
  expect(ref).toBe("llmman.provider/anthropic/big");
});

test("else the first model that chats", async () => {
  const ref = await modelAfterSignIn(client([{ id: "embed", chat: false }, { id: "chatty" }]), "anthropic");
  expect(ref).toBe("llmman.provider/anthropic/chatty");
});

test("a provider that lists nothing, or cannot be asked, gives no model", async () => {
  expect(await modelAfterSignIn(client([]), "anthropic")).toBeNull();
  expect(await modelAfterSignIn(client([], 500), "anthropic")).toBeNull();
});
