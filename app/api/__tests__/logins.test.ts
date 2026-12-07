import { ApiClient, ApiError } from "@/api/client";
import { fakeFetch, json, llmman401 } from "@/test/fakeFetch";

import { cancelLogin, loginFlow, loginMethods, signOut, startLogin } from "../logins";

const client = (reply: Parameters<typeof fakeFetch>[0]) => {
  const f = fakeFetch(reply);
  return { api: new ApiClient({ url: "http://d" }, f.fetch), calls: f.calls };
};

test("lists a provider's methods, the daemon's order kept", async () => {
  const { api, calls } = client(() =>
    json({
      id: "anthropic",
      loopback: true,
      methods: [
        { name: "key", kind: "secret", summary: "paste", default: true, advanced: false, inputs: [] },
      ],
    }),
  );
  const r = await loginMethods(api, "anthropic");
  expect(r).toMatchObject({ loopback: true, methods: [{ name: "key", kind: "secret" }] });
  expect(calls[0]).toMatchObject({ url: "http://d/llmman/providers/anthropic/login" });
});

test("a paste goes in a POST body and finishes in the call; the secret is not in the url", async () => {
  const { api, calls } = client(() =>
    json({
      state: "done",
      id: "anthropic",
      credential: { kind: "api_key", state: "ready" },
      key_usable: true,
      env_override: false,
    }),
  );
  const r = await startLogin(api, "anthropic", { method: "key", token: "sk-ant-secret" });
  expect(r.state).toBe("done");
  expect(calls[0]!.init.method).toBe("POST");
  expect(calls[0]!.url).not.toContain("sk-ant");
  expect(JSON.parse(String(calls[0]!.init.body))).toEqual({ method: "key", token: "sk-ant-secret" });
  expect(JSON.stringify(r)).not.toContain("sk-ant");
});

test("a device code answers pending with the flow and the code to show", async () => {
  const { api } = client(() =>
    json({
      state: "pending",
      id: "openai",
      flow: "f1",
      step: { kind: "device", user_code: "ABCD-1234", url: "https://x/device", expires_in: 900 },
    }),
  );
  const r = await startLogin(api, "openai", { method: "device" });
  expect(r).toMatchObject({ state: "pending", flow: "f1", step: { kind: "device", user_code: "ABCD-1234" } });
});

test("a flow is followed to done, failed and cancelled", async () => {
  const states = ["pending", "done", "failed", "cancelled"];
  const { api, calls } = client((url) => {
    expect(url).toBe("http://d/llmman/logins/f%2F1");
    return json({ flow: "f/1", id: "openai", state: states.shift(), error: "denied" });
  });
  expect((await loginFlow(api, "f/1")).state).toBe("pending");
  expect((await loginFlow(api, "f/1")).state).toBe("done");
  expect(await loginFlow(api, "f/1")).toMatchObject({ state: "failed", error: "denied" });
  expect((await loginFlow(api, "f/1")).state).toBe("cancelled");
  expect(calls).toHaveLength(4);
});

test("cancelling is a DELETE of the flow", async () => {
  const { api, calls } = client(() => json({ flow: "f1", id: "openai", state: "cancelled" }));
  expect((await cancelLogin(api, "f1")).state).toBe("cancelled");
  expect(calls[0]).toMatchObject({ url: "http://d/llmman/logins/f1", init: { method: "DELETE" } });
});

test("a browser sign-in from another computer is a 409 whose message is kept", async () => {
  const message = "Finish on the computer running llmman, or use a device-code or paste method.";
  const { api } = client(() => json({ error: message }, 409));
  const e = await startLogin(api, "openrouter", { method: "oauth" }).catch((x: unknown) => x);
  expect(e).toBeInstanceOf(ApiError);
  expect((e as ApiError).message).toContain("Finish on the computer running llmman");
  expect((e as ApiError).status).toBe(409);
});

test("a refused key is an auth error, not a failed sign-in", async () => {
  const { api } = client(() => llmman401());
  const e = await loginMethods(api, "anthropic").catch((x: unknown) => x);
  expect(e).toBeInstanceOf(ApiError);
  expect((e as ApiError).status).toBe(401);
  expect((e as ApiError).unauthorized).toBe(true);
});

test("signing out is DELETE on the login route", async () => {
  const { api, calls } = client(() =>
    json({ id: "anthropic", removed: true, key_usable: false, env_override: false, config_key: false }),
  );
  expect((await signOut(api, "anthropic")).removed).toBe(true);
  expect(calls[0]).toMatchObject({
    url: "http://d/llmman/providers/anthropic/login",
    init: { method: "DELETE" },
  });
});

test("the older key route still works", async () => {
  const { api, calls } = client(() => json({ id: "openai", key_usable: true, env_override: false }));
  const r = await api.setProviderKey("openai", "sk-old");
  expect(r.key_usable).toBe(true);
  expect(calls[0]).toMatchObject({ url: "http://d/llmman/providers/openai/key", init: { method: "PUT" } });
  expect(calls[0]!.url).not.toContain("sk-old");
});
