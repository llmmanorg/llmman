import { ApiClient } from "@/api/client";
import { fakeFetch, json, llmman401 } from "@/test/fakeFetch";

import { LoginSession, POLL_MS, secondsLeft } from "../loginSession";

const server = { url: "http://d" };

const device = { kind: "device", user_code: "ABCD-1234", url: "https://x/device", expires_in: 900 };
const pending = { state: "pending", id: "openai", flow: "f1", step: device };

interface Script {
  start?: () => ReturnType<typeof json>;
  flow: (n: number) => ReturnType<typeof json>;
}

function session(script: Script, now = () => 1_000_000) {
  let polls = 0;
  const { fetch, calls } = fakeFetch((url, init) => {
    if (init.method === "POST") return (script.start ?? (() => json(pending)))();
    if (init.method === "DELETE") return json({ flow: "f1", id: "openai", state: "cancelled" });
    if (url.endsWith("/llmman/providers/openai")) {
      return json({
        id: "openai",
        name: "OpenAI",
        key_usable: true,
        credential: { kind: "oauth", state: "ready" },
        models: [],
      });
    }
    return script.flow(++polls);
  });
  const s = new LoginSession(new ApiClient(server, fetch), "openai", { server, now });
  return { s, calls };
}

beforeEach(() => jest.useFakeTimers());
afterEach(() => jest.useRealTimers());

const tick = async (ms = POLL_MS) => {
  await jest.advanceTimersByTimeAsync(ms);
};

test("a paste finishes in the start call", async () => {
  const { s } = session({
    start: () =>
      json({
        state: "done",
        id: "openai",
        credential: { kind: "api_key", state: "ready" },
        key_usable: true,
        env_override: false,
      }),
    flow: () => json({}),
  });
  const r = await s.start({ method: "key", token: "sk-secret" });
  expect(r).toMatchObject({ phase: "done", method: "key" });
  expect(JSON.stringify(s.getState())).not.toContain("sk-secret");
});

test("a device code is pending, counts down from expires_in, then done", async () => {
  const { s } = session(
    {
      flow: (n) =>
        json(
          n < 2
            ? { flow: "f1", id: "openai", state: "pending", step: { ...device, expires_in: 850 } }
            : { flow: "f1", id: "openai", state: "done" },
        ),
    },
    () => 5_000,
  );
  await s.start({ method: "device" });
  expect(s.getState()).toMatchObject({ phase: "pending", flow: "f1", expiresAt: 5_000 + 900_000 });
  await tick();
  // The daemon's own remaining time wins.
  expect(s.getState()).toMatchObject({ phase: "pending", expiresAt: 5_000 + 850_000 });
  await tick();
  expect(s.getState()).toMatchObject({
    phase: "done",
    result: { key_usable: true, credential: { kind: "oauth" } },
  });
});

test("a device flow that fails shows the daemon's error, and Try again starts over", async () => {
  const { s } = session({
    flow: () => json({ flow: "f1", id: "openai", state: "failed", error: "The code was denied." }),
  });
  await s.start({ method: "device" });
  await tick();
  expect(s.getState()).toMatchObject({ phase: "failed", message: "The code was denied." });
  s.reset();
  expect(s.getState()).toEqual({ phase: "idle" });
});

test("cancelling tells the daemon and stops polling", async () => {
  const { s, calls } = session({ flow: () => json({ flow: "f1", id: "openai", state: "pending" }) });
  await s.start({ method: "device" });
  await s.cancel();
  expect(s.getState()).toMatchObject({ phase: "cancelled" });
  const n = calls.length;
  await tick(POLL_MS * 3);
  expect(calls.length).toBe(n);
  expect(calls.some((c) => c.init.method === "DELETE" && c.url.endsWith("/llmman/logins/f1"))).toBe(true);
});

test("a flow the daemon says was cancelled shows as cancelled", async () => {
  const { s } = session({ flow: () => json({ flow: "f1", id: "openai", state: "cancelled" }) });
  await s.start({ method: "device" });
  await tick();
  expect(s.getState()).toMatchObject({ phase: "cancelled" });
});

test("a browser flow for a client that is not on the computer is a failure with the daemon's words", async () => {
  const message = "Finish on the computer running llmman, or use a device-code or paste method.";
  const { s } = session({ start: () => json({ error: message }, 409 as number), flow: () => json({}) });
  await s.start({ method: "oauth" });
  expect(s.getState()).toMatchObject({ phase: "failed" });
  expect(JSON.stringify(s.getState())).toContain("Finish on the computer running llmman");
});

test("a refused API key fails the start", async () => {
  const { s } = session({ start: () => llmman401(), flow: () => json({}) });
  await s.start({ method: "key", token: "x" });
  expect(s.getState()).toMatchObject({ phase: "failed" });
});

test("a daemon that is briefly unreachable does not end the wait, one that stays gone does", async () => {
  let n = 0;
  const { fetch } = fakeFetch((_url, init) => {
    if (init.method === "POST") return json(pending);
    if (init.method === "DELETE") return json({});
    n++;
    throw new TypeError("network");
  });
  const s = new LoginSession(new ApiClient(server, fetch), "openai", { server });
  await s.start({ method: "device" });
  await tick();
  expect(s.getState().phase).toBe("pending");
  await tick(POLL_MS * 6);
  expect(s.getState().phase).toBe("failed");
  expect(n).toBeGreaterThanOrEqual(5);
});

test("leaving the screen cancels a flow still waiting", async () => {
  const { s, calls } = session({ flow: () => json({ flow: "f1", id: "openai", state: "pending" }) });
  await s.start({ method: "device" });
  s.dispose();
  await tick(10);
  expect(calls.some((c) => c.init.method === "DELETE")).toBe(true);
});

test("the countdown clock", () => {
  expect(secondsLeft(10_000, 4_500)).toBe(6);
  expect(secondsLeft(10_000, 20_000)).toBe(0);
});
