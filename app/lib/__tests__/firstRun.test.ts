import AsyncStorage from "@react-native-async-storage/async-storage";

import { ApiClient } from "@/api/client";
import { fakeFetch, json, llmman401, response } from "@/test/fakeFetch";

import {
  finishSetup,
  firstScreen,
  isSetupSkipped,
  nothingConfigured,
  probeSetup,
  resetFirstRun,
  settle,
  settledScreen,
} from "../firstRun";

const none = { providers: [{ key_usable: false }], localModels: 0 };

beforeEach(async () => {
  resetFirstRun();
  await AsyncStorage.clear();
});

test("no server starts at Connect", () => {
  expect(firstScreen({ server: false, probe: null, skipped: false })).toBe("connect");
});

test("a daemon with nothing starts at Set up", () => {
  expect(firstScreen({ server: true, probe: none, skipped: false })).toBe("setup");
  expect(firstScreen({ server: true, probe: { providers: [], localModels: 0 }, skipped: false })).toBe(
    "setup",
  );
});

test("a daemon with a usable provider starts at home", () => {
  expect(
    firstScreen({
      server: true,
      probe: { providers: [{ key_usable: true }], localModels: 0 },
      skipped: false,
    }),
  ).toBe("home");
});

test("a daemon with a local model starts at home", () => {
  expect(firstScreen({ server: true, probe: { ...none, localModels: 1 }, skipped: false })).toBe("home");
});

test("a provider defined in llmman.conf counts as set up", () => {
  expect(nothingConfigured({ providers: [{ key_usable: false, key_optional: true }], localModels: 0 })).toBe(
    false,
  );
});

test("skipping, or a daemon that could not be asked, starts at home", () => {
  expect(firstScreen({ server: true, probe: none, skipped: true })).toBe("home");
  expect(firstScreen({ server: true, probe: null, skipped: false })).toBe("home");
});

const probe = (reply: (url: string) => ReturnType<typeof response>) => {
  const { fetch } = fakeFetch((url) => reply(url));
  return probeSetup(new ApiClient({ url: "http://d" }, fetch));
};

test("probing reads the providers and the local models", async () => {
  const p = await probe((url) =>
    url.endsWith("/v1/models")
      ? json({ data: [{ id: "m" }] })
      : json({ providers: [{ id: "a", name: "A", key_usable: false }] }),
  );
  expect(p).toEqual({ providers: [{ id: "a", name: "A", key_usable: false }], localModels: 1 });
});

test("a daemon that refuses the key cannot be asked: no probe, so home", async () => {
  expect(await probe(() => llmman401())).toBeNull();
});

test("half an answer that finds something is enough, one that finds nothing proves nothing", async () => {
  const found = await probe((url) =>
    url.endsWith("/v1/models")
      ? response("{}", { status: 500 })
      : json({ providers: [{ id: "a", name: "A", key_usable: true }] }),
  );
  expect(found && nothingConfigured(found)).toBe(false);
  const unknown = await probe((url) =>
    url.endsWith("/v1/models") ? response("{}", { status: 500 }) : json({ providers: [] }),
  );
  expect(unknown).toBeNull();
});

test("Set up is offered once per launch, and a skip is remembered", async () => {
  settle("http://d", "setup");
  expect(settledScreen("http://d")).toBe("setup");
  finishSetup("http://d", true);
  expect(settledScreen("http://d")).toBe("home");
  await new Promise((r) => setTimeout(r, 0));
  expect(await isSetupSkipped("http://d")).toBe(true);
  expect(await isSetupSkipped("http://other")).toBe(false);
});
