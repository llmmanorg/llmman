/** @jest-environment node */

import { checkServer, pairServer } from "../connect";
import { fakeFetch, llmman401, response } from "@/test/fakeFetch";

describe("checkServer", () => {
  it("rejects a bad address without a request", async () => {
    const { fetch, calls } = fakeFetch(() => response("{}"));
    expect(await checkServer({ address: "ftp://x" }, { fetchImpl: fetch })).toMatchObject({
      ok: false,
      field: "address",
      problem: "invalid",
    });
    expect(calls).toHaveLength(0);
  });

  it("points a 401 at the key field", async () => {
    const { fetch } = fakeFetch(() => llmman401());
    expect(await checkServer({ address: "10.0.0.2:17434" }, { fetchImpl: fetch })).toMatchObject({
      ok: false,
      field: "key",
      problem: "unauthorized",
    });
  });

  it("sends the trimmed key and keeps it, or none", async () => {
    const { fetch, calls } = fakeFetch(() => response('{"version":"0.2.0"}'));
    expect(await checkServer({ address: "10.0.0.2", key: " k " }, { fetchImpl: fetch })).toEqual({
      ok: true,
      url: "http://10.0.0.2:17434",
      key: "k",
      version: "0.2.0",
    });
    expect(calls[0]!.init.headers).toEqual({ authorization: "Bearer k" });
    const r = await checkServer({ address: "h:1" }, { fetchImpl: fetch });
    expect(r.ok && r.key).toBeUndefined();
  });
});

describe("pairServer", () => {
  it("trades the code for a token without a key, then tests the server with it", async () => {
    const { fetch, calls } = fakeFetch((url) =>
      url.endsWith("/llmman/pair")
        ? response('{"token":"llmd_abc","device_id":"d1"}', { status: 201 })
        : response('{"version":"0.3.0"}'),
    );
    const outcome = await pairServer(
      { address: "10.0.0.2:17453", code: "gm53-07z3", deviceName: " Pat's iPhone " },
      { fetchImpl: fetch },
    );
    expect(outcome).toMatchObject({ ok: true, key: "llmd_abc", url: "http://10.0.0.2:17453" });
    expect(calls[0]!.init.headers?.authorization).toBeUndefined();
    expect(JSON.parse(calls[0]!.init.body!)).toEqual({ code: "GM5307Z3", device_name: "Pat's iPhone" });
    expect(calls[1]!.init.headers?.authorization).toBe("Bearer llmd_abc");
  });

  it.each([
    [410, "expired"],
    [400, "expired"],
    [429, "Too many wrong codes"],
    // A daemon without pairing: no route, or (with keys) llmman's own 401 for it.
    [404, "doesn't pair devices"],
    [401, "doesn't pair devices"],
  ])("explains a %i", async (status, words) => {
    const { fetch } = fakeFetch(() => response('{"error":"x"}', { status }));
    const outcome = await pairServer(
      { address: "10.0.0.2:17453", code: "AAAA1111", deviceName: "p" },
      { fetchImpl: fetch },
    );
    expect(outcome.ok).toBe(false);
    expect(!outcome.ok && outcome.message).toContain(words);
  });
});
