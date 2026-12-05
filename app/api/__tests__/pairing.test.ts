import { isLoopbackUrl, normalizeCode, pairUri, parsePairUri } from "../pairing";

test("the URI matches what llmman pair draws", () => {
  expect(pairUri("http://10.0.0.5:17434/", "ABCD2345", "Pat's Mac")).toBe(
    "llmman://pair?url=http%3A%2F%2F10.0.0.5%3A17434&code=ABCD2345&name=Pat's%20Mac",
  );
  expect(pairUri("http://10.0.0.5:17434", "ABCD2345")).toBe(
    "llmman://pair?url=http%3A%2F%2F10.0.0.5%3A17434&code=ABCD2345",
  );
});

test.each([
  ["http://localhost:17434", true],
  ["http://127.0.0.1:17434", true],
  ["http://[::1]:17434", true],
  ["http://10.0.0.5:17434", false],
  ["https://studio.lan", false],
  ["https://127.example.test", false],
])("%s is loopback: %s", (url, loopback) => {
  expect(isLoopbackUrl(url)).toBe(loopback);
});

describe("parsePairUri", () => {
  it("reads the url, the code (normalized) and the name", () => {
    expect(
      parsePairUri("llmman://pair?url=http%3A%2F%2F10.0.0.77%3A17453&code=gm53-07z3&name=studio"),
    ).toEqual({
      ok: true,
      value: { url: "http://10.0.0.77:17453", code: "GM5307Z3", name: "studio" },
    });
  });

  it("round-trips what pairUri draws", () => {
    expect(parsePairUri(pairUri("http://10.0.0.77:17470/", "GM5307Z3", "Pat's Mac"))).toEqual({
      ok: true,
      value: { url: "http://10.0.0.77:17470", code: "GM5307Z3", name: "Pat's Mac" },
    });
  });

  it("accepts a trailing slash, any case scheme, a fragment and repeated parameters", () => {
    expect(parsePairUri("LLMMAN://pair/?url=http%3A%2F%2Fh%3A1&code=A&url=http%3A%2F%2Fb%3A2#x")).toEqual({
      ok: true,
      value: { url: "http://h:1", code: "A" },
    });
  });

  it("survives malformed percent escapes", () => {
    expect(parsePairUri("llmman://pair?url=http%3A%2F%2Fa%3A1&code=A&name=50%")).toEqual({
      ok: true,
      value: { url: "http://a:1", code: "A", name: "50%" },
    });
  });

  it.each([
    ["https://example.com/?url=http://a&code=A", /not an llmman/],
    ["llmman://connect?url=http%3A%2F%2Fa&code=A", /not an llmman/],
    ["llmman://pair?code=A", /not usable/],
    ["llmman://pair?url=ftp%3A%2F%2Fa&code=A", /not usable/],
    ["llmman://pair?url=http%3A%2F%2Fa%3A1", /no code/],
  ])("rejects %s", (uri, message) => {
    const r = parsePairUri(uri);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(message);
  });
});

test("codes are matched as the daemon matches them", () => {
  expect(normalizeCode(" gm53-o7z3 ")).toBe("GM5307Z3");
  expect(normalizeCode("il1L")).toBe("1111");
});
