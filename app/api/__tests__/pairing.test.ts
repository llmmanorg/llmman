import { isLoopbackUrl, pairUri } from "../pairing";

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
