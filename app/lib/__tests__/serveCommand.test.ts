import { serveCommand } from "../serveCommand";

test("a Windows server gets the PowerShell form and a note about llmman on the PATH", () => {
  const c = serveCommand("C:\\Program Files\\llmman\\llmman-server.exe", "k1");
  expect(c.command).toBe('$env:LLMMAN_HOST="0.0.0.0"; $env:LLMMAN_API_KEYS="k1"; llmman serve');
  expect(c.note).toContain("PowerShell");
});

test("a server inside a macOS app gets its full path in quotes", () => {
  const exe = "/Applications/llmman.app/Contents/MacOS/llmman";
  expect(serveCommand(exe, "k1").command).toBe(`LLMMAN_HOST=0.0.0.0 LLMMAN_API_KEYS=k1 "${exe}" serve`);
  expect(serveCommand(exe).note).toBeUndefined();
});

test("a Linux server, or none reported, gets the plain form", () => {
  const plain = "LLMMAN_HOST=0.0.0.0 LLMMAN_API_KEYS=<key> llmman serve";
  expect(serveCommand("/usr/local/bin/llmman").command).toBe(plain);
  expect(serveCommand("/home/me/.local/bin/llmman", "<key>").command).toBe(plain);
  expect(serveCommand(undefined).command).toBe(plain);
  expect(serveCommand("").command).toBe(plain);
});
