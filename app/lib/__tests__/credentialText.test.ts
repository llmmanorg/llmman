import { credentialLine } from "../credentialText";

test("no credential is not connected", () => {
  expect(credentialLine({ key_usable: false })).toEqual({
    text: "Not connected",
    tone: "none",
    signedIn: false,
  });
});

test("a stored login says what kind it is and can be signed out", () => {
  expect(
    credentialLine({ key_set: true, key_usable: true, credential: { kind: "oauth", state: "ready" } }),
  ).toEqual({ text: "Connected (OAuth)", tone: "ok", signedIn: true });
  expect(
    credentialLine({ key_set: true, key_usable: true, credential: { kind: "api_key", state: "ready" } }).text,
  ).toBe("Connected (API key)");
  // A lapsed access token the next request renews is still connected.
  expect(
    credentialLine({ key_set: true, key_usable: true, credential: { kind: "oauth", state: "refresh" } }).tone,
  ).toBe("ok");
});

test("a stored cloud login can be signed out, one found on the machine cannot", () => {
  const cloud = (stored: boolean) =>
    credentialLine({
      key_set: true,
      key_usable: true,
      credential: { kind: "client_credentials", state: "ready", stored },
    });
  expect(cloud(true).signedIn).toBe(true);
  expect(cloud(false).signedIn).toBe(false);
  expect(
    credentialLine({ key_set: true, key_usable: true, credential: { kind: "aws_sigv4", state: "ready" } })
      .signedIn,
  ).toBe(false);
});

test("an expired login asks to sign in again", () => {
  const line = credentialLine({
    key_set: false,
    key_usable: false,
    credential: { kind: "token", state: "expired" },
  });
  expect(line).toEqual({ text: "Expired (token), sign in again", tone: "warn", signedIn: true });
});

test("a key in the environment is set but not something Sign out removes", () => {
  const line = credentialLine({
    key_set: true,
    key_usable: true,
    credential: { kind: "env", state: "ready" },
  });
  expect(line).toEqual({ text: "Connected (environment variable)", tone: "ok", signedIn: false });
  expect(credentialLine({ key_set: true, key_usable: false }).text).toBe("Key set, not usable from here");
});
