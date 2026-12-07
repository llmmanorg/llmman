import { fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { ApiClient } from "@/api/client";
import type { LoginMethod } from "@/api/logins";
import { method } from "@/test/loginMethod";
import { fakeFetch, json } from "@/test/fakeFetch";

import { SignIn } from "../SignIn";

jest.mock("expo-clipboard", () => ({ getStringAsync: async () => "", setStringAsync: async () => true }));
jest.mock("@/lib/openUrl", () => ({ openUrl: async () => true }));

let mockClient: ApiClient;
const mockActive = { url: "http://127.0.0.1:17434", name: "" };
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ client: mockClient, active: mockActive }),
}));

const token = (label: string) => [{ field: "token" as const, name: "token", label, required: true }];

function serve(methods: LoginMethod[], loopback = true) {
  const { fetch } = fakeFetch(() => json({ id: "x", loopback, methods }));
  mockClient = new ApiClient({ url: "http://127.0.0.1:17434" }, fetch);
}

const view = (id: string, over: Partial<Parameters<typeof SignIn>[0]> = {}) =>
  render(
    <SignIn
      provider={{ id, name: id }}
      session={null}
      state={{ phase: "idle" }}
      credential={null}
      onSignOut={jest.fn()}
      signingOut={false}
      {...over}
    />,
  );

it("Anthropic: the API key open, the Claude subscription as a second tab", async () => {
  serve([
    method("setup-token", "secret", { default: true, inputs: token("Setup token") }),
    method("import-claude", "local"),
    method("key", "secret", { inputs: token("API key") }),
  ]);
  await view("anthropic");
  await screen.findByPlaceholderText("API key");
  expect(screen.getByRole("tab", { name: "API key" }).props.accessibilityState.selected).toBe(true);
  await fireEvent.press(screen.getByRole("tab", { name: "Claude subscription" }));
  expect(screen.getByText(/uses your Claude subscription/)).toBeTruthy();
});

it("a device-code provider: the code method first, the others under Other ways to sign in, local ones under Advanced", async () => {
  serve([
    method("device", "device", { default: true }),
    method("key", "secret", { inputs: token("API key") }),
    method("import-codex", "local"),
  ]);
  await view("openai-chatgpt");
  await screen.findByRole("button", { name: "Sign in with openai-chatgpt" });
  expect(screen.getByText("Other ways to sign in")).toBeTruthy();
  expect(screen.queryByPlaceholderText("API key")).toBeNull();
  await fireEvent.press(screen.getByRole("button", { name: "API key" }));
  expect(screen.getByPlaceholderText("API key")).toBeTruthy();
  expect(screen.queryByText(/reads files and tools/)).toBeNull();
  await fireEvent.press(screen.getByRole("button", { name: "Advanced" }));
  await fireEvent.press(screen.getByRole("button", { name: "Reuse the Codex login" }));
  expect(screen.getByText(/reads files and tools on this phone/)).toBeTruthy();
});

it("a browser sign-in from a client that is not on the computer shows the daemon's message", async () => {
  serve(
    [method("oauth", "browser", { default: true, unavailable: "Finish on the computer running llmman." })],
    false,
  );
  await view("openrouter");
  await screen.findByText("Finish on the computer running llmman.");
  expect(screen.queryByRole("button", { name: /Sign in with/ })).toBeNull();
});

it("a stored login offers Sign out and says what it is", async () => {
  serve([method("key", "secret", { default: true, inputs: token("API key") })]);
  const out = jest.fn();
  await view("anthropic", {
    credential: { key_set: true, key_usable: true, credential: { kind: "api_key", state: "ready" } },
    onSignOut: out,
  });
  await screen.findByPlaceholderText("API key");
  expect(screen.getByText("Connected (API key)")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Sign out" }));
  expect(out).toHaveBeenCalled();
});

it("a daemon that cannot list methods says so", async () => {
  const { fetch } = fakeFetch(() => json({ error: "nope" }, 500));
  mockClient = new ApiClient({ url: "http://127.0.0.1:17434" }, fetch);
  await view("anthropic");
  await waitFor(() => expect(screen.getByText("Couldn't list the sign-in methods")).toBeTruthy());
});
