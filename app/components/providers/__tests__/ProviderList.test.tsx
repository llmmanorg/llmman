import { act, fireEvent, render, screen } from "@testing-library/react-native";

import { ApiClient } from "@/api/client";
import { fakeFetch, json, response } from "@/test/fakeFetch";

import { ProviderList } from "../ProviderList";

const mockRouter = { push: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
  useFocusEffect: (cb: () => void | (() => void)) => {
    require("react").useEffect(cb, [cb]);
  },
}));
const mockAlert = jest.fn();
jest.mock("@/lib/alert", () => ({ alert: (...a: unknown[]) => mockAlert(...a) }));
const mockRefresh = jest.fn(async () => {});
jest.mock("@/lib/ModelsContext", () => ({ useModels: () => ({ refresh: mockRefresh }) }));
let mockClient: ApiClient;
const mockActive = { url: "http://127.0.0.1:17434", name: "" };
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ client: mockClient, active: mockActive }),
}));

const providers = [
  { id: "groq", name: "Groq", key_usable: false },
  {
    id: "openai",
    name: "OpenAI",
    key_usable: true,
    key_set: true,
    credential: { kind: "oauth", state: "ready" },
  },
  {
    id: "anthropic",
    name: "Anthropic",
    key_usable: false,
    key_set: true,
    credential: { kind: "api_key", state: "expired" },
  },
  { id: "google", name: "Google", key_usable: false },
];

function serve() {
  const { fetch, calls } = fakeFetch((url, init) =>
    init.method === "DELETE"
      ? response(
          JSON.stringify({
            id: "openai",
            removed: true,
            key_usable: false,
            env_override: false,
            config_key: false,
          }),
        )
      : json({ providers }),
  );
  mockClient = new ApiClient({ url: "http://127.0.0.1:17434" }, fetch);
  return calls;
}

beforeEach(() => jest.clearAllMocks());

it("pins Anthropic, OpenAI and Google first and says what each holds", async () => {
  serve();
  await render(<ProviderList />);
  await screen.findByText("Main providers");
  const names = screen
    .getAllByRole("button")
    .map((b) => b.props.accessibilityLabel as string)
    .filter((n) => n.includes(", "));
  expect(names.slice(0, 3)).toEqual([
    "Anthropic, Expired (API key), sign in again",
    "OpenAI, Connected (OAuth)",
    "Google, Not connected",
  ]);
});

it("a stored login has Sign in again and Sign out; Sign out confirms, then uses DELETE login", async () => {
  const calls = serve();
  await render(<ProviderList then="chat" />);
  await screen.findByText("Main providers");
  await fireEvent.press(screen.getByRole("button", { name: "Sign in again to OpenAI" }));
  expect(mockRouter.push).toHaveBeenCalledWith({
    pathname: "/provider-key",
    params: { id: "openai", name: "OpenAI", env: "", then: "chat" },
  });
  await fireEvent.press(screen.getByRole("button", { name: "Sign out of OpenAI" }));
  const [title, , buttons] = mockAlert.mock.calls[0] as [
    string,
    string,
    { text: string; onPress?: () => void }[],
  ];
  expect(title).toBe("Sign out of OpenAI?");
  await act(async () => buttons.find((b) => b.text === "Sign out")!.onPress!());
  expect(
    calls.some((c) => c.init.method === "DELETE" && c.url.endsWith("/llmman/providers/openai/login")),
  ).toBe(true);
  expect(mockRefresh).toHaveBeenCalled();
});

it("a provider with no credential has no Sign out", async () => {
  serve();
  await render(<ProviderList />);
  await screen.findByText("Main providers");
  expect(screen.queryByRole("button", { name: "Sign out of Groq" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Sign out of Google" })).toBeNull();
});
