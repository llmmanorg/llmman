import { fireEvent, render, screen } from "@testing-library/react-native";
import { Platform } from "react-native";

import Setup from "@/app/setup";
import { resetFirstRun, settledScreen } from "@/lib/firstRun";

const mockRouter = { push: jest.fn(), replace: jest.fn(), navigate: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
  Stack: { Screen: () => null },
  useFocusEffect: () => {},
}));
jest.mock("@/components/providers/ProviderList", () => ({
  openSignIn: (p: { id: string; name: string }, then?: string) =>
    mockRouter.push({ pathname: "/provider-key", params: { id: p.id, name: p.name, then } }),
  ProviderList: () => {
    const { Text } = require("react-native");
    return <Text>the provider list</Text>;
  },
}));
const mockActive = { url: "http://127.0.0.1:17434", name: "" };
jest.mock("@/lib/ServersContext", () => ({ useServers: () => ({ active: mockActive }) }));

beforeEach(() => {
  jest.clearAllMocks();
  resetFirstRun();
  mockActive.url = "http://127.0.0.1:17434";
  mockActive.name = "";
});

it("asks how to chat and offers the three providers, more providers and a model on this phone", async () => {
  await render(<Setup />);
  expect(screen.getByRole("header", { name: "Choose how to chat" })).toBeTruthy();
  for (const name of ["Anthropic", "OpenAI", "Google", "More providers", "Run a model on this phone"]) {
    expect(screen.getByRole("button", { name })).toBeTruthy();
  }
  expect(screen.getByRole("link", { name: "Use another computer running llmman" })).toBeTruthy();
});

it("says where Google's key comes from", async () => {
  await render(<Setup />);
  expect(screen.getByText("Paste a key from Google AI Studio to use Google's models.")).toBeTruthy();
});

it("a provider card opens its sign-in, and success goes to a new chat", async () => {
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("button", { name: "Google" }));
  expect(mockRouter.push).toHaveBeenCalledWith({
    pathname: "/provider-key",
    params: { id: "google", name: "Google", then: "chat" },
  });
});

it("More providers shows the full list, with a way back", async () => {
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("button", { name: "More providers" }));
  expect(screen.getByText("the provider list")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Back to the choices" }));
  expect(screen.getByRole("button", { name: "Anthropic" })).toBeTruthy();
});

it("a model on this phone opens Models with a small model searched", async () => {
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("button", { name: "Run a model on this phone" }));
  expect(mockRouter.navigate).toHaveBeenCalledWith({ pathname: "/models", params: { q: "smollm2" } });
  expect(
    screen.getByText("Download a small model such as smollm2 to this phone and chat without an account."),
  ).toBeTruthy();
});

it("a model on the same computer on the web says this computer", async () => {
  const platform = jest.replaceProperty(Platform, "OS", "web");
  try {
    await render(<Setup />);
    expect(screen.getByRole("button", { name: "Run a model on this computer" })).toBeTruthy();
    expect(
      screen.getByText(
        "Download a small model such as smollm2 to this computer and chat without an account.",
      ),
    ).toBeTruthy();
  } finally {
    platform.restore();
  }
});

it("names the server the model is downloaded to", async () => {
  mockActive.url = "http://192.168.1.20:17434";
  mockActive.name = "studio-pc";
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("button", { name: "Run a model on studio-pc" }));
  expect(mockRouter.navigate).toHaveBeenCalledWith({ pathname: "/models", params: { q: "smollm2" } });
  expect(
    screen.getByText("Download a small model such as smollm2 to studio-pc and chat without an account."),
  ).toBeTruthy();
});

it("keeps a long server name whole on the model card", async () => {
  const name = "taha-workstation-living-room-mini-pc";
  mockActive.url = "http://192.168.1.20:17434";
  mockActive.name = name;
  await render(<Setup />);
  expect(screen.getByRole("button", { name: `Run a model on ${name}` })).toBeTruthy();
  expect(
    screen.getByText(`Download a small model such as smollm2 to ${name} and chat without an account.`),
  ).toBeTruthy();
});

it("another computer is the Connect form", async () => {
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("link", { name: "Use another computer running llmman" }));
  expect(mockRouter.push).toHaveBeenCalledWith("/connect");
});

it("Skip for now goes home and Set up is not offered again", async () => {
  await render(<Setup />);
  await fireEvent.press(screen.getByRole("button", { name: "Skip for now" }));
  expect(mockRouter.replace).toHaveBeenCalledWith("/");
  expect(settledScreen("http://127.0.0.1:17434")).toBe("home");
});
