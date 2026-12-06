import { render, screen } from "@testing-library/react-native";

import LiveScreen from "@/app/live";

jest.mock("expo-keep-awake", () => ({ useKeepAwake: () => {} }));
jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));
jest.mock("expo-router", () => ({
  router: { push: jest.fn(), replace: jest.fn(), back: jest.fn(), canGoBack: () => true },
  Stack: { Screen: () => null },
  useLocalSearchParams: () => ({ conversation: "a" }),
}));
jest.mock("@/components/live/Orb", () => ({ Orb: () => null }));
jest.mock("@/lib/chatStore", () => ({
  getConversationState: () => ({ conv: null }),
  openConversation: jest.fn(async () => null),
  useConversation: () => ({ conv: null, phase: "idle" }),
}));
jest.mock("@/lib/ServersContext", () => ({ useServers: () => ({ active: null }) }));
jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({ selected: "m", displayName: (ref: string) => ref }),
}));
jest.mock("@/lib/voice/useLive", () => ({
  useLive: () => ({
    phase: "listening",
    heard: "",
    reply: "",
    level: 0,
    note: "",
    muted: false,
    tap: jest.fn(),
    mute: jest.fn(),
    unmute: jest.fn(),
    end: jest.fn(),
  }),
}));

it("Live has no prompt bar and no Chat / Task toggle", async () => {
  await render(<LiveScreen />);
  expect(screen.getByText("Listening")).toBeTruthy();
  expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
  expect(screen.queryByRole("radio", { name: "Chat" })).toBeNull();
  expect(screen.queryByPlaceholderText(/Ask llmman|Describe a task/)).toBeNull();
});
