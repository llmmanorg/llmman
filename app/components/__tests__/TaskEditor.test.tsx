import { fireEvent, render, screen } from "@testing-library/react-native";

import TaskEditor from "@/app/(drawer)/tasks/[id]";

let mockParams: Record<string, unknown>;
const mockRouter = { push: jest.fn(), replace: jest.fn(), navigate: jest.fn(), back: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
  Stack: { Screen: () => null },
  useLocalSearchParams: () => mockParams,
}));

jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({ selected: "selected-model", displayName: (ref: string) => `name of ${ref}` }),
}));
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ active: { url: "http://127.0.0.1:17434", name: "" } }),
}));
jest.mock("@/lib/gems", () => ({ useGems: () => ({ gems: [] }) }));
jest.mock("@/lib/modelChoice", () => ({ chooseModel: jest.fn() }));
jest.mock("@/lib/tasks/notify", () => ({ requestNotificationAccess: jest.fn(async () => true) }));
const mockUpdate = jest.fn(async () => []);
jest.mock("@/lib/tasks/store", () => ({
  ...jest.requireActual("@/lib/tasks/store"),
  useTasks: () => [],
  updateTasks: (...a: unknown[]) => (mockUpdate as (...x: unknown[]) => Promise<unknown[]>)(...a),
}));

beforeEach(() => {
  jest.clearAllMocks();
  mockParams = { id: "new" };
});

it("a plain new task is empty and starts with the model in use", async () => {
  await render(<TaskEditor />);
  expect(screen.getByLabelText("Title").props.value).toBe("");
  expect(screen.getByLabelText("Prompt").props.value).toBe("");
  expect(screen.getByLabelText("Model").props.value).toBe("name of selected-model");
});

it("the prompt bar's Task mode fills in the prompt, a title and the model, and saves nothing", async () => {
  mockParams = {
    id: "new",
    prompt: "Summarize the top tech news",
    title: "Summarize the top tech",
    model: "chat-model",
  };
  await render(<TaskEditor />);
  expect(screen.getByLabelText("Title").props.value).toBe("Summarize the top tech");
  expect(screen.getByLabelText("Prompt").props.value).toBe("Summarize the top tech news");
  expect(screen.getByLabelText("Model").props.value).toBe("name of chat-model");
  expect(mockUpdate).not.toHaveBeenCalled();
  await fireEvent.press(screen.getByRole("button", { name: "Save" }));
  expect(mockUpdate).toHaveBeenCalledTimes(1);
});

it("a link llmman://tasks/new?prompt=… suggests the title from the prompt's first words", async () => {
  mockParams = { id: "new", prompt: "water the plants every morning before work" };
  await render(<TaskEditor />);
  expect(screen.getByLabelText("Title").props.value).toBe("Water the plants every morning before");
  expect(screen.getByLabelText("Model").props.value).toBe("name of selected-model");
});

it("ignores a repeated parameter instead of showing a list", async () => {
  mockParams = { id: "new", prompt: ["a", "b"] };
  await render(<TaskEditor />);
  expect(screen.getByLabelText("Prompt").props.value).toBe("");
});
