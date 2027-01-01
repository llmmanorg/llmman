import { act, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import AssistantEditor from "@/app/(drawer)/assistants/[id]";
import type { Assistant } from "@/lib/assistants/types";
import { createAssistant } from "@/lib/assistants/store";

let mockParams: Record<string, unknown>;
const mockRouter = { push: jest.fn(), replace: jest.fn(), navigate: jest.fn(), back: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
  Stack: { Screen: () => null },
  useLocalSearchParams: () => mockParams,
}));

let mockModels: {
  selected: string;
  local: { id: string; loaded?: boolean; kinds: string[] }[];
  displayName: (ref: string) => string;
};
jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => mockModels,
}));
const mockChooseModel = jest.fn();
jest.mock("@/lib/modelChoice", () => ({
  chooseModel: (...a: unknown[]) => mockChooseModel(...a),
}));
const mockConfirmDelete = jest.fn((_title: string, _message: string, onConfirm: () => unknown) =>
  onConfirm(),
);
jest.mock("@/lib/alert", () => ({
  confirmDelete: (...a: [string, string, () => unknown]) => mockConfirmDelete(...a),
}));

let mockAssistants: Assistant[] = [];
let mockStatus: "loading" | "ready" | "error" = "ready";
let mockLoadError: string | undefined;
const mockUpdate = jest.fn(async (fn: (list: Assistant[]) => Assistant[]) => {
  mockAssistants = fn(mockAssistants);
  return mockAssistants;
});
const mockLoad = jest.fn(async () => mockAssistants);
jest.mock("@/lib/assistants/store", () => ({
  ...jest.requireActual("@/lib/assistants/store"),
  useAssistantsState: () => ({ status: mockStatus, list: mockAssistants, error: mockLoadError }),
  loadAssistants: () => mockLoad(),
  updateAssistants: (fn: (list: Assistant[]) => Assistant[]) => mockUpdate(fn),
}));

beforeEach(() => {
  jest.clearAllMocks();
  mockParams = { id: "new" };
  mockAssistants = [];
  mockStatus = "ready";
  mockLoadError = undefined;
  mockModels = {
    selected: "selected-model",
    local: [{ id: "selected-model", loaded: true, kinds: [] }],
    displayName: (ref: string) => `name of ${ref}`,
  };
});

it("waits for the store before rendering the form, then fills the saved profile", async () => {
  mockParams = { id: "a1" };
  mockStatus = "loading";
  const { rerender } = await render(<AssistantEditor />);
  expect(screen.getByLabelText("Loading assistant")).toBeTruthy();
  expect(screen.queryByLabelText("Name")).toBeNull();

  mockStatus = "ready";
  mockAssistants = [
    createAssistant(
      { name: "Old", instructions: "Old instructions", notes: "Old notes", model: "m" },
      100,
      "a1",
    ),
  ];
  await rerender(<AssistantEditor />);
  expect(screen.getByLabelText("Name").props.value).toBe("Old");
  expect(screen.getByLabelText("Instructions").props.value).toBe("Old instructions");
  expect(screen.getByLabelText("Notes").props.value).toBe("Old notes");
});

it("says when an id does not exist instead of showing a blank form", async () => {
  mockParams = { id: "missing" };
  await render(<AssistantEditor />);
  expect(screen.getByText("This assistant no longer exists.")).toBeTruthy();
  expect(screen.queryByLabelText("Name")).toBeNull();
});

it("shows a load error with a retry", async () => {
  mockStatus = "error";
  mockLoadError = "Storage blocked";
  await render(<AssistantEditor />);
  expect(screen.getByText(/Couldn't load assistants/)).toBeTruthy();
  expect(screen.getByText("Storage blocked")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Try again" }));
  expect(mockLoad).toHaveBeenCalled();
});

it("a new assistant starts with a chat model and saves the profile", async () => {
  await render(<AssistantEditor />);
  expect(screen.getByLabelText("Name").props.value).toBe("");
  expect(screen.getByLabelText("Instructions").props.value).toBe("");
  expect(screen.getByLabelText("Notes").props.value).toBe("");
  expect(screen.getByLabelText("Model").props.value).toBe("name of selected-model");
  expect(screen.getByRole("button", { name: "Save" }).props.accessibilityState.disabled).toBe(true);

  await fireEvent.changeText(screen.getByLabelText("Name"), " Editor ");
  await fireEvent.changeText(screen.getByLabelText("Instructions"), " Keep it concise. ");
  await fireEvent.changeText(screen.getByLabelText("Notes"), " Prefers sources. ");
  expect(screen.getByText(/16 characters, copied after/)).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mockUpdate).toHaveBeenCalledTimes(1));
  expect(mockAssistants[0]).toMatchObject({
    name: "Editor",
    instructions: "Keep it concise.",
    notes: "Prefers sources.",
    model: "selected-model",
  });
  expect(mockRouter.back).toHaveBeenCalled();
});

it("never defaults to an image, video or audio model", async () => {
  mockModels = {
    selected: "flux-image",
    local: [
      { id: "flux-image", loaded: true, kinds: ["image"] },
      { id: "chat-model", loaded: false, kinds: [] },
    ],
    displayName: (ref: string) => `name of ${ref}`,
  };
  await render(<AssistantEditor />);
  expect(screen.getByLabelText("Model").props.value).toBe("name of chat-model");

  mockModels = {
    selected: "flux-image",
    local: [{ id: "flux-image", loaded: true, kinds: ["image"] }],
    displayName: (ref: string) => `name of ${ref}`,
  };
  await screen.rerender(<AssistantEditor />);
  expect(screen.getByLabelText("Model").props.value).toBe("Choose a model");
  expect(screen.getByRole("button", { name: "Save" }).props.accessibilityState.disabled).toBe(true);
});

it("lets the model be changed with the model chooser", async () => {
  mockChooseModel.mockResolvedValueOnce("chosen-model");
  await render(<AssistantEditor />);
  await fireEvent.press(screen.getByRole("button", { name: "Choose a model" }));
  await waitFor(() => expect(screen.getByLabelText("Model").props.value).toBe("name of chosen-model"));
  expect(mockChooseModel).toHaveBeenCalledWith(
    expect.objectContaining({ filter: "chat", current: "selected-model" }),
  );
});

it("keeps the draft and shows an error when saving fails, and ignores repeated presses", async () => {
  const pending = Promise.withResolvers<Assistant[]>();
  mockUpdate.mockReturnValueOnce(pending.promise);
  await render(<AssistantEditor />);
  await fireEvent.changeText(screen.getByLabelText("Name"), "Editor");
  const save = screen.getByRole("button", { name: "Save" });
  await fireEvent.press(save);
  await fireEvent.press(save);
  expect(mockUpdate).toHaveBeenCalledTimes(1);

  await act(async () => {
    pending.reject(new Error("Disk full"));
    await Promise.resolve();
  });
  expect(screen.getByText(/Disk full/)).toBeTruthy();
  expect(screen.getByLabelText("Name").props.value).toBe("Editor");
  expect(mockRouter.back).not.toHaveBeenCalled();
});

it("edits an existing assistant without changing its id or creation time", async () => {
  mockAssistants = [
    createAssistant({ name: "Old", instructions: "Old instructions", notes: "", model: "m" }, 100, "a1"),
  ];
  mockParams = { id: "a1" };
  await render(<AssistantEditor />);
  expect(screen.getByLabelText("Name").props.value).toBe("Old");
  await fireEvent.changeText(screen.getByLabelText("Name"), "New");
  await fireEvent.press(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mockAssistants[0]?.name).toBe("New"));
  expect(mockAssistants[0]).toMatchObject({ id: "a1", createdAt: 100, instructions: "Old instructions" });
});

it("deletes an assistant profile and leaves the chat untouched", async () => {
  mockAssistants = [createAssistant({ name: "Editor", instructions: "", notes: "", model: "m" }, 100, "a1")];
  mockParams = { id: "a1" };
  await render(<AssistantEditor />);
  await fireEvent.press(screen.getByRole("button", { name: "Delete" }));
  await waitFor(() => expect(mockAssistants).toEqual([]));
  expect(mockConfirmDelete).toHaveBeenCalledWith(
    'Delete "Editor"?',
    "Its past chats stay in your conversations.",
    expect.anything(),
  );
  expect(mockRouter.back).toHaveBeenCalled();
});
