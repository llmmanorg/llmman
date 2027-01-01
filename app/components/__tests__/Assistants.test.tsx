import { fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import Assistants from "@/app/(drawer)/assistants/index";
import type { Assistant } from "@/lib/assistants/types";
import { createAssistant } from "@/lib/assistants/store";

const mockRouter = { push: jest.fn(), replace: jest.fn(), navigate: jest.fn(), back: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
}));

jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({ displayName: (ref: string) => `name of ${ref}` }),
}));
const mockOpenAssistantChat = jest.fn();
jest.mock("@/lib/useOpenAssistantChat", () => ({
  useOpenAssistantChat: () => mockOpenAssistantChat,
}));
const mockConfirmDelete = jest.fn((_title: string, _message: string, onConfirm: () => unknown) =>
  onConfirm(),
);
jest.mock("@/lib/alert", () => ({
  confirmDelete: (...a: [string, string, () => unknown]) => mockConfirmDelete(...a),
}));

let mockAssistants: Assistant[] = [];
const mockUpdate = jest.fn(async (fn: (list: Assistant[]) => Assistant[]) => {
  mockAssistants = fn(mockAssistants);
  return mockAssistants;
});
jest.mock("@/lib/assistants/store", () => ({
  ...jest.requireActual("@/lib/assistants/store"),
  useAssistantsState: () => ({ status: "ready", list: mockAssistants }),
  loadAssistants: jest.fn(async () => mockAssistants),
  updateAssistants: (fn: (list: Assistant[]) => Assistant[]) => mockUpdate(fn),
}));

beforeEach(() => {
  jest.clearAllMocks();
  mockAssistants = [];
});

it("shows the empty state and opens the editor for a new assistant", async () => {
  await render(<Assistants />);
  expect(screen.getByText(/No assistants yet/)).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "New assistant" }));
  expect(mockRouter.push).toHaveBeenCalledWith({ pathname: "/assistants/[id]", params: { id: "new" } });
});

it("lists profiles with their model and notes size, and starts a chat or edits them", async () => {
  const assistant = createAssistant(
    { name: "Editor", instructions: "Keep it concise.", notes: "Uses sources.", model: "m" },
    1,
    "a1",
  );
  mockAssistants = [assistant];
  await render(<Assistants />);
  expect(screen.getByText("Editor")).toBeTruthy();
  expect(screen.getByText("Keep it concise.")).toBeTruthy();
  expect(screen.getByText("name of m · 13 characters of notes")).toBeTruthy();

  await fireEvent.press(screen.getByRole("button", { name: "New chat" }));
  expect(mockOpenAssistantChat).toHaveBeenCalledWith(assistant);

  await fireEvent.press(screen.getByRole("button", { name: "Edit" }));
  expect(mockRouter.push).toHaveBeenCalledWith({ pathname: "/assistants/[id]", params: { id: "a1" } });

  await fireEvent.press(screen.getByRole("button", { name: "Delete" }));
  await waitFor(() => expect(mockAssistants).toEqual([]));
  expect(mockConfirmDelete).toHaveBeenCalledWith(
    'Delete "Editor"?',
    "Its past chats stay in your conversations.",
    expect.anything(),
  );
});
