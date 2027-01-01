import { renderHook } from "@testing-library/react-native";

import type { Assistant } from "@/lib/assistants/types";
import { useOpenAssistantChat } from "@/lib/useOpenAssistantChat";

const mockNavigate = jest.fn();
jest.mock("expo-router", () => ({ router: { navigate: (...a: unknown[]) => mockNavigate(...a) } }));
const mockSelect = jest.fn();
jest.mock("@/lib/ModelsContext", () => ({ useModels: () => ({ select: mockSelect }) }));
const mockEndTemporary = jest.fn();
jest.mock("@/lib/temporaryChat", () => ({ endTemporary: () => mockEndTemporary() }));
const mockRequestNewChat = jest.fn();
jest.mock("@/lib/newChat", () => ({ requestNewChat: (...a: unknown[]) => mockRequestNewChat(...a) }));

const assistant: Assistant = {
  id: "a1",
  name: "Editor",
  instructions: "Keep it concise.",
  notes: "",
  model: "m",
  createdAt: 1,
  updatedAt: 1,
};

beforeEach(() => jest.clearAllMocks());

it("starts a home chat request for the assistant with its model selected", async () => {
  const { result } = await renderHook(() => useOpenAssistantChat());
  result.current(assistant);
  expect(mockSelect).toHaveBeenCalledWith("m");
  expect(mockEndTemporary).toHaveBeenCalled();
  expect(mockRequestNewChat).toHaveBeenCalledWith({ assistant: "a1" });
  expect(mockNavigate).toHaveBeenCalledWith("/");
});
