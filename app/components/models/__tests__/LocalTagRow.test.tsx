import { act, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { alert } from "@/lib/alert";
import { LocalTagRow } from "../LocalTagRow";

jest.mock("expo-symbols", () => ({ SymbolView: () => null }));
jest.mock("@/lib/alert", () => ({ alert: jest.fn() }));
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({
    client: mockClient,
    active: { id: "s", name: "studio", url: "http://10.0.0.5:17434" },
  }),
}));
jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({ local: [], displayName: (id: string) => id }),
}));
jest.mock("@/lib/useOpenChat", () => ({ useOpenChat: () => jest.fn() }));
jest.mock("../ModelsTabContext", () => ({
  ...jest.requireActual("../ModelsTabContext"),
  useModelsTab: () => mockTab,
}));

const ID = "docker.io/ai/qwen3.5:0.8b";
const SIZE = 2 * 1024 * 1024 * 1024;
const mockAlert = alert as jest.Mock;
const deleteModel = jest.fn(async () => {});
const storeChanged = jest.fn(async () => {});
const noteRemoved = jest.fn();
let mockClient = { deleteModel };
let mockTab: Record<string, unknown>;

beforeEach(() => {
  mockAlert.mockClear();
  deleteModel.mockClear();
  storeChanged.mockClear();
  noteRemoved.mockClear();
  mockClient = { deleteModel };
  mockTab = {
    details: new Map([[ID.toLowerCase(), { name: ID, size: SIZE }]]),
    storeChanged,
    noteRemoved,
  };
});

it("explains size and unload in the delete confirmation, then reports the removal", async () => {
  await render(<LocalTagRow model={{ id: ID, loaded: true }} />);
  await fireEvent.press(screen.getByRole("button", { name: `Delete ${ID}` }));
  expect(mockAlert).toHaveBeenCalledTimes(1);
  const [title, message, buttons] = mockAlert.mock.calls[0]!;
  expect(title).toBe(`Delete ${ID}?`);
  expect(message).toContain("If it is loaded here, it is also unloaded.");
  expect(message).toContain("local copy (2.0 GB)");
  expect(message).toContain("is removed from this computer");
  const confirm = (buttons as { style?: string; onPress?: () => void }[]).find(
    (b) => b.style === "destructive",
  );
  await act(async () => {
    confirm?.onPress?.();
  });
  await waitFor(() => expect(deleteModel).toHaveBeenCalledWith(ID));
  expect(noteRemoved).toHaveBeenCalledWith(ID, SIZE);
  expect(storeChanged).toHaveBeenCalled();
});

it("omits size and loaded wording when they are unknown", async () => {
  mockTab = { details: new Map(), storeChanged, noteRemoved };
  await render(<LocalTagRow model={{ id: ID, loaded: false }} />);
  await fireEvent.press(screen.getByRole("button", { name: `Delete ${ID}` }));
  const [, message, buttons] = mockAlert.mock.calls[0]!;
  expect(message).not.toContain("unloads");
  expect(message).not.toContain("local copy (");
  expect(message).toContain("You can pull it again later.");
  const confirm = (buttons as { style?: string; onPress?: () => void }[]).find(
    (b) => b.style === "destructive",
  );
  await act(async () => {
    confirm?.onPress?.();
  });
  await waitFor(() => expect(noteRemoved).toHaveBeenCalledWith(ID, 0));
});
