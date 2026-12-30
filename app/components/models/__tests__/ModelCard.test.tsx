import { fireEvent, render, screen } from "@testing-library/react-native";

import { ApiError } from "@/api/client";
import type { ModelCard } from "@/api/search";
import type { LocalChatModel } from "@/lib/ModelsContext";

import { ModelCardView } from "../ModelCard";
import type { CardEntry, ModelsTabState } from "../ModelsTabContext";

const mockStartPull = jest.fn(() => true);
const mockOpenChat = jest.fn();
let mockTab: Partial<ModelsTabState>;
let mockChatLocal: LocalChatModel[] = [];

jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("expo-symbols", () => ({ SymbolView: () => null }));
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ client: null, active: { id: "s", name: "studio", url: "http://10.0.0.5:17434" } }),
}));
jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({ local: mockChatLocal, displayName: (id: string) => id }),
}));
jest.mock("@/lib/useOpenChat", () => ({ useOpenChat: () => mockOpenChat }));
jest.mock("../ModelsTabContext", () => ({
  ...jest.requireActual("../ModelsTabContext"),
  useModelsTab: () => mockTab,
}));

const NAME = "hf.co/o/gated";
const FIELD = "Hugging Face token (optional)";
const hubRefused = (status: number) =>
  new ApiError(`HF model info: GET https://huggingface.co/api/models/o/gated: HTTP ${status}`, 502, "http");

const chatModel = (id: string, kinds: LocalChatModel["kinds"] = []): LocalChatModel => ({
  id,
  loaded: false,
  capabilities: kinds.length ? kinds : ["completion"],
  kinds,
});

const loadedCard = (variants: ModelCard["variants"]): ModelCard => ({
  name: NAME,
  page: "https://huggingface.co/o/gated",
  variants,
});

function open(
  card: CardEntry,
  {
    picked,
    local = [],
    chatLocal = [],
  }: { picked?: string; local?: ModelsTabState["local"]; chatLocal?: LocalChatModel[] } = {},
) {
  mockChatLocal = chatLocal;
  mockTab = {
    local,
    details: new Map(),
    memory: 0,
    pull: null,
    card: () => card,
    picked: () => picked,
    noticesFor: () => [],
    loadCard: jest.fn(),
    storeChanged: jest.fn(),
    startPull: mockStartPull,
    dismissPull: jest.fn(),
    stopWatching: jest.fn(),
  };
  return render(<ModelCardView name={NAME} />);
}

beforeEach(() => {
  mockStartPull.mockClear();
  mockOpenChat.mockClear();
  mockChatLocal = [];
});

it.each([401, 403, 404])(
  "pulls with a typed token when Hugging Face answers %s for the card",
  async (status) => {
    await open(hubRefused(status));
    expect(screen.getByText("Could not load this model")).toBeTruthy();
    expect(screen.getByLabelText(FIELD).props.secureTextEntry).toBe(true);
    await fireEvent.changeText(screen.getByLabelText(FIELD), "hf_secret");
    await fireEvent.press(screen.getByRole("button", { name: /^Pull latest/ }));
    expect(mockStartPull).toHaveBeenCalledWith(NAME, "hf_secret");
    expect(screen.getByLabelText(FIELD).props.value).toBe("");
  },
);

it("pulls the tag a typed reference picked", async () => {
  await open(hubRefused(403), { picked: `${NAME}:Q4_K_M` });
  await fireEvent.press(screen.getByRole("button", { name: /^Pull Q4_K_M/ }));
  expect(mockStartPull).toHaveBeenCalledWith(`${NAME}:Q4_K_M`, "");
});

it("offers no pull when the card fails for another reason", async () => {
  await open(new ApiError("could not reach http://10.0.0.5:17434", 0, "network"));
  expect(screen.queryByLabelText(FIELD)).toBeNull();
  expect(screen.queryByRole("button", { name: /^Pull/ })).toBeNull();
});

it("offers Chat for an installed chat model and opens a chat with its stored id", async () => {
  const variant = { name: `${NAME}:Q4_K_M`, tag: "Q4_K_M", size: 1024, default: true };
  const storedId = `${NAME}:latest`;
  await open(loadedCard([variant]), {
    local: [{ id: storedId, loaded: false }],
    chatLocal: [chatModel(storedId)],
  });
  const button = screen.getByRole("button", { name: "Chat" });
  expect(button.props.accessibilityState).toMatchObject({ disabled: false });
  expect(screen.getByText("Q4_K_M is on this computer")).toBeTruthy();
  await fireEvent.press(button);
  expect(mockOpenChat).toHaveBeenCalledWith(storedId);
  expect(mockStartPull).not.toHaveBeenCalled();
});

it("words the button Generate for an installed media generation model", async () => {
  const id = `${NAME}:fp16`;
  await open(loadedCard([{ name: id, tag: "fp16", size: 1024, default: true }]), {
    local: [{ id, loaded: false }],
    chatLocal: [chatModel(id, ["image"])],
  });
  const button = screen.getByRole("button", { name: "Generate" });
  expect(button.props.accessibilityState).toMatchObject({ disabled: false });
  expect(screen.getByText("fp16 is on this computer")).toBeTruthy();
  await fireEvent.press(button);
  expect(mockOpenChat).toHaveBeenCalledWith(id);
});

it("still offers Pull when the chosen version is not installed", async () => {
  const id = `${NAME}:Q4_K_M`;
  await open(loadedCard([{ name: id, tag: "Q4_K_M", size: 1024, default: true }]));
  const button = screen.getByRole("button", { name: /^Pull Q4_K_M/ });
  expect(button.props.accessibilityState).toMatchObject({ disabled: false });
  expect(screen.queryByRole("button", { name: /^(Chat|Generate)$/ })).toBeNull();
  await fireEvent.press(button);
  expect(mockStartPull).toHaveBeenCalledWith(id, "");
});

it("keeps the button disabled when an installed model is missing from the chat list", async () => {
  const id = `${NAME}:embed`;
  await open(loadedCard([{ name: id, tag: "embed", size: 1024, default: true }]), {
    local: [{ id, loaded: false }],
    chatLocal: [],
  });
  const button = screen.getByRole("button", { name: "embed is on this computer" });
  expect(button.props.accessibilityState).toMatchObject({ disabled: true });
  expect(screen.queryByRole("button", { name: /^(Chat|Generate)$/ })).toBeNull();
});
