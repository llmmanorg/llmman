import { fireEvent, render, screen } from "@testing-library/react-native";

import { ApiError } from "@/api/client";

import { ModelCardView } from "../ModelCard";
import type { CardEntry, ModelsTabState } from "../ModelsTabContext";

const mockStartPull = jest.fn(() => true);
let mockTab: Partial<ModelsTabState>;

jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("expo-symbols", () => ({ SymbolView: () => null }));
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ client: null, active: { id: "s", name: "studio", url: "http://10.0.0.5:17434" } }),
}));
jest.mock("../ModelsTabContext", () => ({
  ...jest.requireActual("../ModelsTabContext"),
  useModelsTab: () => mockTab,
}));

const NAME = "hf.co/o/gated";
const FIELD = "Hugging Face token (optional)";
const hubRefused = (status: number) =>
  new ApiError(`HF model info: GET https://huggingface.co/api/models/o/gated: HTTP ${status}`, 502, "http");

function open(card: CardEntry, picked?: string) {
  mockTab = {
    local: [],
    memory: 0,
    pull: null,
    card: () => card,
    picked: () => picked,
    noticesFor: () => [],
    loadCard: jest.fn(),
    startPull: mockStartPull,
    dismissPull: jest.fn(),
    stopWatching: jest.fn(),
  };
  return render(<ModelCardView name={NAME} />);
}

beforeEach(() => mockStartPull.mockClear());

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
  await open(hubRefused(403), `${NAME}:Q4_K_M`);
  await fireEvent.press(screen.getByRole("button", { name: /^Pull Q4_K_M/ }));
  expect(mockStartPull).toHaveBeenCalledWith(`${NAME}:Q4_K_M`, "");
});

it("offers no pull when the card fails for another reason", async () => {
  await open(new ApiError("could not reach http://10.0.0.5:17434", 0, "network"));
  expect(screen.queryByLabelText(FIELD)).toBeNull();
  expect(screen.queryByRole("button", { name: /^Pull/ })).toBeNull();
});
