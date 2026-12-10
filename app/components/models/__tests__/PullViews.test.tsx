import { fireEvent, render, screen } from "@testing-library/react-native";

import { ApiError } from "@/api/client";

import { PullPanel } from "../PullViews";
import type { Pull } from "../ModelsTabContext";

jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("expo-symbols", () => ({ SymbolView: () => null }));
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ active: { id: "s", name: "studio", url: "http://10.0.0.5:17434" } }),
}));

const REF = "hf.co/o/gated:Q4_K_M";
const failed = (message: string): Pull => ({
  ref: REF,
  status: "",
  total: 0,
  completed: 0,
  notices: [],
  done: false,
  error: new ApiError(message, 200, "protocol"),
});
const DENIED =
  "hf.co/o/gated:Q4_K_M: Hugging Face answered 401 and no token was sent: the repository is gated or private (or does not exist); pass one with --hf-token or --hf-token-file, set HF_TOKEN in the environment of the command, run `llmman login hf.co`, or fill in the Hugging Face token field in the Web UI: HF model info: GET https://huggingface.co/api/models/o/gated: HTTP 401";

function panel(pull: Pull, onRetry = jest.fn()) {
  return render(<PullPanel pull={pull} onStop={jest.fn()} onRetry={onRetry} onDismiss={jest.fn()} />);
}

it("asks for a masked token after Hugging Face refuses, and says why", async () => {
  await panel(failed(DENIED));
  expect(screen.getAllByText(/gated or private/).length).toBeGreaterThan(0);
  expect(screen.getByLabelText("Hugging Face token (optional)").props.secureTextEntry).toBe(true);
});

it("sends the typed token with the retry once and clears the field", async () => {
  const onRetry = jest.fn();
  await panel(failed(DENIED), onRetry);
  const field = screen.getByLabelText("Hugging Face token (optional)");
  await fireEvent.changeText(field, " hf_secret ");
  await fireEvent.press(screen.getByRole("button", { name: "Try again" }));
  expect(onRetry).toHaveBeenCalledWith(" hf_secret ");
  expect(screen.getByLabelText("Hugging Face token (optional)").props.value).toBe("");
});

it("has no token field for other failures", async () => {
  await panel(failed("GET x: HTTP 500"));
  expect(screen.queryByLabelText("Hugging Face token (optional)")).toBeNull();
});
