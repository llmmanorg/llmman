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
  samples: [],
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

it("shows download speed and time left while pulling, and hides them when done", async () => {
  const now = Date.now();
  const MB = 1024 * 1024;
  const GB = 1024 * MB;
  const completed = Math.round(1.2 * GB);
  const total = Math.round(4.7 * GB);
  const pulling: Pull = {
    ref: REF,
    status: "pulling",
    total,
    completed,
    samples: [
      { at: now - 2000, completed: completed - 76 * MB },
      { at: now, completed },
    ],
    notices: [],
    done: false,
    error: null,
  };
  const view = await panel(pulling);
  expect(screen.getByText("1.2 GB of 4.7 GB · 25% · 38 MB/s · about 2 min left")).toBeTruthy();

  await view.rerender(
    <PullPanel
      pull={{ ...pulling, done: true }}
      onStop={jest.fn()}
      onRetry={jest.fn()}
      onDismiss={jest.fn()}
    />,
  );
  expect(screen.getByText("1.2 GB of 4.7 GB · 25%")).toBeTruthy();
  expect(screen.queryByText(/MB\/s|min left/)).toBeNull();
});
