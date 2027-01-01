import { fireEvent, render, screen } from "@testing-library/react-native";

import { DeletedBanner, LocalStorageSummary } from "../StorageSummary";

jest.mock("expo-symbols", () => ({ SymbolView: () => null }));

const GiB = 1024 * 1024 * 1024;
const MiB = 1024 * 1024;

it("shows stored model totals, repository count, and unknown sizes", async () => {
  const stored = {
    "hf.co/o/One:Q4": 2 * GiB,
    "hf.co/o/One:Q8": 512 * MiB,
    "docker.io/ai/Two:latest": 0,
  };
  await render(<LocalStorageSummary stored={stored} running={[]} />);
  expect(screen.getByText("Local storage")).toBeTruthy();
  expect(screen.getByText("2.5 GB")).toBeTruthy();
  expect(screen.getByText("3 models · 2 repositories · size unknown for 1")).toBeTruthy();
  expect(
    screen.getByLabelText(
      "Local model storage: 2.5 GB across 3 models in 2 repositories, size unknown for 1, loaded: none",
    ),
  ).toBeTruthy();
  expect(screen.getByText("Deleting a model removes its local copy from this computer.")).toBeTruthy();
});

it("shows engine-reported memory, VRAM and context from local rows", async () => {
  const running = [
    {
      name: "One:Q4",
      size: 7 * GiB,
      size_vram: 5 * GiB,
      context_length: 16384,
      processor: "llama-server (local), 71% GPU",
    },
    {
      name: "Two:Q4",
      size: 2 * GiB,
      size_vram: 1 * GiB,
      context_length: 32768,
      processor: "llama-server (local), 50% GPU",
    },
  ];
  await render(<LocalStorageSummary stored={{}} running={running} />);
  expect(
    screen.getByLabelText(
      "Local model storage: 0 B across 0 models in 0 repositories, loaded: 2 models, 9.0 GB memory, 6.0 GB VRAM, 16K, 32K context",
    ),
  ).toBeTruthy();
  expect(screen.getByText("Loaded 2 models · 9.0 GB memory · 6.0 GB VRAM · 16K, 32K context")).toBeTruthy();
});

it("shows dashes for values a silent engine did not report, and zero VRAM for CPU only", async () => {
  await render(
    <LocalStorageSummary
      stored={{}}
      running={[{ name: "silent", size: 2 * GiB, size_vram: 0, processor: "vllm (local)" }]}
    />,
  );
  expect(
    screen.getByLabelText(
      "Local model storage: 0 B across 0 models in 0 repositories, loaded: 1 model, — memory, — VRAM, — context",
    ),
  ).toBeTruthy();
  await render(
    <LocalStorageSummary
      stored={{}}
      running={[
        {
          name: "cpu",
          size: 3 * GiB,
          size_vram: 0,
          context_length: 8192,
          processor: "llama-server (local), 0% GPU",
        },
      ]}
    />,
  );
  expect(
    screen.getByLabelText(
      "Local model storage: 0 B across 0 models in 0 repositories, loaded: 1 model, 3.0 GB memory, 0 B VRAM, 8K context",
    ),
  ).toBeTruthy();
  await render(<LocalStorageSummary stored={{}} running={null} />);
  expect(
    screen.getByLabelText("Local model storage: 0 B across 0 models in 0 repositories, loaded: unknown"),
  ).toBeTruthy();
});

it("confirms a deletion with its size and lets the banner be dismissed", async () => {
  const onDismiss = jest.fn();
  await render(
    <DeletedBanner removed={{ id: "hf.co/o/Qwen-GGUF:Q4_K_M", bytes: 2 * GiB }} onDismiss={onDismiss} />,
  );
  expect(screen.getByText("Deleted Qwen-GGUF:Q4_K_M")).toBeTruthy();
  expect(screen.getByText("Its 2.0 GB local copy was removed.")).toBeTruthy();
  fireEvent.press(screen.getByRole("button", { name: "Dismiss deletion notice" }));
  expect(onDismiss).toHaveBeenCalledTimes(1);
});

it("still confirms a deletion when the model's size was unknown", async () => {
  await render(<DeletedBanner removed={{ id: "hf.co/o/Tiny:latest", bytes: 0 }} onDismiss={jest.fn()} />);
  expect(screen.getByText("Its local copy was removed from this computer.")).toBeTruthy();
});
