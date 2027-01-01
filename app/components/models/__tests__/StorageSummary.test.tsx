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
  await render(<LocalStorageSummary stored={stored} />);
  expect(screen.getByText("Local storage")).toBeTruthy();
  expect(screen.getByText("2.5 GB")).toBeTruthy();
  expect(screen.getByText("3 models · 2 repositories · size unknown for 1")).toBeTruthy();
  expect(
    screen.getByLabelText(
      "Local model storage: 2.5 GB across 3 models in 2 repositories, size unknown for 1",
    ),
  ).toBeTruthy();
  expect(screen.getByText("Deleting a model removes its local copy from this computer.")).toBeTruthy();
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
