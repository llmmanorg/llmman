import { fireEvent, render, screen } from "@testing-library/react-native";
import { Platform } from "react-native";

import { MessageView } from "../MessageView";
import type { Message } from "@/lib/conversations";

jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));
jest.mock("expo-clipboard", () => ({ setStringAsync: jest.fn() }));
jest.mock("@/components/ActionSheet", () => ({ ActionSheet: () => null }));
jest.mock("@/components/Markdown", () => ({ Markdown: () => null }));
jest.mock("@/components/chat/MediaView", () => ({
  GenerationStatus: () => null,
  MediaResult: () => null,
}));
jest.mock("@/components/chat/SelectTextSheet", () => ({ SelectTextSheet: () => null }));
jest.mock("@/lib/mediaFiles", () => ({
  canSaveToPhotos: () => false,
  downloadMedia: jest.fn(),
  saveToPhotos: jest.fn(),
  shareMedia: jest.fn(),
}));

const assistant = (overrides: Partial<Message> = {}): Message =>
  ({ role: "assistant", content: "Half a reply", ...overrides }) satisfies Partial<Message> as Message;

describe("MessageView Continue button", () => {
  it("shows Continue for a reply cut off at the length limit and calls onContinue", async () => {
    const onContinue = jest.fn();
    await render(
      <MessageView
        message={assistant({ finishReason: "length" })}
        live={false}
        phase="idle"
        onContinue={onContinue}
      />,
    );

    expect(screen.getByText("Cut off at the length limit")).toBeTruthy();
    const button = screen.getByRole("button", { name: "Continue" });
    await fireEvent.press(button);
    expect(onContinue).toHaveBeenCalledTimes(1);
  });

  it("does not show Continue for a normal reply or while streaming live", async () => {
    const onContinue = jest.fn();
    const { rerender } = await render(
      <MessageView
        message={assistant({ finishReason: "stop" })}
        live={false}
        phase="idle"
        onContinue={onContinue}
      />,
    );
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull();

    await rerender(
      <MessageView
        message={assistant({ finishReason: "length" })}
        live={true}
        phase="streaming"
        onContinue={onContinue}
      />,
    );
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull();
  });
});

it("shows an earlier reply's actions when its Copy reply button has focus", async () => {
  jest.replaceProperty(Platform, "OS", "web");
  await render(
    <MessageView
      message={{ role: "assistant", content: "An earlier reply", at: 1 }}
      live={false}
      last={false}
      phase="idle"
    />,
  );
  const copy = screen.getByRole("button", { name: "Copy reply" });
  const actions = screen.getByTestId("reply-actions");
  expect(actions).toHaveStyle({ opacity: 0, pointerEvents: "none" });
  await fireEvent(copy, "focus");
  expect(actions).toHaveStyle({ opacity: 1, pointerEvents: "auto" });
  await fireEvent(copy, "blur");
  expect(actions).toHaveStyle({ opacity: 0, pointerEvents: "none" });
});

it("keeps a stopped note visible without hover or focus", async () => {
  jest.replaceProperty(Platform, "OS", "web");
  await render(
    <MessageView
      message={{ role: "assistant", content: "A stopped reply", at: 1, stopped: true }}
      live={false}
      last={false}
      phase="idle"
    />,
  );
  expect(screen.getByText("Stopped")).toBeTruthy();
});
