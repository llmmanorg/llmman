import { fireEvent, render, screen } from "@testing-library/react-native";

import { MessageView } from "../MessageView";
import type { Message } from "@/lib/conversations";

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
