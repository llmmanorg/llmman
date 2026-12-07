import { fireEvent, render, screen, within } from "@testing-library/react-native";
import { useState } from "react";
import { Dimensions, Platform, Text } from "react-native";

import { Composer, fieldHeight, fieldMetrics, type ComposerProps } from "../Composer";
import { idleDictation } from "@/test/dictation";
import type { Dictation } from "@/lib/voice/useDictation";

let mockDictation: Dictation;
jest.mock("@/lib/voice/useDictation", () => ({ useDictation: () => mockDictation }));

function Harness(props: Partial<ComposerProps> & { start?: string }) {
  const [draft, setDraft] = useState(props.start ?? "");
  return (
    <Composer
      draft={draft}
      setDraft={setDraft}
      placeholder="Ask llmman"
      images={[]}
      onRemoveImage={jest.fn()}
      files={[]}
      onRemoveFile={jest.fn()}
      onPlus={jest.fn()}
      busy={false}
      onStop={jest.fn()}
      canSend={!!draft.trim()}
      onSend={jest.fn()}
      onLive={jest.fn()}
      {...props}
    />
  );
}

beforeEach(() => {
  mockDictation = { ...idleDictation, toggle: jest.fn(async () => {}), cancel: jest.fn(async () => {}) };
});

it("an empty bar offers the plus, the microphone and Live, and no Send", async () => {
  await render(<Harness />);
  expect(screen.getByRole("button", { name: "Add to the message" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Live" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
});

it("typing swaps the microphone and Live for Send", async () => {
  const onSend = jest.fn();
  await render(<Harness onSend={onSend} />);
  await fireEvent.changeText(screen.getByPlaceholderText("Ask llmman"), "hello");
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  expect(onSend).toHaveBeenCalled();
});

it("has no Live button when Live is not offered (no model)", async () => {
  await render(<Harness onLive={undefined} />);
  expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
  expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
});

it("the microphone starts dictation and Live opens Live", async () => {
  const onLive = jest.fn();
  await render(<Harness onLive={onLive} />);
  await fireEvent.press(screen.getByRole("button", { name: "Dictate" }));
  expect(mockDictation.toggle).toHaveBeenCalled();
  await fireEvent.press(screen.getByRole("button", { name: "Live" }));
  expect(onLive).toHaveBeenCalled();
});

it("while a reply is written the button is Stop", async () => {
  const onStop = jest.fn();
  await render(<Harness busy onStop={onStop} />);
  await fireEvent.press(screen.getByRole("button", { name: "Stop" }));
  expect(onStop).toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
});

it("while recording it shows the time, and a button to finish and one to cancel", async () => {
  mockDictation = {
    ...idleDictation,
    state: "recording",
    elapsedMs: 7000,
    levels: [0.2, 0.5],
    toggle: jest.fn(async () => {}),
    cancel: jest.fn(async () => {}),
  };
  await render(<Harness />);
  expect(screen.getByText("0:07")).toBeTruthy();
  expect(screen.queryByPlaceholderText("Ask llmman")).toBeNull();
  await fireEvent.press(screen.getByRole("button", { name: "Stop recording and insert the text" }));
  expect(mockDictation.toggle).toHaveBeenCalled();
  await fireEvent.press(screen.getByRole("button", { name: "Cancel recording" }));
  expect(mockDictation.cancel).toHaveBeenCalled();
});

it("while transcribing it says so and offers only Cancel", async () => {
  mockDictation = { ...idleDictation, state: "transcribing" };
  await render(<Harness />);
  expect(screen.getByText("Transcribing…")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
  expect(screen.getByRole("button", { name: "Cancel recording" })).toBeTruthy();
});

it("shows attached files as chips, with a truncated note, and removes one", async () => {
  const onRemoveFile = jest.fn();
  await render(
    <Harness
      files={[{ name: "notes.md", text: "x", bytes: 2048, truncated: true }]}
      onRemoveFile={onRemoveFile}
    />,
  );
  expect(screen.getByText("notes.md")).toBeTruthy();
  expect(screen.getByText("2 KB · truncated")).toBeTruthy();
  // A file alone is enough to send: no microphone.
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
  await fireEvent.press(screen.getByRole("button", { name: "Remove notes.md" }));
  expect(onRemoveFile).toHaveBeenCalledWith(0);
});

it("media generation puts its settings above the bar instead of the plus and the microphone", async () => {
  await render(<Harness mediaTools={<Text>Settings</Text>} canSend={false} sendLabel="Generate" />);
  expect(screen.getByText("Settings")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Add to the message" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
  expect(screen.getByRole("button", { name: "Generate" })).toBeTruthy();
});

it("says in the bar when nothing was heard", async () => {
  mockDictation = { ...mockDictation, notice: "I did not hear anything" };
  await render(<Harness />);
  expect(screen.getByText("I did not hear anything")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
});

const setFontScale = (fontScale: number) =>
  jest.spyOn(Dimensions, "get").mockReturnValue({ width: 412, height: 915, scale: 2.6, fontScale });

describe("one row", () => {
  beforeEach(() => setFontScale(1));
  afterEach(() => jest.restoreAllMocks());

  const pill = () => screen.getByTestId("composer-pill");
  const names = (id: string) =>
    within(screen.getByTestId(id))
      .queryAllByRole("button")
      .map((b) => b.props.accessibilityLabel as string);

  it("empty: plus, field, microphone and Live on one row, 56 high, bottom-aligned", async () => {
    await render(<Harness />);
    expect(pill()).toHaveStyle({ flexDirection: "row", alignItems: "flex-end", minHeight: 56 });
    expect(names("composer-left")).toEqual(["Add to the message"]);
    expect(within(pill()).getByPlaceholderText("Ask llmman")).toBeTruthy();
    expect(names("composer-right")).toEqual(["Dictate", "Live"]);
    const order = JSON.stringify(screen.toJSON());
    expect(order.indexOf("composer-left")).toBeLessThan(order.indexOf("Ask llmman"));
    expect(order.indexOf("Ask llmman")).toBeLessThan(order.indexOf("composer-right"));
  });

  it("with text the right side is Send alone; generating, Stop alone", async () => {
    const { rerender } = await render(<Harness start="hello" />);
    expect(names("composer-right")).toEqual(["Send"]);
    expect(names("composer-left")).toEqual(["Add to the message"]);
    await rerender(<Harness start="hello" busy />);
    expect(names("composer-right")).toEqual(["Stop"]);
  });

  it("recording: cancel, waveform and timer, then the check, inside the same pill", async () => {
    mockDictation = { ...idleDictation, state: "recording", elapsedMs: 65_000, levels: [0.3] };
    await render(<Harness />);
    expect(names("composer-left")).toEqual(["Cancel recording"]);
    expect(within(pill()).getByText("1:05")).toBeTruthy();
    expect(within(pill()).getByLabelText("Recording, 1:05")).toBeTruthy();
    expect(names("composer-right")).toEqual(["Stop recording and insert the text"]);
    expect(within(pill()).queryByPlaceholderText("Ask llmman")).toBeNull();
  });

  it("chips and notices are above the pill, not in it", async () => {
    mockDictation = { ...idleDictation, notice: "I did not hear anything" };
    await render(
      <Harness files={[{ name: "notes.md", text: "x", bytes: 2, truncated: false }]} note="A note" />,
    );
    const order = JSON.stringify(screen.toJSON());
    for (const above of ["notes.md", "A note", "I did not hear anything"])
      expect(order.indexOf(above)).toBeLessThan(order.indexOf("composer-pill"));
    expect(within(pill()).queryByText("notes.md")).toBeNull();
  });

  it("the field is one line high at rest and grows to five lines, then scrolls", async () => {
    await render(<Harness start={"one\ntwo\nthree\nfour\nfive\nsix"} />);
    const m = fieldMetrics(1);
    expect(m).toMatchObject({ line: 22, min: 40, max: 5 * 22 + 2 * m.pad });
    const input = screen.getByPlaceholderText("Ask llmman");
    expect(input).toHaveStyle({ minHeight: 40, maxHeight: m.max, lineHeight: 22 });
    expect(input.props.multiline).toBe(true);
    expect(input.props.numberOfLines).toBeUndefined();
  });

  it("the buttons share a box as high as one line, at the bottom of the row", async () => {
    await render(<Harness start={"one\ntwo\nthree"} />);
    for (const id of ["composer-left", "composer-right"])
      expect(screen.getByTestId(id)).toHaveStyle({ height: 40, alignItems: "center" });
  });

  it("larger text sizes make the one-line field and the button box taller together", async () => {
    setFontScale(2);
    await render(<Harness />);
    expect(screen.getByPlaceholderText("Ask llmman")).toHaveStyle({ minHeight: 56, lineHeight: 44 });
    expect(screen.getByTestId("composer-right")).toHaveStyle({ height: 56 });
    expect(screen.getByTestId("composer-pill")).toHaveStyle({ alignItems: "flex-end" });
    expect(fieldMetrics(1.5)).toMatchObject({ line: 33, min: 45 });
    expect(fieldMetrics(2)).toMatchObject({ line: 44, min: 56, max: 5 * 44 + 12 });
    expect(fieldMetrics(0.85).min).toBe(40);
  });

  it("the web field's height follows its content between one and five lines, and can shrink again", () => {
    const max = fieldMetrics(1).max;
    expect(fieldHeight(10)).toBe(40);
    expect(fieldHeight(66)).toBe(66);
    expect(fieldHeight(500)).toBe(max);
    expect(fieldHeight(66)).toBeLessThan(fieldHeight(500));
    expect(fieldHeight(500, 2)).toBe(fieldMetrics(2).max);
  });

  it("on the web the field is told to be one row, so it starts one line high", async () => {
    jest.replaceProperty(Platform, "OS", "web");
    await render(<Harness />);
    expect(screen.getByPlaceholderText("Ask llmman").props.numberOfLines).toBe(1);
  });
});

describe("Chat / Task toggle in the bar", () => {
  const props = { mode: "chat" as const, onMode: jest.fn() };

  it("is not there unless asked for", async () => {
    await render(<Harness />);
    expect(screen.queryByRole("radio")).toBeNull();
  });

  it("offers Chat and Task, says which is selected, and reports a change", async () => {
    const onMode = jest.fn();
    await render(<Harness mode="chat" onMode={onMode} />);
    expect(screen.getByLabelText("Prompt mode")).toBeTruthy();
    expect(screen.getByRole("radio", { name: "Chat" }).props.accessibilityState.selected).toBe(true);
    expect(screen.getByRole("radio", { name: "Task" }).props.accessibilityState.selected).toBe(false);
    await fireEvent.press(screen.getByRole("radio", { name: "Task" }));
    expect(onMode).toHaveBeenCalledWith("task");
    const order = JSON.stringify(screen.toJSON());
    expect(order.indexOf("Task")).toBeLessThan(order.indexOf("composer-pill"));
  });

  it("is hidden while recording and while transcribing", async () => {
    mockDictation = { ...idleDictation, state: "recording" };
    const { rerender } = await render(<Harness {...props} />);
    expect(screen.queryByRole("radio")).toBeNull();
    mockDictation = { ...idleDictation, state: "transcribing" };
    await rerender(<Harness {...props} />);
    expect(screen.queryByRole("radio")).toBeNull();
  });

  it("in Task mode there is no Live, the microphone stays, and attachments do not make a task sendable", async () => {
    await render(
      <Harness
        mode="task"
        onMode={jest.fn()}
        files={[{ name: "notes.md", text: "x", bytes: 2, truncated: false }]}
        canSend={false}
        sendLabel="Create task"
      />,
    );
    expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
    expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Create task" })).toBeNull();
  });

  it("in Task mode text gives the Send button its own label", async () => {
    const onSend = jest.fn();
    await render(
      <Harness mode="task" onMode={jest.fn()} start="water plants" onSend={onSend} sendLabel="Create task" />,
    );
    await fireEvent.press(screen.getByRole("button", { name: "Create task" }));
    expect(onSend).toHaveBeenCalled();
  });
});
