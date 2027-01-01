import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";
import { FlatList, Platform } from "react-native";

import { ChatScreen } from "../ChatScreen";
import { editFrom, openConversation, retrySave } from "@/lib/chatStore";
import { pickImages } from "@/lib/attachments";
import type { Phase } from "@/lib/chatStore";
import { importJson } from "@/lib/conversations";
import { clearDraft, getDraft, setDraft } from "@/lib/drafts";
import { readTextFiles } from "@/lib/fileAttach";
import { MAX_FILE_CHARS, MAX_TOTAL_CHARS } from "@/lib/files";
import { CONTINUE_INSTRUCTION } from "@/lib/modify";
import { SMALL_MODEL } from "@/lib/firstRun";
import { idleDictation } from "@/test/dictation";
import type { Dictation } from "@/lib/voice/useDictation";

jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

const mockAwake = jest.fn(async (_tag: string) => {});
const mockAsleep = jest.fn(async (_tag: string) => {});
jest.mock("expo-keep-awake", () => ({
  activateKeepAwakeAsync: (tag: string) => mockAwake(tag),
  deactivateKeepAwake: (tag: string) => mockAsleep(tag),
}));

const mockRouter = { push: jest.fn(), replace: jest.fn(), navigate: jest.fn() };
jest.mock("expo-router", () => ({
  get router() {
    return mockRouter;
  },
  Stack: { Screen: () => null },
}));
let mockFocused = true;
jest.mock("expo-router/react-navigation", () => ({ useIsFocused: () => mockFocused }));
let mockTaskCount = 0;
jest.mock("@/lib/tasks/store", () => ({ getTasks: () => new Array(mockTaskCount).fill({}) }));

let mockDictation: Dictation;
let mockOnText: (text: string) => void = () => {};
jest.mock("@/lib/voice/useDictation", () => ({
  useDictation: (onText: (text: string) => void) => {
    mockOnText = onText;
    return mockDictation;
  },
}));
jest.mock("@/lib/voice/useReadAloud", () => ({ useReadAloud: () => ({ reading: null, toggle: jest.fn() }) }));

const mockSend = jest.fn(async () => {});
let mockPhase: Phase = "idle";
let mockSaving = false;
let mockSaveError: string | undefined;
let mockIndexError: string | undefined;
let mockConv: { id: string; server: string; model: string; messages: unknown[]; temporary?: boolean };
jest.mock("@/lib/chatStore", () => ({
  editFrom: jest.fn(),
  openConversation: jest.fn(async () => ({})),
  retry: jest.fn(),
  retrySave: jest.fn(),
  send: (...a: unknown[]) => (mockSend as (...x: unknown[]) => Promise<void>)(...a),
  setMediaOptions: jest.fn(),
  setModel: jest.fn(),
  stop: jest.fn(),
  useConversation: () => ({
    conv: mockConv,
    phase: mockPhase,
    saveError: mockSaveError,
    saving: mockSaving,
    indexError: mockIndexError,
  }),
}));

const mockServer = { id: "s", name: "Home", url: "http://127.0.0.1:17434" };
let mockActive: typeof mockServer | null = mockServer;
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({
    client: {},
    active: mockActive,
    servers: mockActive ? [mockActive] : [],
    activate: jest.fn(),
  }),
}));

let mockMediaKinds: string[] = [];
jest.mock("@/lib/ModelsContext", () => ({
  useModels: () => ({
    local: [],
    providers: [],
    loading: false,
    error: null,
    loadedAt: 0,
    selected: "llama3",
    mediaKinds: () => mockMediaKinds,
    acceptsImages: () => true,
    isLoaded: () => true,
    markLoaded: jest.fn(),
    displayName: (ref: string) => ref,
  }),
}));
let mockName = "";
jest.mock("@/lib/prefs", () => ({
  ...jest.requireActual("@/lib/prefs"),
  usePrefs: () => ({ name: mockName, sendWith: "enter" }),
}));
jest.mock("@/lib/useKeyboardShown", () => ({ useKeyboardShown: () => false }));
jest.mock("@/components/shell/Header", () => ({
  ModelTitle: () => null,
  usePageSides: () => ({ paddingLeft: 0, paddingRight: 0 }),
  useWide: () => false,
}));
let mockOnEdit: (() => void) | undefined;
const mockMessageView = jest.fn((props: Record<string, unknown>) => {
  if (props.onEdit) mockOnEdit = props.onEdit as () => void;
  return null;
});
jest.mock("@/components/chat/MessageView", () => ({
  MessageView: (props: Record<string, unknown>) => mockMessageView(props),
}));
jest.mock("@/lib/attachments", () => ({ MAX_IMAGES: 4, pickImages: jest.fn(), prepareImage: jest.fn() }));
const mockPickFiles = jest.fn();
jest.mock("@/lib/fileAttach", () => ({
  ...jest.requireActual("@/lib/fileAttach"),
  pickTextFiles: (...a: unknown[]) => mockPickFiles(...a),
}));

beforeEach(() => {
  jest.clearAllMocks();
  clearDraft("a");
  clearDraft("b");
  mockDictation = { ...idleDictation };
  mockActive = mockServer;
  mockFocused = true;
  mockPhase = "idle";
  mockSaving = false;
  mockSaveError = undefined;
  mockIndexError = undefined;
  mockTaskCount = 0;
  mockMediaKinds = [];
  mockName = "";
  mockConv = { id: "a", server: mockServer.url, model: "llama3", messages: [] };
});

afterEach(() => jest.restoreAllMocks());

const atHour = (h: number) => jest.spyOn(Date.prototype, "getHours").mockReturnValue(h);
const title = (name: string) => expect(screen.getByRole("header", { name })).toBeTruthy();

it("shows a deleted chat again once it is imported", async () => {
  jest.mocked(openConversation).mockResolvedValueOnce(null);
  await render(<ChatScreen id="a" />);
  await screen.findByText(/no longer exists/);
  const messages = [{ role: "user", content: "hi", at: 1 }];
  await act(() => importJson(JSON.stringify([{ id: "a", messages }]), mockServer.url));
  expect(screen.queryByText(/no longer exists/)).toBeNull();
});

describe("empty chat", () => {
  it("greets by the time of day, and by name", async () => {
    mockName = "Ricky";
    atHour(9);
    await render(<ChatScreen id="a" />);
    title("Good morning, Ricky");
  });

  it.each([
    [9, "Good morning"],
    [14, "Good afternoon"],
    [19, "Good evening"],
  ])("at %i o'clock greets %s", async (hour, text) => {
    atHour(hour);
    await render(<ChatScreen id="a" />);
    title(text);
  });

  it("shows the title alone: no subtitle, no prompt cards", async () => {
    atHour(9);
    await render(<ChatScreen id="a" />);
    title("Good morning");
    // Only the message box's own buttons.
    expect(screen.getAllByRole("button").map((b) => b.props.accessibilityLabel)).toEqual([
      "Add to the message",
      "Dictate",
      "Live",
    ]);
  });

  it("shows no card for a picture model either", async () => {
    mockMediaKinds = ["image"];
    mockConv.model = "flux";
    await render(<ChatScreen id="a" />);
    title("What should I draw?");
    expect(screen.queryByText(/lighthouse|red fox|reading nook/i)).toBeNull();
  });

  it("keeps the other titles", async () => {
    mockConv.model = "";
    await render(<ChatScreen id="a" />);
    title("Choose a model to start");
  });

  it("offers Add a provider and Download a model when there is no model, and neither once one is chosen", async () => {
    mockConv.model = "";
    const { rerender } = await render(<ChatScreen id="a" />);
    const addProvider = screen.getByRole("button", { name: "Add a provider" });
    const downloadModel = screen.getByRole("button", { name: "Download a model" });
    await fireEvent.press(addProvider);
    expect(mockRouter.push).toHaveBeenCalledWith("/setup");
    await fireEvent.press(downloadModel);
    expect(mockRouter.navigate).toHaveBeenCalledWith({ pathname: "/models", params: { q: SMALL_MODEL } });

    mockConv = { ...mockConv, model: "llama3" };
    await rerender(<ChatScreen id="a" />);
    expect(screen.queryByRole("button", { name: "Add a provider" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Download a model" })).toBeNull();
  });

  describe("greeting timer", () => {
    beforeEach(() => jest.useFakeTimers());
    // The timer spies wrap the fake timers: restore them before the real ones return.
    afterEach(() => {
      jest.restoreAllMocks();
      jest.useRealTimers();
    });

    const watchTimers = () => {
      const set = jest.spyOn(globalThis, "setInterval");
      const clear = jest.spyOn(globalThis, "clearInterval");
      const minute = () => set.mock.results.filter((_, i) => set.mock.calls[i]?.[1] === 60_000);
      return { clear, minute };
    };

    it("follows the clock while open, and stops on unmount", async () => {
      const hours = atHour(9);
      const { clear, minute } = watchTimers();
      const { unmount } = await render(<ChatScreen id="a" />);
      title("Good morning");
      hours.mockReturnValue(19);
      await act(async () => {
        jest.advanceTimersByTime(60_000);
      });
      title("Good evening");
      expect(minute()).toHaveLength(1);
      await unmount();
      expect(clear).toHaveBeenCalledWith(minute()[0]?.value);
    });

    it("runs only while the chat is shown", async () => {
      mockFocused = false;
      const { clear, minute } = watchTimers();
      const { rerender } = await render(<ChatScreen id="a" />);
      expect(minute()).toHaveLength(0);
      mockFocused = true;
      await rerender(<ChatScreen id="a" />);
      expect(minute()).toHaveLength(1);
      mockFocused = false;
      await rerender(<ChatScreen id="a" />);
      expect(clear).toHaveBeenCalledWith(minute()[0]?.value);
    });
  });
});

const field = () => screen.getByPlaceholderText(/Ask llmman|Describe a task/);
const mode = (name: string) => screen.getByRole("radio", { name });

describe("Enter on the web", () => {
  const g = globalThis as { document?: unknown; window?: unknown };
  const was = { os: Platform.OS, document: g.document, window: g.window };
  beforeEach(() => {
    const target = { addEventListener: jest.fn(), removeEventListener: jest.fn() };
    Platform.OS = "web";
    g.document = target;
    g.window = target;
  });
  afterEach(async () => {
    await cleanup();
    Platform.OS = was.os;
    g.document = was.document;
    g.window = was.window;
  });

  const enter = async (keys: object = {}) => {
    const preventDefault = jest.fn();
    await fireEvent(field(), "keyPress", { nativeEvent: { key: "Enter", ...keys }, preventDefault });
    return preventDefault;
  };

  it.each([
    ["while composing", { isComposing: true, keyCode: 229 }],
    ["when only isComposing is set", { isComposing: true }],
    ["in Safari, after the composition has ended", { isComposing: false, keyCode: 229 }],
  ])("accepts the input method's word %s, and the next Enter sends", async (_when, keys) => {
    await render(<ChatScreen id="a" />);
    await fireEvent.changeText(field(), "日本語");
    expect(await enter(keys)).not.toHaveBeenCalled();
    expect(mockSend).not.toHaveBeenCalled();
    expect(field().props.value).toBe("日本語");

    expect(await enter({ isComposing: false, keyCode: 13 })).toHaveBeenCalled();
    expect(mockSend).toHaveBeenCalledTimes(1);
  });

  it("Shift+Enter still adds a line instead of sending", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.changeText(field(), "hello");
    expect(await enter({ shiftKey: true })).not.toHaveBeenCalled();
    expect(mockSend).not.toHaveBeenCalled();
  });
});

describe("keeping the phone awake", () => {
  const os = Platform.OS;
  afterEach(async () => {
    await cleanup();
    Platform.OS = os;
  });

  const show = async (phase: Phase, focused = true) => {
    mockPhase = phase;
    mockFocused = focused;
    return render(<ChatScreen id="a" />);
  };
  const change = async (view: Awaited<ReturnType<typeof show>>, phase: Phase, focused = true) => {
    mockPhase = phase;
    mockFocused = focused;
    await view.rerender(<ChatScreen id="a" />);
  };

  it("starts with the reply and ends with it", async () => {
    const view = await show("idle");
    expect(mockAwake).not.toHaveBeenCalled();
    await change(view, "thinking");
    await change(view, "streaming");
    expect(mockAwake.mock.calls).toEqual([["chat-a"]]);
    expect(mockAsleep).not.toHaveBeenCalled();
    await change(view, "idle");
    expect(mockAsleep.mock.calls).toEqual([["chat-a"]]);
  });

  it("ends when the chat is closed in the middle of a reply", async () => {
    const view = await show("streaming");
    expect(mockAsleep).not.toHaveBeenCalled();
    await view.unmount();
    expect(mockAsleep.mock.calls).toEqual([["chat-a"]]);
  });

  it("is off while the chat is hidden behind another screen", async () => {
    const view = await show("streaming");
    await change(view, "streaming", false);
    expect(mockAsleep).toHaveBeenCalledTimes(1);
    await change(view, "streaming");
    expect(mockAwake).toHaveBeenCalledTimes(2);
  });

  it("does nothing in the web UI", async () => {
    Platform.OS = "web";
    const g = globalThis as { document?: unknown; window?: unknown };
    const was = { document: g.document, window: g.window };
    g.document = g.window = { addEventListener: jest.fn(), removeEventListener: jest.fn() };
    const view = await show("streaming");
    await view.unmount();
    Object.assign(g, was);
    expect(mockAwake).not.toHaveBeenCalled();
    expect(mockAsleep).not.toHaveBeenCalled();
  });

  it("ignores a phone that refuses", async () => {
    mockAwake.mockRejectedValueOnce(new Error("no activity"));
    mockAsleep.mockRejectedValueOnce(new Error("no activity"));
    const view = await show("streaming");
    await change(view, "idle");
    expect(field()).toBeTruthy();
  });
});

describe("save failures", () => {
  beforeEach(() => {
    mockConv.messages = [{ role: "user", content: "hello", at: 1 }];
  });

  const warning = "This chat could not be saved and will be lost when you close llmman.";

  it("shows one warning with the reason until saving succeeds", async () => {
    mockSaveError = "Disk full";
    const { rerender } = await render(<ChatScreen id="a" />);
    expect(screen.getByText(`${warning} ${mockSaveError}`)).toBeTruthy();

    await fireEvent.press(screen.getByRole("button", { name: "Retry saving chat" }));
    expect(retrySave).toHaveBeenCalledWith("a");
    expect(mockSend).not.toHaveBeenCalled();

    mockSaving = true;
    await rerender(<ChatScreen id="a" />);
    expect(screen.getByRole("button", { name: "Retry saving chat" }).props.accessibilityState).toMatchObject({
      disabled: true,
      busy: true,
    });

    mockSaving = false;
    mockSaveError = undefined;
    await rerender(<ChatScreen id="a" />);
    expect(screen.queryByRole("button", { name: "Retry saving chat" })).toBeNull();
    expect(screen.queryByText(/This chat could not be saved|Disk full/)).toBeNull();
  });

  it("offers to retry removing an empty chat after an edit", async () => {
    mockConv.messages = [];
    mockSaveError = "Storage busy";
    await render(<ChatScreen id="a" />);
    await fireEvent.press(screen.getByRole("button", { name: "Retry removing empty chat" }));
    expect(retrySave).toHaveBeenCalledWith("a");
    expect(screen.getByText(/could not be removed.*Storage busy/)).toBeTruthy();
    expect(screen.queryByText(/will be lost/)).toBeNull();
  });

  it("disables save retry while the reply is streaming", async () => {
    mockSaveError = "Disk full";
    mockPhase = "streaming";
    await render(<ChatScreen id="a" />);
    const button = screen.getByRole("button", { name: "Retry saving chat" });
    expect(button.props.accessibilityState.disabled).toBe(true);
    await fireEvent.press(button);
    expect(retrySave).not.toHaveBeenCalled();
  });

  it("warns about the list without saying the saved chat will be lost", async () => {
    mockIndexError = "Index busy";
    await render(<ChatScreen id="a" />);
    expect(screen.getByText(/chat list could not be updated.*Index busy/)).toBeTruthy();
    expect(screen.queryByText(/will be lost/)).toBeNull();
    await fireEvent.press(screen.getByRole("button", { name: "Retry updating chat list" }));
    expect(retrySave).toHaveBeenCalledWith("a");
  });

  it("keeps the temporary chat notice without a save warning", async () => {
    mockConv.temporary = true;
    mockSaveError = "Disk full";
    await render(<ChatScreen id="a" />);
    expect(screen.getByText(/Temporary chat: not saved/)).toBeTruthy();
    expect(screen.queryByText(warning, { exact: false })).toBeNull();
    expect(screen.queryByRole("button", { name: "Retry saving chat" })).toBeNull();
  });
});

describe("unsent messages", () => {
  const image = "data:image/png;base64,YQ==";
  const file = { name: "draft.md", text: "hi", bytes: 2, truncated: false };

  describe.each(["Photos", "Files"])("pending %s", (source) => {
    const remove = source === "Photos" ? "Remove image 1" : "Remove draft.md";

    async function startPicking() {
      const { promise, resolve } = Promise.withResolvers<void>();
      if (source === "Photos") jest.mocked(pickImages).mockReturnValueOnce(promise.then(() => [image]));
      else mockPickFiles.mockReturnValueOnce(promise.then(() => ({ files: [file], problems: [] })));

      await fireEvent.press(screen.getByRole("button", { name: "Add to the message" }));
      await fireEvent.press(screen.getByRole("button", { name: source }));
      await waitFor(() => expect(source === "Photos" ? pickImages : mockPickFiles).toHaveBeenCalled());
      return () => act(async () => resolve());
    }

    async function switchTo(id: string) {
      mockConv = { ...mockConv, id };
      await screen.rerender(<ChatScreen key={id} id={id} />);
    }

    it("keeps the attachment with the original empty draft when it finishes in another chat", async () => {
      await render(<ChatScreen key="a" id="a" />);
      const finish = await startPicking();
      await switchTo("b");
      await finish();
      expect(getDraft("b")).toBeUndefined();
      expect(screen.queryByRole("button", { name: remove })).toBeNull();

      await switchTo("a");
      expect(screen.getByRole("button", { name: remove })).toBeTruthy();
    });

    it("updates the reopened chat without replacing newer text", async () => {
      await render(<ChatScreen key="a" id="a" />);
      await fireEvent.changeText(field(), "original");
      const finish = await startPicking();
      await switchTo("b");
      await switchTo("a");
      expect(screen.getByLabelText("Attaching")).toBeTruthy();
      await fireEvent.changeText(field(), "edited");
      await finish();
      expect(field().props.value).toBe("edited");
      expect(screen.getByRole("button", { name: remove })).toBeTruthy();
    });

    it("discards a late result after send, even if another draft has started", async () => {
      await render(<ChatScreen id="a" />);
      await fireEvent.changeText(field(), "send now");
      const finish = await startPicking();
      await fireEvent.press(screen.getByRole("button", { name: "Send" }));
      await fireEvent.changeText(field(), "next message");
      await finish();
      expect(getDraft("a")).toEqual({ text: "next message", images: [], files: [] });
    });

    it("does not restore a deleted chat's draft while the screen is still mounted", async () => {
      const { dropConversation } = jest.requireActual<typeof import("@/lib/chatStore")>("@/lib/chatStore");
      await render(<ChatScreen id="a" />);
      await fireEvent.changeText(field(), "delete me");
      const finish = await startPicking();
      await act(() => dropConversation("a"));
      expect(getDraft("a")).toBeUndefined();
      await finish();
      expect(getDraft("a")).toBeUndefined();
    });
  });

  describe("file limits while reading", () => {
    const existing = (name: string, bytes: number) => ({
      name,
      bytes,
      text: "x".repeat(bytes),
      truncated: false,
    });
    const almostFull = [
      existing("first.txt", MAX_FILE_CHARS),
      existing("second.txt", MAX_FILE_CHARS),
      existing("third.txt", MAX_TOTAL_CHARS - 2 * MAX_FILE_CHARS - 7),
    ];

    async function startReading() {
      const { promise, resolve } = Promise.withResolvers<string>();
      mockPickFiles.mockImplementationOnce((have) =>
        readTextFiles([{ name: "late.txt", text: () => promise }], have),
      );
      await render(<ChatScreen id="a" />);
      await fireEvent.press(screen.getByRole("button", { name: "Add to the message" }));
      await fireEvent.press(screen.getByRole("button", { name: "Files" }));
      await waitFor(() => expect(mockPickFiles).toHaveBeenCalled());
      return () => act(async () => resolve("y".repeat(MAX_FILE_CHARS)));
    }

    it("fits a late file into the space left by another read", async () => {
      const finish = await startReading();
      await act(() => setDraft("a", { files: almostFull }));
      await finish();
      const files = getDraft("a")!.files;
      expect(files.slice(0, -1)).toEqual(almostFull);
      expect(files.at(-1)).toEqual({
        name: "late.txt",
        text: "yyyyyyy",
        bytes: MAX_FILE_CHARS,
        truncated: true,
      });
    });

    it("uses space freed by removing a file before the read finishes", async () => {
      setDraft("a", { files: almostFull });
      const finish = await startReading();
      await fireEvent.press(screen.getByRole("button", { name: "Remove first.txt" }));
      await finish();
      const added = getDraft("a")!.files.at(-1)!;
      expect(added.text).toHaveLength(MAX_FILE_CHARS);
      expect(added).toMatchObject({ name: "late.txt", truncated: false });
    });
  });

  it("prefers a prompt from a link to the previous text", async () => {
    setDraft("a", { text: "previous", images: [], files: [] });
    await render(<ChatScreen id="a" initialDraft="from a link" />);
    expect(field().props.value).toBe("from a link");
  });

  it("restores only this chat's text and attachments until the message is sent", async () => {
    jest.mocked(pickImages).mockResolvedValueOnce([image]);
    mockPickFiles.mockResolvedValueOnce({ files: [file], problems: [] });

    const { rerender } = await render(<ChatScreen key="a" id="a" />);
    await fireEvent.changeText(field(), "work in progress");
    await fireEvent.press(screen.getByRole("button", { name: "Add to the message" }));
    await fireEvent.press(screen.getByRole("button", { name: "Photos" }));
    await screen.findByRole("button", { name: "Remove image 1" });
    await fireEvent.press(screen.getByRole("button", { name: "Add to the message" }));
    await fireEvent.press(screen.getByRole("button", { name: "Files" }));
    await screen.findByText("draft.md");

    mockConv = { ...mockConv, id: "b" };
    await rerender(<ChatScreen key="b" id="b" />);
    expect(field().props.value).toBe("");
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();

    mockConv = { ...mockConv, id: "a" };
    await rerender(<ChatScreen key="a" id="a" />);
    expect(field().props.value).toBe("work in progress");
    // On the first message, Home can navigate to this chat as soon as send starts.
    let draftAtSend = getDraft("a");
    mockSend.mockImplementationOnce(async () => {
      draftAtSend = getDraft("a");
    });
    await fireEvent.press(screen.getByRole("button", { name: "Send" }));
    expect(draftAtSend).toBeUndefined();
    expect(mockSend).toHaveBeenCalledWith(
      expect.anything(),
      "a",
      "work in progress",
      expect.anything(),
      [image],
      { files: [file] },
    );
    await rerender(<ChatScreen key="reopen" id="a" />);
    expect(field().props.value).toBe("");
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  });
});

describe("Chat / Task toggle", () => {
  it("starts in Chat: the toggle says so and the bar is the usual one", async () => {
    await render(<ChatScreen id="a" />);
    expect(mode("Chat").props.accessibilityState).toMatchObject({ checked: true, selected: true });
    expect(mode("Task").props.accessibilityState).toMatchObject({ checked: false, selected: false });
    expect(screen.getByPlaceholderText("Ask llmman")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Live" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Add to the message" })).toBeTruthy();
  });

  it("Chat mode still sends a message and opens no form", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.changeText(field(), "hello there");
    await fireEvent.press(screen.getByRole("button", { name: "Send" }));
    expect(mockSend).toHaveBeenCalled();
    expect(mockRouter.push).not.toHaveBeenCalled();
  });

  it("Task mode asks for a task, hides Live and the plus, and keeps the microphone", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.press(mode("Task"));
    expect(mode("Task").props.accessibilityState).toMatchObject({ checked: true, selected: true });
    expect(screen.getByPlaceholderText("Describe a task")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
    expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Add to the message" }).props.accessibilityState).toMatchObject(
      {
        disabled: true,
      },
    );
    await fireEvent.press(mode("Chat"));
    expect(screen.getByRole("button", { name: "Live" })).toBeTruthy();
    expect(screen.getByPlaceholderText("Ask llmman")).toBeTruthy();
  });

  it("Task mode's Send opens the New task form with the text, a title and the model, and sends nothing", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.press(mode("Task"));
    await fireEvent.changeText(field(), "Summarize the top tech news and list three links");
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
    await fireEvent.press(screen.getByRole("button", { name: "Create task" }));
    expect(mockRouter.push).toHaveBeenCalledWith({
      pathname: "/tasks/[id]",
      params: {
        id: "new",
        prompt: "Summarize the top tech news and list three links",
        title: "Summarize the top tech news and",
        model: "llama3",
      },
    });
    expect(mockSend).not.toHaveBeenCalled();
  });

  it("back from the form: the text stays if no task was saved, and goes if one was", async () => {
    const { rerender } = await render(<ChatScreen id="a" />);
    await fireEvent.press(mode("Task"));
    await fireEvent.changeText(field(), "Water the plants");
    await fireEvent.press(screen.getByRole("button", { name: "Create task" }));
    mockFocused = false;
    await rerender(<ChatScreen id="a" />);
    mockFocused = true;
    await rerender(<ChatScreen id="a" />);
    expect(field().props.value).toBe("Water the plants");

    await fireEvent.press(screen.getByRole("button", { name: "Create task" }));
    mockFocused = false;
    await rerender(<ChatScreen id="a" />);
    mockTaskCount = 1;
    mockFocused = true;
    await rerender(<ChatScreen id="a" />);
    expect(field().props.value).toBe("");
    expect(screen.getByPlaceholderText("Describe a task")).toBeTruthy();
  });

  it("Task mode with an empty field cannot create a task", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.press(mode("Task"));
    await fireEvent.changeText(field(), "   ");
    expect(screen.queryByRole("button", { name: "Create task" })).toBeNull();
    expect(mockRouter.push).not.toHaveBeenCalled();
  });

  it("dictated text lands in the field in Task mode", async () => {
    await render(<ChatScreen id="a" />);
    await fireEvent.press(mode("Task"));
    await act(async () => mockOnText("water the plants"));
    expect(screen.getByPlaceholderText("Describe a task").props.value).toBe("water the plants");
    expect(screen.getByRole("button", { name: "Create task" })).toBeTruthy();
  });

  it("goes back to Chat for a new chat (a screen made for it), and tells the home screen", async () => {
    const onTaskMode = jest.fn();
    const { rerender } = await render(<ChatScreen key="a" id="a" onTaskMode={onTaskMode} />);
    await fireEvent.press(mode("Task"));
    expect(onTaskMode).toHaveBeenLastCalledWith(true);
    mockConv = { ...mockConv, id: "b" };
    await rerender(<ChatScreen key="b" id="b" onTaskMode={onTaskMode} />);
    expect(mode("Chat").props.accessibilityState).toMatchObject({ selected: true });
    expect(screen.getByPlaceholderText("Ask llmman")).toBeTruthy();
    expect(onTaskMode).toHaveBeenLastCalledWith(false);
  });

  it("is hidden while recording and while transcribing", async () => {
    mockDictation = { ...idleDictation, state: "recording", elapsedMs: 3000 };
    const { rerender } = await render(<ChatScreen id="a" />);
    expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
    mockDictation = { ...idleDictation, state: "transcribing" };
    await rerender(<ChatScreen id="a" />);
    expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
    mockDictation = { ...idleDictation };
    await rerender(<ChatScreen id="a" />);
    expect(screen.getByRole("radio", { name: "Task" })).toBeTruthy();
  });

  it("a file attached in Chat stays out of a task: the note says so and only text makes it sendable", async () => {
    mockPickFiles.mockResolvedValueOnce({
      files: [{ name: "notes.md", text: "x", bytes: 10 }],
      problems: [],
    });
    await render(<ChatScreen id="a" />);
    await fireEvent.press(screen.getByRole("button", { name: "Add to the message" }));
    await fireEvent.press(screen.getByRole("button", { name: "Files" }));
    await screen.findByText("notes.md");
    expect(screen.getByRole("button", { name: "Send" })).toBeTruthy();
    await fireEvent.press(mode("Task"));
    expect(screen.getByText("Attached files and images are not part of a task.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Create task" })).toBeNull();
    await fireEvent.changeText(field(), "Check the build");
    await fireEvent.press(screen.getByRole("button", { name: "Create task" }));
    expect(mockRouter.push).toHaveBeenCalledWith(
      expect.objectContaining({ params: expect.objectContaining({ prompt: "Check the build" }) }),
    );
  });

  it("has no toggle for a media generation model, without a model, or without a server", async () => {
    mockMediaKinds = ["image"];
    const { rerender } = await render(<ChatScreen id="a" />);
    expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
    mockMediaKinds = [];
    mockConv = { ...mockConv, model: "" };
    await rerender(<ChatScreen id="a" />);
    expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
    mockConv = { ...mockConv, model: "llama3" };
    mockActive = null;
    await rerender(<ChatScreen id="a" />);
    expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
  });

  it("Edit copies the message into the box and keeps the chat; Cancel puts the draft back", async () => {
    mockConv = {
      ...mockConv,
      messages: [
        { role: "user", content: "first question" },
        { role: "assistant", content: "an answer" },
      ],
    };
    await render(<ChatScreen id="a" />);
    await fireEvent.changeText(field(), "half-typed");
    await act(async () => mockOnEdit?.());
    expect(editFrom).not.toHaveBeenCalled();
    expect(field().props.value).toBe("first question");
    await fireEvent.press(screen.getByRole("button", { name: "Cancel" }));
    expect(field().props.value).toBe("half-typed");
    expect(editFrom).not.toHaveBeenCalled();
  });

  describe("while editing", () => {
    const withMessages = () => {
      mockConv = {
        ...mockConv,
        messages: [
          { role: "user", content: "first question" },
          { role: "assistant", content: "an answer" },
        ],
      };
    };

    it("the chat's own draft keeps the text typed before Edit, and Task mode is off", async () => {
      withMessages();
      await render(<ChatScreen id="a" />);
      await fireEvent.changeText(field(), "half-typed");
      expect(screen.getByRole("radio", { name: "Task" })).toBeTruthy();
      await act(async () => mockOnEdit?.());
      expect(getDraft("a")?.text).toBe("half-typed");
      expect(screen.queryByRole("radio", { name: "Task" })).toBeNull();
    });

    it("Send cuts the chat at the message, then sends the edited text", async () => {
      withMessages();
      await render(<ChatScreen id="a" />);
      await act(async () => mockOnEdit?.());
      (editFrom as jest.Mock).mockResolvedValueOnce({ text: "first question", images: [] });
      await fireEvent.press(screen.getByRole("button", { name: "Send" }));
      await waitFor(() =>
        expect(mockSend).toHaveBeenCalledWith({}, "a", "first question", expect.anything(), [], {
          files: [],
        }),
      );
      expect(editFrom).toHaveBeenCalledWith("a", 0);
      expect(screen.queryByText("Editing your message")).toBeNull();
    });

    it("Send keeps the text and the edit when the chat cannot be cut", async () => {
      withMessages();
      await render(<ChatScreen id="a" />);
      await act(async () => mockOnEdit?.());
      (editFrom as jest.Mock).mockResolvedValueOnce(null);
      await fireEvent.press(screen.getByRole("button", { name: "Send" }));
      await waitFor(() => expect(editFrom).toHaveBeenCalledWith("a", 0));
      expect(mockSend).not.toHaveBeenCalled();
      expect(field().props.value).toBe("first question");
      expect(screen.getByText("Editing your message")).toBeTruthy();
    });
  });
});

describe("jump to the latest message", () => {
  const scrollEvent = (y: number) => ({
    nativeEvent: {
      contentOffset: { x: 0, y },
      contentSize: { width: 360, height: 1600 },
      layoutMeasurement: { width: 360, height: 500 },
    },
  });

  const scrollTo = (list: ReturnType<typeof screen.getByTestId>, y: number) =>
    fireEvent.scroll(list, scrollEvent(y));

  const spyScroll = (list: ReturnType<typeof screen.getByTestId>) => {
    let currentOffset = 0;
    const scrollToOffset = jest
      .spyOn(FlatList.prototype, "scrollToOffset")
      .mockImplementation(({ offset }: { offset: number }) => {
        currentOffset = offset;
        (list.props.onScroll as ((e: unknown) => void) | undefined)?.(scrollEvent(offset));
      });
    return { scrollToOffset, getOffset: () => currentOffset };
  };

  const jump = () => screen.queryByRole("button", { name: "Jump to the latest message" });

  it("stays hidden at 300, shows at 1000, hides at 0, and jumps to 0 on press", async () => {
    mockConv = { ...mockConv, messages: [{ role: "user", content: "hello" }] };
    await render(<ChatScreen id="a" />);
    expect(jump()).toBeNull();

    const list = screen.getByTestId("message-list");
    const { scrollToOffset, getOffset } = spyScroll(list);
    try {
      await scrollTo(list, 300);
      expect(jump()).toBeNull();

      await scrollTo(list, 1000);
      expect(jump()).toBeTruthy();

      await scrollTo(list, 0);
      expect(jump()).toBeNull();

      await scrollTo(list, 1000);
      expect(jump()).toBeTruthy();

      await fireEvent.press(jump()!);
      expect(scrollToOffset).toHaveBeenCalledWith({ offset: 0, animated: true });
      expect(getOffset()).toBe(0);
      expect(jump()).toBeNull();
    } finally {
      scrollToOffset.mockRestore();
    }
  });

  it("resets when the list remounts after emptying and refilling messages", async () => {
    mockConv = { ...mockConv, messages: [{ role: "user", content: "hello" }] };
    const { rerender } = await render(<ChatScreen id="a" />);

    await scrollTo(screen.getByTestId("message-list"), 1000);
    expect(jump()).toBeTruthy();

    mockConv = { ...mockConv, messages: [] };
    await rerender(<ChatScreen id="a" />);
    expect(jump()).toBeNull();

    mockConv = { ...mockConv, messages: [{ role: "user", content: "hello again" }] };
    await rerender(<ChatScreen id="a" />);
    expect(jump()).toBeNull();
  });

  it("scrolls to 0 and hides the button when sending a message while scrolled away", async () => {
    mockConv = { ...mockConv, messages: [{ role: "user", content: "hello" }] };
    await render(<ChatScreen id="a" />);

    const list = screen.getByTestId("message-list");
    const { scrollToOffset, getOffset } = spyScroll(list);
    try {
      await scrollTo(list, 1000);
      expect(jump()).toBeTruthy();

      await fireEvent.changeText(screen.getByPlaceholderText("Ask llmman"), "follow-up");
      await fireEvent.press(screen.getByRole("button", { name: "Send" }));
      expect(scrollToOffset).toHaveBeenCalledWith({ offset: 0, animated: true });
      expect(getOffset()).toBe(0);
      expect(jump()).toBeNull();
    } finally {
      scrollToOffset.mockRestore();
    }
  });
});

describe("continue a cut-off reply", () => {
  it("passes onContinue only to the last reply and sends CONTINUE_INSTRUCTION when called", async () => {
    mockConv = {
      ...mockConv,
      messages: [
        { role: "user", content: "q1" },
        { role: "assistant", content: "first", finishReason: "length" },
        { role: "user", content: "q2" },
        { role: "assistant", content: "second", finishReason: "length" },
      ],
    };
    await render(<ChatScreen id="a" />);

    const propsFor = (text: string) =>
      mockMessageView.mock.calls
        .map(([p]) => p)
        .find((p) => (p.message as { content?: string })?.content === text);

    expect(propsFor("first")?.onContinue).toBeUndefined();
    const onContinue = propsFor("second")?.onContinue as (() => void) | undefined;
    expect(onContinue).toBeDefined();

    onContinue!();
    expect(mockSend).toHaveBeenCalledWith(expect.anything(), "a", CONTINUE_INSTRUCTION, expect.anything());
  });
});
