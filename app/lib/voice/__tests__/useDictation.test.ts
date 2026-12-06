import { act, renderHook } from "@testing-library/react-native";

import { alert } from "@/lib/alert";
import { NOT_HEARD, TRANSCRIPTION_INSTRUCTION } from "@/lib/voice/heard";
import { useDictation } from "@/lib/voice/useDictation";

jest.mock("@/lib/alert", () => ({ alert: jest.fn() }));
jest.mock("expo-router", () => ({
  useFocusEffect: (cb: () => void | (() => void)) => {
    require("react").useEffect(cb, [cb]);
  },
}));
jest.mock("@/lib/voice/permission", () => ({
  getMicStatus: async () => ({ state: "granted" }),
  requestMic: async () => ({ state: "granted" }),
  openMicSettings: jest.fn(),
}));

const mockMic = { start: jest.fn(async () => {}), stop: jest.fn(), cancel: jest.fn(async () => {}) };
jest.mock("@/lib/voice/useMicRecorder", () => ({ useMicRecorder: () => mockMic }));

const mockTranscriber = { model: jest.fn(async () => "m"), run: jest.fn() };
jest.mock("@/lib/voice/useTranscriber", () => ({ useTranscriber: () => mockTranscriber }));

const WAV = new Uint8Array([1, 2, 3]);

async function dictate(onText: (t: string) => void) {
  const hook = await renderHook(() => useDictation(onText));
  await act(async () => hook.result.current.toggle());
  expect(hook.result.current.state).toBe("recording");
  await act(async () => hook.result.current.toggle());
  return hook;
}

beforeEach(() => {
  jest.clearAllMocks();
  mockMic.stop.mockResolvedValue(WAV);
  mockTranscriber.run.mockResolvedValue("What is the capital of France?");
});

it("puts the words in the bar", async () => {
  const onText = jest.fn();
  const { result } = await dictate(onText);
  expect(onText).toHaveBeenCalledWith("What is the capital of France?");
  expect(result.current.notice).toBeNull();
  expect(result.current.state).toBe("idle");
});

it("sends nothing and says so when the recording held no speech", async () => {
  mockMic.stop.mockResolvedValue(null);
  const onText = jest.fn();
  const { result } = await dictate(onText);
  expect(mockTranscriber.run).not.toHaveBeenCalled();
  expect(onText).not.toHaveBeenCalled();
  expect(result.current.notice).toBe(NOT_HEARD);
  expect(result.current.notice).toBe("I did not hear anything");
  expect(alert).not.toHaveBeenCalled();
});

it("says so when the model's answer was not speech (the transcriber blanks those)", async () => {
  mockTranscriber.run.mockResolvedValue("");
  const onText = jest.fn();
  const { result } = await dictate(onText);
  expect(onText).not.toHaveBeenCalled();
  expect(result.current.notice).toBe(NOT_HEARD);
});

it("clears the notice on the next recording", async () => {
  mockMic.stop.mockResolvedValueOnce(null);
  const { result } = await dictate(jest.fn());
  expect(result.current.notice).toBe(NOT_HEARD);
  await act(async () => result.current.toggle());
  expect(result.current.notice).toBeNull();
});

it("the instruction text is what the server asks, so it is never taken for speech", () => {
  expect(TRANSCRIPTION_INSTRUCTION).toMatch(/^Transcribe the speech in this audio\./);
});

it("ends the recording when the screen is left", async () => {
  const hook = await renderHook(() => useDictation(jest.fn()));
  await act(async () => hook.result.current.toggle());
  expect(hook.result.current.state).toBe("recording");
  await hook.unmount();
  expect(mockMic.cancel).toHaveBeenCalled();
});

it("does not start recording after the screen was left while it waited for the model", async () => {
  let ready: (m: string) => void = () => {};
  mockTranscriber.model.mockImplementationOnce(() => new Promise<string>((r) => (ready = r)));
  const hook = await renderHook(() => useDictation(jest.fn()));
  let pending: Promise<void> = Promise.resolve();
  await act(async () => {
    pending = hook.result.current.toggle();
  });
  await hook.unmount();
  await act(async () => {
    ready("m");
    await pending;
  });
  expect(mockMic.start).not.toHaveBeenCalled();
});
