import { playAudio } from "@/lib/voice/playback";

const mockFiles: { create: jest.Mock }[] = [];
jest.mock("expo-file-system", () => ({
  Paths: { cache: "cache" },
  File: class {
    exists = false;
    uri = "file:///x.wav";
    create = jest.fn();
    write = jest.fn();
    delete = jest.fn();
    constructor() {
      mockFiles.push(this);
    }
  },
}));

let releaseRoute: () => void = () => {};
jest.mock("expo-audio", () => ({
  setAudioModeAsync: () => new Promise<void>((r) => (releaseRoute = r)),
  createAudioPlayer: jest.fn(),
}));

it("writes no file when cancelled while the speaker is being routed", async () => {
  const playing = playAudio(new Uint8Array([1]));
  playing.cancel();
  releaseRoute();
  await playing.done;
  await Promise.resolve();
  expect(mockFiles[0]!.create).not.toHaveBeenCalled();
});
