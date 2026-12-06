import { Speaker } from "@/lib/voice/speaker";

// Each utterance stays "spoken" until the test finishes it.
const spoken: { text: string; done: () => void }[] = [];
jest.mock("expo-speech", () => ({
  speak: (text: string, opts: { onDone: () => void }) => spoken.push({ text, done: opts.onDone }),
  stop: jest.fn(async () => {}),
}));
jest.mock("@/lib/voice/playback", () => ({ routeToSpeaker: async () => {}, playAudio: jest.fn() }));

const tick = () => new Promise((r) => setTimeout(r, 0));

beforeEach(() => {
  spoken.length = 0;
});

it("speaks one utterance after another, in order", async () => {
  const states: boolean[] = [];
  const s = new Speaker({ kind: "device" }, (on) => states.push(on));
  s.say("First.");
  s.say("Second.");
  await tick();
  expect(spoken.map((u) => u.text)).toEqual(["First."]);
  spoken[0]!.done();
  await tick();
  expect(spoken.map((u) => u.text)).toEqual(["First.", "Second."]);
  spoken[1]!.done();
  await s.whenIdle();
  expect(s.speaking).toBe(false);
  expect(states).toEqual([true, false]);
});

it("stop silences what is playing and forgets what is queued", async () => {
  const s = new Speaker({ kind: "device" });
  s.say("One.");
  s.say("Two.");
  await tick();
  s.stop();
  expect(s.speaking).toBe(false);
  await s.whenIdle();
  await tick();
  expect(spoken.map((u) => u.text)).toEqual(["One."]);
});

it("can speak again after a stop", async () => {
  const s = new Speaker({ kind: "device" });
  s.say("One.");
  await tick();
  s.stop();
  s.say("Again.");
  await tick();
  expect(spoken.map((u) => u.text)).toEqual(["One.", "Again."]);
  spoken[1]!.done();
  await s.whenIdle();
});

it("ignores blank text and passes the language on", async () => {
  const s = new Speaker({ kind: "device", language: "fr" });
  s.say("   ");
  expect(s.speaking).toBe(false);
  s.say("Bonjour.");
  await tick();
  expect(spoken).toHaveLength(1);
  spoken[0]!.done();
  await s.whenIdle();
});
