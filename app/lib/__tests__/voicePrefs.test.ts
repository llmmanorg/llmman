import AsyncStorage from "@react-native-async-storage/async-storage";

import {
  DEFAULT_VOICE,
  getVoicePrefs,
  loadVoicePrefs,
  parseVoicePrefs,
  setVoicePrefs,
} from "@/lib/voicePrefs";

beforeEach(async () => {
  await AsyncStorage.clear();
  await loadVoicePrefs();
});

it("defaults to the device voice, automatic input and speaking in Live", () => {
  expect(parseVoicePrefs(null)).toEqual(DEFAULT_VOICE);
  expect(DEFAULT_VOICE).toMatchObject({ speakEngine: "device", inputModel: "", speakInLive: true });
});

it("makes junk safe", () => {
  expect(parseVoicePrefs("nope")).toEqual(DEFAULT_VOICE);
  expect(parseVoicePrefs('{"speakEngine":"x","inputModel":3,"language":" en ","speakInLive":0}')).toEqual({
    ...DEFAULT_VOICE,
    language: "en",
    speakInLive: true,
  });
  expect(parseVoicePrefs('{"speakInLive":false,"speakEngine":"model","speakModel":"tts"}')).toMatchObject({
    speakInLive: false,
    speakEngine: "model",
    speakModel: "tts",
  });
});

it("stores a change and reads it back", async () => {
  await setVoicePrefs({ language: "fr-CA", speakInLive: false });
  expect(getVoicePrefs()).toMatchObject({ language: "fr-CA", speakInLive: false });
  await loadVoicePrefs();
  expect(getVoicePrefs().language).toBe("fr-CA");
});
