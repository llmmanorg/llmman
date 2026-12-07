import { heardText, isNotSpeech, TRANSCRIPTION_INSTRUCTION } from "@/lib/voice/heard";

describe("isNotSpeech", () => {
  it("is true for nothing", () => {
    expect(isNotSpeech("")).toBe(true);
    expect(isNotSpeech("   \n")).toBe(true);
    expect(isNotSpeech("...")).toBe(true);
  });

  it("is true for the instruction read back, however it is cased, spaced or punctuated", () => {
    expect(isNotSpeech(TRANSCRIPTION_INSTRUCTION)).toBe(true);
    expect(isNotSpeech(`  ${TRANSCRIPTION_INSTRUCTION.toUpperCase()}\n`)).toBe(true);
    // With the comma the model may add, and in quotes.
    expect(
      isNotSpeech(
        "Transcribe the speech in this audio. Reply with only the words spoken, with no introduction, heading, or quotation marks.",
      ),
    ).toBe(true);
    expect(isNotSpeech(`"${TRANSCRIPTION_INSTRUCTION}"`)).toBe(true);
    expect(isNotSpeech("Transcribe the speech in this audio.")).toBe(true);
  });

  it("is true for a model saying there was no audio", () => {
    for (const said of [
      "No audio was provided. Please provide an audio file.",
      "no audio",
      "There is no audio in this recording.",
      "There was no speech to transcribe.",
      "I did not hear anything.",
      "I couldn't hear any speech in the recording.",
      "I'm sorry, but I can't hear any audio.",
      "Sorry, there is no audio to transcribe.",
      "The audio is silent.",
      "The recording appears to be empty.",
      "Unfortunately, no audio was attached.",
      "[BLANK_AUDIO]",
      "(silence)",
      "[ Silence ]",
      "*music*",
    ]) {
      expect([said, isNotSpeech(said)]).toEqual([said, true]);
    }
  });

  it("is false for what people say, including sentences that start alike", () => {
    for (const said of [
      "What is the capital of France?",
      "Hello, how are you today",
      "There is no milk left, add it to the list",
      "I can't find my keys",
      "I don't know what to cook tonight",
      "Sorry I am late, the bus was slow",
      "No thanks, I will pass",
      "The file is missing from the folder",
      "Transcribe this for me please",
      "[laughs] that was funny",
      "Remember to turn off the audio on the video call",
    ]) {
      expect([said, isNotSpeech(said)]).toEqual([said, false]);
    }
  });

  it("is false for a long text that happens to begin like a refusal", () => {
    const long = `No audio is a problem I run into every day with this old laptop. ${"It goes on. ".repeat(30)}`;
    expect(isNotSpeech(long)).toBe(false);
  });
});

describe("heardText", () => {
  it("trims speech and blanks what is not speech", () => {
    expect(heardText("  What time is it?  ")).toBe("What time is it?");
    expect(heardText(TRANSCRIPTION_INSTRUCTION)).toBe("");
    expect(heardText("No audio was provided.")).toBe("");
  });
});
