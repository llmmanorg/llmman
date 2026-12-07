import {
  findHostedTranscriber,
  paramsFromName,
  looksLikeSpeechModel,
  looksLikeTranscriptionModel,
  pickSpeaker,
  pickTranscriptionModel,
  speechModels,
  transcriptionModels,
} from "@/lib/voice/models";

const m = (id: string, ...capabilities: string[]) => ({
  id,
  capabilities: capabilities.length ? capabilities : null,
});
const local = [
  m("chat", "completion"),
  m("gemma4", "completion", "vision", "audio"),
  m("nemotron-transcribe", "audio"),
  m("flux", "image"),
  m("ltx", "image", "video", "audio"),
  m("unknown"),
];

it("offers speech models first, then chat models that take audio, never picture models", () => {
  expect(transcriptionModels(local).map((x) => x.id)).toEqual(["nemotron-transcribe", "gemma4"]);
  expect(speechModels(local).map((x) => x.id)).toEqual(["gemma4", "nemotron-transcribe"]);
});

// A DGX Spark's models, with the sizes /api/tags gave (bytes).
const GB = 1e9;
const sized = (id: string, size: number, ...capabilities: string[]) => ({ ...m(id, ...capabilities), size });
const spark = (lfm: string[], nemotron: string[]) => [
  sized("docker.io/ai/gemma4:12b", 8.1 * GB, "completion", "vision", "audio"),
  sized("docker.io/ai/gemma4:latest", 5.4 * GB, "completion", "vision", "audio"),
  sized("docker.io/ai/qwen3.5:0.8b", 0.74 * GB, "completion", "vision"),
  sized("docker.io/ai/qwen3.8:27b", 17.7 * GB, "completion", "vision"),
  sized("hf.co/LiquidAI/LFM3-Audio-2B-GGUF:latest", 1.6 * GB, ...lfm),
  sized("hf.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF:latest", 18.5 * GB, ...nemotron),
];
const ids = (list: { id: string }[]) => list.map((x) => x.id.replace(/^.*\//, ""));

describe("automatic transcription model", () => {
  it("prefers LFM3-Audio over Gemma 4 12B, with the capabilities the daemon may give", () => {
    for (const lfm of [["completion", "audio"], ["audio"], ["completion"]]) {
      const list = spark(lfm, ["completion", "audio"]);
      expect(pickTranscriptionModel(list, [], "")).toBe("hf.co/LiquidAI/LFM3-Audio-2B-GGUF:latest");
    }
  });
  it("orders speech models by size, then chat models with audio smallest first, and leaves out the rest", () => {
    expect(ids(transcriptionModels(spark(["completion", "audio"], ["completion", "audio"])))).toEqual([
      "LFM3-Audio-2B-GGUF:latest",
      "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF:latest",
      "gemma4:latest",
      "gemma4:12b",
    ]);
  });
  it("takes Nemotron Transcribe when it is the only speech model, even listed as a chat model", () => {
    const list = spark(["completion", "vision"], ["completion", "audio"]).filter((x) => !/LFM3/.test(x.id));
    expect(pickTranscriptionModel(list, [], "")).toMatch(/Nemotron-3.5-Transcribe/);
  });
  it("falls to the smallest chat model with audio when no speech model exists", () => {
    const list = spark([], []).filter((x) => /gemma4/.test(x.id));
    expect(pickTranscriptionModel(list, [], "")).toBe("docker.io/ai/gemma4:latest");
  });
  it("uses a size in the name when the daemon gave none", () => {
    const list = [
      m("a/Big-Chat-27B", "completion", "audio"),
      m("a/Small-Chat-2B", "completion", "audio"),
      m("a/Tiny-Chat-0.8b", "completion", "audio"),
      m("a/Unsized", "completion", "audio"),
    ];
    expect(ids(transcriptionModels(list))).toEqual([
      "Tiny-Chat-0.8b",
      "Small-Chat-2B",
      "Big-Chat-27B",
      "Unsized",
    ]);
    expect(paramsFromName("docker.io/ai/qwen3.5:0.8b")).toBe(0.8);
    expect(paramsFromName("hf.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF")).toBe(30);
    expect(paramsFromName("hf.co/x/SmolLM2-135M-Instruct")).toBeCloseTo(0.135);
    expect(paramsFromName("gemma-3n-e4b")).toBe(4);
    expect(paramsFromName("gemma4:latest")).toBeNull();
  });
  it("recognises dedicated speech models by name, not text models of the same family", () => {
    const list = [
      m("nvidia/nemotron-nano-9b", "completion"),
      m("openai/whisper-large-v3-turbo", "completion", "audio"),
      m("mistral/Voxtral-Mini-3B", "completion", "audio"),
      m("nvidia/parakeet-tdt-0.6b", "audio"),
      m("Qwen/Qwen2-Audio-7B", "completion", "audio"),
      m("org/casserole-chat", "completion", "audio"),
      m("x/granite-speech-3.3-2b", "completion", "audio"),
      m("x/Qwen3-ASR-1.7B", "audio"),
    ];
    expect(ids(transcriptionModels(list))).toEqual([
      "parakeet-tdt-0.6b",
      "Qwen3-ASR-1.7B",
      "granite-speech-3.3-2b",
      "Voxtral-Mini-3B",
      "Qwen2-Audio-7B",
      "whisper-large-v3-turbo",
      "casserole-chat",
    ]);
  });
  it("never picks a model that makes sound for want of another", () => {
    const list = [m("hf.co/x/Kokoro-82M", "audio"), m("hf.co/x/orpheus-tts-3b", "completion", "audio")];
    expect(ids(transcriptionModels(list))).toEqual(["Kokoro-82M", "orpheus-tts-3b"]);
    expect(pickTranscriptionModel(list, [], "")).toBeNull();
    expect(pickTranscriptionModel([...list, m("c", "completion", "audio")], [], "")).toBe("c");
  });
  it("keeps the user's choice, whatever the order", () => {
    const list = spark(["completion", "audio"], ["completion", "audio"]);
    expect(pickTranscriptionModel(list, [], "docker.io/ai/gemma4:12b")).toBe("docker.io/ai/gemma4:12b");
  });
});

describe("pickTranscriptionModel", () => {
  it("uses the first model that can, with no choice", () => {
    expect(pickTranscriptionModel(local, [], "")).toBe("nemotron-transcribe");
  });
  it("uses the user's choice when the server offers it", () => {
    expect(pickTranscriptionModel(local, [], "gemma4")).toBe("gemma4");
    expect(pickTranscriptionModel(local, [{ id: "openai" }], "llmman.provider/openai/whisper-1")).toBe(
      "llmman.provider/openai/whisper-1",
    );
  });
  it("ignores a choice the server does not offer", () => {
    expect(pickTranscriptionModel(local, [], "gone")).toBe("nemotron-transcribe");
    expect(pickTranscriptionModel(local, [], "llmman.provider/openai/whisper-1")).toBe("nemotron-transcribe");
  });
  it("is null when nothing local can", () => {
    expect(pickTranscriptionModel([m("chat", "completion")], [], "")).toBeNull();
  });
});

describe("findHostedTranscriber", () => {
  it("finds a speech-to-text model in a provider's catalog, loading it when needed", async () => {
    const providerModels = jest.fn(async (id: string) =>
      id === "groq" ? [{ id: "llama-3" }, { id: "whisper-large-v3" }] : [{ id: "gpt-5" }],
    );
    const out = await findHostedTranscriber({ providerModels }, [
      { id: "openai", models: null },
      { id: "groq", models: null },
    ]);
    expect(out).toBe("llmman.provider/groq/whisper-large-v3");
    expect(providerModels).toHaveBeenCalledTimes(2);
  });
  it("uses a catalog already loaded, and gives null when none has one", async () => {
    const providerModels = jest.fn();
    expect(
      await findHostedTranscriber({ providerModels }, [{ id: "a", models: [{ id: "gpt-4o-transcribe" }] }]),
    ).toBe("llmman.provider/a/gpt-4o-transcribe");
    expect(providerModels).not.toHaveBeenCalled();
    expect(
      await findHostedTranscriber({ providerModels: async () => [{ id: "x" }] }, [{ id: "a", models: null }]),
    ).toBeNull();
    expect(
      await findHostedTranscriber(
        {
          providerModels: async () => {
            throw new Error("x");
          },
        },
        [{ id: "a", models: null }],
      ),
    ).toBeNull();
  });
});

it("recognises speech models in a catalog by name", () => {
  expect(
    ["whisper-1", "gpt-4o-mini-transcribe", "nvidia/parakeet", "scribe_v1"].every(
      looksLikeTranscriptionModel,
    ),
  ).toBe(true);
  expect(looksLikeTranscriptionModel("gpt-5")).toBe(false);
  expect(["tts-1", "gpt-4o-mini-tts", "kokoro"].every(looksLikeSpeechModel)).toBe(true);
  expect(looksLikeSpeechModel("whisper-1")).toBe(false);
});

describe("pickSpeaker", () => {
  const base = { speakEngine: "device" as const, speakModel: "", language: "" };
  it("defaults to the device voice", () => {
    expect(pickSpeaker(base, local, [])).toEqual({ kind: "device" });
    expect(pickSpeaker({ ...base, language: "fr-CA" }, local, [])).toEqual({
      kind: "device",
      language: "fr-CA",
    });
  });
  it("uses a speech model when chosen and offered", () => {
    expect(pickSpeaker({ ...base, speakEngine: "model", speakModel: "gemma4" }, local, [])).toEqual({
      kind: "model",
      model: "gemma4",
    });
  });
  it("falls back to the device voice when the model is not offered here", () => {
    expect(pickSpeaker({ ...base, speakEngine: "model", speakModel: "gone" }, local, [])).toEqual({
      kind: "device",
    });
  });
});
