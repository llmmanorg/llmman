import { createOpenAICompatible } from "@ai-sdk/openai-compatible";

const llmman = createOpenAICompatible({
  name: "llmman",
  baseURL: process.env.LLMMAN_URL ?? "http://127.0.0.1:17434/v1",
  apiKey: process.env.LLMMAN_API_KEY,
  // Use json_schema so llmman receives the schema from Output.object().
  supportsStructuredOutputs: true,
});

export const model = llmman(process.env.LLMMAN_MODEL ?? "qwen3.5:0.8b");
