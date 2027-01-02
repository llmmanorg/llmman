import { stdin, stdout } from "node:process";
import { createInterface } from "node:readline";
import { streamText, type ModelMessage } from "ai";
import { model } from "./model.ts";

const messages: ModelMessage[] = [];

async function reply(input: string) {
  messages.push({ role: "user", content: input });
  let streamError: unknown;
  const result = streamText({
    model,
    messages,
    reasoning: "none",
    onError({ error }) {
      streamError = error;
    },
  });

  stdout.write("Assistant: ");
  for await (const chunk of result.textStream) {
    stdout.write(chunk);
  }
  stdout.write("\n");
  if (streamError) throw streamError;
  messages.push({ role: "assistant", content: await result.text });
}

const terminal = createInterface({ input: stdin, output: stdout, prompt: "You: " });

try {
  if (stdin.isTTY) terminal.prompt();
  for await (const line of terminal) {
    const input = line.trim();
    if (input === "/exit") break;
    if (input) await reply(input);
    if (stdin.isTTY) terminal.prompt();
  }
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
} finally {
  terminal.close();
}
