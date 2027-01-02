import { generateText, Output } from "ai";
import { z } from "zod";
import { model } from "./model.ts";

const order = z.object({
  customer: z.string(),
  product: z.string(),
  quantity: z.int().positive(),
  city: z.string(),
});

const note =
  "hi, Alice here... blue notebooks please! need three of them. ship to London, thanks!";

try {
  const { output } = await generateText({
    model,
    output: Output.object({ schema: order }),
    prompt: `Extract the order from this note: ${note}`,
    reasoning: "none",
    temperature: 0,
  });
  console.log(JSON.stringify(output, null, 2));
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
}
