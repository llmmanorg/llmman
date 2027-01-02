# TypeScript examples

Both examples use the [Vercel AI SDK](https://ai-sdk.dev/).
[model.ts](model.ts) points its OpenAI-compatible provider at llmman.
Run the TypeScript files directly with Node.js 24+ or 22.x (22.18 or later).

Start `llmman serve` in one terminal. In a second terminal, from this
directory, install the dependencies and pull the model:

```sh
npm install
llmman pull qwen3.5:0.8b
```

Run `npm run chat` to start [chat.ts](chat.ts). It streams replies and
keeps the conversation in memory until you type `/exit`. Try “My train to
Bath leaves at 09:15. Which city am I going to?” and then “When does my
train leave?”

Run `npm run extract` to see [extract.ts](extract.ts) turn a messy order
note into a typed object. The SDK checks the reply against a Zod schema
before the script prints it:

```json
{
  "customer": "Alice",
  "product": "blue notebooks",
  "quantity": 3,
  "city": "London"
}
```

To type-check both examples, run `npx tsc --noEmit`.

Set these variables in the shell running Node.js to change the defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLMMAN_URL` | `http://127.0.0.1:17434/v1` | OpenAI base URL. Keep the `/v1`. |
| `LLMMAN_MODEL` | `qwen3.5:0.8b` | Model for both examples. |
| `LLMMAN_API_KEY` | Unset | Key to send to the daemon. |

If the daemon has `LLMMAN_API_KEYS` set, set `LLMMAN_API_KEY` to one of
its [configured keys](../../docs/api.md#authentication). The SDK sends
`Authorization: Bearer <key>` with each request.

If you call the daemon from a browser page, `localhost` origins are
allowed by default. Add other sites to the daemon's
[`LLMMAN_ORIGINS`](../../docs/configuration.md#environment-variables).
Keep private API keys out of browser code.
