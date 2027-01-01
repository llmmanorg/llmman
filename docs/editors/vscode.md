# VS Code's own chat

VS Code's built-in chat can use a model from any OpenAI-compatible
address, with no extra extension. One page of setup points it at the
local daemon, so the model that answers is local: the same one the CLI
and every other integration would reach.

You need a recent VS Code build; this guide was written against
1.151, the December 2026 stable. The **Custom Endpoint** option in
**Add Models** and the `chat.agentHost.byokModels.enabled` setting
below are both new; if your build has neither, update first.

## Add the endpoint

1. Pull a model:

   ```sh
   llmman pull qwen3.8
   ```

   Pulling also starts the daemon, so there is nothing else to run.
   `llmman serve` is only needed later, if you have stopped it.

2. In VS Code, run **Chat: Manage Language Models**, then **Add
   Models**, then **Custom Endpoint**. Type a group name, a display
   name and any API key, and pick **Chat Completions**.

3. Fill in the file that opens:

   ```json
   [{
     "name": "llmman",
     "vendor": "customendpoint",
     "apiKey": "llmman",
     "apiType": "chat-completions",
     "models": [{
       "id": "qwen3.8",
       "name": "qwen3.8 (llmman)",
       "url": "http://127.0.0.1:17434/v1/chat/completions",
       "toolCalling": true,
       "vision": false,
       "maxInputTokens": 28000,
       "maxOutputTokens": 4000
     }]
   }]
   ```

   Any text works as the key, unless the daemon has API keys set (see
   [Authentication](../api.md#authentication)): then use one of them.

   The two token numbers together must fit in the model's context
   window. Too high, and a long conversation overflows the context;
   too low, and VS Code trims it early. Once the model has answered a
   request, `llmman ps` shows its context window under `CONTEXT`, so
   size the pair against that.

   The `id` is the name you pulled; `llmman list` shows the models you
   have.

## Chat and agent mode

The model answers in the chat view. Agent mode needs a model that can
call tools, so pick one that can (`toolCalling: true` above only says
the endpoint supports the calls; the model has to use them). Inline
suggestions do not use this model: they are Copilot's.

VS Code's agent (Copilot) harness needs the experimental setting
`chat.agentHost.byokModels.enabled` on; the older Local harness is
removed in February 2027. This guide is written for the Copilot
harness.

## Check it worked

Ask one question in the chat, then let the agent edit a file.
`llmman log` shows both requests, with the model and the route of
each.

## Troubleshooting

- **No Custom Endpoint under Add Models**: your VS Code is older than
  the provider; update and reopen the editor.
- **The model is missing from the chat's picker**: save the JSON file,
  then restart VS Code.
- **The model is not found**: the `id` must name a model that
  `llmman list` shows.
- **Nothing appears in `llmman log`**: check the `url` port against
  what the daemon prints at startup, and that no other program holds
  that port.
- **Requests fail with context errors**: lower `maxInputTokens` and
  `maxOutputTokens` to fit the `CONTEXT` that `llmman ps` shows.
