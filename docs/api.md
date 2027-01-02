# HTTP API

`llmman serve` listens on `127.0.0.1:17434` by default (`LLMMAN_HOST`
changes it; see [configuration.md](configuration.md)) and speaks the
Ollama, OpenAI, Anthropic and Gemini wire formats, plus a small API of its
own.

| API | Endpoints |
|-----|-----------|
| Ollama | `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/show`, `/api/pull`, `/api/push`, `/api/copy`, `/api/create`, `/api/blobs/{digest}`, `/api/ps`, `/api/delete`, `/api/version`, `/api/web_search`, `/api/web_fetch` ([web-search.md](web-search.md)) |
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/v1/models/{model}`, `/v1/responses`, `/v1/responses/input_tokens`, `/v1/audio/transcriptions` (also `/audio/transcriptions`), `/v1/audio/translations` (also `/audio/translations`), `/v1/audio/speech`, `/tts` (llama-server's own text to speech), `/v1/images/generations`, `/v1/videos`, `/v1/videos/{id}`, `/v1/videos/{id}/content`, `/v1/realtime` (WebSocket), `/v1/systemone` (llama-server's own API for decision models) |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` |
| Gemini | `/v1beta/models/{model}:generateContent`, `/v1beta/models/{model}:streamGenerateContent`, `/v1beta/models/{model}:countTokens` |
| Gemini, pinned model | `/gemini/{encoded-model}/v1beta/models/{name}:generateContent`, `/gemini/{encoded-model}/v1beta/models/{name}:streamGenerateContent`, `/gemini/{encoded-model}/v1beta/models/{name}:countTokens`; `{encoded-model}` is the model name in base64url, and `llmman launch gemini` sets this base URL up for you |
| llmman | `/llmman/providers`, `/llmman/providers/{id}`, `/llmman/providers/{id}/key`, `/llmman/providers/{id}/login`, `/llmman/logins/{flow}`, `/llmman/models`, `/llmman/sessions`, `/llmman/node`, `/llmman/connect`, `/llmman/pair`, `/llmman/pair/codes`, `/llmman/pair/codes/{code}`, `/llmman/devices`, `/llmman/devices/{id}`, `/llmman/search`, `/llmman/search/model`, `/llmman/search/popular`, `/llmman/search/avatar`, `/llmman/shell`, `/llmman/web-search` |
| Web UI | `/`, `/ui/*` and, for a browser, any other path outside the prefixes above (`/models`, `/c/<id>`) — see [webui.md](webui.md) |
| llama.cpp | `/props`, `/infill` (code completion for editors) |
| Health check | `/health`, `/v1/health`: `{"status":"ok"}` while the server runs, without an API key |
| Prometheus | `/metrics` (on a loopback address or with API keys; `LLMMAN_METRICS` forces it on or off) |

Every route but the health check and the web UI's own files requires an API
key when the daemon has any configured; see [Authentication](#authentication).

Use it as a drop-in Ollama server:

```
OLLAMA_HOST=127.0.0.1:17434 ollama run unsloth/Qwen3.5-0.8B-GGUF
```

Or with any Ollama, OpenAI, Anthropic or Gemini client. `http://127.0.0.1:17434/`
in a browser is llmman's own web UI ([webui.md](webui.md)).

## Use it from Python or JavaScript

The official OpenAI and Anthropic clients work with `llmman serve`
unchanged. Only the base URL and the API key differ from talking to
the hosted services.

- The OpenAI base URL ends in `/v1`:
  `http://127.0.0.1:17434/v1`. The Anthropic base URL does not,
  `http://127.0.0.1:17434`, because that client adds `/v1/messages`
  itself. Swapping the two gives a `404`.
- Both clients require an API key, but any text works unless the
  daemon has keys set; see [Authentication](#authentication). With
  keys set, pass one of them instead.

The examples use `unsloth/Qwen3.5-0.8B-GGUF`, which thinks before it
answers by default. They turn thinking off and cap the reply at 256
tokens, so a short prompt gets a short answer. On the Anthropic API a
thinking reply starts with a `thinking` block, which has no `text`, so
`message.content[0].text` would otherwise fail in Python and be
`undefined` in JavaScript.

### OpenAI Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:17434/v1", api_key="llmman")

response = client.chat.completions.create(
    model="unsloth/Qwen3.5-0.8B-GGUF",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
    max_tokens=256,
    reasoning_effort="none",
)
print(response.choices[0].message.content)
```

For a runnable version with a local model, see [chat.py](../examples/python/chat.py).

### OpenAI JavaScript

This one streams the reply as it arrives:

```js
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:17434/v1",
  apiKey: "llmman",
});

const stream = await client.chat.completions.create({
  model: "unsloth/Qwen3.5-0.8B-GGUF",
  messages: [{ role: "user", content: "Say hello in one short sentence." }],
  max_tokens: 256,
  reasoning_effort: "none",
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
process.stdout.write("\n");
```

### Anthropic Python

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:17434", api_key="llmman")

message = client.messages.create(
    model="unsloth/Qwen3.5-0.8B-GGUF",
    max_tokens=256,
    thinking={"type": "disabled"},
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
)
print(message.content[0].text)
```

### Anthropic JavaScript

```js
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: "http://127.0.0.1:17434",
  apiKey: "llmman",
});

const message = await client.messages.create({
  model: "unsloth/Qwen3.5-0.8B-GGUF",
  max_tokens: 256,
  thinking: { type: "disabled" },
  messages: [{ role: "user", content: "Say hello in one short sentence." }],
});
console.log(message.content[0].text);
```

### Gemini Python

Recent `google-genai` releases call `/v1` paths unless told otherwise, so set
`api_version` to `v1beta`:

```python
from google import genai
from google.genai import types

client = genai.Client(
    api_key="llmman",
    http_options=types.HttpOptions(
        base_url="http://127.0.0.1:17434", api_version="v1beta"
    ),
)

response = client.models.generate_content(
    model="unsloth/Qwen3.5-0.8B-GGUF",
    contents="Say hello in one short sentence.",
)
print(response.text)
```

`streamGenerateContent` answers with server-sent events when the URL ends in
`?alt=sse`, as `google-genai` asks, and otherwise with one JSON array whose
elements arrive as they are generated.

## Images and video

A diffusion model served by `llmman serve` answers `POST /v1/images/generations`
and `POST /v1/videos`. The fields and which models work are in
[backends.md](backends.md#vllm-omni-diffusers-pipelines).

Make a picture and save it:

```sh
curl -s http://127.0.0.1:17434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/LTX-2.3-GGUF", "prompt": "A cat reading a book"}' \
  | jq -r '.data[0].b64_json' | base64 -d > cat.png
```

Start a video, check on its job, and download the mp4:

```sh
curl -s http://127.0.0.1:17434/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/LTX-2.3-GGUF", "prompt": "waves on a beach", "seconds": 2}' \
  > video.json
id=$(jq -r .id video.json)
curl -s "http://127.0.0.1:17434/v1/videos/$id"
curl -s -o beach.mp4 "http://127.0.0.1:17434/v1/videos/$id/content"
```

`POST /v1/videos` answers with the finished job, and its `content_url` is
`/v1/videos/{id}/content` when the mp4 can be made. `GET /v1/videos/{id}` reads
the job again.

## Model lifecycle

Models load on demand, each in its own backend subprocess
(`llama-server`, `vllm`, `sglang`, `mlx_lm.server` or `ds4-server`; see [backends.md](backends.md))
on a random loopback port, reused by later requests.

An idle model unloads after `keep_alive` (default 5 minutes, as in
Ollama; per-request, or daemon-wide via `LLMMAN_KEEP_ALIVE`);
`llmman ps`/`/api/ps` report each model's `expires_at`.
`LLMMAN_MAX_LOADED_MODELS` caps how many stay loaded, evicting the
least-recently-used idle one. `llmman stop <model>` (or `keep_alive: 0`
on `/api/generate`) unloads immediately.

### Memory in `/api/ps`

`size` is the memory the engine reported for a loaded model on this machine,
`size_vram` the part of it in GPU memory. Both are read while it loads and are
the source of [`llmman_model_memory_bytes`](metrics.md#metric-families);
llmman does not measure or estimate them.

| Case | `size_vram` | `size` | `processor` ends in |
|------|-------------|--------|---------------------|
| The engine reports nothing | 0 | what the model is stored at | nothing added |
| CPU only | 0 | the engine's total | `, 0% GPU` |
| Partly offloaded | the GPU part | the engine's total | `, 60% GPU` |
| Several GPUs | their sum | the engine's total | as above |
| Memory shared by CPU and GPU (DGX Spark, Apple) | what the engine allocated for the GPU | the engine's total | as above |

A `size_vram` of 0 alone therefore does not mean the model runs on the CPU,
though some clients print it as `100% CPU`; `processor` tells the two apart.
`llama-server` reports by default, and so does vLLM in a container (on a CPU,
the weights only). A local vLLM, SGLang, MLX, ds4 and speech models report
nothing.

`llama-server` logs its memory only at log level 4, so llmman sets
`LLAMA_ARG_LOG_VERBOSITY=4` for it and leaves the lines that level adds out
of the log. Of its info lines only the usual ones of a start and of each
request are shown; any other, also one a later version adds, is hidden.
Warnings and errors are always shown. With a log option of your own
(`--log-*`, `-lv`, `-v` in `LLMMAN_LLAMA_ARGS`, or `LLAMA_ARG_LOG_*` in the
environment of a local `llama-server`) llmman does neither: every line is
shown, and below level 4 current builds report nothing.

With all layers on the GPU the share can still be below 100%: `llama-server`
keeps some buffers in CPU memory.

`details` is as in `/api/tags`, absent when it is not known, for example
because the model is gone from the store.

### Unloading

Whichever way a model is unloaded, and when the daemon exits on SIGINT or
SIGTERM, its backend is stopped with it; a container backend is stopped
and removed by name, so none keeps running (or holding GPU memory) once
`llmman ps` no longer lists its model. If the runtime cannot confirm a container is gone, the
unload fails with 503 and the model stays listed.

## Ollama API notes

`/api/chat` supports Ollama's `tools` (function calling, streamed back as
`message.tool_calls` with their `id`, and matched to `tool_call_id` on
the way back in), `images` (vision, base64, same as Ollama's own wire
format), `think`, and `format` (`"json"` or a JSON Schema object, for
constrained structured output). Any other `format` is refused with a 400;
`null` and `""` count as none. With `"json"`, a hosted model whose messages
never mention JSON is also told to respond in it, since OpenAI refuses the
request otherwise. `/api/generate` takes `system` and
`images` too; `raw`, `suffix` and `template` are refused with a 400,
since llmman leaves templating to the backend.

Of `options`, `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `seed`,
`stop`, `num_predict`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`,
`frequency_penalty`, `num_thread` and `num_ctx` apply. `num_ctx` is the
window a llama-server model is loaded with, over `LLMMAN_CONTEXT_LENGTH` (`LLMMAN_EMBEDDING_CONTEXT_LENGTH` for an embedding model) and cut to its trained
context. As in Ollama, a model loaded with another window is reloaded once
its requests finish, and requests that arrive meanwhile wait. A request with
no `num_ctx` uses whichever window is loaded. A `repeat_last_n` of `-1` is
that whole window, and a larger value is cut to it. The `done`
chunk carries Ollama's counts and durations (`prompt_eval_count`,
`eval_count`, `total_duration`, ...) and `done_reason` is `stop` or
`length` as in Ollama, which reports a tool-calling turn as `stop`.
`prompt_eval_count` is the whole prompt, as in Ollama, and
`prompt_eval_cached_count` how much of it came from the cache.

`/api/chat` and `/api/generate` take `logprobs` (`true`) and `top_logprobs`
(0 to 20; outside that is a `400`). Each streamed line then has a
top-level `logprobs` list with the `token`, `logprob` and `bytes` of each of
its tokens, and a `"stream": false` reply has one list for the whole reply.
With a `top_logprobs` of 1 or more, each token also has a `top_logprobs` list
of that many of the likeliest tokens. `top_logprobs` without `logprobs` lists
nothing. llama-server refuses `logprobs` together with `tools`, since llmman
always streams from it: that request is a `400`.

`/api/embed` and `/api/embeddings` work with any GGUF embedding model
(one with a pooling type, e.g. `embeddinggemma`, `nomic-embed-text`):
`llama-server` is started with `--embeddings` for it, so `/v1/embeddings`
works too. An empty `input` on `/api/embed` or an empty `prompt` on
`/api/embeddings` loads the model without computing embeddings.
When asked to compute embeddings for a GGUF with a known architecture but
no pooling type, all three routes return `400` before loading it or evicting
another model. They also return `400` and suggest an embedding model if a
local engine returns `501`.
Both Ollama embedding routes accept `options.num_ctx` and
`options.num_thread` with the same load rules as `/api/chat` and
`/api/generate`.
`/api/embed` and `/v1/embeddings` honour `dimensions`: each vector
is cut to that many values and re-normalised. An input longer than the
model's context is cut to it by `/api/embed` (unless `truncate` is `false`)
and is a `400` on `/v1/embeddings`, as on OpenAI's.

A request to generate text with a local GGUF embedding model or reranker
returns `400` before loading the model. This also applies to a safetensors
model whose `modules.json` declares a Sentence Transformers `Pooling` module.
If a compressed archive exceeds the 64 MiB scan limit, the listing falls
back to `completion`. Serving still checks the extracted model.
The same check applies to a model already in memory. You can still preload
it without a prompt. Computing embeddings still needs a backend that supports
them. [MLX](backends.md#mlx-macos) does not.

`/api/tags` lists each model with the `details` `/api/show` gives it (`format`,
`family`, `parameter_size`, `quantization_level`), read from the GGUF header
once per model.

`think` is `true`/`false` or a level (`minimal`, `low`, `medium`,
`high`, `xhigh`, `max`), forwarded as llama-server's
`chat_template_kwargs`. `/api/show` returns `capabilities` and, for a
local model with one, `template`. They are `completion` (`embedding` for a
pooling model, `decision` for a decision model), `vision` or `audio` with a projector
that has that encoder, `tools` when the chat template renders a request's
`tools`, and `thinking` when it handles reasoning. A llama-server model that thinks also gets Ollama's
`thinking: {"values": [...], "default": ...}`: `false` plus the levels its
template names (Qwen3.8: `low`, `medium`, `xhigh`), or `minimal`, `low`, `medium`
and `high` for a switch-only template (Qwen3.5, Gemma 4). The `default` is
what an omitted `think` does, which is thinking: llama-server defines
`enable_thinking` itself before a model's own template runs, whatever
default that template names. On `/api/chat` and
`/api/generate` a `think` level outside `values` becomes the `default`, as in
Ollama; a `think` that is not a boolean or string is a `400`.

On `/api/chat` and `/api/generate`, `think: "minimal"` and `"low"` also
get the thinking budget a local `/v1/chat/completions` gives those
levels (see [OpenAI API notes](#openai-api-notes)), sized from
`num_predict`.

`/api/create` supports `from` (alias a model) and `files` (GGUFs uploaded
via `/api/blobs/{digest}`, as `ollama create` does). Modelfile fields such
as `system` or `quantize` are refused with a 400: the GGUF's own chat
template applies.

`/api/pull` and `/api/push` stream their progress, a failed transfer being the
last line of a `200`. With `"stream": false` they answer once, when they are
done: `{"status": "success"}`, with a pull's verification warnings in `notices`
if there are any, or `{"error": ...}` with a `404` for a model that is not there
and a `500` for any other failure. Either way, what is refused before the
transfer starts has its own status: a `400` for a missing or invalid name, a
`404` for a push of a model that is not in the store.

A pull of a stored model asks its registry or Hugging Face whether it moved on,
and says which it was in `result`, on a line of its own before the last one or
in the one object: `updated`, `up_to_date`, or `kept` when that could not be
told, with the reason in a notice. An update that fails leaves the stored model
as it was.

### Pulling a gated Hugging Face model

`/api/pull` takes an optional `hf_token` beside `model`: a Hugging Face access
token for that pull's Hub calls, used in place of the daemon's `HF_TOKEN` and
`llmman login hf.co` token. It is not stored, logged or echoed, and is ignored
for a model that is not on Hugging Face. A 401 or 403 from the Hub comes back
in the `{"error"}`, saying whether a token was sent. Send it only over https or
loopback.

## Errors

An error the daemon makes itself has the shape its route's clients read:

| Route | Body |
| --- | --- |
| `/api/*`, `/llmman/*`, `/tts`, `/props`, `/infill` | `{"error": "text"}` |
| `/v1/*`, `/audio/*` | `{"error": {"message", "type", "param", "code"}}` |
| `/v1/messages`, `/v1/messages/count_tokens` | `{"type": "error", "error": {"type", "message"}}` |
| `/v1beta/*`, `/gemini/*` | `{"error": {"code", "message", "status"}}` |

An unknown `/llmman/*` route, or a session to close that is not open, is a `404`
with no body.

A `503` of the daemon's own, such as a full queue, has a `Retry-After` header with the
seconds to wait.

An error from a provider or an engine is relayed as it came, unless the request
had to be translated for it: then its answer is the text of an error in the
route's own shape. `/v1/responses` relays a `4xx`, and any error of a local
engine, as it came even then.

These are not `500`s:

- Where a route takes JSON, a body that is not, or that lacks a field the route
  needs, is a `400`.
- A model that is neither in the store nor on its registry (or Hugging Face)
  is a `404` naming it, on every route that loads one. Docker Hub and Hugging
  Face answer an anonymous request for a missing repository as for a private
  one; that is a `404` too, with their words after the name. Any other failed
  pull, a refused login or another registry's denial included, is a `500`.
- A prompt longer than the context is a `400` on `/api/chat`, `/api/generate`
  and `/v1/messages`, as on `/v1/chat/completions`.

A chat template that needs alternating roles (Gemma, Llama 2, Mistral)
refuses two messages of one role in a row. The chat routes then retry once
with adjacent `user` (or `assistant`) messages merged, joined by a blank
line; a message with tool calls is never merged.

## What the model lists report

`/v1/models` carries llama-server's `meta` and `architecture`, which clients
size a model by (`meta.n_ctx_train` is OpenClaw's context window). A loaded
llama-server's own are passed through, `meta.n_ctx` included. Before a model
is loaded, `meta.n_ctx_train` comes from the GGUF header, `meta.n_ctx` is the
per-slot context the llama-server a load starts would report (from
`LLMMAN_CONTEXT_LENGTH` (`LLMMAN_EMBEDDING_CONTEXT_LENGTH` for an embedding model) and `LLMMAN_NUM_PARALLEL`, never past `n_ctx_train`; a
request's `num_ctx` or an out-of-memory retry can still change it), and
`architecture.input_modalities` and `output_modalities` come from what the
model can do, as llama-server reports it before a load: `text`, plus `image`
or `audio` when the projector (`--mmproj`) has a vision or audio encoder; out,
`text`, plus `audio` when it generates speech, or `audio` alone for text to
speech without a chat template (Soprano, Qwen3-TTS). A loaded model's own list
is passed through. A model that does not generate text has no `architecture`.
`meta.n_ctx` is left out for a model llama-server does not
serve (media, or a GGUF that goes to ds4-server), and when `LLMMAN_LLAMA_ARGS`
or a `LLAMA_ARG_*` variable sets llama-server's context size, slots or KV
unification itself.

Each row also carries `context_length`, the window one request may fill, for
clients such as Pool that read no `meta`: `meta.n_ctx`, or for a loaded vLLM,
SGLang or ds4-server the window it reports itself (`max_model_len`, or ds4's
`context_length`). A row with neither has no `context_length`.

The daemon reads these fields once when a local backend is ready. Listing
models reuses that snapshot. If the backend does not answer, the model still
shows as loaded with the available header fields. Reloading the model takes
a fresh snapshot.

`/v1/models/{model}` is one model's row, under its reference or a short name,
and a `404` for a model the list does not hold. Peers are asked only for a
registry or Hugging Face name, and only when the model is not loaded on this
node.

`/props` is llama-server's router-mode endpoint: the router's own, or with
`?model=` that model's llama-server's (context window, slots, modalities,
chat template). A model that is not a loaded llama-server is a `404`. Unlike
llama-server's router it never loads a model (`autoload` is ignored): a GET
that started one is one any web page could send.

## OpenAI API notes

The [Python examples](../examples/python/) show how to stream a reply,
call a function and find the closest sentence with embeddings.

`/v1/responses` implements the OpenAI Responses API (the dialect
[OpenAI Codex](https://github.com/openai/codex) requires), including
streaming SSE and function-tool-call re-mapping. For a local model, and
for a [provider](providers.md) without the route, the daemon translates
to and from `/v1/chat/completions` itself; for a provider that speaks
the Anthropic Messages API it goes on from there to `/v1/messages` (see
[wire formats](providers.md#wire-formats)). Each function in a
`namespace` tool is offered to the model as a function of its own, and
a call to it comes back with its `namespace`. Fields outside the
Responses API, such as `repeat_penalty` or `top_k`, still reach a local
model. For a model served by llama-server, `/v1/responses/input_tokens`
counts the translated chat completion, so the count matches what the
request costs. The hosted `web_search` tool works once
[web search](web-search.md) is set up, and is dropped otherwise.

The `model` in a `/v1/chat/completions`, `/v1/completions` or `/v1/responses`
reply (every streamed chunk too) is the one the client asked for, not the
path llama-server loaded the weights from.

`suffix` on `/v1/completions` is refused with a 400 for a local model served
by llama-server, which would ignore it. An empty or `null` one is accepted, and
a provider or another engine is sent it as it came.

A request bound for a provider loses llama-server's own fields
(`repeat_penalty`, `top_k`, `min_p`, `chat_template_kwargs`, ...), which
a strict provider would reject the whole request over; OpenAI's reasoning
models get `max_completion_tokens` and lose the sampling overrides they
refuse. `previous_response_id` is refused when `/v1/responses` is
bridged through chat completions, as it always is for a local model:
nothing is stored to resolve it against.

A local `/v1/chat/completions` with `reasoning_effort`, or `/v1/responses`
with `reasoning.effort`, also gets the
`chat_template_kwargs` Ollama's `think` would (`none` →
`enable_thinking: false`; a level → `enable_thinking: true` plus
`reasoning_effort`), so it works on llama-server builds that do not read
`reasoning_effort` themselves. The caller's own kwargs are kept.

On a llama-server model whose template thinks but takes no
`reasoning_effort` level (Qwen3, Qwen3.5, Gemma 4), `minimal` and `low`
also get a `reasoning_budget_tokens` of an eighth or a quarter of the
token limit (at most 1024 or 2048, also the budget without a limit) and
a `reasoning_budget_message` that closes it, so thinking cannot use up
`max_tokens`. A budget from the caller or from `--reasoning-budget` in
`LLMMAN_LLAMA_ARGS`, or a `--chat-template[-file]` there, means llmman
adds neither; a message from the caller or `--reasoning-budget-message`
replaces llmman's.

A streamed `/v1/chat/completions` or `/v1/completions` to an `openai`-wire
provider (Cohere aside) or a non-llama.cpp backend goes upstream with
`stream_options.include_usage` for [`llmman usage`](commands.md); a
client that did not ask gets the usage chunk stripped back out.
llama-server's `timings` need no asking.

`/v1/audio/transcriptions` is likewise a pass-through. The model needs
audio support (an `--mmproj` projector, supplied when the model image
carries one). Bodies up to 200 MiB are accepted. A llama-server is given
a transcription `prompt` if the request has none (not for LFM2 models,
which have their own). Canary, Whisper, the Nemotron streaming ASR models and
Nemotron 3.5 Transcribe are answered by llmman's own worker instead. Canary takes
`file`, `model`, `language`, `response_format`, `temperature`, `prompt` and `stream`:
`temperature` and `prompt` are ignored, since Canary takes no text prompt; `stream` must be
`false` (or empty); `language` may be omitted or `auto`, which means the model's default
(`en` when it lists it, else its first language; Canary detects none). Its default `json` reply is
`{"text": ..., "usage": {"type": "duration", "seconds": ...}}`, the audio length.

Multilingual Whisper GGUFs in the transcribe.cpp layout, such as
`hf.co/levirve/Breeze-ASR-26-gguf:Q8_0`, use the same fields and reply formats as Canary.
Send a mono 16 kHz PCM16 WAV up to one hour and 112 MiB. The `language` field
accepts a code (`zh`), the primary subtag of a locale (`zh-TW`) or an English name
(`Chinese`). All three select the same token if the model has it. Omit the field,
leave it empty or pass `auto` to detect the language per clip.
The worker transcribes greedily without timestamps, splitting longer recordings
into clips of at most 30 seconds. It looks for quiet frames near each boundary. Clips
are decoded independently, so a word crossing a boundary can be repeated or missed.
Whisper skips a clip when its no-speech probability exceeds 0.6 and the mean log
probability of the decoded tokens is at most -1.
Whisper supports batch transcription only. Eight requests are held at once (a ninth
gets a `429`).

For both Canary and Whisper, `response_format=text` returns the transcript as plain
text. `verbose_json` returns `task`, `language`, `duration`, `text` and `segments`,
one per clip with text. Each segment has `id`, `seek` (0), `start`, `end` and `text`.
Times in seconds mark clip boundaries.
Neither model supplies word times. Under `auto`, Whisper reports the language of
the first nonempty clip, or `und` if there is none.

Nemotron Transcribe takes more (16 kHz mono PCM16 WAV, up to an hour and 112 MiB, sent whole):

| Field | |
|---|---|
| `file`, `model` | required |
| `language` | a hint: a language the model lists (`en`, `fr-CA`) adds "The speech is in French." to the prompt; anything else adds nothing (never a `400`) |
| `prompt` | replaces the default instruction of the model's chat turn ("Context terms: ...", "Transcribe without punctuation", ...); the language sentence is not added to it. Any special token of the model, the audio marker included, is a `400` |
| `response_format` | `json` (`{"text": ...}`), `text`, `verbose_json`, `srt`, `vtt` |
| `timestamp_granularities[]` | `word` and/or `segment` (default `segment`), with `verbose_json` |
| `diarization` | `true` asks for `<spk:N>` speaker tags: they stay in `text`, and segments and words carry `"speaker": "spk:N"` |

`verbose_json` has `task`, `language` (the request's, `und` when none), `duration`,
`text`, and `words` (`word`, `start`, `end`) and/or `segments` (`id`, `seek`: 0,
`start`, `end`, `text`), times in seconds to the millisecond. The model reports no token
ids, log-probabilities or language, so none are sent. Times come from the encoder file's
CTC head aligned with the model's transcript. If alignment fails, `verbose_json` carries
the text without times and the header `x-llmman-timestamps: unavailable`; `srt`/`vtt`
answer a `500`.

`POST /v1/audio/translations` has the model translate: same fields plus
`target_language` (English by default); `response_format` is `json` or `text` only. A
reply cut short by the decode guard (a repeating tail, or the token budget) carries
`x-llmman-decode-stop: repetition` or `token-budget`.

Limits: eight requests at once (a ninth gets a `429` with `Retry-After: 5`); a request
that waits more than five minutes for the model gets a `503`; a body over 112 MiB a
`413`; audio over an hour or under 20 ms a `400`. See [backends](backends.md#nemotron-transcribe).

The Nemotron streaming ASR models (`nvidia/nemotron-speech-streaming-en-0.6b`,
`nvidia/nemotron-3.5-asr-streaming-0.6b`) take Canary's fields, any `response_format`,
`timestamp_granularities[]` and `chunk_ms`. The file is 16 kHz mono PCM16 WAV of up to an hour and 112 MiB, sent
whole (read in chunks, caches carried across them):

| Field | |
|---|---|
| `file`, `model` | required |
| `language` | the multilingual model's language prompt: a locale from its dictionary (`es-ES`, `ja-JP`), a bare code (`es`, `ja`; a code with several locales takes the lowest slot) or `auto` (also when absent). Under `auto` the model detects the language and writes a `<xx-XX>` tag after the transcript's closing punctuation; the tag is removed from `text` and reported as `language`. An unknown value is a `400` listing the 121 keys. The English model takes nothing, `auto`, `en`, `en-US` or `en-GB`; any other language is a `400` |
| `chunk_ms` | streaming chunk, the lookahead settings of the model cards: `80`, `160`, `560`, `1120` (also `320` for the multilingual model); `1120`, the most accurate, when absent. Anything else is a `400` |

`response_format` and `timestamp_granularities[]` are as for Nemotron Transcribe above.
`prompt`, `diarization`, `target_language` and `/v1/audio/translations` are `400`s (the
model has none). Word times are emission times at the 80 ms of one encoder frame (a
transducer emits a token when the frame that completes it arrives), so a word at the very
end of the audio can have a zero length; they are not a forced alignment. The language is
in `verbose_json`'s `language` and the `x-llmman-language` header: `und` when `auto`
found none (a transcript the model ended without a closing mark carries no tag).
Silence, a tone or inaudible audio give `{"text": ""}`; audio of under 20 ms is a `400`.
Eight requests at once (a ninth gets a `429`); a request waits five minutes for the
model at most (`503`). See [backends](backends.md#nemotron-streaming-asr).

`/v1/audio/speech` and `/tts` are pass-throughs to the text-to-speech models
llama-server serves: LFM3-Omni, LFM3-Audio, Soprano, Qwen3-TTS, Chatterbox,
ZONOS3 (llama.cpp `b12425` or later), Drama 3 and the rest of
[ggml-org's TTS collection](https://huggingface.co/collections/ggml-org/tts-models).
`/tts` is llama-server's own route and takes more: `voice`, `lang`,
`n_predict`, `stream`, raw PCM (`response_format`: `pcm16`) and a reference
clip to clone a voice from, as `speaker_ref_b64` in JSON or a `speaker_ref`
upload in a `multipart/form-data` request (routed by its `model` field, up to
200 MiB). Neither goes to a provider.

`/infill` is llama-server's fill-in-the-middle route, which editor plugins
send the text before and after the cursor to. The body goes to llama-server as
it came, but for the model name, which comes from its `model` field, and the
reply comes back as llama-server gave it, streamed or not. A model whose
template has no fill-in-the-middle tokens gets llama-server's own error. A
model another engine or a provider serves is a `501`: `/infill` needs a GGUF
model served by llama-server.

```
curl http://127.0.0.1:17434/infill -H 'Content-Type: application/json' -d '{
  "model": "ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF",
  "input_prefix": "def add(a, b):\n    return ",
  "input_suffix": "\n",
  "n_predict": 32
}'
```

For [llama.vim](https://github.com/ggml-org/llama.vim), set `endpoint_fim` to
`http://127.0.0.1:17434/infill` and `model_fim` to the model. Without
`model_fim` the plugin sends no model, and the request fails.

`/v1/realtime?model=<model>` is llama-server's realtime WebSocket, relayed to
the model's llama-server once loaded: live transcription (`&intent=transcription`)
and a spoken conversation with LFM3-Omni or LFM3-Audio. Events pass through
unread, but for the `model` of a `session.*` event, which is the one the request
named. Only a model served here or by a peer has the route. A page on an origin
`LLMMAN_ORIGINS` does not allow is refused, here and on `/tts` and transcription.

A Canary speech model answers `/v1/realtime` itself with a transcription
session: `session.created` first, then `session.update` (`audio.input.format.rate`,
`audio.input.format.type`, `audio/pcm` when present, and
`audio.input.transcription.language`, `en` when empty), `input_audio_buffer.append`,
`input_audio_buffer.commit` and `input_audio_buffer.clear` from the client,
answered by `session.updated`, `input_audio_buffer.committed`,
`conversation.item.input_audio_transcription.completed`,
`input_audio_buffer.cleared` and `error`. Audio is base64 PCM16 at 16000 Hz,
the only rate accepted; a session buffers at most 30 s before a commit, and a
worker holds at most four sessions open, a fifth gets an error event and is
closed. A session with no client event for 60 s is closed the same way, and
pings do not count; a session whose commit is still running is not closed as
idle until the commit finishes, and the 60 s start over from its reply. A
session whose client stops reading is dropped once a server event waits 10 s to
be written.

A Nemotron Transcribe model answers it with the same events and more:
`conversation.item.input_audio_transcription.delta` events carry the words of the
utterance in progress that two successive decodes agree on (never taken back; the
`completed` text is authoritative). `session.audio.input.turn_detection` of
`{"type": "server_vad", "silence_duration_ms": 700}` (200 to 5000; energy based) commits
an utterance after that much silence, or at the quietest point near 30 s of speech;
without it the client commits. A session buffers up to 300 s, gets deltas for the first
30 s of an utterance and accepts any language string (a hint). Four sessions per worker,
60 s idle.

A Nemotron streaming ASR model answers as a streaming session: audio goes straight into
the cache-aware encoder as it arrives, and each chunk that adds text sends a
`conversation.item.input_audio_transcription.delta` at once (text the model has decided
on, never taken back; an item's deltas add up to its `completed` text). Extension fields
on it: `audio_end_ms` (the audio the chunk ended at) and `compute_ms` (encoder and
decoder time).

- `input_audio_buffer.commit` finishes the item: the stream is flushed (a transducer's
  last words come a few frames late) and `...transcription.completed` carries the whole
  transcript, `audio_ms` and, as an extension, `language` (the multilingual model's own
  detection under `auto`). The next audio starts a new item on a fresh stream.
- `turn_detection` of `{"type": "server_vad", "silence_duration_ms": 700}` (200 to 5000)
  commits an item after that much silence following speech; without it the client commits.
- `session.update` takes `audio.input.transcription.language` (as above) and, as an
  extension, `chunk_ms` (as above; default 1120 ms for the English model, 320 ms for the
  multilingual one). Both apply to the next item; a value the model does not take is an
  `error` event.
- A session holds at most 60 s of audio the worker has not taken yet and 3600 s per
  item; four sessions per worker, 60 s idle.
- A worker failure mid-batch sends the transcripts that had completed, then an `error`,
  and closes the session.

Realtime sessions take their turn between the 4 s blocks of a long file being
transcribed, so a file does not starve them.

`/v1/rerank` sorts `documents` by how well each one answers a `query`, with a
reranker: a GGUF whose `<arch>.pooling_type` is `4`, such as
`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`. The header decides, never the name
of the model. `llama-server` is started with `--reranking` for it, in place of
`--embeddings`, and the request goes to
[its own route](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#post-reranking-rerank-documents-according-to-a-given-query):

```sh
curl http://127.0.0.1:17434/v1/rerank -H 'Content-Type: application/json' -d '{
  "model": "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF",
  "query": "What is the capital of France?",
  "documents": ["Berlin is in Germany.", "Paris is the capital of France."],
  "top_n": 2
}'
```

The reply has a `relevance_score` for the `index` of each document, the best
first, and at most `top_n` of them. A local model on `llama-server` that is not
a reranker gets a `400` that says so. A reranker is loaded as an embedding model
is, so `LLMMAN_EMBEDDING_CONTEXT_LENGTH` sets its context.

`/v1/systemone` answers typed questions about a `state` with a decision model
(a GGUF with a `<arch>.decision.type`, such as Clef, or a safetensors model whose
architecture ends in `ForDecision`), with a probability for
each answer; `llmman run MODEL --ask ...` is its client. A safetensors model gets
vLLM's own route of that name. For a GGUF it is
`llama-server`'s [own route](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#post-v1systemone-typesafe-compatible-system-one-api),
plus what Ollama's takes: `images` as bare base64 and `keep_alive`. The reply
names the model as the request did, and `questions` and `answers` keep the
order written.

Such a model generates no text and makes no embeddings, so chat, completion,
responses, messages and embedding requests get a `400`, as in Ollama, without
loading it. `/api/show` reports it as `decision`.

A GGUF one reads its whole prompt in one batch: `LLMMAN_CONTEXT_LENGTH` up to the
trained context, `8192` tokens when unset. A longer text is a `400`. Bodies up
to 32 MiB are accepted.

## Anthropic API notes

`/v1/messages` implements the Anthropic Messages API (the dialect
[Claude Code](https://github.com/anthropics/claude-code) requires). For
a local model or a provider on the `openai` wire the daemon translates
it to a chat completion and the reply back: system-role turns fold into
one leading system message, `tool_use`/`tool_result` become
`tool_calls`/`role: "tool"`, a `document` with a `text` source becomes
text under its title and context (any other document, such as a PDF, is a 400, or a
note to the model inside a `tool_result`), tools and `tool_choice`
become functions (names over 64 characters shortened and restored),
`thinking` and
`output_config.effort` (Claude Code's `/effort`) become
`reasoning_effort` and llama-server's `chat_template_kwargs`,
`output_format` becomes `response_format`. Text,
reasoning (as `thinking`) and tool input stream back as they arrive,
with the real `stop_reason` and usage. Anthropic's server tools, cache
breakpoints and `anthropic-beta` headers have no chat-completion form
and are dropped; a `tool_choice` naming a server tool is a 400. With
[web search](web-search.md) set up, `web_search_*` works. A provider on
the `anthropic` wire gets the request relayed as sent (see
[wire formats](providers.md#wire-formats)).

`/v1/messages/count_tokens` takes the same body, without `max_tokens`, and
answers `{"input_tokens": 123}`. A model served by llama-server counts the
translated chat completion without generating anything; another engine, or a
llama-server too old to have that route, generates one token to report the
count. A provider on the `anthropic` wire gets the request relayed to its own
route, and any other provider is a `501`: a generation there could cost money.
A hybrid pair is counted on its local half unless the request is pinned to the
hosted one.

Gemini's `countTokens` answers `{"totalTokens": 123}`. A llama-server with that
route counts it the same way; any other backend, a provider included, generates
one token to report the count. A hybrid pair is routed as for a generation.

## llmman's own API

`/llmman/...` is llmman's own API, not a compatibility surface: no
upstream API has a notion of a [models.dev](https://models.dev) provider
(see [providers.md](providers.md)). `/llmman/providers` lists the ones
this daemon can route to, each with its API-key variable, whether the
daemon has that key, and how many models it serves;
`/llmman/models` lists every stored model and every provider with its models in one answer (each with `chat`, `vision`, `tools`, `released` (models.dev's release date), window and thinking levels where known; nothing is loaded), which `llmman launch` offers an agent; with no provider catalog to be had (no cache, no configured provider, no network) it answers with the stored models and no provider. `POST /llmman/sessions` takes `{"keys": {"<provider>": "<key>"}}` and returns `{"token": ...}`: a request carrying that token as its key is served with the key registered for the provider it routes to, and with no other (`DELETE /llmman/sessions` with the token as the bearer closes it). Keys stay in memory. At most 64 sessions are open; one used within the last hour is never evicted, and a new one past that is refused with 503.

`/llmman/providers/{id}` adds those models and what each costs in US
dollars per million tokens (absent, not zero, where models.dev publishes
no price), including `cache_read`/`cache_write`/`reasoning` where it publishes those.
`?model=<id>` filters nothing; a catalog that lacks it is re-fetched first
(at most every five minutes). `llmman providers`, `list --provider`, `run --provider` and
`launch --provider` are all clients of it, so the catalog is fetched and
cached in one process: the one that forwards the request upstream.

Each provider also reports what credential the daemon would spend, and
never the secret:

```json
{ "id": "openai-chatgpt", "name": "OpenAI (ChatGPT subscription)",
  "base_url": "https://chatgpt.com/backend-api/codex", "wire": "openai",
  "key_set": true, "key_usable": true, "key_optional": false,
  "credential": { "kind": "oauth", "state": "ready", "expires_at_ms": 1790000000000 },
  "auth": "default", "models": 21 }
```

`credential.kind` is `env` or `config` (a key in the daemon's environment
or `llmman.conf`), `api_key`, `oauth`, `token`, `command`, `file` or
`cli_login` (a stored [login](providers.md#logging-in)), or, for a
[cloud credential chain](providers.md#cloud-credentials), `aws_sigv4`,
`adc` (Google Application Default Credentials), `entra`,
`client_credentials`, `jwt_bearer` or `ibm_iam`. For a chain `ready` means
only that the machine says the chain is there (an environment variable, a
profile, a credentials file, a stored selection): nothing is asked of AWS,
Google or Azure to report it, so a chain that will fail when asked is still
`ready` until a request finds out. `expires_at_ms` is then the expiry of the
token in hand, when there is one. `credential.state`
is `ready`; `refresh` (an OAuth access token that has lapsed and is renewed
by the next request); or `expired` (it cannot be renewed: log in again —
`key_set` and `key_usable` are then `false`). `expires_at_ms` is present for
a credential that expires. `credential.stored` is `true` when the login store
holds it, so `DELETE /llmman/providers/{id}/login` removes it. `credential`
is absent when the daemon has none.
`key_set` means "has a credential of any kind" and equals what it always did
for a provider keyed only by variable or file. `auth` is how a credential is
attached: `default` (the wire's own), `bearer`, `x-api-key`, `header` or
`query`. Older clients ignore both fields.

A provider [defined in `llmman.conf`](providers.md#your-own-endpoints)
appears alongside the catalog ones with `key_optional: true`, no
`key_env` unless the file names one, and — on `/llmman/providers/{id}`
— for the `openai` wire, whatever models its own `GET /models` reports,
unpriced, with the window, output limit and image input where it states them.
[`docker`](providers.md#docker-ai-models) is listed the same way once signed
in, with `key_optional: false`.

`PUT /llmman/providers/{id}/key` with `{"api_key": "..."}` stores a
provider's key the way `llmman config set providers.<id>.api_key` does
(the per-user `llmman.conf`, `chmod 600`), and the daemon spends it from
the next request on, without a restart. `DELETE` removes that file's key;
one in `/etc/llmman/llmman.conf` or the provider's variable still
applies. Both re-read every `llmman.conf`'s provider keys before they
answer (a `DELETE` with nothing to remove too), so a `200` means the
keys in force are what the files now say; only these routes reload,
and a key set with `llmman config set` or a hand edit waits for a
restart. If the files cannot be read (a hand edit that broke one), the
keys in force are kept and the answer is a `500` that points to the
daemon's log, which has the detail. Both answer `{id, key_usable,
key_env, env_override}` and never the key; `env_override: true` means
the variable is set in the daemon's environment and wins over the
stored key. An id neither in the catalog
nor configured is a 404, a blank or multi-line key a 400. They are
refused (403) where the daemon would not spend its own provider key for
the caller: a daemon reachable beyond loopback without `LLMMAN_API_KEYS`,
or a page on another site (see [authentication](#authentication)).

`/llmman/node` reports this node's memory, its loaded/stored models and
how busy the loaded ones are; it is what aggregation peers ask each
other. See [aggregation.md](aggregation.md).

`/llmman/search?q=<query>` is `llmman search` over HTTP: the same Docker
Hub and Hugging Face rows in the same order, as `{"models": [{name,
pulls, likes, updated}]}`, each `name` ready for `/api/pull`. `limit`
caps the rows per registry as `--limit` does (default 25, at most 64).
By default it leaves out the FIT lookups `llmman search` runs, which
cost a registry request per row; the web UI shows fit on a model's card.
Passing `fit=1` (or `fit=true`) opts into the same lookups against this
node's model memory (GPU VRAM when present, else system RAM — probed once
and cached on first use when no aggregation peers are configured) and adds
`size` (bytes of the default download, or `null`) and `fit` (percent of
model memory, rounded up, or `null`) to each row, matching
`llmman search --json`.
`/llmman/search/popular` has the same shape and options (`limit`, `fit`)
and needs no query: Docker Hub's most pulled models, then Hugging Face's
most downloaded GGUF text-generation repos.
`/llmman/search/model?name=<a row's name>` expands one row: every tag
`pull` can take for it with its size (`variants`, the one a tagless
`pull` takes marked `default`, an MLX build off Apple silicon marked
`unsupported`; with `fit=1`, each one of known size also has `fit`, as on
a search row), plus the repo's pulls, likes, license, tags and README
(Hugging Face's `README.md`, Docker Hub's overview; the first 64 KiB).
For a GGUF repo on Hugging Face the variants are its quantizations, each
one that resolves to its own file the way `pull` picks one. `/llmman/search/avatar?name=` redirects to the repo owner's
picture on Hugging Face or Gravatar, or is a `404` when it has none.
These ask the registries live; a registry that cannot be reached is a
`502`.

`/llmman/connect` says where another device on the network can reach
this daemon, for pairing a phone (below):

```json
{"name": "studio", "urls": ["http://192.168.1.20:17434"], "reachable": true, "key_required": true, "pairing": true}
```

`name` is the machine's hostname, without a `.local` suffix. `reachable`
is false on a loopback bind (the default), and `urls` is then empty.
On a specific address or hostname, `urls` holds just that; on a wildcard
bind (`0.0.0.0`, `::`) it is the IPv4 address of the interface the
default route leaves by, or empty if there is none. No IPv6 address is
listed for a wildcard bind, and with a VPN that owns the default route
(Tailscale, a corporate client) the address is the tunnel's, which a
phone on the LAN may not reach, so a client should let it be edited.
The scheme is `https` when the daemon terminates TLS; a phone must then
trust its certificate. `key_required` says whether a caller must present
an API key, and `pairing` that the daemon pairs devices. The route never
returns a key.

## Signing in to a provider

`llmman login --provider` over HTTP, for a client with no terminal (the phone
app, the web UI). The routes drive the command line's login
code, so every method [providers.md](providers.md#logging-in) lists is
available and `credentials.json` holds the same entry. They have the same
API-key guard as `PUT /llmman/providers/{id}/key` and are refused (403) where
it is: a daemon reachable beyond loopback without `LLMMAN_API_KEYS`, or a page
on another site. Secrets are accepted only in a POST body, never in a query
string, and no reply or log line carries one.

`GET /llmman/providers/{id}/login` answers `{ "id", "loopback", "methods" }`:
the provider's methods, its default first, then the advanced ones every
provider takes, each `{ "name", "summary", "kind", "default", "advanced",
"inputs", "unavailable"? }`.

`kind` is how the sign-in goes: `secret` (paste a key or token, plus named
parameters for some: Entra, client credentials, Databricks), `device` (code
and link shown, the daemon polls), `browser` (sign in at a URL; the browser
returns to a loopback listener of the daemon) or `local` (reads files,
commands or services of the computer running llmman: `import-*`, `aws-*`,
`adc`, `service-account`, `managed-identity`, `federated`, `cli`,
`jwt-bearer`, `command`, `token-file`). An `inputs` entry is a `token`, a
`file` path, a `command` or a named `param` (`name` is its key in `params`),
with a `label` and whether it is `required`. `loopback` is whether the request
came from the computer running llmman: a loopback connection with no
`Forwarded`, `X-Forwarded-For` or `X-Real-IP` header (a same-computer proxy
would otherwise make every client look local). A method this client cannot use
has an `unavailable` message.

`POST /llmman/providers/{id}/login` with `{"method": "...", "token": "...",
"command": "...", "file": "...", "params": {"tenant_id": "..."}}` starts a
login (`method` defaults to the provider's first). `secret` and `local`
methods finish in the request with `{ "state": "done", "id", "method",
"credential": { "kind", "state" }, "key_usable", "key_env", "env_override" }`.

A slow one (`device`, `browser`) runs on a daemon worker thread and answers at
once with `{ "state": "pending", "id", "method", "flow", "step" }`: a `device`
step is `{ "kind": "device", "user_code": "ABCD-1234", "url", "expires_in":
900 }`, a `browser` step `{ "kind": "browser", "url" }`.

`GET /llmman/logins/{flow}` answers `{ "flow", "id", "state", "step"?,
"error"? }` with `state` `pending`, `done`, `failed` or `cancelled`; a device
step's `expires_in` is the time left on the code. `DELETE /llmman/logins/{flow}`
cancels it (browser listener closed, polling stopped; an ended flow is
reported as it ended). A finished flow is kept for 15 minutes, then `GET` is a
404. There is **one flow per provider**: any login for a provider (or signing
out) cancels its flow in progress, so an abandoned device code cannot finish
over a key pasted since; at most 8 flows wait at once (429).

`DELETE /llmman/providers/{id}/login` is `llmman logout --provider`: it
cancels the provider's flow, removes the stored login and answers `{id,
removed, credential?, key_usable, key_env, env_override, config_key}`.
`config_key: true` means `llmman.conf` still has a key (set with `PUT
.../key`; `DELETE .../key` removes it), `env_override` that the environment
variable still applies.

Failures are `{"error": ...}`: 400 for a bad request (a token of the wrong
shape, a missing input, a method the provider does not take, or one that wants
a prompt a request cannot answer; the daemon's standard input is never read),
404 for an unknown provider or flow, 409 for a `browser` method from a client
not on the computer running llmman (the message says to finish there or use a
device-code or paste method), 502 when the provider's server refuses or fails,
504 when it does not answer within 40 seconds. A flow that fails later reports
it in `error`.

`local` methods are served only to a client on the computer (409 otherwise)
and only to the daemon's own API key, not a paired device (403). `command` runs
a program as the daemon's user, so a daemon without `LLMMAN_API_KEYS` also
refuses it (403).

## Pairing devices

A phone (or any client) can get a token of its own instead of the
daemon's API key, so the key never leaves the computer and each device
can be revoked on its own. `llmman pair` does the operator's half: it
shows a QR code with the time the code has left, mints and shows a new one when
it expires, and waits for a phone to use one or for Ctrl+C, which voids the code.

1. The operator mints a code: `POST /llmman/pair/codes` answers
   `201 {"code", "expires_at", "expires_in", "url", "name", "uri"}`. `code` is 8
   characters of Crockford base32, single use, valid for 5 minutes and
   held in memory only, so a restart voids it; at most 5 are
   outstanding. `expires_in` is the seconds it has left, for a client whose clock
   differs from the daemon's. `uri` is
   `llmman://pair?url=<base URL>&code=<code>&name=<hostname>`, each value
   percent-encoded, built from `/llmman/connect`'s first URL (`null` when
   it has none).
2. The device redeems it with no credential:
   `POST /llmman/pair {"code", "device_name"}` answers
   `201 {"token", "device_id"}`, `400` for a wrong code, `410` for an
   expired one. The code is matched ignoring case, dashes and spaces,
   and reads I and L as 1 and O as 0. `device_name` is trimmed, stripped
   of control characters and cut to 64 characters.
3. The device sends its token (`llmd_…`) as it would an API key. A token
   opens every route an API key does except the operator's own: minting
   codes, voiding them, `GET /llmman/devices` and `DELETE /llmman/devices/{id}`, which
   answer `403` to a device. The shell still needs its own token.

`GET /llmman/devices` lists `{"devices": [{"id", "name", "created_at",
"last_seen"}]}`; `DELETE /llmman/devices/{id}` revokes one (`204`, or
`404`). `DELETE /llmman/pair/codes/{code}` voids an outstanding code (`204`,
or `404`). `llmman pair --list` and `llmman pair --revoke <id>` do the same.

Only each token's SHA-256 is kept, owner-only, in
`devices-<host>-<port>.json` in llmman's data directory: one file per
`LLMMAN_HOST`, so a daemon on another address has its own devices, and
moving the daemon to another address means pairing again. A revoke takes effect on the device's next
request; a stream it already has open is not cut. Device tokens do not
change what needs a key: a network-reachable daemon still needs an API
key, and an open loopback daemon stays open.

Codes can be guessed by anyone who can reach the daemon, so after 10
wrong codes in 5 minutes every outstanding code is voided and
`/llmman/pair` and code minting answer `429` for 5 minutes. Anyone on
the network can trigger that; the cost is that the operator mints a new
code afterwards, which beats letting a code be guessed.

## Authentication

With `LLMMAN_API_KEYS` (or `[auth] api_keys` in `llmman.conf`; see
[configuration.md](configuration.md#authentication)) set, every request
must present one of the keys, in any spelling the compatible surfaces
already use:

```http
Authorization: Bearer <key>      # OpenAI clients
x-api-key: <key>                 # Anthropic clients
x-goog-api-key: <key>            # Gemini clients
```

A paired device's token ([pairing devices](#pairing-devices)) is
presented the same way. Anything else is a `401` with `WWW-Authenticate:
Bearer realm="llmman"` and an error body in the route's
[own shape](#errors).
`GET`/`HEAD` of `/health` and `/v1/health` are exempt, for load balancers and
uptime tools. `POST /llmman/pair` is exempt, since a phone redeeming a code has no
credential yet, and so are `GET`/`HEAD` of `/`, `/ui/*` and the web UI's
own routes (an unrouted path, outside the API prefixes, from a client
that accepts HTML), so the page can load and ask its user for the key;
it then sends the key on every call, and, since a browser cannot set a
header on a WebSocket, opens `/llmman/shell` with the subprotocol
`llmman.bearer.<base64url(key)>`.
The shell also needs its own token, keys or not
([webui.md](webui.md#the-shells-guard-rails)), as the subprotocol
`llmman.shell.<token>`, which the daemon echoes back.

The `llmman` CLI sends `LLMMAN_API_KEY`, defaulting to the first
configured server key; `llmman launch` hands the same key to the
integration it starts.

A key that opens the daemon is not a provider key: the header it
arrived in is removed before routing, so it is never relayed upstream.
An authenticated caller *is* the operator, though, so the daemon spends
its own provider keys for it whatever `LLMMAN_HOST` it is bound to —
where an open daemon spends them only on a loopback bind. A caller that
wants to use its own provider key sends it in the other header
(`llmman run --provider` does this on its own).

Without keys the daemon is open, and only allowed to be so on loopback:
bound anywhere else it refuses to start unless `LLMMAN_AUTH=off`.

TLS is terminated by the daemon itself with `LLMMAN_TLS_CERT` and
`LLMMAN_TLS_KEY`, together with an `https://` `LLMMAN_HOST` so clients
in the same environment connect the same way (the daemon refuses one
without the other). `LLMMAN_TLS_CA` trusts a private CA — for every
connection the process makes, providers included.

## Metrics

`/metrics` is a Prometheus scrape target. It is served on a loopback
address, or with API keys configured, and then requires one like every
other route; `LLMMAN_METRICS=1` or `0` forces it on or off. The metric
families and how to read them are in [metrics.md](metrics.md).

## CORS

Browser clients on `localhost`, `127.0.0.1`, `0.0.0.0` and `[::1]` (any
scheme, any port) are always allowed. `LLMMAN_ORIGINS` adds more; see
[configuration.md](configuration.md#environment-variables).
