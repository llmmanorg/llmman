# Benchmarking with `llmman-bench`

`llmman-bench` measures a running server. It is a separate binary:
`cargo build --release --bin llmman-bench` puts it in `target/release`, which
the examples take to be on your `PATH`. It has two workloads:

| `--workload` | What it sends |
|--------------|---------------|
| `prompt` (default) | One request at a time, each prompt new to the prefix cache: raw prefill and decode speed. |
| `agent` | Several multi-turn sessions at once, each turn sending the whole history so far: what coding agents do. |

```sh
llmman serve --detach
llmman-bench -m qwen3.8 --workload agent                      # 1, 4, 8 and 32 sessions
llmman-bench -m qwen3.8 --workload agent --concurrency 1,4 --format json
llmman-bench -m qwen3.8 --workload agent --url http://127.0.0.1:8000   # any other server
```

`--url` takes any OpenAI-compatible server (vLLM, llama-server, Ollama), with
or without `/v1`. It must stream, report usage (`stream_options.include_usage`)
and end with `[DONE]`. `--model` is then sent as typed and nothing is pulled or
unloaded. `--api-key-env NAME` sends the key in that environment variable;
llmman's own key is never sent there.

## The agent workload

Every session starts with the same system prompt and tool definitions, then
gets a task of its own and one tool result per turn. The text is generated
from `--seed`, so every engine and every machine gets the same bytes. The
turns of a session run one after the other, without a pause for the tool; the
sessions of a level run side by side, and the levels one after the other.

| Flag | Default | |
|------|---------|---|
| `--concurrency` | `1,4,8,32` | Sessions at once, one level each |
| `--turns` | `8` | Requests per session |
| `--system-tokens` | `4000` | Shared system prompt and tools, roughly |
| `--tool-tokens` | `800` | Average tool result, roughly |
| `--max-tokens` | `200` | Output of every request |
| `--assistant` | `recorded` | Whose assistant turns the history carries |
| `--sessions` | | Replay a file instead |

The history carries the **recorded** assistant turns, not what the model just
said, so every engine gets the same prompts whatever it generates. The cost is
that the tokens a server generated are not in the next prompt and it cannot
reuse them. `--assistant generated` puts the model's answers in instead: closer
to real use, but two engines then get different prompts.

Requests ask for `ignore_eos`, so each one generates exactly `--max-tokens`; a
server that rejects unknown fields needs `--stop-at-eos`. Tools are sent with
`tool_choice: none`: they are in the prompt, but the server holds no tokens
back to parse a call, which would look like a slow first token. vLLM and
llama-server follow both. Ollama reads neither, so compare `OUTPUT tok` before
you compare speeds with it.

Some models call a tool all the same, and llama-server fails such a reply. Use
`--tool-calls` for them: the model may call tools and end a turn early, so
compare `OUTPUT tok` here too.

### Your own sessions

`--sessions FILE` reads one JSON object per session, each the body of an OpenAI
`/v1/chat/completions` request. The last request an agent sent in a session
holds all of it, and every earlier turn is a prefix of that:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "tool_calls": [...]}, {"role": "tool", "content": "...", "tool_call_id": "..."}], "tools": [...]}
```

Only `messages` and `tools` are used. A level runs every session in the file,
and repeats them if it needs more. llmman's own prompt log (`llmman log`)
cannot be replayed: it keeps what you typed, not the history. Anthropic and
Responses requests are not read.

## Reading the result

| Column | |
|--------|---|
| `TTFT p50`, `p95` | Time from sending a request to its first token, reasoning included. Waiting for a free slot counts. |
| `DECODE tok/s` | Median over requests of each one's speed after its first token |
| `OUTPUT tok/s` | All output tokens over the level's wall time |
| `WALL` | From the first request to the last token |
| `REQUESTS`, `ERRORS` | Completed of planned. A failed request ends its session. |
| `LONGEST` | The longest prompt. A slot's context must hold it plus `--max-tokens`. |
| `CACHED tok` | Prompt tokens the server took from its prefix cache. `unknown` when it does not say; `>=` when only some replies did. |

`--format markdown` prints the same table as Markdown, for pasting into an
issue or chat. `--format csv` and `--format json` have the same numbers, and JSON the time to
the end of a reply (`reply_p50_ms`, `reply_p95_ms`) and an `environment` object: when the run
started (`started_at`), the versions of `llmman-bench` (`bench_version`) and of the llmman
server (`server_version`, left out with `--url` or when the server does not answer), and the
benchmarking machine's system (`os`) and architecture (`arch`). Nothing in it names the
computer, its user or the server's address. The exit status is 1
when a request failed: the level then had less load than it says.

With several models, the first one that fails ends the run. The results of the
models before it are still written, and the exit status is 1.

vLLM reports cached tokens only with `--enable-prompt-tokens-details`.

## Comparing engines

Keep these the same, or the numbers compare settings rather than engines:

- **Weights**: the same file for llama.cpp-based servers. Between GGUF and
  safetensors, the closest quantization there is; say which.
- **Context** per session, at least `LONGEST` + `--max-tokens`.
- **Parallel slots**, at least the highest `--concurrency`. With fewer,
  requests queue and sessions evict each other's cache. `llmman-bench` warns
  about this when llmman runs the model on llama-server.
- **Engine version**: `llmman serve` runs the llama-server it installed, not
  the one on your `PATH`.
- **Speculative decoding** off everywhere, or on everywhere.
- **The machine**: one server at a time, nothing else running.

Each run warms the server up with one short request (`--warmup`). Every level
has prompts of its own, but a second run with the same `--seed` finds them
cached: restart the server, or give every engine the same new seed.
`llmman-bench` warns when a level started warm, but can only tell if the server
reports cached tokens. It unloads the model from llmman when it is done, so
llmman needs neither, unless it warned that the unload failed.

Eight sessions of 32768 tokens each. Run each server in a terminal of its own,
wait until it is ready, and stop it before you start the next:

```sh
# llmman, on llama.cpp. LLMMAN_CONTEXT_LENGTH is per slot.
LLMMAN_CONTEXT_LENGTH=32768 LLMMAN_NUM_PARALLEL=8 llmman serve
llmman-bench -m qwen3.8 --workload agent --concurrency 1,4,8

# llama-server, with the same flags (see them in `ps` while llmman serves the
# model). --ctx-size is for all slots together; leave out --mmproj without one.
files=$(llmman resolve qwen3.8)
llama-server --model "$(jq -r .path <<<"$files")" --mmproj "$(jq -r .mmproj <<<"$files")" \
  --port 8080 --ctx-size 262144 --parallel 8 --context-shift
llmman-bench -m qwen3.8 --workload agent --concurrency 1,4,8 --url http://127.0.0.1:8080

# vLLM
vllm serve Qwen/Qwen3.8-27B --port 8000 --max-model-len 32768 --max-num-seqs 8 \
  --enable-prefix-caching --enable-prompt-tokens-details
llmman-bench -m Qwen/Qwen3.8-27B --workload agent --concurrency 1,4,8 --url http://127.0.0.1:8000

# Ollama
OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=8 ollama serve
llmman-bench -m qwen3.8 --workload agent --concurrency 1,4,8 --url http://127.0.0.1:11434
```
