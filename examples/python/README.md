# Python examples

These scripts use the OpenAI Python client to talk to a local llmman.
Start `llmman serve` in one terminal if it isn't already running.

In a second terminal, from this directory, create a virtual environment
and pull the two models:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
llmman pull qwen3.5:0.8b
llmman pull embeddinggemma
```

Run each script on its own:

```sh
python chat.py        # Ask one question.
python stream.py      # Print the answer as it arrives.
python tools.py       # Look up stock in Python and send the count back.
python embeddings.py  # Find the closest sentence by cosine similarity.
```

To change the defaults, set these variables in the shell running Python:

| Variable | Default | Used by |
| --- | --- | --- |
| `LLMMAN_BASE_URL` | `http://127.0.0.1:17434/v1` | All four scripts. Keep the `/v1`. |
| `LLMMAN_API_KEY` | `unused` | All four scripts. Set it to one of the daemon's [configured keys](../../docs/api.md#authentication) if required. |
| `LLMMAN_MODEL` | `qwen3.5:0.8b` | Chat, streaming and tool calls. |
| `LLMMAN_EMBEDDING_MODEL` | `embeddinggemma` | Embeddings only. |
