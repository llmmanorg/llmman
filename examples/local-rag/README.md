# Local RAG

A minimal Retrieval-Augmented Generation (RAG) example using local LLMMan models through its OpenAI-compatible API.

The script recursively reads Markdown and text files, splits them into chunks, embeds them locally, retrieves relevant chunks, and asks a local chat model to answer using that context.

## Requirements

- Python 3.9+
- LLMMan running at `http://127.0.0.1:17434/v1`
- A downloaded embedding model, such as `embeddinggemma`
- A downloaded chat model, such as `qwen3.5:0.8b`

Both models must be available locally before running.

## Setup

Start LLMMan and download the models before running the example.

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Place your `.md` and `.txt` files in a directory, for example `./notes`.

Run:

```bash
python ask.py --docs ./notes "What did we decide about backups?"
```

The script prints the answer and the filenames of the retrieved documents.

You can adjust the retrieval threshold:

```bash
python ask.py --docs ./notes --min-score 0.55 "What did we decide about backups?"
```

The default threshold is a heuristic and may need adjustment for different documents or embedding models.

### Run with the included sample documents

From the `examples/local-rag/` directory:

```bash
python ask.py --docs ./sample-notes "What did we decide about backups?"
python ask.py --docs ./sample-notes "What database software did we choose?"

## Models

The default models are:

- Embedding: `docker.io/ai/embeddinggemma:latest`
- Chat: `docker.io/ai/qwen3.5:0.8b`

You can override them using:

- `LLMMAN_EMBED_MODEL`
- `LLMMAN_MODEL`

Both models use the OpenAI-compatible endpoint at `http://127.0.0.1:17434/v1`.

The embedding and chat models are used during the same run, so both may need to remain loaded in memory. Choose model sizes that fit your available RAM.

## Implementation Notes

- `OpenAIEmbeddings` uses `check_embedding_ctx_length=False` to send text directly to the OpenAI-compatible embeddings endpoint instead of attempting client-side tokenization.
- Chunks must fit the embedding model's context limit. An oversized chunk can be rejected with HTTP 400 by the embeddings route. See [LLMMan API documentation](../../docs/api.md).
- Retrieval uses an in-memory NumPy cosine-similarity search. No external vector database is required.
- Only `.md` and `.txt` files are processed.

## Test Results

Tested with local `embeddinggemma` and `qwen3.5:0.8b` models using two short local documents.

**Question:** What did we decide about backups?

**Answer:** We decided to back up our database every night at 2 AM and retained backups for 30 days.

**Source:** `decisions.md`

**Question:** What database software did we choose?

**Answer:** I don't know.

The second question was not answerable from the supplied documents.

The example was also tested with the network disconnected after the models had been downloaded.
