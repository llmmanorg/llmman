# Web search

`llmman serve` can search the web for its clients, through a search service
you choose. It is off until you name one: a key that happens to be in the
environment selects nothing, and no query goes to a service you did not
name.

```sh
llmman login --search tavily                        # paste the key, or --method command | token-file
llmman config set search.provider tavily
# or your own server, which needs no key
llmman config set search.searxng.url http://localhost:8080
llmman config set search.provider searxng
```

Restart `llmman serve` after changing `llmman.conf`. `llmman providers
--search` lists the services and whether each is set up.

## Services

| Id | Service | Key variable | Fetches pages |
|----|---------|--------------|---------------|
| `brave` | Brave Search | `BRAVE_API_KEY` | |
| `custom` | Any server with Ollama's `web_search` request and reply | | yes |
| `exa` | Exa | `EXA_API_KEY` | yes |
| `ollama` | Ollama's web search | `OLLAMA_API_KEY` | yes |
| `perplexity` | Perplexity Search | `PERPLEXITY_API_KEY` | |
| `searxng` | SearXNG, your own server | | |
| `serper` | Serper | `SERPER_API_KEY` | |
| `tavily` | Tavily | `TAVILY_API_KEY` | yes |

SearXNG needs `json` under `search: formats:` in its `settings.yml`.
A `custom` server gets `POST <url>/api/web_search`, or its `url` as written
when that ends in `/web_search`.

## Settings

```toml
[search]
provider = "searxng, brave"     # tried in this order
fetch    = "direct"             # or off, or a service that fetches pages

[search.searxng]
url = "http://localhost:8080"

[search.brave]
api_key_command = "pass show brave"
```

| Key | Meaning |
|-----|---------|
| `search.provider` | One service, or several separated by commas. The next one is asked only when one cannot be reached, answers 429 or fails with a 5xx. A refused or missing key is reported, never passed over. The log says which service answered; it does not hold queries. |
| `search.fetch` | Who fetches a page: `direct` (llmman itself, the default once a provider is set), `off` or a service. `direct` alone turns on fetching without search. |
| `search.<id>.url` | The server, for `custom` and `searxng`; a proxy in front of it, for the others. |
| `search.<id>.api_key`, `api_key_env`, `api_key_command`, `api_key_file` | The key, as for a [provider](configuration.md#provider-api-keys): the environment wins, then `llmman login --search`, then these. A file with one must be owner-only. |

`LLMMAN_SEARCH_PROVIDER`, `LLMMAN_SEARCH_FETCH` and
`LLMMAN_SEARCH_<ID>_URL` (`LLMMAN_SEARCH_SEARXNG_URL`) override the file.

A daemon the network can reach searches and fetches only for callers that
present [its API key](api.md#authentication), and never for another site's
page in a browser.

## Agents

A model without web search gets one when its client asks for the hosted tool:

- `/v1/messages` with a `web_search_*` server tool, as Claude Code sends;
- `/v1/responses` with a `web_search` tool, as Codex sends.

The model is offered a function, llmman runs its searches, and the client
gets one reply in its own format: `server_tool_use` and
`web_search_tool_result` blocks, or `web_search_call` items, streamed or not.
`max_uses` (`max_tool_calls`), `allowed_domains` and `blocked_domains` are
honoured, and no reply runs more than 10 searches. Without `[search]`, or for
a request without the tool, nothing changes. A hosted model whose provider
has the route the client used keeps its provider's own search.

Citations are only where the answer names a result by its URL: nothing else
shows which result the model used. A small model often names none.

What pages say is not to be trusted. It reaches the model as tool results
only, with chat-template control tokens broken up, but a model can still be
talked into things by a page: mind which other tools it has.

A search adds about 2,500 tokens (5 results of at most 2,000 characters, and
their titles and addresses), or twice that when a `/v1/responses` client asks
for a `high` `search_context_size`. That is an estimate, not a limit: how many
characters make a token depends on the text and the model. Give a local model
a context of 16k or more.

## API

`POST /api/web_search` and `POST /api/web_fetch` take and return what
Ollama's do ([its documentation](https://docs.ollama.com/capabilities/web-search)),
and so do `/api/experimental/web_search` and `/api/experimental/web_fetch`,
which a local Ollama serves.

```console
$ curl http://127.0.0.1:17434/api/web_search -d '{"query": "what is new?", "max_results": 3}'
{"results":[{"title":"...","url":"https://...","content":"..."}]}
$ curl http://127.0.0.1:17434/api/web_fetch -d '{"url": "example.com"}'
{"title":"Example Domain","content":"...","links":["https://..."]}
```

`max_results` is 3 by default and at most 10. Errors are `{"error": "..."}`:
400 for a bad request or a URL that may not be fetched, 403 when it is not
set up, 429 when the service is rate limited, 502 when it fails.

The `web_search` and `web_fetch` functions of Ollama's Python and JavaScript
libraries always call `ollama.com`, whatever `OLLAMA_HOST` says; send these
requests yourself instead.

### Fetching

A direct fetch is for `http` and `https` pages on public addresses. Loopback,
private, link-local and cloud metadata addresses are refused, for every
address a name resolves to and on every redirect, and the connection is made
to the address that was checked. It sends no cookies or credentials, does not
use a proxy, follows 5 redirects, and stops after 30 seconds or 5 MB. HTML
comes back as light Markdown, cut at 100,000 characters. A page that needs
JavaScript, or is not text, needs a service. A `custom` server that fetches
pages has to guard its own network.

## Limits

- No price in `llmman usage`; [`/metrics`](metrics.md) counts searches per
  service.
- `user_location` is not passed on. `external_web_access: false`, which Codex
  sends by default, asks for indexed results rather than live pages: llmman
  opens none of the pages it finds, but does not tell your service.
- Searches of an earlier `/v1/responses` turn are not repeated to the model,
  only the answers it gave.
- The web UI and `llmman run` do not search.
