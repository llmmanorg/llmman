# Prometheus metrics

`llmman serve` has a Prometheus scrape target at `/metrics`. A scrape
says which models are in use and how much, so by default it is served only
where a stranger cannot read it:

| `LLMMAN_METRICS` | Served |
|------------------|--------|
| unset or empty | On a loopback address, to requests that name one (`127.0.0.1`, `[::1]` or `localhost`); and anywhere once API keys are required. Not on an open address without that: the daemon logs a line at startup saying so. |
| `1` (`true`, `yes`, `on`) | Always. |
| `0` (or anything else) | Never. |

With keys required (see [api.md](api.md#authentication)) the scrape needs
one like any other request: Prometheus's `authorization: { credentials:
<key> }`. While it is not served the route answers 404 and requests are not
recorded. A web page cannot read it: it carries no CORS headers, and by
default a request with another site's `Origin` or `Host` gets a 403. A
reverse proxy that passes its own host name on needs `LLMMAN_METRICS=1`.

It is on Prometheus' default path, so a scrape config needs no
`metrics_path`:

```yaml
scrape_configs:
  - job_name: llmman
    static_configs:
      - targets: ["127.0.0.1:17434"]
```

For a ready-to-run Prometheus and Grafana Compose stack with a prebuilt
dashboard and example alert rules, see [examples/monitoring/](../examples/monitoring/).

## Metric families

llmman's own:

| Metric | Type | Labels | What it tells you |
|--------|------|--------|-------------------|
| `llmman_build_info` | gauge | `version` | Which build is running; join against it to break a graph out by version. |
| `llmman_start_time_seconds` | gauge | — | `time() - llmman_start_time_seconds` is uptime; a step down is a restart. |
| `llmman_scheduling_requests_in_flight` | gauge | — | Requests doing model-scheduling work right now. |
| `llmman_scheduling_capacity` | gauge | — | The limit those are counted against, i.e. `LLMMAN_MAX_QUEUE.max(1)`. |
| `llmman_scheduling_rejections_total` | counter | — | Requests refused with a 503 because that limit was full. |
| `llmman_models_loaded` | gauge | — | Backends currently running, the set `/api/ps` reports. |
| `llmman_models_loading` | gauge | — | Loads under way; `loaded + loading` is what `LLMMAN_MAX_LOADED_MODELS` caps. |
| `llmman_model_up` | gauge | `model`, `engine` | 1 while the backend process is alive, 0 once it has died but llmman has not noticed. |
| `llmman_requests_in_flight` | gauge | `model` | Requests a loaded model is serving or holding, including responses still being sent. |
| `llmman_requests_queued` | gauge | `model` | Estimate of those waiting for a free parallel slot (from `LLMMAN_NUM_PARALLEL`, or `total_slots` in `llama-server`'s `/props` when unset). Absent where no positive slot count is known (diffusion, non-`llama-server` engines, or `/props` without `total_slots`). |
| `llmman_model_memory_bytes` | gauge | `model`, `device` | Memory of a loaded model on `gpu` and `cpu`, as its engine reported it while loading. Absent where the engine reports none. `llama-server` and vLLM in a container do; [your own log options](api.md#memory-in-apips) can turn it off for `llama-server`. |
| `llmman_requests_forwarded_total` | counter | `model`, `reason` | Requests sent to an [aggregation](aggregation.md) peer: `loaded` (it has the model and this node does not), `placed` (nobody had it, and it went there to load; `model` is `other` when no node has it stored), `busy` (loaded here too, every slot taken), `affinity` (the conversation's prompt cache is there). |
| `llmman_model_loads_total` | counter | `model` | Cold starts per model — the churn a too-small `LLMMAN_MAX_LOADED_MODELS` produces. |
| `llmman_model_load_duration_seconds` | histogram | `model` | How long a cold start takes, from admission to ready. |
| `llmman_model_load_failures_total` | counter | `model` | Loads that began and failed. A request refused for its own sake or for want of room is not one. |
| `llmman_model_load_oom_retries_total` | counter | `model`, `strategy` | Loads that hit an out-of-memory failure and retried: `evict_others`, `split_mode`, `ctx_shrink`. |
| `llmman_model_unloads_total` | counter | `model`, `reason` | `idle`, `requested`, `crashed`, `oom`, `evicted`, `reloaded`, `switched` (an idle image or video model unloaded for another). |
| `llmman_hybrid_decisions_total` | counter | `side`, `reason` | Where [hybrid pairs](providers.md#hybrid-model-pairs) sent requests. `cloud`: `pinned`, `size`, `queue`, `refused` (the retry after the local model refused the request for its size). `local`: `pinned`, `default`, or a request the [spending cap](providers.md#spending-cap) kept here: `spending_cap`, `no_price`, `unrecorded`. A request that reaches the retry counts twice, once per decision. |
| `llmman_web_searches_total` | counter | `service`, `result` | Queries sent to each [web search](web-search.md) service, `ok` or `error`. |
| `llmman_inference_requests_total` | counter | `model`, `target`, `outcome` | Finished inference requests, counted at the end of the reply. |
| `llmman_prompt_tokens_total` | counter | `model`, `target` | Prompt tokens, those read from cache included. |
| `llmman_cached_prompt_tokens_total` | counter | `model`, `target` | The part of them read from cache. |
| `llmman_generated_tokens_total` | counter | `model`, `target` | Generated tokens, reasoning included. |
| `llmman_inference_requests_without_usage_total` | counter | `model`, `target` | Requests with a reply that reported no token counts: what the three counters above miss. |
| `llmman_time_to_first_token_seconds` | histogram | `model`, `target` | From receiving a request to its first generated token, queueing and model load included. |
| `llmman_time_per_output_token_seconds` | histogram | `model`, `target` | Mean time per generated token of each completed request, by the engine's own timing where the reply has it. |
| `llmman_http_requests_total` | counter | `route`, `status` | Request rate and error rate by matched route. |
| `llmman_http_request_ttfb_seconds` | histogram | `route` | Time to response headers. |
| `llmman_http_request_duration_seconds` | histogram | `route` | Time to the last byte of the body. |

## Inference requests

These cover chat, completions, responses, messages, embeddings and reranking on
every API llmman speaks, whichever engine or provider answers.

`target` is where a request went: `local`, `peer` (another
[aggregation](aggregation.md) node), `hosted` (a provider) or `none` (it
ended before a model was found). A peer counts a request it is sent as
`local`, so leave out `target="peer"` when summing over nodes.

`model` is only ever a model that is stored, that a peer has, or that a
provider lists. Everything else is `other`, so a client cannot create
series by asking for invented names.

`outcome` is one of:

| Outcome | Meaning |
|---------|---------|
| `ok` | The reply was sent whole. |
| `client_error` | A 4xx, or something the model or engine cannot do. |
| `not_found` | No such model. |
| `cancelled` | The client went away first. |
| `failed` | A 5xx, or a reply that broke after its 200. |
| `rejected` | Turned away by a full queue or a rate limit. |

Tokens are the engine's own numbers, added when the reply ends; a reply
cut off counts what was reported by then. A request answered with [web
searches](web-search.md) counts once, with the tokens of every round. The
metrics change no request, so a stream has none unless the engine sends
them unasked (`llama-server` does), the client set
`stream_options.include_usage`, or the usage ledger, on unless
`LLMMAN_NOUSAGE` is set, asked for them. A reply sent whole has a time to
first token only if the engine reports its generation time, as
`llama-server` does.

## Reading them

```promql
# Share of requests that failed or were turned away
sum(rate(llmman_inference_requests_total{outcome=~"failed|rejected"}[5m]))
  / sum(rate(llmman_inference_requests_total[5m]))

# 95th percentile time to first token, by model
histogram_quantile(0.95,
  sum by (le, model) (rate(llmman_time_to_first_token_seconds_bucket[5m])))

# Share of prompt tokens read from cache
sum(rate(llmman_cached_prompt_tokens_total[5m]))
  / sum(rate(llmman_prompt_tokens_total[5m]))

# Tokens generated per second, by model
sum by (model) (rate(llmman_generated_tokens_total[5m]))

# Requests waiting: for a model to load, and for a free slot
sum(llmman_scheduling_requests_in_flight) + (sum(llmman_requests_queued) or vector(0))

# Requests running
sum(llmman_requests_in_flight) - (sum(llmman_requests_queued) or vector(0))
```

llmman only notices a dead backend when a request arrives for it, so
`sum by (instance) (llmman_models_loaded) - sum by (instance) (llmman_model_up)`
is how many dead backends it has not noticed yet.

## The engine's own metrics

llmman does not measure an engine's queue or KV cache: the engine does. While
exactly one model is loaded, the scrape ends with that engine's own families,
read from its `/metrics` at that moment, with its names, labels and values
unchanged:

| Engine | Families |
|--------|----------|
| vLLM | `vllm:*` |
| vLLM-Omni | `vllm:*`, `vllm_omni:*` |
| SGLang | `sglang:*` |
| llama-server | `llamacpp:*` |
| `mlx_lm.server`, ds4, speech, image and video workers | none |

* With no model loaded, or more than one, there are no engine families: engines
  do not all label a series with its model, so two would repeat each other's.
  `llmman_models_loaded` says which case it is.
* An engine that does not answer within five seconds is left out of that
  scrape; llmman's own families are still served.
* The engine's other families (`process_*`, `python_*`, `http_*`) are left out:
  under llmman's target they would read as llmman's.
* `LLMMAN_METRICS=1` also starts `llama-server` with `--metrics` and SGLang
  with `--enable-metrics`. Without it they report nothing here, even where
  `/metrics` is served by default; vLLM always reports.

An endpoint picker such as llm-d's reads a pod's queue length, running requests
and KV-cache use from these:

| | vLLM | SGLang | llama-server |
|---|---|---|---|
| Queued | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` | `llamacpp:requests_deferred` |
| Running | `vllm:num_requests_running` | `sglang:num_running_reqs` | `llamacpp:requests_processing` |
| KV-cache use | `vllm:kv_cache_usage_perc` | `sglang:token_usage` | not reported |

See [kubernetes.md](kubernetes.md#generating-manifests) for such a pod.

See [configuration.md](configuration.md) for `LLMMAN_METRICS` alongside
the other daemon settings.
