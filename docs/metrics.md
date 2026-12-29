# Prometheus metrics

`llmman serve` can expose a Prometheus scrape target at `/metrics`. It is
off by default: a daemon without API keys has no authentication, so an
upgrade should not start publishing this daemon's version, route mix,
model names and model churn to whoever can reach the port.
`LLMMAN_METRICS=1` (or `true`, `yes`, `on`) serves it; unset, the route
is absent, answers 404 and records nothing. With keys configured (see
[api.md](api.md#authentication)) the scrape needs one like any other
request — Prometheus's `authorization: { credentials: <key> }`.

```bash
LLMMAN_METRICS=1 llmman serve
```

It is on Prometheus' default path, so a scrape config needs no
`metrics_path`:

```yaml
scrape_configs:
  - job_name: llmman
    static_configs:
      - targets: ["127.0.0.1:17434"]
```

## Metric families

llmman's own, twenty:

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
| `llmman_requests_forwarded_total` | counter | `model`, `reason` | Requests sent to an [aggregation](aggregation.md) peer: `loaded` (it has the model and this node does not), `placed` (nobody had it, and it went there to load; `model` is `other` when no node has it stored), `busy` (loaded here too, every slot taken), `affinity` (the conversation's prompt cache is there). |
| `llmman_model_loads_total` | counter | `model` | Cold starts per model — the churn a too-small `LLMMAN_MAX_LOADED_MODELS` produces. |
| `llmman_model_load_duration_seconds` | histogram | `model` | How long a cold start takes, from admission to ready. |
| `llmman_model_load_oom_retries_total` | counter | `model`, `strategy` | Loads that hit an out-of-memory failure and retried: `evict_others`, `split_mode`, `ctx_shrink`. |
| `llmman_model_unloads_total` | counter | `model`, `reason` | `idle`, `requested`, `crashed`, `oom`, `evicted`, `reloaded`, `switched` (an idle image or video model unloaded for another). |
| `llmman_hybrid_decisions_total` | counter | `side`, `reason` | Where [hybrid pairs](providers.md#hybrid-model-pairs) sent requests. `cloud`: `pinned`, `size`, `queue`, `refused` (the retry after the local model refused the request for its size). `local`: `pinned`, `default`, or a request the [spending cap](providers.md#spending-cap) kept here: `spending_cap`, `no_price`, `unrecorded`. A request that reaches the retry counts twice, once per decision. |
| `llmman_web_searches_total` | counter | `service`, `result` | Queries sent to each [web search](web-search.md) service, `ok` or `error`. |
| `llmman_http_requests_total` | counter | `route`, `status` | Request rate and error rate by matched route. |
| `llmman_http_request_ttfb_seconds` | histogram | `route` | Time to response headers. This is the latency number. |
| `llmman_http_request_duration_seconds` | histogram | `route` | Time to the last byte of the body. |

## Reading them

On a streaming route, time to the last byte mostly tracks how many tokens
were asked for. Graph `_ttfb_` as latency; `_duration_` is for a stream
that dies after its first byte.

llmman only notices a dead backend when a request arrives for it, so
`sum by (instance) (llmman_models_loaded) - sum by (instance) (llmman_model_up)`
is how many dead backends it has not noticed yet.

## The engine's own metrics

llmman counts no tokens and does not measure an engine's queue or KV cache:
the engine does. While exactly one model is loaded, the scrape ends with that
engine's own families, read from its `/metrics` at that moment, with its names,
labels and values unchanged:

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
* `LLMMAN_METRICS` also starts `llama-server` with `--metrics` and SGLang with
  `--enable-metrics`; vLLM reports by default.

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
