# Prometheus and Grafana monitoring

This stack runs Prometheus (`prom/prometheus:v3.17.0`) and Grafana
(`grafana/grafana:13.4.1`) with a preconfigured datasource and dashboard for
`llmman serve` (see [docs/metrics.md](../../docs/metrics.md)). Both ports are
published on `127.0.0.1` only.

## 1. Start `llmman serve` reachable from Prometheus

`llmman serve` refuses to bind a non-loopback address without API keys unless
`LLMMAN_AUTH=off` is set explicitly, and `/metrics` access follows the rules in
[docs/metrics.md](../../docs/metrics.md):

- **Shared or routable address (API keys + TLS required):**

  When exposing `llmman serve` beyond the host (for example `0.0.0.0:17434`),
  enable both API keys and TLS so bearer credentials never travel over plain
  HTTP (see [docs/api.md](../../docs/api.md#authentication) and
  [docs/configuration.md](../../docs/configuration.md#authentication)):

  ```sh
  LLMMAN_HOST="https://0.0.0.0:17434" \
  LLMMAN_TLS_CERT="/path/to/cert.pem" \
  LLMMAN_TLS_KEY="/path/to/key.pem" \
  LLMMAN_API_KEYS="replace-with-a-secret-key" \
  llmman serve
  ```

  `/metrics` is served automatically when API keys are required. To let
  Prometheus scrape it over HTTPS:

  1. Save the key to a file outside the repository (for example
     `/path/to/llmman_api_key`, `chmod 600`), alongside your CA bundle
     (`/path/to/ca.pem`) if using a private CA.
  2. Uncomment the mounts in `compose.yaml` pointing to those files, and
     uncomment `scheme: https`, `tls_config`, and `authorization` in
     `prometheus.yml` (set `server_name` if your certificate SAN does not list
     `host.docker.internal`).

- **Local-only without API keys (Docker host only):**

  Never combine `LLMMAN_AUTH=off` with `0.0.0.0`: `LLMMAN_AUTH=off` exposes the
  entire daemon API — including chat endpoints and any configured provider
  credentials — to every client that can reach that address.

  On Linux, bind only to Docker's `bridge` gateway (the address
  `host.docker.internal` maps to via `host-gateway`), keeping the daemon off
  your LAN:

  ```sh
  GW=$(docker network inspect bridge -f '{{range .IPAM.Config}}{{.Gateway}}{{end}}' | head -n 1)
  LLMMAN_HOST="$GW:17434" LLMMAN_AUTH=off LLMMAN_METRICS=1 llmman serve
  ```

  On macOS and Windows Docker Desktop, `host.docker.internal` forwards to host
  loopback, so `LLMMAN_METRICS=1 llmman serve` works without leaving `127.0.0.1`.
  `LLMMAN_METRICS=1` also starts `llama-server` with `--metrics` and SGLang with
  `--enable-metrics`.

## 2. Start Prometheus and Grafana

```sh
docker compose up -d
```

`compose.yaml` maps `host.docker.internal` via `host-gateway`, so
`prometheus.yml` works on both Linux and Docker Desktop.

- **Grafana:** `http://127.0.0.1:3000` (default login `admin` / `admin`; set
  `GF_ADMIN_USER` and `GF_ADMIN_PASSWORD` before `docker compose up -d` to
  change them). Open **Dashboards → llmman**.
- **Prometheus targets:** `http://127.0.0.1:9090/targets` (confirm `llmman`
  shows `UP`).

Send a few requests to a model and wait ~30–45 seconds (Prometheus scrapes every
15s and the rate panels use a `[5m]` window).

## Panels that can stay empty

- **Model memory:** `llama-server` and vLLM in a container report
  `llmman_model_memory_bytes` by default (`llmman` sets
  `LLAMA_ARG_LOG_VERBOSITY=4` internally for `llama-server` and filters the
  extra lines; see [docs/api.md](../../docs/api.md#memory-in-apips)). Do not
  pass `--log-verbosity 4` or other `--log-*` / `-lv` / `-v` options in
  `LLMMAN_LLAMA_ARGS` (or `LLAMA_ARG_LOG_*` in the environment), as that skips
  `llmman`'s setup and filtering and floods logs or drops memory capture below
  level 4. Local vLLM, SGLang, MLX, ds4, and speech workers report none.
- **Waiting requests:** the queued-slot estimate (`llmman_requests_queued`) is
  known only for `llama-server` (absent when no positive slot count is known or
  on other engines).

## Alert rules

`alerts.yml` defines five example Prometheus alert rules (loaded via
`rule_files` in `prometheus.yml`):

- **`LlmmanTargetDown`:** target unreachable for 1 minute.
- **`LlmmanDeadBackend`:** a loaded model's backend process exited while
  still marked loaded (`llmman_model_up == 0` for 30 seconds).
- **`LlmmanHighFailedRequestShare`:** more than 5% of inference requests failed
  or were rejected over 5 minutes (for 2 minutes).
- **`LlmmanModelLoadOomRetries`:** `llmman_model_load_oom_retries_total`
  increased in the last 15 minutes (for example `ctx_shrink`, which loads the
  model with a smaller context than configured).
- **`LlmmanSchedulingQueueFull`:** requests rejected with `503` because
  `LLMMAN_MAX_QUEUE` was full in the last 5 minutes.

View active rules and alerts in Prometheus at `http://127.0.0.1:9090/rules`
and `http://127.0.0.1:9090/alerts`. No Alertmanager container is included; add
an `alerting:` section to `prometheus.yml` to route notifications externally.

Validate rule syntax locally with:

```sh
docker run --rm -v "$PWD/alerts.yml:/etc/prometheus/alerts.yml:ro" \
  --entrypoint promtool prom/prometheus:v3.17.0 check rules /etc/prometheus/alerts.yml
```

## Stop and clean up

```sh
docker compose down -v
```
