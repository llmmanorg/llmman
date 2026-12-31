# Docker Compose

[`examples/compose`](../examples/compose) runs `llmman serve` behind a Caddy
gateway. The same gateway exposes the built-in web UI and the Ollama, OpenAI,
and Anthropic-compatible APIs. A named volume keeps pulled models between
container replacements.

From the repository root:

```sh
docker compose -f examples/compose/compose.yaml up
```

Open <http://localhost:8080/> for the web UI. Its Shell is unavailable
here: the daemon binds `0.0.0.0` inside the container, and the shell is
only offered by a daemon bound to loopback (see [webui.md](webui.md)).
Clients can use the same address as their API base URL. For example:

```sh
curl http://localhost:8080/api/version
```

The daemon binds `0.0.0.0` inside the container, which it only does with
API keys or `LLMMAN_AUTH=off` ([configuration.md](configuration.md#authentication)).
The example sets `LLMMAN_AUTH=off`, leaving authentication to the
gateway, since the daemon's port is not published — only Caddy's is.
To have the daemon check keys itself, clear that and set the keys —
`LLMMAN_AUTH= LLMMAN_API_KEYS=<key> docker compose ... up`; the web UI
then asks for one.

The service runs the published `ai/llmman:server` image
([backends.md](backends.md#in-a-container)), the CPU variant. Pin a release
with `LLMMAN_TAG`:

```sh
LLMMAN_TAG=server-0.1.400 docker compose -f examples/compose/compose.yaml up
```

To run the model on a GPU, add the matching overlay next to
`compose.yaml`, which switches the image to the GPU variant and gives the
container the device it needs (the same flags llmman itself passes, see
[`src/container.rs`](../src/container.rs)):

```sh
# NVIDIA (needs the NVIDIA Container Toolkit on the host;
# for a CUDA 13 driver: LLMMAN_TAG=server-cuda13)
docker compose -f examples/compose/compose.yaml \
  -f examples/compose/compose.cuda.yaml up

# AMD ROCm (x86_64 only; needs the amdgpu driver, with /dev/kfd and /dev/dri,
# on the host)
docker compose -f examples/compose/compose.yaml \
  -f examples/compose/compose.rocm.yaml up

# Vulkan (AMD or Intel; on NVIDIA use the CUDA overlay)
docker compose -f examples/compose/compose.yaml \
  -f examples/compose/compose.vulkan.yaml up
```

Each overlay still honors `LLMMAN_TAG`, so a GPU variant can be pinned to a
release the same way, e.g. `LLMMAN_TAG=server-cuda-0.1.981`.

To upgrade, run `docker compose -f examples/compose/compose.yaml pull` then
`up -d`, which recreates the service with its environment; `restart` reuses the
old image. Give both commands the same `-f` overlay and `LLMMAN_TAG`, if any:
without them the service goes back to the CPU image.

The `llmman-data` volume is mounted at `/root/.local/share/llmman`, the store
and cache's default location. Remove the deployment while retaining its models
with `docker compose -f examples/compose/compose.yaml down`. Add `--volumes`
only when the stored models should be deleted as well.

## CPU limits and container backends

`LLMMAN_CPUS` controls the Compose CPU limit and defaults to `4`. The example
uses llmman's default local backend, so the `llama-server` child shares the
service's cgroup and llmman can derive its thread count from that limit.

With `--runtime docker` or `--runtime podman` the backend runs in a separate
container, a sibling of the service. The service's limit is forwarded to it as
`--cpus`, and `llama-server` gets `--threads` from the same CPU count (half
above 8); an unconstrained daemon starts a container without `--cpus`, and
`LLAMA_ARG_THREADS` still wins.

## Customizing the gateway

The example only publishes Caddy's port. Add authentication and TLS to the
[`Caddyfile`](../examples/compose/Caddyfile) before exposing it outside a trusted
network, or have the daemon do both itself (`LLMMAN_API_KEYS`,
`LLMMAN_TLS_CERT`/`LLMMAN_TLS_KEY`; see [api.md](api.md#authentication)).
