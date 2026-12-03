# Inference backends

llmman does not ship an inference engine. `llmman serve` picks one that
already exists for the model format it finds, and runs it unmodified.

| Model format | Backend | Where it comes from |
|--------------|---------|---------------------|
| GGUF | `llama-server` in a container | `--runtime docker` / `podman` (Linux only; what `auto` tries first): the `ghcr.io/ggml-org/llama.cpp:server-<backend>` image for your GPU |
| GGUF | [`llama-server`](https://github.com/ggml-org/llama.cpp) | `--runtime bin`: a prebuilt upstream release matching your OS/arch/GPU, downloaded and cached; `--runtime path`: the one on your `PATH` |
| GGUF (ds4's own) | [`ds4-server`](https://github.com/antirez/ds4) | Your `PATH`: DeepSeek V4.1 GGUFs when it is there, every GGUF with `LLMMAN_GGUF_ENGINE=ds4` |
| safetensors | `vllm` in a container | `--runtime docker` / `podman` (Linux only): the `vllm/vllm-openai`, `rocm/vllm` or `vllm/vllm-openai-cpu` image for your GPU and architecture |
| safetensors | [`vllm`](https://github.com/vllm-project/vllm) | Your `PATH` (every non-container runtime) |
| safetensors | `sglang` in a container | `--runtime docker` / `podman` (Linux only) with `LLMMAN_SAFETENSORS_ENGINE=sglang`: the `lmsysorg/sglang` image for your GPU |
| safetensors | [`sglang`](https://github.com/sgl-project/sglang) | Your `PATH`, with `LLMMAN_SAFETENSORS_ENGINE=sglang` |
| safetensors | [`mlx_lm.server`](https://github.com/ml-explore/mlx-lm) | macOS: llmman's own `uv`-installed copy, installed when the daemon starts, or the one on your `PATH` — per `--runtime`, as for `llama-server`; preferred over `vllm` |
| GGUF diffusion (LTX-2) | llmman itself, on ggml | The `libggml`/`libllama` next to `llama-server`; see [the blog post](https://llmmanorg.github.io/blog/image-audio-and-video-generation/) |
| GGUF diffusion (FLUX.2 [klein]) | llmman itself, on ggml | The same libraries; see [below](#flux2-klein) |
| Diffusers safetensors or GGUF (Qwen-Image 2.1) | llmman itself, on ggml | The same libraries; see [below](#qwen-image-21) |
| Diffusers safetensors | [`vllm serve --omni`](https://github.com/vllm-project/vllm-omni) | Your `PATH`'s `vllm` with the `vllm-omni` package installed |
| Diffusers safetensors | `vllm serve --omni` in a container | `--runtime docker` / `podman` (Linux only): the `vllm/vllm-omni` image (CUDA only) |

## Choosing a runtime

`llmman serve --runtime <auto|docker|podman|bin|path>` (or the
`LLMMAN_RUNTIME` environment variable, which also reaches the daemon
`llmman run`/`launch` start for you) says where the engine comes from:

| Value | llama-server | Notes |
|-------|--------------|-------|
| `docker`, `podman` | `ghcr.io/ggml-org/llama.cpp:server-<backend>-<release>` container | Linux only; safetensors models get the vLLM images too |
| `bin` | llmman's own download of llama.cpp's prebuilt release for this OS/arch/GPU | Installed under `~/.local/share/llmman/llama.cpp/<release>/`; nothing needed on `PATH` |
| `path` | the `llama-server` already on `PATH`, as-is (and, on macOS, the `mlx_lm.server` on `PATH`) | Never downloads anything; `--llama-cpp-version` does not apply |
| `auto` (default) | the first of `docker`, `podman`, `bin`, `path` that works here | Off Linux: `bin`, then `path` |

Under `auto`, a container engine "works" when its CLI is on `PATH`, its
daemon answers `docker info`/`podman info`, an NVIDIA host has the NVIDIA
Container Toolkit, and the llama.cpp image pulls; `bin` works when the
release downloads (or is already cached) and its `llama-server --version`
runs. Each step skipped is logged with the reason. Whatever is chosen is fetched before the listener binds,
so the first request is never stuck behind a silent download. On macOS
`mlx_lm.server` follows the same rule at the same point: `bin` installs
llmman's own `uv` and `mlx-lm`, `path` uses `PATH`'s, `auto` installs
and falls back to `PATH` (see [MLX](#mlx-macos)).

A Canary speech model resolves `auto` on its own, on its first load. Its
worker computes on the CPU and runs the CPU llama.cpp image, so a
container engine "works" for it without the NVIDIA Container Toolkit; under
`auto` the CPU image still has to start, or the engine is skipped. The
order is the same (`docker`, `podman`, `bin`, `path`), the answer is kept
for later speech loads, and the general answer for every other model is
untouched: a host whose GPU probe skipped containers for llama-server
still runs its speech worker in one. `--pull-only` with a Canary model
warms the CPU image under this rule, once the general answer picked a
container engine. An explicit `--runtime` applies to both as written.

Everything llmman installs for itself — llama.cpp, `uv`, `mlx-lm` — has
one shape on disk: `~/.local/share/llmman/<tool>/<version>/`, a
`.llmman-complete` sentinel written last (without it the directory is
rebuilt), one installer at a time across processes (`<tool>/.lock`), and
earlier versions deleted once a new one completes. The pins are the
repo-root `LLAMA_CPP_RELEASE`, `UV_RELEASE`, `MLX_LM_RELEASE` and
`PYTHON_RELEASE` files, which CI tests against. Renovate bumps
`LLAMA_CPP_RELEASE` for each new llama.cpp major release (v1.1.0, v2.0.0, ...)
to its `server` image tag, from which `packaging/llama-build.sh` finds the
`b<N>` build with the binaries; the others are by hand. ZONOS3 needs `b12425` or later: ask for it with `--llama-cpp-version`
under `bin`.

If that fetch fails, the daemon still starts: the failure is a warning,
and the first model load that needs llama.cpp retries it and, failing
again, reports that to the request. Nothing remembers the failure. A
safetensors model under `bin` or `path` needs no llama.cpp and loads
regardless. `mlx-lm` is the same: a failed install is a warning, retried
by the first safetensors load. Only `--pull-only` treats a failed fetch
as an error.

`llmman serve --pull-only` does exactly those fetches, in the foreground
with their own progress, then exits — run it once before starting a
detached daemon. With a container runtime and a safetensors `MODEL`
argument it pulls the vLLM image as well.

### `--no-hardened`

`llmman serve` tightens every container the daemon starts; `--no-hardened`
(or `LLMMAN_NO_HARDENED`, read once at startup in the same spellings as
`LLMMAN_NOHISTORY`) turns that off. Hardening applies only under
`--runtime docker` or `podman`: under `bin` or `path` there is no
container, and the daemon logs a warning when `--no-hardened` is given
there. Each container run gets, before the engine's own flags:

- `--cap-drop all` and `--security-opt no-new-privileges`;
- on Linux, `--security-opt label=disable` as well, so an SELinux host lets
  the container read the mounted store and model, as the
  [sandbox](sandbox.md) does (relabelling with `:z` would rewrite the
  labels of your own files instead);
- `--read-only`, except for a container that passes `--gpus` (see below);
- one `--tmpfs <path>:exec` per path the engine writes to. The `:exec`
  suffix is needed on both docker and podman, since both mount a `--tmpfs`
  `noexec` by default and vLLM's Triton and inductor caches load the `.so`
  files they compile there.

The tmpfs paths per engine:

| Container | tmpfs | Also |
|-----------|-------|------|
| `llama-server` | `/tmp` | |
| vLLM, SGLang | `/tmp`, `/root/.cache`, `/root/.triton`, `/root/.config` | `--ipc=host` stays; the vLLM CPU image keeps `--cap-add SYS_NICE` and `--security-opt seccomp=unconfined` after the drop |
| llmman media and speech workers | `/tmp` | |

`/root/.triton` and `/root/.config` go beyond `/tmp` and `/root/.cache`
because Triton's kernel cache and vLLM's usage reporter write there on
first request, and a read-only rootfs would abort it. The verify run that
checks an image's `--version` before serving gets the same block. Under
`--no-hardened` the argv carries none of it.

A llama-server, media or speech container that passes a GPU (`--gpus` or a
`--device` node) also gets `--tmpfs /root/.cache:exec`, so the shader
caches Mesa RADV (`~/.cache/mesa_shader_cache`) and MIOpen
(`~/.cache/miopen`) write during the run work for that run; vLLM and
SGLang already mount it. A forwarded `VLLM_RPC_BASE_PATH` (vLLM's IPC
socket directory), `VLLM_CACHE_ROOT` (its cache root) or `VLLM_CONFIG_ROOT`
(its config root) must be an absolute path: one outside the tmpfs list
above gets its own `--tmpfs <path>:exec` (repeated slashes and `.`
segments are cleaned, and two variables on one path share a mount), and a
relative or empty value, `/`, one at or under `/models` (the read-only
model mount), or one containing `:`, `,` or a `..` segment, fails the load
with a message naming the variable and the value.

**NVIDIA:** `--read-only` is skipped for a backend that passes `--gpus`
(CUDA, and Vulkan when `/dev/nvidiactl` exists, which adds `--gpus all`
for NVIDIA's Vulkan ICD). crun before 1.26 applies the read-only remount
before the NVIDIA Container Toolkit's `createContainer` hooks write `/etc`
and `/usr/lib64`, so the hooks fail and the container never starts
(NVIDIA/nvidia-container-toolkit#2131, containers/crun#1924). `--cap-drop
all`, `no-new-privileges` and the tmpfs mounts still apply to those
containers.

**Store permissions:** with every capability dropped, root in the
container no longer bypasses file modes (`CAP_DAC_OVERRIDE` is gone), so
a store written under umask `077` (`0700` directories, `0600` blobs) is
readable only by its owner. The daemon therefore runs the container as
that owner where the engine would otherwise be root on the host: under
rootful docker on Linux it adds `--user <uid>:<gid>` of the mounted store
directory (the daemon's own ids when it cannot read them), under rootless
docker `--user 0:0` (container root is already your user), and under
rootless podman, Docker Desktop or rootful podman nothing, since root in
the container is already you or (rootful podman runs llmman itself as
root) the store's owner. A numeric `--user` has no `/etc/passwd` entry in
the image, so the same run also sets `HOME=/tmp`, `XDG_CACHE_HOME`,
`XDG_CONFIG_HOME` and `TRITON_CACHE_DIR` under the `/tmp` tmpfs (vLLM,
Triton, Mesa and MIOpen caches land there instead of the read-only root),
`USER=llmman` and `LOGNAME=llmman` (vLLM asks `getpass.getuser()`, which
fails for a uid with no passwd entry when both are unset) and, under
rootful docker when the backend passes a GPU (`--gpus` or `--device`),
one numeric `--group-add <gid>` per existing `/dev/kfd`,
`/dev/dri/renderD*` and `/dev/dri/card*` host node, since a group *name*
such as ROCm's `video` resolves against the image's `/etc/group` (under
rootless docker a host gid would map to a subordinate id, so none is
added; `/dev/nvidia*` nodes are injected by the NVIDIA toolkit and not
covered). If an engine still cannot read the store, the load error ends
with `started hardened (...)` naming the flags that run carried, the
store path, and offers `--no-hardened`; when the run carried a `--user`
it also offers `setfacl -R -m u:<uid>:rX <path>`, which grants read access
to that uid.

## llama.cpp

The release is pinned: unless `--llama-cpp-version <tag>` says otherwise,
both `bin` and the container images use the llama.cpp build llmman's own
CI tested (the `LLAMA_CPP_RELEASE` file in the repository), so what runs
is what was tested. A release build pulls the default pin's container
images by the digest CI resolved from their tags when it built the binary
(`ghcr.io/ggml-org/llama.cpp:server-<tag>@sha256:<hex>`), so a re-tagged
image upstream cannot change what runs; a development build, or an
explicit `--llama-cpp-version` (the default's own tag included), pulls by
tag alone, and `--llama-cpp-version latest` takes upstream's floating
latest instead. The option applies only when `serve` starts a new
daemon: one that is already running keeps its release.

For `bin`, llmman probes for CUDA, ROCm, OpenCL (Windows ARM64 Adreno only),
Vulkan or Metal (in that order) and downloads the matching prebuilt asset from
llama.cpp's GitHub releases. `LLMMAN_LLM_LIBRARY` overrides the probe; `LLMMAN_DEBUG=1`
shows what it found. On Linux and Windows an NVIDIA host gets the CUDA 13
build, or CUDA 12 for a CUDA 12 driver, together with the matching `cudart`
runtime libraries. The Linux CUDA builds need glibc 2.38, and arm64 has CUDA
13 only; a host that does not fit gets the CPU build. `llmman gpu-discover`
prints what the probe chose.

Finding a release uses GitHub's API, which allows 60 requests per hour per IP
address without a token and 5000 with one. Set `GITHUB_TOKEN` or `GH_TOKEN`
(any token, no scopes); it is sent to `api.github.com` only. A rate limit that
lifts within 30 seconds is waited out; a longer one fails with the reset time.
Only an unpinned `latest` lookup falls back to a previously downloaded build.

The `llmman` binary needs glibc 2.28+. `bin` also needs what llama.cpp's
prebuilt builds need: glibc 2.34 and libstdc++ `GLIBCXX_3.4.30` (x64 CPU and
Vulkan), or glibc 2.38 and `GLIBCXX_3.4.32` (arm64, ROCm, CUDA), measured on
the pinned release. An older host cannot start the downloaded `llama-server`:
use `--runtime docker` or `path`.

On riscv64 Linux, llama.cpp publishes neither a prebuilt release asset nor
a server image, so `bin`, `docker` and `podman` have nothing to run: use
`--runtime path` with a `llama-server` you built yourself on `PATH` (`auto`
falls back to it). llmman itself ships a riscv64 release binary,
`llmman-riscv64gc-unknown-linux-gnu`: cross-compiled in CI on a best-effort
basis, so a release can lack it, and built against glibc 2.35, not the
2.28 of the other Linux binaries.

### Mirroring the llama.cpp release

`LLMMAN_LLAMA_CPP_REPO=<owner>/<repo>` makes `bin` fetch the release assets
from that GitHub repo instead of `ggml-org/llama.cpp`. A mirror holds many
releases, so build `b12359` is the release tagged `llama.cpp-b12359` there
(`--llama-cpp-version` still takes `b12359` or the default's tag). Its assets
keep the upstream names, and llmman checks each download against the digest
GitHub lists for it, as for upstream. Mirrors are pinned: `latest` is an
error, and a missing release fails with the repo, the tag and the variable
named. A mirror's builds are installed apart from upstream's and from other mirrors'.

`llmman llama-cpp-assets [--llama-cpp-version V] [--json]` resolves the pin
as `serve` does and prints the build tag, then every asset name (the builds
and their `cudart` companions) that any supported host would pick from that
release of the selected repo: macOS arm64 and x64; Linux x64 and arm64 (CPU,
Vulkan), s390x (CPU), x64 ROCm, CUDA 12 and 13 on x64 and CUDA 13 on arm64 (DGX Spark);
Windows x64 and arm64 (CPU, Vulkan), CUDA 12 and 13 on x64, CUDA 13 on arm64,
ROCm on x64 and OpenCL (Adreno) on arm64. A mirror job copies exactly that
list. With `--json` it prints `{"repo", "release", "tag", "assets",
"missing"}`: `release` is the GitHub tag, `tag` the build tag, and `missing`
the hosts (`linux-arm64-vulkan`; `<host>/companion` for a missing `cudart`
bundle) the release has no asset for, which upstream does not publish in every
release. Each also gets a note on stderr. The command fails only when no asset
matched at all.

Under WSL2 install the CUDA *toolkit* only, never the Linux driver (the
`cuda` or `cuda-drivers` packages): the Windows driver supplies `libcuda`,
and a native NVIDIA driver in the distro puts its own `libnvidia-*` libraries
ahead of it, so `llama-server` crashes with a segmentation fault as it starts.

Context length, parallel slots, flash attention, KV-cache type and GPU
split are environment variables; see [configuration.md](configuration.md).
`LLMMAN_LLAMA_ARGS` appends anything else (`--slot-prompt-similarity
0.5`) to the `llama-server` command line, local or in a container,
except `--port` and `--host`, which llmman sets itself.

### When llama-server does not start

`bin` runs `llama-server --version` before settling on a download. A model
that fails to load reports how `llama-server` exited, decoded where it can
be (`exit code 0xC0E90002 (blocked by Windows Code Integrity: ...)`,
`killed by signal 4 (SIGILL: ...)`), on stderr, which is `serve.log` for the
background daemon. A failed check is not remembered: the download stays and
is checked again on the next start.

#### Windows: Smart App Control

llama.cpp does not sign its Windows builds, and **Smart App Control**
(Windows 11) decides whether to run an unsigned file from its cloud
reputation. Whether `llama-server.exe` starts therefore depends on the
build, not on how it was downloaded. llmman already downloads without the
Mark of the Web, like Scoop, and verifies each archive's size and SHA-256;
neither helps. On one machine, `b11146`, `b11160`, `b12182` and `b12360`
were blocked and `b11429` and `b12375` ran. A block shows as `0xC0E90002`
or "An Application Control policy has blocked this file", and as an event in
Event Viewer > Applications and Services Logs > Microsoft > Windows >
CodeIntegrity > Operational.

Only a signed build would be reliable. Meanwhile:

- `--runtime auto` falls back to a `llama-server` on `PATH`
  (`winget install llama.cpp` installs one).
- Another `--llama-cpp-version` may run, since reputation is per build.
- Turning Smart App Control off (Windows Security > App & browser control)
  works, but is one-way: Windows will not turn it back on without a reset.

### In a container

On Linux, `--runtime docker` (or `podman`) runs `llama-server` from the
`ghcr.io/ggml-org/llama.cpp` image instead, picking the
`server-cuda`/`server-cuda13`/`server-rocm`/`server-vulkan`/`server` tag
for the host, suffixed with the pinned release.
`CUDA_VISIBLE_DEVICES` and friends are forwarded into the container.

The container is a sibling of the daemon, not part of its cgroup, so a
CPU limit on `llmman serve` is forwarded: when one binds (cgroup quota or
affinity mask), the container gets `--cpus <n>`. `llama-server` always gets
`--threads <n>`: half the CPUs the daemon can use above 8, else all of them
(a quota alone would leave it autodetecting a thread per host core and
throttling). No limit, no `--cpus`. An explicit `LLAMA_ARG_THREADS` still
wins. vLLM containers get the same `--cpus`.

Each of those images is also published with llmman in it, as
`docker.io/ai/llmman:<tag>` (`latest` is `server`) and `<tag>-<llmman
version>`, built from [`packaging/Dockerfile`](../packaging/Dockerfile) on
every release against the llama.cpp build CI tests. Same entrypoint and GPU
flags as upstream, plus `/usr/local/bin/llmman`. `LLMMAN_HOST` is preset to
`0.0.0.0:17434` (a loopback bind inside a container is unreachable even with
`-p`), so the daemon requires `LLMMAN_API_KEYS` or `LLMMAN_AUTH=off`
([configuration.md](configuration.md#authentication)); publish the port on
the host's loopback to keep it local. The store is `/root/.local/share/llmman`:

```sh
docker run -p 127.0.0.1:17434:17434 -e LLMMAN_API_KEYS=<key> \
  -v llmman:/root/.local/share/llmman --gpus all \
  --entrypoint llmman ai/llmman:server-cuda serve
```

To upgrade, pull the image and recreate the container with the same options and
environment: `docker restart` reuses the old image.

## vLLM

Safetensors models are served by a separately installed `vllm` unless
`LLMMAN_SAFETENSORS_ENGINE` picks [SGLang](#sglang), or the host is a
Mac (see [MLX](#mlx-macos)).
Plain `vllm` is CPU-only on macOS unless
[vllm-metal](https://github.com/vllm-project/vllm-metal) is installed.
`LLMMAN_CONTEXT_LENGTH` is forwarded as `--max-model-len`;
`LLMMAN_LOAD_TIMEOUT` (default 20 minutes) bounds a stalled load.
`LLMMAN_VLLM_ARGS` appends anything else (`--dtype bfloat16 --tp 2`) to
the `vllm serve` command line, local or in a container; llmman's own
`--port` and `--host` come last.

### In a container

On Linux, `--runtime docker` (or `podman`) runs `vllm serve` from a vLLM
image for a safetensors model, picked by the same GPU probe plus the
host architecture:

| Host GPU | x86_64 | aarch64 |
|----------|--------|---------|
| NVIDIA (CUDA 13) | `vllm/vllm-openai:latest-x86_64` | `vllm/vllm-openai:latest-aarch64` |
| NVIDIA (CUDA 12) | `vllm/vllm-openai:latest-x86_64-cu129` | `vllm/vllm-openai:latest-aarch64-cu129` |
| AMD (ROCm) | `rocm/vllm:latest` | not published upstream (`LLMMAN_LLM_LIBRARY=cpu` for the CPU image) |
| Vulkan-only or none | `vllm/vllm-openai-cpu:latest-x86_64` | `vllm/vllm-openai-cpu:latest-arm64` |

`--vllm-version <tag>` pins the release (the arch suffix is added for the
`vllm/` images; for `rocm/vllm` it is the whole tag).
`--vllm-image <ref>` (or `LLMMAN_VLLM_IMAGE`) runs a different image for
plain safetensors models, such as `dhi.io/vllm-openai:0.32`. It is used as
written, so it must suit your CUDA driver and architecture, and the
runtime must be logged in if its registry requires it. It conflicts
with `--vllm-version`; Diffusers models keep `vllm/vllm-omni`.
`llmman serve --runtime docker --pull-only <model>` pulls the image an
already-pulled model needs (without a model, the llama.cpp image).
`CUDA_VISIBLE_DEVICES` and friends plus every `VLLM_*` variable are
forwarded into the container, which runs with `--ipc=host`; the CPU image
also gets `--cap-add SYS_NICE` and `--security-opt seccomp=unconfined`
for its NUMA thread binding. Both survive the default
[hardening](#--no-hardened).

### vLLM-Omni (Diffusers pipelines)

A safetensors repository laid out as a Diffusers pipeline (a root
`model_index.json` next to `transformer/`, `vae/`, ...) is
served by [vLLM-Omni](https://github.com/vllm-project/vllm-omni): the same
`vllm` launcher with `--omni`. Plain `vllm serve` cannot load one. The
exception is a pipeline llmman runs itself (see [Qwen-Image 2.1](#qwen-image-21)).

```sh
uv pip install vllm==0.28.0 vllm-omni     # into the environment `vllm` runs from
llmman run ORG/MODEL "A robot arm cleaning a plate in a kitchen"
llmman run ORG/MODEL --video --seconds 2 "A robot arm cleaning a plate"
```

If `vllm` is a `#!/path/to/python` script whose Python cannot import
`vllm_omni`, the load fails up front with a message saying so; otherwise
vLLM itself reports `unrecognized arguments: --omni`. The model answers
`/v1/images/generations` and `/v1/videos`, in llama-server's dialect
(`width`/`height`/`steps`/`cfg_scale`, streamed `image_generation.*`
events, a video job with a `content_url`) and vLLM-Omni's own (`size`,
`num_inference_steps`, `guidance_scale`, `num_frames`, `extra_params`);
unsent fields are left to the model's defaults. There is no
`/v1/audio/speech` for these models.

The server is started with `--no-guardrails`; `LLMMAN_VLLM_OMNI_GUARDRAILS=1`
leaves the pipeline's safety guardrails on (they may need extra packages
and gated weights). `LLMMAN_LOAD_TIMEOUT` is also passed as `--init-timeout`.

With a container runtime, the image is `vllm/vllm-omni:latest-x86_64` or
`latest-aarch64` (CUDA only; `--vllm-version` pins vLLM-Omni's release,
e.g. `v0.28.0`). `--pull-only <model>` picks it for a pulled Diffusers model.

### Qwen-Image 2.1

`QwenImage21Pipeline` repositories (`docker.io/ai/qwen-image-2.1`,
`docker.io/ai/qwen-image-2.1-turbo`, `Qwen/Qwen-Image-2.1`,
`Qwen/Qwen-Image-2.1-Turbo`) run in llmman on the same ggml libraries,
straight from their bf16 safetensors, and so do the transformer GGUFs
(`ai/qwen-image-2.1:q8_0`, `ai/qwen-image-2.1-turbo:q8_0` and the other
quants). Their pull adds the VAE, the Qwen3-VL-8B text encoder and its vision
tower:

```sh
llmman run qwen-image-2.1 "A manatee in a sunlit lagoon"
llmman run qwen-image-2.1-turbo:q8_0 "A manatee in a sunlit lagoon"
```

1024x1024 RGBA PNGs; 40 steps, or Turbo's own 8. The GGUFs also edit: pass
reference images as `images` on `/v1/images/generations`, or with `--image`
on `llmman run` (they are fitted to the output's area). The text encoder and
the transformer load on first use and take turns when both do not fit.

### FLUX.2 [klein]

FLUX.2 [klein] 4B and 9B GGUFs (`docker.io/ai/flux.2-klein`: `4b`, `9b-q8_0`,
`9b-base`, ...) run in llmman on the same ggml libraries. The pull adds the
FLUX.2 VAE and the Qwen3 text encoder (Qwen3-4B for 4B, Qwen3-8B for 9B):

```sh
llmman run flux.2-klein:9b-q8_0 "A manatee in a sunlit lagoon"
```

Text to image and editing: pass up to 8 reference images (PNG or JPEG, base64
or data URLs) as `images` on `/v1/images/generations`, or with `--image` on
`llmman run`. The distilled models
default to 4 steps without CFG, the base models to 50 steps at CFG 4. Up to
2048x2048; reference images are scaled to about the output's area, at most
about 1024x1024 (their sides are rounded to multiples of 16).

### Seeds

The ggml image models (Z-Image, FLUX.2, Qwen-Image 2.1) draw their starting
noise, sigmas and reference image sizes the way stable-diffusion.cpp's
server does, so a seed gives the same image in both.

### `vllm serve` from llmman's store

The inverse: the [`vllm-llmman`](https://pypi.org/project/vllm-llmman/)
plugin lets `vllm serve oci://<reference>` pull a CNCF ModelPack image
from any OCI registry, via `llmman` (`LLMMAN_BIN` if it is not on
`PATH`). See [vllm-plugin/README.md](../vllm-plugin/README.md).

## SGLang

`LLMMAN_SAFETENSORS_ENGINE=sglang` sends safetensors models to
[SGLang](https://github.com/sgl-project/sglang) instead of `vllm`
(`uv pip install sglang` puts its `sglang` console script on `PATH`):

```sh
LLMMAN_SAFETENSORS_ENGINE=sglang llmman serve
llmman run Qwen/Qwen3-0.6B "hello"
```

llmman runs `sglang serve --model-path <dir> --served-model-name <ref>`
on the model's directory; `LLMMAN_CONTEXT_LENGTH` is forwarded as
`--context-length` and `LLMMAN_LOAD_TIMEOUT` bounds the load as for
vLLM. `LLMMAN_SGLANG_ARGS` appends anything else (`--disable-cuda-graph
--tp 2`); llmman's own `--port` and `--host` come last. Which
device SGLang uses is its own autodetection and environment, which a
local child inherits: `SGLANG_USE_CPU_ENGINE=1` for its CPU engine
(Linux; x86_64 needs AVX-512), `SGLANG_USE_MLX=1` for its MLX runtime on
Apple Silicon. `llmman ps` shows `sglang (local)`.

`LLMMAN_SAFETENSORS_ENGINE=vllm` is the other explicit choice — `vllm`
even where `mlx_lm.server` would otherwise be preferred; unset leaves
the choice to llmman as before.

### In a container

With `--runtime docker` (or `podman`) and `LLMMAN_SAFETENSORS_ENGINE=sglang`,
`python3 -m sglang.launch_server` runs from the `lmsysorg/sglang` image
(multi-arch, no arch suffix), picked by the same GPU probe:

| Host GPU | Image |
|----------|-------|
| NVIDIA (CUDA 13) | `lmsysorg/sglang:latest` |
| NVIDIA (CUDA 12) | `lmsysorg/sglang:latest-cu129` (upstream's last CUDA 12 lane is `v0.5.19`) |
| AMD (ROCm) | no floating tag upstream: `--sglang-version` must be the whole tag for your GPU family, e.g. `v0.5.19-rocm700-mi30x` (x86_64 only) |
| none | not offered: the `-xeon` CPU images need Intel AMX and launch flags llmman does not pass |

`--sglang-version <tag>` pins the release (`-cu129` is added for CUDA 12).
`llmman serve --runtime docker --pull-only <model>` pulls it for a pulled
safetensors model when the variable is set. `CUDA_VISIBLE_DEVICES` and
friends plus every `SGLANG_*` variable are forwarded into the container,
which runs with `--ipc=host` like vLLM's, hardened by
[default](#--no-hardened) too.

## ds4

With [ds4](https://github.com/antirez/ds4)'s `ds4-server` on `PATH`,
DeepSeek V4.1 GGUFs (`general.architecture` `deepseek41`) go to it
instead of llama-server. DeepSeek V4 (`deepseek4`) stays on llama-server,
which loads llama.cpp's own V4 GGUFs; ds4 loads only the ones it
publishes. `LLMMAN_GGUF_ENGINE=ds4` sends every GGUF to ds4-server, and
`LLMMAN_GGUF_ENGINE=llama-server` none.
ds4 is a native engine for DeepSeek V4 Flash and a few other
models on Metal, CUDA and ROCm. It is not a general GGUF runner: it loads
only the GGUFs the ds4 project publishes. ds4 has no release binaries.
Build it with the `make` target for your GPU, then put `ds4-server` on
`PATH`. A symlink into the checkout works:

```sh
git clone https://github.com/antirez/ds4 && cd ds4 && make
ln -s "$PWD/ds4-server" ~/.local/bin/ds4-server
LLMMAN_GGUF_ENGINE=ds4 llmman serve
llmman run hf.co/antirez/qwen3.8-flash-next-gguf:Q2 "hello"
```

`llmman pull` skips files with `imatrix` in their name, which includes
the DeepSeek V4 Flash builds ds4 recommends. Download one with ds4's
`./download_model.sh ds4f-q2`, move the file into a directory of its own,
and package it with `llmman build -t ds4f:q2 <dir>` (add `--raw` to store
the file without a tar wrapper).

llmman runs `ds4-server -m <gguf> --chdir <dir> ... --port <port> --host
127.0.0.1`, where `<dir>` is the directory of the binary `PATH`'s
`ds4-server` resolves to; ds4 reads its Metal kernel sources relative to
it. For a `ds4-server` copied out of the
checkout, name the checkout with `LLMMAN_DS4_ARGS="--chdir
/path/to/ds4"` (the last `--chdir` wins). Embedding and decision models
stay on llama-server, since ds4 serves neither. A model's mmproj is
passed as `--vision`. `LLMMAN_CONTEXT_LENGTH` is forwarded as `--ctx` under the
same rule as vLLM's; unset, ds4 uses its own default (32768).
`LLMMAN_DS4_ARGS` appends anything else, such as `--ssd-streaming` for a
model larger than memory, or `--batched-session 4`; llmman's own `--port`
and `--host 127.0.0.1` come last. ds4 has no container image, so it runs
from `PATH` under every `--runtime`. A failed load is not retried with a
smaller context. `llmman ps` shows `ds4 (local)`.

## MLX (macOS)

On macOS, `mlx_lm.server` is preferred over `vllm` for safetensors when
`LLMMAN_SAFETENSORS_ENGINE` is unset: Metal-accelerated (every Mac is
assumed to have Metal), no vLLM dependency, more model families than
vllm-metal. `LLMMAN_CONTEXT_LENGTH` is not forwarded and `/v1/embeddings`
is unsupported.

Nothing needs installing first. `llmman serve` installs its own
`mlx_lm.server` at startup, before it starts listening — the same way it
fetches `llama-server` — with its own [`uv`](https://github.com/astral-sh/uv)
(the repo-root `UV_RELEASE` pin, under `~/.local/share/llmman/uv/<version>/`).
`uv` installs the `mlx-lm` in `MLX_LM_RELEASE` on a uv-managed CPython at
the `PYTHON_RELEASE` pin — never your own Python; a version `mlx`, `vllm`
and `sglang` all publish wheels for — under
`~/.local/share/llmman/mlx-lm/<mlx-lm>-py<python>/` (`python/` and
`venv/`). `--runtime` applies as it does to `llama-server`: `bin` runs
only this install, `path` only the `mlx_lm.server` on `PATH`, `auto`
(the default) this install with `PATH` as the fallback if it fails.

`llmman serve --pull-only` does the same install with its progress on
your terminal, then exits. A `llmman run` or `launch` that starts the
daemon shows what it is fetching while it waits. If the install fails,
the daemon starts anyway and the first safetensors load retries it.
`LLMMAN_MLX_LM_VERSION=<version>` overrides the `mlx-lm` pin.
`LLMMAN_SAFETENSORS_ENGINE=vllm` skips MLX (and the install).

## Registry transport

Registry access goes through a Go shim compiled into the binary, with
two implementations behind Cargo features. Building needs Rust and Go
1.22+.

**Docker (default)**, via
[containerd](https://github.com/containerd/containerd)'s resolver:

```
cargo build --release
```

**Podman**, via
[container-libs](https://github.com/podman-container-tools/container-libs):

```
cargo build --release --no-default-features --features podman
```
