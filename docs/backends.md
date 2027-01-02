# Inference backends

llmman does not ship an inference engine. `llmman serve` picks one that
already exists for the model format it finds, and runs it unmodified.

| Model format | Backend | Where it comes from |
|--------------|---------|---------------------|
| GGUF | `llama-server` in a container | `--runtime docker` / `podman` (Linux only; what `auto` tries first): the `ghcr.io/ggml-org/llama.cpp:server-<backend>` image for your GPU |
| GGUF | [`llama-server`](https://github.com/ggml-org/llama.cpp) | `--runtime bin`: a prebuilt upstream release matching your OS/arch/GPU, downloaded and cached; `--runtime path`: the one on your `PATH` |
| GGUF (ds4's own) | [`ds4-server`](https://github.com/antirez/ds4) | Your `PATH`: DeepSeek V4.1 GGUFs when it is there, every GGUF with `LLMMAN_GGUF_ENGINE=ds4` |
| safetensors | `vllm` in a container | `--runtime docker` / `podman` (Linux only): the `vllm/vllm-openai`, `vllm/vllm-openai-rocm` or `vllm/vllm-openai-cpu` image for your GPU and architecture |
| safetensors | [`vllm`](https://github.com/vllm-project/vllm) | Your `PATH` (every non-container runtime) |
| safetensors in Mistral's native layout | `vllm` only | As above; see [below](#mistrals-native-layout) |
| safetensors | `sglang` in a container | `--runtime docker` / `podman` (Linux only) with `LLMMAN_SAFETENSORS_ENGINE=sglang`: the `lmsysorg/sglang` image for your GPU |
| safetensors | [`sglang`](https://github.com/sgl-project/sglang) | Your `PATH`, with `LLMMAN_SAFETENSORS_ENGINE=sglang` |
| safetensors | [`mlx_lm.server`](https://github.com/ml-explore/mlx-lm) | macOS: llmman's own `uv`-installed copy, installed when the daemon starts, or the one on your `PATH` — per `--runtime`, as for `llama-server`; preferred over `vllm` |
| GGUF diffusion (LTX-2) | llmman itself, on ggml | The `libggml`/`libllama` next to `llama-server`; see [the blog post](https://llmmanorg.github.io/blog/image-audio-and-video-generation/) |
| GGUF diffusion (FLUX.2 [klein]) | llmman itself, on ggml | The same libraries; see [below](#flux2-klein) |
| GGUF speech (Canary, multilingual Whisper) | llmman itself, on ggml (CPU) | The same libraries, see [transcriptions](api.md#openai-api-notes) |
| GGUF streaming ASR (Nemotron Speech Streaming, Nemotron 3.5 ASR Streaming) | llmman itself, on ggml | The same libraries (GPU when there is one, `LLMMAN_ASR_CPU=1` for the CPU); see [below](#nemotron-streaming-asr) |
| GGUF speech-LM (Nemotron 3.5 Transcribe) | llmman itself: its audio encoder on ggml, the decoder in `libllama` | The same libraries; see [below](#nemotron-transcribe) |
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

A Canary or Whisper speech model resolves `auto` on its own, on its first load. Its
worker computes on the CPU and runs the CPU llama.cpp image, so a
container engine "works" for it without the NVIDIA Container Toolkit; under
`auto` the CPU image still has to start, or the engine is skipped. The
order is the same (`docker`, `podman`, `bin`, `path`), the answer is kept
for later speech loads, and the general answer for every other model is
untouched: a host whose GPU probe skipped containers for llama-server
still runs its speech worker in one. `--pull-only` with either model
warms the CPU image under this rule, once the general answer picked a
container engine. An explicit `--runtime` applies to both as written.

Everything llmman installs for itself — llama.cpp, `uv`, `mlx-lm` — has
one shape on disk: `~/.local/share/llmman/<tool>/<version>/`, a
`.llmman-complete` sentinel written last (without it the directory is
rebuilt), one installer at a time across processes (`<tool>/.lock`), and
earlier versions deleted once a new one completes. The pins are the
repo-root `LLAMA_CPP_RELEASE`, `UV_RELEASE`, `MLX_LM_RELEASE` and
`PYTHON_RELEASE` files, which CI tests against, and `VLLM_RELEASE` for the
[vLLM images](#in-a-container). Renovate bumps `VLLM_RELEASE` for each stable
vLLM release, and `LLAMA_CPP_RELEASE` for each new llama.cpp major release (v1.1.0, v2.0.0, ...)
to its `server` image tag, from which `packaging/llama-build.sh` finds the
`b<N>` build with the binaries; the others are by hand. When a model needs
support that no numbered release has yet, the pin is a daily `b<N>` build,
which names both the image and the binaries, and Renovate still proposes the
next numbered release.

An image that cannot be pulled, offline for example, but is already on the
machine is used as it is, and the pull is not retried.
The default image is pinned by digest, which `podman load` and, without the
containerd image store, `docker load` do not keep. For an image loaded that
way, name its release: `--llama-cpp-version <tag>`.

If a fetch fails otherwise, the daemon still starts: the failure is a warning,
and the first model load that needs llama.cpp retries it and, failing
again, reports that to the request. Nothing remembers the failure. A
safetensors model under `bin` or `path` needs no llama.cpp and loads
regardless. `mlx-lm` is the same: a failed install is a warning, retried
by the first safetensors load. Only `--pull-only` treats a failed fetch
as an error.

Stopping the daemon (SIGINT or SIGTERM) during this setup also ends the
commands it started for it, such as an image pull.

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

LTX-2 and Nemotron 3.5 Transcribe call `libllama` directly and need `b13733`
or later; with an older build, also one from `--runtime path`, they fail to
load with a layout error.

A model whose architecture the pinned llama-server does not recognise fails
its load with a `500` that names that architecture, instead of the server's
log.

For `bin`, llmman probes for CUDA, ROCm, OpenCL (Windows ARM64 Adreno only),
Vulkan or Metal (in that order) and downloads the matching prebuilt asset from
llama.cpp's GitHub releases. `LLMMAN_LLM_LIBRARY` overrides the probe; `LLMMAN_DEBUG=1`
shows what it found. On Linux and Windows an NVIDIA host gets the CUDA 13
build, or CUDA 12 for a CUDA 12 driver, together with the matching `cudart`
runtime libraries. The Linux CUDA builds need glibc 2.38, and arm64 has CUDA
13 only; a host that does not fit gets the CPU build. llama.cpp has published
no Linux ROCm build since `b13487`, so with the pinned release a Linux ROCm
host gets the Vulkan build, which runs on the CPU without a Vulkan loader
(`libvulkan.so.1`) and driver; `--runtime docker` still has ROCm. `llmman
gpu-discover` prints what the probe chose.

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
A mirror in a private repository works with a `GITHUB_TOKEN` or `GH_TOKEN` that
can read it: llmman then fetches each asset, and a pointer release's
`nightly-tag.txt`, through `api.github.com`, the only host the token is sent to.

`llmman llama-cpp-assets [--llama-cpp-version V] [--json]` resolves the pin
as `serve` does and prints the build tag, then every asset name (the builds
and their `cudart` companions) that any supported host would pick from that
release of the selected repo: macOS arm64 and x64; Linux x64 and arm64 (CPU,
Vulkan), s390x (CPU), x64 ROCm, CUDA 12 and 13 on x64 and CUDA 13 on arm64 (DGX Spark);
Windows x64 and arm64 (CPU, Vulkan), CUDA 12 and 13 on x64, CUDA 13 on arm64,
ROCm on x64 and OpenCL (Adreno) on arm64. In a release without a Linux ROCm
build, that host picks the Vulkan one. A mirror job copies exactly that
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
wins. A per-request Ollama `options.num_thread` is forwarded as `--threads`
unchanged and logs a daemon warning when it exceeds the daemon's CPU limit.
vLLM containers get the same `--cpus`.

Every backend container (llama.cpp, vLLM, SGLang, the media and speech
workers) is started under a name of the form `llmman-<pid>-<n>-<id>`, and
llmman stops and removes it by that name whenever its model is unloaded:
evicted by `LLMMAN_MAX_LOADED_MODELS`, expired by `keep_alive`, `llmman
stop`, or a failed start, and when the daemon exits on SIGINT or SIGTERM.
An eviction, `llmman stop` and an expired `keep_alive` wait for the
container to be gone before they finish, so the next model loads into
free memory. Stopping sends SIGTERM to the engine and kills it after 10
seconds. A daemon that is killed with SIGKILL cannot do this; remove its
containers with `docker rm -f`.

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
A model whose `config.json` has `"is_causal": false` gets
`--no-enable-chunked-prefill`: it reads its prompt in one step.

### Several requests at once

For a text model with an 8,192-token context, this lets vLLM schedule
up to eight sequences per iteration.

```sh
LLMMAN_SAFETENSORS_ENGINE=vllm LLMMAN_CONTEXT_LENGTH=8192 \
LLMMAN_VLLM_ARGS='--max-num-seqs 8 --enable-prompt-tokens-details' llmman serve
```

`--max-num-seqs` caps the batch. `LLMMAN_CONTEXT_LENGTH` limits the
prompt and reply together for each request. A smaller limit can leave
room for more requests. `LLMMAN_NUM_PARALLEL` applies only to llama-server.

Set `--gpu-memory-utilization` in `LLMMAN_VLLM_ARGS` to limit this
instance's share of GPU memory (see [free memory at startup](#vllm-fails-with-free-memory-on-device--is-less-than-desired-gpu-memory-utilization)).
If you also set `--kv-cache-memory-bytes`, that value takes precedence
when vLLM sizes the KV cache.

vLLM reuses common prompt prefixes by default. To leave earlier hits out
of the count, run `start=$(date -u +%Y-%m-%dT%H:%M:%SZ)` on the daemon
host. Send the same long prompt twice to the same loaded model, then run
`llmman usage --since "$start"` in that shell. Check that the model's row
shows `2` under `REQUESTS`.

`--enable-prompt-tokens-details` only reports hits. Without it, `CACHED`
can show zero even on a hit. If prefix caching is disabled, the two
requests add no cached tokens even with reporting on.

### In a container

On Linux, `--runtime docker` (or `podman`) runs `vllm serve` from a vLLM
image for a safetensors model, picked by the same GPU probe plus the
host architecture:

| Host GPU | x86_64 | aarch64 |
|----------|--------|---------|
| NVIDIA (CUDA 13) | `vllm/vllm-openai:<release>-x86_64` | `vllm/vllm-openai:<release>-aarch64` |
| NVIDIA (CUDA 12) | `vllm/vllm-openai:latest-x86_64-cu129` | `vllm/vllm-openai:latest-aarch64-cu129` |
| AMD (ROCm) | `vllm/vllm-openai-rocm:<release>` | not published upstream (`LLMMAN_LLM_LIBRARY=cpu` for the CPU image) |
| Vulkan-only or none | `vllm/vllm-openai-cpu:<release>-x86_64` | `vllm/vllm-openai-cpu:<release>-arm64` |

`<release>` is the repo-root `VLLM_RELEASE` pin, so a new llmman brings its
vLLM. There is no CUDA 12 image after v0.32.0, so that one keeps `latest`.
`--vllm-version <tag>` runs another release (`v0.35.0`, or `latest`); the arch
suffix is added. A `rocm/vllm` image goes through `--vllm-image` with its whole
tag. The ROCm image needs Docker 23 or newer to pull.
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

#### vLLM fails with "Free memory on device ... is less than desired GPU memory utilization"

On a machine whose GPU shares memory with system RAM (an NVIDIA DGX
Spark, for example), vLLM's default `--gpu-memory-utilization` can ask for
more than is free, and every load then fails with:

```
ValueError: Free memory on device cuda:0 (111.64/121.89 GiB) on startup is less than desired GPU memory utilization (0.92, 112.14 GiB)
```

Lower it by starting the daemon with
`LLMMAN_VLLM_ARGS='--gpu-memory-utilization 0.5'`.

### Mistral's native layout

Some publishers release a model in Mistral's own checkpoint layout, not the
Hugging Face one. llmman knows it by its files: a root `params.json`,
consolidated weights (`consolidated.safetensors`, or `consolidated-00001-of-00004.safetensors`
and its siblings) and no `config.json`. Only the files matter, not the model,
publisher or source (torrent, Hugging Face, registry or local directory). A model
with a `config.json` is an ordinary safetensors model, whatever else it ships.

Only vLLM loads this layout. llmman starts it with
`--tokenizer-mode mistral --config-format mistral --load-format mistral`.
When `params.json` has an `mtp` block with a `depth` N, it also adds
`--speculative-config '{"method":"mtp","num_speculative_tokens":N}'`.

llmman does not pass vLLM's tool-call or reasoning parsers for this layout. On
vLLM 0.33.0 with `mistral_common` 1.13.0, `--enable-auto-tool-choice --tool-call-parser mistral`
and `--reasoning-parser mistral` each make every chat request fail with a 400. To
turn tool calling on for a vLLM build where it works, set
`LLMMAN_VLLM_ARGS='--enable-auto-tool-choice --tool-call-parser mistral'`
(and `--reasoning-parser mistral` for a model that thinks).

llmman passes no `--max-model-len` unless you set `LLMMAN_CONTEXT_LENGTH`, as
for every model. It passes no `--quantization`: vLLM reads it from
`params.json`. It sets no sampling defaults: the files carry none, so
send them with the request. `llmman show` reads `params.json` the way it reads a
`config.json`.

```sh
llmman pull 'magnet:?xt=urn:btih:<info hash>&dn=example-model'
llmman run torrent://<info hash>/example-model "hello"
```

SGLang cannot load this layout: with `LLMMAN_SAFETENSORS_ENGINE=sglang`, llmman
refuses the model before it starts anything. On macOS the model goes to `vllm`,
not to `mlx_lm.server`, which cannot load it either. `--vllm-image`,
`--vllm-version` and `LLMMAN_VLLM_ARGS` (which comes last, so it wins) apply as
usual.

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

### Nemotron streaming ASR

`nvidia/nemotron-speech-streaming-en-0.6b` (English) and
`nvidia/nemotron-3.5-asr-streaming-0.6b` (40 language-locales, conditioned on a
language-ID prompt) are 0.6B cache-aware FastConformer encoders with an RNN-T decoder.
Their repositories ship a `q8_0.gguf` next to the safetensors and `.nemo` files, written
by NeMo-Speech.cpp's converter (`general.architecture` is `asr`, `asr.head_type` `rnnt`,
`asr.encoder.cache_supported` true). llmman runs them itself on `libggml`: front end,
encoder, prediction and joint networks, greedy decoding and tokenizer are Rust in this
repository. No NeMo-Speech.cpp code or binary is used.

`llmman pull hf.co/nvidia/nemotron-speech-streaming-en-0.6b` (700 MB) and
`llmman pull hf.co/nvidia/nemotron-3.5-asr-streaming-0.6b` (742 MB) store the GGUF as the
repository's one model (the 2.5 GB safetensors and the `.nemo` archive are not fetched:
the usual GGUF pull selection). A model is recognised by its GGUF header, never its name:
the `asr` architecture with an RNN-T head over a cache-aware encoder is a speech model
(`/api/show` reports `audio`; chat, completion and embeddings get a `400`, as for
Canary). Parakeet CTC and TDT files share the architecture name and are not claimed.
`LLMMAN_ASR_CPU=1` keeps the worker off the GPU.

A repository of such a checkpoint (`model_type` `nemotron_asr_streaming` or
`nemotron3_5_asr` in its `config.json`, with a `.nemo` archive) that has **no** GGUF is
refused by `pull` and `transfer` before any weights are fetched. The error names the way
out: NVIDIA's GGUF repositories above, or NeMo-Speech.cpp's converter,

```
python3 convert_model.py nvidia/nemotron-3.5-asr-streaming-0.6b --outfile model.gguf --outtype q8_0
mkdir ctx && mv model.gguf ctx/ && llmman build -t local/nemotron-asr:q8 --raw ctx
```

The model is then `local/nemotron-asr:q8` (stored as `hf.co/local/nemotron-asr:q8`). A GGUF
built this way from NVIDIA's q8_0 file transcribed the test clip as the pulled one does.
The converter itself (Python with NeMo's dependencies) was not run here: NVIDIA's q8_0
files are its output. `--outtype f16` and `bf16` are also read; any linear-layer type of
the CPU `mul_mat` works.

The community `cstr/nemotron-3.5-asr-streaming-0.6b-GGUF` is the same weights in a
different layout (`general.architecture` is `nemotron` with `nemotron.n_mels`, other
tensor names: `encoder.layers.N.attn.q`, `decoder.lstm.0.w_ih`, ...), not
NeMo-Speech.cpp's converter output. It is never fetched on behalf of another repository;
pulled by name it is stored, then refused with a `400` that names NVIDIA's GGUF.

How it runs:

- Front end: NeMo's log-mel (128 bins, 25 ms window, 10 ms hop, no normalisation), then a
  causal 8x convolutional subsampler.
- Encoder: 24 FastConformer layers with relative-position attention over the last `L`
  frames (70 English, 56 multilingual) and a chunk of `1 + R` frames of 80 ms. The keys
  and values of the last `L` frames and the last 8 inputs of every depthwise convolution
  are carried from chunk to chunk; a chunk's frames see their whole chunk (the lookahead)
  and every cached frame.
- Right context `R` (as the model cards list): 0, 1, 6, 13 = 80, 160, 560, 1120 ms; the
  multilingual model also has 3 = 320 ms.
- The multilingual model fuses a one-hot of the language prompt into each frame before the
  joint network.
- Decoder: a two-layer LSTM prediction network and a joint network over the vocabulary
  (1,024 pieces; 13,087 multilingual) do NeMo's greedy frame-synchronous decoding, at most
  ten symbols per frame.
- A file is read the same way, in 1120 ms chunks (`chunk_ms` changes that): streaming and
  offline recognition are one code path. The end of a stream is padded with zero features
  for one more chunk of lookahead, as NeMo's streaming buffer does.
- Languages: the multilingual model's 121 prompt keys (40 language-locales, among them
  `en-US`, `es-ES`, `fr-FR`, `de-DE`, `ja-JP`, `zh-CN`, `ru-RU`). The cards call 32 of them
  transcription-ready and the rest "adaptation-ready" (they need fine-tuning).

Measured with the q8_0 files:

- Harvard sentences list 1 (33.6 s and 100.9 s clips), WER at 1120 ms: 3.7% / 3.7%
  English model, 2.5% / 3.7% multilingual. At 160 ms: 2.5% / 2.5%.
- FLEURS, 4 clips each in German, French, Spanish, Italian, Russian and Japanese with
  `auto`: WER 3.2%, 14%, 4.3%, 6.7%, 4.8% (German to Russian) and CER 12.4% (Japanese).
  Tags correct for 4 of 4 German, Spanish, Italian and Russian clips, none wrong.
- GB10: one hour of audio (3530 s) takes 58 s (61x real time; 1.3 GB of memory, 1.2 GB of
  GPU memory), WER 3.1%. A 33.6 s file takes 0.6 s.
- `/v1/realtime` at real-time pace: a chunk's text arrives about 20 ms (Spark), 35 ms
  (Windows, CUDA or CPU) or 70 to 110 ms (Mac, debug build) after the audio it needs.
  Final transcripts agree with the offline ones to 0 to 2 words of 81 (4 at 320 ms).
- Worker memory stays under 1 GB on a Mac (Metal or CPU) and on Windows (CUDA or CPU).

Not done:

- batching of several streams in one step (each takes a turn at the model);
- word times from a forced alignment (the times are emission times);
- punctuation or text normalisation beyond what the model writes;
- Parakeet CTC and TDT models;
- a container image for the worker: it runs on the host, like the Nemotron Transcribe
  worker. The container arm exists as for the other speech models and was not run.

### Nemotron Transcribe

`hf.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF` is a speech-LM: an audio
encoder (GGUF architecture `pee`) feeds one embedding per 80 ms into the prompt of a
Nemotron-H mixture-of-experts decoder (`nemotron_h_moe`), which writes the transcript.
llama.cpp's own server cannot load the encoder, so llmman runs it itself: the encoder is
Rust on `libggml`, the decoder runs in `libllama` fed those embeddings, both from the
llama.cpp release `llama-server` comes from. A GPU build uses the GPU; the CPU build
works, slowly.

`llmman pull hf.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF` stores three
files as one model:

- the `IQ4_NL` decoder (20.4 GB);
- the `...-Encoder-F16.gguf` every decoder of the repository shares (1.7 GB; it also holds
  the speaker branch and the CTC timestamp head);
- the optional `...-DFlash2-BF16.gguf` draft model (1.1 GB).

An explicit tag picks another decoder (`:NVFP4`, 22.8 GB, for Blackwell GPUs) and stores
the same encoder and draft. The draft is a sidecar: if the repository has none, or its
download fails, the model is stored without it and everything else works unchanged.
`llmman resolve` prints the paths (`path`, `audio_encoder`, `speculative_draft`). A model
with this encoder is a speech model: `/api/show` reports `audio`; chat, completion and
embedding requests get a `400`, as for Canary.

It answers `POST /v1/audio/transcriptions`, `/v1/audio/translations` and the
[`/v1/realtime`](api.md) WebSocket with the Canary worker's errors (`400`, `413`, `415`)
and fields beyond Canary's, listed in [the API](api.md). Behaviour:

- Audio goes in whole and the worker windows it. The daemon relays the worker's `413`
  (the worker reads the rest of a refused body first, so the connection is not reset
  under the proxy).
- `prompt` works as NeMo-Speech.cpp's `--instruction`; it is not OpenAI's "text to
  continue from". "Transcribe with punctuation and capitalization. Context terms: CUDA,
  NVLink." fixed "park" for "parked" on the test clip; "Transcribe word for word without
  punctuation." drops punctuation. `<spk:N>`, `<ev:...>` and `<sty:...>` tags are allowed.
  A blank prompt is no prompt: the output is the default's, byte for byte.
- `language`: an empty or unknown value adds nothing and the model works the language out
  (`en`, `fr`, `de_DE`, ... are listed ones).
- Translation: the model translates by prompt ("Translate the audio into German."); the
  route is the same worker with that instruction.
- Speakers: `diarization=true` sends the served speaker instruction (lowercase, no
  punctuation, numbers as spoken, as NeMo-Speech.cpp's `--diarize` does). The labelling is
  the speech-LM's own: audio over 40 s is encoded in windows of 40 s with 4 s of context on
  each side, and the encoder's speaker branch sees each window alone (NeMo's streaming
  speaker cache is not run). A speaker's identity is not carried across windows of a long
  recording, so a voice can land in another speaker column; only the speaker labels depend
  on that. No separate diarization model is used.
- Timestamps (`verbose_json`, `srt`, `vtt`): the encoder file's CTC head (a 2-layer
  Transformer over the encoder's states, 40 ms frames, a 23,862-piece SentencePiece BPE
  vocabulary) gives the probability of every piece per frame. The transcript is tokenized
  with that vocabulary and forced through the frames (max-sum CTC path, banded between the
  unique token trigrams the head's greedy output shares with the transcript, as NeMo's
  alignment does). A word starts at its first token and ends 150 ms after its last
  non-punctuation token (the head places a token where its sound begins), never after the
  next word. Against an energy voice-activity estimate of the Harvard-sentences clips,
  sentence starts are within 150 ms (mean -21 ms) and ends within 340 ms (mean -52 ms). A
  51-minute file aligns in 14 s. A transcript with no unique token trigram (the same
  minute repeated for an hour) can fail to align: the text then comes back without times.
  Chinese, Japanese and Thai are timed per whitespace-delimited run, not per character.
- Silence, noise and tones give an empty `text` without running the decoder.
- Repeat guard: a decode that falls into a token cycle (a phrase four times, 32 equal
  tokens) is cut after one copy. One that replays its own output after writing more than
  3.5 tokens per second of audio is stopped. When it ended at that or at the token budget,
  the CTC head's word count of the audio trims what ran on past it (a plain transcription
  only: not a translation or a request with its own `prompt`). Such a reply carries
  `x-llmman-decode-stop`. Speech that really repeats (a chorus, an announcement) is not
  cut before the audio is used up.
- Draft model: with the draft stored, the decoder runs speculative decoding through
  `libllama` (the draft decodes a block of 16 positions from the decoder's own hidden
  states, the decoder checks it greedily in one batch). The transcript is the same as
  without it, byte for byte on both test clips. On the GB10 it is 2.4x faster end to end:
  the 33.6 s clip 2.4 s to 1.0 s, the 100.9 s clip 6.9 s to 2.9 s (88% and 76% of drafted
  tokens accepted). It needs a llama.cpp release with the `dflash` architecture (the
  pinned one has it) and is skipped, with a log line, when the draft cannot be paired. A
  draft that fails while decoding is dropped and the request is decoded again without it.
- Concurrency: one request runs at a time through the model; eight are held (one running,
  seven waiting, in order). On the GB10, four and eight parallel clients get the serial
  outputs back unchanged, at the serial throughput (about one 33.6 s request per second).
  Requests are not batched into one `libllama` batch: eight plain sequences decode at 167
  tokens/s against 52 for one, but the draft model already gives a single sequence 124 to
  130, so batching would pay only beyond eight clients.
- Realtime: the worker re-decodes the buffered utterance as audio arrives. Streamed at
  real-time pace through the daemon, finals arrive 0.4 s (0.6 s at most) after the
  commit, 0.7 s of silence after the end of the speech with the default turn detection.
  Word error rate is 0.0% (33.6 s clip, 10 utterances) and 0.8% (100.9 s clip, 29
  utterances).
- The decoder's context is 73,728 tokens: 12.5 per second of audio plus at most 6 per
  second of transcript, so an hour fits.
- Memory: about 21 GB (GPU, or host memory where the GPU shares it) for the `IQ4_NL`
  model: decoder, encoder and a request's context. The draft adds about 1.5 GB and the CTC
  head (loaded by the first request that wants times) 0.2 GB. Without a GPU the worker
  runs on the CPU (`CUDA_VISIBLE_DEVICES=` hides it): the 33.6 s clip takes 52 s on the
  GB10's CPU cores with the same transcript.
- Under `--runtime docker` the worker runs in the GPU image the host would run a diffusion
  model in. Docker was not available to test that arm on the GB10 (its service is masked
  there); the worker's own command line inside that image's layout was tested.
- On other hardware: the Rust encoder and the CTC head ran on an 8 GB Apple M1 (Metal and
  CPU, 2.2 GB peak) and a 6 GB RTX PRO 500 laptop GPU. The 20 GB decoder did not, so the
  whole path ran on neither.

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

### Several requests at once

To let SGLang run up to eight requests at once, set
`--max-running-requests` in `LLMMAN_SGLANG_ARGS`.

```sh
LLMMAN_SAFETENSORS_ENGINE=sglang LLMMAN_CONTEXT_LENGTH=8192 \
LLMMAN_SGLANG_ARGS='--max-running-requests 8 --enable-cache-report' llmman serve
```

Each request has up to 8,192 tokens for the prompt and reply combined.
A smaller `LLMMAN_CONTEXT_LENGTH` can leave room for more requests.
`LLMMAN_NUM_PARALLEL` applies only to llama-server.

`--mem-fraction-static` sets the share of GPU memory SGLang reserves for
model weights and the KV cache. Lower it to leave room for computation.

SGLang reuses common prompt prefixes by default. `--enable-cache-report`
lets `llmman usage` show those tokens in `CACHED`.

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
