# Running offline (air-gapped)

The simplest setup uses one connected machine and one offline machine with the
same OS, CPU architecture, and GPU backend. Copy three things across: the
`llmman` binary, the inference engine, and the models. Do every download on the
connected machine before you disconnect or move anything.

## One offline machine

### 1. Copy `llmman`

On the connected machine, download the release binary for the target OS and CPU
along with `checksums.txt` from the same release (for example,
`llmman-x86_64-unknown-linux-gnu`, `llmman-aarch64-apple-darwin`, or
`llmman-x86_64-pc-windows-msvc.exe`). Copy both files to the offline machine
and verify the exact entry in `checksums.txt` (avoid `--ignore-missing`, which
exits `0` if the filename is absent).

For a Linux x86_64 target, download on the connected machine (replace
`latest/download` with `download/<tag>` to pin the same release for both
machines):

```sh
base=https://github.com/llmmanorg/llmman/releases/latest/download
curl -fLO "$base/llmman-x86_64-unknown-linux-gnu"
curl -fLO "$base/checksums.txt"
```

Then verify and install on the offline machine:

- **Linux:**
  ```sh
  grep -E '(^|[ */])llmman-x86_64-unknown-linux-gnu$' checksums.txt | sha256sum -c - && \
    chmod +x llmman-x86_64-unknown-linux-gnu && \
    sudo mkdir -p /usr/local/bin && \
    sudo mv llmman-x86_64-unknown-linux-gnu /usr/local/bin/llmman
  ```
- **macOS:**
  ```sh
  grep -E '(^|[ */])llmman-aarch64-apple-darwin$' checksums.txt | shasum -a 256 -c - && \
    chmod +x llmman-aarch64-apple-darwin && \
    sudo mkdir -p /usr/local/bin && \
    sudo mv llmman-aarch64-apple-darwin /usr/local/bin/llmman
  ```
- **Windows (PowerShell):** compare
  `(Get-FileHash .\llmman-x86_64-pc-windows-msvc.exe -Algorithm SHA256).Hash`
  case-insensitively against the matching line in `checksums.txt`, and only
  then move the binary as `llmman.exe` into a folder on `PATH`.

### 2. Copy the engine

On the connected machine, download the pinned `llama.cpp` release in the
foreground (use the same `llmman` release on both machines so the pinned
`llama.cpp` build matches):

```sh
llmman serve --runtime bin --pull-only
```

`--pull-only` fetches the build for the connected machine's detected OS, CPU,
and GPU backend (`cpu`, `vulkan`, `rocm`, `cuda-12`, `cuda-13`, `metal`, or
`opencl`).

The offline machine selects its backend independently. The simplest choice is a
connected machine with the same GPU backend. If they differ, set
`LLMMAN_LLM_LIBRARY` to the offline machine's backend both when running
`--pull-only` and when serving offline. Accepted values are case-insensitive:
`cpu`/`none`, `cuda`/`cuda12`/`cuda_v12`, `cuda13`/`cuda_v13`, `rocm`, `vulkan`,
`opencl`, and `metal`; blank or unrecognized values fall back to autodetection.
Upstream has published no Linux ROCm build since `b13487`, so a Linux `rocm`
downloads the Vulkan build with a warning, still under the `rocm` directory.

The connected Linux machine must itself be able to select that build: the CUDA
builds require glibc 2.38 or newer, and on an older host llmman prepares the CPU
build instead even when `LLMMAN_LLM_LIBRARY` is set to a CUDA value.

Engine files live under llmman's data root (`$XDG_DATA_HOME/llmman`, or
`%XDG_DATA_HOME%\llmman` on Windows, when `XDG_DATA_HOME` is an absolute path;
otherwise `~/.local/share/llmman` on Linux and macOS or `%LOCALAPPDATA%\llmman`
on Windows. `LLMMAN_MODELS` changes only the model store path, not these engine
files):

- **GGUF models (`llama.cpp`):** `<data_root>/llama.cpp/<release>/<backend>/`
  holds the extracted release and `.llmman-complete`. Copy the parent
  `<release>/` directory into `<data_root>/llama.cpp/` on the offline machine,
  creating that folder if needed. Do not transfer the raw upstream release
  archive: `--runtime bin` ignores an engine without `.llmman-complete`.
- **macOS (`mlx-lm`):** `--pull-only` on Apple Silicon also installs
  `<data_root>/uv/<version>/` and `<data_root>/mlx-lm/<mlx-lm>-py<python>/`.
  On macOS, `--runtime bin` and `auto` prepare `uv` and `mlx-lm` at startup
  before listening, even when you only serve GGUF models, so copy both alongside
  `llama.cpp/` to avoid waiting on a failed download. `mlx-lm` runs from a uv
  virtual environment whose Python paths point to where it was installed, so
  copy both to the same absolute data root on the offline machine, preserving
  symlinks (for example with `cp -a`). If home directories differ, set the same
  absolute `XDG_DATA_HOME` on both machines before preparing and serving the
  engine. If the paths must differ, use `--runtime path` with a working
  `mlx_lm.server` on `PATH` instead (and `llama-server` for GGUF). For GGUF-only
  serving, `LLMMAN_SAFETENSORS_ENGINE=vllm` also skips the MLX install.

Because `--runtime bin` does not re-hash cached engine files after verifying
`.llmman-complete` exists, and because FAT and exFAT drives drop Unix
permissions and symlinks, pack the prepared `<release>/` directory into a tar
archive and verify its digest before extracting on the offline machine (on
macOS, substitute `shasum -a 256` if `sha256sum` is not installed).

On the connected machine, from inside `<data_root>/llama.cpp/`:

```sh
tar -cf "llama-<release>.tar" "<release>"
sha256sum "llama-<release>.tar" > "llama-<release>.tar.sha256"
```

Carry `llama-<release>.tar.sha256` separately (or obtain it over a trusted
channel). On the offline machine, create `<data_root>/llama.cpp` if needed,
remove any stale `<release>/` directory inside it, then verify and extract:

```sh
sha256sum -c "llama-<release>.tar.sha256" && \
  tar -xf "llama-<release>.tar" -C "<data_root>/llama.cpp"
```

Checking the archive digest before extracting covers file contents, symlinks,
permissions, `.llmman-complete`, and file membership.

Then start the daemon with `--runtime bin` (or `LLMMAN_RUNTIME=bin`):

```sh
llmman serve --runtime bin
```

Without `--runtime bin`, `auto` tries `docker` and `podman` first on Linux.
Offline, their startup image pull fails: an image already loaded is used as it
is, and without one `auto` logs the failure and falls back to `bin` and `path`.

Alternatives and limitations:

- **Preinstalled binary (`--runtime path`):** keep `llama-server` inside its
  full directory (alongside its `libggml-*` backend plugins and companion shared
  libraries, or `llama-server` fails with `no backends are loaded`), put that
  directory on `PATH`, and run `llmman serve --runtime path`. This never
  downloads anything. A minimal Linux system may also lack `libgomp.so.1` and
  `libzstd.so.1`, so install those before going offline. Use `--runtime path`
  on riscv64 Linux or Linux hosts older than the prebuilt `bin` release requires
  (`glibc 2.34` and `GLIBCXX_3.4.30` for x64 CPU/Vulkan; `glibc 2.38` and
  `GLIBCXX_3.4.32` for arm64, ROCm, and CUDA).
- **Containers (`--runtime docker` / `podman`):** load the image on the offline
  machine first. Startup still tries to pull it and, when that fails, uses the
  loaded image with a one-line notice. The matching image is
  `ghcr.io/ggml-org/llama.cpp:<tag>-<release>` for the pinned release, with
  `<tag>` `server` for CPU, `server-cuda` for CUDA 12, `server-cuda13` for
  CUDA 13, `server-rocm` for ROCm, or `server-vulkan` for Vulkan. Load it with
  `docker load` / `podman load`. With no `--llama-cpp-version`, the reference is
  pinned by `@sha256:<digest>` when the build records one, which `podman load`
  and, without the containerd image store, `docker load` do not keep; pass
  `--llama-cpp-version <release>` (tag-only, even when it names the pinned
  release) or `latest` (the floating tag without `-<release>`) for a tag-only
  reference instead.

### 3. Copy models

On the connected machine, run `llmman pull <model>` and wait for it to finish
before disconnecting or transferring models. `serve --pull-only` prepares the
engine, not the models; an SSH push requires the model to already be in the
local store. (To put the model in a custom store directory, start the daemon
with that `LLMMAN_MODELS` before running `llmman pull`.)

- **Over a local SSH link:** push models directly with
  `llmman push user@host:model` (see [ssh.md](ssh.md)). Only `ssh` and `llmman`
  are required on each side; no daemon or registry is needed.
- **On removable media:** copy `<data_root>/store` to the same location on the
  offline machine (see [configuration.md](configuration.md#store-location)), or
  point `LLMMAN_MODELS` at the copied directory before starting `llmman serve`.
  Format the drive as exFAT, NTFS, or ext4: FAT32 cannot store files of 4 GiB
  or larger, which excludes many models.

### 4. Check it offline

Start the daemon offline (`llmman serve --runtime bin` or `--runtime path`),
confirm the copied models appear, and run one from a second terminal:

```sh
llmman list
llmman run <model>
```

The web UI's page, scripts, and styles are built into the `llmman` binary and
served at `http://127.0.0.1:17434/`, so it loads offline; its model search and
avatar lookups still need network access.

#### Signature checks on cold loads

Loading a stored registry model re-checks its signature against the registry
named in the reference when verification is enabled, even when its files are
already on disk. Under `enforce`, an unreachable signature registry refuses the
load with `cannot verify <reference>`; `warn` proceeds, logging
`[llmman] warning: cannot verify <reference>: ...`; `off` skips the check.
Verification is `off` by default unless `[verify]` or `LLMMAN_VERIFY` enables
it. For offline use, keep it `off` or `warn`, or serve the signature tags from a
reachable internal registry (see [verification.md](verification.md)).

## Many machines on an isolated network

For a site running several offline machines, use an internal registry and
mirrors instead of copying files to each host:

- **Registry mirrors:** point pulls at an internal OCI mirror with
  `[registries."<host>"] mirrors`
  ([configuration.md](configuration.md#registry-mirrors)), and set `HF_ENDPOINT`
  for Hugging Face references
  ([configuration.md](configuration.md#hugging-face-endpoint)).
- **Self-hosted registry:** `llmman hub serve` runs the built-in `llmman-hub`
  registry in the same `llmman` binary (speaking both the OCI Distribution and
  Hugging Face Hub APIs over a deduplicating store; see [hub.md](hub.md)).
- **`llama.cpp` mirror:** `LLMMAN_LLAMA_CPP_REPO` mirrors assets through an
  alternate repository on `github.com` (`api.github.com` is fixed, so it cannot
  fetch from an isolated GitHub Enterprise server; see
  [backends.md](backends.md#mirroring-the-llamacpp-release)). Copy the prepared
  engine directory instead on fully disconnected networks.
- **Signature checks:** sign models as you move them (for example, with
  `llmman push --sign-key` / `llmman transfer --sign-key`) and enforce trust
  policy at pull time
  ([verification.md](verification.md)). Signature checks bypass OCI registry
  mirrors: they fetch signature tags from the registry named in the reference
  directly, even when mirrors serve its blobs. On an isolated network, pull
  from the internal registry itself and copy its `sha256-<hex>.sig` signature
  tags with the model. Signature tags are always fetched from the repository you
  pull from; if the signatures name a different repository, also set a matching
  `claims` glob on the trust rule (it changes which identity is accepted, not
  where the signature is fetched; see
  [verification.md](verification.md#enforcing-it-on-pull)). Loading an already
  stored registry model repeats the check; see
  [Signature checks on cold loads](#signature-checks-on-cold-loads).

## What does not work offline

- **Model search:** `llmman search`, `/llmman/search`, and the web UI's Models
  page query `huggingface.co` and `hub.docker.com`, and fail offline with a
  network/DNS error, for example
  `dns error: failed to lookup address information: Temporary failure in name resolution`
  (the exact message depends on the environment; `/llmman/search` returns `502`
  with `search failed on both registries: ...`). The web UI's Models filters
  are **All**, **Installed**, **Docker**, and **Hugging Face**; **Installed**
  filters the local store without a search request, so use it, the chat model
  picker, or `llmman list` to browse local models.
- **Hosted providers** ([providers.md](providers.md)): with no usable cached
  catalog and no `[providers.*]` entries in `llmman.conf`, `llmman providers`,
  `llmman list --provider ...`, and `llmman run --provider ...` fail offline with
  `could not fetch the provider list from https://models.dev/api.json, and no cached copy is available: ...`
  (the underlying network/DNS error varies). A cached copy at
  `<store>/../cache/models-dev.json` (usually `<data_root>/cache/models-dev.json`)
  is reused offline; a stale cache logs
  `[llmman] using cached provider list (...)`. With no usable cache, configured
  `[providers.*]` entries are used instead, logging
  `[llmman] using only the N provider(s) defined in llmman.conf (...)`. A
  catalog provider's model list comes from the catalog; a keyless provider
  defined in `llmman.conf` gets its list from its own endpoint, and
  `run --provider` needs that endpoint to be reachable either way. The model
  list `llmman launch` offers still answers with the stored models and no
  providers when the catalog cannot be fetched at all.
- **Web search** ([web-search.md](web-search.md)): web search is off until you
  set a provider, and `POST /api/web_search` then returns `403 Forbidden`. With
  an external provider set, it returns `502 Bad Gateway` offline, with
  `{"error":"search service <provider> could not be reached: ..."}`. On an
  isolated network, point `[search]` at a reachable `searxng` or `custom` server.
- **Pulling anything new:** `llmman pull` prints `pulling manifest`, tries the
  registry API, and exits with a network/DNS error such as the one above (the
  exact message depends on the environment). Uncached `--runtime bin` assets
  and container images not loaded yet cannot be fetched either.

Startup creates the cache directory at `<store>/../cache` (usually
`<data_root>/cache`); if it cannot be created, `llmman serve` exits with an
error (such as `Permission denied` or `Read-only file system`) before listening.
If the store itself is read-only but that cache directory is writable,
`llmman serve` still starts: leftover blobs it cannot remove log
`couldn't remove unreferenced blob ...: Read-only file system (os error 30)` (or
`Permission denied (os error 13)`) and serving continues normally. With a
writable cache directory, `LLMMAN_NOPRUNE=1` skips the startup GC sweep.
