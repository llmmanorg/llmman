# Intel and integrated GPUs

On Linux and Windows, `llmman` runs GGUF models (`llama-server`) on Intel GPUs
and AMD integrated GPUs through **Vulkan**. (For safetensors models on Linux,
the default container path falls back to the CPU vLLM image when only Vulkan is
available; see [backends.md](backends.md).)

## Discrete Intel Arc

Discrete Intel Arc cards are detected through Vulkan with no extra setting.
Install the Vulkan loader and Mesa Vulkan driver so `llama-server` can use the
card instead of falling back to the CPU (see [backends.md](backends.md)):

- **Fedora:**

  ```sh
  sudo dnf install vulkan-loader mesa-vulkan-drivers
  ```

- **Ubuntu:**

  ```sh
  sudo apt install libvulkan1 mesa-vulkan-drivers
  ```

On Windows, the Intel graphics driver provides the Vulkan loader
(`vulkan-1.dll`).

## Integrated GPUs (Intel or AMD)

Integrated GPUs are skipped during Vulkan probing by default. Set
`LLMMAN_IGPU_ENABLE=1` (also accepts `true`, `yes`, or `on`, case-insensitive)
to include them. It applies to Vulkan probing only and has no effect under
`--runtime path`, whose binary backend is fixed.

If the machine also has a CUDA, ROCm, or OpenCL GPU, autodetection prefers
those ahead of Vulkan, and an existing `LLMMAN_LLM_LIBRARY=cpu` override
bypasses probing too; set `LLMMAN_LLM_LIBRARY=vulkan` as well to ensure Vulkan
is selected.

Check that probing picks up Vulkan:

- **Linux (sh/bash):**

  ```sh
  llmman gpu-discover                         # accelerator: none
  LLMMAN_IGPU_ENABLE=1 llmman gpu-discover    # accelerator: vulkan
  ```

- **Windows (PowerShell):**

  ```powershell
  llmman gpu-discover                         # accelerator: none
  $env:LLMMAN_IGPU_ENABLE = "1"
  llmman gpu-discover                         # accelerator: vulkan
  ```

## Setting it for the daemon

`LLMMAN_IGPU_ENABLE` is read by the `llmman serve` daemon, not per client
request. Stop any running daemon and restart it with the variable set.

### From a shell

- **Linux (sh/bash):**

  ```sh
  LLMMAN_IGPU_ENABLE=1 llmman serve
  ```

- **Windows (PowerShell):**

  ```powershell
  $env:LLMMAN_IGPU_ENABLE = "1"
  llmman serve
  ```

### With a systemd user service

Add an override (or put the line in `~/.config/systemd/user/llmman.service`
under `[Service]`):

```sh
systemctl --user edit llmman
```

```ini
[Service]
Environment=LLMMAN_IGPU_ENABLE=1
```

Then reload and restart the service:

```sh
systemctl --user daemon-reload
systemctl --user restart llmman
```

## Why it is off by default (and how to decide)

An integrated GPU is often slower than the CPU fallback for some workloads, and
it uses shared system RAM, so a loaded model still takes memory away from the
rest of the machine (for example, on a laptop with 15.7 GB of RAM, Vulkan
reported an 8.4 GB device-local heap size, not currently free memory).

The honest way to decide is to time the same prompt both ways and keep the
faster one for how you use it:

- Stop the running daemon between runs so the new environment takes effect.
- Run once on CPU (see [Going back to CPU](#going-back-to-cpu); under
  `--runtime path`, `LLMMAN_LLM_LIBRARY` has no effect, so use a CPU-built
  `llama-server` or `--runtime bin`).
- Stop that CPU daemon, clear `LLMMAN_LLM_LIBRARY` if set (in PowerShell, run
  `Remove-Item Env:LLMMAN_LLM_LIBRARY -ErrorAction SilentlyContinue`), then
  start `llmman serve` with `LLMMAN_IGPU_ENABLE=1` (plus
  `LLMMAN_LLM_LIBRARY=vulkan` if another GPU accelerator is also present) and
  confirm `llmman gpu-discover` reports `accelerator: vulkan`. While a model is
  loaded, `llmman ps` shows a GPU share above `0% GPU`.
- On a Windows 11 Intel Core i7-1355U with Intel Iris Xe Graphics (`15.7 GB`
  RAM), `llmman.exe gpu-discover` switched from `accelerator: none`
  (`vram: unknown`) to `accelerator: vulkan` (`vram: 8.4 GB` device-local heap),
  and running `LFM3-1.7B-QAD-Q4_0.gguf` (`llama.cpp` b13815, `-c 2048`,
  9-token prompt, 128 generated tokens, warm-up first) was faster on Vulkan for
  token generation (21.51 tok/s vs 13.00 tok/s on CPU) while prompt evaluation
  was slower on that short prompt (4.18 s vs 0.29 s on CPU).

## Going back to CPU

Set `LLMMAN_LLM_LIBRARY=cpu` on the daemon (effective for `--runtime bin` and
containers, not `--runtime path`; see [configuration.md](configuration.md)):

- **Linux (sh/bash):**

  ```sh
  LLMMAN_LLM_LIBRARY=cpu llmman serve
  ```

- **Windows (PowerShell):**

  ```powershell
  $env:LLMMAN_LLM_LIBRARY = "cpu"
  llmman serve
  ```

  Environment variables stay set for the rest of the PowerShell session, so stop
  the daemon and clear the variable before switching back to Vulkan:

  ```powershell
  Remove-Item Env:LLMMAN_LLM_LIBRARY -ErrorAction SilentlyContinue
  ```

- **With a systemd user service:**

  Stop the service before starting a shell daemon (`systemctl --user stop llmman`),
  or add `Environment=LLMMAN_LLM_LIBRARY=cpu` via `systemctl --user edit llmman`,
  then reload and restart:

  ```sh
  systemctl --user daemon-reload
  systemctl --user restart llmman
  ```
