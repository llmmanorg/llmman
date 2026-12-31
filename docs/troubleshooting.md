# Troubleshooting

Start with three checks:

1. `llmman --version` prints the version of the command you run. The server can be
   an [older one](#i-upgraded-or-changed-a-setting-but-nothing-changed).
2. `llmman gpu-discover` prints the accelerator llmman found and its memory.
3. The end of the server's log usually names the cause. If the file is not there, see
   [Where is the log?](#where-is-the-log)

   Linux and macOS:

   ```sh
   tail -n 50 ~/.local/share/llmman/serve.log
   ```

   Windows (PowerShell):

   ```powershell
   Get-Content "$env:LOCALAPPDATA\llmman\serve.log" -Tail 50
   ```

If the page does not help, [report a bug](../CONTRIBUTING.md#report-a-bug) with the output of all three.

`NAME=value llmman serve` below is for Linux and macOS. For PowerShell, a service or the desktop app, see
[Restart the server with a setting](#restart-the-server-with-a-setting).

## Where is the log?

`serve.log` is the log of a server that a command such as `llmman run` started in the
background. Older ones are next to it, from `serve-1.log` to `serve-5.log`.
A server started another way logs elsewhere:

| Started by | Log |
|---|---|
| `llmman serve` in a terminal | That terminal |
| The systemd service of the Linux installer | `journalctl --user -u llmman -n 50` |
| `brew services` | `$(brew --prefix)/var/log/llmman.log` |
| The desktop app | `llmman-desktop-<user>-serve.log` in the temp directory |

`LLMMAN_MODELS` and `XDG_DATA_HOME` move `serve.log`: it is in the parent directory of the
[store](configuration.md#store-location). See also [Report a bug](../CONTRIBUTING.md#report-a-bug).

## It runs on the CPU, not my GPU

While a model is loaded, `llmman ps` shows the GPU's share of its memory under
`PROCESSOR`. `0% GPU` means the CPU does all the work. With no percentage, the engine
[did not report it](api.md#memory-in-apips): check with the GPU's own tool, such as `nvidia-smi`.

- `llmman gpu-discover` prints `accelerator: none`: check the driver first, with `nvidia-smi` for
  NVIDIA. An integrated GPU counts only with `LLMMAN_IGPU_ENABLE=1`.
- It names an accelerator, but the share is still 0%: the llama.cpp build for it may not support your
  card. An AMD card that ROCm does not support can still work with Vulkan. [Restart the server](#restart-the-server-with-a-setting) with:

```sh
LLMMAN_LLM_LIBRARY=vulkan llmman serve
```

See [llama.cpp](backends.md#llamacpp) for what llmman probes and which build each GPU gets.

## Out of memory, or a smaller context than expected

The default context is large. When it does not fit in the memory that is free, llmman leaves the size to
`llama-server`, which picks the largest one that keeps the model on the GPU: the log shows
`does not fit in memory, llama-server cut it to`. Except on a Mac, that is never below 16384 tokens. A size
you set yourself is kept, and layers move to the CPU instead. When `llama-server` still runs out of memory,
or is killed while it loads (`SIGKILL`, often the kernel's OOM killer), the log shows
`which looks like an out-of-memory error — retrying with --ctx-size`, and `llmman ps` shows the smaller
`CONTEXT`. It stops at 16384. If the load still fails, [restart the server](#restart-the-server-with-a-setting)
with a size below the last one in the log:

```sh
LLMMAN_CONTEXT_LENGTH=8192 llmman serve
```

See [Context length by backend](configuration.md#context-length-by-backend).

## `llama-server` does not start

The error and the log say how it exited. On Linux it is often one of these:

- `llama.cpp needs libgomp.so.1, which this system lacks` (or `libssl.so.3`, or another file): install the
  package that has this library, then run the command again.

  | Library | Debian, Ubuntu | Fedora |
  |---|---|---|
  | `libgomp.so.1` | `sudo apt install libgomp1` | `sudo dnf install libgomp` |
  | `libssl.so.3` | `sudo apt install libssl3` | `sudo dnf install openssl3-libs` |

- `glibc or libstdc++ is too old for this build`, or no such package for your system:
  [stop the server](#restart-the-server-with-a-setting) and use a container.

```sh
llmman serve --runtime docker
```

`getconf GNU_LIBC_VERSION` prints your glibc version. See [which glibc each build needs](backends.md#llamacpp) and
[When llama-server does not start](backends.md#when-llama-server-does-not-start).

## Another program uses the port

`http://127.0.0.1:17434 is taken by another program, not llmman` means that something else listens there,
or that a llmman server hangs. Stop it, or set `LLMMAN_HOST` to a free address, such as
`127.0.0.1:17435`, for the server and for every command.

## Windows blocks `llama-server.exe`

The log shows `0xC0E90002 (blocked by Windows Code Integrity`, or Windows says "An Application
Control policy has blocked this file". Smart App Control has refused an unsigned llama.cpp build.
Install another one; llmman falls back to it unless `--runtime` or `LLMMAN_RUNTIME` is set
to something other than `auto`:

```powershell
winget install llama.cpp
```

See [Smart App Control](backends.md#windows-smart-app-control) for the other options.

## Segmentation fault under WSL2

`llama-server` stops with `killed by signal 11 (SIGSEGV: the process crashed)` when a Linux NVIDIA
driver is installed inside WSL2. Only Windows needs the driver. On Ubuntu or Debian, look for one:

```sh
dpkg -l | grep -E 'cuda-drivers|nvidia-driver|libnvidia-compute'
```

Remove what it finds and keep only the CUDA toolkit. See
[Check the Windows driver](wsl.md#check-the-windows-driver).

## GitHub rate limit

llmman looks up llama.cpp releases on GitHub, which allows 60 requests per hour without a token.
The error starts with `the GitHub API is rate limited` and says when the limit resets. Wait, or
[restart the server](#restart-the-server-with-a-setting) with any GitHub token (no scopes needed):

```sh
GITHUB_TOKEN=<token> llmman serve
```

See [llama.cpp](backends.md#llamacpp).

## 401 or 403 from Hugging Face

Both codes can come with or without a token, so read the rest of the error.
`Hugging Face answered 401 and no token was sent` means the repository is gated or private, or the name is wrong.
For a gated one, accept its terms on its Hugging Face page, then log in:

```sh
llmman login hf.co
```

If it says `to the token given with this request` or `to the token taken from HF_TOKEN`, that token may be
invalid, or its account has no access.
See [Hugging Face token](configuration.md#hugging-face-token).

## vLLM: not enough free memory

```text
ValueError: Free memory on device cuda:0 (111.64/121.89 GiB) on startup is less than desired GPU memory utilization (0.92, 112.14 GiB)
```

vLLM reserves a share of the GPU's memory, and other programs already use part of it. Close them,
or [restart the server](#restart-the-server-with-a-setting) with a smaller share:

```sh
LLMMAN_VLLM_ARGS='--gpu-memory-utilization 0.5' llmman serve
```

See [the vLLM notes](backends.md#vllm-fails-with-free-memory-on-device--is-less-than-desired-gpu-memory-utilization).

## I upgraded or changed a setting, but nothing changed

A running server keeps its version and its settings until it restarts. Ask it for its version and
process ID, compare with `llmman --version`, then [restart it](#restart-the-server-with-a-setting):

```sh
curl http://127.0.0.1:17434/api/version
```

In PowerShell, write `curl.exe`. Use the address in `LLMMAN_HOST` if you set one, and add
`-H "Authorization: Bearer <key>"` if the server has [API keys](configuration.md#authentication).

## Restart the server with a setting

Stop the server and start it again, the way it was started:

| Started by | Stop | Start again |
|---|---|---|
| `llmman serve` in a terminal | Ctrl-C | `llmman serve` |
| A command such as `llmman run` | `kill <pid>`, or on Windows `taskkill /PID <pid> /T /F` | The next command starts a new server |
| The systemd service | `systemctl --user stop llmman` | `systemctl --user start llmman` |
| `brew services` | `brew services stop llmman` | `brew services start llmman` |
| The desktop app | Quit it from the tray | Open it again |

`curl http://127.0.0.1:17434/api/version` prints the `<pid>`. Set the variable where the server starts; in the
shell of a command that talks to a running server it has no effect:

- Linux and macOS: `LLMMAN_CONTEXT_LENGTH=8192 llmman serve`
- PowerShell: `$env:LLMMAN_CONTEXT_LENGTH = "8192"; llmman serve`
- systemd: run `systemctl --user edit llmman`, then add `[Service]` and, on the next line,
  `Environment="LLMMAN_CONTEXT_LENGTH=8192"`. Stop it and start it again.
- `brew services`: add `LLMMAN_CONTEXT_LENGTH=8192` to `~/.homebrew/services/llmman.env`
  (`$XDG_CONFIG_HOME/homebrew/services/llmman.env` if that is set). Stop it and start it again.
- The desktop app has no settings: quit it, start `llmman serve` in a terminal with the variable, then open
  the app again. It uses the server that is already running. Quitting stops only a server that the app
  started, so if the version check above still answers, stop that server first.

See [Environment variables](configuration.md#environment-variables).
