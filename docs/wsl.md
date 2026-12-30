# Run llmman on Windows with WSL2 and an NVIDIA GPU

The [native Windows build](../README.md#install) is the simplest choice.
Use WSL2 if your code and agent already live in Linux or you need a Linux
engine such as vLLM.

## Check the Windows driver

Install the [NVIDIA driver on Windows only](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
WSL2 gets `libcuda` from Windows. A Linux driver inside the distribution can
make `llama-server` [crash at startup](backends.md#llamacpp). Avoid the
`cuda` and `cuda-drivers` packages even if you need the CUDA toolkit.

If you need a distribution, [install Ubuntu](https://learn.microsoft.com/en-us/windows/wsl/install)
with `wsl --install -d Ubuntu-24.04` in an administrator PowerShell.
Restart Windows if prompted and finish creating your Linux user.
Run `wsl -l -v` in PowerShell and check that your distribution shows
`2` under `VERSION`. Open it and run `nvidia-smi`. If the command is missing
from your `PATH`, try `/usr/lib/wsl/lib/nvidia-smi`. Check that it lists
your GPU before going on.

## Install and check llmman

In the Linux shell, run the Linux installer. With systemd running, it
also starts llmman as a user service. The probe runs without a model.

```sh
curl -fsSL https://llmmanorg.github.io/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
llmman gpu-discover
```

For example, on a GeForce RTX 3060 Laptop GPU:

```text
accelerator: cuda (driver major version 13)
vram: 6.4 GB
```

`accelerator: none` means llmman found no usable accelerator. It can still
run on the CPU. If you expected CUDA, check `nvidia-smi` inside WSL and
the Windows driver first.

For llama.cpp, [the default runtime](backends.md#choosing-a-runtime) tries
Docker first if it works with your GPU, then Podman, then a prebuilt
binary, then `llama-server` on your `PATH`. The downloaded Linux CUDA
binary needs [glibc 2.38 or newer](backends.md#llamacpp). Ubuntu 24.04
has glibc 2.39. Check yours with `getconf GNU_LIBC_VERSION`.

## Leave room for models

Keep the [model store](configuration.md#store-location) in the Linux file
system for [faster file access](https://learn.microsoft.com/en-us/windows/wsl/filesystems).
The default `~/.local/share/llmman/store` is a good choice. Avoid `/mnt/c`.
Run `df -h ~` and check free space on the Windows drive too. The
[virtual disk](https://learn.microsoft.com/en-us/windows/wsl/disk-space)
grows as you write to it, up to 1 TB by default on recent WSL releases.

WSL2 defaults to half of Windows RAM. Check with `free -h`. To change
the limit for all WSL2 distributions, edit
[`%UserProfile%\.wslconfig`](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)
on Windows. For example, on a 32 GB machine you could allow 20 GB:

```ini
[wsl2]
memory=20GB
```

Save work in **all** distributions before running `wsl --shutdown` in
PowerShell. This stops the whole WSL2 VM. Reopen Linux and check `free -h`.

## Open the web UI from Windows

If the user service is already running, skip straight to the browser.
Otherwise run `llmman serve` in Linux and leave that terminal open.
The first start can download llama.cpp. To check just the UI without
fetching an engine, use `llmman serve --runtime path` instead. The UI
still works if llmman warns that it cannot find `llama-server`.

Open the [web UI](webui.md) at <http://localhost:17434/> in a Windows
browser. Windows [forwards localhost to WSL](https://learn.microsoft.com/en-us/windows/wsl/networking).

If Windows already runs llmman on that port, you may reach the Windows
instance. Quit it or stop the WSL server and restart it on a free
loopback port:

```sh
LLMMAN_HOST=127.0.0.1:17435 llmman serve
```

Open <http://localhost:17435/> and set the same `LLMMAN_HOST` for CLI
commands in another WSL shell.

## Optional: systemd

Run `ps -p 1 -o comm=` in Linux. If it prints `systemd`, check the
installer's service with `systemctl --user status llmman.service`.
You can run `llmman serve` in the foreground without systemd.

To [enable systemd](https://learn.microsoft.com/en-us/windows/wsl/systemd)
on a distribution that ships it, edit `/etc/wsl.conf` as root. Add
`systemd=true` under the existing `[boot]` section or create it:

```ini
[boot]
systemd=true
```

Save your work in that distribution. In PowerShell, run
`wsl --terminate Ubuntu-24.04` (use the name from `wsl -l -v`).
Reopen it, check that PID 1 is now `systemd` and run `systemctl status`.
If you installed llmman before enabling systemd, rerun the Linux
installer to set up the user service.
