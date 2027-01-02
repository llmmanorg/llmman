# Sandboxed launches

`llmman launch <integration> --sandbox [sandbox]` runs the integration inside
a sandbox instead of directly on your machine. Without a name it is `sbx`. For
every sandbox but `sbx`, the model setup is the same with or without it:
`--model`, `--provider` and `--overflow-*` work as usual, and the integration
still talks to `llmman serve`. `sbx` serves the model itself, see below.

```sh
llmman launch claude --model qwen3.8 --sandbox
llmman launch claude --model qwen3.8 --sandbox docker
llmman launch opencode --provider openrouter --model qwen/qwen3-coder --sandbox podman
llmman launch codex --model qwen3.8 --sandbox microsandbox -- exec "Explain this repository"
```

| Sandbox | Runs | Host |
|---|---|---|
| `sbx` | `sbx run <agent>` (Docker Sandboxes), which also serves the model | Wherever `sbx` runs |
| `seatbelt` | The installed integration under `sandbox-exec` | macOS |
| `docker` | The integration from an image, in a Docker container | Linux, macOS |
| `podman` | The same, in a Podman container | Linux, macOS |
| `apple-container` | The same, in an Apple `container` VM | macOS on Apple silicon |
| `microsandbox` | The same, in a microsandbox (`msb`) microVM | Linux with KVM, macOS on Apple silicon |
| `openshell` | The same, in an NVIDIA OpenShell sandbox, with the workspace uploaded | Wherever the OpenShell gateway runs |
| `nvx` | The integration from an EROFS/GPT layer, in a Microsoft NVX (`nvx`) OpenVMM microVM | Linux with KVM or MSHV |

Windows is not supported except through `sbx`. `nvx` is Linux-only for now.

`--optimizer tk` is refused with every sandbox: its hook runs this
machine's `llmman`, which a sandbox does not have. See
[optimizers.md](optimizers.md).

## First time with sbx

Without a name, `llmman launch <integration> --sandbox` uses `sbx` (Docker
Sandboxes). On a machine that has never used it, the first launch stops at
"sbx is not installed". This section goes from zero to a sandboxed launch;
Docker's own page has the full detail:
<https://docs.docker.com/sandboxes-cli/install/>

1. Install `sbx`:
   - macOS: `brew trust docker/tap`, then `brew install docker/tap/sbx`.
   - Windows 11: `winget install -h Docker.sbx`.
   - Linux: follow the steps on Docker's page; it needs KVM.
2. Sign in once: `sbx login`.
3. Turn on model choice. It is still experimental, and off by default:

   ```sh
   sbx settings set platform.allowExperimentalFeatures true
   sbx settings set feature.model true
   ```

4. Launch with a model: `llmman launch claude --model qwen3.8 --sandbox`.

Docker lists model choice for Claude Code, Codex and OpenCode only. And
because `sbx` serves the model itself (see [Per-sandbox
notes](#per-sandbox-notes) below), a model you have already pulled with
llmman may be downloaded again inside the sandbox.

## What the integration can reach

The **workspace** is the Git work tree containing the current directory,
or the current directory itself when there is no work tree. The integration
can change the workspace and nothing else in your project tree. llmman
refuses to start when the workspace would be your home directory or a
directory above it. If your home directory is itself a Git work tree (for
dotfiles), the current directory is used instead.

The workspace's `.git` is read-only, because Git runs hooks and config
settings such as `core.fsmonitor` from there when you next use it on your
machine. So the integration can't commit inside the sandbox. Seatbelt also
stops it from creating a `.git` anywhere in the workspace. The image-based
sandboxes can't prevent that, so check a repository the integration created
before you run `git` in it.

The integration also keeps its own **state**, shared with runs outside the
sandbox: its settings and session directories (`~/.claude`,
`~/.config/opencode`, `~/.codex`, ...), plus the directories llmman writes
its configuration into (for example `~/.config/llmman/launch/dsh`). Only
those subdirectories are shared, never `llmman.conf` or the rest of
`~/.config/llmman`. A state directory set by an environment variable (such
as `CLAUDE_CONFIG_DIR`) that contains your home directory is refused.
With `CODEX_HOME` set, both that directory and `~/.codex` are shared, because
llmman writes the model list into `~/.codex`.

- **seatbelt** leaves everything readable and the network open. Writes are
  allowed only to the workspace, the state directories, the temporary
  directories, `~/Library/Caches`, `~/.cache` and `~/.npm`.
- **docker, podman, apple-container and microsandbox** mount the workspace
  and each state directory at its real path. `HOME` is set to your home
  directory's path, but backed by a directory llmman keeps for each
  integration (`~/.local/share/llmman/sandbox/<integration>`), so nothing
  else in your home directory is visible. Files the integration creates
  there, such as caches, persist between runs. A state *file* such as
  `~/.claude.json` is not shared, because a bind-mounted file cannot be
  replaced by renaming another over it. The integration keeps its own copy
  in the sandbox's home.
- **nvx** mounts `sandbox_home` separately at `/home/llmman` (or
  `/home/llmman-sandbox` if the workspace or state overlaps `/home/llmman`),
  mounts the workspace at its host path, keeps configured guest paths for
  symlinked state directories while canonicalizing the host source, and
  refuses state directories that overlap an existing mount without already
  being exposed at the same path. Because `nvx` rejects nested mounts, `.git` is hidden with
  `--mount-deny .git` rather than mounted read-only (so `git` commands inside
  the guest will not see repository history). The workspace's own `.git`
  (and the directory it points to, if inside the workspace) is hidden. That
  of a nested repository is not, and as with the image-based sandboxes
  nothing stops the integration from creating one, so check such a
  repository before you run `git` in it.
- **openshell** has no bind mounts by default. The workspace is uploaded
  (skipping `.gitignore`d files), and llmman prints the `openshell sandbox
  download` command that copies the changes back when the integration
  exits. The sandbox is kept until you delete it. OpenShell cannot see
  files in your home directory, so the integrations llmman configures
  through files there (codex, pi, omp, cline, qwen, hermes, openclaw, agy,
  dsh, grok, docker-agent, and opencode with `--variant`) are refused.
  `host.openshell.internal` is the gateway's machine, so a loopback
  daemon needs the gateway running on this machine. Otherwise, point
  `LLMMAN_HOST` at a daemon the gateway can reach.

## Images

docker, podman, apple-container, microsandbox and openshell run the
integration from an image, so the integration does not need to be
installed on your machine. By default this is Docker Sandboxes' image for
the agent, `docker.io/sbx/<name>-image:latest`:

| Integration | Name |
|---|---|
| `claude`, `codex`, `opencode`, `docker-agent`, `copilot`, `droid`, `pi`, `aider`, `vibe`, `gemini` | the same |
| `agy` | `antigravity` |

Any other integration needs `LLMMAN_SANDBOX_IMAGE`, an image with it
installed on `PATH`. The variable also overrides the default image for the
integrations above. The integration's command runs as the image's command,
after its entrypoint. Variables the launch clears, such as `pool`'s tenant
URL and token, are unset with `env -u` even where the image sets them, so
the image needs `env` on `PATH`, and an entrypoint that dispatches on the
program's name receives `env` first.

`sbx` ignores `LLMMAN_SANDBOX_IMAGE`. sbx picks its own image for each
agent, which has to be an sbx template, so an image meant for the
sandboxes above would break it. `seatbelt` runs the integration installed
on your machine, so it uses no image.

## Reaching `llmman serve`

The daemon runs on your machine as usual, and llmman tells the integration
the address the sandbox reaches it at:

| Sandbox | Address of this machine's loopback |
|---|---|
| `seatbelt` | unchanged |
| `docker`, `podman` on Linux | unchanged: the container shares the host's network (`--network host`) |
| `docker` elsewhere | `host.docker.internal` |
| `podman` elsewhere | `host.containers.internal` |
| `apple-container` | `host.container.internal` |
| `microsandbox` | `host.microsandbox.internal` (with `--net public,host`) |
| `openshell` | `host.openshell.internal`, which llmman opens in the sandbox's network policy |
| `nvx` | `192.0.2.1` (with `--net 192.0.2.2/24 --network-profile portable`, guest-to-host only) |

A daemon that `LLMMAN_HOST` points at another machine is reached at that
address. A loopback daemon with TLS (`https://`) is refused whenever the
address has to change, because its certificate does not carry the new
name.

`apple-container` needs a DNS name for the host created once, with sudo:

```sh
sudo container system dns create host.container.internal --localhost 203.0.113.113
```

Apple's `container` removes the packet filter rule this creates when the
Mac restarts. Run the command again after a restart.

## Per-sandbox notes

- **sbx** takes over the whole launch. `llmman launch <integration>
  --sandbox sbx [--model ...] [--provider ...] [--variant ...] -- <args>`
  runs `sbx run <agent>` with the same flags and arguments in the current
  directory. `--variant` requires `--model` and sbx 0.48.0 or later,
  even when the variant comes from `llmman.conf`.
  sbx serves the model with its own llmman, so this machine's daemon is
  not started. Supported integrations: claude, codex, copilot,
  docker-agent, opencode.
- **docker** on Linux runs the container as your user (`--user`). Rootless
  Docker's host network doesn't include your machine's loopback, so it is
  refused unless `LLMMAN_HOST` points elsewhere. In that case the container
  runs as root, which for rootless Docker is your user. **podman** uses
  `--userns=keep-id`. On Linux both disable SELinux labelling for the
  container (`--security-opt label=disable`). Relabelling instead would
  change the labels of your own files.
- **microsandbox** mounts with `host-perms=mirror`, so files the
  integration creates get their real permissions on the host.
- **nvx** boots an EROFS or GPT Linux layer rather than an OCI container
  image. Set `LLMMAN_NVX_LAYER=<path>,<uuid>` to a layer that has `/usr/bin/env` and the
  integration CLI installed on `nvx`'s default `PATH`
  (`/usr/sbin:/usr/bin:/sbin:/bin`, so `/usr/bin` rather than
  `/usr/local/bin`), optionally `LLMMAN_NVX_LAYER_FORMAT` (`erofs` or `gpt`,
  defaults to `erofs`), optionally `LLMMAN_NVX_SCRATCH` to an ext4 scratch image
  (defaults to `--upper ram`), optionally `LLMMAN_NVX_MEMORY_MIB` (for
  example `1024` for Bun/Node agents, as `nvx` defaults to `256`), and
  optionally `LLMMAN_NVX_TIMEOUT` in seconds (defaults to `86400` so `nvx`'s
  `60`s default does not end long runs). By default `nvx` runs
  the workload as `65534:65534` with `--mount-owner vmm`: host workspace,
  `sandbox_home`, and state directories must allow writes by that UID, or set
  `LLMMAN_NVX_WORKLOAD_USER=<uid>:<gid>` to match an account present in the
  custom layer. Only one `nvx` run per integration can be active at a time, since runs share a writable home. `nvx` gives the workload no TTY, so only headless runs work
  (pass the prompt after `--`); a terminal stdin is replaced with an empty
  one. State directories under your home directory are symlinked into the
  guest `HOME`; for one moved elsewhere (`CODEX_HOME` and the like), llmman
  sets the integration's config-dir variable where it has one. `nvx` also
  limits a run to 64 workload arguments, 256 environment variables and 4096
  bytes for each (64 KiB total), and refuses whitespace, quotes, backslashes,
  or `=` in a mounted guest target. SQLite WAL databases hang on `nvx`'s `virtio-fs` mounts,
  so llmman sets `OPENCODE_DB=/tmp/opencode.db` for `opencode` (unless already
  set in the guest env); session history ends with the VM. Other agents with
  SQLite WAL databases in mounted directories can still hang. Environment variables are passed through a private `0600` JSON file
  (`--environment-file`) rather than on the command line.
- **openshell** creates the sandbox with OpenShell's default filesystem
  policy plus a writable `/home/agent`, since the default hides the
  integration in the image's home. Names are `llm-<time>-<pid>`: the Docker
  driver rejects more than 19 characters.
- **openshell** can only pass the integration's environment on its
  command line (`--env`), and it stores that environment with the sandbox.
  So it refuses any launch that would hand the integration a real key:
  `--provider`, `--overflow-provider`, or a daemon key (`LLMMAN_API_KEY`).
- A path containing `:` or `,` cannot be mounted, and seatbelt refuses
  paths containing `"` or `\`.
