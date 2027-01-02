# Commands

Run `llmman` or `llmman --help` for the command list and examples to get started.
Use `llmman <command> --help` for details on a specific command.
The Homebrew and RPM packages install the same as man pages: `man llmman`, `man llmman-run`.

| Command | Description |
|---------|-------------|
| `serve`   | Start an inference server (Ollama / OpenAI / Anthropic APIs) |
| `launch`  | Launch an integration (Claude Code, OpenCode, …) with every model and variant available inside it (Gemini CLI takes one model; only claude, codex, opencode, hermes and openclaw read their own last model for a launch with neither flag); `--model`/`--provider` choose the one it starts on (see [providers.md](providers.md#every-model-inside-the-agent)); `--optimizer tk` compacts the output of the agent's shell commands `--optimizer cvmn` asks for terse replies and `--optimizer hdrm` compresses what the agent sends the model (see [optimizers.md](optimizers.md)) |
| `run`     | Run a model interactively or with a one-shot prompt; piped input is part of the prompt (see [Piped input](#piped-input) and [The interactive prompt](#the-interactive-prompt)); `--format json\|SCHEMA` sets the format of the reply, `--verbose` prints its timings to stderr, `--hidethinking` leaves the thinking out |
| `pull`    | Pull a model from a registry or HuggingFace, or from another machine that runs llmman over ssh (`llmman pull user@host:gemma4`; `--as NAME`, `--dry-run`, see [ssh.md](ssh.md)); a stored model is updated if its tag or repository has moved on, and kept if its source cannot tell; a warning says when the model is bigger than this computer's memory, and the pull goes on (`run` and `launch` pull the same way); `--hf-token`/`--hf-token-file` give this pull a token for a gated or private repository ([configuration.md](configuration.md#hugging-face-token)); `run`, `launch` and `transfer` take them too |
| `search`  | Search for models on Docker Hub and Hugging Face (Docker Hub results first), with a `FIT` column: how much of this machine's model memory each default download takes |
| `list` (`ls`) | List locally stored models, a hosted provider's (`--provider`) models, or the store of another machine over ssh (`llmman list user@host:`, see [ssh.md](ssh.md)). `--json` prints the name, digest, size in bytes and modification time of each stored model |
| `ps`      | List models currently loaded; `--json` for scripts |
| `log`     | Show the prompts `serve` has seen, newest first, like `git log`; `--json` for scripts |
| `usage`   | Show the tokens and cost of what `serve` has served, per model, provider, client, route, day, week or month. See [raw usage exports](#raw-usage-exports). |
| `providers` | List the hosted providers `--provider` can route to, or (`--search`) the [web search](web-search.md) services; `--json` for scripts |
| `stop`    | Stop (unload) one or more running models |
| `pair`    | Pair a phone with `serve`: a QR code with a one-time code, for a device token of its own; `--list` and `--revoke` manage them ([api.md](api.md#pairing-devices)) |
| `build`   | Package model files into a local OCI image; `--raw` stores each file without a tar wrapper, so the layer digest is the file's SHA-256, and `SOURCE_DATE_EPOCH` fixes the config timestamp for reproducible manifests (see [Building images](#building-images)) |
| `push`    | Push a local image to a registry, or to another machine that runs llmman over ssh (`llmman push user@host:gemma4`; `--as NAME`, `--force`, `--dry-run`, `--quiet`, `--ssh-command`, `--remote-llmman`, see [ssh.md](ssh.md)) |
| `transfer` | Transfer an image directly from one location to another (e.g. HuggingFace to an OCI registry); `--license-file` adds a licence the source lacks (see [Licence files](#licence-files)) |
| `cp`      | Copy a local image to a new reference |
| `rm`      | Remove a local image |
| `show`    | Show a local model's architecture, parameters, license, and template; `--json` prints the summary with exact numbers for scripts |
| `verify`  | Check a registry model's signatures against trusted public keys |
| `tune`    | Measure a few engine settings for a model on this machine and save the fastest as a profile (see [tuning.md](tuning.md)) |
| `profile` | `list`, `show`, `rm`, `push` and `pull` the profiles `tune` saves ([tuning.md](tuning.md#profiles)) |
| `scan`    | Statically scan a model (GGUF, safetensors, pickle, sidecar files) for hidden malware and payloads, without running anything; pulls a model not in the store unless `--no-pull`; `--json`, `--fail-on` (see [scan.md](scan.md)) |
| `hub`     | `hub serve` runs llmman-hub, a registry that speaks the OCI Distribution and Hugging Face Hub APIs over one deduplicating store, serves ordinary container images too, scans and signs what it stores; `hub push` and `hub pull` move only the chunks the other side lacks; `hub copy SRC DST` copies an image from any registry, every platform; `hub gc`, `fsck`, `reindex`, `stats` and `rescan` operate it (see [hub.md](hub.md)) |
| `login`   | Log in to a container registry, HuggingFace, [NVIDIA NGC](configuration.md#nvidia-ngc-models), or (`--provider`) a [hosted provider](providers.md#logging-in) or (`--search`) a [web search](web-search.md) service; `--param KEY=VALUE` passes a method its settings |
| `logout`  | Log out from a container registry, HuggingFace, NVIDIA NGC, or (`--provider`, `--search`) a hosted provider or web search service |
| `llama-cpp-assets` | List the llama.cpp release assets any supported host would download, to [mirror them](backends.md#mirroring-the-llamacpp-release) |
| `config`  | Read and write `llmman.conf` settings (aliases, API keys, trust policy, aggregation peers) |
| `completion` | Print a script that completes commands and flags in bash, zsh, fish, PowerShell or Elvish (see [Shell completion](#shell-completion)) |

## Shell completion

For bash (with its `bash-completion` package) and fish, save the script where the shell looks for it:

```sh
mkdir -p ~/.local/share/bash-completion/completions
llmman completion bash > ~/.local/share/bash-completion/completions/llmman

mkdir -p ~/.config/fish/completions
llmman completion fish > ~/.config/fish/completions/llmman.fish
```

For zsh, save the script in a directory of your own:

```sh
mkdir -p ~/.zfunc
llmman completion zsh > ~/.zfunc/_llmman
```

Then add these lines to `~/.zshrc`. If it already runs `compinit`, only add the first one, above it:

```sh
fpath=(~/.zfunc $fpath)
autoload -Uz compinit && compinit
```

After an update of llmman, save the script again to complete new commands and flags.

For PowerShell, add this line to `$PROFILE`:

```powershell
llmman completion powershell | Out-String | Invoke-Expression
```

For Elvish, add this line to `~/.config/elvish/rc.elv`:

```elvish
eval (llmman completion elvish | slurp)
```

In PowerShell and Elvish, flags are completed only before the first argument: `llmman pull --`, not
`llmman pull gemma4 --`.

Registry-to-registry transfers show progress bars on terminal stderr. When
stderr is redirected, they print per-blob byte counts and percentages at 10%
steps or after 30 seconds of updates. Zero-byte blobs use the final summary.

## Exit codes

| Code | Usual meaning |
|------|---------------|
| `0` | The command succeeded. Running `llmman` without arguments prints help and exits `0`. |
| `1` | The command failed. Look for `Error:` on stderr. |
| `2` | A usage error, such as an unknown option. |

* `list` exits `0` even when the local store is empty or no model matches.
* `show` with `--license`, `--template` or `--verbose` exits `1` and leaves stdout empty
  if the requested information is missing.
* `config get` exits `1` if the key is unset.
* `rm` exits `1` if any removal fails, even if it removed other models.
* `ps` and `stop` exit `1` if the server is not running.
* `stop` exits `1` if any model could not be stopped, even if it stopped others.
* `launch` exits `127` if the program it has to run is not found.
* `launch` exits `1` if setup fails, for example during OpenClaw onboarding. Once the main
  agent starts, `launch` passes through its exit code and stderr. The agent can exit `1`
  without printing `Error:` or use `2` for its own errors.
* [`llmman tk <command>`](optimizers.md#tk) returns the command's exit code.
* [`scan`](scan.md) also exits `1` when a finding reaches the `--fail-on` threshold
  (default `high`). In that case, read the report on stdout.
* Over ssh, `push`, `pull` and `list` have [additional exit codes](ssh.md#output-progress-and-exit-status).

To fail a CI job when no local model matches, check the output of `list` as well as its exit code.

```sh
models=$(llmman list gemma4 --format '{{.Name}}') || exit $?
if [ -z "$models" ]; then
    echo "No local model matched gemma4" >&2
    exit 1
fi
```

## Piped input

`llmman run` reads all of stdin when it is not a terminal:

```sh
git diff | llmman run gemma4 "Review this change"   # the diff, a newline, the prompt
llmman run gemma4 < question.txt                    # the whole file is the prompt
```

* Empty or blank input counts as none.
* With a prompt, a run waits 5 seconds for the first byte, then warns and sends the prompt alone. An
  open pipe that nobody writes to (ssh without a terminal, a parent process that keeps the pipe) cannot
  be told from a slow writer. Once a byte has arrived, it reads to the end. Under cron and
  systemd stdin is empty and ends at once. `< /dev/null` skips the wait. For a command that is slow to
  start, save its output first and use `< file`.
* Without a prompt, a run waits until stdin is closed.
* In a `while read` loop, or a script that is itself read from stdin, give `run` `< /dev/null`, or it
  takes the rest of that input.
* Input must be UTF-8 and at most 16 MiB; anything else is an error, and nothing is sent.
* With a prompt, image paths are looked for in the prompt only, not in the piped text.
* A decision model (`--ask`) takes its text from stdin only when none is on the command line.

## The interactive prompt

Without a prompt, in a terminal, `llmman run` opens a chat. The usual editing keys work: the arrows, Home and
End, Ctrl-W to delete a word, Up and Ctrl-R for earlier messages. Ctrl-J starts a new line, and `"""` starts
and ends a text of several lines. Ctrl-C drops the line, or stops the reply; Ctrl-D leaves.

| Command | |
|---------|---|
| `/set system TEXT` | Set the system message |
| `/set think VALUE` | `true`, `false`, a variant (see `llmman show`) or `default` |
| `/set parameter NAME VALUE` | Set an option of the request: `temperature`, `top_p`, `min_p`, `top_k`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (text, or a JSON array of texts), `num_predict`, `num_ctx`, `num_thread` |
| `/set format json\|SCHEMA` | Set the format of the replies: `json`, or a JSON schema |
| `/set verbose true\|false` | Print the timings each reply carries |
| `/show` | Show the model and the settings |
| `/clear` | Forget the conversation, not the settings |
| `/bye`, `/exit` | Leave |
| `/help`, `/?` | List the commands |

* `/set system`, `/set parameter NAME` and `/set format` without a value go back to the default. A setting
  lasts until the chat ends and is sent as a field of each request; what the engine cannot do is its error.
* A message can start with a path: if the first word has a second `/`, as in `/etc/hosts`, it is a message.
  For any other message that starts with `/`, type a space first. An unknown command is an error and is not
  sent.
* What you type is stored in `run_history.jsonl` beside the store (`~/.local/share/llmman` by default),
  readable by you alone. Past 1 MiB the older half goes; an input over 64 KiB is not stored.
  `LLMMAN_NOHISTORY=1` turns this off; delete the file to clear it. `serve` keeps
  [a log of its own](configuration.md).

## Raw usage exports

The `llmman usage` table (including `--total`) shows how many matching
replies hit a line or body limit, even if none of their counts survived.
The note is absent when no reply hit a limit.

`llmman usage --json` includes a numeric `limitedReplies` count per group,
or one count for all matching replies with `--total`. A reply that hit a
limit counts once, even if it kept some tokens. If a group lost every
report, its JSON row has zero `requests` and a positive `limitedReplies`.
The text table includes that group only in the note.

`llmman usage --raw` marks a reply that exceeded a line or body limit with
`"overflowed": true`. Any counts the decoder could read still contribute to
totals. If it could read none, the raw row has `"tokens": null` and no cost,
and totals exclude that reply.

Use `llmman usage --raw --limited` to list just the replies that hit a
limit, including those with no counts. The filter also works with summaries
and other filters, for example `llmman usage --limited --since yesterday --by model`.

A request a [hybrid pair](providers.md#hybrid-model-pairs) sent to its hosted
half has `"hybrid"` with the reason: `pinned`, `size`, `queue` or `refused`.
With a [daily cap](providers.md#spending-cap) set, the table ends with today's
total for those requests against it, whatever the filters.

Use a CLI that understands `overflowed` to export `usage.jsonl`. Older CLIs
silently drop the flag and skip rows with null tokens. After a rollback,
you can repeat the export with the newer CLI using the original ledger.

## Model references

Every command and API that takes a model reads it by one rule:

| You type | It means |
|----------|----------|
| `qwen3.5:0.8b` (no slash) | Docker's curated models: `docker.io/ai/qwen3.5:0.8b` |
| `unsloth/Qwen4-35B-A3B-GGUF` (one slash, no host) | Hugging Face: `hf.co/unsloth/Qwen4-35B-A3B-GGUF` |
| `registry.example.com/org/model:tag` | That registry, as written |
| `hf://owner/repo` | Hugging Face, even without a slash |
| `hf.co/owner/repo:dflash` | The DFlash [draft model](tuning.md#draft-models) in that repository; `dflash-Q8_0` names a quant |
| `owner/repo:Q4_K_M@7ae5576…`, `hf.co/owner/repo@main` | Hugging Face at that commit, branch or tag ([details](verification.md#pin-a-hugging-face-commit)) |
| `ms://`, `ngc://`, `s3://`, `gs://`, an absolute path | That source, as written ([credentials](configuration.md#model-source-credentials)) |
| `magnet:?xt=urn:btih:…`, `torrent://<hash>` | BitTorrent ([details](torrent.md)) |
| `https://host/model.torrent`, `/path/model.torrent` | BitTorrent, from that `.torrent` file, as written |
| an `[aliases]` name | Its target ([configuration.md](configuration.md#short-name-aliases)) |

So `ai/qwen3.5:0.8b` is the Hugging Face owner `ai`; write `qwen3.5:0.8b`.

```
llmman pull 'magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=my-model'
```

Quote a magnet link. Peers and trackers see your IP address; see [torrent.md](torrent.md).
A miss names what the reference resolved to.

A client command talks to whatever answers at `LLMMAN_HOST`, a llmman daemon
or an Ollama alike, whatever its version, and starts a local `llmman serve`
only when nothing does (with `LLMMAN_NO_AUTOSTART` set, never: a command
that finds no server fails instead of starting one, for a daemon someone
else manages). `serve`'s options (`--runtime`, `--llama-cpp-version`,
`--vllm-version`, ...) apply only to a daemon that `serve` starts; a running
daemon keeps its build and options until it is restarted. A daemon that
`pull` or `push` has to start checks the inference runtime only once it is
listening; a model loaded meanwhile waits for that.

`resolve` is not listed above because `--help` hides it: it is the hook other
programs call. `llmman resolve REFERENCE` pulls the reference if needed (under
the `[verify]` policy, as `pull`) and prints one line of JSON with the path to
serve (`path`, `format`, and for a GGUF with a projector `mmproj`); the
`vllm-llmman` plugin uses it. `llmman resolve --dir REFERENCE` prints
`{"reference", "dir", "digest", "format"}` instead, where `dir` is the whole
model directory, every layer of the artifact at its packaged path: what
[`llmman-csi`](kubernetes.md) mounts into pods. Both take `--cache DIR` and
`--no-pull`.

`llmman k8s MODEL` prints Kubernetes manifests that serve the model, for
`kubectl apply -f -`; see [kubernetes.md](kubernetes.md#generating-manifests).

## Building images

`llmman build -t REFERENCE [CONTEXT_DIR]` packages the files under
`CONTEXT_DIR` (default `.`) into a local CNCF ModelPack OCI image. By default,
each file is stored in its own uncompressed tar layer (with zeroed header
metadata); pass `--raw` to store each file verbatim as a `*.v1.raw` layer so
its layer digest equals the file's SHA-256, matching what `pull` writes.
Repeatable `-l KEY=VALUE` flags attach manifest annotations.

### Reproducible manifests (`SOURCE_DATE_EPOCH`)

By default, `build` stamps the current UTC time into the image config's
`createdAt` field, so rebuilding identical files yields a new config and
manifest digest each time. Set `SOURCE_DATE_EPOCH` to a non-negative ASCII
Unix timestamp in seconds (per the
[Reproducible Builds specification](https://reproducible-builds.org/specs/source-date-epoch/))
to fix `createdAt` to that RFC 3339 UTC instant:

```sh
SOURCE_DATE_EPOCH=1700000000 llmman build --raw -t registry.example.com/mymodel:v1 ./model-dir
```

Because `build` walks files in sorted name order (`WalkDir::sort_by_file_name`),
sorts layer and manifest annotation keys when serializing, and writes
deterministic zeroed tar headers (or verbatim `--raw` blobs), identical inputs
under the same `SOURCE_DATE_EPOCH` produce identical config and manifest
digests across rebuilds (and across platforms when filenames are ASCII;
non-ASCII ordering follows the host platform's native filename comparison).
Leaving `SOURCE_DATE_EPOCH` unset or empty falls back to the current time; a
non-numeric, signed, or out-of-range value fails the build instead of silently
falling back.

## Licence files

`pull` and `transfer` keep the licence files at the top of a Hugging Face
repository: `LICENSE`, `LICENCE`, `NOTICE`, `USE_POLICY` and `USAGE_POLICY`, in
any case, with no extension, `.txt` or `.md`.

Some repositories, often GGUF or quantized ones, leave out the licence of the
original model. `transfer --license-file PATH` adds it from disk, stored like
one found in the source. The option is repeatable, the file must have one of
the names above, and it replaces a file of the same name in the source:

```sh
llmman transfer --license-file ./LICENSE hf.co/owner/model-GGUF registry.example.com/owner/model:v1
```

Repeating the command pushes nothing until the source or a licence file
changes. A registry source is copied unchanged, so it does not take the option.
For `build`, put the licence file in `CONTEXT_DIR`.

`transfer --draft hf.co/owner/model-draft` stores a [draft
model](tuning.md#draft-models) from another repository with the model. One in the
model's own GGUF repository is taken along without it.
