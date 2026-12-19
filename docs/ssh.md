# Moving models over ssh

`llmman push` and `llmman pull` take a second kind of reference: a model on
another machine that runs llmman. Like `git push` and `git pull` over ssh, but
the model store has names rather than per-path repositories, so you name the
model, not a directory.

```console
$ llmman push alice@gpubox:gemma4                  # the local gemma4, to alice's store, same name
$ llmman pull alice@gpubox:gemma4                  # alice's gemma4, into the local store
$ llmman push ssh://alice@gpubox:2222/gemma4:q4    # ssh:// form: a port, or an ssh_config alias
$ llmman pull ssh://gpubox/gemma4
$ llmman push alice@gpubox:gemma4 --as team/gemma4 # a different name at the other end
$ llmman list alice@gpubox:                        # what that store holds
$ llmman list alice@gpubox:gemma                   # only the models matching gemma
```

The way llmman starts ssh, names and quotes the remote command, relays what the
remote prints and reports failures is modelled on git's ssh transport (the
"URLS" section of git-fetch, `ssh.variant`, `core.sshCommand`, `GIT_SSH` and
`GIT_SSH_COMMAND` in git-config and git, and the remote-command rules of
`git push --receive-pack`). The data that crosses the link is **not** git's:
llmman's wire protocol is its own and independent of git's, and nothing in it
is compatible with, or similar to, git's pack protocol. The table in
[Differences from git](#differences-from-git) lists each convention and what was
done with it.

Nothing runs on either side besides ssh and llmman: no daemon, no registry, no
extra open port. The remote only has to have `llmman` where a non-interactive
ssh session finds it (see [Finding llmman on the remote](#finding-llmman-on-the-remote)).

The text after the first colon is the model reference, tag included:
`alice@gpubox:gemma4:q4` is the model `gemma4`, tag `q4`. It is resolved by the
same rules as anywhere else (shortnames, the default tag), by whichever end
looks the model up. There is no remote delete: this transfers, it does not
administer.

## What is a remote

Only these spellings are ssh remotes:

| spelling | host | port | model | notes |
|---|---|---|---|---|
| `user@host:model` | `host` | ssh default | text after the first colon | `alice@gpubox:gemma4:q4` is model `gemma4`, tag `q4` |
| `user@[::1]:model` | `::1` | ssh default | text after the `]:` | IPv6 literal in brackets; the brackets are removed before ssh sees it |
| `user@[host:2222]:model` | `host` | 2222 | text after the `]:` | the bracketed `host:port` form of the scp-like syntax |
| `ssh://[user@]host[:port]/model` | `host` | `port` | path after the first `/` | `ssh://gpubox:2222/gemma4:q4` |
| `ssh://[user@][::1][:port]/model` | `::1` | `port` | path after the first `/` | `ssh://u@[2001:db8::1]:22/gemma4` |

`%XX` escapes are decoded in the `ssh://` form, per component, after the URL has
been split, and the decoded text is checked like any other (an escaped `-`,
newline or `/` cannot change what a component means). A trailing `:` with no
port (`ssh://host:/m`) means the default port. `user@` is required in the
scp-like form, because without it `host:thing` cannot be told from `name:tag`. A
bare `host:thing` is never a remote, and neither is `[::1]:model`.

What counts as "a local path that merely contains a colon" is decided the way
git decides it: if a `/` comes before the first colon, the argument is not an
scp-like remote (`./u@h:m`, `dir/u@h:m`, `/models/some@dir:file.gguf`), and a
Windows drive path (`C:\models\u@h:m`) is not one either. Other schemes
(`http://u@h/m`, `hf://owner/repo`, `s3://...`, `magnet:?...`, `git+ssh://...`) are not ssh
remotes. Registry references that contain `@` or `:` are never mistaken for ssh:
`name@sha256:<hex>` and any `@` followed by a digest algorithm name,
`docker.io/ai/m@sha256:<hex>`, `host:5000/repo:tag`, `localhost:5000/x`,
`127.0.0.1:5000/m@sha256:00`, `owner/repo:Q4_K_M@main` (the `@` comes after the
first colon). The unit tests keep these as tables.

`user@host:` with an empty model is an error for `push` and `pull` ("name the
model to push, as in user@host:gemma4"), the analogue of git refusing a path-less
scp-like URL. For `list` it means the whole remote store.

A spelling that looks like a remote but is unsafe is an error, not a registry
reference, and ssh is not started:

| hostile input | what happens |
|---|---|
| host or user starting with `-` (`u@-oProxyCommand=sh:m`, `-x@h:m`, `ssh://-x/m`, `ssh://u@-h/m`), also behind `%2D` | refused: "starts with '-'" |
| newline, tab, space or any control character in host, user or model, raw or as `%0a`, `%00`, `%20` | refused |
| shell or ssh metacharacters in host or user (`;`, `$`, backtick, `|`, `&`, quotes, backslash, a second `@`) | refused: only letters, digits and `. _ - +` (brackets for IPv6) |
| empty user, empty host, an unterminated `[`, text after `]` | refused |
| a port that is 0, above 65535, signed, not a number | refused |
| a model starting with `-`, containing whitespace or a control character, longer than 512 bytes, with a malformed `%` escape or bytes that are not UTF-8 | refused |
| a host or user longer than 255 bytes | refused |

On top of that, ssh is always started with an argument vector (never a shell
string built from your input), with `--` before the destination, and the model
name is never part of the remote command line: it travels inside the protocol.
(Git's own protections are the same in spirit: it refuses hosts that begin with
`-` and puts `--` before the host.)

`--as NAME` names the model differently at the destination (the remote on a
push, the local store on a pull). The flags for how ssh runs apply to the ssh
forms only; given with a registry reference they are an error rather than
silently ignored. `llmman push` and `llmman pull` of registry references are
unchanged.

## What moves

The whole reachable graph of the model: its manifest, config and every layer; for
an image index (a multi-manifest model) every child manifest the sender holds,
with all their blobs. There is no platform selection: whatever the index lists
and the store holds is sent, and children the store does not hold (an index may
name platforms nobody pulled) are skipped with a note, as they are skipped
everywhere else. The remote keeps the names, tags and every manifest
annotation, because it receives the manifests byte for byte.

Cosign signatures travel with the model: the `sha256-<hex>.sig` artifacts the
sender holds for any manifest in the graph are copied (and merged into a
signature tag the receiver already has, never replacing it).

## How it works

The client runs the system `ssh` with an argument vector (never a shell string
built from your input). For the OpenSSH family:

```text
ssh [your --ssh-arg options] -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
    -o ClearAllForwardings=yes -o ForwardX11=no -o Compression=no [-o BatchMode=yes] \
    -T [-4|-6] [-p PORT] -- [user@]host <remote command>
```

so `~/.ssh/config`, the agent, keys, `ProxyJump`, `ControlMaster`, `known_hosts`
and password or passphrase prompts on your terminal all work as for any ssh. Host
and user are validated first and `--` precedes the host, so neither can be read as
an ssh option. A dead link fails after about a minute instead of hanging
(`ServerAliveInterval`; git sets no default, llmman keeps one because a model
transfer is long). Compression is off because weights do not compress
(`--ssh-compression` or `LLMMAN_SSH_COMPRESSION=1` turns it on).

### Choosing the ssh program

Highest first; the first one that is set wins:

| order | source | meaning |
|---|---|---|
| 1 | `--ssh-command COMMAND` | a command line run through the shell with the destination and remote command appended (like `GIT_SSH_COMMAND`) |
| 2 | `--ssh PROGRAM` | a program run directly, no shell |
| 3 | `LLMMAN_SSH_COMMAND` | as `--ssh-command` |
| 4 | `ssh.command` in `llmman.conf` | as `--ssh-command` (like `core.sshCommand`) |
| 5 | `LLMMAN_SSH` | a program run directly (like `GIT_SSH`) |
| 6 | `ssh` on `PATH` | |

The whole command line of 1, 3 and 4 goes through `sh -c` with the arguments
appended as `"$@"`, so quoting works as in a shell; the host and the remote
command are separate arguments, never part of that text. An empty variable counts
as unset. `LLMMAN_SSH` (and `--ssh`) keep the meaning they had; nothing was
renamed.

The *variant* decides how options are spelled for the program:

| variant | when | port | IP version | other |
|---|---|---|---|---|
| `ssh` | program is named `ssh`, or an unknown program that answers `-G` with success | `-p` | `-4`, `-6` | `-o` options, `-T`, `--` before the host |
| `plink` | program named `plink` (`putty` by setting) | `-P` | `-4`, `-6` | `-C` for compression, `-batch` with `LLMMAN_TERMINAL_PROMPT=0`, no `--` |
| `tortoiseplink` | program named `tortoiseplink` | `-P` | `-4`, `-6` | `-batch` always |
| `simple` | an unknown program that does not answer `-G` | refused | refused | host and command only |

It comes from, in order, `--ssh-variant`, `LLMMAN_SSH_VARIANT`, `ssh.variant` in
`llmman.conf` (`auto`, `ssh`, `plink`, `putty`, `tortoiseplink`, `simple`), then
the program's name (from the first word of a command line), then the `-G` probe.
Options the `simple` variant cannot pass (a port, `-4`/`-6`, compression) are an
error rather than silently dropped.

Other environment and config keys: `LLMMAN_SSH_ARGS` or `ssh.args` (extra
arguments, split on whitespace; `--ssh-arg` overrides them), `LLMMAN_SSH_COMPRESSION`
or `ssh.compression`, `LLMMAN_TERMINAL_PROMPT=0` (ask the program not to prompt:
`-o BatchMode=yes` or `-batch`), `LLMMAN_SSH_ALLOW=never` or `ssh.allow = "never"`
(switch ssh transfers off on this machine, like git's protocol allow list).

The remote command runs the hidden `llmman store-serve --stdio`. It speaks
a versioned, length-prefixed binary protocol on stdin and stdout and writes a
start marker before anything else, so what a login shell prints on stdout (a
banner, an rc file's echo) is skipped, up to 1 MiB of it.

What ssh and the remote command write to stderr reaches your terminal line by
line. Lines that arrive after the remote llmman has said hello are the remote
llmman's (or the remote shell's, once llmman runs), and are shown behind
`remote: `, so a remote message cannot be taken for a local one; ssh's own
end-of-session notices (`Connection to host closed.`) are not prefixed. What
arrives before the hello is ssh's own output (host key notices, warnings) and the
remote shell's start-up output; it is shown as it is. The last few lines are kept
for the error message when the command fails.

### The protocol

The protocol is llmman's own. It is independent of git's wire protocol: no
pkt-lines, no capability advertisement or version passing in the git style, no
sideband. Only the way it is carried (a process started through ssh whose stdin
and stdout are the session) follows git.

```text
frame = kind u8 | length u32 (big endian) | payload   (payload at most 16 MiB)

server -> client   marker, HELLO {protocol, version, caps}
client -> server   HELLO, then PUSH {name, force} | PULL {name} | LIST {filter}
```

The end that holds the model is the *sender*, the other the *receiver*; the same
code runs for both directions:

```text
sender                                      receiver
  OFFER: the manifests and the small blobs   validate every claim, apply the [verify]
  (config, signature payloads) inline   ->     policy, check disk space
                                        <-   NEED: the blobs it lacks   (or RESULT: nothing to do)
  small blob: BLOB_BEGIN DATA.. BLOB_END ->  stage, sha256, rename into blobs/        -> BLOB_OK
  large blob: the recipe (chunk ids)     ->  which chunks does it already have?
                                        <-   PLAN: stream from byte N, or only these chunks
              DATA.. | CHUNK.. BLOB_END ->   pending chunks or a partial file, assemble, verify -> BLOB_OK
  COMMIT                                ->  manifests, signature tags, the tag last
                                        <-   RESULT
```

Large blobs (1 MiB and up) use the **hub's chunk negotiation** (see
[hub.md](hub.md#the-hub-protocol-chunk-aware-push-and-pull)): the content-defined
chunker, the recipe format and the chunk index are the hub's, not a second copy,
so a push to a machine that holds a similar model sends only the chunks that
differ. The receiver chooses per blob: when most of the blob is new it is
streamed whole from the first byte it lacks (resumable by byte, cheaper than
splitting); when most of it is shared only the missing chunks are sent. Both ends
keep the sidecar `<store>/hub/` that the chunk index lives in (it is derived data,
safe to delete, see hub.md); the first transfer that needs it indexes the blobs
already in the store.

Many things are in flight at once: the sender asks about the next large blob while
it streams the current one, reads the following frame from disk on a helper
thread, and the receiver finishes (hashes, assembles, renames) one blob on a
second thread while the next arrives. Memory is bounded: a few frames, the recipes
of two large blobs, and the helper threads' queues.

### Version policy

`protocol` is an integer, 1 today (a mismatch exits with status 5). Both ends must agree; the HELLO frames are
exchanged first and are the same shape in every version, so a mismatch is always
reported as one line telling you which side to upgrade:

```text
llmman 0.9.0 on alice@gpubox speaks ssh transfer protocol 2, this llmman (0.8.0) speaks 1: upgrade llmman here
```

A remote without llmman, or one too old to have `store-serve`, is reported the
same way (see Troubleshooting). A new protocol version means a new integer; the
old one is not kept alive indefinitely, so keep both ends within a release or two
of each other.

## Safety and trust

**The ssh channel authenticates the machine and the account; it says nothing
about who made the model.** What it adds is a private, authenticated transport
(host keys, your keys). Whether a model is *trusted* is the `[verify]` policy's
job, as for any pull.

The receiving end applies the same `[verify]` signature policy a registry pull
does, with the same decisions, messages and exit status, before any blob moves:
the offer carries the model's cosign signature artifacts, and they are checked
against the trusted keys the rule for that reference names (`keys`; a keyless
`issuer`/`subject` rule needs a registry, so it is reported as not checkable here
and refuses under `enforce`). A model the policy refuses stores nothing: no blob, no manifest,
no tag. Split-GGUF shards are validated as after a pull, before the tag is
written; that check needs the shards, so a model it refuses leaves its blobs in
the store untagged, where the next garbage collection (`llmman rm`, startup prune)
removes them. Hugging Face style `sources = "deny"` does not apply: a model arriving
over ssh is judged by its signatures, not by where it came from.

Sizes, counts and names from the other end are bounded and validated; the
server end treats the client as untrusted:

* names must be registry-style references: no absolute path, no URI, no `..` or
  empty or `.` segment, no `@` digest pin, no NUL or control character, at most
  512 bytes; the default tag is filled in;
* every digest is `sha256:<64 hex>`, every blob and manifest is hashed on receipt
  and must match the name it was offered under, and only blobs the receiver asked
  for are accepted;
* frames are at most 16 MiB, manifests at most 4 MiB, an offer at most 1024
  manifests, 50 000 blobs and 8 MiB of inlined blobs, a recipe at most 128 MiB;
* it only touches the llmman store of the account it runs as (found the way any
  llmman command finds it: `LLMMAN_MODELS`, the config, the platform default);
* a push **does not replace** a tag that holds a different manifest unless you
  pass `--force`: it fails with both digests and the hint; pushing identical
  content is a no-op reported as `Everything up-to-date`. The check and the write are
  one step under the store's reference lock, so two concurrent pushes cannot both
  win silently;
* before transferring it checks free space where the receiving store lives and
  fails early with what is needed and what is available (the same check a pull
  makes).

A connection that drops mid-transfer leaves no partial blob visible and no tag
changed: blobs are written to a temporary file beside their destination, hashed,
`fsync`ed, renamed into `blobs/sha256/`, and the directory is synced; manifests
and the tag are written last. What was already received is kept under its content
address, so the next run resumes (see below).

A pull replaces a local tag the way every pull does.

## Resume and de-duplication

Resume state is content addressed, so it needs no session ids and survives a
different connection:

* a chunk is kept under its id until the blob that needs it is assembled;
* a blob received whole is kept as a partial file named by its digest, and the
  next run is told to continue from its length (partial files older than a week
  are removed).

Run the same command again after an interruption and it carries on.

Nothing the other side already has is sent: blobs it holds are skipped by digest
(`Everything up-to-date` when everything and the tag match), and for a similar model
only the changed chunks cross the link. `llmman push` prints how much blob data
was sent.

### Measured

A 256 MiB safetensors file (v1) and a fine-tune of it (v2: 2% of the bytes changed, in eight
scattered 640 KiB runs), `llmman` release build, over loopback to an unprivileged `sshd` on
the same machine (AMD Ryzen 7 5700U, ext4 without reflink, a disk shared with other jobs).
Wall seconds per command, five runs, each from empty stores. The disk column is the write
speed (`dd` of 64 MiB with `fsync`, three times) just before the run: this host's disk
varied from 6 to 280 MB/s while these ran, and the numbers follow it, because every blob is
made durable (`fsync`) before it is published. `ssh cat` is 256 MiB through the same sshd
into `/dev/null`, the ceiling for any transfer over this link.

| run | disk MB/s | `ssh cat` | push v1 (cold) | push v1 again | push v2 | pull v1 | pull v2 onto v1 |
|---|---|---|---|---|---|---|---|
| 1 | 8, 6, 12 | 0.67 | 33.06 | 0.25 | 22.98 | 1.67 | 1.10 |
| 2 | 277, 264, 279 | 0.59 | 1.35 | 0.24 | 1.07 | 1.32 | 0.99 |
| 3 | 279, 279, 280 | 0.60 | 1.41 | 0.24 | 1.03 | 1.38 | 1.00 |
| 4 | 272, 272, 273 | 0.61 | 1.39 | 0.24 | 1.03 | 1.51 | 5.57 |
| 5 | 38, 45, 47 | 0.59 | 6.34 | 0.25 | 13.55 | 13.61 | 14.94 |

On a fast disk the cold push runs at about 190 MB/s, 2.3 times slower than the raw ssh
pipe: the receiving end hashes (SHA-256), chunks and `fsync`s what it takes in. It does not
win against a plain `scp` of one file on this link; what it adds is below.

What crossed the link (`llmman` prints it; the counts are bytes of blob data, framing aside):

| transfer | blob data sent | of a 268.4 MB file |
|---|---|---|
| push v1, empty remote | 268.4 MB | 100% |
| push v1 again | 0 B (`Everything up-to-date`) | 0% |
| push v2 (5.2 MB of it changed) | 6.7 MB, 89 chunks | 2.5% |
| pull v2 into an empty store | 268.4 MB | 100% |
| pull v1 into a store that holds v2 | 6.7 MB, 88 chunks | 2.5% |

An incremental push only wins on wall time when the link is slower than the fixed local cost
of assembling and checking the file (about 1 s here, the table above): below roughly 250 MB/s
on this machine, which is every real network.

Resume: the first push of v1 was killed (`kill -9`) after 2.2 s with 57 MB of the weights
received; the next run sent 209.7 MB, the 268.4 MB file less the 58.7 MB already there, and
finished.

In tests (`cargo test --lib hub::ssh`, in one process): a 64 KiB edit in an 8 MiB model pushes
under 1 MiB, an interrupted 12 MiB push resumes sending under 9 MiB after 5 MiB had gone, and a
flipped byte anywhere in a blob or chunk is refused and publishes nothing.

## The remote command and where llmman is found

Like git running `git-receive-pack` or `git-upload-pack` through the remote
shell, llmman runs `llmman store-serve --stdio` through the remote user's
non-interactive shell. By default it is a small fixed POSIX script that looks for
llmman in this order: `llmman` on `PATH`, then `$HOME/.local/bin/llmman`,
`/usr/local/bin/llmman`, `/opt/homebrew/bin/llmman`,
`/home/linuxbrew/.linuxbrew/bin/llmman`, `$HOME/.cargo/bin/llmman`,
`/usr/bin/llmman`, and runs the first one it finds. It is wrapped in
`sh -c '...'` and contains no `!` or backslash, so it reads the same under
bash, zsh, dash, fish and csh/tcsh (history expansion of `!` is the one thing
that breaks a quoted command in csh; the default command has none).

To name the binary yourself, use `--remote-llmman PATH`, `LLMMAN_REMOTE_LLMMAN`
or `ssh.remote_llmman` in `llmman.conf` (the analogue of `git push --receive-pack`
and `remote.<name>.receivepack`; flag beats environment beats config). The path
is used as given and quoted for the remote shell the way git quotes a path: in
single quotes, an embedded `'` written `'\''`, an `!` written `'\!'`, and a
leading `~/` left outside the quotes so the remote shell expands it. The quoting is
tested against a real `sh` for spaces, quotes, `$()`, backticks, newlines and
`*`. The model name is never in the command line, so it needs no quoting.
Only the path is quoted: do not put arguments in it. A Windows remote needs the
override (the search uses `sh`): point it at `llmman.exe`.

A remote account whose login shell is csh or fish works, because the remote
command is passed to the shell as one string and only uses single quotes and
`sh -c`; if the login shell is something that cannot run a command string at all
(a restricted shell, `nologin`), ssh itself reports it and llmman shows ssh's
message.

## Output, progress and exit status

| flag | meaning |
|---|---|
| `-n`, `--dry-run` | work out what would be sent (push) or received (pull) and transfer nothing; it prints the blobs and bytes missing at the destination (counted whole; a chunk exchange may send less of the large ones) or `Everything up-to-date` |
| `-q`, `--quiet` | print only errors and warnings (no summary, no progress) |
| `--progress` | show progress even when stderr is not a terminal |
| `--no-progress` | show no progress, even on a terminal |

Progress goes to stderr and is shown only when stderr is a terminal unless
`--progress` is given; the summary goes to stdout. These flags apply to ssh
remotes only; registry `push` and `pull` are unchanged and refuse them.

A dry run asks the destination the same question a real transfer asks (so it
applies the signature and deny policy and checks disk space) and then drops the
connection before any data moves; the destination commits only on the final
frame, so nothing changes. Pushing to a destination that already holds the same
manifest prints `Everything up-to-date (<model> on <host>)`.

The summary names what moved: `Pushed <model> to <host>: <digest> (new tag |
tag moved from <digest>); <bytes> of blob data in <n> chunks, <bytes> through
ssh`. The "through ssh" figure counts framing too. A push learns the previous tag
digest from the receiver, a pull from its own store.

Exit status:

| status | meaning |
|---|---|
| 0 | done, or nothing to do |
| 1 | any other failure (the same status every llmman command uses): policy refusals, digest mismatch, no such model |
| 2 | usage error (bad flags) |
| 3 | the destination declined: the tag already holds other content (use `--force`), or no room |
| 4 | ssh could not reach or log in to the remote, or exited with an error before the transfer started |
| 5 | no usable llmman on the remote: missing, too old, or a protocol version it does not share |
| 6 | the connection ended or broke during the transfer |

Failures print the reason and, for ssh failures, ssh's last line and a hint, in
the manner of git's "Could not read from remote repository":

```text
Error: could not read from alice@gpubox: ssh failed (alice@gpubox: Permission denied (publickey).)
Please make sure you have the correct access rights and that llmman is installed on the remote machine.
```

and for a connection that broke, the ssh exit status and its last line are added
(`could not finish the transfer with alice@gpubox (ssh exited with status 255: client_loop: send disconnect: Broken pipe)`).

## Interruption and cleanup

* ssh is started as a child process and always reaped: normal end, error and
  drop all wait for it, so no zombie is left.
* A signal (Ctrl-C, `kill`, a hangup) that stops llmman during the transfer also
  stops the ssh child, so a hung connection does not outlive the command. The
  same holds for the `-G` probe used to detect the variant.
* Closing llmman's end of the pipe is what tells the remote to stop; a dropped
  connection leaves no partial blob visible and no tag changed (see above).
* A broken pipe is an error, not a crash (llmman does not die of `SIGPIPE`).
* `ServerAliveInterval=15` with four misses ends a dead link; git sets no default,
  llmman keeps this one. `ConnectTimeout` is left to your ssh configuration.

## Flags and environment

| flag | environment | `llmman.conf` `[ssh]` | meaning |
|---|---|---|---|
| `--as NAME` | | | name at the destination (remote for push, local for pull) |
| `--force` (push) | | | replace a tag that holds a different manifest |
| `--ssh PROGRAM` | `LLMMAN_SSH` | | ssh program, default `ssh` |
| `--ssh-command CMD` | `LLMMAN_SSH_COMMAND` | `command` | shell command line instead of the program |
| `--ssh-variant V` | `LLMMAN_SSH_VARIANT` | `variant` | `auto`, `ssh`, `plink`, `putty`, `tortoiseplink`, `simple` |
| `--ssh-arg ARG` (repeatable) | `LLMMAN_SSH_ARGS` (whitespace separated) | `args` | extra arguments, placed before the defaults so they win |
| `--ssh-compression` | `LLMMAN_SSH_COMPRESSION=1` | `compression` | let ssh compress |
| `--remote-llmman PATH` | `LLMMAN_REMOTE_LLMMAN` | `remote_llmman` | llmman on the remote |
| `-4`, `-6` (`--ipv4`, `--ipv6`) | | | restrict ssh to one address family |
| | `LLMMAN_TERMINAL_PROMPT=0` | | ask ssh not to prompt (`BatchMode`) |
| | `LLMMAN_SSH_ALLOW=never` | `allow` | switch ssh transfers off here |
| `-n`, `-q`, `--progress`, `--no-progress` | | | see above |

For example, a jump host: `llmman push alice@gpubox:gemma4 --ssh-arg=-J --ssh-arg=bastion`.
The config keys are set with `llmman config set ssh.command "ssh -F ~/.ssh/work"`.

### Named remotes (not added)

git has `git remote add name url`. llmman does not: `llmman push gpubox:gemma4`
cannot be told apart from the model `gpubox` with tag `gemma4`, and `ssh_config`
host aliases already give a short name (`llmman push ssh://gpubox/gemma4`, or
`alice@gpubox:gemma4` with `Host gpubox` in `~/.ssh/config`). The user@host:
form stays the only scp-like spelling.

## Differences from git

| convention | git | llmman |
|---|---|---|
| URL forms | `ssh://[user@]host[:port]/path`, `[user@]host:path`, bracketed IPv6 | same: `ssh://`, `user@host:model`, `user@[::1]:model`, `ssh://[::1]:2200/model` (adapted: `user@` is required in the scp-like form, and the "path" is a model reference) |
| path-less URL | error | same for push and pull; for `list` it means the whole store |
| a local path with a colon | a `/` before the first colon makes it a path | same, plus registry references (`host:5000/repo`, `name@sha256:...`) are never ssh |
| percent escapes | decoded in `ssh://` URLs | same, per component, then validated |
| hostile hosts and users | host beginning with `-`, newlines refused; `--` before the host | same, plus whitespace, control characters, shell metacharacters and length limits refused; the model name is not on the command line |
| ssh program | `GIT_SSH`, `GIT_SSH_COMMAND`, `core.sshCommand` | `LLMMAN_SSH`, `LLMMAN_SSH_COMMAND`, `ssh.command`, plus flags; same precedence among them |
| variants | `ssh.variant`: auto, ssh, simple, plink, putty, tortoiseplink | same names (`putty` is an alias of `plink` here); `-G` probe for unknown programs |
| port, IPv4/6 | `-p`/`-P`, `-4`/`-6` by variant | same |
| terminal prompts | `GIT_TERMINAL_PROMPT=0` adds `BatchMode` | `LLMMAN_TERMINAL_PROMPT=0` |
| remote command | `git-receive-pack`/`git-upload-pack` through the remote shell, single-quote quoting | `llmman store-serve --stdio`; same quoting rules; the model name is carried in the protocol instead |
| remote command override | `--receive-pack`, `--upload-pack`, `remote.<name>.receivepack` | `--remote-llmman`, `LLMMAN_REMOTE_LLMMAN`, `ssh.remote_llmman` (adapted: one binary for both directions) |
| fallback locations | none (relies on `PATH`) | adapted: `PATH`, then a documented list of install directories |
| csh/fish login shells | documented; quoting must survive them | the default command avoids `!` and backslashes; the override path is quoted for them |
| wire protocol | pkt-lines, capabilities, sideband, `GIT_PROTOCOL` version passing | intentionally different: llmman's wire protocol is independent of git's; nothing in it is compatible with git's |
| remote stderr | passes through ssh unmodified; sideband messages shown as `remote: ...` | adapted: lines after the remote llmman said hello are shown behind `remote: ` |
| failure text | `fatal: Could not read from remote repository.` plus a permissions hint | adapted: `could not read from <host>: ssh failed (<ssh's last line>)` plus the same kind of hint; distinct exit statuses |
| exit status | 128 for fatal errors, 1 for refusals | intentionally different: 1, 3 (declined), 4 (ssh), 5 (no usable llmman), 6 (connection lost); usage errors are 2 |
| progress | only on a terminal; `--progress`, `--quiet`, `--no-progress` | same |
| `--dry-run` | lists what would be pushed | same: counts and bytes missing |
| `--force` | allows non-fast-forward | allows replacing a tag that holds other content (there is no history to fast-forward) |
| `--force-with-lease` | refuse if the remote ref moved | not added: the receiver already refuses a tag that moved under the push, atomically with the write |
| "Everything up-to-date" | printed for no-ops | same words |
| named remotes | `git remote add` | not added (ambiguity with `name:tag`, see above) |
| no default keepalive | none | intentionally different: `ServerAliveInterval=15`, because a model transfer is long |
| concurrency and interruption | killing git kills ssh through the process group | adapted: a signal stops llmman and the ssh child; ssh is always reaped |

The git documentation pages behind the rows are `git-fetch` and `git-push` (URLS,
`--dry-run`, `--force`, `--progress`, `--quiet`, `--receive-pack`), `git-config`
(`core.sshCommand`, `ssh.variant`), the environment section of `git` (`GIT_SSH`,
`GIT_SSH_COMMAND`, `GIT_TERMINAL_PROMPT`) and `gitprotocol-common` for what is
deliberately not copied.

## A running daemon

The store is read on demand by `list`, `show`, `run` and `serve`, so a model that
has just arrived is visible to a daemon already running on the receiving side
without a restart. The transfer needs no daemon on either side, and does not talk
to one.

## Troubleshooting

* **`llmman was not found on user@host`**: llmman is not on the non-interactive
  `PATH` of that account (many shells only extend `PATH` in files read by login or
  interactive shells) and not in the usual locations. Check with
  `ssh user@host 'command -v llmman'`, or pass `--remote-llmman /full/path`.
* **`the llmman on user@host is too old for ssh transfer`**: it predates
  `store-serve`. Upgrade it.
* **A banner or an rc file prints on stdout**: skipped automatically. If a rc file
  prints more than 1 MiB, or starts something that never exits, move it behind an
  interactive-shell test (`[[ $- == *i* ]]`).
* **`Host key verification failed` or an authenticity prompt**: this is ssh's
  doing and happens on your terminal as for any ssh; accept the key once with
  `ssh user@host true`.
* **A passphrase or password prompt** appears on the terminal. Use an agent
  (`ssh-add`) for scripts; for `BatchMode` pass `--ssh-arg=-oBatchMode=yes`.
* **Large models over flaky links**: keepalives (`ServerAliveInterval=15`, four
  misses) end a dead connection instead of hanging, and the next run resumes. For
  a link that drops idle connections use `--ssh-arg=-oServerAliveInterval=5`.
* **`could not read from user@host: ssh failed (...)`** (exit status 4): ssh itself
  failed (its exit status 255); the text in brackets is ssh's last line, as for
  git's "Could not read from remote repository". Check the host, your keys and the
  account by running the same `ssh` command by hand.
* **`the connection ... was lost` / `could not finish the transfer`** (exit status
  6): the link dropped. The message adds ssh's exit status and last line. Run the
  command again; the transfer resumes.
* **Lines starting with `remote:`** are what the remote llmman (or its shell)
  wrote to stderr after the session started.
* **The remote login shell is csh, tcsh or fish**: works with the default command.
  With `--remote-llmman`, the path is quoted for such shells; keep it free of
  arguments.
* **`ssh transfers are switched off here`**: `LLMMAN_SSH_ALLOW=never` or
  `ssh.allow = "never"` is set.
* **`the ssh command ... broken quoting`**: `--ssh-command`, `LLMMAN_SSH_COMMAND`
  or `ssh.command` has an unbalanced quote. The command line is run by `sh`, so
  Windows needs `--ssh` (a program, no shell) or Git for Windows' `sh`.
* **`already exists with a different manifest`**: the tag is taken by other
  content on the receiver. Use `--as` for another name, or `--force` to replace it.
* **Windows and macOS**: the client needs an ssh client (`ssh.exe` ships with
  Windows 10 and later). The remote end runs wherever llmman runs.

## Tests

`cargo test --lib hub::ssh` runs the client and the server end in one process over
real pipes, with fault injection (a cut stream, a flipped byte, a hostile peer).
`cargo test --test ssh` runs the real binary through fake `ssh`, `plink` and
wrapper programs that record their exact argument vector and execute the remote
command locally under another store (program and variant selection, `remote:`
relay, dry run, exit statuses, a hung ssh killed with llmman). `LLMMAN_SSH_E2E=1
LLMMAN_E2E_TARGET=user@host packaging/ssh-e2e.sh` checks the same against a real
sshd; it builds small synthetic models from a seeded generator, uses throwaway
stores on both ends and prints PASS or FAIL for each check.
