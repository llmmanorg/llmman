# Contributing to llmman

Contributions of any size are welcome: code, docs, bug reports, and testing on hardware we lack.

## Where to start

- Pick a [good first issue](https://github.com/llmmanorg/llmman/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  and say on the issue that you are taking it.
- Ask questions and float ideas in [Discussions](https://github.com/llmmanorg/llmman/discussions).
- Read [AGENTS.md](AGENTS.md), our short development guidelines.

Where things are:

| Path | What it is |
|---|---|
| `src/` | The Rust code. Each command has its file in `src/cmd/`; the server is in `src/cmd/serve/` |
| `go-shim/` | Go code for registry access, compiled into the binary |
| `app/` | Source of the web UI and the mobile apps |
| `webui/` | The web UI exported from `app/`. Do not edit it by hand |
| `desktop/`, `csi/` | The desktop tray app (its own crate) and the Kubernetes CSI driver (its own Go module) |
| `docs/` | User documentation |
| `tests/` | Integration tests. Unit tests live in `src/` |

## Build and test

You need:

- Rust, with `rustfmt` and `clippy`. CI uses 1.101.0 (`RUST_VERSION` in
  [ci.yml](.github/workflows/ci.yml)); another version may give different lints.
- Go 1.27.3 or newer.
- A C compiler, such as `gcc`. On Windows, the MSVC build tools and LLVM (`clang`, `llvm-ar`, `llvm-objcopy`).

The first build downloads dependencies, so it needs a network connection. From the repo root, build
llmman (the binary is `target/release/llmman`), then run the Rust checks CI runs:

```sh
cargo build --release
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --lib --bins
cargo test --doc
```

For a change in `go-shim/`, run these there (`gofmt` should list no files):

```sh
gofmt -l .
go test -tags docker ./...
```

For a change in `app/`, install Node.js (CI uses version 26), run these there, and commit the updated `webui/` too:

```sh
npm ci
npm run check
npm run export-web -- ../webui
```

CI runs more checks on your pull request. If you cannot run something locally, say so in the pull request.

## Send a change

1. Fork the repo and make a branch from `main`.
2. Keep the change small and about one thing. Add a test for a bug fix or new behavior, and update `docs/` if users will notice.
3. Put it in one commit, with a title like `fix(run): read all of stdin and join it to the prompt`.
4. Open a pull request, ready for review. Say briefly what changed and how you tested it.
5. For review feedback, amend the commit and force-push your branch.

Please do not add binary files such as images, archives or fonts.

## Report a bug

Search the [open issues](https://github.com/llmmanorg/llmman/issues) first, then open a new one with:

- The output of `llmman --version` and `llmman gpu-discover` (the GPU support and memory llmman finds).
- Your operating system and CPU type, and how you installed llmman.
- The exact command, the model, what you expected and what happened.
- The server's output, if it is involved. When llmman started the server in the background, that is
  `serve.log` in `~/.local/share/llmman/` (Linux, macOS) or `%LOCALAPPDATA%\llmman\` (Windows).
  If `LLMMAN_MODELS` was set and not blank when the server started, it is in the parent directory of
  that store; otherwise, if `XDG_DATA_HOME` was an absolute path then, it is in `$XDG_DATA_HOME/llmman/`.
  Remove keys and anything private first.
