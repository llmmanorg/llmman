# llmman RPM (Fedora)

`llmman.spec.in` is the template of `llmman.spec`, which builds llmman from the GitHub tag archive without network
access, following the Fedora Packaging Guidelines for
[source URLs](https://docs.fedoraproject.org/en-US/packaging-guidelines/SourceURL/),
[Rust](https://docs.fedoraproject.org/en-US/packaging-guidelines/Rust/) and
[Go](https://docs.fedoraproject.org/en-US/packaging-guidelines/Golang/).

| Source | What | Where it comes from |
|---|---|---|
| `Source0` | the tag archive `llmman-<version>.tar.gz` | `https://github.com/llmmanorg/llmman/archive/refs/tags/v<version>.tar.gz` |
| `Source1` | `llmman-<version>-vendor.tar.zst`: `vendor/` (crates) and `go-shim/vendor/` (Go modules) | release asset of tag `v<version>`, made by `vendor.sh` in CI (`publish-rpm-sources`) |
| `Source2` | `llmman-mark.png`, the web UI's mark | the `docs-assets` release, as `build.rs` fetches it |

## Build an SRPM locally

```sh
cd packaging/rpm
./vendor.sh --version 0.1.809 --out-dir ~/rpmbuild/SOURCES   # also renders llmman.spec there
cd ~/rpmbuild/SOURCES
spectool -g -R llmman.spec        # downloads Source0 and Source2
rpmbuild -bs llmman.spec          # the SRPM
mock -r fedora-rawhide-x86_64 ~/rpmbuild/SRPMS/llmman-*.src.rpm
```

CI publishes the rendered `llmman.spec` and the vendor tarball with every
release, so for a released version `spectool -g` on that spec is enough. To
make them yourself, `vendor.sh` needs a checkout of the
tag (`git clone --branch v<version> ...`, or `--source-dir` pointing at an
unpacked `Source0`), and network access, once. mock builds with the network
off, which is what the Fedora builders do.

## The vendor tarball

```sh
git clone --branch v0.1.809 https://github.com/llmmanorg/llmman
llmman/packaging/rpm/vendor.sh --version 0.1.809 --out-dir out --source-dir llmman
```

It runs `cargo vendor --locked` and `go mod vendor` (in `go-shim/`), then
prints the tarball's name and sha256. The same tree, cargo, go, tar and zstd
give the same bytes; a different zstd release may not. It also renders
`llmman.spec` from `llmman.spec.in`: the version and one
`Provides: bundled(...)` line per crate and Go module.

The `publish-rpm-sources` CI job uploads both to the GitHub release of the
tag `v<version>`. Anyone can rebuild the tarball and compare it with the
sha256 `vendor.sh` printed.

## How the spec builds

- `%prep` runs `packaging/version.sh --apply --set %{version}`: the archive
  has no `.git`, so the commit-count version cannot be computed and
  `Cargo.toml` says `0.1.0`. `LLMMAN_GIT_DESCRIBE` stops `build.rs` from
  calling `git`.
- `build.rs` honours `LLMMAN_WEBUI_MARK` (the PNG, checked against its pinned
  sha256, no `curl`), and skips `go mod download` when `go-shim/vendor/` exists.
- `%cargo_prep -v vendor` points cargo at `vendor/`; Go uses `go-shim/vendor/`
  by itself (`GOFLAGS=-mod=vendor`, `GOPROXY=off` are exported as well).
- Default features (`daemon`, `docker`): what the published Linux binaries
  use. `docker` names the registry client (containerd's resolver, pure Go);
  no Docker daemon is needed to build or run it.

## What Fedora package review checks

- `Source0` is a real URL; `Source1` and `Source2` are listed with URLs.
- No network in `%build` or `%check`.
- `License:` covers llmman and every bundled crate and Go module;
  `%license` ships `LICENSE`, the aggregated dependency licenses and
  `webui/THIRD-PARTY-NOTICES.txt`.
- One `Provides: bundled(crate(...))` or `bundled(golang(...))` per bundled
  component.
- `%check` runs.

## Not verified

The spec has not been run through `rpmbuild`, `rpmspec`, `rpmlint` or mock
(none were available where it was written). The offline build was checked by
hand: the vendor tarball was unpacked into a copy of the tree and built with
the network namespace off. Still unchecked:

- the macro names and options (`%cargo_prep -v`, `%cargo_build --`,
  `%cargo_test --`, `%cargo_license_summary`, `%cargo_license`,
  `%cargo_vendor_manifest`) against the current cargo-rpm-macros;
- that Fedora ships Go 1.27.3 or newer, which `go-shim/go.mod` requires;
- the Go modules' license expression in `License:`, which was derived by
  reading the vendored license files, not by a license scanner such as
  `go_vendor_license` from go-vendor-tools.
