#!/usr/bin/env bash
# Builds the vendor tarball llmman.spec uses as Source1, so the RPM builds
# without network access, and renders llmman.spec from llmman.spec.in:
#
#   packaging/rpm/vendor.sh --version 0.1.324 --out-dir /tmp/out
#   packaging/rpm/vendor.sh --version 0.1.324 --out-dir /tmp/out --source-dir /path/to/llmman-0.1.324
#
# It runs `cargo vendor --locked` for the crates and `go mod vendor` in
# go-shim/ for the Go modules of a checked-out release tag, and writes
#
#   <out-dir>/llmman-<version>-vendor.tar.zst     vendor/ and go-shim/vendor/
#   <out-dir>/llmman.spec                         llmman.spec.in with the version and
#                                                 the bundled() Provides lines filled in
#
# then prints the tarball's name and sha256. The tarball is reproducible
# (sorted names, fixed mtime and owner, normalised modes) for one version of
# cargo, go, tar and zstd; the source tree is not modified. Needs network
# access, once, which is the point of doing it here and not in the build.
#
# CI runs this for every release and uploads both files to the release.

set -euo pipefail
# shellcheck source=packaging/retry.sh
. "$(dirname -- "$0")/../retry.sh"

die() {
	printf 'vendor.sh: %s\n' "$@" >&2
	exit 1
}

usage() {
	cat >&2 <<-EOF
		usage: vendor.sh --version <x.y.z> --out-dir <dir> [--source-dir <dir>]

		  --version     release version, as printed by packaging/version.sh
		  --out-dir     directory to write the tarball and the Provides list into
		  --source-dir  checked-out tree of the release tag (default: this repository)
	EOF
	exit 2
}

VERSION=""
OUT_DIR=""
SOURCE_DIR=""

while [ $# -gt 0 ]; do
	case "$1" in
	--version) VERSION="${2:-}"; shift 2 ;;
	--out-dir) OUT_DIR="${2:-}"; shift 2 ;;
	--source-dir) SOURCE_DIR="${2:-}"; shift 2 ;;
	-h | --help) usage ;;
	*) die "unknown argument: $1" ;;
	esac
done

[ -n "$VERSION" ] || usage
[ -n "$OUT_DIR" ] || usage

# Strictly MAJOR.MINOR.PATCH: it lands in file names and the spec.
case "$VERSION" in
*[!0-9.]* | . | *..* | .* | *. | 0[0-9]* | *.0[0-9]*) die "version \"$VERSION\" is not MAJOR.MINOR.PATCH" ;;
esac
dots="${VERSION//[!.]/}"
[ "${#dots}" -eq 2 ] || die "version \"$VERSION\" is not MAJOR.MINOR.PATCH"

if [ -z "$SOURCE_DIR" ]; then
	SOURCE_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)"
fi
[ -d "$SOURCE_DIR" ] || die "no such source directory: $SOURCE_DIR"
SOURCE_DIR="$(CDPATH='' cd -- "$SOURCE_DIR" && pwd)"
for f in Cargo.toml Cargo.lock go-shim/go.mod go-shim/go.sum; do
	[ -f "$SOURCE_DIR/$f" ] || die "$SOURCE_DIR is not an llmman source tree (no $f)"
done
[ ! -e "$SOURCE_DIR/go-shim/vendor" ] || die "$SOURCE_DIR/go-shim/vendor already exists; start from a clean checkout"
[ ! -e "$SOURCE_DIR/vendor" ] || die "$SOURCE_DIR/vendor already exists; start from a clean checkout"

for tool in cargo go tar zstd sha256sum sort awk; do
	command -v "$tool" >/dev/null || die "$tool is not on PATH"
done

mkdir -p "$OUT_DIR"
OUT_DIR="$(CDPATH='' cd -- "$OUT_DIR" && pwd)"
NAME="llmman-$VERSION-vendor.tar.zst"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Stdout is the .cargo/config.toml snippet that points cargo at vendor/;
# %cargo_prep -v vendor in the spec writes its own, so it is dropped.
(cd "$SOURCE_DIR" && cargo vendor --locked "$STAGE/vendor" >/dev/null)

# -o keeps the tree clean. GOFLAGS and GOWORK from the caller's environment
# must not change what is vendored.
mkdir -p "$STAGE/go-shim"
(cd "$SOURCE_DIR/go-shim" && GOFLAGS='' GOWORK=off retry -n 3 -- go mod vendor -o "$STAGE/go-shim/vendor")
[ -f "$STAGE/go-shim/vendor/modules.txt" ] || die "go mod vendor wrote no modules.txt"

# Crates and modules that are bundled: one Provides line each. Cargo.lock
# lists exactly what `cargo vendor` fetched (every entry with a source).
# Go's modules.txt has a `# module version` line per module, followed by
# the packages vendored from it; a module with none (only needed for its
# go.mod) bundles no code and gets no line. Versions are made fit for RPM,
# which takes no "-": semver "+build metadata" is dropped (crates) or
# "+incompatible" is (modules), a leading "v" goes, and "-" becomes "~".
{
	awk '
		$1 == "name"    { gsub(/"/, "", $3); name = $3 }
		$1 == "version" {
			gsub(/"/, "", $3)
			ver = $3
			sub(/\+.*/, "", ver)
			gsub(/-/, "~", ver)
		}
		$1 == "source"  { print "Provides:       bundled(crate(" name ")) = " ver }
	' "$SOURCE_DIR/Cargo.lock"
	awk '
		function flush() {
			if (mod != "" && pkgs) {
				print "Provides:       bundled(golang(" mod ")) = " ver
			}
			mod = ""
			pkgs = 0
		}
		/^# / {
			flush()
			if (NF == 3 && $3 ~ /^v[0-9]/) {
				mod = $2
				ver = substr($3, 2)
				sub(/\+incompatible$/, "", ver)
				gsub(/-/, "~", ver)
			}
			next
		}
		/^#/ { next }
		{ pkgs = 1 }
		END { flush() }
	' "$STAGE/go-shim/vendor/modules.txt"
} | LC_ALL=C sort -u >"$STAGE/provides.txt"

awk -v version="$VERSION" -v provides="$STAGE/provides.txt" '
	$0 == "@PROVIDES@" { while ((getline line < provides) > 0) print line; next }
	{ gsub(/@VERSION@/, version); print }
' "$(dirname -- "$0")/llmman.spec.in" >"$OUT_DIR/llmman.spec"

# Same bytes for the same tree: normalised modes, sorted names, fixed mtime
# and owner. Modes: files rw-r--r-- (rwxr-xr-x if executable), dirs rwxr-xr-x.
chmod -R u+rw,go+r-w,a+X "$STAGE/vendor" "$STAGE/go-shim"
tar --create --file - --directory "$STAGE" \
	--format=gnu --sort=name --mtime='@0' \
	--owner=0 --group=0 --numeric-owner \
	vendor go-shim |
	zstd -q -19 -T1 -f -o "$OUT_DIR/$NAME"

printf '%s\n' "$NAME"
(cd "$OUT_DIR" && sha256sum -- "$NAME")
printf '%s\n' llmman.spec
