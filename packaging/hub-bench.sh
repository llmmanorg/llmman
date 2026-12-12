#!/usr/bin/env bash
# Reproduces every number in docs/hub.md: builds llmman and llmman-hub-bench in
# release mode and runs the scenarios (docs/hub.md, "Benchmarks"). Everything is
# generated from a seeded PRNG under WORKDIR and deleted afterwards; nothing is
# committed. registry:3 runs under docker (never podman).
#
#   packaging/hub-bench.sh [chunker|dedup|pushpull|overhead|images|all] [llmman-hub-bench options]
#
# Examples:
#   packaging/hub-bench.sh all --scale-mib 512 --runs 5
#   packaging/hub-bench.sh dedup --work-dir /mnt/btrfs/bench      # physical sub-file sharing needs a reflink filesystem
#   packaging/hub-bench.sh pushpull --no-docker                   # without the registry:3 rows
set -euo pipefail
cd "$(dirname "$0")/.."
scenario="${1:-all}"
[ $# -gt 0 ] && shift
if [ "${SKIP_BUILD:-}" != 1 ]; then
  cargo build --release --bin llmman --bin llmman-hub-bench
fi
target="${CARGO_TARGET_DIR:-target}/release"
exec "$target/llmman-hub-bench" "$scenario" --llmman "$target/llmman" "$@"
