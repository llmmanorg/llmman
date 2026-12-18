#!/usr/bin/env bash
# Pulls each image not already local, retrying a registry that refuses.
set -euo pipefail
# shellcheck source=packaging/retry.sh
. "$(dirname "$0")/retry.sh"
for img in "$@"; do
	docker image inspect "$img" >/dev/null 2>&1 ||
		retry -n 5 -d 15 -m 120 -- docker pull -q "$img" >/dev/null
done
