#!/usr/bin/env bash
# End to end check of `llmman push|pull|list user@host:model` against a real ssh
# target. It builds small synthetic models from a seeded PRNG (nothing is
# committed or downloaded), moves them both ways, and checks the bytes.
#
#   LLMMAN_E2E_TARGET=me@vm.example packaging/ssh-e2e.sh
#
# Needs: bash, python3, sha256sum, an ssh target you can log in to without a
# prompt (key or agent), and llmman on the target (on its non-interactive PATH,
# or its path in LLMMAN_E2E_REMOTE_LLMMAN). Both ends use their own throwaway
# store (LLMMAN_MODELS), so nothing in either user's real store is touched.
#
#   LLMMAN                      local llmman (default: llmman on PATH)
#   LLMMAN_E2E_TARGET           user@host (or an ssh_config alias; `ssh://host:port/` form is fine too)
#   LLMMAN_E2E_REMOTE_LLMMAN    llmman on the target (default: llmman)
#   LLMMAN_E2E_SSH_ARGS         extra ssh arguments, e.g. "-p 2222 -o StrictHostKeyChecking=no"
#   LLMMAN_E2E_SIZE_MIB         size of the large synthetic file (default 24)
#
# Prints PASS or FAIL per check and exits non-zero if any failed.
set -u

LLMMAN=${LLMMAN:-llmman}
TARGET=${LLMMAN_E2E_TARGET:-${LLMMAN_SSH_E2E_TARGET:-}}
REMOTE_LLMMAN=${LLMMAN_E2E_REMOTE_LLMMAN:-llmman}
SIZE_MIB=${LLMMAN_E2E_SIZE_MIB:-24}
SSH_ARGS=${LLMMAN_E2E_SSH_ARGS:-}

if [ -z "$TARGET" ]; then
  echo "SKIPPED: set LLMMAN_E2E_TARGET=user@host (a machine with llmman, reachable by ssh without a prompt)" >&2
  exit 2
fi
case "$TARGET" in
  ssh://*) DEST_SPEC="${TARGET%/}/" ;;
  *) DEST_SPEC="$TARGET:" ;;
esac
# shellcheck disable=SC2206
SSH_CMD=(ssh $SSH_ARGS "${TARGET#ssh://}")
if [[ "$TARGET" == ssh://* ]]; then
  hostport=${TARGET#ssh://}; hostport=${hostport%%/*}
  SSH_CMD=(ssh $SSH_ARGS "${hostport%%:*}")
  [[ "$hostport" == *:* ]] && SSH_CMD=(ssh $SSH_ARGS -p "${hostport##*:}" "${hostport%%:*}")
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/llmman-ssh-e2e.XXXXXX")
RUN_ID=$(date +%s)-$$
REMOTE_DIR=".llmman-ssh-e2e-$RUN_ID"
FAILS=0
cleanup() {
  "${SSH_CMD[@]}" "rm -rf \"\$HOME/$REMOTE_DIR\"" >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1${2:+: $2}"; FAILS=$((FAILS + 1)); }
check() { # check "name" command...
  local name=$1; shift
  if "$@" >"$WORK/last.out" 2>&1; then pass "$name"; else fail "$name" "$(tail -n 3 "$WORK/last.out" | tr '\n' ' ')"; fi
}

SSH_FLAGS=()
# shellcheck disable=SC2206
[ -n "$SSH_ARGS" ] && for a in $SSH_ARGS; do SSH_FLAGS+=(--ssh-arg "$a"); done

# The remote end uses its own store: a wrapper on the target that sets LLMMAN_MODELS.
"${SSH_CMD[@]}" "mkdir -p \"\$HOME/$REMOTE_DIR/store\" && printf '%s\n' '#!/bin/sh' \"export LLMMAN_MODELS=\\\$HOME/$REMOTE_DIR/store\" 'exec $REMOTE_LLMMAN \"\$@\"' > \"\$HOME/$REMOTE_DIR/llmman\" && chmod +x \"\$HOME/$REMOTE_DIR/llmman\"" \
  || { echo "FAIL  could not reach $TARGET over ssh"; exit 1; }
REMOTE_BIN=$("${SSH_CMD[@]}" "echo \"\$HOME/$REMOTE_DIR/llmman\"")

export LLMMAN_NO_AUTOSTART=1
L1="$WORK/store-a"; L2="$WORK/store-b"
mkdir -p "$L1" "$L2"
local_a() { LLMMAN_MODELS="$L1" "$LLMMAN" "$@"; }
local_b() { LLMMAN_MODELS="$L2" "$LLMMAN" "$@"; }
xfer_a() { local verb=$1; shift; local_a "$verb" "$@" --remote-llmman "$REMOTE_BIN" "${SSH_FLAGS[@]}"; }
xfer_b() { local verb=$1; shift; local_b "$verb" "$@" --remote-llmman "$REMOTE_BIN" "${SSH_FLAGS[@]}"; }

# Synthetic models, from a seeded PRNG.
python3 - "$WORK" "$SIZE_MIB" <<'PY'
import json, os, random, struct, sys
work, mib = sys.argv[1], int(sys.argv[2])
def rnd(seed, n): return random.Random(seed).randbytes(n)
def safetensors(seed, n, edit=False):
    hdr = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
    data = bytearray(rnd(seed, n))
    if edit:
        data[n // 2:n // 2 + 65536] = rnd(seed + 99, 65536)
    return struct.pack("<Q", len(hdr)) + hdr + bytes(data)
def gguf(seed, n_floats):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    head += s("general.architecture") + struct.pack("<I", 8) + s("llama")
    head += s("general.name") + struct.pack("<I", 8) + s("e2e")
    head += s("blk.0.weight") + struct.pack("<I", 1) + struct.pack("<Q", n_floats) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % 32)
    return head + rnd(seed, n_floats * 4)
def write(d, name, data):
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name), "wb").write(data)
n = mib * 1024 * 1024
write(f"{work}/m-st", "model.safetensors", safetensors(1, n))
write(f"{work}/m-st", "config.json", b'{"model_type":"e2e"}')
write(f"{work}/m-st-ft", "model.safetensors", safetensors(1, n, edit=True))
write(f"{work}/m-st-ft", "config.json", b'{"model_type":"e2e"}')
write(f"{work}/m-gguf", "e2e.gguf", gguf(2, 1024 * 1024))
PY

check "build the synthetic models" bash -c "
  LLMMAN_MODELS='$L1' '$LLMMAN' build --raw -t e2e/st:v1 '$WORK/m-st' &&
  LLMMAN_MODELS='$L1' '$LLMMAN' build --raw -t e2e/st:v2 '$WORK/m-st-ft' &&
  LLMMAN_MODELS='$L1' '$LLMMAN' build --raw -t e2e/gg:v1 '$WORK/m-gguf'"

store_sums() { (cd "$1/blobs/sha256" 2>/dev/null && sha256sum * | sort) ; }

xfer_a push "$DEST_SPEC"hf.co/e2e/st:v1 >"$WORK/push1.out" 2>&1
if grep -q "Pushed" "$WORK/push1.out"; then pass "push a safetensors model"; else fail "push a safetensors model" "$(tail -n 3 "$WORK/push1.out" | tr '\n' ' ')"; fi

xfer_a push "$DEST_SPEC"hf.co/e2e/st:v1 >"$WORK/push2.out" 2>&1
if grep -q "Everything up-to-date" "$WORK/push2.out"; then pass "pushing it again is a no-op"; else fail "pushing it again is a no-op" "$(cat "$WORK/push2.out")"; fi

xfer_a push "$DEST_SPEC"hf.co/e2e/gg:v1 >"$WORK/push3.out" 2>&1
if grep -q "Pushed" "$WORK/push3.out"; then pass "push a GGUF model"; else fail "push a GGUF model" "$(tail -n 3 "$WORK/push3.out" | tr '\n' ' ')"; fi

xfer_a list "$DEST_SPEC" >"$WORK/list.out" 2>&1
if grep -q "e2e/st:v1" "$WORK/list.out" && grep -q "e2e/gg:v1" "$WORK/list.out"; then pass "list the remote store"; else fail "list the remote store" "$(cat "$WORK/list.out")"; fi

# The fine-tune shares nearly everything with v1: only changed chunks should cross the link.
xfer_a push "$DEST_SPEC"hf.co/e2e/st:v2 >"$WORK/push4.out" 2>&1
sent=$(sed -n 's/.*; \([0-9.]*\) \([kMG]*B\) of blob data.*/\1 \2/p' "$WORK/push4.out")
ok=$(python3 - "$sent" "$SIZE_MIB" <<'PY'
import sys
v = sys.argv[1].split()
if len(v) != 2: print("no"); sys.exit()
mult = {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9}[v[1]]
print("yes" if float(v[0]) * mult < int(sys.argv[2]) * 1048576 * 0.25 else "no")
PY
)
if [ "$ok" = yes ]; then pass "an incremental push sends only the changed chunks ($sent of ${SIZE_MIB} MiB)"; else fail "an incremental push sends only the changed chunks" "sent: '$sent'"; fi

xfer_b pull "$DEST_SPEC"hf.co/e2e/st:v2 >"$WORK/pull1.out" 2>&1
if grep -q "Pulled" "$WORK/pull1.out"; then pass "pull the fine-tune into an empty store"; else fail "pull the fine-tune into an empty store" "$(tail -n 3 "$WORK/pull1.out" | tr '\n' ' ')"; fi
xfer_b pull "$DEST_SPEC"hf.co/e2e/gg:v1 >"$WORK/pull2.out" 2>&1
if grep -q "Pulled" "$WORK/pull2.out"; then pass "pull the GGUF model"; else fail "pull the GGUF model" "$(tail -n 3 "$WORK/pull2.out" | tr '\n' ' ')"; fi

# A dry run says what it would move and moves nothing; a pull dry run likewise.
xfer_a push "$DEST_SPEC"hf.co/e2e/st:v2 --dry-run >"$WORK/dry1.out" 2>&1
if grep -q "Everything up-to-date" "$WORK/dry1.out"; then pass "a dry-run push of what the remote has says it is up to date"; else fail "a dry-run push of what the remote has says it is up to date" "$(cat "$WORK/dry1.out")"; fi
xfer_b pull "$DEST_SPEC"hf.co/e2e/gg:v1 --dry-run >"$WORK/dry2.out" 2>&1
if grep -q "Everything up-to-date" "$WORK/dry2.out"; then pass "a dry-run pull of what is here says it is up to date"; else fail "a dry-run pull of what is here says it is up to date" "$(cat "$WORK/dry2.out")"; fi

# Every blob the pulling store holds is byte-identical to the origin's.
sort_a=$(store_sums "$L1"); sort_b=$(store_sums "$L2")
missing=$(comm -13 <(echo "$sort_a") <(echo "$sort_b") | wc -l)
if [ "$missing" -eq 0 ] && [ -n "$sort_b" ]; then pass "pulled blobs are byte-identical to the originals"; else fail "pulled blobs are byte-identical to the originals" "$missing differ"; fi

# A tag that holds a different model is not replaced without --force.
python3 - "$WORK" <<'PY'
import random, struct, json, sys
n = 1 << 20
hdr = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
open(sys.argv[1] + "/m-st/model.safetensors", "wb").write(struct.pack("<Q", len(hdr)) + hdr + random.Random(7).randbytes(n))
PY
LLMMAN_MODELS="$L1" "$LLMMAN" build --raw -t e2e/st:v1 "$WORK/m-st" >/dev/null 2>&1
if xfer_a push "$DEST_SPEC"hf.co/e2e/st:v1 >"$WORK/push5.out" 2>&1; then fail "a different model under an existing tag is refused" "it was accepted"; elif grep -q -- "--force" "$WORK/push5.out"; then pass "a different model under an existing tag is refused"; else fail "a different model under an existing tag is refused" "$(cat "$WORK/push5.out")"; fi
xfer_a push "$DEST_SPEC"hf.co/e2e/st:v1 --force >"$WORK/push6.out" 2>&1
if grep -q "Pushed" "$WORK/push6.out"; then pass "--force replaces it"; else fail "--force replaces it" "$(tail -n 3 "$WORK/push6.out" | tr '\n' ' ')"; fi

# A remote without llmman has its own exit status (5) and a one-line reason.
local_a push "$DEST_SPEC"hf.co/e2e/st:v1 --remote-llmman /nonexistent/llmman "${SSH_FLAGS[@]}" >"$WORK/nollmman.out" 2>&1
rc=$?
if [ "$rc" -eq 5 ] && grep -q "not found on" "$WORK/nollmman.out"; then pass "a missing remote llmman exits with status 5"; else fail "a missing remote llmman exits with status 5" "status $rc: $(cat "$WORK/nollmman.out")"; fi

# Traversal and option-injection spellings never leave this machine.
if local_a push -- "-oProxyCommand=true@host:m" >"$WORK/inj.out" 2>&1; then fail "an option-looking host is rejected" "accepted"; else pass "an option-looking host is rejected"; fi
if xfer_a push "$DEST_SPEC"hf.co/e2e/st:v1 --as "../../etc/x" >"$WORK/trav.out" 2>&1; then fail "a path-like --as name is rejected" "accepted"; else pass "a path-like --as name is rejected"; fi

echo
if [ "$FAILS" -eq 0 ]; then echo "all checks passed"; else echo "$FAILS check(s) failed"; fi
[ "$FAILS" -eq 0 ]
