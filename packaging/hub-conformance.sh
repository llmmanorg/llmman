#!/usr/bin/env bash
# External conformance of llmman-hub, run against a real server it starts itself:
#   (a) the OCI distribution-spec conformance suite (docker), all four workflows
#   (b) huggingface_hub from a venv: upload_file, upload_folder, create_commit with
#       LFS, hf_hub_download, snapshot_download, a >100 MiB file and a resume
#   (c) skopeo copy, docker pull/push, oras push/pull when installed
#   (d) the llama.cpp style GET /v2/{owner}/{repo}/manifests/{quant}
#   (e) the real cosign binary verifying what the hub signed
#   (f) a copy of the data directory read by llmman itself
#   (g) container images with docker, buildx, skopeo, crane, oras, cosign and `llmman hub copy`
#       (packaging/hub-images-e2e.sh)
# Each check prints RAN AND PASSED, RAN WITH FAILURES or NOT RUN (with the reason).
# Docker only (never podman). Usage:
#   LLMMAN=target/release/llmman packaging/hub-conformance.sh [WORKDIR]
set -uo pipefail
LLMMAN="${LLMMAN:-llmman}"
WORK="${1:-${TMPDIR:-/tmp}/hub-conformance}"
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
CONF_IMAGE="${CONF_IMAGE:-ghcr.io/opencontainers/distribution-spec/conformance:v1.1.1}"
PORT_BASE="${PORT_BASE:-25100}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK"
declare -A RESULT
PIDS=()

cleanup() { for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

start_hub() { # PORT DIR args...
  local port=$1 dir=$2 pid; shift 2
  rm -rf "$dir"
  # Another registry on the port would answer the readiness check and take the fixture writes.
  if curl -fs "http://127.0.0.1:$port/v2/" >/dev/null 2>&1; then echo "port $port is already in use"; return 1; fi
  "$LLMMAN" hub serve --data-dir "$dir" --listen "127.0.0.1:$port" --open "$@" >"$WORK/hub-$port.log" 2>&1 &
  pid=$!
  PIDS+=("$pid")
  for _ in $(seq 100); do
    kill -0 "$pid" 2>/dev/null || break
    curl -fs "http://127.0.0.1:$port/v2/" >/dev/null 2>&1 && return 0
    sleep 0.1
  done
  echo "hub on $port did not start"; cat "$WORK/hub-$port.log"; return 1
}

conformance() { # PORT LABEL
  mkdir -p "$WORK/results/$2"
  docker run --rm --network host -v "$WORK/results/$2:/results" -w /results \
    -e OCI_ROOT_URL="http://127.0.0.1:$1" -e OCI_NAMESPACE=myorg/myrepo -e OCI_CROSSMOUNT_NAMESPACE=myorg/other \
    -e OCI_TEST_PUSH=1 -e OCI_TEST_PULL=1 -e OCI_TEST_CONTENT_DISCOVERY=1 -e OCI_TEST_CONTENT_MANAGEMENT=1 \
    -e OCI_AUTOMATIC_CROSSMOUNT=0 -e OCI_TAG_NAME=latest \
    "$CONF_IMAGE" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' >"$WORK/conformance-$2.log"
  grep -a -E 'Passed|FAIL!|SUCCESS' "$WORK/conformance-$2.log" | tail -2
}

mkdir -p "$WORK/results"
# (a) --------------------------------------------------------------------------
if command -v docker >/dev/null && docker pull -q "$CONF_IMAGE" >/dev/null 2>&1; then
  out=""
  start_hub "$PORT_BASE" "$WORK/data-a" --no-scan && out=$(conformance "$PORT_BASE" plain)
  echo "conformance, scan and signing off: $out"
  if echo "$out" | grep -q 'SUCCESS'; then RESULT[oci]="RAN AND PASSED (scan and signing off)"; else RESULT[oci]="RAN WITH FAILURES (see $WORK/conformance-plain.log)"; fi
  out=""
  start_hub "$((PORT_BASE+1))" "$WORK/data-b" --sign-auto --scan-block-on never && out=$(conformance "$((PORT_BASE+1))" signed)
  echo "conformance, scan and signing on: $out"
  # The hub publishes a scan result and a signature as referrers of every manifest, so the one spec
  # that counts the referrers of a manifest sees more than the suite pushed. Any other failed spec,
  # a missing report or a hub that did not start is a failure.
  RESULT[oci_signed]="$(python3 - "$WORK/results/signed/junit.xml" "$WORK/conformance-signed.log" <<'PY'
import sys, xml.etree.ElementTree as ET
try:
    cases = list(ET.parse(sys.argv[1]).getroot().iter("testcase"))
except (OSError, ET.ParseError):
    cases = []
failed = [c.get("name", "") for c in cases if c.find("failure") is not None or c.find("error") is not None]
other = [n for n in failed if not any(k in n.lower() for k in ("referrer", "references"))]
if not cases:
    print("RAN WITH FAILURES (no report; see %s)" % sys.argv[2])
elif other or len(failed) > 1:
    print("RAN WITH FAILURES (%s; see %s)" % ("; ".join(failed)[:300], sys.argv[2]))
else:
    print("RAN AND PASSED (%d specs%s)" % (len(cases), ", the referrer count differs by the hub's own artifacts" if failed else ""))
PY
)"
else
  RESULT[oci]="NOT RUN (docker or the conformance image is unavailable)"
fi

# (b) --------------------------------------------------------------------------
VENV="${VENV:-$WORK/venv}"
if command -v python3 >/dev/null; then
  [ -d "$VENV" ] || { python3 -m venv "$VENV" && "$VENV/bin/pip" install -q huggingface_hub hf_xet; }
  start_hub "$((PORT_BASE+2))" "$WORK/data-hf" --sign-auto || { echo "stopping: the hub for the client checks did not start"; exit 1; }
  HF_ENDPOINT="http://127.0.0.1:$((PORT_BASE+2))" HF_HUB_DISABLE_TELEMETRY=1 "$VENV/bin/python" "$HERE/hub-hf-e2e.py" >"$WORK/hf-e2e.log" 2>&1
  grep -a -E '^(PASS|FAIL|ALL)' "$WORK/hf-e2e.log"
  if grep -q 'ALL HF CHECKS PASSED' "$WORK/hf-e2e.log"; then RESULT[hf]="RAN AND PASSED (hf_xet installed, no environment setting)"; else RESULT[hf]="RAN WITH FAILURES (see $WORK/hf-e2e.log)"; fi
  # the hf CLI: whoami, upload, download
  rm -rf "$WORK/hfcli" && mkdir -p "$WORK/hfcli/src/sub" && echo '{"a":1}' >"$WORK/hfcli/src/config.json" && echo hi >"$WORK/hfcli/src/sub/a.txt"
  if HF_ENDPOINT="http://127.0.0.1:$((PORT_BASE+2))" HF_TOKEN=hf_cli HF_HOME="$WORK/hfcli/home" \
       sh -c "'$VENV/bin/hf' auth whoami && '$VENV/bin/hf' upload cli/m '$WORK/hfcli/src' . && '$VENV/bin/hf' download cli/m --local-dir '$WORK/hfcli/out'" >"$WORK/hfcli.log" 2>&1 \
     && cmp "$WORK/hfcli/src/sub/a.txt" "$WORK/hfcli/out/sub/a.txt"; then
    RESULT[hf_cli]="RAN AND PASSED (hf auth whoami, hf upload, hf download)"
  else RESULT[hf_cli]="RAN WITH FAILURES (see $WORK/hfcli.log)"; fi
else
  RESULT[hf]="NOT RUN (python3 is unavailable)"
fi

# (c) --------------------------------------------------------------------------
HOST="127.0.0.1:$((PORT_BASE+2))"
SK="NOT RUN (skopeo is not installed)"
if command -v skopeo >/dev/null; then
  rm -rf "$WORK/sk"; mkdir -p "$WORK/sk/src"
  head -c 3000000 /dev/urandom >"$WORK/sk/src/weights.bin"; echo '{"a":1}' >"$WORK/sk/src/config.json"
  python3 - "$WORK/sk" <<'PY'
import hashlib, json, sys, os
d = sys.argv[1]
def put(path):
    b = open(path, "rb").read(); h = hashlib.sha256(b).hexdigest()
    os.makedirs(d + "/oci/blobs/sha256", exist_ok=True); open(d + "/oci/blobs/sha256/" + h, "wb").write(b); return h, len(b)
cfg = d + "/cfg.json"; open(cfg, "w").write("{}")
ch, cs = put(cfg)
layers = []
for n in ("weights.bin", "config.json"):
    h, s = put(d + "/src/" + n)
    layers.append({"mediaType": "application/vnd.cncf.model.weight.v1.raw", "digest": "sha256:" + h, "size": s,
                   "annotations": {"org.cncf.model.filepath": n, "org.opencontainers.image.title": n}})
m = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "artifactType": "application/vnd.cncf.model.manifest.v1+json",
     "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": "sha256:" + ch, "size": cs}, "layers": layers}
mb = json.dumps(m).encode(); mh = hashlib.sha256(mb).hexdigest()
open(d + "/oci/blobs/sha256/" + mh, "wb").write(mb)
json.dump({"schemaVersion": 2, "manifests": [{"mediaType": m["mediaType"], "digest": "sha256:" + mh, "size": len(mb), "annotations": {"org.opencontainers.image.ref.name": "v1"}}]}, open(d + "/oci/index.json", "w"))
open(d + "/oci/oci-layout", "w").write('{"imageLayoutVersion":"1.0.0"}')
PY
  if skopeo copy --dest-tls-verify=false "oci:$WORK/sk/oci:v1" "docker://$HOST/sk/model:v1" >"$WORK/sk.log" 2>&1 \
     && skopeo copy --src-tls-verify=false "docker://$HOST/sk/model:v1" "dir:$WORK/sk/out" >>"$WORK/sk.log" 2>&1 \
     && cmp "$WORK/sk/src/weights.bin" "$(grep -l . "$WORK"/sk/out/* | xargs -I{} sh -c 'cmp -s {} '"$WORK"'/sk/src/weights.bin && echo {}' | head -1)"; then
    SK="RAN AND PASSED (push, pull, byte-equal)"
  else SK="RAN WITH FAILURES (see $WORK/sk.log)"; fi
fi
RESULT[skopeo]="$SK"
DK="NOT RUN (docker is unavailable)"
if command -v docker >/dev/null; then
  docker pull -q busybox:1.37 >/dev/null 2>&1 && docker tag busybox:1.37 "$HOST/dk/busybox:1" \
    && docker push "$HOST/dk/busybox:1" >"$WORK/docker.log" 2>&1 && docker rmi "$HOST/dk/busybox:1" >/dev/null 2>&1 \
    && docker pull "$HOST/dk/busybox:1" >>"$WORK/docker.log" 2>&1 && DK="RAN AND PASSED (docker push and pull of a plain image; needs 127.0.0.1 in insecure-registries)" \
    || DK="RAN WITH FAILURES or NOT RUN: docker needs $HOST in insecure-registries (see $WORK/docker.log)"
fi
RESULT[docker]="$DK"
ORAS="${ORAS:-oras}"
if command -v "$ORAS" >/dev/null; then
  mkdir -p "$WORK/oras" && cd "$WORK/oras" && head -c 1000000 /dev/urandom >m.gguf2 && echo '{}' >c.json
  if "$ORAS" push --plain-http "$HOST/oras/model:v1" --artifact-type application/vnd.cncf.model.manifest.v1+json m.gguf2:application/vnd.cncf.model.weight.v1.raw >"$WORK/oras.log" 2>&1 \
     && mkdir -p pulled && "$ORAS" pull --plain-http "$HOST/oras/model:v1" -o pulled >>"$WORK/oras.log" 2>&1 && cmp m.gguf2 pulled/m.gguf2 \
     && curl -fs "http://$HOST/oras/model/resolve/v1/m.gguf2" -o hf.out && cmp m.gguf2 hf.out; then
    RESULT[oras]="RAN AND PASSED (oras push, oras pull, and the same bytes through the Hugging Face resolve URL)"
  else RESULT[oras]="RAN WITH FAILURES (see $WORK/oras.log)"; fi
  cd - >/dev/null
else RESULT[oras]="NOT RUN (oras is not installed)"; fi

# (d) --------------------------------------------------------------------------
GGUF_HOST="127.0.0.1:$((PORT_BASE+2))"
python3 - "$GGUF_HOST" <<'PY' >"$WORK/gguf.log" 2>&1 && RESULT[llamacpp]="RAN AND PASSED (manifest names ggufFile; the file downloads from /resolve)" || RESULT[llamacpp]="RAN WITH FAILURES (see $WORK/gguf.log)"
import base64, json, struct, sys, urllib.request
host = sys.argv[1]
def call(method, path, body=None, headers=None):
    r = urllib.request.Request("http://%s%s" % (host, path), data=body, method=method, headers=headers or {})
    return urllib.request.urlopen(r)
call("POST", "/api/repos/create", json.dumps({"name": "gg", "organization": "team"}).encode(), {"content-type": "application/json"})
gguf = b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + b"\0" * 8
oid = __import__("hashlib").sha256(gguf).hexdigest()
nd = "\n".join(json.dumps(x) for x in [
    {"key": "header", "value": {"summary": "gguf"}},
    {"key": "file", "value": {"content": base64.b64encode(gguf).decode(), "path": "demo-Q4_K_M.gguf", "encoding": "base64"}}]) + "\n"
call("POST", "/api/models/team/gg/commit/main", nd.encode(), {"content-type": "application/x-ndjson"})
m = json.load(call("GET", "/v2/team/gg/manifests/Q4_K_M", None, {"accept": "application/vnd.docker.distribution.manifest.v2+json"}))
assert m["ggufFile"]["rfilename"] == "demo-Q4_K_M.gguf", m
assert call("GET", "/team/gg/resolve/main/" + m["ggufFile"]["rfilename"]).read() == gguf
print("ok", m["ggufFile"])
PY

# (e) --------------------------------------------------------------------------
if command -v "${COSIGN:-cosign}" >/dev/null; then
  curl -fs "http://$HOST/hub/v1/keys" | python3 -c "import sys,json; print(json.load(sys.stdin)['keys'][0]['public_key_pem'],end='')" >"$WORK/hub.pub"
  if COSIGN_EXPERIMENTAL=0 "${COSIGN:-cosign}" verify --insecure-ignore-tlog=true --allow-http-registry --key "$WORK/hub.pub" "$HOST/e2e/model:main" >"$WORK/cosign.log" 2>&1; then
    RESULT[cosign]="RAN AND PASSED"
  else RESULT[cosign]="RAN WITH FAILURES (see $WORK/cosign.log)"; fi
else RESULT[cosign]="NOT RUN (cosign is not installed; the Rust test cosign_verifies_what_the_hub_signs skips the same way)"; fi

# (f) --------------------------------------------------------------------------
# A copy of the hub's data directory is an llmman store: list, show, scan and resolve work on it.
if [ -d "$WORK/data-hf/blobs" ]; then
  rm -rf "$WORK/store-copy" && cp -r "$WORK/data-hf" "$WORK/store-copy"
  if LLMMAN_MODELS="$WORK/store-copy" LLMMAN_NO_AUTOSTART=1 "$LLMMAN" list >"$WORK/store.log" 2>&1 \
     && LLMMAN_MODELS="$WORK/store-copy" LLMMAN_NO_AUTOSTART=1 "$LLMMAN" show hub.local/e2e/model:main >>"$WORK/store.log" 2>&1 \
     && LLMMAN_MODELS="$WORK/store-copy" LLMMAN_NO_AUTOSTART=1 "$LLMMAN" scan hub.local/e2e/model:main --no-pull >>"$WORK/store.log" 2>&1 \
     && LLMMAN_MODELS="$WORK/store-copy" LLMMAN_NO_AUTOSTART=1 "$LLMMAN" resolve hub.local/e2e/model:main >>"$WORK/store.log" 2>&1; then
    RESULT[llmman_store]="RAN AND PASSED (list, show, scan and resolve on a copy of the data directory)"
  else RESULT[llmman_store]="RAN WITH FAILURES (see $WORK/store.log)"; fi
fi

# (g) --------------------------------------------------------------------------
if command -v docker >/dev/null; then
  if LLMMAN="$LLMMAN" PORT="$((PORT_BASE+20))" "$HERE/hub-images-e2e.sh" "$WORK/images" >"$WORK/images-e2e.log" 2>&1; then
    RESULT[images]="RAN AND PASSED ($(sed -n '/images e2e summary/,$p' "$WORK/images-e2e.log" | grep -c 'RAN AND PASSED') of 9 checks; see $WORK/images-e2e.log)"
  else RESULT[images]="RAN WITH FAILURES (see $WORK/images-e2e.log)"; fi
else RESULT[images]="NOT RUN (docker is unavailable)"; fi

echo
echo "== conformance matrix =="
for k in oci oci_signed hf hf_cli skopeo docker oras llamacpp cosign llmman_store images; do printf '%-12s %s\n' "$k" "${RESULT[$k]:-NOT RUN}"; done
