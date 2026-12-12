#!/usr/bin/env bash
# What a container image costs on disk and on the wire: the hub (images stored uncompressed by
# `hub copy`, or byte for byte), registry:3 (docker) and a model of Docker Hub (a layer digest is
# stored once; nothing smaller is shared). The corpus is real public images when the network allows
# (read-only pulls with skopeo) plus a seeded synthetic generator for patch-level variants.
#
#   LLMMAN=target/release/llmman packaging/hub-image-dedup.sh [WORKDIR]
#
# Sub-file sharing on disk needs a reflink filesystem (btrfs, XFS with reflink=1): run with WORKDIR
# on one to see the cloned bytes; elsewhere the hub's physical bytes equal its whole-blob bytes.
# Needs docker, skopeo, python3, curl. The work directory is deleted at the end unless KEEP=1.
set -uo pipefail
LLMMAN="${LLMMAN:-llmman}"
WORK="${1:-${TMPDIR:-/tmp}/hub-image-dedup}"
PORT="${PORT:-25500}"
REAL="${REAL_IMAGES:-alpine:3.20 alpine:3.21 busybox:1.36 busybox:1.37 debian:stable-slim python:3.12-slim python:3.13-slim nginx:1.26 nginx:1.27}"
rm -rf "$WORK"; mkdir -p "$WORK/corpus"; WORK="$(cd "$WORK" && pwd)"
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  docker rm -f hub-dedup-registry >/dev/null 2>&1
  [ "${KEEP:-}" = 1 ] || rm -rf "$WORK"
}
trap cleanup EXIT
for t in docker skopeo python3 curl; do command -v $t >/dev/null || { echo "$t is required"; exit 2; }; done

wait_http() { for _ in $(seq 100); do [ "$(curl -s -o /dev/null -w '%{http_code}' "$1")" != 000 ] && return 0; sleep 0.1; done; return 1; }
start_hub() { # PORT DIR
  "$LLMMAN" hub serve --data-dir "$2" --listen "127.0.0.1:$1" --open --no-scan >"$WORK/hub-$1.log" 2>&1 &
  PIDS+=("$!"); wait_http "http://127.0.0.1:$1/v2/" || { cat "$WORK/hub-$1.log"; exit 1; }
}

# 1. the corpus as OCI layouts: real images (linux/amd64) and synthetic variants
n=0
for ref in $REAL; do
  d="$WORK/corpus/$(echo "$ref" | tr '/:' '__')"
  if skopeo copy --retry-times 3 --override-os linux --override-arch amd64 "docker://$ref" "oci:$d:v" >/dev/null 2>"$WORK/skopeo-$n.log"; then n=$((n+1)); echo "pulled: $ref"; else rm -rf "$d"; echo "not available: $ref"; fi
done
echo "real images in the corpus: $n"
python3 - "$WORK/corpus" <<'PY'
import gzip, hashlib, io, json, os, random, sys, tarfile
out = sys.argv[1]

def tar_bytes(files, mtime=0, order=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name in (order or sorted(files)):
            data = files[name]
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = mtime; ti.mode = 0o644
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()

def gz(b, level=6):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=level) as g:
        g.write(b)
    return buf.getvalue()

def layout(name, layers):
    d = os.path.join(out, name)
    os.makedirs(d + "/blobs/sha256", exist_ok=True)
    def put(b):
        h = hashlib.sha256(b).hexdigest()
        open(d + "/blobs/sha256/" + h, "wb").write(b)
        return {"digest": "sha256:" + h, "size": len(b)}
    descs, diffs = [], []
    for tar in layers:
        diffs.append("sha256:" + hashlib.sha256(tar).hexdigest())
        descs.append(dict(mediaType="application/vnd.oci.image.layer.v1.tar+gzip", **put(gz(tar))))
    cfg = dict(mediaType="application/vnd.oci.image.config.v1+json", **put(json.dumps(
        {"architecture": "amd64", "os": "linux", "config": {}, "rootfs": {"type": "layers", "diff_ids": diffs}}).encode()))
    m = json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "config": cfg, "layers": descs}).encode()
    md = put(m)
    json.dump({"schemaVersion": 2, "manifests": [dict(mediaType="application/vnd.oci.image.manifest.v1+json", annotations={"org.opencontainers.image.ref.name": "v"}, **md)]}, open(d + "/index.json", "w"))
    open(d + "/oci-layout", "w").write('{"imageLayoutVersion":"1.0.0"}')

def files(seed, n, size):
    r = random.Random(seed)
    return {f"data/f{i:04d}": r.randbytes(size) for i in range(n)}

base_os = files(1, 40, 400_000)
app = files(2, 20, 300_000)
layout("syn-base", [tar_bytes(base_os), tar_bytes(app)])
layout("syn-retar", [tar_bytes(base_os, mtime=1700000000), tar_bytes(app, mtime=1700000000)])
changed = dict(app); k = sorted(changed)[7]; b = bytearray(changed[k]); b[1000:1064] = bytes(64); changed[k] = bytes(b)
layout("syn-one-file", [tar_bytes(base_os), tar_bytes(changed)])
layout("syn-reordered", [tar_bytes(app), tar_bytes(base_os)])
layout("syn-reordered-files", [tar_bytes(base_os, order=sorted(base_os, reverse=True)), tar_bytes(app)])
layout("syn-rebuilt-base", [tar_bytes(files(3, 40, 400_000)), tar_bytes(app)])
PY

# 2. registry:3 holds the corpus as the source and as the baseline
docker rm -f hub-dedup-registry >/dev/null 2>&1
mkdir -p "$WORK/reg"
docker run -d --rm --user "$(id -u):$(id -g)" --name hub-dedup-registry -p "127.0.0.1:$PORT:5000" -v "$WORK/reg:/var/lib/registry" registry:3 >/dev/null || exit 1
wait_http "http://127.0.0.1:$PORT/v2/" || exit 1
for d in "$WORK"/corpus/*/; do
  name=$(basename "$d")
  skopeo copy --dest-tls-verify=false "oci:${d%/}:v" "docker://127.0.0.1:$PORT/c/$name:v" >/dev/null 2>&1 || echo "registry:3 push failed: $name"
done
docker exec hub-dedup-registry sh -c 'sync' >/dev/null 2>&1

# 3. the hub three ways: llmman hub copy (uncompressed), copy --preserve-digests, and skopeo push
start_hub "$((PORT+1))" "$WORK/hub-copy"
start_hub "$((PORT+2))" "$WORK/hub-kept"
start_hub "$((PORT+3))" "$WORK/hub-skopeo"
for d in "$WORK"/corpus/*/; do
  name=$(basename "$d")
  "$LLMMAN" hub copy "127.0.0.1:$PORT/c/$name:v" "127.0.0.1:$((PORT+1))/c/$name:v" | tail -1 >>"$WORK/wire-copy.txt"
  "$LLMMAN" hub copy --preserve-digests "127.0.0.1:$PORT/c/$name:v" "127.0.0.1:$((PORT+2))/c/$name:v" | tail -1 >>"$WORK/wire-kept.txt"
  skopeo copy --src-tls-verify=false --dest-tls-verify=false "docker://127.0.0.1:$PORT/c/$name:v" "docker://127.0.0.1:$((PORT+3))/c/$name:v" >/dev/null 2>&1
done

python3 - "$WORK" "$LLMMAN" "$PORT" <<'PY'
import json, os, re, subprocess, sys
work, llmman, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
def tree_bytes(path, allocated=True):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            total += st.st_blocks * 512 if allocated else st.st_size
    return total
def stats(dirname):
    out = subprocess.run([llmman, "hub", "stats", "--json", "--data-dir", dirname], capture_output=True, text=True).stdout
    return json.loads(out)
def sent(logname):
    n = 0
    for line in open(os.path.join(work, logname)):
        m = re.search(r"([\d.]+) ([kMG]?B) sent", line)
        if m:
            n += float(m.group(1)) * {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9}[m.group(2)]
    return int(n)
# a model of Docker Hub: every distinct compressed layer digest once
def manifest_of(name):
    base = os.path.join(work, "corpus", name)
    idx = json.load(open(f"{base}/index.json"))
    return json.load(open(f"{base}/blobs/sha256/" + idx["manifests"][0]["digest"].split(":")[1]))
layers, compressed_total = {}, 0
corpus = os.path.join(work, "corpus")
for name in sorted(os.listdir(corpus)):
    for l in manifest_of(name)["layers"]:
        layers[l["digest"]] = l["size"]
        compressed_total += l["size"]
rows = []
reg = tree_bytes(os.path.join(work, "reg"))
rows.append(("registry:3 (whole blobs, layers as pushed)", reg, "-", None))
rows.append(("Docker Hub model (each distinct layer digest once)", sum(layers.values()), "-", None))
for label, d, log in (("hub, skopeo push (layers as pushed)", "hub-skopeo", None),
                      ("hub copy --preserve-digests (layers as pushed)", "hub-kept", "wire-kept.txt"),
                      ("hub copy (layers stored uncompressed)", "hub-copy", "wire-copy.txt")):
    s = stats(os.path.join(work, d))
    phys = s.get("physical_bytes") or s["allocated_bytes"]
    rows.append((label, phys, f"{sent(log) / 1e6:.1f} MB sent" if log else "-", s["referenced_logical_bytes"]))
print(f"corpus: {len(os.listdir(corpus))} images, {len(layers)} distinct layers, {compressed_total / 1e6:.1f} MB of images as pushed to a registry with no sharing")
print()
print("| store | physical MB | bytes per repository, summed (MB) | on the wire from registry:3 |")
print("|---|---|---|---|")
for label, b, wire, logical in rows:
    print(f"| {label} | {b / 1e6:.1f} | {'-' if logical is None else f'{logical / 1e6:.1f}'} | {wire} |")
PY
