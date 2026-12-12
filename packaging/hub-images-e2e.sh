#!/usr/bin/env bash
# Container images against a real hub, driven by the real clients: docker, buildx, skopeo, crane,
# oras, cosign and `llmman hub copy`. Each check prints RAN AND PASSED, RAN WITH FAILURES (with the
# log) or NOT RUN (with the reason). Nothing is downloaded except the images docker builds from
# `scratch`; docker only (never podman). The hub runs on 127.0.0.1, which docker treats as insecure.
#
#   LLMMAN=target/release/llmman packaging/hub-images-e2e.sh [WORKDIR]
#
# Optional: SKOPEO, CRANE, ORAS, COSIGN (paths), PORT (first of four ports, default 25400).
set -uo pipefail
LLMMAN="${LLMMAN:-llmman}"
WORK="${1:-${TMPDIR:-/tmp}/hub-images-e2e}"
PORT="${PORT:-25400}"
SKOPEO="${SKOPEO:-skopeo}"
CRANE="${CRANE:-crane}"
ORAS="${ORAS:-oras}"
COSIGN="${COSIGN:-cosign}"
rm -rf "$WORK"; mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
export DOCKER_CONFIG="$WORK/docker-config"; mkdir -p "$DOCKER_CONFIG"
H="127.0.0.1:$PORT"
declare -A RESULT
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  docker buildx rm hubtest >/dev/null 2>&1
}
trap cleanup EXIT

start_hub() { # PORT DIR args...
  local port=$1 dir=$2; shift 2
  "$LLMMAN" hub serve --data-dir "$dir" --listen "127.0.0.1:$port" "$@" >"$WORK/hub-$port.log" 2>&1 &
  PIDS+=("$!")
  for _ in $(seq 100); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/v2/")" != 000 ] && return 0
    sleep 0.1
  done
  echo "hub on $port did not start"; cat "$WORK/hub-$port.log"; return 1
}

check() { # NAME FUNCTION   (runs it as an async list: `set -e` inside it is not disabled by an `if`)
  local name=$1; shift
  "$@" >"$WORK/$name.log" 2>&1 &
  wait $!
  case $? in
    0) RESULT[$name]="RAN AND PASSED" ;;
    77) RESULT[$name]="NOT RUN ($(tail -1 "$WORK/$name.log"))" ;;
    *) RESULT[$name]="RAN WITH FAILURES (see $WORK/$name.log)" ;;
  esac
  echo "${RESULT[$name]}: $name"
}
need() { command -v "$1" >/dev/null 2>&1 || { echo "$1 is not installed"; return 1; }; }
fails() { if "$@" >/dev/null 2>&1; then echo "unexpected success: $*"; return 1; fi; }

digest_of() { curl -s -o /dev/null -D - -H 'accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json' "http://$1/v2/$2/manifests/$3" | tr -d '\r' | awk -F': ' 'tolower($1)=="docker-content-digest"{print $2}'; }

command -v docker >/dev/null || { echo "docker is required"; exit 2; }
start_hub "$PORT" "$WORK/data" --open --sign-auto || exit 1

# A one-layer image built from scratch and tagged for the hub, for two platforms.
mkdir -p "$WORK/ctx/payload"
head -c 300000 /dev/urandom >"$WORK/ctx/payload/data.bin"
printf 'FROM scratch\nCOPY payload /payload\nLABEL org.test=1\n' >"$WORK/ctx/Dockerfile"
docker build -q --platform linux/amd64 -t "$H/lib/app:v1" "$WORK/ctx" >/dev/null || exit 1
docker build -q --platform linux/arm64 -t "$H/lib/app-arm:v1" "$WORK/ctx" >/dev/null || exit 1

docker_push_pull_tag_rm() {
  set -e
  docker push "$H/lib/app:v1"
  docker tag "$H/lib/app:v1" "$H/lib/app:v1-copy"
  docker push "$H/lib/app:v1-copy"
  d=$(digest_of "$H" lib/app v1); [ "$d" = "$(digest_of "$H" lib/app v1-copy)" ]
  docker rmi "$H/lib/app:v1" "$H/lib/app:v1-copy"
  docker pull "$H/lib/app:v1"
  curl -fs "http://$H/v2/lib/app/tags/list" | grep -q v1-copy
}
docker_multi_arch_imagetools() {
  set -e
  docker tag "$H/lib/app:v1" "$H/lib/multi:amd64"; docker push "$H/lib/multi:amd64"
  docker tag "$H/lib/app-arm:v1" "$H/lib/multi:arm64"; docker push "$H/lib/multi:arm64"
  docker buildx imagetools create -t "$H/lib/multi:latest" "$H/lib/multi:amd64" "$H/lib/multi:arm64"
  docker buildx imagetools inspect "$H/lib/multi:latest" | grep -q 'linux/arm64'
  docker pull --platform linux/arm64 "$H/lib/multi:latest"
}
buildx_push_with_registry_cache() {
  set -e
  printf '[registry."%s"]\n  http = true\n  insecure = true\n' "$H" >"$WORK/buildkitd.toml"
  docker buildx create --name hubtest --driver docker-container --driver-opt network=host --buildkitd-config "$WORK/buildkitd.toml" >/dev/null
  for tag in v1 v2; do
    docker buildx build --builder hubtest --push --provenance=true -t "$H/lib/built:$tag" \
      --cache-to "type=registry,ref=$H/lib/built:cache,mode=max,image-manifest=true,oci-mediatypes=true" \
      --cache-from "type=registry,ref=$H/lib/built:cache" "$WORK/ctx"
  done
  curl -fs "http://$H/v2/lib/built/tags/list" | grep -q cache
  docker buildx imagetools inspect "$H/lib/built:v2" >/dev/null
}
skopeo_copy_both_ways_all() {
  need "$SKOPEO" || return 77
  set -e
  "$SKOPEO" copy --dest-tls-verify=false --all "docker-daemon:$H/lib/app:v1" "docker://$H/lib/sk:v1" 2>/dev/null \
    || "$SKOPEO" copy --dest-tls-verify=false "docker://$H/lib/app:v1" "docker://$H/lib/sk:v1"
  "$SKOPEO" copy --src-tls-verify=false --dest-tls-verify=false --all "docker://$H/lib/multi:latest" "docker://$H/lib/sk-multi:latest"
  "$SKOPEO" copy --src-tls-verify=false --all "docker://$H/lib/sk-multi:latest" "oci:$WORK/sk-oci:latest"
  "$SKOPEO" copy --dest-tls-verify=false --all "oci:$WORK/sk-oci:latest" "docker://$H/lib/sk-back:latest"
  kids() { curl -s -H 'accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json' "http://$H/v2/lib/$1/manifests/latest" | python3 -c 'import json,sys; print(sorted(m["platform"]["architecture"] for m in json.load(sys.stdin)["manifests"]))'; }
  [ "$(kids multi)" = "$(kids sk-back)" ]
}
crane_copy_ls_catalog_delete() {
  need "$CRANE" || return 77
  set -e
  "$CRANE" copy --insecure "$H/lib/multi:latest" "$H/lib/crane-multi:latest"
  "$CRANE" copy --insecure "$H/lib/app:v1" "$H/lib/crane-app:v1"
  "$CRANE" ls --insecure "$H/lib/crane-app" | grep -q v1
  "$CRANE" catalog --insecure "$H" | grep -q lib/crane-app
  "$CRANE" manifest --insecure "$H/lib/crane-app:v1" >/dev/null
  "$CRANE" delete --insecure "$H/lib/crane-app:v1"
  fails "$CRANE" manifest --insecure "$H/lib/crane-app:v1"
}
oras_attach_discover_cp() {
  need "$ORAS" || return 77
  set -e
  echo '{"sbom":true}' >"$WORK/sbom.json"
  (cd "$WORK" && "$ORAS" attach --plain-http --artifact-type application/vnd.example.sbom "$H/lib/app:v1" sbom.json:application/json)
  "$ORAS" discover --plain-http "$H/lib/app:v1" | grep -q application/vnd.example.sbom
  "$ORAS" cp --from-plain-http --to-plain-http "$H/lib/app:v1" "$H/lib/oras-app:v1"
  "$ORAS" manifest fetch --plain-http "$H/lib/oras-app:v1" >/dev/null
}
cosign_sign_verify_attest_and_hub_signature() {
  need "$COSIGN" || return 77
  set -e
  cd "$WORK"
  D=$(digest_of "$H" lib/app v1)
  COSIGN_PASSWORD="" "$COSIGN" generate-key-pair >/dev/null
  echo '{"builder":"e2e"}' >pred.json
  COSIGN_PASSWORD="" "$COSIGN" sign --yes --key cosign.key --allow-insecure-registry --use-signing-config=false --tlog-upload=false "$H/lib/app@$D"
  "$COSIGN" verify --key cosign.pub --allow-insecure-registry --insecure-ignore-tlog "$H/lib/app@$D" >/dev/null
  COSIGN_PASSWORD="" "$COSIGN" attest --yes --key cosign.key --allow-insecure-registry --use-signing-config=false --tlog-upload=false --type custom --predicate pred.json "$H/lib/app@$D"
  "$COSIGN" verify-attestation --key cosign.pub --allow-insecure-registry --insecure-ignore-tlog --type custom "$H/lib/app@$D" >/dev/null
  # the hub's own signature of the image, from its published key
  curl -fs "http://$H/hub/v1/keys" | python3 -c 'import json,sys; print(json.load(sys.stdin)["keys"][0]["public_key_pem"])' >hub.pub
  "$COSIGN" verify --key hub.pub --new-bundle-format=false --insecure-ignore-tlog --allow-insecure-registry "$H/lib/app@$D" >/dev/null
}
docker_login_token_flow() {
  set -e
  A="127.0.0.1:$((PORT+1))"
  printf '[[tokens]]\nname = "writer"\ntoken = "e2e-writer-secret"\ngrants = [ { repo = "team/*", access = "write" } ]\n' >"$WORK/auth.toml"
  start_hub "$((PORT+1))" "$WORK/data-auth" --auth-file "$WORK/auth.toml"
  docker tag "$H/lib/app:v1" "$A/team/app:v1"
  fails docker push "$A/team/app:v1"
  docker login -u anyone -p e2e-writer-secret "$A"
  docker push "$A/team/app:v1"
  docker tag "$H/lib/app:v1" "$A/other/app:v1"
  fails docker push "$A/other/app:v1"
  docker logout "$A"
  docker rmi "$A/team/app:v1" "$A/other/app:v1" >/dev/null
  fails docker pull "$A/team/app:v1"
}
hub_copy_uncompressed_and_preserve_digests() {
  set -e
  C="127.0.0.1:$((PORT+2))"
  start_hub "$((PORT+2))" "$WORK/data-copy" --open
  "$LLMMAN" hub copy "$H/lib/multi:latest" "$C/copy/multi:latest"
  "$LLMMAN" hub copy --preserve-digests "$H/lib/multi:latest" "$C/copy/multi-kept:latest"
  [ "$(digest_of "$H" lib/multi latest)" = "$(digest_of "$C" copy/multi-kept latest)" ]
  [ "$(digest_of "$H" lib/multi latest)" != "$(digest_of "$C" copy/multi latest)" ]
  curl -fs -H 'accept: application/vnd.oci.image.index.v1+json' "http://$C/v2/copy/multi/manifests/latest" | grep -q 'image.index.v1'
  docker pull --platform linux/amd64 "$C/copy/multi:latest"
  docker pull --platform linux/amd64 "$C/copy/multi-kept:latest"
  # a second copy moves nothing
  "$LLMMAN" hub copy "$H/lib/multi:latest" "$C/copy/multi:latest" | grep -q '0 layers copied'
}

check docker_push_pull_tag_rm docker_push_pull_tag_rm
check docker_multi_arch_imagetools docker_multi_arch_imagetools
check buildx_push_with_registry_cache buildx_push_with_registry_cache
check skopeo_copy_both_ways_all skopeo_copy_both_ways_all
check crane_copy_ls_catalog_delete crane_copy_ls_catalog_delete
check oras_attach_discover_cp oras_attach_discover_cp
check cosign_sign_verify_attest_and_hub_signature cosign_sign_verify_attest_and_hub_signature
check docker_login_token_flow docker_login_token_flow
check hub_copy_uncompressed_and_preserve_digests hub_copy_uncompressed_and_preserve_digests

echo; echo "==== images e2e summary ===="
bad=0
for k in $(printf '%s\n' "${!RESULT[@]}" | sort); do
  printf '%-46s %s\n' "$k" "${RESULT[$k]}"
  case "${RESULT[$k]}" in *FAILURES*) bad=1;; esac
done
exit $bad
