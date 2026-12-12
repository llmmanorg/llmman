#!/usr/bin/env python3
"""Read-only requests for small public artifacts over the internet: a manifest and a small blob
from Docker Hub and from the Hugging Face container registry (cr.hf.co), and the same sizes from a
hub on loopback. The hosted numbers include the WAN, TLS and the CDN; they are not comparable
with loopback and say nothing about either service under other conditions. Nothing is pushed.

Usage: hub-wan-probe.py [--runs N] [--hub HOST:PORT/OWNER/NAME:TAG]
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"])


def get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), r.headers


def token(realm, service, repo):
    body, _ = get(f"{realm}?service={service}&scope=repository:{repo}:pull")
    return json.loads(body)["token"]


class Registry:
    def __init__(self, base, repo, tok=None):
        self.base, self.repo, self.tok = base, repo, tok

    def h(self, accept=None):
        h = {"Authorization": f"Bearer {self.tok}"} if self.tok else {}
        if accept:
            h["Accept"] = accept
        return h

    def manifest(self, ref):
        return get(f"{self.base}/v2/{self.repo}/manifests/{ref}", self.h(ACCEPT))[0]

    def blob(self, digest):
        return get(f"{self.base}/v2/{self.repo}/blobs/{digest}", self.h())[0]


def first_manifest(reg, ref):
    m = json.loads(reg.manifest(ref))
    if "manifests" in m:
        pick = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")
        return json.loads(reg.manifest(pick["digest"]))
    return m


def probe(name, reg, ref, runs, layer_max):
    m = first_manifest(reg, ref)
    cfg = m["config"]["digest"]
    layers = [l for l in m["layers"] if l["size"] <= layer_max]
    rows = []
    for label, fn, size in (
        ("manifest GET", lambda: reg.manifest(ref), len(reg.manifest(ref))),
        ("config blob GET", lambda: reg.blob(cfg), m["config"]["size"]),
        *([(f"layer GET", lambda l=layers[0]: reg.blob(l["digest"]), layers[0]["size"])] if layers else []),
    ):
        ts = []
        for _ in range(runs):
            t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
        ts.sort()
        rows.append((name, label, size, statistics.median(ts), ts[min(len(ts) - 1, int(len(ts) * 0.95))]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--hub", help="HOST:PORT/OWNER/NAME:TAG of a hub holding a small image")
    a = ap.parse_args()
    rows = []
    try:
        t = token("https://auth.docker.io/token", "registry.docker.io", "library/alpine")
        rows += probe("Docker Hub library/alpine:3.21 (INTERNET)", Registry("https://registry-1.docker.io", "library/alpine", t), "3.21", a.runs, 8 << 20)
    except Exception as e:
        print(f"Docker Hub: not measured ({e})", file=sys.stderr)
    try:
        t = token("https://huggingface.co/api/registry/token", "https://cr.hf.co", "vllm/vllm")
        rows += probe("cr.hf.co vllm/vllm:latest (INTERNET)", Registry("https://cr.hf.co", "vllm/vllm", t), "latest", a.runs, 8 << 20)
    except Exception as e:
        print(f"cr.hf.co: not measured ({e})", file=sys.stderr)
    if a.hub:
        host, rest = a.hub.split("/", 1)
        repo, _, ref = rest.partition(":")
        rows += probe("hub on loopback (not comparable)", Registry(f"http://{host}", repo), ref or "latest", a.runs, 8 << 20)
    print(f"| registry | request | bytes | median ms (n={a.runs}) | p95 ms |")
    print("|---|---|---|---|---|")
    for name, label, size, med, p95 in rows:
        print(f"| {name} | {label} | {size} | {med * 1000:.0f} | {p95 * 1000:.0f} |")


main()
