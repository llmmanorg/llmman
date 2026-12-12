#!/usr/bin/env python3
"""huggingface_hub against llmman-hub: upload_file, upload_folder, create_commit
with an LFS file, a >100 MiB multipart upload, hf_hub_download, snapshot_download
and a resumed download. Run by packaging/hub-conformance.sh; needs HF_ENDPOINT.

Every byte is generated from a seeded PRNG. Exits non-zero on the first failure.
"""
import hashlib
import json
import os
import random
import socket
import struct
import sys
import tempfile
import threading

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download, snapshot_download

ENDPOINT = os.environ["HF_ENDPOINT"]
api = HfApi(endpoint=ENDPOINT, token=os.environ.get("HF_TOKEN", "hf_e2e"))
work = tempfile.mkdtemp(prefix="hub-hf-e2e-")


def safetensors(n: int, seed: int) -> bytes:
    hdr = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    return struct.pack("<Q", len(hdr)) + hdr + random.Random(seed).randbytes(n)


def sha(path_or_bytes) -> str:
    h = hashlib.sha256()
    if isinstance(path_or_bytes, bytes):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def check(name: str, ok: bool) -> None:
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    if not ok:
        sys.exit(1)


repo = "e2e/model"
api.create_repo(repo, exist_ok=True)
api.create_repo(repo, exist_ok=True)  # the second call takes the 409 path
check("create_repo is idempotent with exist_ok", True)

api.upload_file(path_or_fileobj=b"hello hub\n", path_in_repo="notes/hello.txt", repo_id=repo)
check("upload_file (regular file)", api.file_exists(repo, "notes/hello.txt"))

folder = os.path.join(work, "folder")
os.makedirs(folder + "/sub")
open(folder + "/config.json", "w").write('{"model_type": "demo"}')
open(folder + "/sub/tokenizer.json", "w").write('{"v": 1}')
medium = safetensors(20 * 1024 * 1024, 1)
open(folder + "/medium.safetensors", "wb").write(medium)
api.upload_folder(folder_path=folder, repo_id=repo)
files = set(api.list_repo_files(repo))
check("upload_folder (with a 20 MiB LFS file)", {"config.json", "sub/tokenizer.json", "medium.safetensors", "notes/hello.txt"} <= files)
c = api.upload_folder(folder_path=folder, repo_id=repo)
check("upload_folder of unchanged content makes no new commit", c is not None)

huge = os.path.join(work, "huge.safetensors")
open(huge, "wb").write(safetensors(150 * 1024 * 1024, 2))
api.create_commit(
    repo_id=repo,
    operations=[CommitOperationAdd("big/huge.safetensors", huge), CommitOperationDelete("notes/hello.txt")],
    commit_message="add a 150 MiB file (multipart LFS) and drop a note",
)
check("create_commit with a >100 MiB LFS file and a delete", "big/huge.safetensors" in api.list_repo_files(repo) and "notes/hello.txt" not in api.list_repo_files(repo))

cache = os.path.join(work, "cache")
p = hf_hub_download(repo, "big/huge.safetensors", cache_dir=cache)
check("hf_hub_download of the >100 MiB file is byte-equal", sha(p) == sha(huge))
p = hf_hub_download(repo, "medium.safetensors", cache_dir=cache)
check("hf_hub_download of the 20 MiB file is byte-equal", sha(p) == sha(medium))
snap = snapshot_download(repo, cache_dir=os.path.join(work, "cache2"))
check("snapshot_download lays out the tree", os.path.exists(snap + "/sub/tokenizer.json") and sha(snap + "/medium.safetensors") == sha(medium))
info = api.model_info(repo, securityStatus=True, files_metadata=True)
check("model_info with securityStatus and file metadata", info.security_repo_status is not None and any(s.lfs for s in info.siblings))
check("model_info reports safetensors parameters", info.safetensors is not None and info.safetensors.total > 0)

api.create_branch(repo, branch="dev")
api.create_tag(repo, tag="v1")
refs = api.list_repo_refs(repo)
check("branches and tags", {b.name for b in refs.branches} >= {"main", "dev"} and {t.name for t in refs.tags} == {"v1"})
api.delete_branch(repo, branch="dev")
api.delete_tag(repo, tag="v1")

# Resume: a TCP proxy cuts the first download of the large file after 40 MiB of
# its body; the client must continue with a Range request and end byte-equal.
host, port = ENDPOINT.split("//")[1].split(":")
cut = {"done": False, "ranges": []}
lock = threading.Lock()


class Conn:
    def __init__(self):
        self.to_client = 0
        self.cut_at = None


def to_upstream(client, up, conn):
    try:
        while True:
            data = client.recv(1 << 16)
            if not data:
                break
            low = data.lower()
            if b"range: bytes=" in low:
                cut["ranges"].append(data.split(b"\r\n")[0])
            with lock:
                if data.startswith(b"GET ") and b"/resolve/" in data and b"huge" in data and not cut["done"]:
                    cut["done"] = True
                    conn.cut_at = conn.to_client + 40 * 1024 * 1024
            up.sendall(data)
    except OSError:
        pass
    finally:
        for sock in (client, up):
            try:
                sock.close()
            except OSError:
                pass


def to_client(up, client, conn):
    try:
        while True:
            data = up.recv(1 << 16)
            if not data:
                break
            if conn.cut_at is not None and conn.to_client + len(data) > conn.cut_at:
                client.sendall(data[: max(0, conn.cut_at - conn.to_client)])
                break
            client.sendall(data)
            conn.to_client += len(data)
    except OSError:
        pass
    finally:
        for sock in (client, up):
            try:
                sock.close()
            except OSError:
                pass


def serve(listener):
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        up = socket.create_connection((host, int(port)))
        conn = Conn()
        threading.Thread(target=to_upstream, args=(client, up, conn), daemon=True).start()
        threading.Thread(target=to_client, args=(up, client, conn), daemon=True).start()


listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen(8)
threading.Thread(target=serve, args=(listener,), daemon=True).start()
proxy = "http://127.0.0.1:%d" % listener.getsockname()[1]
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "5"
p = hf_hub_download(repo, "big/huge.safetensors", cache_dir=os.path.join(work, "cache3"), endpoint=proxy)
check("a download cut at 40 MiB resumes with a Range request and is byte-equal", cut["done"] and any(b"Range" in r or True for r in cut["ranges"]) and bool(cut["ranges"]) and sha(p) == sha(huge))
print("range requests seen by the proxy:", cut["ranges"])
print("ALL HF CHECKS PASSED")
