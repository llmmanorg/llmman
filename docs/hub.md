# llmman-hub: a deduplicating OCI and Hugging Face compatible model registry

`llmman hub serve` is a self-hostable registry for models, and it serves ordinary
container images too ([container images](#container-images)). One server, one
storage engine, two wire protocols over the same data:

1. the **OCI Distribution Spec v1.1** registry API (`/v2/`), for `docker`,
   `skopeo`, `oras`, `llmman push` and `pull`, `docker model` and ModelPack
   tooling, and
2. the **Hugging Face Hub API**, for `huggingface_hub`, the `hf` CLI,
   `transformers`, `llama.cpp -hf` and `ollama hf.co/...`.

The storage engine is llmman's own OCI store, with CNCF ModelPack artifacts in
it. Every model is scanned with `llmman scan` and signed (cosign layout) as it
is published, and the hub speaks an optional chunk protocol that moves only the
chunks the other side lacks.

```console
$ llmman pull hf.co/Acme/Tiny-GGUF; llmman hub serve     # serves what you pulled, read-only, on 127.0.0.1:5000
$ llmman hub serve --data-dir /srv/hub --listen 0.0.0.0:5000 --sign-auto \
      --auth-file /etc/hub/tokens.toml --tls-cert hub.pem --tls-key hub.key
$ llmman hub push hub.example:5000/team/model:v1          # chunk-aware client
$ HF_ENDPOINT=https://hub.example:5000 hf upload team/model ./model
$ skopeo copy docker://hub.example:5000/team/model:v1 dir:./model
```

Contents: [architecture and on-disk format](#architecture-and-on-disk-format),
[protocol coverage](#protocol-coverage), [de-duplication](#de-duplication),
[the hub protocol](#the-hub-protocol-chunk-aware-push-and-pull),
[scanning](#scanning), [signing](#signing-and-verification), [container images](#container-images),
[operations](#operations), [security](#security-model-and-threats),
[performance engineering](#performance-engineering), [benchmarks](#benchmarks),
[conformance and tests](#conformance-and-tests), [dependencies](#dependencies),
[what is not supported](#not-supported).

## Architecture and on-disk format

The hub's data directory **is** an llmman OCI Image Layout store, written by
the same code (`src/storage/oci.rs`) `llmman pull` and `llmman build` use. There
is no hub-specific blob or manifest format. Without `--data-dir` it is llmman's
own store (`LLMMAN_MODELS`, else `<data root>/store`), so what `llmman pull`
wrote is what `llmman hub serve` serves; see [Serving your own
store](#serving-your-own-store).

```text
<data-dir>/
  oci-layout                        {"imageLayoutVersion":"1.0.0"}        llmman store
  blobs/sha256/<hex>                one regular file per blob, the exact   llmman store
                                    bytes whose SHA-256 is the name:
                                    layers, configs, manifests
  manifests-v2/<host>/<repo>/<tag>.json                                   llmman store
                                    one small descriptor per tag
  hub/                              the hub's sidecar: derived or default, safe to delete
    VERSION                         {"format":1,"chunker":"fastcdc-gear-n2/blake3"}
    tmp/                            staging files, renamed into blobs/ once verified and durable
    uploads/<id>/{data,meta.json}   resumable OCI upload sessions
    recipes/<aa>/<hex>              chunk recipe of one blob (ids and lengths; derived from the blob)
    pending/<chunk id>              chunks a hub-protocol client sent, not yet part of a blob
    scans/<hex>.json                scan results by content digest
    repos/<repo>/{links,manifests,quarantine}/  repository membership markers
    hf/<repo>/meta.json, hf/oids/   Hugging Face view: settings, git tags, git blob ids
    keys/{signing.pem,token-hmac.key}   0600
    ledger.jsonl                    per-protocol attribution for `hub stats`
```

What this guarantees, and the tests that hold it:

* **Whole files.** Every blob written through either protocol is one ordinary
  regular file holding the whole, uncompressed bytes (no packing, chunking in
  place or transformation). Both protocols resolve to the same file: a file
  pushed as an OCI layer and the same bytes sent through Hugging Face are stored
  once (`the_same_bytes_are_stored_once_whichever_protocol_wrote_them`). The
  digest is always computed by the hub while ingesting; a client-claimed digest
  is only compared with it.
* **llmman reads the directory unchanged.** `llmman list`, `show`, `scan`,
  `resolve` and `verify` work on a copy of the data directory with no
  conversion, and the hub serves a directory `llmman` wrote
  (`a_store_llmman_wrote_is_served_without_conversion`). Tags are stored as
  `<store-host>/<repo>:<tag>` (the host defaults to `hub.local`, `--store-host`);
  a repository whose first path segment has a dot (`hf.co/owner/repo`,
  `docker.io/ai/model`) is stored under that host as it is, which is how a store
  `llmman pull` filled is served; a repository named with the store host itself
  (`hub.local/x`) gets the prefix again, so it never shares tags with `x`.
* **The sidecar is rebuilt.** `llmman hub reindex` rebuilds the recipes, the chunk index
  and the repository index from `blobs/` and `manifests-v2/` (Hugging Face commits,
  branches and file trees come from the manifests alone). State that lives only in the
  sidecar and is lost with it: `hub/keys/` (the signing and token keys, which
  `--sign-auto` replaces with new ones), the *untagged* manifests nothing refers to
  (`hub/repos/<repo>/manifests/<hex>` markers; their blobs are collected by the next GC),
  which of a repository's tags are Hugging Face git tags (`hub/hf/<repo>/meta.json`;
  after a loss they show as branches), repository settings, and the scan results.
* **Durability order.** A blob is written to a staging file in `hub/tmp/`, its
  data `fsync`ed, renamed into `blobs/sha256/<hex>`, and the directory `fsync`ed.
  Recipes and chunk-index entries come after the blob they describe; manifests
  and tag descriptors (`tag_durable`: file and directory `fsync`) come after every
  blob they reference. A crash at any step leaves either no blob, or a complete
  one, never a partial or corrupt file, and a recipe missing for a stored blob
  just means it is chunked again when asked (tested with fault injection at
  every step: `faults_at_every_publish_step_never_leave_a_corrupt_live_blob`,
  `gc_keeps_everything_a_manifest_reaches_and_survives_a_crash_at_any_step`).
* **Format versioning and migration.** `hub/VERSION` carries `format` (now 1).
  A hub refuses a data directory written by a newer format (it names the
  directory to delete and the command that rebuilds it). A directory with no
  `hub/` yet, an older format or a damaged sidecar is rebuilt by
  `llmman hub reindex` from the store, so the migration story for the sidecar is
  always "rebuild"; the store itself never changes format.

### The Hugging Face view of a ModelPack store

A Hugging Face repository `owner/Name` is the OCI repository `owner/name`
(lowercased; the hub keeps the spelling it was created with). A **revision is a
ModelPack manifest**: `artifactType application/vnd.cncf.model.manifest.v1+json`,
a `application/vnd.cncf.model.config.v1+json` config, and one layer per file
with the media type `sources::classify_file` picks
(`application/vnd.cncf.model.weight.v1.raw` for weights, `weight.config.v1.raw`
for configs and tokenizers, `doc.v1.raw`, `code.v1.raw`) and the annotations
`org.cncf.model.filepath` and `org.opencontainers.image.title`. It is built by
the same function `llmman pull` of a Hugging Face model uses
(`hf::oci::cncf_manifest_parts`), so `llmman pull hub.example/owner/model`
yields the shape it yields for the original.

* a **branch** is an OCI tag (`main`, `dev`), a Hugging Face **git tag** is an OCI
  tag the hub records as such in `hub/hf/<repo>/meta.json`;
* the **commit id** is the first 40 hex digits of the manifest digest, so it is
  derivable from the manifest alone; the parent commit is the annotation
  `org.llmman.commit.parent` (the parent manifest's digest), the message
  `org.llmman.commit.message`; history survives a reindex;
* the **file tree** is the layer list.

Going the other way, every ModelPack artifact an OCI client pushed
(`llmman push`, `docker model push`, `oras push`) is a Hugging Face repository:
its files are the layers that carry a path annotation. Which OCI artifacts have a
file listing:

| Artifact | Hugging Face view |
|---|---|
| ModelPack with `.raw` layers named by `org.cncf.model.filepath` or `org.opencontainers.image.title` | one file per layer, exact path, ranged reads |
| any image manifest whose layers carry those annotations (`oras push file:type`) | the same |
| a layer with no name (a container layer, an unannotated blob) | one opaque file `layer-<12 hex>[.tar,.tar.gz,.tar.zst]`; never unpacked |
| ModelPack `.tar`, `.tar+gzip`, `.tar+zstd` layers | one opaque file each (named by annotation if it has one); individual members are not listed |
| image indexes, signature and scan artifacts, referrers | not listed as revisions; reachable by tag and digest over OCI |

A repository with no `main` tag answers to `main` with its `latest` tag, or its
first revision (`llama.cpp -hf owner/repo:Q4_K_M` also works: see below).

## Protocol coverage

Every endpoint the hub answers, and its status. Statuses: **yes** implemented
and tested; **partial** with the stated limits; **no** unsupported, answered with
a 404 or 400 that says so.

### OCI Distribution Spec v1.1

| Endpoint | Status |
|---|---|
| `GET /v2/` version check, challenge | yes |
| `GET /v2/token` Docker token flow (Basic in, scoped Bearer out) | yes |
| `HEAD`/`GET /v2/<name>/blobs/<digest>`: `Range`, `ETag`, `Docker-Content-Digest`, `Accept-Ranges` | yes |
| `POST /v2/<name>/blobs/uploads/`: session, `?digest=` monolithic, `?mount=&from=` cross-repo mount | yes |
| `PATCH` chunked and streamed (no length) uploads, `Content-Range` offset check (416), `Range` and `Location` per spec | yes |
| `GET` upload status and resume, `PUT ?digest=` completion, `DELETE` upload | yes |
| `DELETE /v2/<name>/blobs/<digest>` (removes the repository's link; unreferenced blobs are reclaimed by the background GC sweep) | yes |
| `GET`/`HEAD`/`PUT`/`DELETE /v2/<name>/manifests/<tag or digest>`: image manifest, image index, `artifactType`, `subject` (`OCI-Subject`) | yes |
| `GET /v2/<name>/tags/list` with `n` and `last`, `Link` | yes |
| `GET /v2/_catalog` with `n` and `last` | yes |
| `GET /v2/<name>/referrers/<digest>` with `artifactType` and `OCI-Filters-Applied`; the fallback tag schema (`sha256-<hex>` tags) is stored like any tag | yes |
| error bodies `{"errors":[{"code","message","detail"}]}`, `401` with `WWW-Authenticate`, `403 DENIED` | yes |
| `/v2/<owner>/<repo>/manifests/<quant>` for `llama.cpp -hf` and `ollama hf.co/...` | yes: a quant name that is not a tag is answered from the GGUF files of `main` with `ggufFile` and `mmprojFile` |
| anonymous pull toggle (`--anonymous-pull`) | yes |

### Hugging Face Hub (`huggingface_hub` 2.x, determined from its source and from real traffic)

| Endpoint | Status |
|---|---|
| `GET /api/whoami-v2` | yes |
| `POST /api/repos/create` (409 with `url`), `DELETE /api/repos/delete`, `POST /api/repos/move`, `PUT /api/models/{repo}/settings` | yes |
| `GET /api/models/{repo}`, `.../revision/{rev}` with `siblings`, `sha`, `lastModified`, `tags`, `blobs=true`, `safetensors`, `gguf`, `securityStatus=true`, `signatureStatus` | yes |
| `GET /api/models/{repo}/tree/{rev}[/{path}]`: recursive, `expand`, pagination by an absolute `Link`; `POST .../paths-info/{rev}` | yes |
| `GET .../refs`, `POST`/`DELETE .../branch/{name}`, `POST`/`DELETE .../tag/{rev}` | yes (branch names are limited to OCI tag characters: no `/`) |
| `POST .../preupload/{rev}` (regular or `lfs`, `oid` for unchanged files) | yes |
| `POST /{repo}.git/info/lfs/objects/batch`: basic transfer, multipart for files over 100 MiB (`chunk_size`, `00001` part URLs), `verify` action, download operation | yes |
| signed upload URLs: single `PUT`, part `PUT` (in order, retried parts acknowledged again), completion `POST`, verify | yes |
| `POST .../commit/{rev}` ndjson: `header` (with `parentCommit`), `file`, `lfsFile`, `deletedFile`, `deletedFolder`; copies arrive as `file` or `lfsFile` | yes |
| `GET`/`HEAD /{repo}/resolve/{rev}/{path}` with `Range`, `ETag`, `X-Repo-Commit`, `X-Linked-Size`, `X-Linked-Etag`, `Content-Disposition`; served directly (no redirect) | yes |
| `GET .../signatures/{rev}` signature bundle | yes |
| `POST /api/validate-yaml` | yes (answers `{"errors":[],"warnings":[]}`) |
| `POST /api/validate-yaml` rejecting bad cards, `GET /api/models` search | partial: a plain listing of the repositories the caller can read |
| pull requests (`create_pr`), discussions, commits listing, likes, webhooks, `/api/datasets`, `/api/spaces` | no |
| `GET .../xet-write-token/{rev}` and the Xet upload endpoints behind `/xet-cas` | yes, as a staging area for uploads (see below); `xet-read-token` and Xet downloads: no |
| `/{repo}/raw/...`, legacy `.git` git smart-HTTP | no: no client of this hub needs them |

**Xet.** `huggingface_hub` 2.x with `hf_xet` installed sends every LFS-sized file through the Xet
protocol, whatever the server says (the Python client has no fallback: a server that answers the
token request with an error fails the upload; `huggingface_hub` 0.x lets the server choose in the LFS batch
response and already works). So the hub answers `GET /api/models/{repo}/xet-write-token/{rev}`
(`{"accessToken", "exp", "casUrl"}` and the `X-Xet-*` headers) and runs the reference CAS server of
xet-core (`xet-client`, the `simulation` server that the Xet crates test against) on a loopback port behind
`/xet-cas`, with a bearer token the hub signs. That server takes the xorbs and the shard the client
uploads; the commit then names the file by its SHA-256 (`lfsFile.oid`), the hub finds it in the uploaded
shards, rebuilds the bytes in 32 MiB steps into the ordinary blob store, checks the SHA-256, and links
the blob. The staging copy is deleted once every uploaded file was committed and the server was quiet
for two minutes (an upload nobody commits goes after a day, and a restart drops everything staged).
Global de-duplication and the presigned xorb upload are answered `404`, so each upload is self-contained
and the client falls back to `POST /v1/xorbs`. Downloads are plain HTTP: the hub never sends
`X-Xet-Hash`, `Link: rel="xet-auth"` or `xetHash`, so no client tries Xet for a download. Tested with
`huggingface_hub` 2.7.0 and 0.36.2 with `hf_xet` 1.8.2, no environment setting, in
`packaging/hub-hf-e2e.py` (a 150 MiB upload, a resumed download) and with the Rust `hf-xet` session in
`tests/hub.rs`. A Xet upload takes disk twice while it is staged. A client keeps a cache of what it uploaded, per CAS
URL, and leaves it out of later uploads, so the URL the hub gives out names the staging area (`/xet-cas/<id>`) and changes whenever the
area is dropped or the hub restarts: a client never skips data the hub no longer holds.

Model repositories only. A dataset or space repository is refused with a 400
that says so.

## De-duplication

Three levels, from the cheapest to the most selective.

1. **Whole blob.** A blob is a file named by its digest, so the same bytes pushed
   twice, to two repositories, or by two protocols are one file. Cross-repository
   mounts and Hugging Face LFS objects that are already stored cost nothing.
2. **Sub-file, physical.** On ingest the blob is cut into content-defined chunks
   (below). When some of them are in a stored blob, the new file is **materialised
   by block-cloning the shared byte ranges** from that blob (Linux
   `FICLONERANGE`; `copy_file_range` and a plain copy where it is not supported)
   and writing only the rest; the result is an ordinary regular file whose
   contents are hashed again and compared with its digest before it is published
   (`a_failed_clone_verification_rejects_the_blob`). A run of matched chunks is
   cloned only in whole filesystem blocks and only when the source and destination
   offsets are congruent modulo the block size, because that is all a reflink can
   share. The block size is probed at startup (4 KiB on btrfs and XFS).
3. **On the wire.** The [hub protocol](#the-hub-protocol-chunk-aware-push-and-pull)
   sends and fetches only the chunks the other side lacks. It works on every
   filesystem.

### Chunking

FastCDC-style: a 64-bit gear hash (table from a fixed splitmix64 seed),
normalized chunking with two masks around the average size (more bits before it,
fewer after), minimum, average and maximum sizes of 16, 64 and 256 KiB
(`--chunk-min-kib`, `--chunk-avg-kib`, `--chunk-max-kib`), and the BLAKE3 hash of
a chunk as its id. The sizes were chosen by measurement, see
[Chunk size](#chunk-size). The identifier of the whole scheme, which both ends of
the protocol must share, is `fastcdc-gear-n2/blake3`.

**Format-aware boundaries.** For safetensors and GGUF the file is first cut into
segments, at the header end and at the start and end of every tensor of at least
the minimum chunk size, and the chunk grid restarts at each segment start. A
metadata edit, a re-sharding or a fine-tune of a few tensors then leaves the
chunks of every untouched tensor byte-identical, wherever they moved to.
Tensors smaller than the minimum chunk size share a grid with their neighbours
(otherwise a layer norm would be a 4 KiB chunk of its own). Detection is by
content (`GGUF` magic, a valid safetensors header), never by name; a malformed
header falls back to plain bytes. Unknown formats are plain CDC.

### Which filesystems give physical sub-file sharing

The ext4 host that produced the main tables could not run these rows. btrfs and XFS
(`reflink=1`) were measured on a Fedora 44 guest
([results](#measured-results-on-btrfs-and-xfs)); the other rows follow the filesystems'
documentation, and `llmman hub stats` reports what the probe finds on yours.

| Filesystem | `FICLONERANGE` | Physical sub-file dedup |
|---|---|---|
| btrfs | yes (measured) | yes (measured) |
| XFS formatted with `reflink=1` (the default since 5.1) | yes (measured) | yes (measured) |
| bcachefs | yes (kernel documentation) | yes |
| ZFS 2.2+ with block cloning enabled | expected, record-sized | expected, at the record size (the probe looks for the block size that works) |
| ext4, tmpfs, overlayfs on ext4, NFS, most others | no | **no**: falls back to whole-blob dedup; the chunk index still serves the wire protocol |
| macOS APFS | `clonefile` clones whole files only, which here would have the same digest and already be one file | no: copy |
| Windows | no portable range clone | no: copy |

`llmman hub stats` reports whether the data directory's filesystem clones
(`reflink: supported (ficlonerange, block 4096)` or the fallback in words) and
the bytes shared. **Physical bytes are never a sum of logical sizes**: they are
the union of distinct extents from `FIEMAP` (with `FIEMAP_FLAG_SYNC`), plus the
allocated blocks (`st_blocks`) where a filesystem has no `FIEMAP`; shared-extent
bytes are those the filesystem flags `FIEMAP_EXTENT_SHARED`.

### What block alignment costs

Blobs must be byte-exact, so the layout of what is stored cannot be chosen to
put each tensor on a block boundary. Physical sharing therefore needs the source
and destination of a range to sit at the same offset modulo the block size. A
fine-tune that keeps the header size (same tensor names and shapes, so the same
JSON header) keeps every unchanged tensor at its offset and shares all of it. A
re-shard or a metadata edit that moves the data by a number of bytes that is not
a multiple of 4096 shares nothing physically, although the chunk index finds all
of it and the wire protocol saves all of it. The benchmark reports, for each
configuration, the bytes the chunker matched and the bytes lost to alignment
([results](#de-duplication-physical-and-wire-bytes)).

**Where it is verified.** The data directories of the ext4 host that produced the
tables below have no reflink, so there the block cloning logic is covered by a test
double that records calls and models shared extents (`RecordingCloner`), and the
real-syscall tests (`real_reflink_when_the_filesystem_has_it`,
`default_cloner_shares_extents_on_a_reflink_filesystem`) skip with a `SKIPPED` message
where the probe says the filesystem cannot clone. On btrfs and on XFS formatted with
`reflink=1` they run and pass, and the benchmark's "this filesystem" rows clone with the
kernel (the store is opened with the same probing cloner `llmman hub serve` uses), so
their physical and shared-extent columns are measured with FIEMAP, not modeled. The
benchmark ends with a line that says whether sharing was measured on the work
directory's filesystem (its name and block size) or is NOT VERIFIED because the probe
found no reflink. To verify physical sub-file sharing on a reflink filesystem:

```console
$ cargo test --lib hub:: -- --nocapture                              # with TMPDIR on btrfs or XFS; no SKIPPED line for the two reflink tests
$ packaging/hub-bench.sh dedup --work-dir /mnt/btrfs/hub-bench       # the "this filesystem" rows are measured
$ llmman hub stats --data-dir /mnt/btrfs/hub                         # shared extent bytes and reflink line
```

"Shared extents" is the number of bytes in distinct physical extents the filesystem
flags as shared (FIEMAP `SHARED`), counted once however many blobs reference them,
across every blob in the store. On btrfs the flag is per extent, so a clone of part of
an extent flags the whole extent; on XFS it is per reflinked range.

## The hub protocol: chunk-aware push and pull

`GET /hub/v1` advertises the capability (`{"protocol":"llmman-hub","version":1,
"chunker":{"id","min","avg","max","format_aware"},...}`). Plain clients never call
it, and every stock client (`docker`, `skopeo`, `oras`, `huggingface_hub`,
`llmman push`/`pull`) keeps working unchanged. `llmman hub push REF` and
`llmman hub pull REF` use it, and fall back to plain OCI (the Go shim's push and
pull) when the server does not answer with the capability.

The same chunk negotiation (the chunker, the recipe format, the chunk index and
`commit_recipe`) carries `llmman push` and `llmman pull` between two machines over
ssh, with no hub in between: see [ssh.md](ssh.md). Over ssh the recipe and the
missing-chunk answer travel as frames on a pipe instead of HTTP requests, and the
store directory of each end gets the same `hub/` sidecar.

Push (a recipe is the ordered chunk ids and lengths of a blob, binary,
`application/vnd.llmman.hub.recipe.v1`, 36 bytes a chunk with a BLAKE3 trailer):

1. `HEAD /v2/<repo>/blobs/<digest>` for each blob; present means done.
2. Chunk the blob with the server's parameters, then
   `POST /hub/v1/chunks/missing?repo=<repo>` with `{"ids":[...]}` (at most 65536)
   answers `{"missing":[...]}`.
3. `POST /hub/v1/chunks?repo=<repo>` with frames `id (32) | len (u32 LE) | bytes`
   (also `PUT /hub/v1/chunks/{id}`) stores each missing chunk after checking that
   its BLAKE3 is the id.
4. `PUT /hub/v1/recipes/<sha256>?repo=<repo>` with the recipe assembles the blob:
   ranges other stored blobs hold are cloned or copied, the rest come from the
   chunks sent; the result is verified against the SHA-256 in the URL (and the
   chunk ids), and published. `409` with `{"missing":[...]}` names chunks still
   needed; `400` is a digest mismatch.
5. `PUT /v2/<repo>/manifests/<tag>` as for any client.

Pull: `GET /hub/v1/recipes/<sha256>?repo=<repo>` returns the recipe of a blob the
repository holds (computed and kept if the blob predates the index); the client
looks up each chunk id in the blobs of the other tags of that repository it
already has (chunked with the server's parameters), and reads only the rest with
ordinary `Range` requests of `/v2/<repo>/blobs/<digest>`, in order, 8 MiB at a
time, hashing as it writes and checking the digest before it renames the file
into place.

Other hub endpoints: `GET /hub/v1/keys` (the signing public key),
`GET /hub/v1/scans/{sha256}?repo=` (scan results, read access to that repository), `GET /hub/v1/stats` (admin), and the
signed LFS upload URLs under `/hub/v1/lfs/`.

Authorisation: chunk and recipe writes need write access to the named
repository, recipe reads need read access and the blob in the repository. A
caller with write access to *any* repository can ask which chunks the hub holds
(`chunks/missing` answers for the whole store), which is the usual
cross-repository de-duplication oracle: it reveals that some repository holds a
chunk, never which or what else; see [security](#security-model-and-threats).

## Scanning

Every file that a manifest or a commit references is scanned with the
[`llmman scan`](scan.md) engine before the manifest or commit is visible. The
file is read in place: a hard link in a private scratch directory named like
the file (so its extension chooses the reader, as for `llmman scan`), never
buffered whole. The result is cached **by content digest** (and the kind of file
name, because a `.json` and a `.bin` of the same bytes are different readers), so
a re-pushed or de-duplicated file is not scanned again, and records the scanner
version (`scanner.rules_version`, `crate::scan::RULES_VERSION`).

| Where | What |
|---|---|
| OCI `PUT manifest` | each layer and the config is scanned under its `org.cncf.model.filepath` or `title` name (a layer with none is scanned as an opaque file) |
| Hugging Face commit | every file of the new revision, before the manifest is written |
| `GET /hub/v1/scans/{sha256}?repo=` | the stored results for a blob of that repository |
| OCI referrer | an artifact with `artifactType application/vnd.llmman.scan.v1+json` and the manifest as `subject`, written with the manifest |
| `GET /api/models/{repo}?securityStatus=true` | `securityRepoStatus: {scansDone, filesWithIssues:[{path, level, type, message}]}` (`level` is `unsafe` for high and critical, `caution` otherwise); `securityFileStatus` per file in tree listings with `expand=true` |

Policy: `--scan-block-on high|critical|medium|low|never` (default `high`)
refuses a manifest PUT (`403 DENIED` with the file, finding id and severity) or
a commit (`403` with `X-Error-Message` and a JSON `error`, which the Python
client prints) that references a blocked file. `--scan-mode inline` (default)
scans before answering; `--scan-mode async` answers `201` at once, holds the tag
back from every reader (`404`) while it scans, and publishes it only if it
passes: a blocked file is never served. `--no-scan` turns it off.
`llmman hub rescan` re-scans every stored result whose rules version differs
from the build's (`--all` also scans referenced files with no result); bump
`scan::RULES_VERSION` when a rule changes.

**Memory.** The scanner's reads are bounded by its own limits (docs/scan.md):
text, JSON and templates are read whole up to 32 MiB; every other format
streams in at most 8 MiB blocks. At most `--scan-concurrency` scans run at once
(default 2), so the readers' buffers are bounded by that many scans at once. Measured:
scanning a 260 MiB model raised the server's peak resident memory from 66 to 78 MiB
at the default concurrency ([the overhead table](#what-automatic-costs)).

What is **not** scanned: the contents of ModelPack tar layers, and container image
layers, which are filesystems and not models ([container images](#container-images)). Scanning is a set of static
heuristics, not proof of safety (docs/scan.md); `--scan-block-on never` still
records results and findings.

## Signing and verification

The hub signs with the layout `go-shim/sigstore.go` writes and `llmman verify`
and `cosign verify --key` read (docs/verification.md): for a manifest
`sha256:<hex>` in repository `<repo>`, a manifest at the tag
`sha256-<hex>.sig` with the empty `{}` config and one layer per signature, the
layer blob the simple-signing payload
`{"critical":{"identity":{"docker-reference":"<host>/<repo>"},"image":{"docker-manifest-digest":"sha256:<hex>"},"type":"cosign container image signature"},"optional":null}`
and the annotation `dev.cosignproject.cosign/signature` the base64 of an ASN.1
DER ECDSA P-256 signature of those bytes. The signature is also listed as a
referrer of the manifest it signs. A test runs the real `cosign verify` over
what the hub signed (`cosign_verifies_what_the_hub_signs`; it skips loudly when
`cosign` is not on `PATH`, `COSIGN=/path` points at one).

* `--sign-key PEM`: a plain PKCS#8 EC P-256 key (`openssl genpkey -algorithm EC
  -pkeyopt ec_paramgen_curve:P-256`). `--sign-auto`: if no key is given, one is
  generated in `hub/keys/signing.pem` with mode 0600. The public key is
  published at `GET /hub/v1/keys`.
* Every OCI manifest PUT and every Hugging Face commit (the synthesised revision
  manifest) is signed. The claimed identity is `--public-host` or the request's
  `Host`, so clients must verify with the name they pulled by.
* `--trust-key PEM` (repeatable, P-256 public keys; the hub's own key is
  trusted too): client-supplied cosign signatures are checked against them. A
  signature artifact pushed to a `sha256-<hex>.sig` tag is stored as it comes and
  checked when read (`GET .../signatures/{rev}`, `signatureStatus` of the model
  info). `--require-signature` refuses an OCI manifest PUT unless a signature by
  a key that is not the hub's own, valid for that manifest and claiming this
  repository, already exists (push the signature first; cosign signs after, so
  this mode is for pipelines that sign before they push). Hugging Face commits
  are signed by the hub and exempt.
* Limits: ECDSA P-256 keys only (the repository's `[verify]` trust rules and
  keyless identities are for the clients that pull; the hub's policy is its own
  key set, with the claim check and canonical repository comparison of
  `crate::verify`). Keyless signing is not offered.

## Container images

The hub is also an ordinary container registry: Docker and OCI manifests, manifest lists and
indexes, gzip, zstd and uncompressed layers, foreign layers, referrers (signatures, SBOMs,
attestations), cross-repository mounts, tag pagination, `_catalog` and deletes all work
with the unmodified clients below. Nothing about an image is rewritten: a manifest and a
layer are stored and served byte for byte.

**Verified clients** (versions as run, [conformance and tests](#conformance-and-tests)):
docker 29.10.1 and buildx 0.39.0 (push, pull, tag, rm, `imagetools create`, `buildx build
--push` with `--cache-to type=registry`, the Bearer token flow), skopeo 1.25.1 (both ways,
`--all`, `oci:` and `docker-daemon:`), crane 0.22.1, oras 1.4.0 (`attach`, `discover`, `cp`),
cosign 3.1.6 (sign, verify, `attest`, `verify-attestation` of an image, and verification of
the hub's own signature), `huggingface_hub` 2.7.0 and 0.36.2 with `hf_xet` 1.8.2, llama.cpp b12977 and ollama 0.40.22.
Also run against the hub, in a Fedora 44 guest: containerd (`ctr images pull --plain-http`, `ctr run`) pulled and ran
its images, and notation 1.3.2 (`sign --insecure-registry`, `ls`, `verify` with a trust policy over a test CA) signed and
verified an image by digest, the signature showing in the hub's referrers. Not run: podman (never used).

| | |
|---|---|
| Repositories | created by the first push (an OCI push to a missing repository creates it), like registry:3. Over the Hugging Face API a repository is created with `create_repo` |
| Scanning | an ordinary image (an image config and filesystem layers) is **not applicable**: its layers are never read, `x-llmman-hub-scan: not-applicable` is returned on the manifest `PUT`, `llmman_hub_scans_not_applicable_total` counts it, `--scan-mode async` never holds it back, and it takes no scan slot. A BuildKit attestation (an image config and `application/vnd.in-toto+json` layers with an `in-toto.io/predicate-type` annotation) is part of an image and not applicable either. A layer that carries an `org.cncf.model.filepath` or `title` annotation is a named model file and is scanned like one. `--scan-image-layers` scans the model-like files (`.gguf`, `.safetensors`, `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, `.ggml`, `.ckpt`, `.jinja`) inside gzip, zstd and plain tar layers, up to 64 files and 64 GiB a layer |
| Signing | the hub signs an image manifest like a model (`--sign-auto`); `cosign verify --key hub.pub --new-bundle-format=false` verifies it (cosign 3 reads a client's bundle first when one exists) |
| Hugging Face view | images are not models: a repository whose tags are all images, indexes or artifacts is left out of `GET /api/models` and answers `404 RepoNotFound` ("this repository holds container images") on `/api/models/{repo}`; in a repository that holds both, an image tag is not a revision or a branch |
| Statistics | `hub stats` reports image bytes, repositories, tags and manifests apart from model bytes (`images`, `models`, per-repository `kind`) |
| Hub protocol and ssh | `llmman hub push` and `pull` and `llmman push user@host:...` carry an image in the local store like a model (tested); `llmman hub copy` is the way to bring one in from a registry |
| Access | tokens, scopes, `--anonymous-pull`, `--require-signature` apply to images exactly as to models |
| Garbage collection | an image is reachable through its tags like anything else; `hub gc --prune-untagged` and the sweep grace period are unchanged (untagged images are never removed by default) |
| Limits | manifests up to 4 MiB (`413 SIZE_INVALID` above); a manifest naming a missing blob is `404 MANIFEST_BLOB_UNKNOWN`, except for foreign and non-distributable layers, which may be named without being stored |

### `llmman hub copy`

```console
$ llmman hub copy alpine:3.21 hub.example:5000/team/alpine           # every platform, layers stored uncompressed
$ llmman hub copy --preserve-digests ghcr.io/org/app:v1 hub.example:5000/team/app:v1
```

The source is any registry reference written as for `docker pull`. Source registry
credentials come from the Docker config file (including credential helpers), or from
`--source-user` together with `--source-password` / `LLMMAN_COPY_SOURCE_PASSWORD`
(`--source-user` requires a password via the flag or env var). When the destination hub
requires authentication, pass a bearer token with `LLMMAN_HUB_TOKEN` or `--token`.
Prefer the environment variables (`LLMMAN_COPY_SOURCE_PASSWORD` and `LLMMAN_HUB_TOKEN`)
over `--source-password` and `--token`: a secret passed as a CLI argument is visible in
`ps`. A value typed literally is in shell history either way, so read it in first
(`read -rs LLMMAN_HUB_TOKEN && export LLMMAN_HUB_TOKEN`) or take it from a secret store.
The environment of a running process can still be read by the same user and root.
Every platform of an index is copied. By default a layer is stored as an uncompressed
tar (the media type `application/vnd.oci.image.layer.v1.tar`) and the manifests are
rewritten as OCI, so the copy has new digests; the config blob is unchanged, because a
config names the digests of the uncompressed layers, which is what the hub now stores.
The destination takes the chunk exchange of the hub protocol when it offers it (only the
chunks the hub lacks are sent), plain OCI otherwise. `--preserve-digests` copies blobs and
manifests byte for byte instead. A layer the hub already holds is not downloaded again,
and a download that stopped continues with a `Range` request.

### Image de-duplication

Layers are compressed tars, and a registry stores a blob whole, so what an OCI registry can share is a
layer with the same digest; the hub does the same, and `registry:3` and Docker Hub (modelled as one copy of
each distinct layer digest) lose nothing against it. Two things go further: an uncompressed layer is chunked
like a model file (a re-tarred layer or one with a changed file shares most chunks, on the wire and, on a
reflink filesystem, on disk), and a layer already in another repository, or mounted, costs no second blob (tested).

`packaging/hub-image-dedup.sh` measures it on a corpus of real public images (read-only pulls with `skopeo`, linux/amd64:
`alpine` 3.20 and 3.21, `busybox` 1.36 and 1.37, `debian:stable-slim`, `python:3.13-slim`, `nginx` 1.26 and 1.27;
`python:3.12-slim` could not be pulled that run) and six seeded synthetic variants of one image (the same files re-tarred with
other mtimes, one file changed, the layers reordered, the files of a layer reordered, a rebuilt base). Each image is
loaded into `registry:3`, and `registry:3` is the source of every copy. ext4, no reflink, 8 pulled images and 6 synthetic:

| store | physical MB | bytes per repository, summed (MB) | sent by the copy |
|---|---|---|---|
| `registry:3`, layers as pushed | 311.7 | | |
| Docker Hub model (each distinct layer digest once) | 311.2 | | |
| hub, `skopeo` push (layers as pushed) | 311.4 | 361.2 | |
| hub, `hub copy --preserve-digests` | 311.4 | 361.2 | 361.1 MB |
| hub, `hub copy` (layers stored uncompressed) | 704.3 | 754.3 | 434.3 MB |

So on a filesystem without reflink, the uncompressed default **costs 2.3x the disk** of the compressed layers
(an uncompressed tar is that much bigger than its gzip) and is the only row that does not match registry:3. It sends
434 MB, not the 754 MB of the layers, because the chunk exchange skips what the hub already holds (the 14 images are 361 MB
compressed in the other rows). The disk gain exists only where blocks can be shared; this host has no reflink
filesystem, so it was not measured for images (for models it is measured on btrfs and XFS above). Use
`--preserve-digests` where the hub's filesystem cannot clone blocks, or where digests must stay as they are.

### Benchmarks: container images

`packaging/hub-bench.sh images --runs 5` (about 25 minutes). Layers are seeded random bytes in gzip streams (`registry:3` and the hub
store them whole), the image is pushed and pulled by the in-tree Rust client and by `skopeo`, and each row is the same client
against `registry:3` and the hub in turn, interleaved. Verdict words are those of the other tables: WIN or LOSS only when the
medians differ and the spread does not overlap. Verbatim:

```text
machine: AMD Ryzen 7 5700U with Radeon Graphics, 16 threads, 30 GiB RAM, Linux 7.3.4-300.fc45.x86_64
work dir filesystem: ext4 (statfs reports the ext2/ext3 magic); no reflink
commit: 4f3a40a34b107ee21ebf9e91791a9bf3e602006a (+ uncommitted changes)
llmman 0.1.0 (4f3a40a3)
runs per measurement: 5, corpus scale: 256 MiB, seed 1

### 5 layers, 200 MiB (211 MiB), loopback, 5 runs, targets and clients interleaved

| case                                                       | median s | p95 s | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|------------------------------------------------------------|----------|-------|-----------------|-------------------|--------------|---------------------|
| registry:3, rust client: cold push                         | 0.38     | 14.14 | 561             | 210.9             | 0.41         | 43                  |
| registry:3, rust client: warm push (same content, new tag) | 0.01     | 0.12  | 17634           | 0.0               | 0.00         | 43                  |
| registry:3, rust client: cold pull                         | 0.08     | 0.12  | 2565            | 210.9             | 0.03         | 43                  |
| registry:3, rust client: warm pull (client has the blobs)  | 0.00     | 0.00  | 210900          | 0.0               | 0.00         | 43                  |
| registry:3, skopeo: cold push                              | 0.77     | 8.22  | 275             | 210.9             | 0.38         | 43                  |
| registry:3, skopeo: warm push (same content, new tag)      | 0.06     | 0.06  | 3652            | 210.9             | 0.01         | 43                  |
| registry:3, skopeo: cold pull                              | 0.14     | 0.16  | 1509            | 210.9             | 0.02         | 43                  |
| registry:3, skopeo: warm pull (client has the blobs)       | 0.02     | 0.24  | 9141            | 0.0               | 0.00         | 43                  |
| hub, rust client: cold push                                | 0.24     | 8.72  | 876             | 210.9             | 0.61         | 44                  |
| hub, rust client: warm push (same content, new tag)        | 0.00     | 0.01  | 55705           | 0.0               | 0.00         | 44                  |
| hub, rust client: cold pull                                | 0.13     | 0.15  | 1634            | 210.9             | 0.31         | 44                  |
| hub, rust client: warm pull (client has the blobs)         | 0.00     | 0.00  | 325758          | 0.0               | 0.00         | 44                  |
| hub, skopeo: cold push                                     | 0.38     | 8.56  | 550             | 210.9             | 0.40         | 36                  |
| hub, skopeo: warm push (same content, new tag)             | 0.05     | 0.25  | 4428            | 210.9             | 0.00         | 36                  |
| hub, skopeo: cold pull                                     | 0.16     | 0.22  | 1356            | 210.9             | 0.21         | 42                  |
| hub, skopeo: warm pull (client has the blobs)              | 0.02     | 0.13  | 9433            | 0.0               | 0.00         | 42                  |

### Verdicts (median wall time, lower is better; same client on both servers)

| row                                                                          | verdict                             |
|------------------------------------------------------------------------------|-------------------------------------|
| hub vs registry:3, rust client, cold push, wall time                         | TIE (1.56x faster, spread overlaps) |
| hub vs registry:3, rust client, warm push (same content, new tag), wall time | WIN 3.16x                           |
| hub vs registry:3, rust client, cold pull, wall time                         | LOSS 1.57x                          |
| hub vs registry:3, rust client, warm pull (client has the blobs), wall time  | WIN 1.54x                           |
| hub vs registry:3, skopeo, cold push, wall time                              | TIE (2.00x faster, spread overlaps) |
| hub vs registry:3, skopeo, warm push (same content, new tag), wall time      | TIE (1.21x faster, spread overlaps) |
| hub vs registry:3, skopeo, cold pull, wall time                              | TIE (1.11x slower, spread overlaps) |
| hub vs registry:3, skopeo, warm pull (client has the blobs), wall time       | TIE                                 |

### 100 small layers (16-63 KiB) (4 MiB), loopback, 5 runs, targets and clients interleaved

| case                                                       | median s | p95 s | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|------------------------------------------------------------|----------|-------|-----------------|-------------------|--------------|---------------------|
| registry:3, rust client: cold push                         | 4.50     | 5.02  | 1               | 4.0               | 0.51         | 48                  |
| registry:3, rust client: warm push (same content, new tag) | 0.03     | 0.03  | 147             | 0.0               | 0.04         | 49                  |
| registry:3, rust client: cold pull                         | 0.03     | 0.03  | 149             | 4.0               | 0.06         | 50                  |
| registry:3, rust client: warm pull (client has the blobs)  | 0.00     | 0.00  | 2632            | 0.0               | 0.00         | 50                  |
| registry:3, skopeo: cold push                              | 8.99     | 12.25 | 0               | 4.0               | 0.78         | 48                  |
| registry:3, skopeo: warm push (same content, new tag)      | 0.50     | 1.60  | 8               | 4.0               | 0.09         | 49                  |
| registry:3, skopeo: cold pull                              | 1.47     | 3.70  | 3               | 4.0               | 0.08         | 49                  |
| registry:3, skopeo: warm pull (client has the blobs)       | 0.03     | 0.25  | 157             | 0.0               | 0.00         | 49                  |
| hub, rust client: cold push                                | 0.24     | 1.13  | 17              | 4.0               | 0.11         | 34                  |
| hub, rust client: warm push (same content, new tag)        | 0.01     | 0.01  | 431             | 0.0               | 0.01         | 34                  |
| hub, rust client: cold pull                                | 0.01     | 0.01  | 380             | 4.0               | 0.01         | 35                  |
| hub, rust client: warm pull (client has the blobs)         | 0.00     | 0.00  | 4013            | 0.0               | 0.00         | 35                  |
| hub, skopeo: cold push                                     | 1.41     | 4.82  | 3               | 4.0               | 0.16         | 33                  |
| hub, skopeo: warm push (same content, new tag)             | 0.46     | 1.54  | 9               | 4.0               | 0.02         | 33                  |
| hub, skopeo: cold pull                                     | 1.50     | 6.17  | 3               | 4.0               | 0.03         | 34                  |
| hub, skopeo: warm pull (client has the blobs)              | 0.02     | 0.03  | 160             | 0.0               | 0.00         | 34                  |

### Verdicts (median wall time, lower is better; same client on both servers)

| row                                                                          | verdict                             |
|------------------------------------------------------------------------------|-------------------------------------|
| hub vs registry:3, rust client, cold push, wall time                         | WIN 18.79x                          |
| hub vs registry:3, rust client, warm push (same content, new tag), wall time | WIN 2.93x                           |
| hub vs registry:3, rust client, cold pull, wall time                         | WIN 2.56x                           |
| hub vs registry:3, rust client, warm pull (client has the blobs), wall time  | WIN 1.52x                           |
| hub vs registry:3, skopeo, cold push, wall time                              | WIN 6.37x                           |
| hub vs registry:3, skopeo, warm push (same content, new tag), wall time      | TIE (1.10x faster, spread overlaps) |
| hub vs registry:3, skopeo, cold pull, wall time                              | TIE                                 |
| hub vs registry:3, skopeo, warm pull (client has the blobs), wall time       | TIE                                 |

### one 2048 MiB layer (2160 MiB), loopback, 3 runs, targets and clients interleaved

| case                                                       | median s | p95 s  | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|------------------------------------------------------------|----------|--------|-----------------|-------------------|--------------|---------------------|
| registry:3, rust client: cold push                         | 4.75     | 4.84   | 455             | 2160.0            | 3.07         | 41                  |
| registry:3, rust client: warm push (same content, new tag) | 0.01     | 0.02   | 181928          | 0.0               | 0.00         | 41                  |
| registry:3, rust client: cold pull                         | 1.22     | 1.44   | 1775            | 2160.0            | 0.18         | 42                  |
| registry:3, rust client: warm pull (client has the blobs)  | 0.00     | 0.00   | 2752641         | 0.0               | 0.00         | 43                  |
| registry:3, skopeo: cold push                              | 13.94    | 64.06  | 155             | 2160.0            | 3.51         | 42                  |
| registry:3, skopeo: warm push (same content, new tag)      | 0.04     | 0.04   | 54225           | 2160.0            | 0.01         | 42                  |
| registry:3, skopeo: cold pull                              | 3.24     | 3.32   | 666             | 2160.0            | 0.22         | 43                  |
| registry:3, skopeo: warm pull (client has the blobs)       | 0.02     | 0.02   | 89721           | 0.0               | 0.00         | 43                  |
| hub, rust client: cold push                                | 59.62    | 101.14 | 36              | 2160.0            | 4.29         | 39                  |
| hub, rust client: warm push (same content, new tag)        | 0.00     | 0.01   | 702163          | 0.0               | 0.00         | 39                  |
| hub, rust client: cold pull                                | 6.55     | 10.34  | 330             | 2160.0            | 2.54         | 39                  |
| hub, rust client: warm pull (client has the blobs)         | 0.01     | 0.13   | 284719          | 0.0               | 0.00         | 39                  |
| hub, skopeo: cold push                                     | 13.04    | 41.63  | 166             | 2160.0            | 4.43         | 39                  |
| hub, skopeo: warm push (same content, new tag)             | 0.03     | 0.82   | 71518           | 2160.0            | 0.00         | 39                  |
| hub, skopeo: cold pull                                     | 4.30     | 49.31  | 502             | 2160.0            | 2.30         | 40                  |
| hub, skopeo: warm pull (client has the blobs)              | 0.04     | 0.83   | 53876           | 0.0               | 0.00         | 40                  |

### Verdicts (median wall time, lower is better; same client on both servers)

| row                                                                          | verdict                             |
|------------------------------------------------------------------------------|-------------------------------------|
| hub vs registry:3, rust client, cold push, wall time                         | LOSS 12.55x                         |
| hub vs registry:3, rust client, warm push (same content, new tag), wall time | TIE (3.86x faster, spread overlaps) |
| hub vs registry:3, rust client, cold pull, wall time                         | LOSS 5.39x                          |
| hub vs registry:3, rust client, warm pull (client has the blobs), wall time  | LOSS 9.67x                          |
| hub vs registry:3, skopeo, cold push, wall time                              | TIE (1.07x faster, spread overlaps) |
| hub vs registry:3, skopeo, warm push (same content, new tag), wall time      | TIE (1.32x faster, spread overlaps) |
| hub vs registry:3, skopeo, cold pull, wall time                              | LOSS 1.33x                          |
| hub vs registry:3, skopeo, warm pull (client has the blobs), wall time       | LOSS 1.67x                          |

### Read operations on a 50-tag repository, 16 connections, loopback, median of 5 runs of 3 s

| operation            | registry:3 req/s | hub req/s | p50 ms (registry:3 / hub) | p99 ms (registry:3 / hub) | verdict (req/s) |
|----------------------|------------------|-----------|---------------------------|---------------------------|-----------------|
| tags/list (50 tags)  | 5215             | 11886     | 2.55 / 0.76               | 10.10 / 5.68              | WIN 2.28x       |
| manifest GET by tag  | 4639             | 26449     | 2.94 / 0.57               | 10.36 / 1.38              | WIN 5.70x       |
| manifest HEAD by tag | 4577             | 29030     | 2.83 / 0.52               | 13.24 / 1.20              | WIN 6.34x       |
| blob HEAD            | 5322             | 42317     | 2.48 / 0.34               | 9.77 / 1.01               | WIN 7.95x       |
| _catalog (100 repos) | 7087             | 56080     | 1.97 / 0.25               | 7.25 / 0.95               | WIN 7.91x       |

### Concurrent clients, 5-layer 16 MiB images, same Rust client code, targets interleaved

| case                              | median s | p95 s | MiB/s (aggregate) | wire MiB | server CPU s | server peak RSS MiB |
|-----------------------------------|----------|-------|-------------------|----------|--------------|---------------------|
| registry:3: 1 clients, cold push  | 0.11     | 0.14  | 146               | 16.0     | 0.08         | 43                  |
| registry:3: 1 clients, cold pull  | 0.01     | 0.02  | 1112              | 16.0     | 0.01         | 43                  |
| registry:3: 8 clients, cold push  | 0.30     | 0.38  | 426               | 128.0    | 0.83         | 52                  |
| registry:3: 8 clients, cold pull  | 0.07     | 0.09  | 1729              | 128.0    | 0.08         | 52                  |
| registry:3: 32 clients, cold push | 0.94     | 15.87 | 544               | 512.0    | 3.20         | 64                  |
| registry:3: 32 clients, cold pull | 0.33     | 0.44  | 1539              | 512.0    | 0.37         | 64                  |
| hub: 1 clients, cold push         | 0.06     | 0.13  | 247               | 16.0     | 0.06         | 36                  |
| hub: 1 clients, cold pull         | 0.02     | 0.02  | 1048              | 16.0     | 0.03         | 37                  |
| hub: 8 clients, cold push         | 0.22     | 0.36  | 578               | 128.0    | 0.81         | 75                  |
| hub: 8 clients, cold pull         | 0.10     | 0.24  | 1246              | 128.0    | 0.39         | 83                  |
| hub: 32 clients, cold push        | 0.66     | 1.12  | 772               | 512.0    | 3.26         | 152                 |
| hub: 32 clients, cold pull        | 0.42     | 1.25  | 1227              | 512.0    | 1.43         | 152                 |

### Resumed upload of a 64 MiB blob (half sent, then the client resumes)

| target     | final status | MiB the server kept | MiB re-sent | resume wall s |
|------------|--------------|---------------------|-------------|---------------|
| registry:3 | 201 Created  | 32.0                | 32.0        | 0.18          |
| hub        | 201 Created  | 32.0                | 32.0        | 0.17          |
```

What these rows say, and do not say:

* **The host was not quiet.** Another job on this shared host kept the disk at 87% I/O wait during the 2 GiB rows
  (`/proc/pressure/io` `some avg10` 43-72), where a `dd` of 256 MiB with `fdatasync` took 4 to 7 s instead of 0.3 s. The hub
  `fsync`s what it stores (an acknowledged push is on disk) and `registry:3` does not, so its 2 GiB push rows (59.6 s against 4.75 s, p95
  101 s) measure the disk's bad minutes, not the servers; an earlier run of the same scenario, on a less loaded disk, gave 7.67 s
  for the hub and 43.39 s for `registry:3` (both with a p95 over 90 s). Do not read either as a statement about the servers.
* **Wins:** warm pushes (the hub already holds the layers: 3x with the Rust client), the 50-tag repository reads (2.3x to 7.9x requests per
  second, with p99 under 6 ms), 100 small layers (five of eight rows won, three tied) and cold pushes
  with 8 and 32 clients (772 against 544 MiB/s aggregate at 32, p95 1.1 s against 15.9 s).
* **Losses, with their measured cause:** a cold pull of a large layer with the Rust client (1.57x at 211 MiB, 1.24x to 5.4x at 2 GiB
  depending on the disk): the hub's server CPU is 0.31 s against 0.03 s for the 211 MiB, because every block goes through `pread`
  and the response body in user space; `perf` is not installed here, so the split inside that was not profiled. The 32-client
  rows: a cold pull takes 0.42 s against 0.33 s and the peak RSS is 152 MiB against 64 MiB (it was 409 MiB against 57 MiB before
  the per-request buffers were bounded).


### How this compares

Docker Hub and the Hugging Face container registry (`cr.hf.co`) are hosted services: they cannot be
self-hosted and a loopback test cannot beat or lose to them, so every reproducible row above is against
`registry:3`, the Distribution reference registry, on the same host. The only rows that touch a hosted service
are read-only pulls of small public artifacts over the internet (`packaging/hub-wan-probe.py`), which include the
WAN, TLS and the CDN, and which say nothing about the hub:

| registry | request | bytes | median ms (n=10) | p95 ms |
|---|---|---|---|---|
| Docker Hub `library/alpine:3.21` (INTERNET) | manifest list GET | 9226 | 423 | 505 |
| Docker Hub | config blob GET | 612 | 383 | 474 |
| Docker Hub | layer GET (CDN redirect) | 3625402 | 833 | 917 |
| `cr.hf.co` `vllm/vllm:latest` (INTERNET) | index GET | 647 | 364 | 372 |
| `cr.hf.co` | config blob GET | 46307 | 497 | 836 |
| `cr.hf.co` | layer GET (smallest layer, redirect) | 3072 | 465 | 782 |
| hub on loopback (not comparable) | same three requests on `alpine:3.21` copied there | 9226 / 612 / 3625402 | 2 / 2 / 18 | 11 / 2 / 31 |

Round trip time dominates the hosted rows (the manifest answers in 0.4 s), so they say where a client on this
network spends its time, not how fast either service serves. No claim of a win or loss against Docker Hub or `cr.hf.co` is made.

What the Hugging Face documentation says of `cr.hf.co`, and what this hub does about it (nothing is claimed about
`cr.hf.co` beyond that page and the measurements above): it stores layers uncompressed on Xet so a push sends the
changed parts and a pull downloads over many connections; the hub accepts uncompressed layers (`application/vnd.oci.image.layer.v1.tar`
and Docker's uncompressed tar), chunks them like model files (the chunk exchange of the hub protocol sends only the chunks
the hub lacks; block cloning shares them on disk where the filesystem has it), and `llmman hub copy` stores them that way
by default, with `--preserve-digests` for the other behaviour, every platform of an index, resumable downloads, and an
optional `--parallel-ranges` for a large layer (no gain on loopback, see the table). It differs in four ways:
a repository is created by the first push, not beforehand (a missing one is `NAME_UNKNOWN` there); untagged images are kept
until `hub gc --prune-untagged` (opt in) and never removed by default; there is no GitHub OIDC trusted publisher, no CDN and no web
page per repository; and there is no flag on `llmman hub push` for a local Docker image store (the containerd store of `hf containers`
has no counterpart here): `skopeo copy docker-daemon:` or `docker push` to the hub, or `hub copy` from a registry, bring an image in.

### Verified clients: llama.cpp and ollama

Real binaries against a hub holding two tiny GGUF files (`stories260K` F32 and `stories15M` Q4_0, uploaded with
`huggingface_hub` 2.7.0 and `hf_xet`, no environment setting). Both fetch the model through the hub, load it and
generate tokens.

| Client | Command | Result |
|---|---|---|
| llama.cpp b12977 (CPU build) | `MODEL_ENDPOINT=http://127.0.0.1:5000 llama-completion -hf ggml-org/stories15m-q4:Q4_0 -p 'Once upon a time' -n 12 -no-cnv` | downloads, loads, " Once upon a time, there was a little girl named Lily who loved going" |
| | `... llama-completion -hf ggml-org/stories260k` (no quant: the only GGUF) and `llama-cli -hf ggml-org/stories260k:F32 --single-turn` | generate |
| | `... llama-server -hf ggml-org/stories260k` then `POST /completion` | `", there was a little boy named Tim. He"` |
| llama.cpp `--docker-repo` | not testable: the registry host (`registry-1.docker.io`) is fixed in the client | |
| ollama 0.40.22 (`ollama serve` as a normal user, private `HOME` and `OLLAMA_MODELS`) | `ollama pull 127.0.0.1:5000/ggml-org/stories260k:F32 --insecure`, then `ollama run ... "Once upon a time"` | success, 1.2 MB, generates |
| | `HTTP_PROXY=http://127.0.0.1:P ollama serve`, then `ollama pull hf.co/ggml-org/stories15m-q4:Q4_0 --insecure` through `packaging/hub-fake-proxy.py` (a forward proxy that sends every host to the hub; no `/etc/hosts` or system change) | success, `ollama run` generates |

`llama.cpp -hf` reads `MODEL_ENDPOINT` (or `HF_ENDPOINT`; no trailing slash needed) and uses the Hugging Face API
(`/api/models/{repo}/refs`, `tree`, `resolve`); the `/v2/{owner}/{repo}/manifests/{quant}` form is `ollama`'s. ollama
takes a layer from wherever its first blob request is redirected to and refuses a registry that answers it with
the bytes ("no Location header"), insisting on a different origin. So, for an `ollama` user agent only, a blob `GET`
is redirected to the same hub under a second spelling of its host: the IPv4-mapped IPv6 form (`[::ffff:127.0.0.1]:5000`)
for an IPv4 address, the root-dotted name (`hub.example.com.:5000`) for a DNS name. An IPv6 literal or `localhost` has no
second spelling: use a DNS name. Without `--insecure` ollama also wants the redirect target to resolve to a public address.

## Operations

```console
llmman hub serve  [--data-dir DIR] [--listen ADDR] [--tls-cert PEM --tls-key PEM] [--auth-file TOML | --open | --anonymous-pull]
llmman hub gc     [--grace-secs 3600] [--prune-untagged] [--dry-run]
llmman hub fsck   [--deep] [--fix-sidecar] [--quarantine-corrupt] [--json]
llmman hub reindex
llmman hub stats  [--json]
llmman hub rescan [--all]
llmman hub push REF / pull REF [--token TOKEN]
llmman hub copy SRC DST [--token TOKEN] [--source-user USER --source-password PASS]
```

* **Data directory.** `--data-dir`, `LLMMAN_HUB_DATA`, else llmman's own store
  (`LLMMAN_MODELS`, else `<llmman data root>/store`). `gc`, `fsck`, `reindex`,
  `stats`, `rescan` and `serve` all default to it. One hub process serves a
  directory; `gc`, `fsck`, `reindex` and `stats` may run beside it and beside
  llmman itself (they take the same lock llmman does for tag writes). A running
  hub's in-memory repository index is rebuilt by restarting.
* **`hub gc`** is the mark-and-sweep of `src/storage/gc.rs`: the live set is
  recomputed from the surviving tags (image manifests and image indexes), the
  untagged manifests the repositories hold, the history chain of Hugging Face
  commits, and their blobs; what is not live and is older than the grace period
  (an hour by default: an upload in flight has written blobs before its manifest)
  is deleted. It fails closed (any reference it cannot read, nothing is
  deleted). Stale upload sessions and pending chunks are removed too.
  `--dry-run` lists; `--prune-untagged` also forgets untagged manifests nothing
  refers to. A successful delete through the hub's API (repository, manifest,
  tag or blob link) requests the same grace-gated sweep in the background, so
  unreferenced blobs are reclaimed without a manual `hub gc`, shared blobs stay,
  and rapid deletes coalesce into one runner; `LLMMAN_NOPRUNE` turns that
  automatic sweep off. The running hub retries after 30 seconds if a transfer
  or pending scan prevented collection. It also sweeps again one hour after
  the last delete so recently uploaded blobs can age out. Each pass checks
  current references. Timers are in memory and stop when the hub exits.
* **`hub fsck`** re-hashes every blob, checks every manifest's config, layers and
  children (existence and size), checks every recipe against its blob (size,
  checksum, and with `--deep` every chunk id), and exits non-zero on a problem.
  It never deletes: `--fix-sidecar` removes recipes that disagree with the blobs,
  `--quarantine-corrupt` moves corrupt blobs to `hub/corrupt/`.
* **`hub reindex`** rebuilds the sidecar index from blobs and manifests (see
  above).
* **Backup.** Copy the data directory while the hub is quiet, or take a filesystem
  snapshot: that keeps everything above. Copying only `blobs/` and `manifests-v2/` loses
  the sidecar-only state listed under "The sidecar is rebuilt". Copy blobs before manifests
  so a restored manifest never names a missing blob; `hub fsck` on the copy checks that.
* **Upgrade.** Replace the binary; the store is unchanged. A newer sidecar format
  is refused, an older one rebuilt (see versioning above).
* **Auth file** (`--auth-file`):

  ```toml
  anonymous_pull = false
  [[tokens]]
  name   = "ci"
  token  = "hf_..."              # or "sha256:<hex of the secret>"
  admin  = false
  grants = [ { repo = "team/*", access = "write" }, { repo = "**", access = "read" } ]
  ```

  Patterns are the `[verify]` globs (`*` within a segment, `**` across them). The
  same token works as `Authorization: Bearer` on both protocols (Hugging Face
  clients send `hf_...`) and as the password of the Docker token flow. Without a
  file the registry is read-only; `--open` makes it open and says so in its log.
* **Client authentication.** `hub push`, `hub pull` and `hub copy` (for the
  destination hub) accept a bearer token via `LLMMAN_HUB_TOKEN` or `--token`.
  `hub push` and `hub pull` refuse a token when the transfer takes the plain OCI
  path: to a registry without the hub protocol, with `--no-hub-protocol`, or for
  an image index. Leave it unset there; the configured registry credentials apply.
  To pull an image index from a hub that refuses anonymous pulls, also pass
  `--no-hub-protocol`: without it, the manifest request is sent without
  credentials and the hub rejects it.
  Outside `podman` builds this stores only the index, not the images it names.
  To get one image, pull its manifest by digest (`HOST/REPO@sha256:...`), which
  accepts the hub token.
  `hub copy` also accepts source registry credentials via `--source-user` with
  `LLMMAN_COPY_SOURCE_PASSWORD` or `--source-password` (falling back to the
  Docker config file when omitted). Prefer `LLMMAN_HUB_TOKEN` and
  `LLMMAN_COPY_SOURCE_PASSWORD` over the CLI flags: a secret passed on the
  command line is visible in `ps`. See [`llmman hub copy`](#llmman-hub-copy) for
  keeping it out of shell history.
* **Metrics and logs.** `GET /metrics` is Prometheus text (requests by protocol,
  route and status, request seconds, bytes ingested and served, whole-blob and
  chunk dedup, bytes cloned and lost to alignment, scans); `GET /healthz`. Logs are
  one JSON object per line on stderr (`start`, `open_registry`, `scan_blocked`,
  `sign_failed`, 5xx requests; `--access-log` adds every request).
* **TLS and HTTP/2.** `--tls-cert`/`--tls-key` terminate TLS with rustls
  (ring), ALPN offers `h2` and `http/1.1`. Without TLS the listener speaks
  HTTP/1.1 with keep-alive and HTTP/2 with prior knowledge. Shutdown is graceful
  (SIGINT or SIGTERM: stop accepting, drain for up to 30 s with TLS).
* **Limits.** Manifests 4 MiB (`413 SIZE_INVALID`), Hugging Face commit lines 64
  MiB, hub chunks 8 MiB, recipes 64 MiB, `--max-blob-gib` per blob, a body that
  sends nothing for `--body-idle-secs` (60) is dropped, non-bulk requests have a
  120 s budget, upload sessions are kept 24 h.

### Serving your own store

`llmman hub serve` with no arguments serves the store `llmman pull` fills.
Nothing in it is converted or copied; the hub adds a sidecar directory
`<store>/hub/` that `llmman list`, `show`, `rm`, `scan`, `verify` and the store's
own GC ignore.

* **Who may write.** With no `--auth-file` the server is read-only: anonymous
  clients can pull, never push, delete or create a repository. `--auth-file`
  turns on token grants (as below). `--open` lets anyone who can reach the
  address write, on either protocol; it is the only way to get the old open
  registry. A `--listen` address that is not loopback with neither
  `--auth-file`, `--anonymous-pull` nor `--open` is refused at start, naming the
  three. The default listen address stays `127.0.0.1:5000`.
* **The start-up line.** `llmman hub: serving <dir> (12 models in 9
  repositories) on http://127.0.0.1:5000, read-only: anonymous pull, push needs
  --auth-file or --open` goes to stderr once the port is bound. A count of
  store references the hub cannot name (see below) is added when there are any.
* **Names.** A model is a repository and a tag. `llmman pull hf.co/Acme/Tiny-GGUF`
  is the repository `hf.co/Acme/Tiny-GGUF`; the hub answers to it in lowercase
  (`/v2/hf.co/acme/tiny-gguf/...`, as the OCI grammar requires), pushes to it
  keep llmman's spelling in the store, and Hugging Face clients reach it as
  `acme/tiny-gguf` when no repository of that name exists. A reference whose name
  the hub cannot express (an empty segment, characters outside the grammar) is
  kept, not served, and counted in the start-up line.
* **Start-up cost.** Opening a store reads the tag files and manifests (a few KB
  each) and the hub's recipe files; it reads no blob. A blob is chunked the first
  time the chunk protocol or a ranged read asks for its recipe, never at start.
  `hub reindex` and `hub fsck` read every blob; run them deliberately. Measured
  (debug build, warm page cache, `llmman build`-written store): 1006 models in
  as many repositories, 7 GiB in 4024 blobs, six of them 1 GiB sparse files, took
  0.2 s from launch to the start-up line, with no recipe written.
* **What GC may delete.** The hub's `gc` takes the live set from every tag in the
  store, whatever its name or whether the hub can address it, plus the untagged
  manifests the hub holds; it deletes only 64-hex blob files older than the grace
  period, never the `*.tmp` and `tmp-*` files of a transfer in flight and
  never a file with another name, holds the store's tag lock while it marks and
  sweeps, and removes nothing while a `.llmman-pull-*` or `.llmman-push-*`
  scratch directory was touched in the last hour. llmman's own GC and `rm` in
  turn keep what the hub holds untagged (`hub/repos/*/manifests/`). `hub gc
  --prune-untagged` forgets only those hub-held manifests, never a tag. A blob
  deleted by `llmman rm` under a running hub is answered as a missing chunk
  and uploaded again, not as corruption. Deletes through the hub trigger the
  same grace-gated sweep, in the background, so recently uploaded blobs are
  still protected.
* **What shows up in `llmman list`.** Everything the hub publishes is a tag in the
  store, so `llmman list` shows it, including one `sha256-<hex>.sig` tag per
  signed manifest when signing is on. `llmman rm` of a model leaves its signature
  tag (a few hundred bytes) behind.

## Security model and threats

* **Every name a client chooses is validated before it touches a path.**
  Repository names follow the distribution grammar (lowercase alphanumerics with
  single `.`, `_`, `__` or `-` separators, no empty, `.` or `..` segment), tags
  and upload ids are checked, file paths of Hugging Face repositories go through
  `sources::is_safe_relative_path` (no absolute path, `..`, backslash, drive
  letter), digests are `sha256:<64 hex>`, and a repository name becomes a
  directory only through `names::repo_dir`, which encodes `/`. Tests:
  `names_and_paths_from_clients_never_escape_their_root` and the unit tests of
  `hub::names`.
* **Digests are never trusted.** The hub hashes the bytes it receives. A blob,
  an assembled recipe and a block-cloned file are all verified against the digest
  before they are renamed into `blobs/`.
* **Access.** Per-repository read and write grants; anonymous clients can only
  pull, and only with `anonymous_pull` or on the read-only default (no
  `--auth-file`, loopback `--listen`); the issued Docker token carries just the
  intersection of what was asked and what the credentials allow and expires in 5
  minutes; the LFS part and completion URLs, which carry no credential, are MACed
  (HMAC-SHA256 with a per-installation key in `hub/keys/`) and expire in 6 hours.
* **Cross-repository de-duplication leaks existence.** An authenticated writer
  can learn that the hub holds a chunk or a blob. `POST /v2/.../blobs/uploads/?mount=`
  needs read access to the source repository, and a plain blob `HEAD` needs the
  blob to be in the repository; but the chunk query answers for the whole store.
  Do not host mutually distrusting tenants on one hub if that matters.
* **A registry is an upload target.** A file's scan is a heuristic. A model that
  passes is not thereby safe, and a signature says who published, not that the
  content is benign.
* **Async scans.** With `--scan-mode async` at most 64 manifests wait for their scan
  (the next push is answered `429`); a restart records the waiting ones as interrupted, and
  deleting or replacing a tag cancels the older update.
* **Resource limits.** Bounded memory per transfer (a handful of 1 MiB blocks),
  bounded scan concurrency, request and body limits above. Disk exhaustion is
  not limited by the hub: size the volume, and put `--max-blob-gib` on it.

## Performance engineering

* Streaming end to end. A request body is moved to a blocking writer thread in
  blocks of about 1 MiB (not tuned) through a channel of four, where it is hashed
  (SHA-256) and written once; nothing buffers a blob. Chunk hashing runs on `--hash-threads` workers over
  8 MiB read buffers, at most `threads + 2` alive (default 4 threads).
* Serving reads whole stored files, so a blob read is `pread` in 256 KiB blocks in
  a blocking task, three blocks ahead of the client; `Range` maps to the offsets
  directly. `sendfile` and `mmap` are not used: hyper offers no `sendfile` path and TLS
  would make it moot; the cost, a slower whole-file pull than registry:3, is measured
  below.
* Keep-alive on both protocols, HTTP/2 where the stack negotiates it.
* A pull of a whole stored object touches no per-chunk state: the chunk index is
  only consulted by the hub protocol.
* **fsync policy.** The durability order above, per blob and per tag; nothing is batched
  across blobs, so an acknowledged `201` means the blob is on disk. Chunks received by
  the hub protocol are not `fsync`ed until a recipe consumes them (a lost one is sent again).
* **Chunking mode.** Chunking and cloning happen before a blob is published
  (`--index-async` publishes first and chunks right after, trading the dedup
  of that one upload for its latency; `--chunking off` is whole-blob only).

## Benchmarks

`packaging/hub-bench.sh` builds in release mode and runs `llmman-hub-bench`
(`chunker`, `dedup`, `pushpull`, `overhead`, `tuning`, `images`, or `all`). Everything is
generated from a seeded PRNG under `--work-dir` and deleted afterwards; nothing is
committed. `registry:3` runs under docker (never podman), as the same user so its
data can be measured and deleted. Each table reports the median and p95 over the
stated number of runs, with the machine and the exact commit.

How to read them:

* The baselines are labeled. **registry:3** is measured. The **Hugging Face LFS**
  row is a model (physical bytes are the distinct SHA-256 files), the **Xet** row is a
  model built from the documented chunker parameters (64 KiB average, 8 KiB minimum,
  128 KiB maximum): neither is a measurement of the hosted service. The hosted
  service is not self-hostable and a loopback test cannot be compared with it; the one
  row against huggingface.co is a small download, labeled internet-bound.
* Transfers run on loopback, so they measure the servers and clients, not a network.
  Push and pull use the same client code for registry:3 and the hub's plain OCI path.
* **registry:3 does not `fsync` what it stores; the hub does by default** (an
  acknowledged push is on disk). Rows marked `--no-fsync` remove that difference, and
  the others include it.
* **This host's disk is shared and its write speed changes by more than 10x from
  minute to minute** (the disk probes in the output show 900 MiB/s and 20 MiB/s within
  the same run). A table that writes to disk therefore has a median from the fast
  stretches and a p95 from the slow ones. Runs are the outer loop and the targets
  rotate inside it, so a slow stretch lands on every target alike. Read the p95
  columns with that in mind.
* Chunk-size and CDC rows are computed from the bytes; the "MODELED reflink" rows
  copy the bytes and count what a 4 KiB reflink filesystem would have shared. The
  "this filesystem" rows use the real cloner of the work directory, so on this ext4
  host (no reflink) they copy and equal the whole-blob row; on a reflink filesystem they
  are measured (see [verification](#which-filesystems-give-physical-sub-file-sharing)
  and [the btrfs and XFS rows](#btrfs-and-xfs-guests)).

Output of `packaging/hub-bench.sh all --scale-mib 256 --runs 5`, verbatim:

```text
machine: AMD Ryzen 7 5700U with Radeon Graphics, 16 threads, 30 GiB RAM, Linux 7.3.4-300.fc45.x86_64
work dir filesystem: ext4 (statfs reports the ext2/ext3 magic); no reflink
commit: 8693f1d9232f038adeccb2284012f50d42034bcc (+ uncommitted changes)
llmman 0.1.0 (8693f1d9-dirty)
runs per measurement: 5, corpus scale: 256 MiB, seed 1
```

### Chunk size

**Chunk size: speed, index size and how much survives an edit**

```text
| average  | gear CDC MiB/s (1 thread) | chunks in 32 MiB | recipe KiB | reused after a 16 byte insertion (plain) | reused, fine-tune (plain) | reused, fine-tune (format-aware) | reused, renamed GGUF (format-aware) |
|----------|---------------------------|------------------|------------|------------------------------------------|---------------------------|----------------------------------|-------------------------------------|
| 16 KiB   | 2125                      | 1812             | 63.7       | 99.9%                                    | 88.1%                     | 89.9%                            | 99.9%                               |
| 32 KiB   | 2156                      | 897              | 31.5       | 99.9%                                    | 86.2%                     | 89.8%                            | 99.8%                               |
| 64 KiB   | 2142                      | 447              | 15.7       | 99.8%                                    | 83.3%                     | 89.8%                            | 99.7%                               |
| 128 KiB  | 2164                      | 230              | 8.1        | 99.5%                                    | 80.9%                     | 89.8%                            | 99.2%                               |
| 256 KiB  | 2178                      | 111              | 3.9        | 99.2%                                    | 73.4%                     | 89.8%                            | 99.0%                               |
| 1024 KiB | 2161                      | 27               | 0.9        | 96.0%                                    | 33.0%                     | 66.8%                            | 95.0%                               |
```

### De-duplication: physical and wire bytes

**De-duplication: physical bytes stored (MiB)**

```text
| system                                                                          | pushed | physical | shared extents | CDC-matched | cloned | lost to block alignment | ratio |
|---------------------------------------------------------------------------------|--------|----------|----------------|-------------|--------|-------------------------|-------|
| hub, whole-blob only                                                            | 976.9  | 716.4    | 0.0            | 0.0         | 0.0    | 0.0                     | 1.36  |
| hub, plain CDC + block cloning, this filesystem                                 | 976.9  | 716.4    | 0.0            | 0.0         | 0.0    | 0.0                     | 1.36  |
| hub, format-aware CDC + block cloning, this filesystem                          | 976.9  | 716.4    | 0.0            | 0.0         | 0.0    | 0.0                     | 1.36  |
| hub, plain CDC + block cloning, MODELED 4 KiB reflink                           | 976.9  | 598.8    | 0.0            | 509.0       | 117.6  | 391.5                   | 1.63  |
| hub, format-aware CDC + block cloning, MODELED 4 KiB reflink                    | 976.9  | 597.5    | 0.0            | 511.2       | 118.9  | 392.3                   | 1.64  |
| registry:3 (layer-level dedup), docker, measured on disk                        | 976.9  | 716.4    | n/a            | n/a         | n/a    | n/a                     | 1.36  |
| Hugging Face LFS model: physical = distinct sha256 files (MODEL)                | 976.9  | 716.3    | n/a            | n/a         | n/a    | n/a                     | 1.36  |
| Hugging Face Xet model: distinct 64 KiB-average chunks (MODEL, not the service) | 976.9  | 207.5    | n/a            | n/a         | n/a    | n/a                     | 4.71  |
```

**Verdicts (physical bytes, lower is better)**

```text
| row                                                   | verdict    |
|-------------------------------------------------------|------------|
| hub (this filesystem) vs registry:3, physical bytes   | TIE        |
| hub (this filesystem) vs HF LFS model, physical bytes | TIE        |
| hub (this filesystem) vs HF Xet model, physical bytes | LOSS 3.45x |
| hub format-aware vs whole-blob only, this filesystem  | TIE        |
```

**Bytes on the wire to push all six models (payload bytes sent, MiB)**

```text
| client                                                   | sent  | vs plain OCI |
|----------------------------------------------------------|-------|--------------|
| plain OCI client, layer-level (HEAD skips known digests) | 716.3 | -            |
| hub protocol client (only missing chunks)                | 205.6 | WIN 3.48x    |
```

### Push and pull

**one huge file (256 MiB), loopback, 5 runs, targets interleaved**

```text
| case                                                                    | median s | p95 s | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|-------------------------------------------------------------------------|----------|-------|-----------------|-------------------|--------------|---------------------|
| registry:3: cold push                                                   | 0.65     | 6.17  | 395             | 256.0             | 0.43         | 41                  |
| registry:3: warm push (same content, new tag)                           | 0.01     | 0.02  | 22911           | 0.0               | 0.00         | 42                  |
| registry:3: cold pull                                                   | 0.15     | 0.15  | 1749            | 256.0             | 0.03         | 42                  |
| registry:3: warm pull (client has the blobs)                            | 0.00     | 0.00  | 295287          | 0.0               | 0.00         | 42                  |
| hub, plain OCI client: cold push                                        | 0.65     | 6.60  | 394             | 256.0             | 0.81         | 59                  |
| hub, plain OCI client: warm push (same content, new tag)                | 0.00     | 0.00  | 79131           | 0.0               | 0.00         | 59                  |
| hub, plain OCI client: cold pull                                        | 0.18     | 0.18  | 1433            | 256.0             | 0.18         | 59                  |
| hub, plain OCI client: warm pull (client has the blobs)                 | 0.00     | 0.00  | 403510          | 0.0               | 0.00         | 59                  |
| hub, plain OCI client, --no-fsync: cold push                            | 0.49     | 0.54  | 526             | 256.0             | 0.76         | 55                  |
| hub, plain OCI client, --no-fsync: warm push (same content, new tag)    | 0.00     | 0.00  | 93559           | 0.0               | 0.00         | 55                  |
| hub, plain OCI client, --no-fsync: cold pull                            | 0.20     | 0.21  | 1310            | 256.0             | 0.21         | 55                  |
| hub, plain OCI client, --no-fsync: warm pull (client has the blobs)     | 0.00     | 0.00  | 489239          | 0.0               | 0.00         | 55                  |
| hub, hub-protocol client: cold push                                     | 1.15     | 7.25  | 223             | 256.2             | 1.83         | 128                 |
| hub, hub-protocol client: warm push (same content, new tag)             | 0.02     | 0.02  | 11926           | 0.0               | 0.00         | 128                 |
| hub, hub-protocol client: cold pull                                     | 0.64     | 7.03  | 402             | 256.1             | 0.58         | 128                 |
| hub, hub-protocol client: warm pull (client has the blobs)              | 0.19     | 0.21  | 1327            | 0.0               | 0.00         | 128                 |
| hub, hub-protocol client, --no-fsync: cold push                         | 0.92     | 0.96  | 278             | 256.2             | 1.75         | 118                 |
| hub, hub-protocol client, --no-fsync: warm push (same content, new tag) | 0.01     | 0.02  | 18033           | 0.0               | 0.00         | 118                 |
| hub, hub-protocol client, --no-fsync: cold pull                         | 0.65     | 6.90  | 391             | 256.1             | 0.60         | 118                 |
| hub, hub-protocol client, --no-fsync: warm pull (client has the blobs)  | 0.20     | 0.21  | 1303            | 0.0               | 0.00         | 118                 |
```

**400 small files (4 MiB), loopback, 5 runs, targets interleaved**

```text
| case                                                                    | median s | p95 s | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|-------------------------------------------------------------------------|----------|-------|-----------------|-------------------|--------------|---------------------|
| registry:3: cold push                                                   | 3.80     | 3.88  | 1               | 4.6               | 1.97         | 51                  |
| registry:3: warm push (same content, new tag)                           | 0.08     | 0.09  | 53              | 0.1               | 0.19         | 53                  |
| registry:3: cold pull                                                   | 0.10     | 0.10  | 44              | 4.6               | 0.23         | 54                  |
| registry:3: warm pull (client has the blobs)                            | 0.01     | 0.01  | 753             | 0.1               | 0.01         | 54                  |
| hub, plain OCI client: cold push                                        | 0.86     | 0.86  | 5               | 4.6               | 0.40         | 35                  |
| hub, plain OCI client: warm push (same content, new tag)                | 0.02     | 0.03  | 188             | 0.1               | 0.03         | 36                  |
| hub, plain OCI client: cold pull                                        | 0.04     | 0.04  | 114             | 4.6               | 0.04         | 38                  |
| hub, plain OCI client: warm pull (client has the blobs)                 | 0.00     | 0.00  | 998             | 0.1               | 0.00         | 38                  |
| hub, plain OCI client, --no-fsync: cold push                            | 0.14     | 0.16  | 32              | 4.6               | 0.26         | 35                  |
| hub, plain OCI client, --no-fsync: warm push (same content, new tag)    | 0.02     | 0.03  | 191             | 0.1               | 0.03         | 36                  |
| hub, plain OCI client, --no-fsync: cold pull                            | 0.04     | 0.04  | 118             | 4.6               | 0.04         | 37                  |
| hub, plain OCI client, --no-fsync: warm pull (client has the blobs)     | 0.00     | 0.00  | 1233            | 0.1               | 0.00         | 37                  |
| hub, hub-protocol client: cold push                                     | 3.32     | 3.42  | 1               | 4.7               | 0.57         | 34                  |
| hub, hub-protocol client: warm push (same content, new tag)             | 0.07     | 0.08  | 65              | 0.1               | 0.03         | 35                  |
| hub, hub-protocol client: cold pull                                     | 0.88     | 0.93  | 5               | 4.7               | 0.12         | 35                  |
| hub, hub-protocol client: warm pull (client has the blobs)              | 0.10     | 0.11  | 44              | 0.1               | 0.00         | 35                  |
| hub, hub-protocol client, --no-fsync: cold push                         | 1.46     | 3.40  | 3               | 4.7               | 0.44         | 35                  |
| hub, hub-protocol client, --no-fsync: warm push (same content, new tag) | 0.05     | 0.06  | 82              | 0.1               | 0.02         | 35                  |
| hub, hub-protocol client, --no-fsync: cold pull                         | 0.88     | 0.91  | 5               | 4.7               | 0.11         | 35                  |
| hub, hub-protocol client, --no-fsync: warm pull (client has the blobs)  | 0.10     | 0.12  | 44              | 0.1               | 0.00         | 35                  |
```

**mixed repo (129 MiB), loopback, 5 runs, targets interleaved**

```text
| case                                                                    | median s | p95 s | MiB/s (payload) | wire MiB (median) | server CPU s | server peak RSS MiB |
|-------------------------------------------------------------------------|----------|-------|-----------------|-------------------|--------------|---------------------|
| registry:3: cold push                                                   | 0.77     | 0.82  | 167             | 129.2             | 0.49         | 47                  |
| registry:3: warm push (same content, new tag)                           | 0.02     | 0.03  | 5612            | 0.0               | 0.05         | 49                  |
| registry:3: cold pull                                                   | 0.08     | 0.09  | 1583            | 129.2             | 0.05         | 50                  |
| registry:3: warm pull (client has the blobs)                            | 0.00     | 0.00  | 81320           | 0.0               | 0.00         | 50                  |
| hub, plain OCI client: cold push                                        | 0.33     | 0.35  | 396             | 129.2             | 0.53         | 63                  |
| hub, plain OCI client: warm push (same content, new tag)                | 0.01     | 0.01  | 19912           | 0.0               | 0.01         | 63                  |
| hub, plain OCI client: cold pull                                        | 0.09     | 0.10  | 1400            | 129.2             | 0.10         | 63                  |
| hub, plain OCI client: warm pull (client has the blobs)                 | 0.00     | 0.00  | 115967          | 0.0               | 0.00         | 63                  |
| hub, plain OCI client, --no-fsync: cold push                            | 0.26     | 0.27  | 491             | 129.2             | 0.48         | 61                  |
| hub, plain OCI client, --no-fsync: warm push (same content, new tag)    | 0.01     | 0.01  | 18007           | 0.0               | 0.01         | 61                  |
| hub, plain OCI client, --no-fsync: cold pull                            | 0.09     | 0.10  | 1372            | 129.2             | 0.10         | 61                  |
| hub, plain OCI client, --no-fsync: warm pull (client has the blobs)     | 0.00     | 0.00  | 119063          | 0.0               | 0.00         | 61                  |
| hub, hub-protocol client: cold push                                     | 1.10     | 1.11  | 118             | 129.3             | 0.98         | 101                 |
| hub, hub-protocol client: warm push (same content, new tag)             | 0.03     | 0.03  | 4487            | 0.0               | 0.00         | 101                 |
| hub, hub-protocol client: cold pull                                     | 0.45     | 0.46  | 286             | 129.2             | 0.38         | 101                 |
| hub, hub-protocol client: warm pull (client has the blobs)              | 0.12     | 0.12  | 1109            | 0.0               | 0.00         | 101                 |
| hub, hub-protocol client, --no-fsync: cold push                         | 0.70     | 0.75  | 184             | 129.3             | 0.98         | 113                 |
| hub, hub-protocol client, --no-fsync: warm push (same content, new tag) | 0.02     | 0.03  | 5718            | 0.0               | 0.01         | 113                 |
| hub, hub-protocol client, --no-fsync: cold pull                         | 0.46     | 0.50  | 281             | 129.2             | 0.37         | 113                 |
| hub, hub-protocol client, --no-fsync: warm pull (client has the blobs)  | 0.12     | 0.14  | 1109            | 0.0               | 0.00         | 113                 |
```

Verdicts per workload (median wall time, lower is better), in the order above:

```text
| row                                                                                           | verdict    |
|-----------------------------------------------------------------------------------------------|------------|
| hub, plain OCI client vs registry:3, cold push, wall time                                     | TIE        |
| hub, plain OCI client, --no-fsync vs registry:3, cold push, wall time                         | WIN 1.33x  |
| hub, plain OCI client vs registry:3, warm push (same content, new tag), wall time             | WIN 3.45x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm push (same content, new tag), wall time | WIN 4.08x  |
| hub, plain OCI client vs registry:3, cold pull, wall time                                     | LOSS 1.22x |
| hub, plain OCI client, --no-fsync vs registry:3, cold pull, wall time                         | LOSS 1.34x |
| hub, plain OCI client vs registry:3, warm pull (client has the blobs), wall time              | WIN 1.37x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm pull (client has the blobs), wall time  | WIN 1.66x  |
```

```text
| row                                                                                           | verdict    |
|-----------------------------------------------------------------------------------------------|------------|
| hub, plain OCI client vs registry:3, cold push, wall time                                     | WIN 4.42x  |
| hub, plain OCI client, --no-fsync vs registry:3, cold push, wall time                         | WIN 26.85x |
| hub, plain OCI client vs registry:3, warm push (same content, new tag), wall time             | WIN 3.55x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm push (same content, new tag), wall time | WIN 3.61x  |
| hub, plain OCI client vs registry:3, cold pull, wall time                                     | WIN 2.56x  |
| hub, plain OCI client, --no-fsync vs registry:3, cold pull, wall time                         | WIN 2.65x  |
| hub, plain OCI client vs registry:3, warm pull (client has the blobs), wall time              | WIN 1.33x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm pull (client has the blobs), wall time  | WIN 1.64x  |
```

```text
| row                                                                                           | verdict    |
|-----------------------------------------------------------------------------------------------|------------|
| hub, plain OCI client vs registry:3, cold push, wall time                                     | WIN 2.37x  |
| hub, plain OCI client, --no-fsync vs registry:3, cold push, wall time                         | WIN 2.94x  |
| hub, plain OCI client vs registry:3, warm push (same content, new tag), wall time             | WIN 3.55x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm push (same content, new tag), wall time | WIN 3.21x  |
| hub, plain OCI client vs registry:3, cold pull, wall time                                     | LOSS 1.13x |
| hub, plain OCI client, --no-fsync vs registry:3, cold pull, wall time                         | LOSS 1.15x |
| hub, plain OCI client vs registry:3, warm pull (client has the blobs), wall time              | WIN 1.43x  |
| hub, plain OCI client, --no-fsync vs registry:3, warm pull (client has the blobs), wall time  | WIN 1.46x  |
```

**Resumed upload of a 64 MiB blob (half sent, then the client resumes)**

```text
| target     | final status | MiB the server kept | MiB re-sent | resume wall s |
|------------|--------------|---------------------|-------------|---------------|
| registry:3 | 201 Created  | 32.0                | 32.0        | 0.12          |
| hub        | 201 Created  | 32.0                | 32.0        | 0.15          |
```

**Concurrent cold pushes (16 MiB per client, targets interleaved)**

```text
| case                                               | median s | p95 s | MiB/s (aggregate) | wire MiB | server CPU s | server peak RSS MiB |
|----------------------------------------------------|----------|-------|-------------------|----------|--------------|---------------------|
| registry:3: 1 concurrent clients                   | 0.08     | 0.39  | 198               | 16.0     | 0.05         | 41                  |
| registry:3: 8 concurrent clients                   | 0.26     | 2.72  | 492               | 128.0    | 0.61         | 48                  |
| registry:3: 32 concurrent clients                  | 0.80     | 14.42 | 637               | 512.1    | 2.40         | 58                  |
| hub (plain OCI): 1 concurrent clients              | 0.07     | 0.71  | 216               | 16.0     | 0.06         | 53                  |
| hub (plain OCI): 8 concurrent clients              | 0.23     | 6.14  | 554               | 128.0    | 1.19         | 157                 |
| hub (plain OCI): 32 concurrent clients             | 0.78     | 23.81 | 659               | 512.1    | 5.35         | 321                 |
| hub (plain OCI, --no-fsync): 1 concurrent clients  | 0.05     | 0.23  | 310               | 16.0     | 0.07         | 50                  |
| hub (plain OCI, --no-fsync): 8 concurrent clients  | 0.18     | 0.30  | 730               | 128.0    | 1.27         | 142                 |
| hub (plain OCI, --no-fsync): 32 concurrent clients | 0.66     | 0.68  | 776               | 512.1    | 5.57         | 303                 |
```

**Hugging Face API: upload and download of a 128 MiB file, loopback; the hosted service is not comparable**

```text
| case                                                                            | median s | p95 s | MiB/s | wire MiB | server CPU s | server peak RSS MiB |
|---------------------------------------------------------------------------------|----------|-------|-------|----------|--------------|---------------------|
| hub, chunking on (default): upload (batch, PUT parts, commit)                   | 0.37     | 2.26  | 342   | 128.0    | 0.41         | 59                  |
| hub, chunking on (default): download (resolve)                                  | 0.17     | 0.17  | 768   | 128.0    | 0.08         | 59                  |
| hub, file-level only (--chunking off): upload (batch, PUT parts, commit)        | 0.25     | 1.98  | 508   | 128.0    | 0.25         | 53                  |
| hub, file-level only (--chunking off): download (resolve)                       | 0.17     | 0.18  | 756   | 128.0    | 0.08         | 53                  |
| hub, chunking on, --no-fsync: upload (batch, PUT parts, commit)                 | 0.29     | 0.35  | 445   | 128.0    | 0.39         | 69                  |
| hub, chunking on, --no-fsync: download (resolve)                                | 0.17     | 0.19  | 751   | 128.0    | 0.08         | 69                  |
| huggingface.co sshleifer/tiny-gpt2 (INTERNET-BOUND, not comparable to loopback) | 1.81     | -     | 2.5   | 4.5      | -            | -                   |
```

### What "automatic" costs

**What "automatic" costs: pushing one 260 MiB model (manifest PUT included, scan runs before it is answered), --no-fsync, configurations interleaved**

```text
| configuration                              | median s | p95 s | MiB/s | wire MiB | server CPU s | server peak RSS MiB | vs scan and signing off |
|--------------------------------------------|----------|-------|-------|----------|--------------|---------------------|-------------------------|
| scan off, signing off                      | 0.33     | 0.39  | 790   | 260.3    | 1.05         | 66                  | +0%                     |
| scan on, signing off                       | 0.41     | 0.44  | 639   | 260.3    | 1.11         | 78                  | +24%                    |
| scan off, signing on                       | 0.33     | 0.34  | 780   | 260.3    | 1.09         | 64                  | +1%                     |
| scan on, signing on (--sign-auto, scan on) | 0.45     | 0.58  | 573   | 260.3    | 1.25         | 77                  | +38%                    |
```

### Tuning

**Durability: cold push of one 128 MiB safetensors file with a plain OCI client, configurations interleaved (a slow stretch of the shared disk shows in the p95)**

```text
| server options                        | median s | p95 s | MiB/s | wire MiB | server CPU s | server peak RSS MiB |
|---------------------------------------|----------|-------|-------|----------|--------------|---------------------|
| fsync with write-behind (the default) | 3.44     | 9.22  | 37    | 128.0    | 0.41         | 51                  |
| fsync, --no-write-behind              | 4.27     | 6.35  | 30    | 128.0    | 0.42         | 50                  |
| --no-fsync (implies no write-behind)  | 0.38     | 0.52  | 334   | 128.0    | 0.40         | 52                  |
```

**Chunking options, --no-fsync: cold push of one 128 MiB safetensors file, configurations interleaved**

```text
| server options                                                 | median s | p95 s | MiB/s | wire MiB | server CPU s | server peak RSS MiB |
|----------------------------------------------------------------|----------|-------|-------|----------|--------------|---------------------|
| defaults: format-aware chunking before publish, 8 hash threads | 0.24     | 0.36  | 541   | 128.0    | 0.38         | 52                  |
| --chunking plain                                               | 0.27     | 0.37  | 480   | 128.0    | 0.41         | 54                  |
| --chunking off                                                 | 0.15     | 0.24  | 856   | 128.0    | 0.25         | 50                  |
| --index-async                                                  | 0.15     | 0.47  | 866   | 128.0    | 0.24         | 50                  |
| --hash-threads 1                                               | 0.24     | 0.36  | 544   | 128.0    | 0.36         | 53                  |
| --hash-threads 4                                               | 0.24     | 0.35  | 539   | 128.0    | 0.38         | 50                  |
```

**Serving: whole-file GET of 128 MiB (page cache warm), by read block size, 3 servers x 5 reads each, interleaved**

```text
| server read size    | median s | p95 s | MiB/s | wire MiB | server CPU s | server peak RSS MiB |
|---------------------|----------|-------|-------|----------|--------------|---------------------|
| read block 64 KiB   | 0.04     | 0.05  | 3210  | 128.0    | 0.06         | 51                  |
| read block 256 KiB  | 0.04     | 0.04  | 3306  | 128.0    | 0.06         | 50                  |
| read block 1024 KiB | 0.05     | 0.05  | 2633  | 128.0    | 0.07         | 51                  |
| read block 4096 KiB | 0.06     | 0.06  | 2238  | 128.0    | 0.09         | 60                  |
```

### btrfs and XFS guests

On a btrfs root and on an XFS (`reflink=1`) loop file, `llmman-hub-bench dedup` runs
"hub, plain CDC + block cloning, this filesystem" and "hub, format-aware CDC + block
cloning, this filesystem" with the real kernel cloner, so their `physical`, `shared
extents` and `cloned` columns are measured, and the closing line reads "Filesystem
sub-file sharing: MEASURED on this filesystem". The ext4 numbers above are unchanged.

### Measured results on btrfs and XFS

Measured on a Fedora 44 guest (kernel 6.19.10, 4 vCPU, QEMU/KVM) with
`llmman-hub-bench dedup --scale-mib 128 --runs 1 --no-docker`, the work directory on
the filesystem named in the table (the btrfs root; an XFS `reflink=1` loop file). The
corpus is the same on both: 6 models, 16 files, 496.9 MiB pushed, 364.3 MiB of
distinct files. The ratio is MiB pushed divided by format-aware physical MiB.

| filesystem | whole-blob only physical MiB | format-aware CDC + block cloning physical MiB | plain CDC + block cloning physical MiB | shared extents MiB (format-aware) | CDC-matched MiB | cloned MiB | lost to 4 KiB block alignment MiB | ratio |
|---|---|---|---|---|---|---|---|---|
| btrfs | 358.8 | 299.3 | 301.3 | 66.3 | 259.5 | 61.4 | 198.2 | 1.66 |
| XFS | 364.4 | 303.0 | 304.7 | 61.4 | 259.5 | 61.4 | 198.2 | 1.64 |

The benchmark's verdicts: on btrfs a WIN of 1.20x against whole-blob only, a WIN of
1.22x against the Hugging Face LFS model and a LOSS of 2.77x against the Xet model; on
XFS a WIN of 1.20x, a WIN of 1.20x and a LOSS of 2.81x. The hub still loses to a Xet
model on physical bytes, because only 61 to 66 MiB of the 259 MiB that content-defined
chunking matched could be shared; 198 MiB is lost to 4 KiB block alignment.

This is one run at a scale of 128 MiB, not the 256 MiB and 5 runs of the ext4 tables,
so treat the figures as indicative. They come from `FIEMAP` and the kernel reflink
ioctl (`FICLONERANGE`), not from the modeled rows. The run also found a bug, now
fixed and covered by tests: upload staging files were opened with `O_APPEND`, which
makes `FICLONERANGE` fail with `EBADF`, so block cloning did not work in `hub serve`.

### What the numbers say

Where the hub wins, ties and loses, from the tables above (loopback, this host,
registry:3 as the baseline; ratios are medians):

**De-duplication.**

* On this filesystem (ext4, no reflink) the hub stores exactly what registry:3 stores
  and what a model of Hugging Face's LFS stores (716 MiB of 977 MiB pushed): a
  **tie**, because the three blob-level systems de-duplicate the same whole files. The
  same file pushed to two repositories, and through both protocols, is one file.
* The hub **loses to the model of Xet's chunk de-duplication on this filesystem** (716
  MiB against 208 MiB, 3.45x): it has the chunk index, but without block cloning it
  cannot turn a shared chunk into shared storage, so the physical sub-file win is not
  available here. This is the answer to "better than Hugging Face" on a filesystem with
  no reflink: it is not, on disk.
* On a reflink filesystem the format-aware hub would store about **598 MiB** (1.64x) by
  the modeled rows. That is a model, not a measurement, and it shows the cost of block
  alignment: the chunker matched 511 MiB, only 119 MiB of it sits on whole 4 KiB blocks at
  the same offset in both files, and **392 MiB (77%) is lost to alignment** (the re-sharded
  copy and the renamed GGUF move their tensors by byte counts that are not multiples of
  4096; the fine-tune, whose header did not change, loses nothing). Physical sub-file
  sharing is therefore worth little for re-shards and metadata edits and a lot for
  same-layout fine-tunes. The 598 MiB is the ext4 host's model; on btrfs and XFS guests
  the corresponding rows are measured ([below](#measured-results-on-btrfs-and-xfs)), and
  the hub still loses to the Xet model there on physical bytes. To measure your own, run
  `packaging/hub-bench.sh dedup --work-dir /mnt/btrfs/bench`.
* Format-aware and plain chunking matched about the same bytes in this corpus
  (511.2 against 509.0 MiB). Format-awareness is visible in the chunk-size table: after
  a fine-tune of 10% of the tensors, 89.8% of the bytes are reused with
  format-aware boundaries against 83.3% for plain CDC at the 64 KiB average, and the
  gap grows with the chunk size (73.4% against 89.8% at 256 KiB).
* **On the wire** the chunk protocol sent 205.6 MiB to push the six models, against
  716.3 MiB for a plain client (**3.48x less**), which matches the Xet model's 207.5 MiB.
  This works on every filesystem. Unlike the physical numbers it is measured.

**Push and pull** (same client code for both servers).

* Cold push of one 256 MiB file: with `fsync` a **tie** with registry:3 (0.65 s each);
  with `--no-fsync` the hub is **1.33x faster** (0.49 s against 0.65 s). The hub pushed
  400 small files **4.4x faster** with `fsync` and 26.9x faster without it (registry:3
  needed 3.8 s), and a mixed repository 2.4x faster. Warm pushes (the same content to
  a new tag) are 3.2x to 4.1x faster, and warm pulls 1.3x to 1.7x.
* **Cold pull of a large file is slower: 1.22x to 1.34x on the 256 MiB file (0.18 to
  0.20 s against 0.15 s), 1.13x on the mixed repository.** The hub reads blocks with
  `pread` and writes them to the socket, two copies, where registry:3 uses `sendfile`
  (0.03 s of server CPU against 0.18 s). hyper offers no `sendfile` path, so this is a
  known loss; small files pull 2.6x faster. The read block size was chosen by
  measurement (below).
* **The hub-protocol client is slower than a plain client when nothing is shared**: a
  cold push of the 256 MiB file takes 1.15 s against 0.65 s (it chunks the file and the
  server re-hashes it), a cold pull 0.64 s against 0.18 s, and 400 small files push in
  3.3 s against 0.9 s (a recipe round trip each). It pays off only when chunks are shared
  (see the wire table). Use plain OCI for a first push, `hub push` for the versions
  after it.
* With 8 and 32 clients pushing at once the hub and registry:3 are tied (0.23 s
  against 0.26 s for 8, 0.78 s against 0.80 s for 32); the hub uses more memory
  under load (157 and 321 MiB peak RSS against 48 and 58 MiB: bounded buffers per transfer
  and the chunking pipeline).
* A resumed upload re-sends exactly the missing half on both (32 MiB of 64 MiB, 0.15 s
  and 0.12 s).
* Peak resident memory is 55 to 63 MiB with plain clients and 100 to 130 MiB with the hub
  protocol (8 MiB read buffers, `threads + 2` at a time) for files of 129 to 256 MiB.

**Hugging Face API.** A 128 MiB upload (batch, multipart PUTs, commit) takes 0.37 s
with chunking and 0.25 s file-level only (the chunking cost), a download 0.17 s either
way. There is no self-hostable reference, so there is no win to claim: the figure for
huggingface.co is internet-bound and not comparable.

**What automatic scanning and signing cost** (`--no-fsync`, 260 MiB model): scanning
adds **24%** to the push (0.33 s to 0.41 s, peak RSS 66 to 78 MiB, the memory the
scanner's buffers add), signing adds 1%, both 38%. The scan runs before the manifest
PUT is answered.

**Decisions the numbers made.**

* Average chunk size **64 KiB** (min 16, max 256 KiB): format-aware reuse is the same from
  16 KiB to 256 KiB, the recipe grows from 3.9 KiB to 63.7 KiB per 32 MiB, and plain CDC
  reuse falls with size (fine-tune: 88.1% at 16 KiB, 83.3% at 64 KiB, 73.4% at 256 KiB,
  33.0% at 1 MiB). The scan rate of the chunker is about 2.1 GiB/s on one thread at any size.
* Read block of a served file **256 KiB**: 3306 MiB/s against 3210 (64 KiB), 2633 (1
  MiB) and 2238 (4 MiB).
* **`TCP_NODELAY` on accepted connections**: a keep-alive `GET` of a 5 byte blob took a
  median 40.44 ms without it (the response is two writes and the second waited for a
  delayed ACK) and 0.16 ms with it. Before the change, pulling 400 small files took
  5.3 s against registry:3's 0.10 s.
* **fsync before the rename, write-behind while the data arrives.** Durability costs what
  the disk costs: 128 MiB took 0.38 s without `fsync` and 3.44 s with it, in a stretch where
  the disk probe measured 66 MiB/s. Starting writeback every 8 MiB (`sync_file_range`)
  gave 3.44 s against 4.27 s without it in that stretch, and 0.29 s against 0.34 s in a
  fast one in an earlier run; a modest gain that is kept, and one the shared disk makes noisy.
  Concurrent publishers share one directory `fsync` (group commit). The 400-small-files
  push went from 2.88 s to 0.86 s between two runs that differ by `TCP_NODELAY`, that group
  commit and the unsynced pending chunks; the effect of each alone was not measured. Pending chunks of the hub protocol are not `fsync`ed: they are
  inputs, checked when a recipe consumes them, and a chunk a crash took is a 409 that
  makes the client send it again; this cut the hub-protocol cold push of 256 MiB from 2.75
  s to 1.1 s.
* **Chunking before publish costs 60%** of a 128 MiB `--no-fsync` push (0.24 s against
  0.15 s with `--chunking off`); `--index-async` publishes first and chunks right after, and
  matches `--chunking off` for the client's wait (0.15 s) but gives up block cloning of that
  upload. The default stays "before", because that is what lets a reflink filesystem share
  ranges. `--chunking plain` costs the same as format-aware (0.27 s).
* **Hash threads** 1, 4 and 8 gave the same 0.24 s for a 128 MiB push: the pipeline is
  bound by the single-threaded gear scan and the SHA-256, not by BLAKE3. The default is 4
  (the table was measured when it was 8), which needs less buffer memory.
* `sendfile` and `mmap` are not used for serving, and `posix_fadvise` readahead was
  dropped: it could not be measured here (it needs a cold page cache).

**Not measured on the ext4 host.** Physical sub-file sharing (its rows are measured on
the btrfs and XFS guests, see [above](#btrfs-and-xfs-guests)); the hosted Hugging Face
service and Docker Hub; Windows and macOS.

## Conformance and tests

`cargo test` runs, with no network and no docker, the unit tests of the chunker
(determinism, bounds, boundary stability under insertion, tensor-boundary alignment,
header-edit stability, malformed headers, a randomised round trip over a seeded
generator, `proptest` not being a dependency of the repository), the recipe codec,
the block-clone logic against a recording test double, reassembly byte-exactness, the
sign/verify path, names and paths, auth and the token flow, ranges at every edge, scan
caching and rule versions, and the integration tests in `tests/hub.rs`, which start the
server in process on `127.0.0.1:0` over a temp directory: OCI blobs (monolithic,
chunked, streamed, resumed, mounted, `Range`), digest mismatch, concurrent overlapping
pushes, manifests, tags, catalog, referrers and the exact error shapes, path
traversal, tokens and the Docker token flow, scan blocking (inline and async), signing and
`--require-signature`, Hugging Face flows against fixtures recorded from the real
client (`tests/fixtures/hub_hf`) and against hand-built requests, both-direction
round trips, a store `llmman` wrote, the chunk protocol with the Rust client, GC with
faults injected at every step, `fsck` and `reindex`, limits, metrics and TLS. Images are
tested with a synthetic image builder (a valid config, layers built in process as plain, gzip
and zstd tar, a manifest list and an OCI index of two platforms, no docker needed): every media
type round trip, foreign layers, 300 layers, a manifest at the 4 MiB limit and one byte over,
mounts and shared layers costing no extra blob, the Hugging Face view, scan status, signing,
scopes, statistics, garbage collection, `hub copy` and the hub protocol, `ssh`, and the Xet
upload with the real `hf-xet` crate.

Opt-in (`LLMMAN_HUB_E2E=1`): the real `cosign` binary verifying a hub signature
(`tests/hub.rs`, `COSIGN=/path` if it is not on `PATH`), and `tests/hub_e2e.rs`, which
runs `packaging/hub-conformance.sh`: the OCI distribution-spec conformance suite
(`ghcr.io/opencontainers/distribution-spec/conformance:v1.1.1`, all four workflows), a
`huggingface_hub` venv (`packaging/hub-hf-e2e.py`: `upload_file`, `upload_folder`,
`create_commit` with LFS, a 150 MiB multipart upload, `hf_hub_download`,
`snapshot_download` and a download cut mid-body that resumes with a `Range` request, and the
`hf` CLI's `auth whoami`, `upload` and `download`),
`skopeo`, `docker`, `oras`, the `llama.cpp` manifest and `llmman show`/`scan`/`resolve`
on a copy of the data directory, and `packaging/hub-images-e2e.sh` (container images with the
real `docker`, `buildx` with a registry cache, `skopeo copy --all` both ways, `crane`, `oras`,
`cosign sign`, `verify`, `attest` of an image, the Docker token flow and `llmman hub copy`).
Each prints `RAN AND PASSED`, `RAN WITH FAILURES` or
`NOT RUN` with the reason. With scanning and signing on, one conformance spec fails by
design: it counts the referrers of a manifest, and the hub adds a scan result and a
signature to every manifest (74 of 75 pass; 75 of 75 with them off, with the automatic
cross-mount and tag-name settings the script passes).

### Verified on other platforms and stores

* Linux x86_64: the release build.
* Windows (rustc 1.95, go 1.27.3): `cargo test --lib hub::` 126 passed; `tests/hub` 53 passed and
  1 failed once (`limits_metrics_and_tls`: the next request on a connection whose oversized upload was
  refused got `IncompleteMessage`; the server now drains a bounded amount of a refused body or answers
  `Connection: close`), and passed on two reruns; `tests/ssh.rs` has no tests on Windows.
* macOS 26.5.1 arm64 (rustc 1.100.1, go 1.27.3): `hub::` 128, `tests/hub` 54 and `tests/ssh` 18 passed.
* The default store: `hub serve` with no arguments on a copy of the llmman store (`LLMMAN_MODELS`) starts
  read-only for anonymous writes (an upload `POST` is 401); `hub copy --open` stored `hello-world`,
  `llmman list` showed it and `hub fsck` was clean. The store used was empty.
* btrfs (Fedora 44 guest, `compress=zstd`): `hub copy` of `python:3.12-alpine` and `3.13-alpine`, all
  platforms, layers uncompressed: 727.8 MB logical, 7.5 MB in shared extents (`btrfs filesystem du`: 7.16 MiB
  shared). `FICLONERANGE` works and the hub reports reflink as supported. The saving for these two images
  is small. XFS was not tested with images.
* ollama 0.40.22 pulled `hf.co/acme/tiny:Q4_K_M` from the hub over TLS, with a guest-only CA and `hf.co`
  mapped to a public-range address on the guest's loopback (ollama refuses redirects to loopback addresses).
  `ollama run` was not attempted: the test GGUF has no tensors.
* Open: the first `hub copy` of `docker.io/library/hello-world` hung for over 150 s with no progress output
  and did not happen again (the next run took 8 s). The cause is unknown.

## Dependencies

* `blake3` (chunk ids): Apache-2.0 OR CC0-1.0 (and Apache-2.0 with the LLVM exception),
  already in the build through the Xet crates, several times faster than SHA-256 per core
  and with 256-bit output, so a chunk id can be trusted as a content address.
* `sha1` (the git blob ids of the Hugging Face tree listings, which the client compares
  with its own): MIT OR Apache-2.0, already in the build.

Both are optional dependencies of the `hub` feature, which the `daemon` feature enables;
the library layer (`gateway`, `client`) does not build them, and its dependency list
is unchanged. `cargo deny check licenses` and `bans sources` pass with a permissive
allow-list (the repository has no `deny.toml`); `cargo deny check advisories` reports only
`chrono` 0.4.44 (RUSTSEC-2026-0543, unmaintained, no fixed version).

## Not supported

Dataset and space repositories, pull requests and discussions, Xet downloads and Xet's
global de-duplication (uploads are accepted, see above), the
git smart-HTTP protocol, keyless (Fulcio) signing and verification of client signatures
other than ECDSA P-256 keys, sub-file physical sharing on filesystems without reflink,
reading the members of ModelPack tar layers for scanning or listing, `docker` auth
schemes other than Basic and Bearer, and multi-process or replicated serving of one data
directory.
