# Pulling models over BitTorrent

Some publishers release open weights as a BitTorrent magnet link. `llmman pull`
takes one and stores a normal local model.

```
llmman pull 'magnet:?xt=urn:btih:<info hash>&dn=<name>&tr=<tracker>'
```

Quote the link: it has `&` and `?` in it. The same works for `run`, `serve`,
`launch`, the daemon's `/api/pull` and the web UI's search box.

**Peers and trackers see your IP address.** That is how BitTorrent works. A
tracker or any peer in the swarm learns the address you connect from, and what
you are downloading. Use a VPN if that matters to you.

## What you can pull

| You give | What llmman does |
|---|---|
| `magnet:?xt=urn:btih:<hash>…` | Finds peers, asks them for the file list, downloads the files |
| `torrent://<hash>[/<name>]` | The same, from the info hash alone (peers come from the DHT) |
| `https://host/path/model.torrent` | Fetches the `.torrent` file over https, then as above |
| `/absolute/path/model.torrent` | Reads the `.torrent` file, then as above |
| `C:\dir\model.torrent` or `C:/dir/model.torrent` | The same on Windows |

The hash is 40 hex digits or 32 base32 characters. A magnet link that carries
both a v1 (`urn:btih:`) and a v2 (`urn:btmh:`) hash uses the v1 hash. A link with
only a v2 hash is refused: the BitTorrent library llmman uses speaks v1 only.
`http://` `.torrent` URLs are refused, so nobody on the path can swap the file.

A magnet link may also carry `x.pe=<ip>:<port>`, a peer to try first.

## The name it is stored under

A magnet link is stored and listed as `torrent://<hash>/<name>`. The hash is the
40 lowercase hex digits of the info hash. The name is the link's `dn` made safe
for a file name: letters, digits, `.`, `_` and `-`, at most 80 bytes. With no
`dn` the name is just `torrent://<hash>`.

`llmman list` then shows, for example,
`torrent://0123456789abcdef0123456789abcdef01234567/example-model`.

The trackers of a link are not part of the name. A tracker URL can hold a
passkey, and a name is listed and logged. llmman keeps the trackers in memory
for the pull that follows.

A `.torrent` path is stored under the path you gave, like a local directory. A
`.torrent` URL is stored under the URL without its user name, password, query
and fragment, which can hold a signature or token. llmman keeps the full URL in
memory for the pull that follows.

A second pull of the same name is a cache hit. It makes no network connection
at all. A different name for a torrent that is already stored (another `dn`)
becomes a second name for the same model, again with no network.

## What is stored

The same as every other source: a CNCF ModelPack manifest in the local OCI
layout, one raw blob per file, sha256 digests. The files that are packed, and
their media types, are the ones every other file source picks (`config.json`,
weights, tokenizers, README and LICENSE; not dotfiles, `.nfo`, `.db`).

The download goes to `blobs/tmp/torrent-<hash>/data/`, next to the blob store.
Each file is moved into place with a rename once it is whole, so a multi-gigabyte
file is written once and never copied.

## Models in Mistral's native layout

Some torrents carry a model in the publisher's own checkpoint layout, not the
Hugging Face one. A release like that has these files:

```
consolidated-00001-of-00004.safetensors   (and -00002-, -00003-, -00004-)
consolidated.safetensors.index.json
params.json
tekken.json
```

llmman packs all of them. The pack is runnable with vLLM: `llmman run` and
`llmman serve` start `vllm` with the arguments this layout needs. See
[Mistral's native layout](backends.md#mistrals-native-layout) for what it
passes and what it cannot.

## Resume

A pull that stops keeps `blobs/tmp/torrent-<hash>/`. The next pull of the same
torrent reads what is there, checks it against the torrent's piece hashes, and
fetches only the rest. The check is a local read, not a download.

The directory is removed when the model is stored. If it sits untouched for a
week, `llmman serve` removes it at startup.

## Safety

- Every piece is checked against the SHA-1 hash in the torrent before it counts.
  A peer that sends bad data gets nothing stored.
- The file list is checked before a byte is downloaded. One bad entry refuses the
  whole torrent: a `..` or empty path element, an absolute path, a drive letter,
  a backslash or `:`, a control character, a Windows reserved name (`CON`,
  `NUL`, …), a name ending in a dot or space, a symbolic link, a repeated path
  (ignoring case), or a file that is also a directory.
- At most 10,000 files. At most 16 MiB of metadata, whether from a `.torrent`
  file or from peers.
- Nothing in the payload is run or opened. llmman only hashes and moves files.

## Sharing and inbound connections

By default llmman accepts **no inbound connections** and **stops sharing the
moment the download ends**. It does connect out to peers, and while it
downloads it sends them the pieces it already has, as BitTorrent clients do. It
also sends no multicast announcements on the local network.

To change that, in `llmman.conf` (see [configuration.md](configuration.md#torrent-settings)):

```toml
[torrent]
listen = "on"     # accept peers on a free TCP port; or a port number
seed   = "600"    # then keep sharing for 600 seconds after each download
dht    = "on"     # look peers up in the DHT (the default)
```

`LLMMAN_TORRENT_LISTEN`, `LLMMAN_TORRENT_SEED` and `LLMMAN_TORRENT_DHT` override
the file. `seed` needs `listen`. llmman does not open a port on your router.

The DHT uses a local UDP socket and asks other nodes for peers. With `listen`
off it does not announce that you have the files. Set `dht = "off"` for
tracker-only lookups.

## Limits

- BitTorrent v2-only torrents are not supported.
- A pull gives up when no peer sends metadata for 5 minutes, or no data for 5
  minutes. The next pull continues from what is already there.
- `[verify]` cannot check a torrent: there is no signature to find. Under
  `sources = "deny"` it is refused like `s3://`.
- A torrent pulled from a `.torrent` file is stored under that file's URL or
  path, so a later pull of its magnet link downloads it again. The other order
  is a cache hit: the `.torrent` pull finds the stored hash and adds its own
  name for the model.
