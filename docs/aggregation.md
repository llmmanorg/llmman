# Aggregation

A group of manatees is an aggregation. An llmman aggregation is a group
of `llmman serve` daemons on different machines pooling their hardware:
send a request to any one of them and it is served by whichever node has
the model loaded and a slot free, or has the most room to load it.

```
                 ┌──────────────┐
  agent ───────▶ │ mac (64 GB)  │──── /v1/chat/completions ────┐
                 │ llmman serve │                              ▼
                 └──────────────┘                     ┌──────────────┐
                        │                             │ spark (128GB)│
                        └──── /v1/chat/completions ──▶│ llmman serve │
                                                      └──────────────┘
```

Every node is a whole llmman: its own store, its own `llama-server`
children, the same API. Nothing is elected and nothing is shared. Each
node just knows the others' addresses.

## Setup

On every node, bind the daemon somewhere the others can reach and name
the others:

```console
$ llmman config set aggregation.peers asahi,spark
$ LLMMAN_HOST=0.0.0.0 llmman serve
```

```toml
# ~/.config/llmman/llmman.conf
[aggregation]
peers = "asahi, spark:17434, 10.0.0.5"
```

Each entry is spelled like `LLMMAN_HOST` — `[scheme://]host[:port]`, the
port defaulting to `17434` (or 80/443 when an explicit `http://`/`https://`
scheme is given). `LLMMAN_PEERS=asahi,spark` overrides the
file for one daemon, and `LLMMAN_PEERS=` (empty) takes it out of the
aggregation without editing anything.

The port has to be reachable: a distribution that ships a host firewall
(Fedora's `firewalld`, say) needs `17434/tcp` opened, or the node is
not part of anyone's aggregation. The server log of a node that asks it
says so once, and again when it is back:

```
[llmman] peer http://spark:17434 does not answer: connection refused
[llmman] peer http://spark:17434 is back
```

Peers are asked when a request needs them, so the first line can come
with the first request rather than at startup. Listing models
(`/api/tags`, `/api/ps`, `/v1/models`) asks them too, but logs neither
line.

A node does not have to be named by the nodes it names. A laptop can
list a workstation as a peer without the workstation listing the laptop;
the laptop then offloads to it, and the workstation serves as it always
did.

## Authentication

Every node in an aggregation is bound off loopback, so every node needs
API keys (or `LLMMAN_AUTH=off`; see
[configuration.md](configuration.md#authentication)). A node presents
its *peer key* — `LLMMAN_PEER_API_KEY`, or `[aggregation] api_key` in
`llmman.conf`, defaulting to the first of its own keys — on every
request it forwards, so the simplest pool shares one key set:

```toml
[auth]
api_keys = "pool-key"
```

on each node is enough. A peer that does not accept this node's key is
skipped like a peer that is down, and the server log says that it
refused the key. Over plain `http://` peers the key crosses the network
in cleartext, as everything else in the aggregation does; TLS is below.

For TLS between nodes, each serves a certificate (`LLMMAN_TLS_CERT`/
`LLMMAN_TLS_KEY`), lists its peers with `https://`, and trusts the
private CA with `LLMMAN_TLS_CA`. Client-certificate authentication is
not offered; the peer key over TLS is the equivalent.

## What each node does

A request for a model loaded here with a free slot is served here, and no
peer is asked anything. For one naming a model this node does not have
loaded, it asks every peer `GET /llmman/node` (what it has loaded and
stored, how busy that is, how much memory it has) and picks:

1. A node that already has the model **loaded**: the least busy, if there
   are several (see [below](#load)).
2. Otherwise, of the nodes the model **fits** on (free memory, estimated
   as capacity less the weights already loaded), one that has it
   **stored**: loading from disk beats pulling over the network.
3. Otherwise the node with the **most room**. Ties go to this node.

A registry model stored without a tag counts as `:latest`. A node with
`docker.io/ai/m` loaded can serve `docker.io/ai/m:latest` and vice versa.
Other tags and pinned revisions stay distinct.

If this node wins, it loads the model as usual. Otherwise it forwards
the request to the peer with an `x-llmman-hop: 1` header. The model
name can already be resolved (for example, with `:latest` added).
Streaming still works. The peer applies its own queue, keep-alive and
eviction rules. It never forwards a hopped request again, so two nodes
that name each other never bounce one between them.

Memory is the VRAM llmman's GPU probe finds, or system RAM for a node
with no accelerator (which is what a CPU-only `llama-server` fills).
Apple Silicon is unified, so it is system RAM there too. Unknown memory
reports `0`: assumed to fit anything, ranked last on room.

A peer that does not answer within 3 seconds is simply not part of the
aggregation for that decision. An answer is used for a second, and a peer
that gave none is left alone for ten, unless a model has to be loaded
somewhere: then everyone is asked afresh.

`llmman serve <model>` pre-loads on the node it was run on, always.

## Load

When every slot of the copy loaded here is taken, the request goes to
the copy with the most free slots, or if none has any, to the one with
the shortest queue for its number of slots; ties go to this node. Peers
get half a second to answer, and what this node has sent a peer since it
last answered counts too, so a burst does not all land on one idle node.

A copy takes such a request only if its context window is at least as
large as the one here (the same, for a request with `num_ctx`) and it
reports its slots. A request that only loads the model or sets its
`keep_alive`, one to `/api/embed` or `/api/embeddings`, the local half of
a [hybrid pair](providers.md#hybrid-model-pairs) and a mounted model
(`LLMMAN_MODEL_DIRS`) stay here. The `keep_alive` of a request that
generates applies to the copy that serves it.

**Another copy.** When every copy is full, one is started on the
roomiest node that has the model stored and the free memory for it, with
the context window of the busy one. It loads in the background while the
request that asked for it queues, and serves the ones after. It never
pulls and never evicts: a node that would have to refuses, and is not
asked again for a minute. It is unloaded like any model, by its own
`keep_alive` or by `llmman stop`.

`max_replicas` caps how many nodes a model is started on this way:

```toml
[aggregation]
max_replicas = "2"
```

`LLMMAN_MAX_REPLICAS` overrides it. The default, `0`, is no cap. With `1`
no second copy is ever started, a copy loaded here always serves here
however long its queue, and this node takes no copies from others.

**Conversations** stay on the node that holds their prompt cache, even
when a slot is free elsewhere, until the wait there is longer by a whole
round of its slots (four more queued, for four slots). Then the
conversation moves, and stays where it went. For a conversation held by a
peer, that peer alone is asked first.

A conversation is recognized by the session id its agent sends (Claude
Code and Codex do) or `prompt_cache_key`, if any, together with its first
message that is not a system prompt. Only a hash of these is kept, in
memory, for the 4096 latest conversations, and it counts for half an hour
after the last request.

## Seeing the aggregation

`/api/ps`, `/api/tags` and `/v1/models` answer for every node, so any
node is a complete view. `llmman ps` gains a NODE column when something
is loaded elsewhere:

```console
$ llmman ps
NAME                        ID              SIZE        PROCESSOR               CONTEXT      REQUESTS    STARTED          NODE           UNTIL
docker.io/ai/gemma4:latest  sha256:3f2a…    8.1 GB      llama-server (local)    65536        4/4 +1      2 minutes ago    spark:17434    4 minutes from now
docker.io/ai/qwen3.5:0.8b   sha256:9c01…    0.7 GB      llama-server (local)    65536        0/4         1 minute ago     local          4 minutes from now
```

`llmman stop <model>` unloads it wherever the aggregation put it.

`GET /llmman/node` is what peers ask each other, and is there for you
too:

```json
{
  "memory": 137438953472,
  "loaded": { "docker.io/ai/gemma4:latest": 8100000000 },
  "stored": { "docker.io/ai/gemma4:latest": 8100000000, "docker.io/ai/qwen3.5:0.8b": 700000000 },
  "load": { "docker.io/ai/gemma4:latest": { "in_flight": 5, "slots": 4, "context": 65536 } }
}
```

`load` has the requests each loaded model is serving or holding, its
parallel slots and its context window. The last two are left out when
unknown: only `llama-server` reports slots. A copy that does not is never
taken for full, so its node neither spills nor gets a second copy. A node
of a version without `load` still serves what it has loaded, and is not
sent other nodes' overflow.

`llmman_requests_forwarded_total` counts what this node sent its peers,
by reason (see [metrics.md](metrics.md)).

## When a node does not show up

Two machines to share models take three commands, and when it does not
work nothing obvious happens: the other machine's models are just missing.
Work through this list.

**Is it listed?** `llmman serve` prints its peers at startup:

```console
[llmman] aggregation peers: http://spark:17434 (this node: 6.2 GB of model memory)
```

No such line means either the setting was never read or the list came out
empty: `LLMMAN_PEERS` overrides `[aggregation]` in `llmman.conf`, and an
empty `LLMMAN_PEERS` clears the list rather than falling back to the file.

**Can you reach it?** From the first machine, ask the second what it knows.
The second node accepts its own `LLMMAN_API_KEYS` / `[auth] api_keys`; the
first node sends its outgoing peer key — `LLMMAN_PEER_API_KEY` or
`[aggregation] api_key`, defaulting to `LLMMAN_API_KEY`, then its first server
key (see [Authentication](#authentication)). Replace `<peer-key>` with that
outgoing key and `<peer-url>` with the URL from `aggregation peers:`
(for TLS peers using `LLMMAN_TLS_CA`, pass `--cacert <ca.pem>`; if the
second node runs with `LLMMAN_AUTH=off`, omit `-H`):

```sh
curl -H "Authorization: Bearer <peer-key>" <peer-url>/llmman/node
```

| What comes back                   | What it means                                                                                                                          |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `curl: (7) … Could not connect`   | Not running, listening on loopback only (set `LLMMAN_HOST`), or a firewall is rejecting the port (open `17434/tcp`).                    |
| No answer at all                  | A firewall is dropping packets between them, or the machine is asleep.                                                                 |
| `401`, "requires an API key"      | The second node does not accept the first node's outgoing peer key: match `LLMMAN_API_KEYS` / `[auth] api_keys` and the outgoing key. |
| JSON (`memory`, `loaded`, `stored`) | It works; the models are missing for some other reason.                                                                                |

**See the reason in the log.** Start the first machine with `LLMMAN_DEBUG=1`
and send a request that queries peers (such as `llmman run`): it logs what
went wrong with each peer — a refusal, a timeout — though not a peer's
successful answer. For a peer that answers, use the `curl` above (idle
peers have no row in `llmman ps`, which shows `NODE` only for loaded models).

**It works, but requests stay local.** See the [Load](#load) rules for how
slot availability, queue length, context windows, and conversation caches
affect where requests go.

**Only one side sees the other.** That is normal: your machine appears in a
peer's list only if that peer lists yours.

## What it is not

This routes whole requests to whole models. It does not split one model
across machines — for a model too large for any single node, run
llama.cpp's `rpc-server` on the others and point one `llama-server` at
them with `--rpc`; that is a different tool for a different problem.
Nor is it prefill/decode disaggregation or KV-cache-aware routing in
the way [llm-d](https://llm-d.ai) or
[Dynamo](https://github.com/ai-dynamo/dynamo) do it: there is no
tokenizer in the router, no engine events, no shared state. A node knows
where it last sent a conversation, not what is in anyone's cache, and it
knows only its own: a conversation continued through another node starts
over there. Two nodes deciding at once can start one copy more than
`max_replicas`. A request already queued is not moved. A static peer list
and a poll when this node is busy is what those systems fall back to when
there is no cluster to ask, and it is all a handful of machines on one
network needs.
