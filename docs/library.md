# Using llmman as a library

The `llmman` crate has two layers, chosen with Cargo features.

```toml
# The library layer alone: no Go toolchain, no web UI, no cloud SDK.
llmman = { version = "0.1", default-features = false, features = ["gateway"] }
```

`daemon` is the default feature and brings in everything else, `gateway`
included, so the library layer is the same code in both builds. `client` adds
`reqwest` and the request types of `authscheme` and `credentials`; `sigv4`
adds the AWS signing crates and the `sigv4` module. Both are in `daemon`.

Every build turns on `serde_json`'s `preserve_order`, and Cargo shares a
crate's features across a program: your `serde_json::Map`s keep the order
their members were added in too, and `Map::remove` moves the last one up.

## What is light and what is the daemon

| | `gateway` (the library layer) | `daemon` only |
|---|---|---|
| Translation | `wire`: five client dialects, two upstream wires, stream transcoder | the serve handlers that call it (`cmd::serve`) |
| Native requests | `wire::fields`: `model_of`, `stream_of`, `first_u64`, `has_part`, the readers of the fields most requests share | |
| Model names | `wire::relabel`: `relabel_body`, `Relabeler`, the client's name for a model in a provider's reply, whole or streamed | |
| Agents | `wire::agents`: `identify`, `Agent`, `AgentSession`, which coding agent sent a request and its conversation | keeping a conversation on one node |
| Conversation | `wire::history`: a native request's messages, opener, last user message, trailing tool results, whether tools are offered | |
| Timing | `wire::milestones`: `Observer`, the first generated token and first answer token of a client's event stream | |
| Thinking | `reasoning`: request to upstream parameters, offered levels | |
| Catalog | `providers`: types, built-in endpoints, models.dev parsing, layers, subscription and cloud providers read from environment variables | the models.dev download and its cache, key lookup from the store, `llmman.conf` |
| Usage | `usage`: `Decoder`, `Evidence`, `Presence`, `Tokens`, `Rate`, `Entry` | the `usage.jsonl` ledger file |
| Credentials | `credentials`: `Secret`, `Resolved`, `RequestSigner`, `Status`; `authscheme`: where a credential goes on a request, its configuration names (`Scheme::from_name`), the header that presents it (`Scheme::credential_header`) | stored keys, OAuth logins, external sources, cloud credential chains |
| Endpoints | `endpoints`: Bedrock and Vertex base URLs, the `anthropic-beta` values Bedrock accepts | |
| Signing | `sigv4` (feature `sigv4`): the headers that SigV4-sign a request | |
| Public addresses | `publicaddr`: whether a server may connect to an IP address for an untrusted caller | the web fetch that asks it on every connection and redirect |
| Everything else | `thinking`, `harmony`, `chat_template`, `ordered` | CLI, container and process backends, llama.cpp and MLX, web UI, Go shim, S3 source, Xet downloads |

The layer takes no file, environment variable or global state of its own: the
caller passes the models.dev JSON, the variable lookup and the config in. It
starts no server and no runtime, and with `gateway` alone links no HTTP client.

CI builds the layer with a `go` first on `PATH` that only fails, and checks
its `cargo tree` against a list of crates it must not pull in (`aws-config`,
`aws-sdk-s3`, `hf-xet`, `tokenizers`, `image`, `portable-pty`, `libloading`,
`axum-server`, `multer`, `axum`).

## One request, end to end

```text
client body ──► wire::translate_request(dialect, upstream wire, body, target)
                  │   (reasoning::apply_to_chat runs inside, from target.facts)
                  ▼
        Translated { body, route, headers, streaming, reply }
                  │   caller: URL = Provider::url(route),
                  │           Auth::apply(wire, request, credential), send
                  ▼
        upstream bytes ──► usage::Decoder::feed ──► wire::Transcoder::feed ──► client bytes
                               │                                   │
                          tokens() or evidence(),                 finish() at the end
                          Rate::of(cost, input).cost()
```

`examples/support/mod.rs` is this loop with a config and usage totals;
`examples/provider_gateway.rs` and `examples/ollama_api_server.rs` are the
routes on top of it, and `tests/gateway_examples.rs` runs both against a fake
upstream on loopback. They need the `gateway` and `client` features (axum is
the examples' own dependency):

```sh
cargo run --example provider_gateway --no-default-features --features gateway,client \
    -- --config gateway.toml --listen 127.0.0.1:4000
```

- `Translated::streaming` is whether the *client* asked to stream. The upstream
  is asked for a stream in every case but an OpenAI chat client that did not
  stream. A client that did not stream gets nothing from `Transcoder::feed` and
  the whole JSON object from `finish`; answer 502 if `Transcoder::failed` is set
  after it.
- A chat client's stream has no usage chunk unless it sets
  `stream_options.include_usage`. To bill it anyway, set that option on the
  upstream request and build the decoder with `Decoder::new(dialect,
  content_type, true)`, which drops the chunk the client did not ask for.
- The Messages wire counts cached tokens beside `input_tokens`, the other wires
  inside the prompt count; `Decoder` folds both into `Tokens`.

## Metering what a reply cost

`usage::Decoder` reads token counts off a reply as its bytes pass, whole or
streamed, holding one line at a time. `Decoder::tokens` is what a ledger wants.
A caller that bills what it reads builds it with `Decoder::metered` and asks
for `Decoder::evidence`:

- `Evidence::tokens`: input, output, and the cache read, cache write (and the
  longer-lived part of it) and reasoning counts, clamped into the first two so
  an over-report never bills a token twice.
- `Evidence::presence`: one flag per counter the reply named; a counter left
  out is zero in `tokens` and `false` here.
- `Evidence::complete`: whether the reply marked the counts as its last word.
  A Responses stream completes at its closing event, a Messages stream at
  `message_stop`, a chat stream when the chunk with usage finishes every choice
  (`Decoder::choices` says how many), a whole reply always.
- `Decoder::provider` names the provider whose reply it is. Google and xAI
  leave thinking out of the output count, so for them what the total has beyond
  input and output is read as thinking. For any other reply it is only if the
  reply itemises exactly as much. It goes by the id, not the endpoint: name
  `google` for a provider of your own at Google's endpoint. Naming `xai` also
  takes the charge in the reply for the cost.
- `Decoder::unexplained`: how many tokens of the total are in none of the
  counts. They are not in `Evidence::tokens`, so a caller that bills should look
  into them. Google's OpenAI-compatible API does not itemise the prompts of
  tools Google runs itself: for a request with such tools the reply alone cannot
  tell them from thinking. Read it without `Decoder::provider` to have the whole
  rest here. An embeddings reply never gets output from its total.
- A metered decoder counts only what the upstream stood behind: not a Responses
  stream's interim reports nor the placeholder output of `message_start`. The
  OpenAI dialects take either spelling of the counts and one count alone.
- `Decoder::line_limit` bounds a line. A line over it is skipped, and by a
  metered decoder ends the reading (`Decoder::overflowed`).

`Rate::of(&cost, input)` picks the tier, `Rate::cost` gives US dollars, and
`Rate::cost_nano_usd` (or `Cost::nano_usd`) gives billionths of a dollar,
rounded up, in integer arithmetic, so a sum comes out the same in any order. A
`Cost` may carry a rate for longer-lived cache writes
(`Cost::cache_write_1h`); models.dev publishes none, so a caller supplies it.

## Timing the first token

`wire::milestones::Observer` reads the bytes sent *to a client*, after any
translation, as they go, and says when the reply first carried generated
content. Build one per response with `Observer::new(dialect, max_line_bytes)`
(`Observer::completions` for the legacy Completions stream; Ollama and Gemini
have none) and pass each chunk, split anywhere, to `observe`:

- `Milestone::token` fires on the first generated output of any kind:
  reasoning, answer text, a refusal or tool-call arguments.
  `Milestone::answer` fires on answer text or a refusal alone. Each fires once,
  on the chunk that carried it; a role announcement, an empty delta and a
  usage-only event generate nothing.
- It holds one partial line and one event under assembly, keeps nothing once
  an event is classified, and stops parsing when both milestones have fired or
  the dialect's terminal event (`[DONE]`, a Responses end event,
  `message_stop`) arrives. The bytes are the caller's to send on
  unchanged.
- A payload that is not JSON, or a line or event over `max_line_bytes`, ends
  observation: `Observation::ended` says `ObservationEnd::Malformed` or
  `ObservationEnd::Limit` on that chunk, and the milestones already seen stand.

```rust
use llmman::wire::{milestones::Observer, Dialect};

let mut observer = Observer::new(Dialect::Responses, 1 << 20).unwrap();
let seen = observer.observe(
    b"data: {\"type\":\"response.reasoning_text.delta\",\"delta\":\"hm\"}\n\n",
);
assert!(seen.milestones.token && !seen.milestones.answer);
```

## Answering with the client's model name

`wire::relabel` sets the model name in a provider's reply, in the provider's
own dialect, to the one the client asked for: a string at `model`,
`message.model` or `response.model` of the top-level object. Only the bytes of
that string change, and input that is not valid JSON passes through.
`relabel_body` takes a whole body as `Bytes` and returns the same `Bytes` when
there is nothing to change. `Relabeler::new(model, max_line_bytes)` takes an
event stream in chunks cut anywhere:

- `push` and `finish` append to the caller's buffer. A line is written when it
  is whole; `finish` writes a last line that had no ending.
- A line over `max_line_bytes` (its ending not counted) is an error. Send what
  is in the buffer, which is the lines before it, and end the reply: nothing of
  that line is written and the stream stays failed.
- Each `data:` line is read on its own, so a name in JSON spread over several
  `data:` lines of one event passes through.

```rust
use llmman::wire::relabel::Relabeler;

let mut stream = Relabeler::new("m", 16 << 20);
let mut out = Vec::new();
stream.push(b"data: {\"model\":\"vendor/m\"}\n\n", &mut out).unwrap();
stream.finish(&mut out).unwrap();
assert_eq!(out, b"data: {\"model\":\"m\"}\n\n");
```

## Reading a native request

`wire::fields` has the readers every native request needs, over a
`serde_json::Map`, with errors written to be sent to a client as a `400`:
`model_of` (a non-empty string `model`, else "model must be a non-empty
string"), `stream_of(object, can_stream)` (absent or `null` is `false`, a
non-boolean is "stream must be a boolean", `true` for an API with no stream is
"this API cannot be streamed"), `first_u64` (the first of several field names
that holds an unsigned integer) and `has_part` (whether any content part has
one of the given `type`s).

## Recognising the agent and its conversation

`wire::agents::identify(headers, dialect)` names the coding agent that sent a
request (Codex, Claude Code, OpenCode or Pi) and the session id it gave, from
the headers alone. `dialect` is `None` for a request in no `Dialect` (legacy
Completions, embeddings), and `Dialect::OpenAi` is for chat completions alone.
When several agents have a usable id the answer is `None`, not a guess.
`Agent::matches` is the claim without the id, and `Agent::headers` lists what
each rule reads.

```rust
use http::HeaderMap;
use llmman::wire::{agents::{identify, Agent}, Dialect};

let mut headers = HeaderMap::new();
headers.insert("x-claude-code-session-id", "5f0c".parse().unwrap());
let session = identify(&headers, Some(Dialect::Anthropic)).unwrap();
assert_eq!((session.agent, session.id), (Agent::ClaudeCode, "5f0c"));
```

The id is the client's own claim and authenticates nobody. Scope it to a caller
the program has authenticated before using it as a key, and do not log it as it
is.

## Reading a request's conversation

`wire::history` answers read-only questions about a request body of any
`Dialect`, borrowing from it: `messages` (each a `Message` with its `role`,
`content`, `texts`, `is_text_only` and `is_tool_result`), `opener` (the first
message that is not an instruction, which every later turn sends again),
`last_user`, `ends_with_tool_results` and `offers_tools`. A Responses `input`
that is one string is one user message. A Messages turn that mixes
`tool_result` blocks with new text is the user's, not a tool result. Anything
of an unexpected shape is none, never an error.

## Placing a credential

`authscheme::Scheme::from_name` reads the three names a configuration gives
(`bearer`, `api-key` for `Authorization: Api-Key <key>`, `x-api-key`), exactly
and in lower case, and `Scheme::name` gives one back.
`Scheme::credential_header` takes the wire and a raw credential and presents it
as a header name and a sensitive header value, for a caller that sends its own
requests. It refuses an empty credential,
one that is not visible ASCII without spaces, and a scheme that places the
credential in the query string, with a `CredentialError` whose message never
holds the credential.

## Connecting to an address a caller chose

A server that fetches a URL for somebody else must not be led to its own
network. `publicaddr::is_public` says whether an IP address is public unicast.
It refuses every block of the IANA special-purpose registries, also those
listed as reachable, and cloud metadata addresses. It takes an address as it
is, so an IPv6 address that embeds an IPv4 one is not public.
`publicaddr::is_public_translated` first takes the IPv4 address out of a mapped
or `64:ff9b::/96` address: use it when your program connects to what a resolver
returned and has to work on NAT64/DNS64 networks, as llmman's web fetch does.

Both judge an address, not a name. Resolve a name once, check every address,
connect to one that was checked, and do it again on every redirect; otherwise
DNS rebinding gets past the check. An internal service on a public address, or
a NAT64 prefix of your network's own, is yours to refuse.

## Extension points

### Model facts: `Overrides`

`reasoning::Facts` says what is known about a model: its thinking levels,
whether it reasons, whether it accepts `verbosity`. `Facts::from_model` reads
them from the catalog. A caller that knows better supplies an `Overrides`
(any closure of the right shape), which `Facts::resolve` consults after the
catalog:

```rust
use llmman::reasoning::Facts;

let overrides = |provider: Option<&str>, model: &str, mut facts: Facts| {
    if provider == Some("acme") && model.starts_with("acme-r") {
        facts.reasons = Some(true);
        facts.levels = Some(vec!["low".into(), "high".into()]);
    }
    facts
};
let facts = Facts::resolve(Some("acme"), "acme-r1", Facts::default(), &overrides);
assert_eq!(facts.reasons, Some(true));
```

Pass the result to `wire::Target::facts` and `reasoning::upstream_params`. A
`None` field lets the client's value through as written;
`reasoning::offered_levels(&facts)` lists the levels for a model listing.

A request already in the dialect of its provider is mapped in place by
`reasoning::apply_to_chat` and `reasoning::apply_to_responses`, which keep what
the client set (a `null` counts as unset). A Messages request has no such
function: its `thinking` and `output_config` are already the upstream's
vocabulary.

### Serving replies you did not choose: `Options`, `Limits`, failures

A caller serving other people's clients usually wants more of a reply than a
daemon on one machine does. Each is a field of the `wire::ReplyContext` and
off by default.

- `wire::Limits` bounds a reply: the longest line of the upstream's stream
  (every dialect) and, for Responses, the tool calls, the bytes of arguments
  and tool name, and the bytes of text and of reasoning. A reply over a bound
  fails, and a Responses client is told with `response.failed`. A reply held
  whole is not held to the line bound, which its replayed stream would break.
- `wire::responses::Options` has four independent flags.
  - `honest_finish` reports a cutoff as `incomplete` and an unknown finish
    reason as a failure.
  - `report_tool_truncation` reports a cutoff when the reply contains tool
    calls. The daemon enables this flag. Named calls with complete JSON
    objects stay `completed`, including wrapped freeform inputs. For raw
    freeform text, the converter assumes the call that received the last
    fragment was cut short. Earlier nonempty inputs are presumed complete.
  - `reasoning_text` returns reasoning as `reasoning_text` content and reads
    it back on the next request, as thinking models expect across tool calls.
  - `generic_errors` limits `response.failed` to the kind of failure.
- `Transcoder::failure` and `TranslatedResponse::failure` say why a Responses
  reply failed: a `wire::Failure` whose `FailureKind` (`Upstream`,
  `Unsupported`, `Limit`, `Malformed`) is safe to log and whose `detail` may
  quote the stream and is not.

`ReplyContext::provider` is set by `translate_request` from `Target::provider`.
Without it a translated Google reply does not count thinking that only the total
has as output.

`wire::responses::unsupported` names the first thing in a request that
translating would drop or cannot carry, for a caller that would rather answer
`400`. `wire::responses::references_state` says whether a request refers to
stored state, which is refused whatever else is set, and
`wire::responses::forget_minted_reasoning_ids` takes the ids this crate gave
reasoning items out of a request bound for an upstream that speaks Responses.

### Catalog overlays

A `Catalog` is built in layers, each winning over the one before:

1. `Catalog::from_json_with(models_dev_json, &Sources)`: the models.dev
   document the caller supplies; `Sources` says where the variables of a
   templated base URL come from and whether login-only providers are offered.
2. `Catalog::with_configured_using(&[ConfiguredProvider], &auth_of)`:
   providers defined by hand (`from_configured_using` for those alone). One
   with a catalog id replaces the catalog's, which is how a proxy goes in front
   of a hosted API. `auth_of` gives each provider's `authscheme::Auth`.
3. `Catalog::with_provider(Provider)`: a provider built in code.
4. `Catalog::with_model_facts(provider, model, ModelFacts)`: prices, reply
   ceiling, window, thinking levels, capabilities. Each `Some` field replaces
   the catalog's value; a model the provider does not list is added.

### `LineConverter`

`wire::LineConverter` is the trait the Responses, Messages, Gemini and Ollama
stream converters implement: one chat-completions SSE line at a time (`line`),
the end of the stream (`finish`), and folding a held reply into one object
(`fold`). `wire::Transcoder` builds one from its `Dialect`; a converter of your
own is driven directly, with `wire::sse::LineBuffer` cutting the bytes into
lines:

```rust
use llmman::wire::sse::LineBuffer;
use llmman::wire::LineConverter;

fn relay(converter: &mut impl LineConverter, chunk: &[u8], lines: &mut LineBuffer) -> String {
    lines.push(chunk).iter().map(|line| converter.line(line)).collect()
}
```

## Adding a client dialect

A client dialect is a request shape and a reply shape; everything is made a
chat completion in between.

1. Add a variant to `wire::Dialect` and its content type in
   `Dialect::content_type`.
2. Write the request translator, `fn(&Value, ...) -> anyhow::Result<Value>`,
   returning a chat completion with `"stream": true` and
   `"stream_options": {"include_usage": true}`. Read the client's thinking with
   `reasoning::Request` (add a `from_*` reader for a new spelling) and write it
   with `Request::write_chat`.
3. Write a `StreamConverter` with `line`, `finish`, `failed` and `fold`, and add
   it to the `line_converter!` list in `wire/mod.rs`. If it reports tokens, give
   it a `provider` as the others have.
4. Add the arm to `wire::translate_request` and to `Transcoder::new`.
5. In `usage`, add the dialect to `Dialect::of_route` and to the `Decoder`'s
   markers and counters, if it reports tokens.
6. Test it against `wire::SAMPLE_CHAT_STREAM` and a whole-completion reply, as
   the tests in `wire/mod.rs` do.

## Adding an upstream wire

An upstream wire is a request shape and a stream shape the gateway sends to.

1. Add a variant to `providers::Wire`, with its `as_str` name (also the
   `wire = "..."` value of a configured provider).
2. Give it a default credential placement in `authscheme::Scheme::effective`.
3. Write the request builder from a chat completion (as
   `wire::anthropic::upstream_request` does) and add the arm to
   `wire::translate_request` with the route and headers it needs.
4. Write a converter from the wire's stream to chat-completions SSE (as
   `wire::anthropic::StreamConverter` does) and hook it in `Transcoder::new`.
5. Map the wire to a `usage::Dialect` so `Decoder` can read its tokens.
6. Add the wire to `reasoning::upstream_params` if it takes its thinking
   parameters elsewhere (the Messages wire does).
