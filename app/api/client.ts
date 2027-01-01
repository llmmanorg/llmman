// The only code in the app that talks HTTP: llmman's routes, its error
// shapes, reasoning fields and truncated-stream detection. Screens get an
// `ApiClient` for a server and never call fetch themselves.
//
// Streaming needs `fetch` from `expo/fetch`: React Native's built-in fetch
// cannot read a response body as it arrives.

import { fetch as expoFetch } from "expo/fetch";

import { isLoopbackUrl } from "@/api/pairing";

/** A hosted model is addressed as `llmman.provider/<provider>/<model>`. */
export const REMOTE_PREFIX = "llmman.provider/";

export function remoteRef(providerId: string, modelId: string): string {
  return `${REMOTE_PREFIX}${providerId}/${modelId}`;
}

/** `{provider, model}` for a provider ref, or null for a local one. */
export function splitRemoteRef(ref: string | null | undefined): { provider: string; model: string } | null {
  if (!ref || !ref.startsWith(REMOTE_PREFIX)) return null;
  const rest = ref.slice(REMOTE_PREFIX.length);
  const slash = rest.indexOf("/");
  if (slash < 0) return null;
  return { provider: rest.slice(0, slash), model: rest.slice(slash + 1) };
}

/**
 * What went wrong, for a message the user can act on:
 * - `http`: the daemon answered with a non-2xx status (`status` is set).
 * - `network`: no answer at all (wrong address, server down, no LAN).
 * - `timeout`: no answer within the request's time limit.
 * - `protocol`: an answer that is not what llmman sends (bad JSON, a
 *   stream that ends early, an `{error}` inside a 200 stream).
 */
export type ApiErrorKind = "http" | "network" | "timeout" | "protocol";

export class ApiError extends Error {
  readonly status: number;
  readonly kind: ApiErrorKind;
  /** The 401 came from llmman's own key check (`WWW-Authenticate: Bearer realm="llmman"`). */
  readonly llmmanAuth: boolean;

  constructor(
    message: string,
    status: number,
    kind: ApiErrorKind = status ? "http" : "network",
    llmmanAuth = false,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.kind = kind;
    this.llmmanAuth = llmmanAuth;
  }

  /**
   * A missing or wrong llmman API key. The daemon relays a backend's or
   * provider's status verbatim, so a 401 without llmman's realm is a
   * hosted provider refusing its own key, not this one.
   */
  get unauthorized(): boolean {
    return this.status === 401 && this.llmmanAuth;
  }
}

/** Whether `e` is a cancellation the caller asked for (Stop), not a failure. */
export function isAbort(e: unknown): boolean {
  return e instanceof Error && e.name === "AbortError";
}

// ---- Transport -----------------------------------------------------------

/** The part of a fetch Response the client uses; satisfied by expo/fetch and WHATWG. */
export interface ResponseLike {
  ok: boolean;
  status: number;
  statusText: string;
  headers: { get(name: string): string | null };
  body: ReadableStream<Uint8Array> | null;
  text(): Promise<string>;
}

export interface RequestInitLike {
  method?: string;
  /** `manual` returns a redirect as is (expo/fetch supports it natively), e.g. to load its target without the key. */
  redirect?: "follow" | "manual" | "error";
  headers?: Record<string, string>;
  body?: string;
  bytes?: Uint8Array;
  signal?: AbortSignal;
}

export type FetchInit = Omit<RequestInitLike, "bytes" | "body"> & { body?: string | Uint8Array };

export type FetchLike = (url: string, init?: FetchInit) => Promise<ResponseLike>;

export interface ServerConnection {
  /** Base URL, `http(s)://host:port` with an optional path prefix, no trailing slash. */
  url: string;
  /** API key, sent as a bearer when set. */
  key?: string;
}

/**
 * Where a client's key comes from when it can change under it: the web
 * app's own daemon, whose key the page asks for on llmman's 401.
 */
export interface KeySource {
  /** The key to send now; empty or undefined for none. */
  get(): string | undefined;
  /** Asks for a key after llmman refused (or wanted) one; resolves true when one was entered. */
  ask(): Promise<boolean>;
}

/**
 * Whether `r` is llmman refusing this client's key. A provider's or
 * backend's 401 is relayed without llmman's realm: an error to show, not
 * a key to ask for.
 */
export function wantsKey(r: ResponseLike): boolean {
  return r.status === 401 && /realm="llmman"/i.test(r.headers.get("www-authenticate") ?? "");
}

export interface RequestOptions {
  signal?: AbortSignal;
  /** Milliseconds to wait for the headers (and, in getJson, again for the body) before a `timeout` error. */
  timeoutMs?: number;
}

/** The error a non-2xx response carries: `{error}`, `{error:{message}}`, `{message}` or text. */
export async function errorFrom(response: ResponseLike): Promise<ApiError> {
  const text = await response.text().catch(() => "");
  let message: unknown = text || `${response.status} ${response.statusText}`.trim();
  try {
    const body = JSON.parse(text);
    message = body?.error?.message || body?.error || body?.message || message;
    if (typeof message !== "string") message = JSON.stringify(message);
  } catch {
    // not JSON: keep the text
  }
  const realm = /realm="llmman"/i.test(response.headers.get("www-authenticate") ?? "");
  return new ApiError(String(message).trim(), response.status, "http", response.status === 401 && realm);
}

/**
 * A streaming body's non-empty lines, split on `\n` (a trailing `\r`
 * dropped). `signal` aborting stops the read with an AbortError; a body
 * that fails mid-way (connection dropped) becomes a `network` ApiError.
 */
export async function* lines(
  body: ReadableStream<Uint8Array> | null,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  if (!body) return;
  if (signal?.aborted) throw abortError();
  const reader = body.getReader();
  const onAbort = () => void reader.cancel().catch(() => {});
  signal?.addEventListener("abort", onAbort, { once: true });
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch (e) {
        if (signal?.aborted || isAbort(e)) throw abortError();
        const detail = e instanceof Error && e.message ? `: ${e.message}` : "";
        throw new ApiError(`the connection dropped${detail}`, 0, "network");
      }
      if (signal?.aborted) throw abortError();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).replace(/\r$/, "");
        buffer = buffer.slice(nl + 1);
        if (line) yield line;
        if (signal?.aborted) throw abortError();
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) yield buffer;
  } finally {
    signal?.removeEventListener("abort", onAbort);
    // Also releases the reader when the consumer stopped early.
    await reader.cancel().catch(() => {});
  }
}

// ---- Daemon types --------------------------------------------------------

export interface VersionInfo {
  version: string;
  exe?: string;
  pid?: number;
}

export interface LocalModel {
  id: string;
  loaded: boolean;
}

/** One row of `GET /api/ps`: a model currently resident on this daemon or a peer. */
export interface RunningModel {
  name: string;
  model?: string;
  /** Engine-reported memory, or the stored size when the engine is silent. 0 when unknown. */
  size?: number;
  /** The part in GPU memory. 0 also means CPU-only or unreported; see `processor`. */
  size_vram?: number;
  /** Engine/progress prose; a trailing `, N% GPU` means the engine reported memory. */
  processor?: string;
  /** Absent when not known, or from an older peer. */
  context_length?: number | null;
  /** Set only for a model a peer holds; absent for this computer. */
  node?: string | null;
  [key: string]: unknown;
}

export interface TagModel {
  name: string;
  size?: number;
  details?: Record<string, unknown>;
  [key: string]: unknown;
}

/** A provider's credential kind and health, never the secret. */
export interface Credential {
  kind: string;
  state: "ready" | "refresh" | "expired" | (string & {});
  expires_at_ms?: number;
  /** In the daemon's login store, so Sign out can remove it. */
  stored?: boolean;
}

export interface Provider {
  id: string;
  name: string;
  base_url?: string;
  wire?: string;
  key_set?: boolean;
  credential?: Credential;
  /** Whether a request would be routed upstream (the daemon holds a usable key). */
  key_usable: boolean;
  key_optional?: boolean;
  /** The variable the provider's key comes from on the computer, e.g. `ANTHROPIC_API_KEY`. */
  key_env?: string;
  /** Number of models the provider lists. */
  models?: number;
}

export interface ProviderModel {
  id: string;
  /** Absent means it takes chat turns. */
  chat?: boolean;
  flagship?: boolean;
  released?: string;
  /** The effort levels the model takes (`reasoning_effort`), e.g. low…max; absent when unknown. */
  thinking?: string[];
  [key: string]: unknown;
}

/** What `PUT|DELETE /llmman/providers/:id/key` answer (never the key). */
export interface ProviderKeyResult {
  id: string;
  key_usable: boolean;
  key_env?: string;
  /** The provider's variable is set on the computer and wins over the stored key. */
  env_override: boolean;
}

/** `GET /llmman/connect`: where a phone on the network can reach this daemon. */
export interface ConnectInfo {
  name?: string;
  urls?: string[];
  reachable?: boolean;
  key_required?: boolean;
  /** The daemon pairs devices with one-time codes (`POST /llmman/pair/codes`). */
  pairing?: boolean;
}

/** A one-time pairing code (`POST /llmman/pair/codes`). */
export interface PairingCode {
  code: string;
  expires_at: string;
}

/** A device paired with the daemon (`GET /llmman/devices`). */
export interface PairedDevice {
  id: string;
  name: string;
  created_at: string;
  last_seen?: string | null;
}

export interface ShowInfo {
  capabilities?: string[];
  [key: string]: unknown;
}

/**
 * One `/api/pull` NDJSON line. A `{notice}` line (e.g. a verification note
 * just before `success`) has no `status`.
 */
export interface PullProgress {
  status?: string;
  notice?: string;
  digest?: string;
  total?: number;
  completed?: number;
}

export type ChatRole = "system" | "user" | "assistant";

/** OpenAI's content parts: text, and an image as a URL (here a `data:` URL). */
export type ContentPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } };

export interface ChatMessage {
  role: ChatRole;
  /** A string, or parts when the message carries images. */
  content: string | ContentPart[];
}

export interface ChatDelta {
  content: string;
  reasoning: string;
}

export interface ChatOptions {
  model: string;
  messages: ChatMessage[];
  temperature?: number;
  maxTokens?: number;
  /** `reasoning_effort`, one of the model's thinking levels; unset: its default. */
  reasoningEffort?: string;
  signal?: AbortSignal;
  onDelta?: (delta: ChatDelta) => void;
}

export interface ChatResult {
  finishReason: string | null;
}

/** Whether a secret may be sent to `url`: https, or http to this machine. A relative `url` is the page's own origin. */
function travelsSafely(url: string): boolean {
  const origin = /^https?:\/\//i.test(url) ? url : typeof location === "undefined" ? "" : location.href;
  return /^https:\/\//i.test(origin) || (isLoopbackUrl(origin) && !/^[^/]*\/\/[^/]*@/.test(origin));
}

// ---- Client --------------------------------------------------------------

export class ApiClient {
  readonly url: string;
  private readonly key: string;
  private readonly fetchImpl: FetchLike;
  private readonly keySource: KeySource | undefined;

  constructor(
    conn: ServerConnection,
    fetchImpl: FetchLike = expoFetch as unknown as FetchLike,
    opts: { keySource?: KeySource } = {},
  ) {
    this.url = conn.url.replace(/\/+$/, "");
    // A key pasted with a trailing newline or space would be rejected; no
    // llmman key contains whitespace at its ends.
    this.key = (conn.key ?? "").trim();
    this.fetchImpl = fetchImpl;
    this.keySource = opts.keySource;
  }

  /** The key sent now: the key source's when there is one. */
  currentKey(): string {
    return this.keySource ? (this.keySource.get() ?? "").trim() : this.key;
  }

  /**
   * Headers that authenticate a request made outside this client. Only for
   * a route that answers itself: a native loader (Image) follows redirects
   * with the same headers, so never attach them to one that may redirect
   * off the daemon (e.g. /llmman/search/avatar: resolve it with
   * `redirect: "manual"` and load the target without headers).
   */
  authHeaders(): Record<string, string> {
    const key = this.currentKey();
    return key ? { authorization: `Bearer ${key}` } : {};
  }

  /** An absolute URL for `path` on this server. */
  urlFor(path: string): string {
    return `${this.url}/${path.replace(/^\/+/, "")}`;
  }

  /**
   * `fetch` against the server with the bearer key. Transport failures
   * become `network`/`timeout` ApiErrors; the caller's own abort is
   * rethrown as an AbortError (see `isAbort`). The caller's signal stays
   * wired to the request after the headers arrive, so it also stops a
   * streaming body; `timeoutMs` covers only the wait for the headers.
   */
  async request(path: string, init: RequestInitLike = {}, opts: RequestOptions = {}): Promise<ResponseLike> {
    const sent = this.currentKey();
    const r = await this.send(path, init, opts);
    // llmman's own 401, with a key source: ask once (one prompt shared by
    // every request that got one) and retry once. A
    // key changed meanwhile (another request's prompt) is retried unasked.
    if (this.keySource && wantsKey(r) && (this.currentKey() !== sent || (await this.keySource.ask()))) {
      return this.send(path, init, opts);
    }
    return r;
  }

  private async send(path: string, init: RequestInitLike, opts: RequestOptions): Promise<ResponseLike> {
    const headers: Record<string, string> = { ...init.headers, ...this.authHeaders() };
    const outer = opts.signal ?? init.signal;
    if (outer?.aborted) throw abortError();

    const timeoutMs = opts.timeoutMs ?? 0;
    const relay = timeoutMs > 0 ? relayAbort(outer) : undefined;
    const timeout = relay ? expireAfter(timeoutMs, relay.controller, () => this.timeoutError()) : undefined;
    try {
      // Called unbound: on the web expo/fetch is the browser's fetch, which
      // throws "Illegal invocation" when called as a method of the client.
      const fetchImpl = this.fetchImpl;
      const { bytes, ...rest } = init;
      const response = fetchImpl(this.urlFor(path), {
        ...rest,
        ...(bytes ? { body: bytes } : {}),
        headers,
        signal: relay?.controller.signal ?? outer,
      });
      return await (relay && timeout ? Promise.race([response, timeout.expired, relay.aborted]) : response);
    } catch (e) {
      // On success the relay stays, so the caller's abort can still stop the body.
      relay?.release();
      // Only the timeout throws an ApiError here.
      if (e instanceof ApiError) throw e;
      if (outer?.aborted || isAbort(e)) throw abortError();
      const detail = e instanceof Error && e.message ? `: ${e.message}` : "";
      throw new ApiError(`could not reach ${this.url}${detail}`, 0, "network");
    } finally {
      timeout?.clear();
    }
  }

  private timeoutError(): ApiError {
    return new ApiError(`no answer from ${this.url} in time`, 0, "timeout");
  }

  async getJson<T>(path: string, opts: RequestOptions = {}): Promise<T> {
    if (!opts.timeoutMs) return readJson<T>(await this.request(path, {}, opts));
    const relay = relayAbort(opts.signal);
    let timeout: ReturnType<typeof expireAfter> | undefined;
    try {
      const r = await this.request(path, {}, { ...opts, signal: relay.controller.signal });
      timeout = expireAfter(opts.timeoutMs, relay.controller, () => this.timeoutError());
      return await Promise.race([readJson<T>(r), timeout.expired, relay.aborted]);
    } finally {
      timeout?.clear();
      relay.release();
    }
  }

  async postJson(path: string, body: unknown, opts: RequestOptions = {}): Promise<ResponseLike> {
    const r = await this.request(
      path,
      { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) },
      opts,
    );
    if (!r.ok) throw await errorFrom(r);
    return r;
  }

  /** `GET /api/version` → `{version, exe, pid}`. */
  async version(opts?: RequestOptions): Promise<VersionInfo> {
    const body = await this.getJson<Partial<VersionInfo>>("api/version", opts);
    if (typeof body?.version !== "string") {
      throw new ApiError("this server answered, but not like llmman serve", 200, "protocol");
    }
    return body as VersionInfo;
  }

  /** Local models from `GET /v1/models`, with the daemon's loaded flag. */
  async listLocal(opts?: RequestOptions): Promise<LocalModel[]> {
    const body = await this.getJson<{ data?: { id: string; status?: { value?: string } }[] }>(
      "v1/models",
      opts,
    );
    return (body.data || []).map((m) => ({ id: m.id, loaded: m.status?.value === "loaded" }));
  }

  /** `GET /api/tags`: local models with sizes and formats. */
  async listLocalDetailed(opts?: RequestOptions): Promise<TagModel[]> {
    const body = await this.getJson<{ models?: TagModel[] }>("api/tags", opts);
    return body.models || [];
  }

  /** `GET /api/ps`: models loaded now, including those a peer reports (see `node`). */
  async listRunning(opts?: RequestOptions): Promise<RunningModel[]> {
    const body = await this.getJson<{ models?: RunningModel[] }>("api/ps", opts);
    return body.models || [];
  }

  /** Providers the daemon knows, from `GET /llmman/providers`. */
  async listProviders(opts?: RequestOptions): Promise<Provider[]> {
    const body = await this.getJson<{ providers?: Provider[] }>("llmman/providers", opts);
    return body.providers || [];
  }

  /** One provider's models: `GET /llmman/providers/:id`. */
  async providerModels(id: string, opts?: RequestOptions): Promise<ProviderModel[]> {
    return (await this.providerInfo(id, opts)).models;
  }

  /** `GET /llmman/providers/:id`, with the credential state. */
  async providerInfo(
    id: string,
    opts?: RequestOptions,
  ): Promise<Omit<Provider, "models"> & { models: ProviderModel[] }> {
    const body = await this.getJson<Partial<Omit<Provider, "models">> & { models?: ProviderModel[] }>(
      `llmman/providers/${encodeURIComponent(id)}`,
      opts,
    );
    return { id, name: id, key_usable: false, ...body, models: body.models || [] };
  }

  /**
   * Stores a provider's API key on the computer (`PUT /llmman/providers/:id/key`);
   * the daemon spends it from its next request. The key is not kept here.
   */
  async setProviderKey(id: string, apiKey: string, opts?: RequestOptions): Promise<ProviderKeyResult> {
    const r = await this.request(
      `llmman/providers/${encodeURIComponent(id)}/key`,
      {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ api_key: apiKey }),
      },
      opts,
    );
    if (!r.ok) throw await errorFrom(r);
    return parseJson<ProviderKeyResult>(await r.text());
  }

  /** Removes the key stored on the computer (`DELETE /llmman/providers/:id/key`). */
  async deleteProviderKey(id: string, opts?: RequestOptions): Promise<ProviderKeyResult> {
    const r = await this.request(
      `llmman/providers/${encodeURIComponent(id)}/key`,
      { method: "DELETE" },
      opts,
    );
    if (!r.ok) throw await errorFrom(r);
    return parseJson<ProviderKeyResult>(await r.text());
  }

  /** `GET /llmman/connect`, or null from a daemon that predates the route (404). */
  async connectInfo(opts?: RequestOptions): Promise<ConnectInfo | null> {
    try {
      return await this.getJson<ConnectInfo>("llmman/connect", opts);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return null;
      throw e;
    }
  }

  /**
   * Trades a one-time pairing code for this device's own token
   * (`POST /llmman/pair`, which needs no key). The token then works like an
   * API key. `timeoutMs` covers the body too: the code is spent once the
   * daemon answers, so the form must not hang on it.
   */
  async redeemPairing(
    code: string,
    deviceName: string,
    opts: RequestOptions = {},
  ): Promise<{ token: string }> {
    const relay = relayAbort(opts.signal);
    const timeout = opts.timeoutMs
      ? expireAfter(opts.timeoutMs, relay.controller, () => this.timeoutError())
      : undefined;
    const redeem = (async () => {
      const r = await this.postJson(
        "llmman/pair",
        { code, device_name: deviceName },
        { signal: relay.controller.signal },
      );
      const body = parseJson<{ token?: string }>(await r.text());
      if (!body.token)
        throw new ApiError("llmman answered the pairing without a token", r.status, "protocol");
      return { token: body.token };
    })();
    redeem.catch(() => {}); // Only the race reads it.
    try {
      return await Promise.race([redeem, relay.aborted, ...(timeout ? [timeout.expired] : [])]);
    } finally {
      timeout?.clear();
      relay.release();
    }
  }

  /** A one-time code for a phone to trade for a token of its own. */
  async mintPairingCode(opts?: RequestOptions): Promise<PairingCode> {
    const r = await this.postJson("llmman/pair/codes", {}, opts);
    return parseJson<PairingCode>(await r.text());
  }

  /** The paired devices; a paired device asking gets a 403. */
  async listDevices(opts?: RequestOptions): Promise<PairedDevice[]> {
    return (await this.getJson<{ devices?: PairedDevice[] }>("llmman/devices", opts)).devices ?? [];
  }

  /** Revokes a paired device; its token stops working at once. */
  async revokeDevice(id: string, opts?: RequestOptions): Promise<void> {
    const r = await this.request(`llmman/devices/${encodeURIComponent(id)}`, { method: "DELETE" }, opts);
    if (!r.ok && r.status !== 404) throw await errorFrom(r);
  }

  /** `GET /llmman/node`: this daemon's model memory, and what it has loaded and stored. */
  nodeInfo<T = { memory?: number; [key: string]: unknown }>(opts?: RequestOptions): Promise<T> {
    return this.getJson<T>("llmman/node", opts);
  }

  /** `POST /api/show`. */
  async showModel(model: string, opts?: RequestOptions): Promise<ShowInfo> {
    const r = await this.postJson("api/show", { model }, opts);
    return parseJson<ShowInfo>(await r.text());
  }

  /** Load a model without generating (Ollama's empty-prompt convention). */
  async loadModel(model: string, opts?: RequestOptions): Promise<void> {
    await this.postJson("api/generate", { model, prompt: "", stream: false }, opts);
  }

  /** Unload immediately (`keep_alive: 0` with an empty prompt). */
  async unloadModel(model: string, opts?: RequestOptions): Promise<void> {
    await this.postJson("api/generate", { model, prompt: "", stream: false, keep_alive: 0 }, opts);
  }

  /** `DELETE /api/delete`. */
  async deleteModel(model: string, opts?: RequestOptions): Promise<void> {
    const r = await this.request(
      "api/delete",
      { method: "DELETE", headers: { "content-type": "application/json" }, body: JSON.stringify({ model }) },
      opts,
    );
    if (!r.ok) throw await errorFrom(r);
  }

  /**
   * `POST /api/pull`; `onProgress` gets each NDJSON `{status, digest?,
   * total?, completed?}` line. Rejects on the daemon's `{error}` line, a
   * transport failure, or a stream that ends before `success`. `hfToken`,
   * when not blank, is sent for this pull only, and never over plain http
   * to another machine.
   */
  async pull(
    model: string,
    onProgress?: (p: PullProgress) => void,
    signal?: AbortSignal,
    hfToken?: string,
  ): Promise<void> {
    const token = hfToken?.trim();
    if (token && !travelsSafely(this.urlFor("api/pull"))) {
      throw new ApiError(
        `Not sending the Hugging Face token to ${this.url} over plain http. Use an https address, or pull on the computer that runs llmman.`,
        0,
        "protocol",
      );
    }
    const r = await this.postJson(
      "api/pull",
      { model, stream: true, ...(token ? { hf_token: token } : {}) },
      { signal },
    );
    for await (const line of lines(r.body, signal)) {
      let event: PullProgress & { error?: unknown };
      try {
        event = JSON.parse(line);
      } catch {
        continue;
      }
      if (event.error) throw new ApiError(String(event.error), 200, "protocol");
      onProgress?.(event);
      if (event.status === "success") return;
    }
    throw new ApiError("the pull ended before the daemon reported success", 200, "protocol");
  }

  /**
   * `POST /v1/chat/completions`, streaming. `onDelta` gets `{content,
   * reasoning}` per chunk (backends spell the reasoning field three ways).
   * Resolves with `{finishReason}`; a stream that ends without `[DONE]` or
   * a finish reason is truncated and rejects, as the daemon itself treats it.
   */
  async chat({
    model,
    messages,
    temperature,
    maxTokens,
    reasoningEffort,
    signal,
    onDelta,
  }: ChatOptions): Promise<ChatResult> {
    const body: Record<string, unknown> = { model, messages, stream: true };
    if (Number.isFinite(temperature)) body.temperature = temperature;
    if (Number.isFinite(maxTokens) && (maxTokens as number) > 0) body.max_tokens = maxTokens;
    if (reasoningEffort) body.reasoning_effort = reasoningEffort;

    const r = await this.postJson("v1/chat/completions", body, { signal });
    let finishReason: string | null = null;
    let done = false;
    for await (const line of lines(r.body, signal)) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") {
        done = true;
        break;
      }
      let chunk: ChatChunk;
      try {
        chunk = JSON.parse(data);
      } catch {
        continue;
      }
      if (chunk.error) {
        const e = chunk.error;
        const message = typeof e === "string" ? e : e?.message || JSON.stringify(e);
        throw new ApiError(message, 200, "protocol");
      }
      for (const choice of chunk.choices || []) {
        const delta = choice.delta || {};
        const reasoning = delta.reasoning_content ?? delta.reasoning ?? delta.thinking;
        if (delta.content || reasoning) {
          onDelta?.({ content: delta.content || "", reasoning: reasoning || "" });
        }
        if (choice.finish_reason) finishReason = choice.finish_reason;
      }
    }
    if (!done && !finishReason) {
      throw new ApiError("the reply ended before the model finished", 200, "protocol");
    }
    return { finishReason };
  }
}

interface ChatChunk {
  error?: { message?: string } | string;
  choices?: {
    delta?: { content?: string; reasoning_content?: string; reasoning?: string; thinking?: string };
    finish_reason?: string | null;
  }[];
}

/**
 * An AbortController that follows `outer`, and `aborted`, which rejects with
 * an AbortError when `outer` aborts, so a race ends even where the abort
 * can't stop the request. `release()` stops following `outer`.
 */
function relayAbort(outer: AbortSignal | undefined) {
  const controller = new AbortController();
  let rejectAborted: (e: Error) => void = () => {};
  const aborted = new Promise<never>((_, reject) => (rejectAborted = reject));
  aborted.catch(() => {}); // Only a race reads it.
  const onOuterAbort = () => {
    rejectAborted(abortError());
    controller.abort();
  };
  if (outer?.aborted) onOuterAbort();
  outer?.addEventListener("abort", onOuterAbort, { once: true });
  return { controller, aborted, release: () => outer?.removeEventListener("abort", onOuterAbort) };
}

/**
 * After `ms`, rejects `expired` with `error()` and aborts `controller`. It
 * rejects on its own: Expo's native fetch body ignores an abort until it completes.
 */
function expireAfter(ms: number, controller: AbortController, error: () => Error) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      // Rejecting first wins the race over whatever the abort rejects.
      reject(error());
      controller.abort();
    }, ms);
  });
  return { expired, clear: () => clearTimeout(timer) };
}

async function readJson<T>(r: ResponseLike): Promise<T> {
  if (!r.ok) throw await errorFrom(r);
  return parseJson<T>(await r.text());
}

export function parseJson<T>(text: string): T {
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError("this server answered, but not like llmman serve", 200, "protocol");
  }
}

export function abortError(): Error {
  const e = new Error("aborted");
  e.name = "AbortError";
  return e;
}
