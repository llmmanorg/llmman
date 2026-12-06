// Provider sign-in through the daemon (docs/api.md). Secrets go out in a POST body; nothing here keeps them.

import {
  errorFrom,
  parseJson,
  type ApiClient,
  type Credential,
  type RequestOptions,
  type ResponseLike,
} from "@/api/client";

export type { Credential };

export type LoginKind = "secret" | "device" | "browser" | "local";

export interface LoginInput {
  field: "token" | "file" | "command" | "param";
  name: string;
  label: string;
  required: boolean;
}

export interface LoginMethod {
  name: string;
  summary: string;
  kind: LoginKind;
  default: boolean;
  advanced: boolean;
  inputs: LoginInput[];
  /** Why this client cannot use it, e.g. a browser sign-in from another computer. */
  unavailable?: string;
}

export interface LoginMethods {
  id: string;
  loopback: boolean;
  methods: LoginMethod[];
}

/** `expires_in` is seconds. */
export type LoginStep =
  { kind: "device"; user_code: string; url: string; expires_in: number } | { kind: "browser"; url: string };

export interface LoginDone {
  state: "done";
  id: string;
  method?: string;
  credential?: Credential | null;
  key_usable: boolean;
  key_env?: string | null;
  /** The provider's env variable wins over a stored login. */
  env_override: boolean;
}

export interface LoginPending {
  state: "pending";
  id: string;
  method?: string;
  flow: string;
  step: LoginStep;
}

export type LoginStart = LoginDone | LoginPending;

export type FlowState = "pending" | "done" | "failed" | "cancelled";

export interface FlowStatus {
  flow: string;
  id: string;
  state: FlowState;
  step?: LoginStep;
  error?: string;
}

export interface LoginRequest {
  method?: string;
  token?: string;
  command?: string;
  file?: string;
  params?: Record<string, string>;
}

export interface SignOutResult {
  id: string;
  removed: boolean;
  credential?: Credential | null;
  key_usable: boolean;
  key_env?: string | null;
  env_override: boolean;
  /** `llmman.conf` still holds a key set by the older key route. */
  config_key: boolean;
}

const loginPath = (id: string) => `llmman/providers/${encodeURIComponent(id)}/login`;
const flowPath = (flow: string) => `llmman/logins/${encodeURIComponent(flow)}`;

async function read<T>(r: ResponseLike): Promise<T> {
  if (!r.ok) throw await errorFrom(r);
  return parseJson<T>(await r.text());
}

/** `GET /llmman/providers/:id/login`, default method first. */
export async function loginMethods(
  client: ApiClient,
  id: string,
  opts?: RequestOptions,
): Promise<LoginMethods> {
  const body = await client.getJson<Partial<LoginMethods>>(loginPath(id), opts);
  return { id, loopback: !!body.loopback, methods: body.methods ?? [] };
}

/** A paste finishes in the call (`done`); device and browser sign-ins answer `pending` with a flow for `loginFlow`. */
export async function startLogin(
  client: ApiClient,
  id: string,
  request: LoginRequest,
  opts?: RequestOptions,
): Promise<LoginStart> {
  const r = await client.request(
    loginPath(id),
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
    },
    opts,
  );
  return read<LoginStart>(r);
}

export async function loginFlow(client: ApiClient, flow: string, opts?: RequestOptions): Promise<FlowStatus> {
  return client.getJson<FlowStatus>(flowPath(flow), opts);
}

export async function cancelLogin(
  client: ApiClient,
  flow: string,
  opts?: RequestOptions,
): Promise<FlowStatus> {
  return read<FlowStatus>(await client.request(flowPath(flow), { method: "DELETE" }, opts));
}

/** Like `llmman logout --provider`. */
export async function signOut(client: ApiClient, id: string, opts?: RequestOptions): Promise<SignOutResult> {
  return read<SignOutResult>(await client.request(loginPath(id), { method: "DELETE" }, opts));
}
