// One sign-in as plain state (useLoginSession.ts wraps it): start, follow a device or browser flow, cancel.
// The request's secret is sent and dropped; no state holds it.

import { ApiError, isAbort, type ApiClient } from "@/api/client";
import { explain } from "@/api/errors";
import {
  cancelLogin,
  loginFlow,
  startLogin,
  type LoginDone,
  type LoginRequest,
  type LoginStep,
} from "@/api/logins";

/** How often a pending flow is asked about. */
export const POLL_MS = 3000;
/** Failed polls in a row (the daemon unreachable for a while) before the sign-in is given up. */
const MAX_POLL_FAILURES = 5;

export type SessionState =
  | { phase: "idle" }
  | { phase: "starting"; method: string }
  | {
      phase: "pending";
      method: string;
      flow: string;
      step: LoginStep;
      /** When a device code runs out (ms since the epoch); null for a browser step. */
      expiresAt: number | null;
    }
  | { phase: "done"; method: string; result: LoginDone }
  | { phase: "failed"; method: string; message: string; detail?: string }
  | { phase: "cancelled"; method: string };

const IDLE: SessionState = { phase: "idle" };

export interface SessionOptions {
  /** Which server this is, for the words of an error. */
  server: { name?: string; url: string };
  now?: () => number;
}

export class LoginSession {
  private state: SessionState = IDLE;
  private readonly listeners = new Set<() => void>();
  private timer: ReturnType<typeof setTimeout> | undefined;
  private abort: AbortController | undefined;
  /** Bumps on every start, cancel and reset: an answer from an earlier one is dropped. */
  private epoch = 0;
  private disposed = false;

  constructor(
    private readonly client: ApiClient,
    private readonly providerId: string,
    private readonly opts: SessionOptions,
  ) {}

  getState = (): SessionState => this.state;

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private set(next: SessionState) {
    if (this.disposed) return;
    this.state = next;
    for (const l of this.listeners) l();
  }

  private now(): number {
    return (this.opts.now ?? Date.now)();
  }

  private fail(method: string, e: unknown) {
    const { title, detail } = explain(e, this.opts.server);
    this.set({ phase: "failed", method, message: title, ...(detail && detail !== title ? { detail } : {}) });
  }

  /** Ends `done` for a paste, `pending` (then followed) for a device or browser sign-in, or `failed`. */
  async start(request: LoginRequest & { method: string }): Promise<SessionState> {
    this.stopFollowing();
    const epoch = ++this.epoch;
    const { method } = request;
    this.set({ phase: "starting", method });
    const abort = (this.abort = new AbortController());
    try {
      const started = await startLogin(this.client, this.providerId, request, { signal: abort.signal });
      if (epoch !== this.epoch) return this.state;
      if (started.state === "done") {
        this.set({ phase: "done", method, result: started });
      } else {
        this.set({
          phase: "pending",
          method,
          flow: started.flow,
          step: started.step,
          expiresAt: expiry(started.step, this.now()),
        });
        this.schedule(epoch);
      }
    } catch (e) {
      if (epoch !== this.epoch || isAbort(e)) return this.state;
      this.fail(method, e);
    }
    return this.state;
  }

  /** Cancels a sign-in being followed: the daemon stops polling and closes its listener. */
  async cancel(): Promise<void> {
    const current = this.state;
    this.stopFollowing();
    this.epoch++;
    if (current.phase === "pending") {
      this.set({ phase: "cancelled", method: current.method });
      // Told to the daemon; if it cannot be reached the flow ends by itself.
      await cancelLogin(this.client, current.flow).catch(() => {});
    } else if (current.phase === "starting") {
      this.set({ phase: "cancelled", method: current.method });
    }
  }

  /** Back to the start (after an error or a cancel: Try again). */
  reset(): void {
    this.stopFollowing();
    this.epoch++;
    this.set(IDLE);
  }

  /** The screen is shown again (a development remount): `dispose` is undone. */
  attach(): void {
    this.disposed = false;
  }

  /** The screen is gone: a sign-in still waiting is cancelled, nothing else is kept. */
  dispose(): void {
    const current = this.state;
    this.stopFollowing();
    this.epoch++;
    if (current.phase === "pending") void cancelLogin(this.client, current.flow).catch(() => {});
    this.disposed = true;
    this.listeners.clear();
  }

  private stopFollowing() {
    clearTimeout(this.timer);
    this.timer = undefined;
    this.abort?.abort();
    this.abort = undefined;
  }

  private schedule(epoch: number, failures = 0) {
    this.timer = setTimeout(() => void this.poll(epoch, failures), POLL_MS);
  }

  private async poll(epoch: number, failures: number) {
    const current = this.state;
    if (epoch !== this.epoch || current.phase !== "pending") return;
    const abort = (this.abort = new AbortController());
    try {
      const status = await loginFlow(this.client, current.flow, { signal: abort.signal, timeoutMs: 10_000 });
      if (epoch !== this.epoch) return;
      switch (status.state) {
        case "pending":
          // The daemon's step is the truth: its countdown is what is left.
          if (status.step) {
            this.set({
              ...current,
              step: status.step,
              expiresAt: expiry(status.step, this.now()) ?? current.expiresAt,
            });
          }
          this.schedule(epoch);
          break;
        case "done":
          await this.finish(epoch, current.method);
          break;
        case "failed":
          this.set({
            phase: "failed",
            method: current.method,
            message: status.error || "The sign-in did not finish.",
          });
          break;
        case "cancelled":
          this.set({ phase: "cancelled", method: current.method });
          break;
      }
    } catch (e) {
      if (epoch !== this.epoch || isAbort(e)) return;
      const lost = e instanceof ApiError && e.kind === "http";
      // The flow is gone (a 404) or the key was refused: following it cannot help.
      if (lost || failures + 1 >= MAX_POLL_FAILURES) this.fail(current.method, e);
      else this.schedule(epoch, failures + 1);
    }
  }

  /** A flow that ended `done` holds no answer of its own: the provider's credential is the daemon's to say. */
  private async finish(epoch: number, method: string) {
    try {
      const info = await this.client.providerInfo(this.providerId);
      if (epoch !== this.epoch) return;
      this.set({
        phase: "done",
        method,
        result: {
          state: "done",
          id: this.providerId,
          method,
          credential: info.credential ?? null,
          key_usable: info.key_usable,
          key_env: info.key_env ?? null,
          env_override: false,
        },
      });
    } catch (e) {
      if (epoch === this.epoch) this.fail(method, e);
    }
  }
}

function expiry(step: LoginStep, now: number): number | null {
  return step.kind === "device" ? now + step.expires_in * 1000 : null;
}

/** Whole seconds from `now` until `expiresAt`, never below zero. */
export function secondsLeft(expiresAt: number, now: number): number {
  return Math.max(0, Math.ceil((expiresAt - now) / 1000));
}
