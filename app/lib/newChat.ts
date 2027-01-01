// Tells the home screen (always a new chat) what kind to start: a link prompt, the temporary toggle.
// Not route params, so "New chat" can take back what the home screen was set up with.

import { createStore, useStore } from "@/lib/store";

export interface NewChatRequest {
  id: number;
  prompt?: string;
  send?: boolean;
  /** Start the chat with this assistant (its id), copying its prompt when the chat is made. */
  assistant?: string;
}

const requests = createStore<NewChatRequest>({ id: 0 });
let consumed = 0;
/** A plain New chat must replace a temporary chat or prompt on home. */
let homeCustom = false;

export function requestNewChat(request: Omit<NewChatRequest, "id"> = {}): void {
  requests.set({ ...request, id: requests.get().id + 1 });
}

export function requestPlainChat(): void {
  if (homeCustom) requestNewChat();
}

export function isPendingRequest(request: NewChatRequest): boolean {
  return request.id > consumed;
}

export function consumeRequest(request: NewChatRequest): void {
  consumed = Math.max(consumed, request.id);
}

export function setHomeCustom(custom: boolean): void {
  homeCustom = custom;
}

/** Used by tests: forget a pending request. */
export function __resetNewChat(): void {
  requests.set({ id: 0 });
  consumed = 0;
  homeCustom = false;
}

export const useNewChatRequest = (): NewChatRequest => useStore(requests);
