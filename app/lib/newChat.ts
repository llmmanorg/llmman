// Tells the home screen (always a new chat) what kind to start: a Gem, a link, the temporary toggle.
// Not route params, so "New chat" can take back a Gem the home screen was set up with.

import { router } from "expo-router";

import { createStore, useStore } from "@/lib/store";
import { endTemporary } from "@/lib/temporaryChat";

export interface NewChatRequest {
  id: number;
  gem?: string;
  prompt?: string;
  send?: boolean;
}

const requests = createStore<NewChatRequest>({ id: 0 });
let consumed = 0;
/** A plain New chat must replace a Gem, temporary chat or prompt on home. */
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

export const useNewChatRequest = (): NewChatRequest => useStore(requests);

export function startGemChat(gem: string): void {
  endTemporary();
  requestNewChat({ gem });
  router.navigate("/");
}
