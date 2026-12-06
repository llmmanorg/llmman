// `chooseModel` opens the chooser (app/choose-model.tsx): resolves with the ref, "" for automatic, null if closed.

import { router } from "expo-router";

/** Which models the chooser lists. */
export type ModelFilter = "chat" | "transcribe" | "speak";

export interface ModelChoiceRequest {
  filter: ModelFilter;
  /** The ref now chosen, "" for automatic. */
  current: string;
  /** What "" means here: "Current model", "Automatic", "Device voice". */
  automatic: string;
  title: string;
}

let pending: (ModelChoiceRequest & { resolve: (ref: string | null) => void }) | null = null;

export function chooseModel(request: ModelChoiceRequest): Promise<string | null> {
  pending?.resolve(null);
  return new Promise((resolve) => {
    pending = { ...request, resolve };
    router.push("/choose-model");
  });
}

export function currentRequest(): ModelChoiceRequest | null {
  return pending;
}

/** The chooser's answer; it can only answer once. */
export function answerModelChoice(ref: string | null): void {
  const p = pending;
  pending = null;
  p?.resolve(ref);
}
