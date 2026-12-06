// The microphone in a browser: getUserMedia needs a secure context (https or localhost).

import type { MicState, MicStatus } from "@/lib/voice/permission";

export type { MicState, MicStatus };

function unsupported(): MicStatus | null {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
    return {
      state: "unsupported",
      canAskAgain: false,
      reason: window.isSecureContext
        ? "This browser cannot record audio."
        : "The microphone needs a secure page. Open llmman at localhost or over https.",
    };
  }
  return null;
}

export async function getMicStatus(): Promise<MicStatus> {
  const no = unsupported();
  if (no) return no;
  try {
    const { state } = await navigator.permissions.query({ name: "microphone" as PermissionName });
    if (state === "granted") return { state: "granted", canAskAgain: true };
    if (state === "denied") return { state: "denied", canAskAgain: false };
  } catch {
    // Safari and Firefox do not report it.
  }
  return { state: "undetermined", canAskAgain: true };
}

export async function requestMic(): Promise<MicStatus> {
  const no = unsupported();
  if (no) return no;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((t) => t.stop());
    return { state: "granted", canAskAgain: true };
  } catch {
    return { state: "denied", canAskAgain: false };
  }
}

// A browser has no settings screen to open.
export function openMicSettings(): void {}
