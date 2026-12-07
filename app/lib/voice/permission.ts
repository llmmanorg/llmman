// The microphone permission on a phone; once denied for good, only Settings can undo it.

import { getRecordingPermissionsAsync, requestRecordingPermissionsAsync } from "expo-audio";
import { Linking } from "react-native";

export type MicState = "granted" | "denied" | "undetermined" | "unsupported";

export interface MicStatus {
  state: MicState;
  canAskAgain: boolean;
  reason?: string;
}

const from = (p: { granted: boolean; canAskAgain: boolean }): MicStatus =>
  p.granted
    ? { state: "granted", canAskAgain: true }
    : { state: p.canAskAgain ? "undetermined" : "denied", canAskAgain: p.canAskAgain };

export async function getMicStatus(): Promise<MicStatus> {
  return from(await getRecordingPermissionsAsync());
}

export async function requestMic(): Promise<MicStatus> {
  const have = await getMicStatus();
  if (have.state === "granted" || !have.canAskAgain) return have;
  const asked = await requestRecordingPermissionsAsync();
  // Declined once on Android leaves `canAskAgain` true, but it is still a denial.
  return asked.granted
    ? { state: "granted", canAskAgain: true }
    : { state: "denied", canAskAgain: asked.canAskAgain };
}

export function openMicSettings(): void {
  void Linking.openSettings().catch(() => {});
}
