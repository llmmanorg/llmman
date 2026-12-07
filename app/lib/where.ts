// Names where "the computer running llmman" is: this phone (the Android app's own daemon), this computer, or the server's name.

import { Platform } from "react-native";

import { isLoopbackUrl } from "@/api/pairing";
import { hostLabel } from "@/api/serverUrl";

function onPhone(): boolean {
  if (Platform.OS === "android" || Platform.OS === "ios") return true;
  const ua = typeof navigator === "undefined" ? "" : navigator.userAgent;
  return /Android|iPhone|iPad/i.test(ua);
}

export function whereLabel(server: { name?: string; url: string } | null | undefined): string {
  if (!server) return "the computer running llmman";
  if (isLoopbackUrl(server.url)) return onPhone() ? "this phone" : "this computer";
  return server.name || hostLabel(server.url);
}
