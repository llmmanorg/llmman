// Opens a sign-in page in the browser; the Android WebView's window.open is unreliable after an await, so
// its bridge (MainActivity.kt) is used there.

import { Linking, Platform } from "react-native";

/** Only web addresses: whatever a daemon says a page is, nothing else is launched. */
export function isWebUrl(url: string): boolean {
  return /^https?:\/\/[^\s]+$/i.test(url);
}

export async function openUrl(url: string): Promise<boolean> {
  if (!isWebUrl(url)) return false;
  if (Platform.OS === "web") {
    const bridge = (globalThis as { LlmmanAndroid?: { openUrl?: (u: string) => void } }).LlmmanAndroid;
    if (bridge?.openUrl) {
      bridge.openUrl(url);
      return true;
    }
    const w = window.open(url, "_blank", "noopener,noreferrer");
    return !!w;
  }
  try {
    await Linking.openURL(url);
    return true;
  } catch {
    return false;
  }
}
