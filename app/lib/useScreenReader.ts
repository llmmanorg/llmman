// Whether a screen reader (VoiceOver, TalkBack) is on. The chat shows extra
// buttons for actions that are otherwise behind a long press.

import { useEffect, useState } from "react";
import { AccessibilityInfo, Platform } from "react-native";

export function useScreenReader(): boolean {
  const [on, setOn] = useState(false);
  useEffect(() => {
    // The web has no long press menu, and isScreenReaderEnabled() always says yes there.
    if (Platform.OS === "web") return;
    let mounted = true;
    let changed = false;
    void AccessibilityInfo.isScreenReaderEnabled().then((enabled) => {
      // A change event may arrive while the initial query is in flight; its value is newer.
      if (mounted && !changed) setOn(enabled);
    });
    const sub = AccessibilityInfo.addEventListener("screenReaderChanged", (enabled) => {
      changed = true;
      if (mounted) setOn(enabled);
    });
    return () => {
      mounted = false;
      sub.remove();
    };
  }, []);
  return on;
}
