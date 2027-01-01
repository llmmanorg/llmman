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
    void AccessibilityInfo.isScreenReaderEnabled().then((enabled) => {
      if (mounted) setOn(enabled);
    });
    const sub = AccessibilityInfo.addEventListener("screenReaderChanged", setOn);
    return () => {
      mounted = false;
      sub.remove();
    };
  }, []);
  return on;
}
