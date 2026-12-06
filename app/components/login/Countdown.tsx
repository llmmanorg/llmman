// "Waiting for approval" with the time a device code has left.

import { useEffect, useState } from "react";
import { StyleSheet, Text, View } from "react-native";

import { secondsLeft } from "@/lib/loginSession";
import { clock } from "@/lib/media";
import { font, spacing, useTheme } from "@/lib/theme";

export function useNow(active: boolean, everyMs = 1000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const tick = () => setNow(Date.now());
    // Once at once, for a clock that was not running until now.
    const first = setTimeout(tick, 0);
    const timer = setInterval(tick, everyMs);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
    };
  }, [active, everyMs]);
  return now;
}

export function Countdown({
  expiresAt,
  label = "Waiting for approval",
  now: given,
}: {
  /** Expiry (ms since the epoch); null shows no time limit. */
  expiresAt: number | null;
  label?: string;
  /** For a test: the time to count from. */
  now?: number;
}) {
  const c = useTheme();
  const ticking = useNow(given === undefined && expiresAt !== null);
  const now = given ?? ticking;
  const left = expiresAt === null ? null : secondsLeft(expiresAt, now);
  const out = left === 0;
  return (
    <View style={styles.row}>
      <Text
        style={{ color: out ? c.danger : c.textMuted, fontSize: font.small + 1 }}
        accessibilityLiveRegion="polite"
        testID="countdown-status"
      >
        {out ? "This code has expired" : label}
      </Text>
      {left !== null && !out ? (
        <Text
          style={{ color: c.text, fontSize: font.small + 1, fontVariant: ["tabular-nums"] }}
          accessibilityLabel={`${Math.floor(left / 60)} minutes ${left % 60} seconds left`}
          testID="countdown-time"
        >
          {clock(left * 1000)}
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: "row", alignItems: "center", gap: spacing.sm, flexWrap: "wrap" },
});
