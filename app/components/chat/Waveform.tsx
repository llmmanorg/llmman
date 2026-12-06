// The last couple of seconds of mic loudness as bars while dictating.
// Decoration only: the bar around it says "Recording" and the time.

import { StyleSheet, View } from "react-native";

import { useTheme } from "@/lib/theme";

const BARS = 24;

export function Waveform({ levels, height = 32 }: { levels: number[]; height?: number }) {
  const c = useTheme();
  const padded = [...Array(Math.max(0, BARS - levels.length)).fill(0), ...levels.slice(-BARS)];
  return (
    <View style={[styles.row, { height }]} accessible={false} importantForAccessibility="no-hide-descendants">
      {padded.map((v, i) => (
        <View
          key={i}
          style={[styles.bar, { height: 4 + Math.round(v * (height - 4)), backgroundColor: c.accent }]}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flex: 1, flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 3 },
  bar: { flex: 1, maxWidth: 6, borderRadius: 3 },
});
