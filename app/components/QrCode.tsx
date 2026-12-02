// A QR code drawn with plain views: dark modules on white, with the quiet
// zone, in either theme, so any camera reads it.

import { useMemo } from "react";
import { View } from "react-native";

import { QUIET, qrRuns } from "@/lib/qr";

export function QrCode({ value, size, label }: { value: string; size: number; label: string }) {
  const qr = useMemo(() => qrRuns(value), [value]);
  // Whole pixels per module keep the edges crisp; the remainder becomes margin.
  const cell = Math.max(1, Math.floor(size / qr.size));
  const side = cell * qr.size;
  return (
    <View
      accessible
      accessibilityRole="image"
      accessibilityLabel={label}
      style={{ width: side, height: side, backgroundColor: "#fff", borderRadius: 8 }}
    >
      {qr.rows.map((runs, y) =>
        runs.map(([x, len]) => (
          <View
            key={`${y}:${x}`}
            style={{
              position: "absolute",
              left: x * cell,
              top: (y + QUIET) * cell,
              width: len * cell,
              height: cell,
              backgroundColor: "#000",
            }}
          />
        )),
      )}
    </View>
  );
}
