// A message's image opened full size over the chat (issue #1112): a dark
// transparent backdrop, the image contained so nothing is cut off, and
// press-anywhere / Close / Escape / Android-back to close.

import { useEffect } from "react";
import { Image, Modal, Pressable, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { font, radius, spacing } from "@/lib/theme";

/** Shows `uri` full size while it is not null; `onClose` closes it. */
export function ImageViewer({ uri, onClose }: { uri: string | null; onClose: () => void }) {
  const insets = useSafeAreaInsets();
  // react-native-web's Modal closes on Escape's keyup. Take its keydown first,
  // so the drawer or sheet underneath does not close too.
  useEffect(() => {
    if (uri === null || typeof document === "undefined") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        onClose();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [uri, onClose]);
  return (
    <Modal visible={uri !== null} transparent onRequestClose={onClose}>
      <View style={styles.root}>
        <Pressable
          style={styles.fill}
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel="Close the image"
        >
          {uri !== null ? (
            <Image source={{ uri }} style={styles.image} resizeMode="contain" testID="image-viewer" />
          ) : null}
        </Pressable>
        <Pressable
          style={[styles.close, { top: insets.top + spacing.sm, right: spacing.lg }]}
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel="Close"
          hitSlop={12}
        >
          <Text style={styles.closeText}>Close</Text>
        </Pressable>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "rgba(0, 0, 0, 0.9)" },
  fill: { flex: 1, padding: spacing.lg, alignItems: "center", justifyContent: "center" },
  image: { width: "100%", height: "100%" },
  // A backdrop of its own: the image below may be white.
  close: {
    position: "absolute",
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
    borderRadius: radius.md,
    backgroundColor: "rgba(0, 0, 0, 0.6)",
  },
  closeText: { color: "#ffffff", fontSize: font.body, fontWeight: "600" },
});
