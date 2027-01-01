// A bottom sheet on a phone, a centred card on a wide web page.

import type { ReactNode } from "react";
import { Modal, Platform, Pressable, StyleSheet, useWindowDimensions, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { spacing, useTheme } from "@/lib/theme";

export function Sheet({
  visible,
  onClose,
  cardWidth,
  bottomExtra = 0,
  gap,
  children,
}: {
  visible: boolean;
  onClose: () => void;
  cardWidth: number;
  bottomExtra?: number;
  gap?: number;
  children: ReactNode;
}) {
  const c = useTheme();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const web = Platform.OS === "web";
  const card = web && width >= 600;
  return (
    <Modal visible={visible} transparent animationType={web ? "fade" : "slide"} onRequestClose={onClose}>
      <View style={[styles.backdrop, card && styles.centered]}>
        <Pressable
          style={styles.backdropClose}
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel="Close"
        />
        <Pressable
          onPress={() => {}}
          accessible={false}
          style={[
            styles.sheet,
            gap !== undefined && { gap },
            card && { width: cardWidth, maxWidth: "92%", borderRadius: 28 },
            {
              backgroundColor: c.background,
              paddingBottom: Math.max(insets.bottom, spacing.lg) + bottomExtra,
            },
          ]}
        >
          <View style={[styles.grip, { backgroundColor: c.border }]} />
          {children}
        </Pressable>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, backgroundColor: "rgba(0,0,0,0.35)", justifyContent: "flex-end" },
  backdropClose: { position: "absolute", top: 0, right: 0, bottom: 0, left: 0 },
  centered: { justifyContent: "center", alignItems: "center" },
  sheet: {
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
  },
  grip: { alignSelf: "center", width: 36, height: 4, borderRadius: 2, marginBottom: spacing.sm },
});
