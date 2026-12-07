// A message's text to select and copy part of, where the platform's own
// long press is taken by the message's menu.

import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { font, spacing, useTheme } from "@/lib/theme";

export function SelectTextSheet({ text, onClose }: { text: string | null; onClose: () => void }) {
  const c = useTheme();
  const insets = useSafeAreaInsets();
  return (
    <Modal visible={text !== null} animationType="slide" onRequestClose={onClose}>
      <View
        style={[
          styles.root,
          {
            backgroundColor: c.background,
            paddingTop: insets.top + spacing.sm,
            paddingBottom: insets.bottom,
          },
        ]}
      >
        <View style={styles.bar}>
          <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }} accessibilityRole="header">
            Select text
          </Text>
          <Pressable onPress={onClose} accessibilityRole="button" accessibilityLabel="Done" hitSlop={12}>
            <Text style={{ color: c.accent, fontSize: font.body, fontWeight: "600" }}>Done</Text>
          </Pressable>
        </View>
        <ScrollView contentContainerStyle={styles.body}>
          <Text
            selectable
            style={{ color: c.text, fontSize: font.body, lineHeight: Math.round(font.body * 1.5) }}
          >
            {text ?? ""}
          </Text>
        </ScrollView>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  bar: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", padding: spacing.lg },
  body: { padding: spacing.lg, paddingTop: 0 },
});
