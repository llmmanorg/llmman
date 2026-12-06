// A sheet of actions, for more than the three buttons an Android alert holds.

import { Pressable, StyleSheet, Text } from "react-native";

import { Icon, type IconName } from "@/components/Icon";
import { Sheet } from "@/components/Sheet";
import { font, radius, spacing, useTheme } from "@/lib/theme";

export interface SheetAction {
  label: string;
  icon?: IconName;
  onPress: () => void;
  destructive?: boolean;
}

export function ActionSheet({
  visible,
  title,
  actions,
  onClose,
}: {
  visible: boolean;
  title?: string;
  actions: SheetAction[];
  onClose: () => void;
}) {
  const c = useTheme();
  return (
    <Sheet visible={visible} onClose={onClose} cardWidth={400}>
      {title ? (
        <Text style={[styles.title, { color: c.textMuted }]} accessibilityRole="header">
          {title}
        </Text>
      ) : null}
      {actions.map((a) => (
        <Pressable
          key={a.label}
          onPress={() => {
            onClose();
            a.onPress();
          }}
          accessibilityRole="button"
          accessibilityLabel={a.label}
          style={({ pressed }) => [styles.row, { backgroundColor: pressed ? c.surface : "transparent" }]}
        >
          {a.icon ? <Icon name={a.icon} color={a.destructive ? c.danger : c.text} size={22} /> : null}
          <Text style={{ color: a.destructive ? c.danger : c.text, fontSize: font.body }}>{a.label}</Text>
        </Pressable>
      ))}
    </Sheet>
  );
}

const styles = StyleSheet.create({
  title: {
    fontSize: font.small,
    fontWeight: "600",
    paddingHorizontal: spacing.sm,
    paddingBottom: spacing.xs,
  },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.sm,
    minHeight: 52,
    borderRadius: radius.lg,
  },
});
