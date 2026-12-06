// Above the prompt bar: whether Send asks the model now (Chat) or opens the
// New task form with the text as its prompt (Task).

import { Pressable, StyleSheet, Text, View } from "react-native";

import { font, radius, spacing, useTheme } from "@/lib/theme";

export type PromptMode = "chat" | "task";

const OPTIONS: { value: PromptMode; label: string }[] = [
  { value: "chat", label: "Chat" },
  { value: "task", label: "Task" },
];

export function ModeToggle({ value, onChange }: { value: PromptMode; onChange: (mode: PromptMode) => void }) {
  const c = useTheme();
  return (
    <View
      style={[styles.group, { backgroundColor: c.surfaceAlt }]}
      accessibilityRole="radiogroup"
      accessibilityLabel="Prompt mode"
    >
      {OPTIONS.map((o) => {
        const on = o.value === value;
        return (
          <Pressable
            key={o.value}
            onPress={() => onChange(o.value)}
            accessibilityRole="radio"
            accessibilityLabel={o.label}
            accessibilityState={{ checked: on, selected: on }}
            // The web does not turn accessibilityState into ARIA.
            aria-checked={on}
            hitSlop={{ top: 8, bottom: 8, left: 4, right: 4 }}
            style={({ pressed }) => [
              styles.option,
              on && [styles.on, { backgroundColor: c.background, shadowColor: "#000" }],
              { opacity: pressed && !on ? 0.6 : 1 },
            ]}
          >
            <Text style={[styles.label, { color: on ? c.text : c.textMuted }]}>{o.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  group: { flexDirection: "row", alignSelf: "center", borderRadius: radius.pill, padding: 3, gap: 2 },
  option: {
    alignItems: "center",
    justifyContent: "center",
    borderRadius: radius.pill,
    paddingHorizontal: spacing.lg,
    minHeight: 30,
    minWidth: 68,
  },
  on: { shadowOpacity: 0.08, shadowRadius: 3, shadowOffset: { width: 0, height: 1 }, elevation: 1 },
  label: { fontSize: font.small + 1, fontWeight: "600" },
});
