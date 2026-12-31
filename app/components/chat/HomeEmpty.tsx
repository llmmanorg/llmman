// What a new chat shows: the title, and with no model ways to set up or download one.

import { useState } from "react";
import { ScrollView, StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { Button } from "@/components/ui";
import { spacing, useTheme } from "@/lib/theme";

export function HomeEmpty({
  title,
  onAddProvider,
  onDownloadModel,
}: {
  title: string;
  /** With no model to chat with: opens Set up. */
  onAddProvider?: () => void;
  /** With no model to chat with: opens Models to download a small local model. */
  onDownloadModel?: () => void;
}) {
  const c = useTheme();
  // With the keyboard up or a short window only the greeting fits; the rest scrolls.
  const [height, setHeight] = useState<number | null>(null);
  const compact = height !== null && height < COMPACT_BELOW;
  return (
    <ScrollView
      style={styles.root}
      contentContainerStyle={[styles.content, compact && styles.contentCompact]}
      onLayout={(e) => setHeight(e.nativeEvent.layout.height)}
      keyboardShouldPersistTaps="handled"
      showsVerticalScrollIndicator={false}
    >
      <View style={styles.head}>
        {compact ? null : (
          <Icon name={{ ios: "sparkles", android: "auto_awesome" }} color={c.accent} size={30} />
        )}
        <Text
          style={[styles.title, compact && styles.titleCompact, { color: c.text }]}
          accessibilityRole="header"
        >
          {title}
        </Text>
        {onAddProvider || onDownloadModel ? (
          <View style={styles.actions}>
            {onAddProvider ? (
              <Button title="Add a provider" onPress={onAddProvider} style={styles.action} />
            ) : null}
            {onDownloadModel ? (
              <Button
                title="Download a model"
                kind="secondary"
                onPress={onDownloadModel}
                style={styles.action}
              />
            ) : null}
          </View>
        ) : null}
      </View>
    </ScrollView>
  );
}

/** Below this height (points) the icon goes and the title shrinks. */
const COMPACT_BELOW = 440;

const styles = StyleSheet.create({
  root: { flex: 1, width: "100%", maxWidth: 720, alignSelf: "center" },
  content: { flexGrow: 1, justifyContent: "center", gap: spacing.xl, paddingVertical: spacing.md },
  contentCompact: { gap: spacing.md },
  head: { gap: spacing.xs, paddingHorizontal: spacing.lg },
  title: { fontSize: 34, lineHeight: 40, fontWeight: "500", letterSpacing: -0.5 },
  titleCompact: { fontSize: 26, lineHeight: 32 },
  actions: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.sm,
    marginTop: spacing.md,
  },
  action: {
    maxWidth: "100%",
    paddingVertical: spacing.sm,
  },
});
