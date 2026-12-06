// What a new chat shows: greeting, prompt cards and the Gems row.

import { router } from "expo-router";
import { useState } from "react";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { Icon, type IconName } from "@/components/Icon";
import type { Gem } from "@/lib/gems";
import { font, radius, spacing, useTheme } from "@/lib/theme";

export interface Suggestion {
  label: string;
  prompt: string;
  icon: IconName;
}

export const SUGGESTIONS: Suggestion[] = [
  { label: "Help me write", prompt: "Help me write ", icon: { ios: "square.and.pencil", android: "edit" } },
  {
    label: "Explain simply",
    prompt: "Explain in simple terms: ",
    icon: { ios: "lightbulb", android: "lightbulb" },
  },
  { label: "Plan a trip", prompt: "Plan a trip to ", icon: { ios: "airplane", android: "flight_takeoff" } },
  { label: "Brainstorm", prompt: "Brainstorm ideas for ", icon: { ios: "bolt", android: "bolt" } },
  {
    label: "Summarize a document",
    prompt: "Summarize this document in a few points:\n",
    icon: { ios: "doc.text", android: "summarize" },
  },
  {
    label: "Debug code",
    prompt: "Help me find the bug in this code:\n",
    icon: { ios: "ladybug", android: "bug_report" },
  },
];

/** "Hello, Ricky", or "Hello" without a name. */
export function hello(name: string): string {
  return name.trim() ? `Hello, ${name.trim()}` : "Hello";
}

export function HomeEmpty({
  title,
  subtitle,
  cards,
  onCard,
  gems,
  onGem,
  onAddProvider,
}: {
  title: string;
  subtitle: string;
  cards: { label: string; prompt: string; icon?: IconName }[];
  onCard: (prompt: string) => void;
  gems?: Gem[];
  onGem?: (gem: Gem) => void;
  /** With no model to chat with: opens Set up. */
  onAddProvider?: () => void;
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
        {subtitle ? (
          <Text style={[styles.subtitle, compact && styles.subtitleCompact, { color: c.textMuted }]}>
            {subtitle}
          </Text>
        ) : null}
        {onAddProvider ? (
          <Pressable
            onPress={onAddProvider}
            accessibilityRole="button"
            accessibilityLabel="Add a provider"
            style={({ pressed }) => [
              styles.addProvider,
              { backgroundColor: c.accent, opacity: pressed ? 0.75 : 1 },
            ]}
          >
            <Text style={{ color: c.onAccent, fontSize: font.body, fontWeight: "600" }}>Add a provider</Text>
          </Pressable>
        ) : null}
      </View>
      {compact ? null : (
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.cards}
          keyboardShouldPersistTaps="handled"
          style={styles.strip}
        >
          {cards.map((s) => (
            <Pressable
              key={s.label}
              onPress={() => onCard(s.prompt)}
              accessibilityRole="button"
              accessibilityLabel={s.label}
              style={({ pressed }) => [
                styles.card,
                { backgroundColor: pressed ? c.surfaceAlt : c.surface, borderColor: c.border },
              ]}
            >
              <Text style={{ color: c.text, fontSize: font.small + 1, lineHeight: 19, flexShrink: 1 }}>
                {s.label}
              </Text>
              {s.icon ? <Icon name={s.icon} color={c.accent} size={20} /> : null}
            </Pressable>
          ))}
        </ScrollView>
      )}
      {!compact && gems?.length ? (
        <View style={styles.gems}>
          <View style={styles.gemsHead}>
            <Text
              style={{ color: c.textMuted, fontSize: font.small, fontWeight: "600" }}
              accessibilityRole="header"
            >
              Gems
            </Text>
            <Pressable
              onPress={() => router.navigate("/gems")}
              accessibilityRole="button"
              accessibilityLabel="Manage Gems"
              hitSlop={8}
            >
              <Text style={{ color: c.accent, fontSize: font.small, fontWeight: "600" }}>Manage</Text>
            </Pressable>
          </View>
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            contentContainerStyle={styles.gemChips}
            keyboardShouldPersistTaps="handled"
          >
            {gems.map((g) => (
              <Pressable
                key={g.id}
                onPress={() => onGem?.(g)}
                accessibilityRole="button"
                accessibilityLabel={`${g.name}, Gem`}
                accessibilityHint={g.description}
                style={({ pressed }) => [
                  styles.gem,
                  { borderColor: c.border, backgroundColor: pressed ? c.surface : c.background },
                ]}
              >
                <Icon name={{ ios: "diamond", android: "diamond" }} color={c.accent} size={16} />
                <Text style={{ color: c.text, fontSize: font.small + 1 }}>{g.name}</Text>
              </Pressable>
            ))}
          </ScrollView>
        </View>
      ) : null}
    </ScrollView>
  );
}

/** Below this height (points) the cards and Gems row make way for the greeting. */
const COMPACT_BELOW = 440;

const styles = StyleSheet.create({
  root: { flex: 1, width: "100%", maxWidth: 720, alignSelf: "center" },
  content: { flexGrow: 1, justifyContent: "center", gap: spacing.xl, paddingVertical: spacing.md },
  contentCompact: { gap: spacing.md },
  head: { gap: spacing.xs, paddingHorizontal: spacing.lg },
  title: { fontSize: 34, lineHeight: 40, fontWeight: "500", letterSpacing: -0.5 },
  titleCompact: { fontSize: 26, lineHeight: 32 },
  subtitle: { fontSize: 24, lineHeight: 30, fontWeight: "400" },
  subtitleCompact: { fontSize: 18, lineHeight: 24 },
  addProvider: {
    alignSelf: "flex-start",
    minHeight: 48,
    marginTop: spacing.md,
    paddingHorizontal: spacing.xl,
    borderRadius: radius.md,
    alignItems: "center",
    justifyContent: "center",
  },
  strip: { flexGrow: 0 },
  cards: { gap: spacing.sm, paddingHorizontal: spacing.lg },
  card: {
    width: 148,
    height: 112,
    padding: spacing.md,
    borderRadius: radius.lg,
    borderWidth: StyleSheet.hairlineWidth,
    justifyContent: "space-between",
  },
  gems: { gap: spacing.sm },
  gemsHead: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: spacing.lg,
  },
  gemChips: { gap: spacing.sm, paddingHorizontal: spacing.lg },
  gem: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs + 2,
    paddingHorizontal: spacing.md,
    height: 40,
    borderRadius: radius.pill,
    borderWidth: StyleSheet.hairlineWidth,
  },
});
