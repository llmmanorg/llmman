// Gems: saved assistants, kept on this device, not on a server.

import { router } from "expo-router";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { Button } from "@/components/ui";
import { confirmDelete } from "@/lib/alert";
import { duplicateGem, isEdited, removeGem, saveGems, useGems } from "@/lib/gems";
import { startGemChat } from "@/lib/newChat";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function Gems() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const { gems, store } = useGems();
  const premade = gems.filter((g) => g.premade);
  const mine = gems.filter((g) => !g.premade);

  const copy = (id: string) => {
    const dup = duplicateGem(store, id);
    if (!dup) return;
    void saveGems(dup.store).then(() => router.push({ pathname: "/gems/[id]", params: { id: dup.gem.id } }));
  };

  const remove = (id: string, name: string) =>
    confirmDelete(`Delete "${name}"?`, "Chats started with it keep their instructions.", () =>
      saveGems(removeGem(store, id)),
    );

  const card = (g: (typeof gems)[number]) => (
    <View key={g.id} style={[styles.card, { backgroundColor: c.surface, borderColor: c.border }]}>
      <Pressable
        onPress={() => startGemChat(g.id)}
        accessibilityRole="button"
        accessibilityLabel={`Chat with ${g.name}`}
        accessibilityHint={g.description}
        style={styles.main}
      >
        <View style={[styles.badge, { backgroundColor: c.background }]}>
          <Icon name={{ ios: "diamond", android: "diamond" }} color={c.accent} size={20} />
        </View>
        <View style={{ flex: 1, gap: 2 }}>
          <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }}>{g.name}</Text>
          <Text style={{ color: c.textMuted, fontSize: font.small + 1 }} numberOfLines={2}>
            {g.description || g.instructions}
          </Text>
        </View>
      </Pressable>
      <View style={styles.actions}>
        <Small label="Chat" onPress={() => startGemChat(g.id)} primary />
        <Small label="Edit" onPress={() => router.push({ pathname: "/gems/[id]", params: { id: g.id } })} />
        <Small label="Duplicate" onPress={() => copy(g.id)} />
        {g.premade ? null : <Small label="Delete" danger onPress={() => remove(g.id, g.name)} />}
        {g.premade && isEdited(store, g.id) ? (
          <Text style={{ color: c.textMuted, fontSize: font.small }}>Edited</Text>
        ) : null}
      </View>
    </View>
  );

  return (
    <ScrollView
      key={sizeKey}
      style={{ backgroundColor: c.background }}
      contentContainerStyle={[styles.content, readable]}
      contentInsetAdjustmentBehavior="automatic"
    >
      <Text style={[styles.lead, { color: c.textMuted }]}>
        A Gem is an assistant you set up once: instructions it always follows, and a model it likes. Chat with
        one and every message in that chat follows them. Gems live on this device and work with any model.
      </Text>
      <Button
        title="Create a Gem"
        onPress={() => router.push({ pathname: "/gems/[id]", params: { id: "new" } })}
        icon={<Icon name={{ ios: "plus", android: "add" }} color={c.onAccent} size={18} />}
      />
      {mine.length ? (
        <>
          <Text style={[styles.section, { color: c.textMuted }]} accessibilityRole="header">
            Your Gems
          </Text>
          {mine.map(card)}
        </>
      ) : null}
      <Text style={[styles.section, { color: c.textMuted }]} accessibilityRole="header">
        Premade Gems
      </Text>
      {premade.map(card)}
    </ScrollView>
  );
}

function Small({
  label,
  onPress,
  primary = false,
  danger = false,
}: {
  label: string;
  onPress: () => void;
  primary?: boolean;
  danger?: boolean;
}) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={label}
      hitSlop={6}
      style={({ pressed }) => [
        styles.small,
        {
          backgroundColor: primary ? c.accent : c.background,
          borderColor: c.border,
          opacity: pressed ? 0.6 : 1,
        },
      ]}
    >
      <Text
        style={{
          color: primary ? c.onAccent : danger ? c.danger : c.text,
          fontSize: font.small + 1,
          fontWeight: "600",
        }}
      >
        {label}
      </Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  lead: { fontSize: font.small + 1, lineHeight: 19 },
  section: { fontSize: font.small + 1, fontWeight: "600", marginTop: spacing.md },
  card: {
    borderRadius: radius.lg,
    borderWidth: StyleSheet.hairlineWidth,
    padding: spacing.md,
    gap: spacing.md,
  },
  main: { flexDirection: "row", gap: spacing.md, alignItems: "center" },
  badge: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center" },
  actions: { flexDirection: "row", gap: spacing.sm, flexWrap: "wrap", alignItems: "center" },
  small: {
    borderRadius: radius.pill,
    borderWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: spacing.md,
    paddingVertical: 6,
  },
});
