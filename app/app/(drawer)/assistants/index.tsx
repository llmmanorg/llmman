// Assistants: local profiles with a name, instructions, notes and a model. A chat started from one copies its instructions and notes into the chat's system prompt.

import { router } from "expo-router";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { Button } from "@/components/ui";
import { confirmDelete } from "@/lib/alert";
import type { Assistant } from "@/lib/assistants/types";
import { loadAssistants, updateAssistants, useAssistantsState } from "@/lib/assistants/store";
import { useModels } from "@/lib/ModelsContext";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { useOpenAssistantChat } from "@/lib/useOpenAssistantChat";

export default function Assistants() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const { status, list: assistants, error } = useAssistantsState();
  const models = useModels();
  const openAssistantChat = useOpenAssistantChat();

  const remove = (assistant: Assistant) =>
    confirmDelete(`Delete "${assistant.name}"?`, "Its past chats stay in your conversations.", () =>
      updateAssistants((list) => list.filter((a) => a.id !== assistant.id)),
    );

  return (
    <ScrollView
      key={sizeKey}
      style={{ backgroundColor: c.background }}
      contentContainerStyle={[styles.content, readable]}
      contentInsetAdjustmentBehavior="automatic"
    >
      <Text style={[styles.lead, { color: c.textMuted }]}>
        Assistants are stored on this device. A chat started with one copies its instructions and notes into
        the chat&apos;s system prompt.
      </Text>
      <Button
        title="New assistant"
        onPress={() => router.push({ pathname: "/assistants/[id]", params: { id: "new" } })}
        icon={<Icon name={{ ios: "plus", android: "add" }} color={c.onAccent} size={18} />}
      />
      {status === "loading" ? (
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>Loading assistants…</Text>
      ) : status === "error" ? (
        <View style={{ gap: spacing.sm }}>
          <Text style={{ color: c.danger, fontSize: font.small + 1 }} accessibilityRole="alert">
            Couldn&apos;t load assistants. {error ?? "Storage unavailable."}
          </Text>
          <Button title="Try again" kind="secondary" onPress={() => void loadAssistants().catch(() => {})} />
        </View>
      ) : assistants.length === 0 ? (
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>
          No assistants yet. An assistant keeps standing instructions, notes and a model in one place, so a
          new chat can start with them already in the system prompt.
        </Text>
      ) : null}
      {(status === "ready" ? assistants : []).map((a) => {
        const notes = a.notes.trim().length;
        const instructions = a.instructions.trim();
        return (
          <View key={a.id} style={[styles.card, { backgroundColor: c.surface, borderColor: c.border }]}>
            <Pressable
              onPress={() => router.push({ pathname: "/assistants/[id]", params: { id: a.id } })}
              accessibilityRole="button"
              accessibilityLabel={`Edit ${a.name}`}
              style={{ gap: 2 }}
            >
              <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }}>{a.name}</Text>
              <Text style={{ color: c.textMuted, fontSize: font.small + 1 }} numberOfLines={2}>
                {instructions || "No instructions yet"}
              </Text>
            </Pressable>
            <Text style={{ color: c.text, fontSize: font.small + 1 }}>
              {models.displayName(a.model)} ·{" "}
              {notes ? `${notes} character${notes === 1 ? "" : "s"} of notes` : "No notes"}
            </Text>
            <View style={styles.actions}>
              <Button
                title="New chat"
                kind="secondary"
                onPress={() => openAssistantChat(a)}
                style={styles.action}
              />
              <Button
                title="Edit"
                kind="plain"
                onPress={() => router.push({ pathname: "/assistants/[id]", params: { id: a.id } })}
                style={styles.action}
              />
              <Button title="Delete" kind="plain" onPress={() => remove(a)} style={styles.action} />
            </View>
          </View>
        );
      })}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  lead: { fontSize: font.small + 1, lineHeight: 19 },
  card: {
    borderRadius: radius.lg,
    borderWidth: StyleSheet.hairlineWidth,
    padding: spacing.md,
    gap: spacing.xs + 2,
  },
  actions: { flexDirection: "row", flexWrap: "wrap", gap: spacing.xs, marginTop: spacing.xs },
  action: { paddingHorizontal: spacing.md, minHeight: 40 },
});
