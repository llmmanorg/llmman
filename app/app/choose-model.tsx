// A model chooser outside a chat (task, voice settings); the list depends on what is chosen (chat, transcribe, speak).

import { router, Stack } from "expo-router";
import { useEffect, useMemo, useState } from "react";
import { ActivityIndicator, Pressable, SectionList, StyleSheet, Text, TextInput, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { remoteRef } from "@/api/client";
import { Icon } from "@/components/Icon";
import { ErrorBox } from "@/components/models/ErrorBox";
import { answerModelChoice, currentRequest } from "@/lib/modelChoice";
import { useModels, useProviderLists } from "@/lib/ModelsContext";
import {
  looksLikeSpeechModel,
  looksLikeTranscriptionModel,
  speechModels,
  transcriptionModels,
} from "@/lib/voice/models";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

type Row =
  | { kind: "auto"; label: string }
  | { kind: "local"; id: string }
  | { kind: "provider"; id: string; name: string; open: boolean; loading: boolean }
  | { kind: "error"; id: string; error: Error }
  | { kind: "hosted"; ref: string; model: string }
  | { kind: "typed"; ref: string };

export default function ChooseModel() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const insets = useSafeAreaInsets();
  const m = useModels();
  const [request] = useState(currentRequest);
  const [query, setQuery] = useState("");
  const { open, toggle, load } = useProviderLists();
  const q = query.trim().toLowerCase();

  // Closing without a pick still answers.
  useEffect(() => () => answerModelChoice(null), []);

  const filter = request?.filter ?? "chat";
  const matches = (...texts: string[]) => !q || texts.some((t) => t.toLowerCase().includes(q));
  const hostedOk = (id: string) =>
    filter === "chat" ||
    (filter === "transcribe" ? looksLikeTranscriptionModel(id) : looksLikeSpeechModel(id));

  const sections = useMemo(() => {
    const local =
      filter === "chat"
        ? m.local.filter((l) => !l.kinds.length)
        : filter === "transcribe"
          ? transcriptionModels(m.local)
          : speechModels(m.local);
    const rows: Row[] = [];
    if (request) rows.push({ kind: "auto", label: request.automatic });
    const out: { title: string; data: Row[] }[] = [{ title: "", data: rows }];
    const here: Row[] = local
      .filter((l) => matches(l.id, m.displayName(l.id)))
      .map((l) => ({ kind: "local", id: l.id }));
    if (here.length) out.push({ title: "On this computer", data: here });
    const hosted: Row[] = [];
    for (const p of m.providers) {
      const models = (p.models ?? []).filter((x) => hostedOk(x.id) && matches(remoteRef(p.id, x.id), x.id));
      const isOpen = open.has(p.id) || (!!q && models.length > 0);
      if (q && !models.length && !p.error && !p.name.toLowerCase().includes(q)) continue;
      hosted.push({ kind: "provider", id: p.id, name: p.name, open: isOpen, loading: !!p.loading });
      if (isOpen && p.error && !p.loading) hosted.push({ kind: "error", id: p.id, error: p.error });
      if (isOpen)
        for (const x of models) hosted.push({ kind: "hosted", ref: remoteRef(p.id, x.id), model: x.id });
    }
    if (hosted.length) out.push({ title: "Hosted", data: hosted });
    if (query.trim() && !/\s/.test(query.trim()))
      out.push({ title: "", data: [{ kind: "typed", ref: query.trim() }] });
    return out;
    // `matches` and `hostedOk` depend on the query and filter, already listed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [m.local, m.providers, q, open, filter, request, query]);

  const pick = (ref: string) => {
    answerModelChoice(ref);
    router.back();
  };

  const note =
    filter === "transcribe"
      ? "Speech models and chat models that take audio. Hosted: speech-to-text models of a provider."
      : filter === "speak"
        ? "Text-to-speech models on this computer or from a provider."
        : "";

  return (
    <View key={sizeKey} style={{ flex: 1, backgroundColor: c.background }}>
      <Stack.Screen options={{ title: request?.title ?? "Model" }} />
      <View style={[styles.head, { borderBottomColor: c.border }]}>
        <TextInput
          value={query}
          onChangeText={setQuery}
          placeholder="Filter, or type a model name"
          placeholderTextColor={c.textMuted}
          autoCapitalize="none"
          autoCorrect={false}
          accessibilityLabel="Filter models"
          style={[styles.search, readable, { color: c.text, backgroundColor: c.surface }]}
        />
        {note ? <Text style={[styles.note, { color: c.textMuted }]}>{note}</Text> : null}
      </View>
      <SectionList
        sections={sections}
        keyExtractor={(r, i) => (r.kind === "hosted" ? `h:${r.ref}` : `${r.kind}:${"id" in r ? r.id : i}`)}
        keyboardShouldPersistTaps="handled"
        stickySectionHeadersEnabled={false}
        contentContainerStyle={[readable, { paddingBottom: insets.bottom + spacing.lg }]}
        renderSectionHeader={({ section }) =>
          section.title ? (
            <Text style={[styles.section, { color: c.textMuted }]} accessibilityRole="header">
              {section.title}
            </Text>
          ) : null
        }
        renderItem={({ item }) => {
          if (item.kind === "error") {
            return (
              <View style={{ paddingHorizontal: spacing.lg, paddingBottom: spacing.sm }}>
                <ErrorBox error={item.error} onRetry={() => void load(item.id)} />
              </View>
            );
          }
          if (item.kind === "provider") {
            return (
              <Pressable
                onPress={() => toggle(item.id)}
                accessibilityRole="button"
                accessibilityState={{ expanded: item.open }}
                accessibilityLabel={item.name}
                style={styles.row}
              >
                <Text style={[styles.name, { color: c.text }]}>{item.name}</Text>
                {item.loading ? (
                  <ActivityIndicator size="small" />
                ) : (
                  <Icon
                    name={
                      item.open
                        ? { ios: "chevron.up", android: "expand_less" }
                        : { ios: "chevron.down", android: "expand_more" }
                    }
                    color={c.textMuted}
                    size={18}
                  />
                )}
              </Pressable>
            );
          }
          const ref = item.kind === "auto" ? "" : item.kind === "local" ? item.id : item.ref;
          const label =
            item.kind === "auto"
              ? item.label
              : item.kind === "typed"
                ? `Use "${item.ref}"`
                : item.kind === "local"
                  ? m.displayName(item.id)
                  : item.model;
          const chosen = request?.current === ref && item.kind !== "typed";
          return (
            <Pressable
              onPress={() => pick(ref)}
              accessibilityRole="button"
              accessibilityState={{ selected: chosen }}
              accessibilityLabel={label}
              style={({ pressed }) => [
                styles.row,
                item.kind === "hosted" && styles.indent,
                { backgroundColor: pressed ? c.surface : "transparent" },
              ]}
            >
              <Text style={[styles.name, { color: c.text }]} numberOfLines={2}>
                {label}
              </Text>
              {chosen ? (
                <Icon name={{ ios: "checkmark", android: "check" }} color={c.accent} size={18} />
              ) : null}
            </Pressable>
          );
        }}
        ListEmptyComponent={<ActivityIndicator style={{ marginTop: spacing.xl }} animating={m.loading} />}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  head: { padding: spacing.md, gap: spacing.xs, borderBottomWidth: StyleSheet.hairlineWidth },
  search: { height: 40, borderRadius: radius.pill, paddingHorizontal: spacing.lg, fontSize: font.body - 1 },
  note: { fontSize: font.small, paddingHorizontal: spacing.xs },
  section: {
    fontSize: font.small,
    fontWeight: "600",
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.lg,
    paddingBottom: spacing.xs,
  },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    minHeight: 48,
  },
  indent: { paddingLeft: spacing.xl + spacing.lg },
  name: { flex: 1, fontSize: font.body },
});
