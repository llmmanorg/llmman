// The computer's hosted providers, searchable; rows show what the daemon holds and offer Sign in/out.
// Used by Providers and the Set up screen's "More providers".

import { router, useFocusEffect } from "expo-router";
import { useCallback, useMemo, useState } from "react";
import { Platform, Pressable, SectionList, StyleSheet, Text, TextInput, View } from "react-native";

import type { Provider } from "@/api/client";
import { explain } from "@/api/errors";
import { confirmSignOut } from "@/lib/signOut";
import { Icon } from "@/components/Icon";
import { Notice } from "@/components/ui";
import { credentialLine } from "@/lib/credentialText";
import { useModels } from "@/lib/ModelsContext";
import { providerLabel } from "@/lib/providerLinks";
import { providerSections } from "@/lib/providerGroups";
import { useServers } from "@/lib/ServersContext";
import { whereLabel } from "@/lib/where";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

/** Opens a provider's sign-in screen; `then` says where success goes (`chat`: a new chat with its model). */
export function openSignIn(p: Pick<Provider, "id" | "name" | "key_env">, then?: "chat") {
  router.push({
    pathname: "/provider-key",
    params: {
      id: p.id,
      name: providerLabel(p.id, p.name),
      env: p.key_env ?? "",
      ...(then ? { then } : {}),
    },
  });
}

export function ProviderList({
  then,
  lead,
  showSetup = false,
}: {
  then?: "chat";
  lead?: string;
  showSetup?: boolean;
}) {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const { client, active } = useServers();
  const models = useModels();
  const [list, setList] = useState<Provider[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  const load = useCallback(
    async (signal?: AbortSignal) => {
      if (!client || !active) return;
      try {
        const l = await client.listProviders({ signal });
        setList(l);
        setError(null);
      } catch (e) {
        if (!signal?.aborted) setError(explain(e, active).title);
      }
    },
    [client, active],
  );

  // Fetched again whenever the screen comes back into view (after a sign-in).
  useFocusEffect(
    useCallback(() => {
      const abort = new AbortController();
      void load(abort.signal);
      return () => abort.abort();
    }, [load]),
  );

  const sections = useMemo(() => providerSections(list ?? [], query), [list, query]);
  const computer = whereLabel(active);

  const signOut = (p: Provider) =>
    confirmSignOut({
      client,
      active,
      id: p.id,
      label: providerLabel(p.id, p.name),
      where: computer,
      onSignedOut: () => {
        void models.refresh();
        void load();
      },
    });

  return (
    <SectionList
      key={sizeKey}
      sections={sections}
      stickySectionHeadersEnabled={false}
      keyExtractor={(p) => p.id}
      renderSectionHeader={({ section }) => (
        <Text style={[styles.section, { color: c.textMuted }]} accessibilityRole="header">
          {section.title}
        </Text>
      )}
      contentInsetAdjustmentBehavior="automatic"
      keyboardShouldPersistTaps="handled"
      contentContainerStyle={[styles.content, readable]}
      style={{ backgroundColor: c.background }}
      ListHeaderComponent={
        <View style={styles.head}>
          <Text style={[styles.lead, { color: c.textMuted }]}>
            {lead ??
              `Chat with hosted models through ${computer}. What you sign in with is stored on ${computer}, not on this device, and requests go from there.`}
          </Text>
          {showSetup ? (
            <Pressable
              onPress={() => router.push("/setup")}
              accessibilityRole="link"
              accessibilityLabel="Open Set up"
              hitSlop={8}
            >
              <Text style={{ color: c.accent, fontSize: font.small + 1, fontWeight: "600" }}>
                Open Set up
              </Text>
            </Pressable>
          ) : null}
          <TextInput
            value={query}
            onChangeText={setQuery}
            placeholder="Search providers"
            placeholderTextColor={c.textMuted}
            autoCapitalize="none"
            autoCorrect={false}
            clearButtonMode="while-editing"
            accessibilityLabel="Search providers"
            style={[styles.search, { color: c.text, backgroundColor: c.surface }]}
          />
          {error ? (
            <Notice tone="error" title="Couldn't list providers">
              {error}
            </Notice>
          ) : null}
        </View>
      }
      ItemSeparatorComponent={() => <View style={[styles.sep, { backgroundColor: c.border }]} />}
      renderItem={({ item }) => {
        const line = credentialLine(item);
        const name = providerLabel(item.id, item.name);
        const dot = line.tone === "ok" ? c.success : line.tone === "warn" ? c.warning : undefined;
        return (
          <View style={styles.rowWrap}>
            <Pressable
              onPress={() => openSignIn(item, then)}
              accessibilityRole="button"
              accessibilityLabel={`${name}, ${line.text}`}
              accessibilityHint={line.signedIn ? "Sign in again or sign out" : "Sign in"}
              style={({ pressed }) => [styles.row, { opacity: pressed ? 0.6 : 1 }]}
            >
              <View style={{ flex: 1, gap: 2 }}>
                <Text style={{ color: c.text, fontSize: font.body }} numberOfLines={1}>
                  {name}
                </Text>
                <View style={styles.status}>
                  {/* A ring for no credential: a grey dot is lost on a dark background. */}
                  <View
                    style={[
                      styles.dot,
                      dot ? { backgroundColor: dot } : { borderWidth: 1, borderColor: c.textMuted },
                    ]}
                  />
                  <Text style={{ color: c.textMuted, fontSize: font.small }}>
                    {line.text}
                    {item.models ? ` · ${item.models} models` : ""}
                  </Text>
                </View>
              </View>
              <Icon name={{ ios: "chevron.right", android: "chevron_right" }} color={c.textMuted} size={14} />
            </Pressable>
            {line.signedIn ? (
              <View style={styles.actions}>
                <Pressable
                  onPress={() => openSignIn(item, then)}
                  accessibilityRole="button"
                  accessibilityLabel={`Sign in again to ${name}`}
                  hitSlop={8}
                >
                  <Text style={{ color: c.accent, fontSize: font.small + 1, fontWeight: "600" }}>
                    Sign in again
                  </Text>
                </Pressable>
                <Pressable
                  onPress={() => signOut(item)}
                  accessibilityRole="button"
                  accessibilityLabel={`Sign out of ${name}`}
                  hitSlop={8}
                >
                  <Text style={{ color: c.danger, fontSize: font.small + 1, fontWeight: "600" }}>
                    Sign out
                  </Text>
                </Pressable>
              </View>
            ) : null}
          </View>
        );
      }}
      ListEmptyComponent={
        list && !sections.length ? (
          <Text style={[styles.lead, { color: c.textMuted, paddingHorizontal: spacing.lg }]}>
            No provider matches.
          </Text>
        ) : undefined
      }
    />
  );
}

const styles = StyleSheet.create({
  section: {
    fontSize: font.small + 1,
    fontWeight: "600",
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.lg,
    paddingBottom: spacing.xs,
  },
  content: { paddingBottom: spacing.xl },
  head: { padding: spacing.lg, gap: spacing.md },
  lead: { fontSize: font.small + 1, lineHeight: 20 },
  search: {
    minHeight: 40,
    borderRadius: radius.md,
    paddingHorizontal: spacing.md,
    fontSize: font.body,
    ...(Platform.OS === "web" ? { outlineWidth: 0 } : {}),
  },
  rowWrap: { paddingBottom: spacing.xs },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.lg,
    minHeight: 56,
  },
  actions: {
    flexDirection: "row",
    gap: spacing.xl,
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.sm,
  },
  status: { flexDirection: "row", alignItems: "center", gap: 6 },
  dot: { width: 8, height: 8, borderRadius: 4 },
  sep: { height: StyleSheet.hairlineWidth, marginLeft: spacing.lg },
});
