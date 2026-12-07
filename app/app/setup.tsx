// Set up: first screen for a daemon with nothing to chat with; also reachable from Providers and the empty home chat.

import { router, Stack } from "expo-router";
import { useState } from "react";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { SafeAreaView } from "react-native-safe-area-context";

import { Icon } from "@/components/Icon";
import { openSignIn, ProviderList } from "@/components/providers/ProviderList";
import { Button } from "@/components/ui";
import { finishSetup } from "@/lib/firstRun";
import { PINNED_PROVIDERS, PROVIDER_HINTS } from "@/lib/providerLinks";
import { useServers } from "@/lib/ServersContext";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { whereLabel } from "@/lib/where";

const BLURBS: Record<(typeof PINNED_PROVIDERS)[number], string> = {
  anthropic: "Claude. Paste an API key, or use your Claude subscription.",
  openai: "GPT models. Paste an API key, or sign in another way.",
  google: "Paste a key from Google AI Studio to use Google's models.",
};

/** A small model for a first run on the device. */
export const SMALL_MODEL = "smollm2";

export default function Setup() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const { active } = useServers();
  const [more, setMore] = useState(false);
  const where = whereLabel(active);

  const home = (skipped: boolean) => {
    if (active) finishSetup(active.url, skipped);
    router.replace("/");
  };

  if (more) {
    return (
      <SafeAreaView
        key={sizeKey}
        style={{ flex: 1, backgroundColor: c.background }}
        edges={["top", "bottom"]}
      >
        <Stack.Screen options={{ headerShown: false, gestureEnabled: false }} />
        <View style={[styles.moreHead, readable]}>
          <Pressable
            onPress={() => setMore(false)}
            accessibilityRole="button"
            accessibilityLabel="Back to the choices"
            hitSlop={8}
            style={styles.back}
          >
            <Text style={{ color: c.accent, fontSize: font.body, fontWeight: "600" }}>Back</Text>
          </Pressable>
          <Text style={[styles.moreTitle, { color: c.text }]} accessibilityRole="header">
            More providers
          </Text>
        </View>
        <ProviderList
          then="chat"
          lead={`Pick one to sign in. What you sign in with is stored on ${where}, not on this device.`}
        />
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} edges={["top", "bottom"]}>
      <Stack.Screen options={{ headerShown: false, gestureEnabled: false }} />
      <ScrollView contentContainerStyle={[styles.content, readable]} keyboardShouldPersistTaps="handled">
        <View style={{ gap: spacing.xs }}>
          <Icon name={{ ios: "sparkles", android: "auto_awesome" }} color={c.accent} size={30} />
          <Text style={[styles.title, { color: c.text }]} accessibilityRole="header">
            Choose how to chat
          </Text>
          <Text style={[styles.lead, { color: c.textMuted }]}>
            Pick a provider and sign in. What you sign in with stays on {where}; this app never keeps it.
          </Text>
        </View>

        <View style={styles.cards}>
          {PINNED_PROVIDERS.map((id) => (
            <ChoiceCard
              key={id}
              title={PROVIDER_HINTS[id]!.label}
              body={BLURBS[id]}
              onPress={() => openSignIn({ id, name: PROVIDER_HINTS[id]!.label }, "chat")}
            />
          ))}
          <ChoiceCard
            title="More providers"
            body="OpenRouter, Mistral, DeepSeek, Groq and the rest of the catalogue, searchable."
            onPress={() => setMore(true)}
          />
          <ChoiceCard
            title="Run a model on this device"
            body={`Download a small model such as ${SMALL_MODEL} and chat without an account.`}
            onPress={() => router.navigate({ pathname: "/models", params: { q: SMALL_MODEL } })}
          />
        </View>

        <View style={styles.foot}>
          <Pressable
            onPress={() => router.push("/connect")}
            accessibilityRole="link"
            accessibilityLabel="Use another computer running llmman"
            hitSlop={8}
          >
            <Text style={{ color: c.textMuted, fontSize: font.small + 1, textDecorationLine: "underline" }}>
              Use another computer running llmman
            </Text>
          </Pressable>
          <Button title="Skip for now" kind="plain" onPress={() => home(true)} />
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

function ChoiceCard({ title, body, onPress }: { title: string; body: string; onPress(): void }) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={title}
      accessibilityHint={body}
      style={({ pressed }) => [
        styles.card,
        { backgroundColor: pressed ? c.surfaceAlt : c.surface, borderColor: c.border },
      ]}
    >
      <View style={{ flex: 1, gap: 4 }}>
        <Text style={{ color: c.text, fontSize: font.body + 3, fontWeight: "600" }}>{title}</Text>
        <Text style={{ color: c.textMuted, fontSize: font.small + 1, lineHeight: 20 }}>{body}</Text>
      </View>
      <Icon name={{ ios: "chevron.right", android: "chevron_right" }} color={c.textMuted} size={16} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.xl, gap: spacing.xl, flexGrow: 1 },
  title: { fontSize: 32, lineHeight: 38, fontWeight: "700", letterSpacing: -0.5 },
  lead: { fontSize: font.body, lineHeight: 23 },
  cards: { gap: spacing.md },
  card: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    minHeight: 84,
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: StyleSheet.hairlineWidth,
  },
  foot: { alignItems: "center", gap: spacing.xs, marginTop: spacing.md },
  moreHead: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.lg,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
  },
  back: { minHeight: 44, justifyContent: "center" },
  moreTitle: { fontSize: font.body + 5, fontWeight: "700" },
});
