// Live: hands-free talk (lib/voice/useLive.ts) in the chat it was opened from, or a new one via llmman://live.

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useKeepAwake } from "expo-keep-awake";
import { useEffect, useState } from "react";
import { AppState, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { Icon, type IconName } from "@/components/Icon";
import { Orb } from "@/components/live/Orb";
import { Button } from "@/components/ui";
import { getConversationState, openConversation, useConversation } from "@/lib/chatStore";
import { newConversation } from "@/lib/conversations";
import { useModels } from "@/lib/ModelsContext";
import { useServers } from "@/lib/ServersContext";
import { stopReading } from "@/lib/voice/readAloud";
import { speechText } from "@/lib/voice/speech";
import { useLive, type Live as LiveApi, type LivePhase } from "@/lib/voice/useLive";
import { font, radius, spacing, useTheme } from "@/lib/theme";

const STATUS: Record<LivePhase, string> = {
  starting: "Getting ready…",
  listening: "Listening",
  thinking: "Thinking…",
  speaking: "Speaking",
  replying: "Writing",
  idle: "Paused",
  muted: "Muted",
  error: "Something went wrong",
};

export default function LiveScreen() {
  const { conversation } = useLocalSearchParams<{ conversation?: string }>();
  const { active } = useServers();
  const { selected } = useModels();
  const [id, setId] = useState<string | null>(conversation ?? null);
  useEffect(() => {
    if (id || !active || !selected) return;
    const fresh = newConversation(active.url, selected, active.chatDefaults);
    let cancelled = false;
    void openConversation(fresh.id, fresh).then(() => !cancelled && setId(fresh.id));
    return () => {
      cancelled = true;
    };
  }, [id, active, selected]);
  useEffect(() => {
    stopReading();
  }, []);
  const c = useTheme();
  if (!id) return <View style={{ flex: 1, backgroundColor: c.background }} />;
  return <Call id={id} fromLink={!conversation} />;
}

function Call({ id, fromLink }: { id: string; fromLink: boolean }) {
  const c = useTheme();
  const insets = useSafeAreaInsets();
  const models = useModels();
  const live = useLive(id);
  const { conv } = useConversation(id);
  useKeepAwake();

  const leave = (a: LiveApi) => {
    a.end();
    const messages = getConversationState(id).conv?.messages.length ?? 0;
    if (fromLink && messages) router.replace({ pathname: "/c/[id]", params: { id } });
    else if (router.canGoBack()) router.back();
    else router.replace("/");
  };

  // Backgrounding the app ends the call: the microphone is never left on unseen.
  useEffect(() => {
    const sub = AppState.addEventListener("change", (state) => {
      if (state !== "active") leave(live);
    });
    return () => sub.remove();
    // `leave` and `live` are read as they are when the app leaves.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live.end]);

  const modelName = conv ? models.displayName(conv.model) : "";
  const label =
    live.phase === "listening"
      ? "Listening. Tap when you are done talking."
      : live.phase === "speaking" || live.phase === "thinking" || live.phase === "replying"
        ? "Tap to interrupt and talk"
        : live.phase === "idle"
          ? "Tap to talk"
          : STATUS[live.phase];

  return (
    <View
      style={[
        styles.root,
        { backgroundColor: c.background, paddingTop: insets.top, paddingBottom: insets.bottom + spacing.lg },
      ]}
    >
      <Stack.Screen options={{ headerShown: false, gestureEnabled: false }} />
      <View style={styles.top}>
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }} numberOfLines={1}>
          {conv?.gem ? `${conv.gem.name} · ` : ""}
          {modelName}
        </Text>
      </View>

      <Pressable
        onPress={live.tap}
        accessibilityRole="button"
        accessibilityLabel={`${STATUS[live.phase]}. ${label}`}
        accessibilityLiveRegion="polite"
        style={styles.orbArea}
      >
        <Orb phase={live.phase} level={live.level} />
        <Text style={[styles.status, { color: c.textMuted }]}>{STATUS[live.phase]}</Text>
      </Pressable>

      <ScrollView style={styles.captions} contentContainerStyle={styles.captionsContent}>
        {live.heard ? (
          <Text style={[styles.heard, { color: c.textMuted }]} accessibilityLabel={`You said: ${live.heard}`}>
            {live.heard}
          </Text>
        ) : null}
        {live.reply ? (
          <Text
            style={[styles.reply, { color: c.text }]}
            accessibilityLabel={`Reply: ${speechText(live.reply)}`}
          >
            {speechText(live.reply)}
          </Text>
        ) : null}
        {live.note ? (
          <Text
            style={[styles.note, { color: live.phase === "error" ? c.danger : c.textMuted }]}
            accessibilityRole={live.phase === "error" ? "alert" : undefined}
          >
            {live.note}
          </Text>
        ) : null}
        {live.phase === "error" ? <Button title="Try again" kind="secondary" onPress={live.tap} /> : null}
      </ScrollView>

      <View style={styles.controls}>
        <Round
          label={live.muted ? "Unmute" : "Mute"}
          icon={live.muted ? { ios: "mic.slash", android: "mic_off" } : { ios: "mic", android: "mic" }}
          onPress={live.muted ? live.unmute : live.mute}
          active={live.muted}
        />
        <Round
          label="Switch model"
          icon={{ ios: "arrow.left.arrow.right", android: "swap_horiz" }}
          onPress={() => router.push({ pathname: "/model-picker", params: { conversation: id } })}
        />
        <Round
          label="End"
          icon={{ ios: "phone.down.fill", android: "call_end" }}
          onPress={() => leave(live)}
          danger
        />
      </View>
    </View>
  );
}

function Round({
  label,
  icon,
  onPress,
  danger = false,
  active = false,
}: {
  label: string;
  icon: IconName;
  onPress: () => void;
  danger?: boolean;
  active?: boolean;
}) {
  const c = useTheme();
  return (
    <View style={{ alignItems: "center", gap: spacing.xs }}>
      <Pressable
        onPress={onPress}
        accessibilityRole="button"
        accessibilityLabel={label}
        accessibilityState={{ selected: active }}
        style={({ pressed }) => [
          styles.round,
          {
            backgroundColor: danger ? c.danger : active ? c.accent : c.surfaceAlt,
            opacity: pressed ? 0.7 : 1,
          },
        ]}
      >
        <Icon name={icon} color={danger ? c.background : active ? c.onAccent : c.text} size={26} />
      </Pressable>
      <Text style={{ color: c.textMuted, fontSize: font.small }}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, alignItems: "stretch" },
  top: { alignItems: "center", paddingTop: spacing.lg, paddingHorizontal: spacing.xl },
  orbArea: { alignItems: "center", justifyContent: "center", paddingVertical: spacing.lg },
  status: { fontSize: font.body, marginTop: -spacing.lg },
  captions: { flex: 1 },
  captionsContent: {
    paddingHorizontal: spacing.xl,
    paddingBottom: spacing.lg,
    gap: spacing.md,
    width: "100%",
    maxWidth: 640,
    alignSelf: "center",
  },
  heard: { fontSize: font.body, textAlign: "center" },
  reply: { fontSize: 22, lineHeight: 30, textAlign: "center" },
  note: { fontSize: font.small + 1, textAlign: "center" },
  controls: {
    flexDirection: "row",
    justifyContent: "center",
    gap: spacing.xl + spacing.md,
    paddingTop: spacing.md,
  },
  round: { width: 64, height: 64, borderRadius: radius.pill, alignItems: "center", justifyContent: "center" },
});
