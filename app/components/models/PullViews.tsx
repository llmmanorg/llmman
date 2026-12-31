// The pull, shown where it matters: in full on its model's card, and as a
// slim banner on the list. Stopping only stops this phone following it;
// the daemon has no way to cancel a pull, and other clients may be
// watching the same one.

import { useEffect, useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { hfDenied } from "@/api/errors";
import { Button } from "@/components/ui";
import { ErrorBox } from "./ErrorBox";
import { font, radius, spacing, useTheme } from "@/lib/theme";
import { HfTokenField, useHfToken } from "./HfTokenField";
import {
  formatBytes,
  formatTimeLeft,
  PULL_STALL_MS,
  pullPercent,
  pullSpeed,
  shortName,
  tagOf,
} from "./logic";
import type { Pull } from "./ModelsTabContext";

export function ProgressBar({ percent }: { percent: number | null }) {
  const c = useTheme();
  return (
    <View
      style={[styles.bar, { backgroundColor: c.surfaceAlt }]}
      accessibilityRole="progressbar"
      accessibilityValue={percent == null ? undefined : { min: 0, max: 100, now: percent }}
    >
      <View
        style={[
          styles.fill,
          { backgroundColor: c.accent },
          percent == null ? styles.unknown : { width: `${percent}%` },
        ]}
      />
    </View>
  );
}

export function PullPanel({
  pull,
  onStop,
  onRetry,
  onDismiss,
}: {
  pull: Pull;
  onStop: () => void;
  onRetry: (hfToken?: string) => void;
  onDismiss: () => void;
}) {
  const c = useTheme();
  const hf = useHfToken();
  const percent = pullPercent(pull);
  const lastAt = pull.samples[pull.samples.length - 1]?.at;
  const [now, setNow] = useState(0);
  const speed = pull.error || pull.done ? null : pullSpeed(pull, Math.max(now, lastAt ?? 0));
  const eta = speed != null ? formatTimeLeft(pull.total - pull.completed, speed) : "";
  useEffect(() => {
    if (pull.error || pull.done || speed == null || lastAt == null) return;
    const wait = Math.max(0, lastAt + PULL_STALL_MS - Date.now() + 50);
    const id = setTimeout(() => setNow(Date.now()), wait);
    return () => clearTimeout(id);
  }, [pull.error, pull.done, speed, lastAt]);
  if (pull.error) {
    const gated = hfDenied(pull.error);
    return (
      <View style={styles.panel}>
        <ErrorBox
          error={pull.error}
          title={`Pulling ${tagOf(pull.ref)} failed`}
          onRetry={() => {
            onRetry(hf.text);
            hf.clear();
          }}
          onDismiss={onDismiss}
        />
        {gated ? <HfTokenField {...hf} /> : null}
      </View>
    );
  }
  return (
    <View
      style={[styles.panel, { backgroundColor: c.surface, borderRadius: radius.md, padding: spacing.md }]}
    >
      <Text style={[styles.status, { color: c.text }]} accessibilityLiveRegion="polite">
        {pull.done ? `Pulled ${tagOf(pull.ref)}` : pull.status || `Pulling ${tagOf(pull.ref)}`}
      </Text>
      <ProgressBar percent={pull.done ? 100 : percent} />
      {pull.total ? (
        <Text style={[styles.detail, { color: c.textMuted }]}>
          {formatBytes(pull.completed)} of {formatBytes(pull.total)}
          {percent != null ? ` · ${percent}%` : ""}
          {speed != null ? ` · ${formatBytes(speed)}/s` : ""}
          {eta ? ` · ${eta}` : ""}
        </Text>
      ) : null}
      {pull.notices.map((n, i) => (
        <Text key={i} style={[styles.detail, { color: c.textMuted }]}>
          {n}
        </Text>
      ))}
      {pull.done ? null : (
        <>
          <Button title="Stop watching" kind="secondary" onPress={onStop} />
          <Text style={[styles.detail, { color: c.textMuted }]}>
            The computer keeps downloading after you stop watching. Pull it again to follow it.
          </Text>
        </>
      )}
    </View>
  );
}

export function PullBanner({ pull, onPress }: { pull: Pull; onPress: () => void }) {
  const c = useTheme();
  const percent = pullPercent(pull);
  const text = pull.error
    ? `Pull of ${shortName(pull.ref)} failed`
    : pull.done
      ? `Pulled ${shortName(pull.ref)}`
      : `Pulling ${shortName(pull.ref)}${percent != null ? ` · ${percent}%` : ""}`;
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={text}
      accessibilityHint="Opens the model"
      style={[styles.banner, { backgroundColor: c.surface, borderColor: pull.error ? c.danger : c.border }]}
    >
      <Text style={[styles.bannerText, { color: pull.error ? c.danger : c.text }]} numberOfLines={1}>
        {text}
      </Text>
      {pull.error || pull.done ? null : <ProgressBar percent={percent} />}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.sm, marginTop: spacing.md },
  buttons: { flexDirection: "row", gap: spacing.sm },
  grow: { flex: 1 },
  status: { fontSize: font.body, fontWeight: "600" },
  detail: { fontSize: font.small, lineHeight: 18 },
  bar: { height: 6, borderRadius: 3, overflow: "hidden" },
  fill: { height: 6, borderRadius: 3 },
  unknown: { width: "30%", opacity: 0.5 },
  banner: {
    marginHorizontal: spacing.lg,
    marginVertical: spacing.sm,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
    gap: spacing.sm,
  },
  bannerText: { fontSize: font.small + 1, fontWeight: "600" },
});
