// Local model storage at a glance, plus the transient confirmation shown
// after a model is deleted. Both are themed, compact, and readable by
// screen readers.

import { Pressable, StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import type { RunningModel } from "@/api/client";
import { formatBytes, formatContext, loadedSummary, localStorageSummary, shortName } from "./logic";
import type { RemovedModel } from "./ModelsTabContext";
import { font, radius, spacing, useTheme } from "@/lib/theme";

/** One line for the Models summary: what is loaded here, with a dash for an unreported value. */
export function loadedLine(running: readonly RunningModel[] | null): string {
  if (running === null) return "—";
  if (!running.length) return "None";
  const s = loadedSummary(running);
  const models = `${s.models} ${s.models === 1 ? "model" : "models"}`;
  const used = s.memory !== null ? `${formatBytes(s.memory)} memory` : "— memory";
  const vram = s.vram !== null ? `${formatBytes(s.vram)} VRAM` : "— VRAM";
  const context = s.contexts.length ? `${s.contexts.map(formatContext).join(", ")} context` : "— context";
  return [models, used, vram, context].join(" · ");
}

export function LocalStorageSummary({
  stored,
  running,
}: {
  stored: Readonly<Record<string, number>>;
  running: readonly RunningModel[] | null;
}) {
  const c = useTheme();
  const summary = localStorageSummary(stored);
  const models = `${summary.models} ${summary.models === 1 ? "model" : "models"}`;
  const repos = `${summary.repos} ${summary.repos === 1 ? "repository" : "repositories"}`;
  const size = formatBytes(summary.bytes);
  const unknown = summary.models - summary.sized;
  const loaded = loadedLine(running);
  const loadedLabel =
    running === null ? "unknown" : running.length === 0 ? "none" : loaded.replaceAll(" · ", ", ");
  const label = [
    `Local model storage: ${size} across ${models} in ${repos}`,
    unknown > 0 ? `size unknown for ${unknown}` : "",
    `loaded: ${loadedLabel}`,
  ]
    .filter(Boolean)
    .join(", ");

  return (
    <View
      style={[styles.summary, { backgroundColor: c.surface, borderColor: c.border }]}
      accessible
      accessibilityLabel={label}
    >
      <View style={[styles.iconBox, { backgroundColor: c.surfaceAlt }]}>
        <Icon name={{ ios: "desktopcomputer", android: "computer" }} color={c.accent} size={20} />
      </View>
      <View style={styles.summaryText}>
        <View style={styles.summaryHead}>
          <Text style={[styles.summaryTitle, { color: c.text }]}>Local storage</Text>
          <Text style={[styles.summarySize, { color: c.text }]}>{size}</Text>
        </View>
        <Text style={[styles.summaryMeta, { color: c.textMuted }]}>
          {models} · {repos}
          {unknown > 0 ? ` · size unknown for ${unknown}` : ""}
        </Text>
        <Text style={[styles.summaryMeta, { color: c.textMuted }]}>
          <Text style={{ color: c.text, fontWeight: "600" }}>Loaded </Text>
          {loaded}
        </Text>
        <Text style={[styles.summaryHint, { color: c.textMuted }]}>
          Deleting a model removes its local copy from this computer.
        </Text>
      </View>
    </View>
  );
}

export function DeletedBanner({ removed, onDismiss }: { removed: RemovedModel; onDismiss: () => void }) {
  const c = useTheme();
  const name = shortName(removed.id);
  const detail =
    removed.bytes > 0
      ? `Its ${formatBytes(removed.bytes)} local copy was removed.`
      : "Its local copy was removed from this computer.";
  return (
    <View
      style={[styles.banner, { backgroundColor: c.surface, borderColor: c.border }]}
      accessibilityLiveRegion="polite"
      accessibilityRole="alert"
    >
      <Icon name={{ ios: "checkmark.circle.fill", android: "check" }} color={c.success} size={20} />
      <View style={styles.bannerText}>
        <Text style={[styles.bannerTitle, { color: c.text }]} numberOfLines={2}>
          Deleted {name}
        </Text>
        <Text style={[styles.bannerDetail, { color: c.textMuted }]}>{detail}</Text>
      </View>
      <Pressable
        onPress={onDismiss}
        accessibilityRole="button"
        accessibilityLabel="Dismiss deletion notice"
        hitSlop={10}
        style={({ pressed }) => [styles.dismiss, { opacity: pressed ? 0.55 : 1 }]}
      >
        <Icon name={{ ios: "xmark", android: "close" }} color={c.textMuted} size={18} />
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  summary: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.md,
    marginHorizontal: spacing.lg,
    marginTop: spacing.sm,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
  },
  iconBox: {
    width: 36,
    height: 36,
    borderRadius: radius.md,
    alignItems: "center",
    justifyContent: "center",
  },
  summaryText: { flex: 1, gap: 2 },
  summaryHead: {
    flexDirection: "row",
    alignItems: "baseline",
    justifyContent: "space-between",
    gap: spacing.sm,
  },
  summaryTitle: { fontSize: font.small + 1, fontWeight: "600" },
  summarySize: { fontSize: font.body, fontWeight: "700" },
  summaryMeta: { fontSize: font.small },
  summaryHint: { fontSize: font.small, lineHeight: 18, marginTop: spacing.xs },
  banner: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
  },
  bannerText: { flex: 1, gap: 2 },
  bannerTitle: { fontSize: font.small + 1, fontWeight: "600" },
  bannerDetail: { fontSize: font.small, lineHeight: 18 },
  dismiss: {
    width: 32,
    height: 32,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: radius.pill,
  },
});
