// The prompt bar: "+" on the left, the growing field, then mic/Live, Send or Stop on the right.
// Above the row: the Chat/Task toggle (or media settings), attached files and notices.

import { useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react";
import {
  ActivityIndicator,
  Image,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  useWindowDimensions,
  type StyleProp,
  type TextInputInstance,
  type TextInputProps,
  type ViewStyle,
} from "react-native";

import { Icon, type IconName } from "@/components/Icon";
import { ModeToggle, type PromptMode } from "@/components/chat/ModeToggle";
import { FileChip } from "@/components/chat/FileChip";
import { Waveform } from "@/components/chat/Waveform";
import type { AttachedFile } from "@/lib/files";
import { clock } from "@/lib/media";
import { font, radius, readable, spacing, useTheme } from "@/lib/theme";
import { useDictation } from "@/lib/voice/useDictation";

/** The round buttons' size; with the pill's padding, a one-line bar is 56 high. */
const BUTTON = 40;
const MAX_LINES = 5;

export function fieldMetrics(fontScale: number): { line: number; pad: number; min: number; max: number } {
  const line = Math.round((font.body + 5) * fontScale);
  const min = Math.max(BUTTON, line + 12);
  const pad = (min - line) / 2;
  return { line, pad, min, max: MAX_LINES * line + 2 * pad };
}

export function fieldHeight(contentHeight: number, fontScale = 1): number {
  const m = fieldMetrics(fontScale);
  return Math.min(m.max, Math.max(m.min, contentHeight));
}

export interface ComposerProps {
  draft: string;
  setDraft: (text: string | ((text: string) => string)) => void;
  ref?: Ref<TextInputInstance>;
  inputProps?: TextInputProps;
  placeholder: string;
  /** Accessible name of the field on the web (a phone reads the placeholder). */
  inputLabel?: string;
  images: string[];
  onRemoveImage: (index: number) => void;
  files: AttachedFile[];
  onRemoveFile: (index: number) => void;
  onPlus: () => void;
  plusDisabled?: boolean;
  attaching?: boolean;
  busy: boolean;
  onStop: () => void;
  canSend: boolean;
  onSend: () => void;
  sendLabel?: string;
  /** Opens Live; absent: no Live button. Not offered in Task mode. */
  onLive?: () => void;
  mode?: PromptMode;
  onMode?: (mode: PromptMode) => void;
  note?: string;
  /** With a media generation model: its settings, shown instead of the toggle. */
  mediaTools?: ReactNode;
  style?: StyleProp<ViewStyle>;
}

export function Composer({ ref, ...p }: ComposerProps) {
  const c = useTheme();
  const { fontScale, width } = useWindowDimensions();
  const m = fieldMetrics(fontScale);
  // The web textarea does not grow by itself: measure content height with the height released so it can shrink.
  const field = useRef<HTMLTextAreaElement | null>(null);
  const [contentHeight, setContentHeight] = useState(0);
  const dictation = useDictation((text) => p.setDraft((d) => (d.trim() ? `${d.trimEnd()} ${text}` : text)));
  const recording = dictation.state === "recording";
  const transcribing = dictation.state === "transcribing";
  const task = p.mode === "task";
  // A task takes the text only: attachments do not make it sendable.
  const hasText = !!p.draft.trim() || (!task && (p.images.length > 0 || p.files.length > 0));
  const dictating = recording || transcribing;
  const web = Platform.OS === "web";
  useLayoutEffect(() => {
    const el = field.current;
    if (!web || !el?.style) return;
    const kept = el.style.height;
    el.style.height = "auto";
    const wanted = el.scrollHeight;
    el.style.height = kept;
    setContentHeight(wanted);
  }, [web, p.draft, width, fontScale, dictating]);

  const input = (
    <TextInput
      ref={(node) => {
        field.current = node as unknown as HTMLTextAreaElement | null;
        if (typeof ref === "function") ref(node);
        else if (ref) ref.current = node;
      }}
      value={p.draft}
      onChangeText={p.setDraft}
      placeholder={p.placeholder}
      placeholderTextColor={c.textMuted}
      multiline
      // Android's full-screen keyboard in landscape would hide the chat.
      disableFullscreenUI
      // VoiceOver and TalkBack read the placeholder as the field's name; a
      // label too would be read twice ("Message, Ask llmman").
      accessibilityLabel={web ? p.inputLabel : undefined}
      numberOfLines={web ? 1 : undefined}
      {...p.inputProps}
      style={[
        styles.input,
        {
          color: c.text,
          fontSize: font.body,
          lineHeight: m.line,
          minHeight: m.min,
          maxHeight: m.max,
          paddingVertical: m.pad,
        },
        web && contentHeight ? { height: fieldHeight(contentHeight, fontScale) } : null,
        p.mediaTools ? styles.inputAlone : null,
        p.inputProps?.style,
      ]}
    />
  );

  const round = (
    label: string,
    icon: IconName,
    onPress: () => void,
    opts: { background?: string; color?: string; disabled?: boolean; size?: number } = {},
  ) => (
    <Pressable
      onPress={onPress}
      disabled={opts.disabled}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ disabled: !!opts.disabled }}
      {...(web ? ({ title: label } as object) : {})}
      style={({ pressed }) => [
        styles.round,
        { backgroundColor: opts.background ?? "transparent", opacity: pressed ? 0.6 : 1 },
      ]}
    >
      <Icon name={icon} color={opts.color ?? c.text} size={opts.size ?? 22} />
    </Pressable>
  );

  const send = p.busy
    ? round("Stop", { ios: "stop.fill", android: "stop" }, p.onStop, {
        background: c.text,
        color: c.background,
        size: 16,
      })
    : round(
        p.sendLabel ?? "Send",
        { ios: "arrow.up", android: "arrow_upward" },
        p.onSend,
        p.canSend
          ? { background: c.accent, color: c.onAccent, size: 20 }
          : { background: c.surfaceAlt, color: c.textMuted, disabled: true, size: 20 },
      );

  let right: ReactNode;
  if (recording) {
    right = round(
      "Stop recording and insert the text",
      { ios: "checkmark", android: "check" },
      () => void dictation.toggle(),
      {
        background: c.accent,
        color: c.onAccent,
      },
    );
  } else if (transcribing) {
    right = (
      <View style={styles.round}>
        <ActivityIndicator size="small" color={c.textMuted} />
      </View>
    );
  } else if (p.mediaTools) {
    right = send;
  } else if (p.busy || hasText) {
    right = send;
  } else {
    right = (
      <>
        {round("Dictate", { ios: "mic", android: "mic" }, () => void dictation.toggle())}
        {p.onLive && !task
          ? round("Live", { ios: "waveform", android: "graphic_eq" }, p.onLive, {
              background: c.accent,
              color: c.onAccent,
            })
          : null}
      </>
    );
  }

  let left: ReactNode = null;
  if (dictating) {
    left = round("Cancel recording", { ios: "xmark", android: "close" }, () => void dictation.cancel());
  } else if (!p.mediaTools) {
    left = p.attaching ? (
      <View style={styles.round} accessibilityLabel="Attaching" accessibilityRole="progressbar">
        <ActivityIndicator size="small" color={c.textMuted} />
      </View>
    ) : (
      round("Add to the message", { ios: "plus", android: "add" }, p.onPlus, {
        disabled: p.plusDisabled,
      })
    );
  }

  // Buttons sit in a box one first-line high at the row's bottom, level with the last line.
  const slot = { height: m.min };

  return (
    <View style={[styles.root, p.style]}>
      {dictating ? null : p.mediaTools ? (
        <View style={styles.above}>{p.mediaTools}</View>
      ) : p.mode && p.onMode ? (
        <View style={styles.above}>
          <ModeToggle value={p.mode} onChange={p.onMode} />
        </View>
      ) : null}
      {p.images.length || p.files.length ? (
        <ScrollView horizontal contentContainerStyle={styles.chips} keyboardShouldPersistTaps="handled">
          {p.images.map((uri, i) => (
            <View key={`i${i}`}>
              <Image source={{ uri }} style={styles.thumb} accessibilityLabel={`Attached image ${i + 1}`} />
              <Remove label={`Remove image ${i + 1}`} onPress={() => p.onRemoveImage(i)} />
            </View>
          ))}
          {p.files.map((f, i) => (
            <View key={`f${i}`}>
              <FileChip
                file={f}
                nameColor={c.text}
                style={[styles.file, { backgroundColor: c.background, borderColor: c.border }]}
              />
              <Remove label={`Remove ${f.name}`} onPress={() => p.onRemoveFile(i)} />
            </View>
          ))}
        </ScrollView>
      ) : null}
      {p.note && !dictating ? (
        <Text style={[styles.notice, { color: c.textMuted }]} accessibilityLiveRegion="polite">
          {p.note}
        </Text>
      ) : null}
      {dictation.notice && !dictating ? (
        <Text
          accessibilityRole="alert"
          accessibilityLiveRegion="polite"
          style={[styles.notice, { color: c.textMuted }]}
        >
          {dictation.notice}
        </Text>
      ) : null}
      <View
        testID="composer-pill"
        style={[styles.pill, { backgroundColor: c.surface, borderColor: c.border }]}
      >
        {left ? (
          <View style={[styles.slot, slot]} testID="composer-left">
            {left}
          </View>
        ) : null}
        {dictating ? (
          <View
            style={[styles.dictating, { minHeight: m.min }]}
            accessibilityLiveRegion="polite"
            accessibilityLabel={recording ? `Recording, ${clock(dictation.elapsedMs)}` : "Transcribing"}
          >
            {recording ? (
              <>
                <Waveform levels={dictation.levels} />
                <Text style={{ color: c.text, fontSize: font.body, fontVariant: ["tabular-nums"] }}>
                  {clock(dictation.elapsedMs)}
                </Text>
              </>
            ) : (
              <Text style={{ color: c.textMuted, fontSize: font.body }}>Transcribing…</Text>
            )}
          </View>
        ) : (
          input
        )}
        <View style={[styles.slot, slot]} testID="composer-right">
          {right}
        </View>
      </View>
    </View>
  );
}

function Remove({ label, onPress }: { label: string; onPress: () => void }) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={label}
      hitSlop={8}
      style={[styles.remove, { backgroundColor: c.text }]}
    >
      <Icon name={{ ios: "xmark", android: "close" }} color={c.background} size={10} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  root: { width: "100%", maxWidth: readable.maxWidth, alignSelf: "center", gap: spacing.xs },
  above: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    paddingBottom: spacing.xs,
  },
  pill: {
    flexDirection: "row",
    alignItems: "flex-end",
    minHeight: BUTTON + 2 * spacing.sm,
    borderRadius: 28,
    borderWidth: StyleSheet.hairlineWidth,
    padding: spacing.sm,
  },
  slot: { flexDirection: "row", alignItems: "center", justifyContent: "center", gap: spacing.xs },
  chips: { gap: spacing.sm, padding: spacing.xs, paddingBottom: 0 },
  thumb: { width: 56, height: 56, borderRadius: radius.md },
  file: {
    maxWidth: 200,
    height: 56,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
  },
  remove: {
    position: "absolute",
    top: -4,
    right: -4,
    width: 18,
    height: 18,
    borderRadius: 9,
    alignItems: "center",
    justifyContent: "center",
  },
  input: {
    flex: 1,
    minWidth: 0,
    paddingHorizontal: spacing.sm,
    // The pill is the focus frame; no browser outline inside it.
    outlineWidth: 0,
    ...(Platform.OS === "web" ? ({ outlineStyle: "none", scrollbarWidth: "thin" } as object) : {}),
  },
  inputAlone: { paddingLeft: spacing.md },
  dictating: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.sm,
  },
  notice: { fontSize: font.small + 1, paddingHorizontal: spacing.md },
  round: {
    width: BUTTON,
    height: BUTTON,
    borderRadius: BUTTON / 2,
    alignItems: "center",
    justifyContent: "center",
  },
});
