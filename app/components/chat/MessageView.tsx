// One message. The user's is a soft bubble on the right; the model's is
// full width, in markdown, with its reasoning as one line: "Thinking…"
// while it reasons, then "Thought for 12s", which opens it.

import * as Clipboard from "expo-clipboard";
import { memo, useEffect, useState } from "react";
import {
  ActivityIndicator,
  Animated,
  Image,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";

import { FileChip } from "@/components/chat/FileChip";
import { ActionSheet, type SheetAction } from "@/components/ActionSheet";
import { GenerationStatus, MediaResult } from "@/components/chat/MediaView";
import { ImageViewer } from "@/components/chat/ImageViewer";
import { SelectTextSheet } from "@/components/chat/SelectTextSheet";
import { Icon, type IconName } from "@/components/Icon";
import { Markdown } from "@/components/Markdown";
import { alert } from "@/lib/alert";
import type { Generation, Phase } from "@/lib/chatStore";
import type { Message } from "@/lib/conversations";
import { errorText } from "@/lib/errorText";
import { sizeLabel } from "@/lib/files";
import { mediaFileName } from "@/lib/media";
import { MODIFICATIONS, type Modification } from "@/lib/modify";
import { canSaveToPhotos, downloadMedia, saveToPhotos, shareMedia } from "@/lib/mediaFiles";
import { font, radius, spacing, useTheme } from "@/lib/theme";
import { useScreenReader } from "@/lib/useScreenReader";

export const MessageView = memo(function MessageView({
  message,
  live,
  last = false,
  phase,
  generation,
  modelName,
  onRetry,
  onEdit,
  onFixKey,
  reading = false,
  onRead,
  onShare,
  onModify,
  onContinue,
}: {
  message: Message;
  /** This is the reply being written now. */
  live: boolean;
  /** The newest message: its actions are always shown (others' on hover on the web, by long press on a phone). */
  last?: boolean;
  phase: Phase;
  /** The media generation in progress, for a live generated reply. */
  generation?: Generation;
  /** The friendly name of the model that wrote this reply. */
  modelName?: string;
  /** Writes this reply again, cutting the conversation after it. */
  onRetry?: () => void;
  /** Puts this user message back in the composer, cutting the conversation there. */
  onEdit?: () => void;
  /** Opens the server's settings, for a reply llmman refused over the key. */
  onFixKey?: () => void;
  reading?: boolean;
  onRead?: () => void;
  onShare?: () => void;
  /** Asks for this reply again in another shape (the newest reply only). */
  onModify?: (modification: Modification) => void;
  /** Sends a follow-up asking the model to finish a cut-off reply. */
  onContinue?: () => void;
}) {
  const c = useTheme();
  const [copied, setCopied] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [hover, setHover] = useState(false);
  const [focused, setFocused] = useState(false);
  const [details, setDetails] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [modifyOpen, setModifyOpen] = useState(false);
  const [selecting, setSelecting] = useState<string | null>(null);
  // The attached image opened full size, as a data URL (issue #1112).
  const [zoomed, setZoomed] = useState<string | null>(null);
  const reader = useScreenReader();
  const web = Platform.OS === "web";
  const copy = async () => {
    await Clipboard.setStringAsync(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  // The web shows a message's actions on hover or while one has focus.
  const hoverProps = web
    ? { onPointerEnter: () => setHover(true), onPointerLeave: () => setHover(false) }
    : {};
  // Hidden buttons take no taps: a touch screen has no hover to show them first.
  const reveal = (visible: boolean) =>
    ({ opacity: visible ? 1 : 0, pointerEvents: visible ? "auto" : "none" }) as const;
  const focusProps = { onFocus: () => setFocused(true), onBlur: () => setFocused(false) };

  if (message.role === "user") {
    const userActions: SheetAction[] = [
      { label: "Copy", icon: { ios: "doc.on.doc", android: "content_copy" }, onPress: () => void copy() },
      {
        label: "Select text",
        icon: { ios: "text.cursor", android: "text_fields" },
        onPress: () => setSelecting(message.content),
      },
      ...(onEdit
        ? [
            {
              label: "Edit",
              icon: { ios: "square.and.pencil", android: "edit_square" } as const,
              onPress: onEdit,
            },
          ]
        : []),
    ];
    return (
      <View style={styles.userRow} {...hoverProps}>
        <ActionSheet
          visible={menuOpen}
          title="Your message"
          actions={userActions}
          onClose={() => setMenuOpen(false)}
        />
        <SelectTextSheet text={selecting} onClose={() => setSelecting(null)} />
        <ImageViewer uri={zoomed} onClose={() => setZoomed(null)} />
        {message.files?.length ? (
          <View style={styles.userImages}>
            {message.files.map((f, i) => (
              <FileChip
                key={i}
                file={f}
                nameColor={c.onUserBubble}
                style={[styles.fileChip, { backgroundColor: c.userBubble }]}
                accessibilityLabel={`Attached file ${f.name}, ${sizeLabel(f.bytes)}${f.truncated ? ", truncated" : ""}`}
              />
            ))}
          </View>
        ) : null}
        {message.images?.length ? (
          <View style={styles.userImages}>
            {message.images.map((uri, i) => (
              // The preview opens full size; the button role and label give
              // keyboard and screen-reader users the way in (issue #1112).
              <Pressable
                key={i}
                onPress={() => setZoomed(uri)}
                accessibilityRole="button"
                accessibilityLabel={`Open your image ${i + 1}`}
              >
                <Image
                  source={{ uri }}
                  style={[styles.userImage, message.images!.length > 1 && styles.userImageSmall]}
                />
              </Pressable>
            ))}
          </View>
        ) : null}
        {message.content ? (
          <Pressable
            onLongPress={web ? undefined : () => setMenuOpen(true)}
            accessibilityLabel={`${message.voice ? "You said" : "You"}: ${message.content}`}
            accessibilityHint={web ? undefined : "Long press to copy or edit"}
            accessibilityActions={[
              { name: "copy", label: "Copy" },
              ...(onEdit ? [{ name: "edit", label: "Edit" }] : []),
            ]}
            onAccessibilityAction={(e) =>
              e.nativeEvent.actionName === "copy"
                ? void copy()
                : e.nativeEvent.actionName === "edit" && onEdit?.()
            }
            style={[styles.bubble, { backgroundColor: c.userBubble }]}
          >
            <Text
              selectable
              style={{ color: c.onUserBubble, fontSize: font.body, lineHeight: Math.round(font.body * 1.4) }}
            >
              {message.content}
            </Text>
            {message.voice ? (
              <View style={styles.voiceMark}>
                <Icon name={{ ios: "mic", android: "mic" }} color={c.textMuted} size={12} />
                <Text style={{ color: c.textMuted, fontSize: font.small - 1 }}>Spoken</Text>
              </View>
            ) : null}
          </Pressable>
        ) : null}
        {web ? (
          // Kept in the layout, shown on hover or focus, so the list does not jump.
          <View style={[styles.userActions, reveal(hover || focused || copied)]}>
            <Action
              label={copied ? "Copied" : "Copy"}
              icon={{ ios: "doc.on.doc", android: "content_copy" }}
              onPress={() => void copy()}
              {...focusProps}
              done={copied}
            />
            {onEdit ? (
              <Action
                label="Edit"
                icon={{ ios: "square.and.pencil", android: "edit_square" }}
                onPress={onEdit}
                {...focusProps}
              />
            ) : null}
          </View>
        ) : copied ? (
          <Text style={[styles.note, { color: c.textMuted }]}>Copied</Text>
        ) : null}
      </View>
    );
  }

  const media = message.media;
  const save = () => {
    if (!media) return;
    const name = mediaFileName(message.prompt, message.at, media.kind);
    const run = (how: () => Promise<void>, done?: string) =>
      how()
        .then(() => {
          if (!done) return;
          setSaved(done);
          setTimeout(() => setSaved(null), 1800);
        })
        .catch((e) => alert("Could not save", errorText(e)));
    if (web) return downloadMedia(media, name);
    if (!canSaveToPhotos(media.kind)) return void run(() => shareMedia(media, name));
    alert(name, undefined, [
      {
        text: media.kind === "video" ? "Save video to Photos" : "Save image to Photos",
        onPress: () => void run(() => saveToPhotos(media, name), "Saved to Photos"),
      },
      { text: "Share…", onPress: () => void run(() => shareMedia(media, name)) },
      { text: "Cancel", style: "cancel" },
    ]);
  };

  const status = live && phase === "loading-model" ? `Loading ${modelName || "the model"}…` : null;
  const thinking = live && phase === "thinking" && !message.reasoning;
  const shown = !live && (last || hover || focused);
  const footer =
    !live && (message.stopped || message.finishReason === "length" || (!message.error && (web || shown)));
  const replyActions: SheetAction[] = [
    ...(message.content
      ? [
          {
            label: "Copy",
            icon: { ios: "doc.on.doc", android: "content_copy" } as const,
            onPress: () => void copy(),
          },
          {
            label: "Select text",
            icon: { ios: "text.cursor", android: "text_fields" } as const,
            onPress: () => setSelecting(message.content),
          },
          ...(onRead
            ? [
                {
                  label: reading ? "Stop reading" : "Read aloud",
                  icon: { ios: "speaker.wave.2", android: "volume_up" } as const,
                  onPress: onRead,
                },
              ]
            : []),
          ...(onShare
            ? [
                {
                  label: "Share",
                  icon: { ios: "square.and.arrow.up", android: "ios_share" } as const,
                  onPress: onShare,
                },
              ]
            : []),
        ]
      : []),
    ...(onRetry
      ? [
          {
            label: "Regenerate",
            icon: { ios: "arrow.clockwise", android: "refresh" } as const,
            onPress: onRetry,
          },
        ]
      : []),
  ];
  const menu = !web && !live && replyActions.length ? () => setMenuOpen(true) : undefined;
  const modifyActions: SheetAction[] = MODIFICATIONS.map((m) => ({
    label: m.label,
    onPress: () => onModify?.(m),
  }));
  const timing =
    message.durationMs !== undefined && !message.error && !message.stopped
      ? `${(message.durationMs / 1000).toFixed(1)}s`
      : "";
  // Only what the engine reported, never an estimate (issue #1216).
  const speed =
    message.tokensPerSecond !== undefined && !message.error && !message.stopped
      ? `${Math.round(message.tokensPerSecond)} tok/s`
      : "";
  const label = [modelName, timing, speed].filter(Boolean).join(" · ");

  return (
    <Pressable
      style={styles.assistant}
      onLongPress={menu}
      delayLongPress={400}
      accessible={false}
      // The web shows earlier replies' actions on hover.
      {...hoverProps}
    >
      <ActionSheet
        visible={menuOpen}
        title="Reply"
        actions={replyActions}
        onClose={() => setMenuOpen(false)}
      />
      <ActionSheet
        visible={modifyOpen}
        title="Modify response"
        actions={modifyActions}
        onClose={() => setModifyOpen(false)}
      />
      <SelectTextSheet text={selecting} onClose={() => setSelecting(null)} />
      {message.reasoning || thinking ? (
        <Reasoning
          text={message.reasoning ?? ""}
          thinkingNow={live && !message.content}
          thoughtMs={message.thoughtMs}
        />
      ) : null}
      {status ? (
        <View style={styles.statusRow} accessibilityLiveRegion="polite">
          <ActivityIndicator size="small" />
          <Text style={{ color: c.textMuted }}>{status}</Text>
        </View>
      ) : null}
      {live && phase === "generating" && generation ? (
        <GenerationStatus generation={generation} request={message.request} />
      ) : null}
      {media ? <MediaResult message={message} /> : null}
      {message.content ? <Markdown source={message.content} /> : null}
      {message.error ? (
        <View style={styles.failure} accessibilityRole="alert">
          <View style={styles.failLine}>
            <Icon name={{ ios: "xmark.circle", android: "cancel" }} color={c.textMuted} size={15} />
            <Text style={[styles.failText, { color: c.textMuted }]}>
              {message.request
                ? `Couldn't make the ${message.request.kind === "audio" ? "sound" : message.request.kind}.`
                : "Couldn't finish the reply."}
            </Text>
            {message.keyRejected && onFixKey ? (
              <TextButton label="Update the key" onPress={onFixKey} />
            ) : onRetry ? (
              <TextButton label="Retry" onPress={onRetry} hint="Writes this reply again" />
            ) : null}
            <TextButton
              label={details ? "Hide details" : "Details"}
              onPress={() => setDetails(!details)}
              muted
              expanded={details}
            />
          </View>
          {details ? (
            <Text selectable style={[styles.details, { color: c.textMuted, borderLeftColor: c.border }]}>
              {[message.error, message.errorDetail].filter(Boolean).join("\n")}
            </Text>
          ) : null}
        </View>
      ) : null}
      {footer ? (
        <View style={styles.footer}>
          {message.stopped ? (
            <Text style={[styles.note, styles.shrink, { color: c.textMuted }]}>
              {message.request && message.request.kind !== "image"
                ? `Stopped. The computer finishes this ${message.request.kind === "video" ? "video" : "sound"} anyway; it won't appear here.`
                : "Stopped"}
            </Text>
          ) : null}
          {message.finishReason === "length" ? (
            <>
              <Text style={[styles.note, { color: c.textMuted }]}>Cut off at the length limit</Text>
              {onContinue && !live ? <TextButton label="Continue" onPress={onContinue} /> : null}
            </>
          ) : null}
          {!message.error && (web || shown) ? (
            <View testID="reply-actions" style={[styles.footerActions, reveal(shown)]}>
              {message.content ? (
                <Action
                  label={copied ? "Copied" : "Copy reply"}
                  icon={{ ios: "doc.on.doc", android: "content_copy" }}
                  onPress={() => void copy()}
                  {...focusProps}
                  done={copied}
                />
              ) : null}
              {media ? (
                saved ? (
                  <Text style={[styles.note, { color: c.textMuted }]}>{saved}</Text>
                ) : (
                  <Action
                    label={web ? "Download" : "Save"}
                    icon={
                      web
                        ? { ios: "arrow.down.to.line", android: "download" }
                        : { ios: "square.and.arrow.down", android: "download" }
                    }
                    onPress={save}
                    {...focusProps}
                  />
                )
              ) : null}
              {message.content && onRead ? (
                <Action
                  label={reading ? "Stop reading" : "Read aloud"}
                  icon={
                    reading
                      ? { ios: "speaker.slash", android: "volume_off" }
                      : { ios: "speaker.wave.2", android: "volume_up" }
                  }
                  onPress={onRead}
                  {...focusProps}
                />
              ) : null}
              {message.content && onShare ? (
                <Action
                  label="Share"
                  icon={{ ios: "square.and.arrow.up", android: "ios_share" }}
                  onPress={onShare}
                  {...focusProps}
                />
              ) : null}
              {onRetry ? (
                <Action
                  label="Regenerate"
                  icon={{ ios: "arrow.clockwise", android: "refresh" }}
                  onPress={onRetry}
                  {...focusProps}
                />
              ) : null}
              {message.content && onModify ? (
                <Action
                  label="Modify response"
                  icon={{ ios: "slider.horizontal.3", android: "tune" }}
                  onPress={() => setModifyOpen(true)}
                  {...focusProps}
                />
              ) : null}
            </View>
          ) : null}
          {label && shown ? (
            <Text style={[styles.note, styles.shrink, { color: c.textMuted }]} numberOfLines={1}>
              {label}
            </Text>
          ) : null}
        </View>
      ) : null}
      {reader && !last && menu ? (
        <Pressable
          onPress={menu}
          accessibilityRole="button"
          accessibilityLabel="More actions"
          hitSlop={8}
          style={({ pressed }) => [styles.moreActions, { opacity: pressed ? 0.5 : 1 }]}
        >
          <Text style={{ color: c.textMuted, fontSize: font.small, fontWeight: "600" }}>More actions</Text>
        </Pressable>
      ) : null}
    </Pressable>
  );
});

/** A small icon action under a message, labelled for screen readers (and as a tooltip on the web). */
function Action({
  label,
  icon,
  onPress,
  onFocus,
  onBlur,
  done = false,
}: {
  label: string;
  icon: IconName;
  onPress: () => void;
  onFocus: () => void;
  onBlur: () => void;
  done?: boolean;
}) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      onFocus={onFocus}
      onBlur={onBlur}
      accessibilityRole="button"
      accessibilityLabel={label}
      hitSlop={8}
      {...(Platform.OS === "web" ? ({ title: label } as object) : {})}
      style={({ pressed, hovered }: { pressed: boolean; hovered?: boolean }) => [
        styles.action,
        { opacity: pressed ? 0.5 : 1, backgroundColor: hovered ? c.surface : "transparent" },
      ]}
    >
      <Icon name={done ? { ios: "checkmark", android: "check" } : icon} color={c.textMuted} size={16} />
    </Pressable>
  );
}

/** A word that acts, inline in a line of text: "Retry", "Details". */
function TextButton({
  label,
  onPress,
  hint,
  muted = false,
  expanded,
}: {
  label: string;
  onPress: () => void;
  hint?: string;
  muted?: boolean;
  expanded?: boolean;
}) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityHint={hint}
      accessibilityState={expanded === undefined ? undefined : { expanded }}
      hitSlop={8}
      style={({ pressed }) => [
        styles.textButton,
        muted ? null : { borderColor: c.border },
        { opacity: pressed ? 0.5 : 1 },
      ]}
    >
      <Text style={{ color: muted ? c.textMuted : c.text, fontSize: font.small, fontWeight: "600" }}>
        {label}
      </Text>
    </Pressable>
  );
}

function Reasoning({
  text,
  thinkingNow,
  thoughtMs,
}: {
  text: string;
  thinkingNow: boolean;
  thoughtMs?: number;
}) {
  const c = useTheme();
  const [open, setOpen] = useState(false);
  const label = thinkingNow
    ? "Thinking…"
    : thoughtMs !== undefined && thoughtMs >= 1000
      ? `Thought for ${Math.round(thoughtMs / 1000)}s`
      : "Thought briefly";
  return (
    <View style={styles.reasoning}>
      <Pressable
        onPress={() => text && setOpen(!open)}
        accessibilityRole="button"
        accessibilityState={{ expanded: open }}
        accessibilityLabel={label}
        style={styles.reasoningHead}
      >
        {thinkingNow ? (
          <Shimmer text={label} color={c.textMuted} />
        ) : (
          <Text style={[styles.reasoningLabel, { color: c.textMuted }]}>{label}</Text>
        )}
        {text ? (
          <Icon
            name={
              open
                ? { ios: "chevron.down", android: "expand_more" }
                : { ios: "chevron.right", android: "chevron_right" }
            }
            color={c.textMuted}
            size={12}
          />
        ) : null}
      </Pressable>
      {open ? (
        <Text selectable style={[styles.reasoningText, { color: c.textMuted, borderLeftColor: c.border }]}>
          {/* While it streams, only the latest lines, so the answer is not pushed far below. */}
          {thinkingNow ? tail(text.trim(), LIVE_LINES) : text.trim()}
        </Text>
      ) : null}
    </View>
  );
}

/** A label that pulses softly while the model is working. */
function Shimmer({ text, color }: { text: string; color: string }) {
  const [pulse] = useState(() => new Animated.Value(0.45));
  useEffect(() => {
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, { toValue: 1, duration: 700, useNativeDriver: Platform.OS !== "web" }),
        Animated.timing(pulse, { toValue: 0.45, duration: 700, useNativeDriver: Platform.OS !== "web" }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [pulse]);
  return (
    <Animated.Text
      style={[styles.reasoningLabel, { color, opacity: pulse }]}
      accessibilityLiveRegion="polite"
    >
      {text}
    </Animated.Text>
  );
}

const LIVE_LINES = 6;

/** The last `n` lines of `text` (long lines count by width, roughly), with an ellipsis when cut. */
export function tail(text: string, n: number, width = 60): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let used = 0;
  for (let i = lines.length - 1; i >= 0 && used < n; i--) {
    const line = lines[i]!;
    const rows = Math.max(1, Math.ceil(line.length / width));
    if (used + rows > n) {
      out.unshift(`…${line.slice(-(n - used) * width)}`);
      used = n;
      break;
    }
    out.unshift(line);
    used += rows;
  }
  const cut = out.length < lines.length || out[0]?.startsWith("…");
  return cut && !out[0]?.startsWith("…") ? `…\n${out.join("\n")}` : out.join("\n");
}

const styles = StyleSheet.create({
  userImages: { flexDirection: "row", flexWrap: "wrap", justifyContent: "flex-end", gap: spacing.xs },
  userImage: { width: 180, height: 180, borderRadius: radius.lg },
  userImageSmall: { width: 96, height: 96, borderRadius: radius.md },
  fileChip: {
    maxWidth: 240,
    paddingVertical: spacing.sm,
    borderRadius: radius.lg,
  },
  voiceMark: { flexDirection: "row", alignItems: "center", gap: 4, marginTop: 2, alignSelf: "flex-end" },
  userRow: { alignItems: "flex-end", paddingLeft: 56, gap: 2 },
  bubble: { borderRadius: 20, paddingHorizontal: spacing.lg, paddingVertical: spacing.sm + 2 },
  assistant: { gap: spacing.sm },
  statusRow: { flexDirection: "row", alignItems: "center", gap: spacing.sm },
  failure: { gap: spacing.sm },
  failLine: { flexDirection: "row", alignItems: "center", flexWrap: "wrap", gap: spacing.sm },
  failText: { fontSize: font.small + 1 },
  details: {
    fontSize: font.small,
    lineHeight: 18,
    borderLeftWidth: 2,
    paddingLeft: spacing.md,
    fontFamily: font.mono,
  },
  textButton: {
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "transparent",
    borderRadius: radius.pill,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 3,
  },
  footer: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    minHeight: 28,
    marginTop: -4,
    marginLeft: -6,
  },
  action: { width: 30, height: 30, borderRadius: 8, alignItems: "center", justifyContent: "center" },
  footerActions: { flexDirection: "row", alignItems: "center", gap: spacing.xs },
  moreActions: {
    alignSelf: "flex-start",
    minHeight: 32,
    justifyContent: "center",
    paddingHorizontal: spacing.xs,
  },
  userActions: { flexDirection: "row", gap: spacing.xs, marginRight: -6 },
  note: { fontSize: font.small },
  shrink: { flexShrink: 1 },
  reasoning: { gap: spacing.xs },
  reasoningHead: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    minHeight: 28,
    alignSelf: "flex-start",
  },
  reasoningLabel: { fontSize: font.small + 1, fontWeight: "500" },
  reasoningText: {
    fontSize: font.small + 1,
    lineHeight: 20,
    borderLeftWidth: 2,
    paddingLeft: spacing.md,
  },
});
