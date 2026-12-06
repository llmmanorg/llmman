// The "+" button's sheet; rows say what the model in use cannot take.

import { useEffect, useState } from "react";
import { Platform, Pressable, StyleSheet, Text, View } from "react-native";

import { Icon, type IconName } from "@/components/Icon";
import { Sheet } from "@/components/Sheet";
import { FILES_NOTE } from "@/lib/files";
import { font, radius, spacing, useTheme } from "@/lib/theme";

export function AttachSheet({
  visible,
  onClose,
  canAttachImages,
  canCreate,
  createLabel,
  onCamera,
  onPhotos,
  onFiles,
  onCreate,
}: {
  visible: boolean;
  onClose: () => void;
  canAttachImages: boolean;
  /** The server has a media generation model. */
  canCreate: boolean;
  createLabel?: string;
  onCamera: () => void;
  onPhotos: () => void;
  onFiles: () => void;
  onCreate: () => void;
}) {
  const images = canAttachImages ? undefined : "This model does not take images.";

  // A native picker cannot open over a sheet on iOS: the sheet closes first.
  const [pending, setPending] = useState<(() => void) | null>(null);
  useEffect(() => {
    if (visible || !pending) return;
    const timer = setTimeout(
      () => {
        pending();
        setPending(null);
      },
      Platform.OS === "ios" ? 350 : 0,
    );
    return () => clearTimeout(timer);
  }, [visible, pending]);
  const choose = (run: () => void) => {
    setPending(() => run);
    onClose();
  };

  return (
    <Sheet visible={visible} onClose={onClose} cardWidth={480} bottomExtra={spacing.sm} gap={2}>
      {Platform.OS === "web" ? null : (
        <Item
          icon={{ ios: "camera", android: "photo_camera" }}
          title="Camera"
          note={images ?? "Take a photo for this chat"}
          disabled={!canAttachImages}
          onPress={() => choose(onCamera)}
        />
      )}
      <Item
        icon={{ ios: "photo", android: "image" }}
        title="Photos"
        note={images ?? "Choose pictures"}
        disabled={!canAttachImages}
        onPress={() => choose(onPhotos)}
      />
      <Item
        icon={{ ios: "doc.text", android: "description" }}
        title="Files"
        note={FILES_NOTE}
        onPress={() => choose(onFiles)}
      />
      {canCreate ? (
        <Item
          icon={{ ios: "paintbrush", android: "brush" }}
          title="Create image or video"
          note={createLabel ? `Switch this chat to ${createLabel}` : "Use a media generation model"}
          onPress={() => choose(onCreate)}
        />
      ) : null}
    </Sheet>
  );
}

function Item({
  icon,
  title,
  note,
  disabled = false,
  onPress,
}: {
  icon: IconName;
  title: string;
  note: string;
  disabled?: boolean;
  onPress: () => void;
}) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      accessibilityRole="button"
      accessibilityLabel={title}
      accessibilityHint={note}
      accessibilityState={{ disabled }}
      style={({ pressed }) => [
        styles.item,
        { opacity: disabled ? 0.45 : 1, backgroundColor: pressed ? c.surface : "transparent" },
      ]}
    >
      <View style={[styles.iconWrap, { backgroundColor: c.surface }]}>
        <Icon name={icon} color={c.text} size={22} />
      </View>
      <View style={styles.text}>
        <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }}>{title}</Text>
        <Text style={{ color: c.textMuted, fontSize: font.small, lineHeight: 18 }}>{note}</Text>
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  item: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingVertical: spacing.sm + 2,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.lg,
    minHeight: 60,
  },
  iconWrap: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center" },
  text: { flex: 1, gap: 1 },
});
