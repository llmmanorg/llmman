// An attached text file: icon, name and size.

import { StyleSheet, Text, View, type StyleProp, type ViewStyle } from "react-native";

import { Icon } from "@/components/Icon";
import { sizeLabel, type AttachedFile } from "@/lib/files";
import { font, spacing, useTheme } from "@/lib/theme";

export function FileChip({
  file,
  nameColor,
  style,
  accessibilityLabel,
}: {
  file: AttachedFile;
  nameColor: string;
  style: StyleProp<ViewStyle>;
  accessibilityLabel?: string;
}) {
  const c = useTheme();
  return (
    <View style={[styles.chip, style]} accessibilityLabel={accessibilityLabel}>
      <Icon name={{ ios: "doc.text", android: "description" }} color={c.textMuted} size={18} />
      <View style={{ flexShrink: 1 }}>
        <Text style={{ color: nameColor, fontSize: font.small + 1, fontWeight: "600" }} numberOfLines={1}>
          {file.name}
        </Text>
        <Text style={{ color: c.textMuted, fontSize: font.small - 1 }}>
          {sizeLabel(file.bytes)}
          {file.truncated ? " · truncated" : ""}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  chip: { flexDirection: "row", alignItems: "center", gap: spacing.sm, paddingHorizontal: spacing.md },
});
