import { Stack } from "expo-router";
import { Platform, StyleSheet, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { ModelsTabProvider, useModelsTab } from "@/components/models/ModelsTabContext";
import { useServers } from "@/lib/ServersContext";
import { useMenuHeaderLeft, useStackOptions } from "@/components/shell/Header";
import { usePageHeader } from "@/components/shell/PageHeader";
import { MODELS_MAX_WIDTH } from "@/components/models/navigation";
import { DeletedBanner } from "@/components/models/StorageSummary";
import { spacing, useTheme } from "@/lib/theme";

// Above the Stack, so a deletion on the list, a card, or a variant sheet is
// confirmed once on every screen size.
function DeletedToast() {
  const { removed, dismissRemoved } = useModelsTab();
  const insets = useSafeAreaInsets();
  if (!removed) return null;
  return (
    <View
      pointerEvents="box-none"
      style={[styles.toastHost, { bottom: Math.max(insets.bottom, spacing.lg) + spacing.md }]}
    >
      <View style={styles.toastWidth}>
        <DeletedBanner removed={removed} onDismiss={dismissRemoved} />
      </View>
    </View>
  );
}

export default function Layout() {
  const menu = useMenuHeaderLeft();
  const stack = useStackOptions({ sides: true });
  const c = useTheme();
  const { active } = useServers();
  // The desktop header, over the list and card.
  const page = usePageHeader(MODELS_MAX_WIDTH);
  return (
    // Keyed by server: another computer's models, cards and pull start from nothing.
    <ModelsTabProvider key={active?.url ?? ""}>
      <View style={styles.root}>
        <Stack screenOptions={{ ...stack, ...page }}>
          <Stack.Screen name="index" options={{ title: "Models", ...menu }} />
          <Stack.Screen name="[name]" options={{ title: "" }} />
          <Stack.Screen
            name="variants"
            options={{
              title: "Pick a version",
              // A sheet on iOS, over the page and not beside the safe area;
              // on Android a sheet sits under the native tab bar, so the
              // picker is a screen of its own there.
              ...(Platform.OS === "ios"
                ? {
                    presentation: "formSheet",
                    sheetAllowedDetents: [0.6, 1],
                    sheetGrabberVisible: true,
                    contentStyle: { backgroundColor: c.background },
                  }
                : {}),
            }}
          />
        </Stack>
        <DeletedToast />
      </View>
    </ModelsTabProvider>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  toastHost: {
    position: "absolute",
    left: 0,
    right: 0,
    alignItems: "center",
    paddingHorizontal: spacing.lg,
    zIndex: 10,
  },
  toastWidth: { width: "100%", maxWidth: 560 },
});
