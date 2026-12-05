// Full-screen QR scanner for the pairing code `llmman pair` and the web UI's
// Connect a phone show. Calls `onPairing` once with a parsed code; anything
// else shows a message and keeps scanning. Nothing on the web
// (QrScanner.web.tsx): there the page is usually served by llmman itself.

import { CameraView, useCameraPermissions, type BarcodeScanningResult } from "expo-camera";
import { useEffect, useRef, useState } from "react";
import { AppState, Linking, Modal, Pressable, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";

import { parsePairUri, type PairingInfo } from "@/api/pairing";
import { Icon } from "@/components/Icon";
import { Button } from "@/components/ui";
import { font, radius, spacing, useTheme } from "@/lib/theme";

export function QrScanner({
  visible,
  onClose,
  onPairing,
}: {
  visible: boolean;
  onClose: () => void;
  onPairing: (info: PairingInfo) => void;
}) {
  return (
    <Modal visible={visible} animationType="slide" presentationStyle="fullScreen" onRequestClose={onClose}>
      {/* A Modal is a separate native root: it needs its own provider for the insets. */}
      <SafeAreaProvider>
        {visible ? <ScannerBody onClose={onClose} onPairing={onPairing} /> : null}
      </SafeAreaProvider>
    </Modal>
  );
}

function ScannerBody({
  onClose,
  onPairing,
}: {
  onClose: () => void;
  onPairing: (info: PairingInfo) => void;
}) {
  const c = useTheme();
  const [permission, requestPermission, getPermission] = useCameraPermissions();
  // Back from Settings, where the camera may have been allowed meanwhile.
  useEffect(() => {
    const sub = AppState.addEventListener("change", (s) => s === "active" && void getPermission());
    return () => sub.remove();
  }, [getPermission]);
  const [message, setMessage] = useState<string | null>(null);
  // The camera reports the same code many times a second: handle one.
  const done = useRef(false);
  const lastBad = useRef("");

  const onScanned = ({ data }: BarcodeScanningResult) => {
    if (done.current || data === lastBad.current) return;
    const parsed = parsePairUri(data);
    if (parsed.ok) {
      done.current = true;
      onPairing(parsed.value);
    } else {
      lastBad.current = data;
      setMessage(parsed.error);
    }
  };

  let body;
  if (!permission) {
    body = null;
  } else if (!permission.granted) {
    body = (
      <View style={styles.center}>
        <Text style={[styles.title, { color: c.text }]}>Camera access</Text>
        <Text style={[styles.text, { color: c.textMuted }]}>
          llmman needs the camera to scan the pairing code your computer shows: llmman pair, or the web
          UI&apos;s Settings → Connect a phone.
        </Text>
        {permission.canAskAgain ? (
          <Button title="Allow camera" onPress={requestPermission} />
        ) : (
          <Button title="Open Settings" onPress={() => Linking.openSettings()} />
        )}
      </View>
    );
  } else {
    body = (
      <View style={styles.cameraWrap}>
        <CameraView
          style={StyleSheet.absoluteFill}
          facing="back"
          barcodeScannerSettings={{ barcodeTypes: ["qr"] }}
          onBarcodeScanned={onScanned}
          accessibilityLabel="Camera viewfinder"
        />
        <View style={styles.frame} pointerEvents="none" />
        <View style={[styles.caption, { backgroundColor: "rgba(0,0,0,0.6)" }]}>
          <Text style={styles.captionText} accessibilityLiveRegion="polite">
            {message ?? "Point the camera at the pairing code on your computer."}
          </Text>
        </View>
      </View>
    );
  }

  return (
    <SafeAreaView style={[styles.root, { backgroundColor: c.background }]} edges={["top", "bottom"]}>
      <View style={styles.header}>
        <Text style={[styles.headerTitle, { color: c.text }]} accessibilityRole="header">
          Scan QR code
        </Text>
        <Pressable
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel="Close scanner"
          hitSlop={12}
        >
          <Icon name={{ ios: "xmark.circle.fill", android: "close" }} color={c.textMuted} size={28} />
        </Pressable>
      </View>
      {body}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
  },
  headerTitle: { fontSize: font.title, fontWeight: "700" },
  center: { flex: 1, justifyContent: "center", padding: spacing.xl, gap: spacing.lg },
  title: { fontSize: font.title, fontWeight: "700" },
  text: { fontSize: font.body, lineHeight: 22 },
  cameraWrap: { flex: 1, overflow: "hidden", alignItems: "center", justifyContent: "center" },
  frame: {
    width: 240,
    height: 240,
    borderRadius: radius.lg,
    borderWidth: 3,
    borderColor: "rgba(255,255,255,0.9)",
  },
  caption: {
    position: "absolute",
    left: spacing.lg,
    right: spacing.lg,
    bottom: spacing.xl,
    borderRadius: radius.md,
    padding: spacing.md,
  },
  captionText: { color: "#FFFFFF", fontSize: font.small + 1, textAlign: "center", lineHeight: 20 },
});
