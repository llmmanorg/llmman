// An opened llmman://pair link (`llmman pair`, or the web UI's Connect a
// phone): the server and its one-time code, prefilled. Pairing waits for
// the user's tap.

import { router, useLocalSearchParams } from "expo-router";
import { ScrollView } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { normalizeCode } from "@/api/pairing";
import { normalizeServerUrl } from "@/api/serverUrl";
import { ConnectForm } from "@/components/ConnectForm";
import { readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function Pair() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const params = useLocalSearchParams<{ url?: string; code?: string; name?: string }>();
  const url = normalizeServerUrl(params.url ?? "");
  const initial = {
    url: url.ok ? url.value : (params.url ?? ""),
    code: normalizeCode(params.code ?? ""),
    ...(params.name ? { name: params.name } : {}),
  };
  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <ScrollView
        contentContainerStyle={[{ padding: spacing.xl }, readable]}
        keyboardShouldPersistTaps="handled"
      >
        <ConnectForm initial={initial} onConnected={() => router.dismissTo("/")} />
      </ScrollView>
    </KeyboardAvoidingView>
  );
}
