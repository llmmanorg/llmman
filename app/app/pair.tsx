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
  const params = useLocalSearchParams<{
    url?: string | string[];
    code?: string | string[];
    name?: string | string[];
  }>();
  const raw = { url: first(params.url), code: first(params.code), name: first(params.name) };
  const url = normalizeServerUrl(raw.url);
  const initial = {
    url: url.ok ? url.value : raw.url,
    code: normalizeCode(raw.code),
    ...(raw.name ? { name: raw.name } : {}),
  };
  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <ScrollView
        contentContainerStyle={[{ padding: spacing.xl }, readable]}
        keyboardShouldPersistTaps="handled"
      >
        {/* Keyed by the link: another one opened over this screen starts afresh. */}
        <ConnectForm
          key={JSON.stringify(initial)}
          initial={initial}
          onConnected={() => router.dismissTo("/")}
        />
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

/** A parameter given more than once arrives as an array: the first, as the scanner reads it. */
function first(v: string | string[] | undefined): string {
  return (Array.isArray(v) ? v[0] : v) ?? "";
}
