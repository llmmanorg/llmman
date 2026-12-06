// A provider's sign-in (components/login/SignIn.tsx); what is entered goes to the computer running llmman, never kept on this device.

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { ScrollView, Text } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { SignIn } from "@/components/login/SignIn";
import { alert } from "@/lib/alert";
import { modelAfterSignIn } from "@/lib/afterSignIn";
import type { CredentialInfo } from "@/lib/credentialText";
import { finishSetup } from "@/lib/firstRun";
import { useLoginSession } from "@/lib/useLoginSession";
import { useModels } from "@/lib/ModelsContext";
import { providerLabel } from "@/lib/providerLinks";
import { useServers } from "@/lib/ServersContext";
import { confirmSignOut } from "@/lib/signOut";
import { font, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { whereLabel } from "@/lib/where";

export default function ProviderSignIn() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const {
    id = "",
    name = "",
    then,
  } = useLocalSearchParams<{ id: string; name: string; env?: string; then?: string }>();
  const { client, active } = useServers();
  const models = useModels();
  const label = providerLabel(id, name || id);
  const { session, state } = useLoginSession(id);
  const [info, setInfo] = useState<CredentialInfo | null>(null);
  const [signingOut, setSigningOut] = useState(false);
  const where = whereLabel(active);
  const left = useRef(false);

  const loadInfo = useCallback(() => {
    if (!client) return;
    client.providerInfo(id).then(setInfo, () => setInfo(null));
  }, [client, id]);
  useEffect(loadInfo, [loadInfo]);

  const done = state.phase === "done" ? state.result : null;
  useEffect(() => {
    if (!done || !client || left.current) return;
    left.current = true;
    void (async () => {
      const ref = await modelAfterSignIn(client, id);
      await models.refresh();
      if (ref && (then === "chat" || !models.selected)) models.select(ref);
      if (active) finishSetup(active.url, false);
      if (done.env_override && done.key_env) {
        alert(
          "Signed in, but not in use",
          `${done.key_env} is set on ${where}, and it is used instead of this login.`,
        );
      }
      if (then === "chat") router.dismissTo("/");
      else router.back();
    })();
    // Once per success.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [done]);

  const signOut = () =>
    confirmSignOut({
      client,
      active,
      id,
      label,
      where,
      onBusy: setSigningOut,
      onSignedOut: () => {
        void models.refresh();
        loadInfo();
      },
    });

  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <Stack.Screen options={{ title: label }} />
      <ScrollView
        contentContainerStyle={[{ padding: spacing.xl, gap: spacing.lg }, readable]}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={{ color: c.textMuted, fontSize: font.small + 1, lineHeight: 20 }}>
          Sign in to {label}. What you enter is sent once to {where} and kept there, not on this device.
        </Text>
        <SignIn
          provider={{ id, name: label }}
          session={session}
          state={state}
          credential={info}
          onSignOut={signOut}
          signingOut={signingOut}
        />
      </ScrollView>
    </KeyboardAvoidingView>
  );
}
