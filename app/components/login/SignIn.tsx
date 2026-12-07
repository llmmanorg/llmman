// A provider's sign-in laid out from the daemon's methods: tabs, "Other ways to sign in", "Advanced".
// Each method is drawn by its kind (MethodPanel).

import { useEffect, useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { explain } from "@/api/errors";
import { loginMethods, type LoginMethods } from "@/api/logins";
import { MethodPanel } from "@/components/login/MethodPanel";
import { Button, Notice } from "@/components/ui";
import { credentialLine, type CredentialInfo } from "@/lib/credentialText";
import { arrangeMethods, methodLabel, methodTitle } from "@/lib/loginMethods";
import type { LoginSession, SessionState } from "@/lib/loginSession";
import { providerLabel } from "@/lib/providerLinks";
import { useServers } from "@/lib/ServersContext";
import { font, radius, spacing, useTheme } from "@/lib/theme";
import { whereLabel } from "@/lib/where";

export function SignIn({
  provider,
  session,
  state,
  credential,
  onSignOut,
  signingOut,
}: {
  provider: { id: string; name: string };
  session: LoginSession | null;
  state: SessionState;
  credential: CredentialInfo | null;
  onSignOut(): void;
  signingOut: boolean;
}) {
  const c = useTheme();
  const { client, active } = useServers();
  // The answer carries what it answers, so another provider's is never shown.
  const [answer, setAnswer] = useState<{ key: string; methods?: LoginMethods; error?: string } | null>(null);
  const [tab, setTab] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const where = whereLabel(active);

  const key = `${active?.url}\n${provider.id}`;
  useEffect(() => {
    if (!client || !active) return;
    const abort = new AbortController();
    loginMethods(client, provider.id, { signal: abort.signal }).then(
      (methods) => setAnswer({ key, methods }),
      (e) => {
        if (!abort.signal.aborted) setAnswer({ key, error: explain(e, active).title });
      },
    );
    return () => abort.abort();
  }, [client, active, provider.id, key]);
  const methods = answer?.key === key ? (answer.methods ?? null) : null;
  const error = answer?.key === key ? (answer.error ?? null) : null;

  const panelProps = (method: LoginMethods["methods"][number]) => ({
    method,
    provider,
    state,
    where,
    start: (r: Parameters<LoginSession["start"]>[0]) => void session?.start(r),
    cancel: () => void session?.cancel(),
    reset: () => session?.reset(),
  });

  if (error) {
    return (
      <Notice tone="error" title="Couldn't list the sign-in methods">
        {error}
      </Notice>
    );
  }
  if (!methods) {
    return (
      <Text style={{ color: c.textMuted, fontSize: font.small + 1 }} accessibilityLiveRegion="polite">
        Loading sign-in methods
      </Text>
    );
  }
  const arranged = arrangeMethods(provider.id, methods.methods);
  const line = credential ? credentialLine(credential) : null;
  const shown = arranged.tabs.find((m) => m.name === tab) ?? arranged.primary;
  // The one that is running stays in view whatever the tabs say.
  const busyMethod = state.phase === "idle" ? null : state.method;
  const current = arranged.tabs.find((m) => m.name === busyMethod) ?? shown;

  const methodRow = (m: LoginMethods["methods"][number]) => (
    <Collapsible
      key={m.name}
      title={methodTitle(m, providerLabel(provider.id, provider.name))}
      open={open === m.name || busyMethod === m.name}
      onToggle={() => setOpen(open === m.name ? null : m.name)}
    >
      <MethodPanel {...panelProps(m)} />
    </Collapsible>
  );

  return (
    <View style={styles.wrap}>
      {line?.signedIn ? (
        <View style={[styles.status, { backgroundColor: c.surface, borderColor: c.border }]}>
          <Text style={{ color: line.tone === "warn" ? c.warning : c.text, fontSize: font.small + 1 }}>
            {line.text}
          </Text>
          <Button
            title="Sign out"
            kind="danger"
            onPress={onSignOut}
            busy={signingOut}
            disabled={signingOut}
            accessibilityHint={`Removes the stored ${providerLabel(provider.id, provider.name)} login from ${where}`}
          />
        </View>
      ) : null}

      {current ? (
        <View style={styles.block}>
          {arranged.tabs.length > 1 ? (
            <View style={[styles.tabs, { backgroundColor: c.surface }]} accessibilityRole="tablist">
              {arranged.tabs.map((m) => {
                const selected = m.name === current.name;
                return (
                  <Pressable
                    key={m.name}
                    onPress={() => setTab(m.name)}
                    accessibilityRole="tab"
                    accessibilityState={{ selected }}
                    accessibilityLabel={methodLabel(m)}
                    style={[styles.tab, selected && { backgroundColor: c.background }]}
                  >
                    <Text
                      style={{
                        color: selected ? c.text : c.textMuted,
                        fontSize: font.small + 1,
                        fontWeight: selected ? "700" : "500",
                        textAlign: "center",
                      }}
                    >
                      {methodLabel(m)}
                    </Text>
                  </Pressable>
                );
              })}
            </View>
          ) : null}
          <MethodPanel key={current.name} {...panelProps(current)} />
        </View>
      ) : (
        <Notice tone="info" title="No way to sign in from here">
          {`${provider.name} has no sign-in method this device can use. Use another provider, or sign in at the computer running llmman.`}
        </Notice>
      )}

      {arranged.others.length ? (
        <View style={styles.block}>
          <Text style={[styles.heading, { color: c.textMuted }]} accessibilityRole="header">
            Other ways to sign in
          </Text>
          {arranged.others.map(methodRow)}
        </View>
      ) : null}

      {arranged.advanced.length ? (
        <View style={styles.block}>
          <Collapsible
            title="Advanced"
            heading
            open={advanced || arranged.advanced.some((m) => m.name === busyMethod)}
            onToggle={() => setAdvanced((a) => !a)}
          >
            <View style={{ gap: spacing.md }}>{arranged.advanced.map(methodRow)}</View>
          </Collapsible>
        </View>
      ) : null}
    </View>
  );
}

function Collapsible({
  title,
  open,
  onToggle,
  heading = false,
  children,
}: {
  title: string;
  open: boolean;
  onToggle(): void;
  heading?: boolean;
  children: React.ReactNode;
}) {
  const c = useTheme();
  return (
    <View
      style={[
        heading ? null : styles.card,
        !heading && { borderColor: c.border, backgroundColor: c.surface },
      ]}
    >
      <Pressable
        onPress={onToggle}
        accessibilityRole="button"
        accessibilityLabel={title}
        accessibilityState={{ expanded: open }}
        style={[styles.collapseHead, heading && { paddingHorizontal: 0 }]}
      >
        <Text
          style={{
            color: heading ? c.textMuted : c.text,
            fontSize: heading ? font.small + 1 : font.body,
            fontWeight: heading ? "600" : "500",
            flex: 1,
          }}
        >
          {title}
        </Text>
        <Text style={{ color: c.textMuted, fontSize: font.body }}>{open ? "\u2212" : "+"}</Text>
      </Pressable>
      {open ? <View style={heading ? styles.advancedBody : styles.cardBody}>{children}</View> : null}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { gap: spacing.xl },
  block: { gap: spacing.md },
  heading: { fontSize: font.small + 1, fontWeight: "600" },
  status: {
    gap: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
  },
  tabs: { flexDirection: "row", borderRadius: radius.md, padding: 3, gap: 3 },
  tab: {
    flex: 1,
    minHeight: 40,
    borderRadius: radius.md - 2,
    paddingHorizontal: spacing.sm,
    alignItems: "center",
    justifyContent: "center",
  },
  card: { borderRadius: radius.md, borderWidth: StyleSheet.hairlineWidth, overflow: "hidden" },
  collapseHead: {
    minHeight: 48,
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.md,
  },
  cardBody: { paddingHorizontal: spacing.md, paddingBottom: spacing.md },
  advancedBody: { paddingTop: spacing.xs },
});
