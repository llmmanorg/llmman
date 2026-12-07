// One way of signing in, drawn by the daemon's `kind`.
// The secret a field holds is sent once and cleared; nothing here keeps it.

import * as Clipboard from "expo-clipboard";
import { useEffect, useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import type { LoginInput, LoginMethod, LoginRequest } from "@/api/logins";
import { Countdown, useNow } from "@/components/login/Countdown";
import { Button, Field, Notice } from "@/components/ui";
import { plainSummary } from "@/lib/loginMethods";
import type { SessionState } from "@/lib/loginSession";
import { openUrl } from "@/lib/openUrl";
import { keyPage } from "@/lib/providerLinks";
import { font, radius, spacing, useTheme } from "@/lib/theme";

export interface PanelProps {
  method: LoginMethod;
  provider: { id: string; name: string };
  state: SessionState;
  start(request: LoginRequest & { method: string }): void;
  cancel(): void;
  reset(): void;
  /** Where "this computer" is, for words: "this phone", or the server's name. */
  where: string;
  now?: number;
}

/** The state when it is about this method; idle otherwise. */
function mine(state: SessionState, method: LoginMethod): SessionState {
  return state.phase !== "idle" && state.method === method.name ? state : { phase: "idle" };
}

export function MethodPanel(props: PanelProps) {
  const { method } = props;
  if (method.unavailable) {
    return (
      <Notice tone="info" title="Not from here">
        {method.unavailable}
      </Notice>
    );
  }
  switch (method.kind) {
    case "secret":
      return <SecretPanel {...props} />;
    case "device":
      return <DevicePanel {...props} />;
    case "browser":
      return <BrowserPanel {...props} />;
    case "local":
      return <LocalPanel {...props} />;
  }
}

function FailedNotice({ state }: { state: SessionState }) {
  return state.phase === "failed" ? (
    <Notice tone="error" title={state.message}>
      {state.detail ?? ""}
    </Notice>
  ) : null;
}

function StartOrRetry({
  state,
  title,
  onStart,
  onRetry,
}: {
  state: SessionState;
  title: string;
  onStart: () => void;
  onRetry: () => void;
}) {
  if (state.phase === "failed" || state.phase === "cancelled") {
    return (
      <>
        {state.phase === "failed" ? (
          <FailedNotice state={state} />
        ) : (
          <Notice tone="info">The sign-in was cancelled.</Notice>
        )}
        <Button title="Try again" kind="secondary" onPress={onRetry} />
      </>
    );
  }
  const starting = state.phase === "starting";
  return <Button title={title} onPress={onStart} busy={starting} disabled={starting} />;
}

type Request = LoginRequest & { method: string };
const keyOf = (i: LoginInput) => `${i.field}:${i.name}`;

function useInputs(method: LoginMethod) {
  const [values, setValues] = useState<Record<string, string>>({});
  const value = (i: LoginInput) => values[keyOf(i)] ?? "";
  return {
    value,
    set: (i: LoginInput, v: string) => setValues((s) => ({ ...s, [keyOf(i)]: v })),
    clear: () => setValues({}),
    complete: method.inputs.every((i) => !i.required || !!value(i).trim()),
    request(): Request {
      const request: Request = { method: method.name };
      const params: Record<string, string> = {};
      for (const i of method.inputs) {
        const v = value(i).trim();
        if (!v) continue;
        if (i.field === "param") params[i.name] = v;
        else if (i.field === "token") request.token = v;
        else request[i.field] = v;
      }
      if (Object.keys(params).length) request.params = params;
      return request;
    },
  };
}

function InputFields({ inputs, form }: { inputs: LoginInput[]; form: ReturnType<typeof useInputs> }) {
  return inputs.map((i) => (
    <Field
      key={keyOf(i)}
      label={i.label + (i.required ? "" : " (optional)")}
      value={form.value(i)}
      onChangeText={(v) => form.set(i, v)}
    />
  ));
}

function SecretPanel({ method, provider, state, start, where }: PanelProps) {
  const c = useTheme();
  const form = useInputs(method);
  const own = mine(state, method);
  const busy = own.phase === "starting";
  const done = own.phase === "done";
  // Sent: the fields and what they held are gone, whatever happens next.
  const [wasDone, setWasDone] = useState(false);
  if (done !== wasDone) {
    setWasDone(done);
    if (done) form.clear();
  }
  const token = method.inputs.find((i) => i.field === "token");
  const page = method.name === "key" ? keyPage(provider.id) : undefined;

  const paste = async () => {
    const text = await Clipboard.getStringAsync().catch(() => "");
    if (text && token) form.set(token, text.trim());
  };

  return (
    <View style={styles.panel}>
      {method.name === "setup-token" ? (
        <Text style={[styles.body, { color: c.textMuted }]}>
          This uses your Claude subscription. On a computer with Claude Code, run{" "}
          <Text style={{ fontFamily: font.mono, color: c.text }}>claude setup-token</Text> and paste the token
          it prints (it starts with sk-ant-oat01-).
        </Text>
      ) : method.name !== "key" ? (
        <Text style={[styles.body, { color: c.textMuted }]}>{plainSummary(method.summary)}</Text>
      ) : null}
      <InputFields inputs={method.inputs.filter((i) => i !== token)} form={form} />
      {token ? (
        <Field
          label={token.label}
          value={form.value(token)}
          onChangeText={(v) => form.set(token, v)}
          secure
          autoComplete="off"
          placeholder={method.name === "setup-token" ? "sk-ant-oat01-" : token.label}
          onSubmitEditing={() => form.complete && !busy && start(form.request())}
          accessibilityHint={`Sent once to ${where} and kept there, not on this device`}
        />
      ) : null}
      {page ? (
        <Pressable
          onPress={() => void openUrl(page.url)}
          accessibilityRole="link"
          accessibilityLabel={`Get a key at ${page.label}`}
          hitSlop={8}
        >
          <Text style={{ color: c.accent, fontSize: font.small + 1 }}>Get a key at {page.label}</Text>
        </Pressable>
      ) : null}
      <FailedNotice state={own} />
      <View style={styles.buttons}>
        {token ? (
          <Button title="Paste" kind="secondary" onPress={() => void paste()} style={styles.half} />
        ) : null}
        <Button
          title="Save"
          onPress={() => start(form.request())}
          busy={busy}
          disabled={!form.complete || busy}
          style={styles.half}
        />
      </View>
      <Text style={[styles.fine, { color: c.textMuted }]}>
        Sent once to {where} and kept there, readable only by its owner. This device does not keep it.
      </Text>
    </View>
  );
}

function DevicePanel({ method, provider, state, start, cancel, reset, now }: PanelProps) {
  const c = useTheme();
  const own = mine(state, method);
  const [copied, setCopied] = useState(false);
  const ticking = useNow(now === undefined && own.phase === "pending");
  const clockNow = now ?? ticking;
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 2000);
    return () => clearTimeout(t);
  }, [copied]);
  const begin = () => start({ method: method.name });
  const retry = () => {
    reset();
    begin();
  };

  if (own.phase === "pending" && own.step.kind === "device") {
    const { user_code: code, url } = own.step;
    return (
      <View style={styles.panel}>
        <Text style={[styles.body, { color: c.textMuted }]}>
          Open the sign-in page, sign in to {provider.name} and enter this code:
        </Text>
        <Text
          selectable
          style={[styles.code, { color: c.text, backgroundColor: c.surface, borderColor: c.border }]}
          accessibilityLabel={`Your code is ${code.split("").join(" ")}`}
          testID="device-code"
        >
          {code}
        </Text>
        <View style={styles.buttons}>
          <Button
            title={copied ? "Copied" : "Copy"}
            kind="secondary"
            onPress={() => {
              void Clipboard.setStringAsync(code);
              setCopied(true);
            }}
            style={styles.half}
          />
          <Button title="Open sign-in page" onPress={() => void openUrl(url)} style={styles.half} />
        </View>
        <Countdown expiresAt={own.expiresAt} now={clockNow} />
        {own.expiresAt !== null && own.expiresAt <= clockNow ? (
          <Button title="Try again" kind="secondary" onPress={retry} />
        ) : (
          <Button title="Cancel" kind="plain" onPress={cancel} />
        )}
      </View>
    );
  }
  return (
    <View style={styles.panel}>
      <Text style={[styles.body, { color: c.textMuted }]}>{plainSummary(method.summary)}</Text>
      <StartOrRetry state={own} title={`Sign in with ${provider.name}`} onStart={begin} onRetry={retry} />
    </View>
  );
}

function BrowserPanel({ method, provider, state, start, cancel, reset }: PanelProps) {
  const c = useTheme();
  const own = mine(state, method);
  const form = useInputs(method);
  const begin = () => start(form.request());
  const retry = () => {
    reset();
    begin();
  };
  // The page opens on its own once; the button is for a browser that did not.
  const flow = own.phase === "pending" ? own.flow : null;
  useEffect(() => {
    if (flow && own.phase === "pending" && own.step.kind === "browser") void openUrl(own.step.url);
    // Once per flow, not at every poll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [flow]);

  if (own.phase === "pending" && own.step.kind === "browser") {
    const url = own.step.url;
    return (
      <View style={styles.panel}>
        <Text style={[styles.body, { color: c.textMuted }]}>
          Finish signing in to {provider.name} in your browser. When you are done it comes back here by
          itself.
        </Text>
        <Button title="Open sign-in page" onPress={() => void openUrl(url)} />
        <Countdown expiresAt={null} label="Waiting for the browser to come back" />
        <Button title="Cancel" kind="plain" onPress={cancel} />
      </View>
    );
  }
  return (
    <View style={styles.panel}>
      <Text style={[styles.body, { color: c.textMuted }]}>{plainSummary(method.summary)}</Text>
      <InputFields inputs={method.inputs} form={form} />
      <StartOrRetry state={own} title={`Sign in with ${provider.name}`} onStart={begin} onRetry={retry} />
    </View>
  );
}

function LocalPanel({ method, state, start, where }: PanelProps) {
  const c = useTheme();
  const own = mine(state, method);
  const form = useInputs(method);
  const busy = own.phase === "starting";
  return (
    <View style={styles.panel}>
      <Text style={[styles.body, { color: c.textMuted }]}>{plainSummary(method.summary)}</Text>
      <Text style={[styles.fine, { color: c.textMuted }]}>
        This reads files and tools on {where}, not on the device you are holding.
      </Text>
      <InputFields inputs={method.inputs} form={form} />
      <FailedNotice state={own} />
      <Button
        title="Use this"
        onPress={() => start(form.request())}
        busy={busy}
        disabled={!form.complete || busy}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.md },
  body: { fontSize: font.small + 1, lineHeight: 20 },
  fine: { fontSize: font.small, lineHeight: 18 },
  buttons: { flexDirection: "row", gap: spacing.sm },
  half: { flex: 1 },
  code: {
    fontFamily: font.mono,
    fontSize: 34,
    letterSpacing: 4,
    fontWeight: "700",
    textAlign: "center",
    paddingVertical: spacing.lg,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
    overflow: "hidden",
  },
});
