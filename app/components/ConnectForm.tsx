// Add a server: scan its pairing QR code, or type the address and an API
// key or a one-time pairing code, which is traded for this device's own
// token. Pairing is not asked about first: a daemon with keys answers
// /llmman/connect only with one, so an older daemon's refusal is what says
// it has no pairing. The connection is tested before anything is saved.

import Constants from "expo-constants";
import { useEffect, useRef, useState } from "react";
import { Platform, StyleSheet, Text, View, type TextInputInstance } from "react-native";

import { isAbort } from "@/api/client";
import { normalizeCode, type PairingInfo } from "@/api/pairing";
import { normalizeServerUrl } from "@/api/serverUrl";
import { Icon } from "@/components/Icon";
import { Segments } from "@/components/models/bits";
import { QrScanner } from "@/components/QrScanner";
import { Button, Field, Notice } from "@/components/ui";
import { checkServer, redeemCode, type ConnectOutcome } from "@/lib/connect";
import { useServers } from "@/lib/ServersContext";
import { font, spacing, useTheme } from "@/lib/theme";

/** A failed attempt, and whether it sent a key ("Wrong API key" vs "API key needed"). */
type Failure = Extract<ConnectOutcome, { ok: false }> & { triedKey: boolean };

export function ConnectForm({
  initial,
  onConnected,
}: {
  /** Prefill from an opened llmman://pair link, which waits for the user's tap. */
  initial?: PairingInfo;
  onConnected: () => void;
}) {
  const c = useTheme();
  const { save, servers } = useServers();
  const [address, setAddress] = useState(initial?.url ?? "");
  const [key, setKey] = useState("");
  const [mode, setMode] = useState<"key" | "code">(initial ? "code" : "key");
  const [code, setCode] = useState(initial?.code ?? "");
  const [deviceName, setDeviceName] = useState(defaultDeviceName);
  const [name, setName] = useState(initial?.name ?? "");
  const [scanning, setScanning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);
  const abort = useRef<AbortController | null>(null);
  const keyInput = useRef<TextInputInstance>(null);
  // A token a code was already traded for: a code works once, so when the
  // check after it fails, trying again checks with this token instead.
  const [issued, setIssued] = useState<{ url: string; code: string; token: string } | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  const connect = async (entry: { address: string; key: string; name: string; code?: string }) => {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    setFailure(null);
    try {
      const pairing = entry.code !== undefined;
      let check = { address: entry.address, key: entry.key };
      if (pairing) {
        const url = normalizeServerUrl(entry.address);
        let token =
          url.ok && issued?.url === url.value && issued.code === normalizeCode(entry.code!) ? issued : null;
        if (!token) {
          const redeemed = await redeemCode(
            { address: entry.address, code: entry.code!, deviceName },
            { signal: controller.signal },
          );
          if (!redeemed.ok) {
            setFailure({ ...redeemed, triedKey: true });
            if (redeemed.field === "key") keyInput.current?.focus();
            return;
          }
          token = { url: redeemed.url, code: redeemed.code, token: redeemed.token };
          setIssued(token);
        }
        check = { address: token.url, key: token.token };
      }
      const outcome = await checkServer(check, { signal: controller.signal });
      if (!outcome.ok) {
        setFailure({ ...outcome, triedKey: pairing || Boolean(entry.key.trim()) });
        if (outcome.field === "key") keyInput.current?.focus();
        return;
      }
      await save({ url: outcome.url, key: outcome.key, ...(entry.name ? { name: entry.name } : {}) });
      setIssued(null);
      onConnected();
    } catch (e) {
      if (!isAbort(e)) {
        setFailure({ ok: false, field: null, problem: "server-error", message: String(e), triedKey: false });
      }
    } finally {
      if (abort.current === controller) {
        abort.current = null;
        setBusy(false);
      }
    }
  };

  const onScanned = (info: PairingInfo) => {
    setScanning(false);
    setAddress(info.url);
    setCode(info.code);
    setName(info.name ?? "");
    setMode("code");
    void connect({ address: info.url, key: "", name: info.name ?? "", code: info.code });
  };

  const cancel = () => {
    abort.current?.abort();
    abort.current = null;
    setBusy(false);
  };

  const submit = () => void connect({ address, key, name, ...(mode === "code" ? { code } : {}) });

  const typed = normalizeServerUrl(address);
  const known = typed.ok && servers.some((s) => s.url === typed.value);
  // With a token already issued for this code, a retry sends no name.
  const named =
    mode === "code" && typed.ok && issued?.url === typed.value && issued.code === normalizeCode(code);

  return (
    <View style={styles.root}>
      {initial ? (
        <Notice tone="info" title="Opened from a link">
          Check that this is your computer&apos;s address before pairing. Nothing is saved until you tap Pair.
        </Notice>
      ) : null}

      {Platform.OS !== "web" ? (
        <>
          <Button
            title="Scan QR code"
            kind="secondary"
            onPress={() => setScanning(true)}
            disabled={busy}
            accessibilityHint="Opens the camera to scan a pairing code from llmman"
            icon={<Icon name={{ ios: "qrcode.viewfinder", android: "qr_code_scanner" }} color={c.text} />}
          />
          <Text style={[styles.pairHint, { color: c.textMuted }]}>
            On the computer, run llmman pair, or open the web UI&apos;s Settings and choose Connect a phone.
            Then scan the code it shows.
          </Text>
          <Text style={[styles.or, { color: c.textMuted }]}>or enter it by hand</Text>
        </>
      ) : null}

      <Field
        label="Address"
        value={address}
        onChangeText={(t) => {
          setAddress(t);
          if (failure?.field === "address") setFailure(null);
        }}
        placeholder="192.168.1.20:17434"
        keyboardType="url"
        textContentType="URL"
        returnKeyType="next"
        onSubmitEditing={() => keyInput.current?.focus()}
        editable={!busy}
        error={failure?.field === "address" && failure.problem === "invalid" ? failure.message : null}
        hint="The computer running llmman serve, as host:port"
      />
      <Segments
        options={[
          { value: "key", label: "API key" },
          { value: "code", label: "Pairing code" },
        ]}
        value={mode}
        onChange={(m) => {
          setMode(m);
          setFailure(null);
        }}
        label="Sign in with"
        inset={0}
      />
      {mode === "key" ? (
        <Field
          ref={keyInput}
          label="API key"
          value={key}
          onChangeText={(t) => {
            setKey(t);
            if (failure?.field === "key") setFailure(null);
          }}
          placeholder="From LLMMAN_API_KEYS"
          secure
          textContentType="password"
          returnKeyType="go"
          onSubmitEditing={submit}
          editable={!busy}
          hint="Leave empty if the server has no keys"
        />
      ) : (
        <>
          <Field
            ref={keyInput}
            label="Pairing code"
            value={code}
            onChangeText={(t) => {
              setCode(t);
              if (failure?.field === "key") setFailure(null);
            }}
            placeholder="e.g. GM53-07Z3"
            autoCapitalize="characters"
            autoCorrect={false}
            returnKeyType="go"
            onSubmitEditing={submit}
            editable={!busy}
            error={failure?.field === "key" && failure.problem === "invalid" ? failure.message : null}
            hint="On the computer: llmman pair, or the web UI's Settings → Connect a phone. Codes last 5 minutes."
          />
          <Field
            label="This device's name"
            value={deviceName}
            onChangeText={setDeviceName}
            autoCorrect={false}
            editable={!busy && !named}
            hint={
              named
                ? "Already sent with this code. A new code can take another name."
                : "How the computer lists this device, so you can revoke it later."
            }
          />
        </>
      )}

      {failure && failure.problem !== "invalid" ? (
        <Notice tone="error" title={titleFor(failure, failure.triedKey)}>
          {failure.message}
        </Notice>
      ) : null}

      {busy ? (
        <View style={styles.row}>
          <Button title="Connecting…" busy onPress={() => {}} style={styles.flex} />
          <Button title="Cancel" kind="secondary" onPress={cancel} />
        </View>
      ) : (
        <Button
          title={mode === "code" ? "Pair" : known ? "Update server" : "Connect"}
          onPress={submit}
          disabled={!address.trim() || (mode === "code" && !code.trim())}
        />
      )}

      <QrScanner visible={scanning} onClose={() => setScanning(false)} onPairing={onScanned} />
    </View>
  );
}

function titleFor(f: Failure, triedKey: boolean): string {
  switch (f.problem) {
    case "unauthorized":
      return f.message.includes("code") ? "Pairing failed" : triedKey ? "Wrong API key" : "API key needed";
    case "unreachable":
      return "Can't reach the server";
    case "timeout":
      return "No answer";
    case "not-llmman":
      return f.message.includes("pair") ? "Can't pair" : "Not llmman";
    default:
      return "Couldn't connect";
  }
}

const styles = StyleSheet.create({
  root: { gap: spacing.lg },
  or: { textAlign: "center", fontSize: font.small },
  pairHint: { textAlign: "center", fontSize: font.small },
  row: { flexDirection: "row", gap: spacing.sm },
  flex: { flex: 1 },
});

/** What the computer lists this device as, unless the user names it. */
function defaultDeviceName(): string {
  return Constants.deviceName?.trim() || (Platform.OS === "ios" ? "iPhone" : "Phone");
}
