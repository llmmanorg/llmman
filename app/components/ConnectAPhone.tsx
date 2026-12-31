// Settings → Connect a phone: "Pair a phone" mints a one-time code and draws
// llmman://pair as a QR code with a countdown, as `llmman pair` does; the
// phone trades the code for a token of its own, and shows up in the paired
// devices below, each with Revoke. Mainly for the web and desktop; on a phone
// or tablet it shows only to the operator (whoever holds the API key), since
// a paired device cannot pair others.

import { useCallback, useEffect, useRef, useState } from "react";
import * as Clipboard from "expo-clipboard";
import { Platform, Pressable, StyleSheet, Text, View } from "react-native";

import { ApiError, type ConnectInfo, type PairedDevice } from "@/api/client";
import { explain } from "@/api/errors";
import { isLoopbackUrl, pairUri } from "@/api/pairing";
import { QrCode } from "@/components/QrCode";
import { Button, Notice } from "@/components/ui";
import { alert } from "@/lib/alert";
import { newId } from "@/lib/id";
import { deviceSeen } from "@/lib/relativeTime";
import { serveCommand } from "@/lib/serveCommand";
import { useServers } from "@/lib/ServersContext";
import { font, radius, spacing, useTheme } from "@/lib/theme";

type Load =
  | { state: "loading" }
  /** Hidden: a daemon without pairing, or a phone that cannot pair others. */
  | { state: "hidden" }
  | { state: "unsupported"; why: string }
  | { state: "ready"; info: ConnectInfo; devices: PairedDevice[]; exe?: string };

interface Pairing {
  code: string;
  expires: number;
  /** Devices already paired when the code was made, to spot the new one. */
  known: Set<string>;
}

export function ConnectAPhone() {
  const c = useTheme();
  const { client, active } = useServers();
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [address, setAddress] = useState("");
  const [pairing, setPairing] = useState<Pairing | null>(null);
  const [left, setLeft] = useState(0);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // The command last copied: the button reads "Copied" only while it still matches.
  const [copied, setCopied] = useState<string | null>(null);
  // The API key the restart command carries: random, and the same for the whole visit.
  const [restartKey] = useState(newId);
  const pairingRef = useRef<Pairing | null>(null);
  useEffect(() => {
    pairingRef.current = pairing;
  }, [pairing]);

  const refresh = useCallback(async () => {
    if (!client || !active) return;
    const web = Platform.OS === "web";
    let info: ConnectInfo | null = null;
    try {
      info = await client.connectInfo();
    } catch {
      info = null;
    }
    // A daemon without pairing (upstream llmman, whose /llmman/connect is a
    // 404) has nothing to show here, on the web too.
    if (!info?.pairing) {
      setLoad({ state: "hidden" });
      return;
    }
    try {
      const devices = await client.listDevices();
      // The server's executable picks the restart command (only needed when it is not reachable).
      const exe = info.reachable
        ? undefined
        : await client.version().then(
            (v) => v.exe,
            () => undefined,
          );
      setLoad({ state: "ready", info, devices, exe });
      // The address a phone can reach: this one when it came over the
      // network, else the first LAN address the daemon reports.
      setAddress((a) => a || addressChoices(info, active.url)[0] || "");
    } catch (e) {
      // A paired device may not manage devices (403): nothing to show it.
      const forbidden = e instanceof ApiError && e.status === 403;
      if (forbidden && !web) setLoad({ state: "hidden" });
      else
        setLoad({
          state: "unsupported",
          why: forbidden
            ? `Only the computer's operator can pair phones. ${explain(e, active).title}`
            : `Couldn't load paired devices: ${explain(e, active).title}`,
        });
    }
  }, [client, active]);

  // Loaded after the first paint: the section appears once the daemon answers.
  useEffect(() => {
    const t = setTimeout(() => void refresh(), 0);
    return () => clearTimeout(t);
  }, [refresh]);

  // The countdown, and every 3 s a look for the device that just paired.
  useEffect(() => {
    if (!pairing || !client) return;
    let ticks = 0;
    const tick = async () => {
      const p = pairingRef.current;
      if (!p) return;
      const s = Math.max(0, Math.round((p.expires - Date.now()) / 1000));
      setLeft(s);
      if (s === 0) {
        setPairing(null);
        setNote("The pairing code expired. Make a new one to pair a phone.");
        return;
      }
      if (ticks++ % 3) return;
      const devices = await client.listDevices().catch(() => null);
      // A new code may have replaced this one meanwhile.
      if (pairingRef.current !== p) return;
      const added = devices?.find((d) => !p.known.has(d.id));
      if (devices && added) {
        setPairing(null);
        setNote(`Paired ${added.name}.`);
        setLoad((l) => (l.state === "ready" ? { ...l, devices } : l));
      }
    };
    void tick();
    const timer = setInterval(() => void tick(), 1000);
    return () => clearInterval(timer);
  }, [pairing, client]);

  const copy = async (text: string) => {
    try {
      await Clipboard.setStringAsync(text);
      setCopied(text);
    } catch {
      setCopied(null);
      setNote("Couldn't copy the command. Select it and copy it by hand.");
    }
  };

  const pair = async () => {
    if (!client || !active || load.state !== "ready") return;
    setBusy(true);
    setNote(null);
    try {
      const [minted, devices] = await Promise.all([client.mintPairingCode(), client.listDevices()]);
      setPairing({
        code: minted.code,
        expires: Date.parse(minted.expires_at),
        known: new Set(devices.map((d) => d.id)),
      });
    } catch (e) {
      setNote(`Couldn't start pairing: ${explain(e, active).title}`);
    } finally {
      setBusy(false);
    }
  };

  const revoke = (d: PairedDevice) =>
    alert(`Revoke ${d.name}?`, "It will need to pair again.", [
      { text: "Cancel", style: "cancel" },
      {
        text: "Revoke",
        style: "destructive",
        onPress: async () => {
          if (!client || !active) return;
          try {
            await client.revokeDevice(d.id);
            setNote(`Revoked ${d.name}.`);
          } catch (e) {
            setNote(`Couldn't revoke: ${explain(e, active).title}`);
          }
          void refresh();
        },
      },
    ]);

  if (load.state === "loading" || load.state === "hidden") return null;

  const restart = serveCommand(load.state === "ready" ? load.exe : undefined, restartKey);

  return (
    <View style={styles.section}>
      <Text style={[styles.title, { color: c.textMuted }]} accessibilityRole="header">
        Connect a phone
      </Text>
      {load.state === "unsupported" ? (
        <Text style={[styles.text, { color: c.textMuted }]}>{load.why}</Text>
      ) : !load.info.reachable ? (
        <>
          <Text style={[styles.text, { color: c.textMuted }]}>
            This llmman serve only listens on this computer. For the llmman app on a phone on the same
            network, stop the running server, then restart it listening on the network with an API key (it
            won&apos;t start on the network without one). In the desktop app, choose Quit in the tray menu:
          </Text>
          <View style={[styles.cmd, { backgroundColor: c.codeBackground, borderColor: c.border }]}>
            <Text selectable style={[styles.code, { color: c.text }]}>
              {restart.command}
            </Text>
          </View>
          {restart.note ? <Text style={[styles.text, { color: c.textMuted }]}>{restart.note}</Text> : null}
          <Button
            title={copied === restart.command ? "Copied" : "Copy"}
            kind="secondary"
            onPress={() => void copy(restart.command)}
          />
        </>
      ) : (
        <>
          <Text style={[styles.text, { color: c.textMuted }]}>
            Pair the llmman app on a phone on the same network. The phone gets a key of its own, which you can
            revoke below; this {Platform.OS === "web" ? "browser" : "device"}&apos;s API key never leaves it.
          </Text>
          {addressChoices(load.info, active?.url).length > 1 ? (
            <View
              style={styles.choices}
              accessibilityRole="radiogroup"
              accessibilityLabel="Address for the phone"
            >
              {addressChoices(load.info, active?.url).map((u) => {
                const on = u === address;
                return (
                  <Pressable
                    key={u}
                    onPress={() => setAddress(u)}
                    accessibilityRole="radio"
                    accessibilityState={{ checked: on }}
                    style={[
                      styles.choice,
                      {
                        borderColor: on ? c.accent : c.border,
                        backgroundColor: on ? c.surface : "transparent",
                      },
                    ]}
                  >
                    <Text style={[styles.code, { color: c.text }]}>{u.replace(/^https?:\/\//, "")}</Text>
                  </Pressable>
                );
              })}
            </View>
          ) : null}
          {pairing && address ? (
            <View style={[styles.qrCard, { borderColor: c.border }]}>
              <QrCode
                value={pairUri(address, pairing.code, load.info.name)}
                size={220}
                label="QR code to pair the llmman app"
              />
              <Text
                selectable
                style={[styles.pairCode, { color: c.text }]}
                accessibilityLabel={`Code ${pairing.code}`}
              >
                {pairing.code.slice(0, 4)}-{pairing.code.slice(4)}
              </Text>
              <Text style={[styles.text, { color: c.textMuted, textAlign: "center" }]}>
                Scan it with the llmman app, or enter the code with {address.replace(/^https?:\/\//, "")}.
                Works once, for {Math.floor(left / 60)}:{String(left % 60).padStart(2, "0")} more.
              </Text>
            </View>
          ) : null}
          <Button
            title={pairing ? "New code" : "Pair a phone"}
            kind={pairing ? "secondary" : "primary"}
            onPress={() => void pair()}
            busy={busy}
            disabled={busy || !address}
          />
        </>
      )}
      {load.state === "ready" ? (
        <>
          {note ? <Notice tone="info">{note}</Notice> : null}
          <Text style={[styles.subtitle, { color: c.text }]}>Paired devices</Text>
          {load.devices.length ? (
            load.devices.map((d) => (
              <View key={d.id} style={[styles.device, { borderColor: c.border }]}>
                <View style={{ flex: 1, gap: 2 }}>
                  <Text style={{ color: c.text, fontSize: font.body }}>{d.name}</Text>
                  <Text style={{ color: c.textMuted, fontSize: font.small }}>
                    {deviceSeen(d.created_at, d.last_seen)}
                  </Text>
                </View>
                <Pressable
                  onPress={() => revoke(d)}
                  accessibilityRole="button"
                  accessibilityLabel={`Revoke ${d.name}`}
                  hitSlop={8}
                  style={[styles.revoke, { borderColor: c.border }]}
                >
                  <Text style={{ color: c.danger, fontWeight: "600" }}>Revoke</Text>
                </Pressable>
              </View>
            ))
          ) : (
            <Text style={[styles.text, { color: c.textMuted }]}>No devices yet.</Text>
          )}
        </>
      ) : null}
    </View>
  );
}

/** Addresses a phone could use: the server's own when it is not loopback, then its LAN ones. */
function addressChoices(info: ConnectInfo, activeUrl: string | undefined): string[] {
  const all = [...(activeUrl && !isLoopbackUrl(activeUrl) ? [activeUrl] : []), ...(info.urls ?? [])];
  return [...new Set(all.map((u) => u.replace(/\/+$/, "")))];
}

const styles = StyleSheet.create({
  section: { gap: spacing.sm },
  title: { fontSize: font.small + 1, fontWeight: "600" },
  subtitle: { fontSize: font.body, fontWeight: "600", marginTop: spacing.md },
  text: { fontSize: font.small, lineHeight: 18 },
  code: { fontFamily: font.mono, fontSize: font.small },
  cmd: { borderWidth: StyleSheet.hairlineWidth, borderRadius: radius.md, padding: spacing.md },
  choices: { flexDirection: "row", flexWrap: "wrap", gap: spacing.sm },
  choice: { borderWidth: 1, borderRadius: radius.pill, paddingHorizontal: spacing.md, paddingVertical: 6 },
  qrCard: {
    alignItems: "center",
    gap: spacing.sm,
    padding: spacing.lg,
    borderWidth: StyleSheet.hairlineWidth,
    borderRadius: radius.lg,
  },
  pairCode: { fontFamily: font.mono, fontSize: 24, fontWeight: "700", letterSpacing: 2 },
  device: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingVertical: spacing.sm,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  revoke: { borderWidth: 1, borderRadius: radius.md, paddingHorizontal: spacing.md, paddingVertical: 6 },
});
