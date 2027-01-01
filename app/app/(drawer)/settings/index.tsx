// Settings, as the web UI's Settings dialog has them: theme, your name for
// the greeting, what sends a message (web), the daemon's key (web; a phone
// keeps one per server), pairing a phone, and the conversations stored here.

import { useEffect, useRef, useState } from "react";
import { Platform, ScrollView, StyleSheet, Switch, Text, View } from "react-native";

import { hostLabel } from "@/api/serverUrl";
import { ConnectAPhone } from "@/components/ConnectAPhone";
import { Segments } from "@/components/models/bits";
import { Button, Field } from "@/components/ui";
import { alert, confirmDelete } from "@/lib/alert";
import { dropConversations } from "@/lib/chatStore";
import { useDaemon } from "@/lib/DaemonContext";
import { allConversations, deleteAllConversations, exportJson, importJson } from "@/lib/conversations";
import { errorText } from "@/lib/errorText";
import { pickText } from "@/lib/fileAttach";
import { chooseModel } from "@/lib/modelChoice";
import { useModels } from "@/lib/ModelsContext";
import { setPrefs, usePrefs, type SendWith, type ThemePref } from "@/lib/prefs";
import { saveFile } from "@/lib/saveFile";
import { useServers } from "@/lib/ServersContext";
import { font, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { pickTranscriptionModel } from "@/lib/voice/models";
import { getMicStatus, openMicSettings, type MicStatus } from "@/lib/voice/permission";
import { Speaker } from "@/lib/voice/speaker";
import { useSpeakEngine } from "@/lib/voice/useSpeakEngine";
import { setVoicePrefs, useVoicePrefs, type SpeakEngineChoice } from "@/lib/voicePrefs";

const THEMES = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
] as const;

const SPEAKERS = [
  { value: "device", label: "Device voice" },
  { value: "model", label: "Server model" },
] as const;

const SEND_WITH = [
  { value: "enter", label: "Enter" },
  {
    value: "mod-enter",
    label: Platform.OS === "web" && /Mac/.test(navigator.platform) ? "⌘ Enter" : "Ctrl+Enter",
  },
] as const;

export default function Settings() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const prefs = usePrefs();
  const { active, save, keyFor } = useServers();
  const daemon = useDaemon();
  const [name, setName] = useState(prefs.name);
  const [key, setKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [importing, setImporting] = useState(false);

  // The web shows the daemon key it holds for this page's server.
  useEffect(() => {
    if (Platform.OS !== "web" || !active) return;
    let cancelled = false;
    void keyFor(active).then((k) => !cancelled && setKey(k ?? ""));
    return () => {
      cancelled = true;
    };
  }, [active, keyFor]);

  const saveKey = async () => {
    if (!active || key === null) return;
    const trimmed = key.trim();
    await save({
      url: active.url,
      ...(active.name ? { name: active.name } : {}),
      ...(trimmed ? { key: trimmed } : {}),
    });
  };

  const exportAll = async () => {
    setBusy(true);
    try {
      const convs = await allConversations();
      const date = new Date().toISOString().slice(0, 10);
      await saveFile(`llmman-chats-${date}.json`, exportJson(convs), "application/json");
    } catch (e) {
      alert("Could not export", errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const importAll = async () => {
    if (!active) return;
    setImporting(true);
    try {
      const text = await pickText();
      if (text === null) return;
      const { added, skipped } = await importJson(text, active.url);
      alert(
        added === 1 ? "1 chat added" : `${added} chats added`,
        skipped ? `${skipped} skipped: already on this device, or not a chat.` : undefined,
      );
    } catch (e) {
      alert("Could not import", errorText(e));
    } finally {
      setImporting(false);
    }
  };

  const deleteAll = () =>
    confirmDelete(
      "Delete every conversation?",
      "All chats stored on this device, for every server, are deleted.",
      async () => dropConversations(await deleteAllConversations()),
      "Delete all",
    );

  return (
    <ScrollView
      key={sizeKey}
      style={{ backgroundColor: c.background }}
      contentContainerStyle={[styles.content, readable]}
      contentInsetAdjustmentBehavior="automatic"
      keyboardShouldPersistTaps="handled"
    >
      <Section title="Appearance">
        <Segments
          options={THEMES}
          value={prefs.theme}
          onChange={(theme: ThemePref) => void setPrefs({ theme })}
          label="Theme"
          inset={0}
        />
      </Section>

      <Section title="Your name">
        <Field
          label="Your name"
          labelHidden
          value={name}
          onChangeText={setName}
          onBlur={() => void setPrefs({ name: name.trim() })}
          onSubmitEditing={() => void setPrefs({ name: name.trim() })}
          placeholder="For the greeting"
          autoCorrect={false}
          hint="New chats greet you by it."
        />
      </Section>

      {Platform.OS === "web" ? (
        <Section title="Send a message with">
          <Segments
            options={SEND_WITH}
            value={prefs.sendWith}
            onChange={(sendWith: SendWith) => void setPrefs({ sendWith })}
            label="Send with"
            inset={0}
          />
          <Text style={[styles.hint, { color: c.textMuted }]}>
            {prefs.sendWith === "enter" ? "Shift+Enter starts a new line." : "Enter starts a new line."}
          </Text>
        </Section>
      ) : null}

      {Platform.OS === "web" && active && key !== null ? (
        <Section title="API key">
          <Field
            label="This server's API key"
            labelHidden
            value={key}
            onChangeText={setKey}
            onBlur={() => void saveKey()}
            onSubmitEditing={() => void saveKey()}
            secure
            autoCapitalize="none"
            autoCorrect={false}
            hint="The LLMMAN_API_KEYS key, if llmman serve requires one. Kept in this browser."
          />
        </Section>
      ) : null}

      <VoiceSection />

      {/* Remounted per server: its codes and addresses are that server's. */}
      <ConnectAPhone key={active?.url} />

      <Section title="Conversations">
        <Text style={[styles.hint, { color: c.textMuted }]}>
          Stored on this device. The export is JSON, without images or generated media. An import adds its
          chats to the server in use.
        </Text>
        <Button title="Export all chats" kind="secondary" onPress={() => void exportAll()} busy={busy} />
        {active ? (
          <Button title="Import chats" kind="secondary" onPress={() => void importAll()} busy={importing} />
        ) : null}
        <Button title="Delete all chats" kind="danger" onPress={deleteAll} />
      </Section>

      {active ? (
        <Section title="About">
          {/* As llmman's web UI words it: llmman serve <version> at <host> · <exe>. */}
          <Text selectable style={[styles.hint, { color: c.textMuted }]}>
            {daemon.version
              ? `llmman serve ${daemon.version.version} at ${hostLabel(active.url)}${
                  daemon.version.exe ? ` · ${daemon.version.exe}` : ""
                }`
              : daemon.reachable === false
                ? `llmman serve at ${hostLabel(active.url)} is unreachable`
                : `llmman serve at ${hostLabel(active.url)}`}
          </Text>
        </Section>
      ) : null}
    </ScrollView>
  );
}

function VoiceSection() {
  const c = useTheme();
  const voice = useVoicePrefs();
  const models = useModels();
  const engine = useSpeakEngine();
  const [language, setLanguage] = useState(voice.language);
  const [mic, setMic] = useState<MicStatus | null>(null);
  const sample = useRef<Speaker | null>(null);
  useEffect(() => {
    void getMicStatus().then(setMic);
    return () => sample.current?.stop();
  }, []);

  const automatic = pickTranscriptionModel(models.local, models.providers, "");
  const input = voice.inputModel
    ? models.displayName(voice.inputModel)
    : automatic
      ? `Automatic (${models.displayName(automatic)})`
      : "Automatic (no speech model on this server yet)";

  const chooseInput = async () => {
    const ref = await chooseModel({
      filter: "transcribe",
      current: voice.inputModel,
      automatic: "Automatic: the first speech model the server lists",
      title: "Speech to text model",
    });
    if (ref !== null) void setVoicePrefs({ inputModel: ref });
  };
  const chooseSpeaker = async () => {
    const ref = await chooseModel({
      filter: "speak",
      current: voice.speakModel,
      automatic: "Device voice",
      title: "Text to speech model",
    });
    if (ref === null) return;
    void setVoicePrefs(
      ref ? { speakModel: ref, speakEngine: "model" } : { speakModel: "", speakEngine: "device" },
    );
  };
  const trySpeaking = () => {
    sample.current?.stop();
    sample.current = new Speaker(engine());
    sample.current.say("Hello. This is how llmman reads replies out loud.");
  };

  return (
    <Section title="Voice">
      <Text style={[styles.hint, { color: c.textMuted }]}>
        Dictation (the microphone in the prompt bar) and Live use the server&apos;s own speech model, so what
        you say goes to your server or your provider and nowhere else.
      </Text>
      <Text style={[styles.sub, { color: c.text }]}>Speech to text</Text>
      <Text
        style={[styles.hint, { color: c.textMuted }]}
        accessibilityLabel={`Speech to text model: ${input}`}
      >
        {input}
      </Text>
      <Button title="Choose the speech to text model" kind="secondary" onPress={() => void chooseInput()} />

      <Text style={[styles.sub, { color: c.text }]}>Spoken replies</Text>
      <Segments
        options={SPEAKERS}
        value={voice.speakEngine}
        onChange={(speakEngine: SpeakEngineChoice) => {
          if (speakEngine === "model" && !voice.speakModel) void chooseSpeaker();
          else void setVoicePrefs({ speakEngine });
        }}
        label="Spoken replies"
        inset={0}
      />
      {voice.speakEngine === "model" ? (
        <>
          <Text style={[styles.hint, { color: c.textMuted }]}>
            {voice.speakModel ? models.displayName(voice.speakModel) : "No model chosen"}
          </Text>
          <Button
            title="Choose the text to speech model"
            kind="secondary"
            onPress={() => void chooseSpeaker()}
          />
        </>
      ) : null}
      <Button title="Try it" kind="plain" onPress={trySpeaking} />

      <Field
        label="Language"
        value={language}
        onChangeText={setLanguage}
        onBlur={() => void setVoicePrefs({ language })}
        onSubmitEditing={() => void setVoicePrefs({ language })}
        placeholder="Automatic"
        hint="A hint like en, fr-CA or ja, for the speech models and the device voice. Leave it empty for automatic."
      />

      <View style={styles.switchRow}>
        <Text style={{ color: c.text, fontSize: font.body, flex: 1 }}>Speak replies in Live</Text>
        <Switch
          value={voice.speakInLive}
          onValueChange={(speakInLive) => void setVoicePrefs({ speakInLive })}
          accessibilityLabel="Speak replies in Live"
          trackColor={{ true: c.accent }}
        />
      </View>

      {mic && mic.state !== "granted" ? (
        <>
          <Text style={[styles.hint, { color: c.textMuted }]}>
            {mic.state === "unsupported"
              ? mic.reason
              : mic.state === "denied"
                ? "The microphone is off for llmman, so dictation and Live cannot hear you."
                : "llmman asks for the microphone the first time you dictate or open Live."}
          </Text>
          {mic.state === "denied" && Platform.OS !== "web" ? (
            <Button title="Open Settings" kind="secondary" onPress={openMicSettings} />
          ) : null}
        </>
      ) : null}
    </Section>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  const c = useTheme();
  return (
    <View style={styles.section}>
      <Text style={[styles.title, { color: c.textMuted }]} accessibilityRole="header">
        {title}
      </Text>
      {children}
    </View>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.xl, paddingBottom: spacing.xl * 2 },
  section: { gap: spacing.sm },
  title: { fontSize: font.small + 1, fontWeight: "600" },
  hint: { fontSize: font.small, lineHeight: 18 },
  sub: { fontSize: font.body - 1, fontWeight: "600", marginTop: spacing.sm },
  switchRow: { flexDirection: "row", alignItems: "center", gap: spacing.md },
});
