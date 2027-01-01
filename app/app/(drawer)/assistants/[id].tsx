// An assistant's editor. `new` starts a blank profile with a chat model in
// use; nothing saves until Save, and the form waits for the local store.

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useRef, useState } from "react";
import { ActivityIndicator, ScrollView, StyleSheet, Text, View } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { Button, Field } from "@/components/ui";
import { confirmDelete } from "@/lib/alert";
import { defaultChatModel } from "@/lib/assistants/model";
import type { Assistant } from "@/lib/assistants/types";
import {
  createAssistant,
  editedAssistant,
  loadAssistants,
  updateAssistants,
  useAssistantsState,
} from "@/lib/assistants/store";
import { chooseModel } from "@/lib/modelChoice";
import { useModels } from "@/lib/ModelsContext";
import { font, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function AssistantEditor() {
  const c = useTheme();
  const { id = "new" } = useLocalSearchParams<{ id: string }>();
  const state = useAssistantsState();
  const existing = id === "new" ? undefined : state.list.find((a) => a.id === id);

  if (state.status === "loading") {
    return (
      <View style={[styles.center, { backgroundColor: c.background }]}>
        <Stack.Screen options={{ title: "Assistant" }} />
        <ActivityIndicator accessibilityLabel="Loading assistant" />
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>Loading assistant…</Text>
      </View>
    );
  }

  if (state.status === "error") {
    return (
      <View style={[styles.center, { backgroundColor: c.background }]}>
        <Stack.Screen options={{ title: "Assistant" }} />
        <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }}>
          Couldn&apos;t load assistants.
        </Text>
        <Text style={{ color: c.textMuted, fontSize: font.small + 1, textAlign: "center" }}>
          {state.error ?? "Storage unavailable."}
        </Text>
        <Button title="Try again" kind="secondary" onPress={() => void loadAssistants().catch(() => {})} />
      </View>
    );
  }

  if (id !== "new" && !existing) {
    return (
      <View style={[styles.center, { backgroundColor: c.background }]}>
        <Stack.Screen options={{ title: "Assistant" }} />
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>This assistant no longer exists.</Text>
      </View>
    );
  }

  return <AssistantForm key={existing?.id ?? "new"} existing={existing} />;
}

function AssistantForm({ existing }: { existing?: Assistant }) {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const models = useModels();

  const [name, setName] = useState(existing?.name ?? "");
  const [instructions, setInstructions] = useState(existing?.instructions ?? "");
  const [notes, setNotes] = useState(existing?.notes ?? "");
  const [model, setModel] = useState(existing?.model ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);

  const defaultModel = defaultChatModel(models);
  const modelRef = model || defaultModel;
  const ok = !!name.trim() && !!modelRef;
  const noteCount = notes.trim().length;

  const pickModel = async () => {
    const ref = await chooseModel({
      filter: "chat",
      current: modelRef,
      automatic: "The model in use now",
      title: "Model for this assistant",
    });
    if (ref !== null) setModel(ref || defaultChatModel(models));
  };

  const save = async () => {
    if (!ok || inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    const draft = { name, instructions, notes, model: modelRef };
    try {
      await updateAssistants((list) =>
        existing
          ? list.map((a) => (a.id === existing.id ? editedAssistant(a, draft) : a))
          : [...list, createAssistant(draft)],
      );
      router.back();
    } catch (e) {
      setError(e instanceof Error && e.message ? e.message : "Storage unavailable.");
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };

  const remove = () => {
    if (!existing || busy || inFlight.current) return;
    confirmDelete(`Delete "${existing.name}"?`, "Its past chats stay in your conversations.", async () => {
      if (inFlight.current) return;
      inFlight.current = true;
      setBusy(true);
      setError(null);
      try {
        await updateAssistants((list) => list.filter((a) => a.id !== existing.id));
        router.back();
      } catch (e) {
        setError(e instanceof Error && e.message ? e.message : "Storage unavailable.");
      } finally {
        inFlight.current = false;
        setBusy(false);
      }
    });
  };

  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <Stack.Screen options={{ title: existing ? existing.name : "New assistant" }} />
      <ScrollView contentContainerStyle={[styles.content, readable]} keyboardShouldPersistTaps="handled">
        <Field
          label="Name"
          value={name}
          onChangeText={setName}
          autoCapitalize="sentences"
          placeholder="Editor"
        />
        <Field
          label="Instructions"
          value={instructions}
          onChangeText={setInstructions}
          multiline
          autoCapitalize="sentences"
          autoCorrect
          spellCheck
          style={styles.area}
          placeholder="Standing instructions, like “Keep answers concise and cite sources”."
          hint="Copied into the chat's system prompt when a chat starts."
        />
        <Field
          label="Notes"
          value={notes}
          onChangeText={setNotes}
          multiline
          autoCapitalize="sentences"
          autoCorrect
          spellCheck
          style={styles.area}
          placeholder="Anything this assistant should keep in mind."
          hint={`Stored on this device. ${noteCount} character${noteCount === 1 ? "" : "s"}, copied after the instructions when a chat starts.`}
        />

        <Text style={[styles.label, { color: c.textMuted }]}>Model</Text>
        <Field
          label="Model"
          labelHidden
          value={modelRef ? models.displayName(modelRef) : "Choose a model"}
          editable={false}
          hint="The model chats started with this assistant use."
        />
        <Button title="Choose a model" kind="secondary" onPress={() => void pickModel()} />

        {error ? (
          <Text
            style={{ color: c.danger, fontSize: font.small + 1 }}
            accessibilityRole="alert"
            accessibilityLiveRegion="polite"
          >
            Couldn&apos;t save this assistant. {error}
          </Text>
        ) : null}
        <Button title="Save" onPress={() => void save()} disabled={!ok} busy={busy} />
        {existing ? <Button title="Delete" kind="danger" onPress={remove} disabled={busy} /> : null}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  center: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.md,
    padding: spacing.lg,
  },
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  area: { minHeight: 110, textAlignVertical: "top", paddingTop: 12 },
  label: { fontSize: font.small + 1, fontWeight: "600", marginTop: spacing.sm },
});
