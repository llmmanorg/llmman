// A task's editor. `new?prompt=…[&title=…][&model=…]` (Task mode, or llmman://tasks/new) opens it filled in; nothing saves until Save.

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useState } from "react";
import { Pressable, ScrollView, StyleSheet, Switch, Text, View } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { Segments } from "@/components/models/bits";
import { Button, Field } from "@/components/ui";
import { useGems } from "@/lib/gems";
import { chooseModel } from "@/lib/modelChoice";
import { useModels } from "@/lib/ModelsContext";
import { useServers } from "@/lib/ServersContext";
import {
  buildSchedule,
  dateTextAfter,
  defaultFields,
  fieldsOf,
  suggestTitle,
  type ScheduleFields,
} from "@/lib/tasks/form";
import { requestNotificationAccess } from "@/lib/tasks/notify";
import { DAYS, type Task } from "@/lib/tasks/schedule";
import { createTask, editedTask, updateTasks, useTasks } from "@/lib/tasks/store";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

const KINDS = [
  { value: "once", label: "Once" },
  { value: "daily", label: "Daily" },
  { value: "weekly", label: "Weekly" },
] as const;

/** A repeated link parameter (an array) is ignored. */
const given = (value: string | string[] | undefined) => (typeof value === "string" ? value : "");

export default function TaskEditor() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const params = useLocalSearchParams<{ id: string; prompt?: string; title?: string; model?: string }>();
  const { id = "new" } = params;
  const tasks = useTasks();
  const existing: Task | undefined = id === "new" ? undefined : tasks.find((t) => t.id === id);
  const models = useModels();
  const { active } = useServers();
  const { gems } = useGems();

  const [title, setTitle] = useState(
    existing?.title ?? (given(params.title) || suggestTitle(given(params.prompt))),
  );
  const [prompt, setPrompt] = useState(existing?.prompt ?? given(params.prompt));
  const [gemId, setGemId] = useState(existing?.gemId ?? "");
  const [model, setModel] = useState(existing?.model ?? (given(params.model) || models.selected));
  const [enabled, setEnabled] = useState(existing?.enabled ?? true);
  const [when, setWhen] = useState<ScheduleFields>(() =>
    existing ? fieldsOf(existing.schedule, Date.now()) : defaultFields(Date.now()),
  );
  const [error, setError] = useState<string | null>(null);
  const server = existing?.server ?? active?.url ?? "";

  const ok = !!title.trim() && !!prompt.trim() && !!model && !!server;

  const pickModel = async () => {
    const ref = await chooseModel({
      filter: "chat",
      current: model,
      automatic: "The model in use now",
      title: "Model for this task",
    });
    if (ref !== null) setModel(ref || models.selected);
  };

  const save = async () => {
    const built = buildSchedule(when, Date.now());
    if (!built.ok) return setError(built.error);
    setError(null);
    const draft = {
      title,
      prompt,
      gemId: gemId || undefined,
      model,
      server,
      schedule: built.schedule,
      enabled,
    };
    if (enabled) await requestNotificationAccess().catch(() => {});
    await updateTasks((list) =>
      existing
        ? list.map((t) => (t.id === existing.id ? editedTask(t, draft) : t))
        : [...list, createTask(draft)],
    );
    router.back();
  };

  const toggleDay = (d: number) =>
    setWhen((w) => ({ ...w, days: w.days.includes(d) ? w.days.filter((x) => x !== d) : [...w.days, d] }));

  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <Stack.Screen options={{ title: existing ? existing.title : "New task" }} />
      <ScrollView contentContainerStyle={[styles.content, readable]} keyboardShouldPersistTaps="handled">
        <Field
          label="Title"
          value={title}
          onChangeText={setTitle}
          autoCapitalize="sentences"
          placeholder="Morning news"
        />
        <Field
          label="Prompt"
          value={prompt}
          onChangeText={setPrompt}
          multiline
          autoCapitalize="sentences"
          style={styles.prompt}
          placeholder="What should it ask the model each time?"
        />

        <Text style={[styles.label, { color: c.textMuted }]}>Gem</Text>
        <Segments
          options={[{ value: "", label: "None" }, ...gems.map((g) => ({ value: g.id, label: g.name }))]}
          value={gemId}
          onChange={setGemId}
          label="Gem"
          inset={0}
        />

        <Text style={[styles.label, { color: c.textMuted }]}>Model</Text>
        <Field
          label="Model"
          labelHidden
          value={model ? models.displayName(model) : "Choose a model"}
          editable={false}
          hint="Any model the server offers, local or hosted. It must still be there when the task runs."
        />
        <Button title="Choose a model" kind="secondary" onPress={() => void pickModel()} />

        <Text style={[styles.label, { color: c.textMuted }]}>When</Text>
        <Segments
          options={KINDS}
          value={when.kind}
          onChange={(kind) => setWhen((w) => ({ ...w, kind }))}
          label="Repeat"
          inset={0}
        />
        {when.kind === "once" ? (
          <>
            <Field
              label="Date"
              value={when.date}
              onChangeText={(date) => setWhen((w) => ({ ...w, date }))}
              placeholder="2026-12-07"
              keyboardType="numbers-and-punctuation"
              hint="Year-month-day."
            />
            <View style={styles.quick}>
              <Chip
                label="Today"
                onPress={() => setWhen((w) => ({ ...w, date: dateTextAfter(Date.now(), 0) }))}
              />
              <Chip
                label="Tomorrow"
                onPress={() => setWhen((w) => ({ ...w, date: dateTextAfter(Date.now(), 1) }))}
              />
            </View>
          </>
        ) : null}
        {when.kind === "weekly" ? (
          <View style={styles.quick} accessibilityLabel="Days">
            {DAYS.map((name, d) => (
              <Chip key={name} label={name} on={when.days.includes(d)} onPress={() => toggleDay(d)} />
            ))}
          </View>
        ) : null}
        <Field
          label="Time"
          value={when.time}
          onChangeText={(time) => setWhen((w) => ({ ...w, time }))}
          placeholder="08:00"
          keyboardType="numbers-and-punctuation"
          hint="24-hour, in this phone's time zone."
        />
        {error ? (
          <Text style={{ color: c.danger, fontSize: font.small + 1 }} accessibilityRole="alert">
            {error}
          </Text>
        ) : null}

        <View style={styles.switchRow}>
          <Text style={{ color: c.text, fontSize: font.body }}>Turned on</Text>
          <Switch
            value={enabled}
            onValueChange={setEnabled}
            accessibilityLabel="Turned on"
            trackColor={{ true: c.accent }}
          />
        </View>
        <Button title="Save" onPress={() => void save()} disabled={!ok} />
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

function Chip({ label, on = false, onPress }: { label: string; on?: boolean; onPress: () => void }) {
  const c = useTheme();
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ selected: on }}
      style={[
        styles.chip,
        { backgroundColor: on ? c.accent : c.surface, borderColor: on ? c.accent : c.border },
      ]}
    >
      <Text style={{ color: on ? c.onAccent : c.text, fontSize: font.small + 1, fontWeight: "500" }}>
        {label}
      </Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  prompt: { minHeight: 100, textAlignVertical: "top" },
  label: { fontSize: font.small + 1, fontWeight: "600", marginTop: spacing.sm },
  quick: { flexDirection: "row", flexWrap: "wrap", gap: spacing.sm },
  chip: {
    borderRadius: radius.pill,
    borderWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: spacing.md,
    paddingVertical: 8,
  },
  switchRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingVertical: spacing.sm,
  },
});
