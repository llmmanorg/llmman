// Tasks: prompts on a schedule; each run is a normal chat. They run in the background when the OS allows, on app open (once for all missed), and on the web while the page is open.

import { router } from "expo-router";
import { useEffect, useState } from "react";
import {
  AppState,
  Linking,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  View,
} from "react-native";

import { Icon } from "@/components/Icon";
import { Button, Notice } from "@/components/ui";
import { alert, confirmDelete } from "@/lib/alert";
import { useModels } from "@/lib/ModelsContext";
import { ago } from "@/lib/relativeTime";
import { useServers } from "@/lib/ServersContext";
import { backgroundAvailable } from "@/lib/tasks/background";
import {
  notificationAccess,
  notificationsAvailable,
  requestNotificationAccess,
  type NotificationAccess,
} from "@/lib/tasks/notify";
import { runTaskNow, isRunning } from "@/lib/tasks/runner";
import { describeNext, describeSchedule, toggled, type Task } from "@/lib/tasks/schedule";
import { getTasks, updateTask, updateTasks, useTasks } from "@/lib/tasks/store";
import { scheduleNotifications } from "@/lib/tasks/useTaskLifecycle";
import { font, radius, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function Tasks() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const tasks = useTasks();
  const models = useModels();
  const { servers, active } = useServers();
  const [access, setAccess] = useState<NotificationAccess | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [running, setRunning] = useState<Set<string>>(new Set());

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 30_000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!notificationsAvailable) return;
    const check = () =>
      void notificationAccess()
        .then(setAccess)
        .catch(() => {});
    check();
    // Back from Settings, where notifications may have been allowed meanwhile.
    const sub = AppState.addEventListener("change", (s) => s === "active" && check());
    return () => sub.remove();
  }, []);

  const allow = async () => {
    const result = await requestNotificationAccess();
    setAccess(result);
    if (result === "granted") scheduleNotifications(getTasks());
    if (result === "denied" && Platform.OS !== "web") void Linking.openSettings().catch(() => {});
  };

  const toggle = async (task: Task, enabled: boolean) => {
    if (enabled && notificationsAvailable) setAccess(await requestNotificationAccess());
    await updateTask(task.id, (t) => toggled(t, enabled, Date.now()));
  };

  const run = async (task: Task) => {
    setRunning((s) => new Set(s).add(task.id));
    try {
      const outcome = await runTaskNow(task.id);
      if (outcome?.status === "unreachable")
        alert(
          "Server not reachable",
          "The task was not run. Check that llmman serve is up and this device can reach it.",
        );
    } finally {
      setRunning((s) => {
        const next = new Set(s);
        next.delete(task.id);
        return next;
      });
    }
  };

  const remove = (task: Task) =>
    confirmDelete(`Delete "${task.title}"?`, "Its past results stay in your chats.", () =>
      updateTasks((l) => l.filter((t) => t.id !== task.id)),
    );

  const where = (task: Task) => {
    const server = servers.find((s) => s.url === task.server);
    return servers.length > 1 && server && server.url !== active?.url
      ? ` · ${server.name || server.url}`
      : "";
  };

  return (
    <ScrollView
      key={sizeKey}
      style={{ backgroundColor: c.background }}
      contentContainerStyle={[styles.content, readable]}
      contentInsetAdjustmentBehavior="automatic"
    >
      <Text style={[styles.lead, { color: c.textMuted }]}>
        {notificationsAvailable
          ? `Tasks run when your phone lets llmman work in the background${backgroundAvailable ? " (the system decides when, and not more than every 15 minutes)" : ""}, and when you open the app, once for everything missed. The computer running llmman serve has to be reachable.`
          : "Tasks run only while this page is open; the llmman app on a phone also runs them in the background."}
      </Text>
      {notificationsAvailable && access && access !== "granted" ? (
        <Notice tone="info" title="Notifications are off">
          <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>
            llmman cannot tell you when a task is due or done.
          </Text>
          <Button
            title={access === "denied" ? "Open Settings" : "Allow notifications"}
            kind="secondary"
            onPress={() => void allow()}
          />
        </Notice>
      ) : null}
      <Button
        title="New task"
        onPress={() => router.push({ pathname: "/tasks/[id]", params: { id: "new" } })}
        icon={<Icon name={{ ios: "plus", android: "add" }} color={c.onAccent} size={18} />}
      />
      {tasks.length === 0 ? (
        <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>
          No tasks yet. A task is a prompt, like “Summarize the headlines”, that runs every morning or once at
          a time you pick.
        </Text>
      ) : null}
      {tasks.map((t) => {
        const busy =
          running.has(t.id) || isRunning(t.id) || (!!t.runningSince && now - t.runningSince < 600_000);
        return (
          <View key={t.id} style={[styles.card, { backgroundColor: c.surface, borderColor: c.border }]}>
            <View style={styles.row}>
              <Pressable
                onPress={() => router.push({ pathname: "/tasks/[id]", params: { id: t.id } })}
                accessibilityRole="button"
                accessibilityLabel={`Edit ${t.title}`}
                style={{ flex: 1, gap: 2 }}
              >
                <Text style={{ color: c.text, fontSize: font.body, fontWeight: "600" }}>{t.title}</Text>
                <Text style={{ color: c.textMuted, fontSize: font.small + 1 }} numberOfLines={2}>
                  {t.prompt}
                </Text>
              </Pressable>
              <Switch
                value={t.enabled}
                onValueChange={(v) => void toggle(t, v)}
                accessibilityLabel={`${t.title} on or off`}
                trackColor={{ true: c.accent }}
              />
            </View>
            <Text style={{ color: c.text, fontSize: font.small + 1 }}>
              {describeSchedule(t.schedule)} · {models.displayName(t.model)}
              {where(t)}
            </Text>
            <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>
              Next run: {describeNext(t, now)}
            </Text>
            <Status task={t} now={now} />
            <View style={styles.actions}>
              <Button
                title={busy ? "Running…" : "Run now"}
                kind="secondary"
                busy={busy}
                onPress={() => void run(t)}
                style={styles.action}
              />
              {t.lastChatId ? (
                <Button
                  title="Open result"
                  kind="plain"
                  onPress={() => router.push({ pathname: "/c/[id]", params: { id: t.lastChatId! } })}
                  style={styles.action}
                />
              ) : null}
              <Button title="Delete" kind="plain" onPress={() => remove(t)} style={styles.action} />
            </View>
          </View>
        );
      })}
    </ScrollView>
  );
}

function Status({ task, now }: { task: Task; now: number }) {
  const c = useTheme();
  if (!task.lastStatus)
    return <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>Not run yet</Text>;
  const color = task.lastStatus === "ok" ? c.success : task.lastStatus === "failed" ? c.danger : c.warning;
  const word =
    task.lastStatus === "ok"
      ? "OK"
      : task.lastStatus === "failed"
        ? "Failed"
        : "Server not reachable, will retry";
  const when = task.lastRunAt
    ? `Last run ${ago(new Date(task.lastRunAt).toISOString(), now)}`
    : "Not run yet";
  return (
    <View style={{ gap: 2 }}>
      <View style={styles.statusLine} accessibilityLabel={`${when}: ${word}`}>
        <View style={[styles.dot, { backgroundColor: color }]} />
        <Text style={{ color: c.textMuted, fontSize: font.small + 1, flexShrink: 1 }}>
          {when} · <Text style={{ color }}>{word}</Text>
        </Text>
      </View>
      {task.lastStatus !== "ok" && task.lastError ? (
        <Text selectable style={{ color: c.textMuted, fontSize: font.small, lineHeight: 17 }}>
          {task.lastError}
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  lead: { fontSize: font.small + 1, lineHeight: 19 },
  card: {
    borderRadius: radius.lg,
    borderWidth: StyleSheet.hairlineWidth,
    padding: spacing.md,
    gap: spacing.xs + 2,
  },
  row: { flexDirection: "row", alignItems: "center", gap: spacing.md },
  actions: { flexDirection: "row", flexWrap: "wrap", gap: spacing.xs, marginTop: spacing.xs },
  action: { paddingHorizontal: spacing.md, minHeight: 40 },
  statusLine: { flexDirection: "row", alignItems: "center", gap: spacing.xs + 2 },
  dot: { width: 8, height: 8, borderRadius: 4 },
});
