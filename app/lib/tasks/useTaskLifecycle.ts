// Runs due tasks on start and whenever the app returns to the front; a phone also registers the
// background run and notifications, the web polls while the page is open. Mounted once, in the root layout.

import { router } from "expo-router";
import { useEffect, useRef } from "react";
import { AppState, Platform } from "react-native";

import { syncBackgroundTask } from "@/lib/tasks/background";
import {
  cancelTaskNotification,
  onNotificationTap,
  scheduleTaskNotification,
  setupNotifications,
} from "@/lib/tasks/notify";
import { runDueTasks } from "@/lib/tasks/runner";
import { loadTasks, useTasks } from "@/lib/tasks/store";

/** While a page is open it looks for due tasks this often. */
const WEB_CHECK_MS = 30_000;

export function useTaskLifecycle(ready: boolean) {
  const tasks = useTasks();
  const scheduled = useRef(new Set<string>());

  useEffect(() => {
    if (!ready) return;
    void setupNotifications().catch(() => {});
    void loadTasks().then(() => runDueTasks().catch(() => {}));
    const sub = AppState.addEventListener("change", (state) => {
      if (state === "active") void runDueTasks().catch(() => {});
    });
    const off = onNotificationTap((route) => router.push(route as never));
    const timer =
      Platform.OS === "web" ? setInterval(() => void runDueTasks().catch(() => {}), WEB_CHECK_MS) : undefined;
    return () => {
      sub.remove();
      off();
      if (timer) clearInterval(timer);
    };
  }, [ready]);

  // One notification per task for its next run, and the background run while any task is on.
  const key = JSON.stringify(tasks.map((t) => [t.id, t.enabled, t.nextRunAt, t.title]));
  useEffect(() => {
    if (!ready) return;
    const ids = new Set(tasks.map((t) => t.id));
    for (const id of scheduled.current) if (!ids.has(id)) void cancelTaskNotification({ id }).catch(() => {});
    scheduled.current = ids;
    for (const t of tasks) void scheduleTaskNotification(t).catch(() => {});
    void syncBackgroundTask(tasks.some((t) => t.enabled && t.nextRunAt !== null));
    // The key says when the tasks changed in a way that matters.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, key]);
}
