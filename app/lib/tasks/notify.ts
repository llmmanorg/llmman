// Local notifications for tasks on a phone: one at each run's time, one when a run ends (none on the web).

import * as Notifications from "expo-notifications";
import { AndroidImportance } from "expo-notifications";
import { Platform } from "react-native";

import { routeFor } from "@/lib/tasks/route";
import type { RunOutcome, Task } from "@/lib/tasks/schedule";

const CHANNEL = "tasks";
const dueId = (task: Pick<Task, "id">) => `task-due-${task.id}`;

export const notificationsAvailable = true;

/** Shows task notifications while the app is open too, and makes Android's channel for them. */
export async function setupNotifications(): Promise<void> {
  Notifications.setNotificationHandler({
    handleNotification: async () => ({
      shouldShowBanner: true,
      shouldShowList: true,
      shouldPlaySound: false,
      shouldSetBadge: false,
    }),
  });
  if (Platform.OS === "android") {
    await Notifications.setNotificationChannelAsync(CHANNEL, {
      name: "Tasks",
      importance: AndroidImportance.DEFAULT,
      description: "When a scheduled task is due and when it has finished.",
    });
  }
}

export type NotificationAccess = "granted" | "denied" | "undetermined";

export async function notificationAccess(): Promise<NotificationAccess> {
  const p = await Notifications.getPermissionsAsync();
  return p.granted ? "granted" : p.canAskAgain ? "undetermined" : "denied";
}

/** Asks for permission to notify, once; returns what the user decided. */
export async function requestNotificationAccess(): Promise<NotificationAccess> {
  const have = await notificationAccess();
  if (have !== "undetermined") return have;
  const p = await Notifications.requestPermissionsAsync();
  return p.granted ? "granted" : p.canAskAgain ? "undetermined" : "denied";
}

/** Replaces the task's notification for its next run (none when it has no next run). */
export async function scheduleTaskNotification(task: Task, now = Date.now()): Promise<void> {
  await Notifications.cancelScheduledNotificationAsync(dueId(task)).catch(() => {});
  if (!task.enabled || task.nextRunAt === null || task.nextRunAt <= now) return;
  if ((await notificationAccess()) !== "granted") return;
  await Notifications.scheduleNotificationAsync({
    identifier: dueId(task),
    content: {
      title: task.title,
      body: "Scheduled task. Open llmman to run it.",
      data: { tasks: true, taskId: task.id },
    },
    trigger: {
      type: Notifications.SchedulableTriggerInputTypes.DATE,
      date: task.nextRunAt,
      ...(Platform.OS === "android" ? { channelId: CHANNEL } : {}),
    },
  }).catch(() => {});
}

export async function cancelTaskNotification(task: Pick<Task, "id">): Promise<void> {
  await Notifications.cancelScheduledNotificationAsync(dueId(task)).catch(() => {});
}

/** Tells the user a run finished (with the start of the reply) or failed; tapping opens the chat. */
export async function notifyResult(task: Task, outcome: RunOutcome, preview: string): Promise<void> {
  if ((await notificationAccess()) !== "granted") return;
  const ok = outcome.status === "ok";
  await Notifications.scheduleNotificationAsync({
    content: {
      title: ok ? task.title : `${task.title} could not run`,
      body: ok ? preview : (outcome.error ?? "The task failed."),
      data: outcome.chatId ? { chatId: outcome.chatId, taskId: task.id } : { tasks: true, taskId: task.id },
    },
    trigger: Platform.OS === "android" ? { channelId: CHANNEL } : null,
  }).catch(() => {});
}

/** Calls `open` with the route for each tap on a notification, and for the one that launched the app. */
export function onNotificationTap(open: (route: string) => void): () => void {
  const handle = (response: Notifications.NotificationResponse | null) => {
    const route = routeFor(response?.notification.request.content.data);
    if (route) open(route);
    if (response) Notifications.clearLastNotificationResponse();
  };
  handle(Notifications.getLastNotificationResponse());
  const sub = Notifications.addNotificationResponseReceivedListener(handle);
  return () => sub.remove();
}
