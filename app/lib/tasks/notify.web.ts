// The web export has no notifications or background work: tasks run while
// the page is open, and the Tasks page says so.

import type { RunOutcome, Task } from "@/lib/tasks/schedule";

export const notificationsAvailable = false;

export type NotificationAccess = "granted" | "denied" | "undetermined";

export async function setupNotifications(): Promise<void> {}
export async function notificationAccess(): Promise<NotificationAccess> {
  return "denied";
}
export async function requestNotificationAccess(): Promise<NotificationAccess> {
  return "denied";
}
export async function scheduleTaskNotification(_task: Task, _now?: number): Promise<void> {}
export async function cancelTaskNotification(_task: Pick<Task, "id">): Promise<void> {}
export async function notifyResult(_task: Task, _outcome: RunOutcome, _preview: string): Promise<void> {}
export function onNotificationTap(_open: (route: string) => void): () => void {
  return () => {};
}
