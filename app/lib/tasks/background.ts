// Background runs of due tasks (expo-background-task); the OS picks when, at most every 15 minutes.
// Defined at module level because the OS may start the app without a screen (see entry.ts).

import * as BackgroundTask from "expo-background-task";
import * as TaskManager from "expo-task-manager";

import { runDueTasks } from "@/lib/tasks/runner";

export const BACKGROUND_TASK = "llmman-due-tasks";

TaskManager.defineTask(BACKGROUND_TASK, async () => {
  try {
    await runDueTasks();
    return BackgroundTask.BackgroundTaskResult.Success;
  } catch {
    return BackgroundTask.BackgroundTaskResult.Failed;
  }
});

export const backgroundAvailable = true;

/** Registers the background run while any task is on, and removes it when none is. */
export async function syncBackgroundTask(anyEnabled: boolean): Promise<void> {
  try {
    const registered = await TaskManager.isTaskRegisteredAsync(BACKGROUND_TASK);
    if (anyEnabled && !registered) {
      if ((await BackgroundTask.getStatusAsync()) !== BackgroundTask.BackgroundTaskStatus.Available) return;
      await BackgroundTask.registerTaskAsync(BACKGROUND_TASK, { minimumInterval: 15 });
    } else if (!anyEnabled && registered) {
      await BackgroundTask.unregisterTaskAsync(BACKGROUND_TASK);
    }
  } catch {
    // Without it, tasks still run when the app opens.
  }
}
