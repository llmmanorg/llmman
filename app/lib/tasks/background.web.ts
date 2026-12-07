// No background work in the browser: tasks run while the page is open.

export const BACKGROUND_TASK = "llmman-due-tasks";
export const backgroundAvailable = false;
export async function syncBackgroundTask(_anyEnabled: boolean): Promise<void> {}
