// The words of a task run: its chat's title and the notification's preview.

import type { Task } from "@/lib/tasks/schedule";
import { speechText } from "@/lib/voice/speech";

/** "Dec 7", with the year when it is not this one. */
export function dateLabel(at: number, now = at): string {
  const d = new Date(at);
  const sameYear = d.getFullYear() === new Date(now).getFullYear();
  return d.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(sameYear ? {} : { year: "numeric" }),
  });
}

/** The title of the chat a run writes. */
export function runTitle(task: Pick<Task, "title">, at: number, now = at): string {
  return `${task.title} · ${dateLabel(at, now)}`;
}

/** The start of a reply, as one line for a notification. */
export function previewOf(markdown: string, max = 140): string {
  const flat = speechText(markdown).replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 1).trimEnd()}…` : flat;
}
