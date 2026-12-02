// "2 min ago", "yesterday": when something happened, in the app's words
// (English, as the rest of the UI), not the device's date format.

const MIN = 60_000;
const HOUR = 60 * MIN;
const DAY = 24 * HOUR;

/** How long ago `iso` was; empty for an unreadable date. */
export function ago(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "";
  const d = Math.max(0, now - t);
  if (d < MIN) return "just now";
  if (d < HOUR) return `${Math.floor(d / MIN)} min ago`;
  if (d < DAY && new Date(t).getDate() === new Date(now).getDate()) return `${Math.floor(d / HOUR)} h ago`;
  const days = Math.round((startOfDay(now) - startOfDay(t)) / DAY);
  if (days <= 1) return "yesterday";
  if (days < 7) return `${days} days ago`;
  const date = new Date(t);
  const sameYear = date.getFullYear() === new Date(now).getFullYear();
  return `on ${date.toLocaleDateString("en", { month: "short", day: "numeric", ...(sameYear ? {} : { year: "numeric" }) })}`;
}

function startOfDay(t: number): number {
  const d = new Date(t);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

/** "Paired yesterday · active 2 min ago", for a paired device. */
export function deviceSeen(createdAt: string, lastSeen: string | null | undefined, now = Date.now()): string {
  const paired = ago(createdAt, now);
  const seen = ago(lastSeen, now);
  return [paired && `Paired ${paired}`, seen && `active ${seen}`].filter(Boolean).join(" · ");
}
