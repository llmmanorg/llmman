/** What a tap on a task notification opens: the result chat, or the Tasks page. */
export function routeFor(data: Record<string, unknown> | undefined): string | null {
  if (typeof data?.chatId === "string" && data.chatId) return `/c/${encodeURIComponent(data.chatId)}`;
  if (data?.tasks === true) return "/tasks";
  return null;
}
