// Unsent messages live only in memory while switching between chats.
import type { AttachedFile } from "@/lib/files";

interface Draft {
  text: string;
  images: string[];
  files: AttachedFile[];
}

const drafts = new Map<string, Draft>();

export function getDraft(id: string) {
  return drafts.get(id);
}

export function setDraft(id: string, draft: Draft) {
  if (draft.text || draft.images.length || draft.files.length) drafts.set(id, draft);
  else clearDraft(id);
}

export function clearDraft(id: string) {
  drafts.delete(id);
}
