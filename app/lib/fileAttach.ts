// Choosing text files to attach to a message (the "+" sheet's Files), and
// reading them. Only text is read; anything else is named in `problems`.

import * as DocumentPicker from "expo-document-picker";
import { File } from "expo-file-system";

import { isTextFile, MAX_FILES, MAX_READ_BYTES, prepareFile, roomLeft, type AttachedFile } from "@/lib/files";

export interface PickedFiles {
  files: AttachedFile[];
  /** One line per file that was not attached, and why. */
  problems: string[];
}

/** Reads `candidates` (a name, size and a way to read the text) into files, within what `have` leaves. */
export async function readTextFiles(
  candidates: { name: string; size?: number; mimeType?: string | null; text: () => Promise<string> }[],
  have: readonly AttachedFile[] = [],
): Promise<PickedFiles> {
  const files: AttachedFile[] = [];
  const problems: string[] = [];
  for (const c of candidates) {
    const all = [...have, ...files];
    if (all.length >= MAX_FILES) {
      problems.push(`Only ${MAX_FILES} files fit in one message.`);
      break;
    }
    if (!isTextFile(c.name, c.mimeType)) {
      problems.push(`${c.name} is not a text file.`);
      continue;
    }
    if ((c.size ?? 0) > MAX_READ_BYTES) {
      problems.push(`${c.name} is too big to attach.`);
      continue;
    }
    const room = roomLeft(all);
    if (room <= 0) {
      problems.push(`${c.name} did not fit: the message already holds as much text as it can.`);
      continue;
    }
    try {
      const text = await c.text();
      files.push(prepareFile(c.name, text, c.size ?? text.length, room));
    } catch (e) {
      problems.push(e instanceof Error ? e.message : `${c.name} could not be read.`);
    }
  }
  return { files, problems };
}

/** The system's file picker, then the chosen files read as text. Empty when cancelled. */
export async function pickTextFiles(have: readonly AttachedFile[] = []): Promise<PickedFiles> {
  const result = await DocumentPicker.getDocumentAsync({
    type: "*/*",
    multiple: true,
    copyToCacheDirectory: true,
  });
  if (result.canceled) return { files: [], problems: [] };
  const picked = await readTextFiles(
    result.assets.map((a) => ({
      name: a.name,
      size: a.size,
      mimeType: a.mimeType,
      // The web hands over the File itself; a phone a copy in the cache, which is removed once read.
      text: async () => {
        if (a.file) return a.file.text();
        const copy = new File(a.uri);
        try {
          return await copy.text();
        } finally {
          try {
            copy.delete();
          } catch {
            // The cache is cleared by the system anyway.
          }
        }
      },
    })),
    have,
  );
  return picked;
}
