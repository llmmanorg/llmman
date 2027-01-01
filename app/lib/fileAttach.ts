// Choosing text files to attach to a message (the "+" sheet's Files), and
// reading them. Only text is read; anything else is named in `problems`.

import * as DocumentPicker from "expo-document-picker";
import { File } from "expo-file-system";

import {
  isKnownText,
  isTextFile,
  MAX_FILES,
  MAX_READ_BYTES,
  prepareFile,
  roomLeft,
  type AttachedFile,
} from "@/lib/files";

export interface PickedFiles {
  files: AttachedFile[];
  /** One line per file that was not attached, and why. */
  problems: string[];
}

const tooMany = `Only ${MAX_FILES} files fit in one message.`;

/** A picker or drop can outlive a change to the draft. Fit its results to what is there now. */
export function fitTextFiles(picked: PickedFiles, have: readonly AttachedFile[]): PickedFiles {
  const files: AttachedFile[] = [];
  const problems = [...picked.problems];
  let room = roomLeft(have);
  for (const file of picked.files) {
    if (have.length + files.length >= MAX_FILES) {
      if (!problems.includes(tooMany)) problems.push(tooMany);
      break;
    }
    if (!room) {
      problems.push(`${file.name} did not fit: the message already holds as much text as it can.`);
      continue;
    }
    const text = file.text.slice(0, room);
    files.push(text === file.text ? file : { ...file, text, truncated: true });
    room -= text.length;
  }
  return { files, problems };
}

/** Reads `candidates` (a name, size and a way to read the text) into files, within what `have` leaves. */
export async function readTextFiles(
  candidates: { name: string; size?: number; mimeType?: string | null; text: () => Promise<string> }[],
  have: readonly AttachedFile[] = [],
): Promise<PickedFiles> {
  const files: AttachedFile[] = [];
  const problems: string[] = [];
  for (const c of candidates) {
    if (files.length >= MAX_FILES) {
      problems.push(tooMany);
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
    try {
      const text = await c.text();
      // Bytes that are not valid text read as U+FFFD. A file known to be text may
      // still hold some, in an older encoding.
      if (text.includes("\uFFFD") && !isKnownText(c.name, c.mimeType)) {
        problems.push(`${c.name} is not a text file.`);
        continue;
      }
      files.push(prepareFile(c.name, text, c.size ?? text.length));
    } catch (e) {
      problems.push(e instanceof Error ? e.message : `${c.name} could not be read.`);
    }
  }
  return fitTextFiles({ files, problems }, have);
}

/** The text of a picked file. The web hands over the File itself; a phone a copy in the cache, which is removed once read. */
async function textOf(a: DocumentPicker.DocumentPickerAsset): Promise<string> {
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
}

/** The system's file picker for one file, of any size, and its text; null when cancelled. */
export async function pickText(): Promise<string | null> {
  const result = await DocumentPicker.getDocumentAsync({ type: "*/*", copyToCacheDirectory: true });
  return result.canceled ? null : textOf(result.assets[0]!);
}

/** The system's file picker, then the chosen files read as text. Empty when cancelled. */
export async function pickTextFiles(): Promise<PickedFiles> {
  const result = await DocumentPicker.getDocumentAsync({
    type: "*/*",
    multiple: true,
    copyToCacheDirectory: true,
  });
  if (result.canceled) return { files: [], problems: [] };
  return readTextFiles(
    result.assets.map((a) => ({
      name: a.name,
      size: a.size,
      mimeType: a.mimeType,
      text: () => textOf(a),
    })),
  );
}
