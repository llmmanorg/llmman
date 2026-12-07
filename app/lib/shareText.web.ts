// The web: the browser's share sheet when it has one, else a download of the text.

import { saveFile } from "@/lib/saveFile";

export async function shareText(text: string, name: string): Promise<void> {
  if (typeof navigator !== "undefined" && typeof navigator.share === "function") {
    try {
      await navigator.share({ text });
      return;
    } catch (e) {
      // Closing the sheet is not a failure; anything else falls back to the file.
      if (e instanceof DOMException && e.name === "AbortError") return;
    }
  }
  await saveFile(name, text, "text/plain");
}
