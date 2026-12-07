// Shares text with the system share sheet (shareText.web.ts: the browser's, else a download).

import { Share } from "react-native";

export async function shareText(text: string, _name: string): Promise<void> {
  await Share.share({ message: text });
}
