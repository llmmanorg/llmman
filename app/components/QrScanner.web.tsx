// No camera scanning on the web: there the page is usually served by llmman
// itself, and a pairing code can be typed. Keeps the camera out of the web UI.

import type { PairingInfo } from "@/api/pairing";

export function QrScanner(_props: {
  visible: boolean;
  onClose: () => void;
  onPairing: (info: PairingInfo) => void;
}) {
  return null;
}
