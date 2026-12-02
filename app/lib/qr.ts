// A QR code as rows of dark runs, to draw with plain views (no SVG): the
// encoder is qrcode-generator.

import createQr from "qrcode-generator";

/** The quiet zone every reader expects around the code, in modules. */
export const QUIET = 4;

export interface QrRuns {
  /** Modules per side, quiet zone included. */
  size: number;
  /** For each row, the dark runs as [start, length], in modules from the left edge. */
  rows: [number, number][][];
}

/** `text` encoded at error correction M, as dark runs per row. */
export function qrRuns(text: string): QrRuns {
  const qr = createQr(0, "M");
  qr.addData(text);
  qr.make();
  const n = qr.getModuleCount();
  const rows: [number, number][][] = [];
  for (let y = 0; y < n; y++) {
    const runs: [number, number][] = [];
    let x = 0;
    while (x < n) {
      if (!qr.isDark(y, x)) {
        x++;
        continue;
      }
      const start = x;
      while (x < n && qr.isDark(y, x)) x++;
      runs.push([start + QUIET, x - start]);
    }
    rows.push(runs);
  }
  return { size: n + 2 * QUIET, rows };
}
