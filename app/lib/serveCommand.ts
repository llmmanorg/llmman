// The command that restarts `llmman serve` listening on the network, shaped
// for the shell the server's own executable suggests (from /api/version's
// `exe`): PowerShell for a Windows .exe, the full path in quotes inside a
// macOS .app (where `llmman` is not on the PATH), and the plain form otherwise.

export interface ServeCommand {
  command: string;
  /** A line to show with the command, when the shell needs one. */
  note?: string;
}

const WINDOWS_EXE = /\.exe$/i;
const MAC_APP = /\.app[\\/]/i;

export function serveCommand(exe: string | undefined, key = "<key>"): ServeCommand {
  const path = exe?.trim() ?? "";
  if (WINDOWS_EXE.test(path)) {
    return {
      command: `$env:LLMMAN_HOST="0.0.0.0"; $env:LLMMAN_API_KEYS="${key}"; llmman serve`,
      note: "In PowerShell. The Windows desktop app does not add the llmman command, so llmman must be installed for the terminal too.",
    };
  }
  if (MAC_APP.test(path)) {
    return { command: `LLMMAN_HOST=0.0.0.0 LLMMAN_API_KEYS=${key} "${path}" serve` };
  }
  return { command: `LLMMAN_HOST=0.0.0.0 LLMMAN_API_KEYS=${key} llmman serve` };
}
