# The background server

Client commands such as `llmman run`, `llmman pull` and `llmman launch` start
`llmman serve` in the background when nothing answers on `LLMMAN_HOST`
(default `http://127.0.0.1:17434`). It keeps running after the command exits,
and keeps its build and options until it is restarted. A daemon is only ever
started on this machine: a `LLMMAN_HOST` pointing elsewhere is used as it is,
and an unreachable one is an error rather than a spawn.

## Check whether it is running and its version

```sh
curl "${LLMMAN_HOST:-http://127.0.0.1:17434}/api/version"
```

The JSON response includes `"version"`, `"exe"` and `"pid"`. In PowerShell write `curl.exe`, with
`"$env:LLMMAN_HOST/api/version"` or the default URL when it is unset; add
`-H "Authorization: Bearer <key>"` when the server has
[API keys](configuration.md#authentication).

## Stop it

`llmman stop <MODEL>` only unloads a model; it leaves the background server
running. How to stop the server depends on how it was started:

- **Desktop app:** quit the app first (right-click the tray icon → **Quit**),
  as it keeps the server running and starts it again if it exits
  ([desktop/README.md](../desktop/README.md)). Quitting stops only a server
  the app started itself.
- **Homebrew service:** `brew services stop llmman`
- **systemd user unit** (added by `install.sh` when installed without
  Homebrew): `systemctl --user stop llmman` (killing the process alone is not
  enough because systemd restarts it)
- **Windows scheduled task:** `Stop-ScheduledTask llmman`
- **Terminal:** Ctrl-C on a foreground `llmman serve`.
- **Started by another command (`run`, `pull`, `launch`):**
  `pkill -f "llmman serve"` on Linux and macOS. On Windows, take the `pid` from
  the version check above and run `taskkill /PID <pid> /T /F`, which also ends
  the engines it started.

The same stops, paired with starting the server again, are in
[Restart the server with a setting](troubleshooting.md#restart-the-server-with-a-setting).

## Upgrade and restart

An upgrade leaves a running server alone until you restart it or reboot:

- **Homebrew:** `brew upgrade llmman`, then `brew services restart llmman` if
  running as a service ([packaging/homebrew/README.md](../packaging/homebrew/README.md#run-as-a-service)),
  or `pkill -f "llmman serve"` if started by another command
- **Scoop:** stop the daemon before updating (`scoop update` skips a running
  binary) with `Stop-ScheduledTask llmman` for the optional task, or the pid
  stop in [Stop it](#stop-it) when a client command started it without one,
  then start it again ([packaging/scoop/README.md](../packaging/scoop/README.md#run-in-the-background))
- **Windows script:** run `irm https://llmmanorg.github.io/install.ps1 | iex`
  again, then restart the server: `Stop-ScheduledTask llmman` and
  `Start-ScheduledTask llmman` for the task. Stop a daemon a client command
  started by pid (see [Stop it](#stop-it)); the next client command starts the
  new build
- **Linux / macOS script:** run `curl -fsSL https://llmmanorg.github.io/install.sh | sh`
  again, then stop the running server (`systemctl --user stop llmman` if using
  the systemd unit, else `pkill -f "llmman serve"`) and start it again the same
  way it ran: `systemctl --user start llmman` keeps it a managed unit, while
  the next client command would start an unmanaged daemon instead
- **Cargo:** stop the running server first (on Windows cargo cannot replace a
  running executable), then `cargo binstall llmman` or `cargo install llmman`,
  and start the server again as above

## Logs

When started automatically by another command, output goes to `serve.log` in
the parent directory of the [store](configuration.md#store-location):

- **Linux, macOS:** `~/.local/share/llmman/serve.log` (or
  `$XDG_DATA_HOME/llmman/serve.log`)
- **Windows:** `%LOCALAPPDATA%\llmman\serve.log`

An absolute `XDG_DATA_HOME` or `LLMMAN_MODELS` moves it. A server started
another way logs elsewhere: see [Where is the log?](troubleshooting.md#where-is-the-log).
