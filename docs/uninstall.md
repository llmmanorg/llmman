# Uninstall llmman

To free space and keep llmman, use `llmman list` to pick a model. If it appears
in `llmman ps`, run `llmman stop <model>` first. Then run `llmman rm <model>`.
Leave `LLMMAN_NOPRUNE` unset to reclaim space. Layers shared with other models stay on disk.

## Stop the server and remove the program

Quit the desktop app from the tray. It stops only a server it started.
Check for a server it reused with `curl http://127.0.0.1:17434/api/version`.
If it still answers, [stop it according to how it started](troubleshooting.md#restart-the-server-with-a-setting).
Press Ctrl-C for a foreground `llmman serve` or stop the service below.
Unloading a model leaves the server running. Disable automatic startup too.

- Homebrew — `brew services stop llmman`
- Linux — `install.sh` can enable a user service. Check
  `systemctl --user status llmman.service`. If you have this unit, run `systemctl --user disable --now llmman.service`,
  delete `~/.config/systemd/user/llmman.service` and run `systemctl --user daemon-reload`.
- [Windows logon task](../packaging/scoop/README.md#run-in-the-background) — in PowerShell,
  run `Stop-ScheduledTask -TaskName llmman`, then `Unregister-ScheduledTask -TaskName llmman`.
- Docker — find the container with `docker ps -a`. Check mounts with `docker inspect --format '{{json .Mounts}}' <container>`.
  Run `docker stop <container>` if running. Back up any data inside it before `docker rm <container>`.

`install.sh` normally uses Homebrew. Check `command -v llmman` to see which copy you use.
Remove the Linux desktop formula before the CLI. The local model store stays on disk.

| Installed with | What to do |
|---|---|
| Linux desktop | `brew uninstall llmman-desktop`. Remove `llmman-desktop.desktop` from `$XDG_DATA_HOME/applications` (default `~/.local/share/applications`) only if it links to this formula. |
| macOS desktop | `brew uninstall --cask llmman-desktop` or move `llmman.app` from Applications to the Trash for a DMG install. |
| Windows desktop | Uninstall llmman under Settings → Apps → Installed apps. |
| Homebrew / Scoop / Cargo | `brew uninstall llmman`, `scoop uninstall llmman` or `cargo uninstall llmman` |
| Fedora RPM | `sudo dnf remove llmman` |
| `install.sh` direct binary | Delete `~/.local/bin/llmman`. |
| `install.ps1` | In `%LOCALAPPDATA%\Microsoft\WindowsApps`, delete `llmman.exe` and, if present, `llmman.exe.old`. |

## Optional cleanup

**Deleting the data directory removes all downloaded models in the default store.**
Back up what you want to keep before removing any of these files.

- Models, engine builds and logs live in `~/.local/share/llmman` or `%LOCALAPPDATA%\llmman`
  on Windows. An absolute `XDG_DATA_HOME` puts them in `$XDG_DATA_HOME/llmman` on either platform.
- If you set `LLMMAN_MODELS`, check that store and its neighbors `cache`, [server logs](troubleshooting.md#where-is-the-log),
  `prompts.jsonl`, `usage.jsonl` and `run_history.jsonl`. Delete only llmman files you no longer need.
- User settings live in `~/.config/llmman` (`%USERPROFILE%\.config\llmman` on Windows).
  Keep `/etc/llmman/llmman.conf` (`%SystemDrive%\etc\llmman\llmman.conf` on Windows) if others use it.
- Use `docker images` and `docker image rm <image-id>` for unused images. If you verified
  the README's `llmman` volume is no longer needed, `docker volume rm llmman` **deletes all data in it**.
