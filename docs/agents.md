# Agents for `llmman launch`

`llmman launch <name> --model <model>` starts a coding agent against your
local `llmman serve`. llmman only runs what is already installed (`dsh` is the
one exception, see below), so install the agent first. Run `llmman launch`
with no arguments to see which of them llmman finds.

The commands below are the ones this project's CI uses where CI installs the
agent, and the agent's own documented installer otherwise. CI pins some agent
versions (Claude Code, OpenCode and Hermes are not pinned); this page pins none, so check the agent's home page when a flag or setting
stops working. Only AGY has a stated minimum version, 1.1.13 (see the
[README](../README.md)).

| Agent | Install | First run | Home page |
|---|---|---|---|
| `claude` (Claude Code) | `npm install -g @anthropic-ai/claude-code` | `llmman launch claude --model <model>` | https://github.com/anthropics/claude-code |
| `opencode` (OpenCode) | `npm install -g opencode-ai` | `llmman launch opencode --model <model>` | https://github.com/sst/opencode |
| `codex` (OpenAI Codex CLI) | `npm install -g @openai/codex` | `llmman launch codex --model <model>` | https://github.com/openai/codex |
| `pi` (Pi coding agent) | `npm install -g @earendil-works/pi-coding-agent` | `llmman launch pi --model <model>` | https://www.npmjs.com/package/@earendil-works/pi-coding-agent |
| `omp` (OMP coding agent) | `bun install -g @oh-my-pi/pi-coding-agent` (needs [Bun](https://bun.sh)) | `llmman launch omp --model <model>` | https://www.npmjs.com/package/@oh-my-pi/pi-coding-agent |
| `cline` (Cline) | `npm install -g cline` | `llmman launch cline --model <model>` | https://www.npmjs.com/package/cline |
| `aider` (Aider) | `python -m pip install aider-install && aider-install` | `llmman launch aider --model <model>` | https://aider.chat |
| `copilot` (GitHub Copilot CLI) | `npm install -g @github/copilot` | `llmman launch copilot --model <model>` | https://github.com/github/copilot-cli |
| `droid` (Factory Droid CLI) | `npm install -g droid` | `llmman launch droid --model <model>` | https://factory.ai |
| `kimi` (Kimi Code CLI) | `curl -LsSf https://code.kimi.com/kimi-code/install.sh \| bash` | `llmman launch kimi --model <model>` | https://code.kimi.com |
| `gemini` (Gemini CLI) | `npm install -g @google/gemini-cli` | `llmman launch gemini --model <model>` | https://github.com/google-gemini/gemini-cli |
| `agy` (Google Antigravity CLI) | Download the archive for your platform from the [releases](https://github.com/google-antigravity/antigravity-cli/releases) (1.1.13 or newer), extract it, and put the `antigravity` file (`antigravity.exe` on Windows) on `PATH` renamed to `agy` (`agy.exe`), for example `tar -xzf <archive> && mv antigravity agy` | `llmman launch agy --model <model>` | https://github.com/google-antigravity/antigravity-cli |
| `hermes` (Hermes Agent) | `curl -fsSL https://hermes-agent.nousresearch.com/install.sh \| bash` | `llmman launch hermes --model <model>` | https://hermesagent.com/ |
| `openclaw` (OpenClaw) | `npm install -g openclaw` | `llmman launch openclaw --model <model>` | https://www.npmjs.com/package/openclaw |
| `qwen` (Qwen Code) | `npm install -g @qwen-code/qwen-code` | `llmman launch qwen --model <model>` | https://github.com/QwenLM/qwen-code |
| `dsh` (DeepSeek Harness) | `npm install -g @deepseek-ai/dsh`, or nothing: llmman runs it with `npx` when it is not installed (needs `npx` on `PATH`) | `llmman launch dsh --model <model>` | https://www.npmjs.com/package/@deepseek-ai/dsh |
| `goose` (Block goose) | `curl -fsSL https://github.com/aaif-goose/goose/releases/latest/download/download_cli.sh \| bash` | `llmman launch goose --model <model>` | https://github.com/aaif-goose/goose |
| `goose-desktop` (Block goose Desktop) | The desktop package from the [goose releases](https://github.com/aaif-goose/goose/releases): `.deb`, `.rpm` or macOS app. On Windows, unzip it and add the folder that holds `Goose.exe` (with its `resources` folder beside it) to `PATH` | `llmman launch goose-desktop --model <model>` | https://github.com/aaif-goose/goose |
| `grok` (Grok Build) | `curl -fsSL https://x.ai/cli/install.sh \| bash` | `llmman launch grok --model <model>` | https://x.ai |
| `docker-agent` (Docker Agent) | `brew install docker-agent`, or Docker Desktop | `llmman launch docker-agent --model <model>` | https://github.com/docker/docker-agent |
| `vibe` (Mistral Vibe CLI) | `uv tool install --python 3.14 mistral-vibe`, or `curl -LsSf https://mistral.ai/vibe/install.sh \| bash` | `llmman launch vibe --model <model>` | https://github.com/mistralai/mistral-vibe |
| `muse` (Meta Muse Code) | `curl -fsSL https://dev.meta.ai/install.sh \| bash` (macOS, Linux); on Windows `irm https://dev.meta.ai/install.ps1 \| iex` in PowerShell (CI does not run Muse on Windows: its `muse.cmd` shim drops the quotes in the JSON that `llmman launch` passes, so the launch may fail there) | `llmman launch muse --model <model>` | https://dev.meta.ai/docs/quickstart |
| `pool` (Poolside Pool) | Download `pool-<os>-<arch>.tar.gz` (`linux`, `darwin` or `windows`; `amd64` or `arm64`) from the [Pool releases](https://github.com/poolsideai/pool/releases/latest), check it against `checksums.txt` from the same release, extract it, and put the `pool-<os>-<arch>` file (`pool-windows-<arch>.exe` on Windows) on `PATH` renamed to `pool` (`pool.exe` on Windows). Example: [Pool on Linux](#pool-on-linux) | `llmman launch pool --model <model>` | https://github.com/poolsideai/pool |

## Notes

- **Failed downloads**: in the `curl ... \| bash` commands, run `set -o pipefail` first in bash (or use `curl -fsSL ... -o install.sh && bash install.sh`), so a failed download is not reported as success.
- **`dsh`**: with no global install, llmman runs the npm package through
  `npx` and prints a line saying so. Install it globally to skip the fetch.
- **`omp`**: OMP is a Bun package, so install [Bun](https://bun.sh) first.
  llmman also looks in `~/.bun/bin`.
- **`agy`**: needs version 1.1.13 or newer for Gemini API-key and
  custom-endpoint support.
- **Where llmman looks**: `PATH` first. For some agents it also checks
  `~/.local/bin`; Kimi Code uses `$KIMI_INSTALL_DIR/bin` or `~/.kimi-code/bin`.
  See [providers](providers.md).
- **Flags and models**: `--provider`, `--model`, and `--` pass-through
  arguments are described in the [README](../README.md) and in
  [launch defaults](configuration.md#launch-defaults).

### Pool on Linux

The Pool releases carry only archives and `checksums.txt`. llmman also finds
Pool where Pool's own `install.sh` or `install.ps1` puts it. For x86-64 Linux
(change `linux-amd64` for another platform; on Windows keep the `.exe`):

```sh
# Save as a script and run it with bash: it stops at the first failure.
set -euo pipefail
f=pool-linux-amd64.tar.gz
tag=$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/poolsideai/pool/releases/latest)
base=https://github.com/poolsideai/pool/releases/download/${tag##*/}
curl -fsSLO "$base/$f" -O "$base/checksums.txt"
grep " $f$" checksums.txt | sha256sum -c -   # macOS: shasum -a 256 -c -
tar -xzf "$f"
mkdir -p ~/.local/bin
install -m 755 pool-linux-amd64 ~/.local/bin/pool   # any directory on PATH
```
