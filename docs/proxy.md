# Use llmman behind a company proxy

Set `HTTPS_PROXY` where the llmman server starts, and install your company's
certificate in the operating system if the proxy inspects traffic.

## Set the proxy

The [background server](server.md) does the downloads, and it keeps the
environment it was started with. Setting the variable only for `llmman pull`
has no effect on a server that is already running, so
[stop it](server.md#stop-it) first. Then, on Linux or macOS:

```sh
export HTTPS_PROXY=http://proxy.corp:3128
llmman serve
```

With a user name and password, write `http://user:password@proxy.corp:3128`.
Percent-encode special characters in them, such as `%40` for `@`.

For the systemd user service, run `systemctl --user edit llmman` and add:

```ini
[Service]
Environment="HTTPS_PROXY=http://proxy.corp:3128"
```

Write `%` as `%%` in that file. Then run `systemctl --user restart llmman`.
For PowerShell, `brew services` and the desktop app, see
[Restart the server with a setting](troubleshooting.md#restart-the-server-with-a-setting).
For the Windows scheduled task, run `setx HTTPS_PROXY http://proxy.corp:3128`,
then sign out and in again.

Set it in the shell you run llmman from as well. Some commands, such as
`llmman search`, connect from there and not from the server.

- `HTTP_PROXY` alone is not enough, because the downloads use HTTPS. Set it as
  well if you have a plain-HTTP [registry mirror](configuration.md#registry-mirrors).
- `ALL_PROXY` alone is not enough, because pulls from Docker Hub do not read it.
- `NO_PROXY` needs no entry for this machine: llmman adds the loopback
  addresses itself. For hosts the proxy cannot reach, such as an internal
  registry, set it the same way as `HTTPS_PROXY`, to a list separated by commas.
  If `LLMMAN_HOST` is not a loopback address, add its host in the shell you run
  llmman from.

## Trust the company certificate

A proxy that inspects HTTPS signs traffic with a private certificate. Without
it, pulls fail with `invalid peer certificate: UnknownIssuer` or
`certificate signed by unknown authority`.

Install the certificate in the operating system's store, which every download
uses. On Debian and Ubuntu:

```sh
sudo cp company-ca.crt /usr/local/share/ca-certificates/
sudo update-ca-certificates
```

Then restart the server. If `SSL_CERT_FILE` or `SSL_CERT_DIR` is set, it replaces
the system's store, so add the certificate there instead.

[`LLMMAN_TLS_CA`](configuration.md#environment-variables)
is not enough here: pulls from Docker Hub and the weight files from Hugging Face
do not use it. A Hugging Face pull can then stay at 0%.

## Hosts to allow

| Hosts | For |
|---|---|
| `registry-1.docker.io`, `auth.docker.io`, `production.cloudfront.docker.com` | Models from Docker Hub |
| `huggingface.co`, `*.huggingface.co`, `*.hf.co` (such as `cas-server.xethub.hf.co` and `us.aws.cdn.hf.co`) | Models from Hugging Face |
| `api.github.com`, `github.com`, `release-assets.githubusercontent.com` | The prebuilt llama.cpp engine |
| `releases.astral.sh`, `pypi.org`, `files.pythonhosted.org`, with the GitHub hosts | The `mlx-lm` engine on macOS |
| `hub.docker.com` | `llmman search`, with `huggingface.co` |
| `models.dev` | The list of hosted providers |

Docker and Hugging Face can change their download hosts; Docker has
[a list](https://docs.docker.com/desktop/setup/allow-list/).
[Other model sources](configuration.md#model-source-credentials),
[hosted providers](providers.md) and [web search](web-search.md) services use
their own hosts.

## What does not use the proxy

- **Engines in Docker:** the Docker daemon pulls the image, and it has
  [its own proxy settings](https://docs.docker.com/engine/daemon/proxy/).
- **[Direct web fetches](web-search.md):** these connect to the page themselves.
  Set `search.fetch` to a service, or `off`.
- **[Torrent pulls](torrent.md):** these connect to other peers directly.
- **[Managed Codex and Claude requests](providers.md)** (`/api/codex/*` and
  `/api/anthropic/*`): these need direct access to `chatgpt.com` and
  `api.anthropic.com`.
