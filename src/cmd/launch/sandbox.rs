//! `llmman launch --sandbox`.
//!
//! `sbx` hands the whole launch to `sbx run`, which serves the model
//! itself. The other backends keep launch's flow (local daemon, launcher
//! config) and only change how the integration process starts:
//!
//! - `seatbelt`: the installed binary under `sandbox-exec`, writes
//!   confined to the workspace, temp/cache dirs and the integration's state.
//! - `docker`, `podman`, `apple-container`, `microsandbox`: the
//!   integration from an image, with the workspace and state dirs mounted
//!   at their host paths over a per-integration `HOME`.
//! - `openshell`: the workspace uploaded to a sandbox that is kept for the
//!   changes to be downloaded.
//! - `nvx`: an OpenVMM microVM (`nvx sandbox run`) over an EROFS/GPT layer
//!   with non-overlapping mounts and guest-to-host networking.
//!
//! Launchers write [`agent_server`], the guest's address for the daemon.

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::Context;
use clap::ValueEnum;

use crate::container::identity::{docker_is_rootless, Identity};

/// Where `--sandbox` runs the integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Sandbox {
    /// Docker Sandboxes (`sbx run`), which also serves the model
    Sbx,
    /// macOS `sandbox-exec`, around the installed integration
    Seatbelt,
    /// A Docker container
    Docker,
    /// A Podman container
    Podman,
    /// Apple's `container` (macOS on Apple silicon)
    AppleContainer,
    /// A microsandbox (`msb`) microVM
    Microsandbox,
    /// An NVIDIA OpenShell sandbox
    Openshell,
    /// A Microsoft NVX (`nvx`) OpenVMM microVM
    Nvx,
}

impl Sandbox {
    fn name(self) -> &'static str {
        match self {
            Sandbox::Sbx => "sbx",
            Sandbox::Seatbelt => "seatbelt",
            Sandbox::Docker => "docker",
            Sandbox::Podman => "podman",
            Sandbox::AppleContainer => "apple-container",
            Sandbox::Microsandbox => "microsandbox",
            Sandbox::Openshell => "openshell",
            Sandbox::Nvx => "nvx",
        }
    }

    /// The engine behind a container sandbox, `None` for the rest.
    fn container_manager(self) -> Option<crate::container::ContainerManager> {
        match self {
            Sandbox::Docker => Some(crate::container::ContainerManager::Docker),
            Sandbox::Podman => Some(crate::container::ContainerManager::Podman),
            _ => None,
        }
    }

    fn cli(self) -> &'static str {
        match self {
            Sandbox::Sbx => "sbx",
            Sandbox::Seatbelt => SANDBOX_EXEC,
            Sandbox::Docker => "docker",
            Sandbox::Podman => "podman",
            Sandbox::AppleContainer => "container",
            Sandbox::Microsandbox => "msb",
            Sandbox::Openshell => "openshell",
            Sandbox::Nvx => "nvx",
        }
    }

    /// Where its program is installed from; seatbelt's comes with macOS.
    fn install_page(self) -> Option<&'static str> {
        match self {
            Sandbox::Sbx => Some("https://docs.docker.com/sandboxes-cli/install/"),
            Sandbox::Seatbelt => None,
            Sandbox::Docker => Some("https://docs.docker.com/get-started/get-docker/"),
            Sandbox::Podman => Some("https://podman.io/docs/installation"),
            Sandbox::AppleContainer => Some("https://github.com/apple/container"),
            Sandbox::Microsandbox => Some("https://github.com/superradcompany/microsandbox"),
            Sandbox::Openshell => Some("https://github.com/NVIDIA/OpenShell"),
            Sandbox::Nvx => Some("https://github.com/microsoft/nvx"),
        }
    }

    fn uses_image(self) -> bool {
        !matches!(self, Sandbox::Sbx | Sandbox::Seatbelt | Sandbox::Nvx)
    }

    /// True whenever the integration binary lives inside the guest rather than on the host PATH.
    fn runs_in_guest(self) -> bool {
        self.uses_image() || self == Sandbox::Nvx
    }

    /// The guest's name for the host's loopback, if not its own. On Linux
    /// docker/podman use `--network host`: a bridge can't reach a daemon
    /// bound to 127.0.0.1.
    fn host_alias(self, linux: bool) -> Option<&'static str> {
        match self {
            Sandbox::Sbx | Sandbox::Seatbelt => None,
            Sandbox::Docker => (!linux).then_some("host.docker.internal"),
            Sandbox::Podman => (!linux).then_some("host.containers.internal"),
            Sandbox::AppleContainer => Some(APPLE_HOST_DOMAIN),
            Sandbox::Microsandbox => Some("host.microsandbox.internal"),
            Sandbox::Openshell => Some(OPENSHELL_HOST),
            Sandbox::Nvx => Some(NVX_GATEWAY),
        }
    }
}

const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// Created with `container system dns create --localhost` (needs sudo).
const APPLE_HOST_DOMAIN: &str = "host.container.internal";

/// The gateway's host, reachable from a sandbox once policy allows it.
const OPENSHELL_HOST: &str = "host.openshell.internal";

/// Overrides [`DEFAULT_IMAGES`].
const IMAGE_ENV: &str = "LLMMAN_SANDBOX_IMAGE";

const NVX_LAYER_ENV: &str = "LLMMAN_NVX_LAYER";
const NVX_LAYER_FORMAT_ENV: &str = "LLMMAN_NVX_LAYER_FORMAT";
const NVX_SCRATCH_ENV: &str = "LLMMAN_NVX_SCRATCH";
const NVX_GATEWAY: &str = "192.0.2.1";
const NVX_NET: &str = "192.0.2.2/24";
const NVX_WORKLOAD_USER_ENV: &str = "LLMMAN_NVX_WORKLOAD_USER";
const NVX_WORKLOAD_USER: &str = "65534:65534";
const NVX_MEMORY_ENV: &str = "LLMMAN_NVX_MEMORY_MIB";
const NVX_TIMEOUT_ENV: &str = "LLMMAN_NVX_TIMEOUT";
const NVX_DEFAULT_TIMEOUT: &str = "86400";
const NVX_MAX_TIMEOUT_SECS: f64 = 31_536_000.0;
const NVX_GUEST_HOME: &str = "/home/llmman";
const NVX_GUEST_HOME_FALLBACK: &str = "/home/llmman-sandbox";
// The bounds of nvx's exec request (`protocol/exec.rs` and the 64 KiB control
// payload). Checked here to fail before a VM boots.
const NVX_ENV_FILE_MAX_BYTES: usize = 64 * 1024;
const NVX_MAX_ENV_ENTRIES: usize = 256;
const NVX_MAX_ARGUMENTS: usize = 64;
const NVX_MAX_ARGUMENT_BYTES: usize = 4096;

/// Docker Sandboxes' agent images: the agent on `PATH`, `tini` entrypoint.
const DEFAULT_IMAGES: &[(&str, &str)] = &[
    ("agy", "docker.io/sbx/antigravity-image:latest"),
    ("aider", "docker.io/sbx/aider-image:latest"),
    ("claude", "docker.io/sbx/claude-image:latest"),
    ("codex", "docker.io/sbx/codex-image:latest"),
    ("copilot", "docker.io/sbx/copilot-image:latest"),
    ("docker-agent", "docker.io/sbx/docker-agent-image:latest"),
    ("droid", "docker.io/sbx/droid-image:latest"),
    ("gemini", "docker.io/sbx/gemini-image:latest"),
    ("opencode", "docker.io/sbx/opencode-image:latest"),
    ("pi", "docker.io/sbx/pi-image:latest"),
    ("vibe", "docker.io/sbx/vibe-image:latest"),
];

const SBX_AGENTS: &[(&str, &str)] = &[
    ("claude", "claude"),
    ("codex", "codex"),
    ("copilot", "copilot"),
    ("docker-agent", "docker-agent"),
    ("opencode", "opencode"),
];

/// Host variables an image-based guest also gets: terminal, locale, and
/// what the state directories are found by.
const PASSTHROUGH_ENV: &[&str] = &[
    "TERM",
    "COLORTERM",
    "LANG",
    "LC_ALL",
    "CLAUDE_CONFIG_DIR",
    "CLINE_DIR",
    "CODEX_HOME",
    "COPILOT_HOME",
    "GH_CONFIG_DIR",
    "GROK_HOME",
    "HERMES_HOME",
    "KIMI_CODE_HOME",
    "KIMI_SHARE_DIR",
    "PI_CODING_AGENT_DIR",
    "PI_CONFIG_DIR",
    "QWEN_HOME",
    "VIBE_HOME",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
];

/// What an integration keeps on this machine and may write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Dir(PathBuf),
    /// A file and siblings extending its name (`~/.claude.json.backup`).
    /// Seatbelt only: a bind-mounted file can't be replaced by rename.
    Files(PathBuf),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NvxLayerFormat {
    Erofs,
    Gpt,
}

impl NvxLayerFormat {
    fn as_str(self) -> &'static str {
        match self {
            NvxLayerFormat::Erofs => "erofs",
            NvxLayerFormat::Gpt => "gpt",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NvxConfig {
    layer_path: PathBuf,
    layer_uuid: String,
    layer_format: NvxLayerFormat,
    scratch: Option<PathBuf>,
    workload_user: String,
    memory_mib: Option<u32>,
    timeout: String,
    hypervisor: &'static str,
}

struct Active {
    sandbox: Sandbox,
    integration: String,
    workspace: PathBuf,
    home: PathBuf,
    image: Option<String>,
    nvx: Option<NvxConfig>,
    state: Vec<State>,
}

static ACTIVE: OnceLock<Active> = OnceLock::new();

/// The daemon's URL for the integration. Built when asked for, after the
/// daemon has started: on port 0 the port is not known before.
pub fn agent_server() -> String {
    let server = crate::daemon::server();
    match ACTIVE.get() {
        Some(active) => agent_server_for(
            &server,
            active.sandbox.host_alias(cfg!(target_os = "linux")),
        )
        // prepare checked the same scheme and host; only the port differs.
        .expect("checked in prepare"),
        None => server,
    }
}

/// Whether the image's copy of the integration runs, not the host's.
pub fn runs_from_image() -> bool {
    ACTIVE.get().is_some_and(|a| a.sandbox.runs_in_guest())
}

pub fn active() -> bool {
    ACTIVE.get().is_some()
}

/// Whether the integration's environment is handed over on a command
/// line, where no key may go (see [`prepare`]'s `carries_key`).
pub fn env_on_command_line() -> bool {
    ACTIVE
        .get()
        .is_some_and(|a| a.sandbox == Sandbox::Openshell)
}

/// Checks `sandbox` can run `integration`, before the daemon starts.
/// `configured_by_file`: the launcher writes config under `~`, which
/// OpenShell never sees. `carries_key`: the integration is handed a real
/// key, which OpenShell could only take on its command line.
pub fn prepare(
    sandbox: Sandbox,
    integration: &str,
    state: Vec<State>,
    configured_by_file: bool,
    carries_key: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(sandbox != Sandbox::Sbx, "--sandbox sbx is not prepared");
    anyhow::ensure!(!cfg!(windows), on_windows(sandbox, integration));
    anyhow::ensure!(
        sandbox != Sandbox::Openshell || !configured_by_file,
        "--sandbox openshell cannot run {integration}: llmman configures it through files in \
         your home directory, which an OpenShell sandbox does not receive"
    );
    anyhow::ensure!(
        sandbox != Sandbox::Openshell || !carries_key,
        "--sandbox openshell takes the integration's environment only on its command line, \
         so it cannot be given an API key (--provider, --overflow-provider, LLMMAN_API_KEY)"
    );
    let daemon = crate::daemon::server();
    check_host(sandbox, &daemon)?;
    let image = sandbox
        .uses_image()
        .then(|| image(integration, std::env::var(IMAGE_ENV).ok().as_deref()))
        .transpose()?;
    let nvx = (sandbox == Sandbox::Nvx)
        .then(nvx_config_from_env)
        .transpose()?;
    // Only checked here, before the daemon starts: agent_server builds the
    // URL once the port is known.
    agent_server_for(&daemon, sandbox.host_alias(cfg!(target_os = "linux")))?;
    let (cwd, home) = cwd_and_home()?;
    // A relative state path (`GROK_HOME=state`) is relative to the cwd,
    // which the guest shares; mount destinations must be absolute.
    let state: Vec<State> = state
        .into_iter()
        .map(|s| match s {
            State::Dir(p) => State::Dir(cwd.join(p)),
            State::Files(p) => State::Files(cwd.join(p)),
        })
        .collect();
    // They come from the environment (`CLAUDE_CONFIG_DIR=/`).
    for state in &state {
        if let State::Dir(dir) = state {
            anyhow::ensure!(
                !contains_home(dir, &home),
                "--sandbox would let {integration} write all of {}, which contains your home \
                 directory",
                dir.display()
            );
        }
    }
    ACTIVE
        .set(Active {
            sandbox,
            integration: integration.to_string(),
            workspace: workspace(&cwd, &home)?,
            home,
            image,
            nvx,
            state,
        })
        .map_err(|_| anyhow::anyhow!("a sandbox is already prepared"))
}

/// Runs the integration in the prepared sandbox; returns its exit code.
/// `env` overlays the inherited environment, later entries winning;
/// `remove_env` is stripped before launch.
pub fn run(
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
) -> anyhow::Result<i32> {
    let active = ACTIVE.get().context("no sandbox prepared")?;
    let filtered;
    let env = if active.sandbox.runs_in_guest() {
        filtered = without_path(env);
        &filtered[..]
    } else {
        env
    };
    match active.sandbox {
        Sandbox::Sbx => anyhow::bail!("--sandbox sbx is not prepared"),
        Sandbox::Seatbelt => run_seatbelt(active, bin, args, env, remove_env),
        Sandbox::Openshell => run_openshell(active, bin, args, env, remove_env),
        Sandbox::Nvx => run_nvx(active, bin, args, env, remove_env),
        sandbox => {
            let mut plan = plan(active, bin, args, env)?;
            plan.command = unsetting(remove_env, plan.command);
            let linux = cfg!(target_os = "linux");
            let argv = image_args(
                sandbox,
                &plan,
                interactive(),
                linux,
                &identity(sandbox, linux),
            );
            // `-e NAME` takes the value from here, keeping keys off argv.
            let mut cmd = Command::new(sandbox.cli());
            cmd.args(argv).envs(&plan.env);
            status_code(cmd, sandbox.cli())
        }
    }
}

/// `sbx run <agent>` with the same model flags, in the current directory.
pub fn run_sbx(
    integration: &str,
    model: Option<&str>,
    provider: Option<&str>,
    overflow: Option<(&str, &str)>,
    variant: Option<&str>,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let agent = sbx_agent(integration)?;
    // sbx mounts the current directory, which must not contain the home directory
    let (cwd, home) = cwd_and_home()?;
    workspace(&cwd, &home)?;
    let sbx = crate::find_on_path("sbx").with_context(|| {
        sbx_missing(
            integration,
            crate::find_on_path("docker").is_some(),
            cfg!(windows),
        )
    })?;
    let mut cmd = Command::new(sbx);
    cmd.args(sbx_args(
        agent, model, provider, overflow, variant, extra_args,
    ));
    std::process::exit(status_code(cmd, "sbx")?);
}

/// Says what sbx is, which `--sandbox` alone runs without naming it, and
/// that docker will do where it can (see [`prepare`]).
fn sbx_missing(integration: &str, docker: bool, windows: bool) -> String {
    let docker = docker && !windows && has_default_image(integration);
    let or = docker.then_some("\nor use --sandbox docker, which is already installed.");
    not_installed(Sandbox::Sbx) + or.unwrap_or_default() + SANDBOX_DOC
}

/// Ends the message about a missing program.
const SANDBOX_DOC: &str = "\nEvery sandbox is listed in docs/sandbox.md.";

fn not_installed(sandbox: Sandbox) -> String {
    let (cli, name) = (sandbox.cli(), sandbox.name());
    let mut message = match sandbox {
        Sandbox::Sbx => "sbx (Docker Sandboxes) is not installed".to_string(),
        _ => format!("{cli} is not installed"),
    };
    message.push_str(&format!("; --sandbox {name} runs the integration with it."));
    if let Some(page) = sandbox.install_page() {
        message.push_str(&format!("\nInstall it: {page}"));
    }
    message
}

/// Only sbx runs on Windows, and not every integration.
fn on_windows(sandbox: Sandbox, integration: &str) -> String {
    let mut message = format!("--sandbox {} is not supported on Windows", sandbox.name());
    if sbx_agent(integration).is_ok() {
        message.push_str("; use --sandbox sbx");
    }
    message
}

fn has_default_image(integration: &str) -> bool {
    DEFAULT_IMAGES
        .iter()
        .any(|(id, _)| id.eq_ignore_ascii_case(integration))
}

fn sbx_agent(integration: &str) -> anyhow::Result<&'static str> {
    let name = integration.to_lowercase();
    SBX_AGENTS
        .iter()
        .find(|(id, _)| *id == name)
        .map(|(_, agent)| *agent)
        .ok_or_else(|| {
            let supported: Vec<&str> = SBX_AGENTS.iter().map(|(id, _)| *id).collect();
            let mut message = format!(
                "sbx has no {name} agent; --sandbox sbx runs {}",
                supported.join(", ")
            );
            if !cfg!(target_os = "windows") && has_default_image(&name) {
                message.push_str(&format!(
                    "\nTry --sandbox docker, which has an image for {name}."
                ));
            }
            anyhow::anyhow!(message)
        })
}

fn sbx_args(
    agent: &str,
    model: Option<&str>,
    provider: Option<&str>,
    overflow: Option<(&str, &str)>,
    variant: Option<&str>,
    extra_args: &[String],
) -> Vec<String> {
    let mut args = vec!["run".to_string(), agent.to_string()];
    let (overflow_provider, overflow_model) = overflow.unzip();
    for (name, value) in [
        ("--model", model),
        ("--provider", provider),
        ("--overflow-provider", overflow_provider),
        ("--overflow-model", overflow_model),
        ("--variant", variant),
    ] {
        if let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) {
            args.extend([name.to_string(), value.to_string()]);
        }
    }
    if !extra_args.is_empty() {
        args.push("--".to_string());
        args.extend_from_slice(extra_args);
    }
    args
}

// ---------------------------------------------------------------------------
// Pre-flight
// ---------------------------------------------------------------------------

fn check_host(sandbox: Sandbox, daemon: &str) -> anyhow::Result<()> {
    match sandbox {
        Sandbox::Seatbelt => {
            anyhow::ensure!(cfg!(target_os = "macos"), "--sandbox seatbelt needs macOS");
            anyhow::ensure!(
                Path::new(SANDBOX_EXEC).is_file(),
                "--sandbox seatbelt needs {SANDBOX_EXEC}, which is missing"
            );
            return Ok(());
        }
        Sandbox::AppleContainer => anyhow::ensure!(
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            "--sandbox apple-container needs macOS on Apple silicon"
        ),
        Sandbox::Nvx => {
            anyhow::ensure!(
                cfg!(target_os = "linux"),
                "--sandbox nvx is supported on Linux only"
            );
            anyhow::ensure!(
                Path::new("/dev/kvm").exists() || Path::new("/dev/mshv").exists(),
                "--sandbox nvx needs /dev/kvm or /dev/mshv"
            );
        }
        _ => {}
    }
    let cli = sandbox.cli();
    anyhow::ensure!(
        crate::find_on_path(cli).is_some(),
        not_installed(sandbox) + SANDBOX_DOC
    );
    let daemon_local = reqwest::Url::parse(daemon).is_ok_and(|u| is_loopback(&u));
    match sandbox {
        // Its host network is RootlessKit's, without the host's loopback.
        Sandbox::Docker if cfg!(target_os = "linux") && daemon_local && docker_is_rootless() => {
            anyhow::bail!(
                "--sandbox docker cannot reach llmman serve on loopback through rootless Docker; \
                 use --sandbox podman, or set LLMMAN_HOST to an address the container can reach"
            )
        }
        Sandbox::AppleContainer => {
            let out = output("container", &["system", "dns", "list"])?;
            anyhow::ensure!(
                lists_domain(&out, APPLE_HOST_DOMAIN),
                "--sandbox apple-container reaches llmman serve at {APPLE_HOST_DOMAIN}, which \
                 needs a one-time setup:\n  sudo container system dns create \
                 {APPLE_HOST_DOMAIN} --localhost 203.0.113.113"
            );
        }
        Sandbox::Openshell => {
            // `openshell status` exits 0 whatever the state.
            let out = output("openshell", &["status", "-o", "json"])?;
            check_openshell_status(&out, daemon_local)?;
        }
        _ => {}
    }
    Ok(())
}

/// Stdout of a successful `program args`.
fn output(program: &str, args: &[&str]) -> anyhow::Result<String> {
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("run {program}"))?;
    anyhow::ensure!(
        out.status.success(),
        "{program} {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Whether `container system dns list` output names `domain`.
fn lists_domain(output: &str, domain: &str) -> bool {
    output
        .split_whitespace()
        .any(|word| word.trim_end_matches('.').eq_ignore_ascii_case(domain))
}

/// The gateway must speak gRPC (`connected`, not `connected_http`), and a
/// loopback daemon is only reachable through a gateway on this machine,
/// since `host.openshell.internal` is the gateway's host.
fn check_openshell_status(json: &str, daemon_local: bool) -> anyhow::Result<()> {
    let status: serde_json::Value = serde_json::from_str(json).unwrap_or_default();
    let state = status["status"].as_str().unwrap_or("unknown");
    anyhow::ensure!(
        state == "connected",
        "--sandbox openshell needs a connected OpenShell gateway; openshell status reports \
         {state:?}"
    );
    let gateway = status["server"].as_str().unwrap_or_default();
    anyhow::ensure!(
        !daemon_local || reqwest::Url::parse(gateway).is_ok_and(|u| is_loopback(&u)),
        "the OpenShell gateway at {gateway} is not on this machine, so its sandboxes cannot \
         reach llmman serve on loopback; set LLMMAN_HOST to a daemon the gateway can reach"
    );
    Ok(())
}

/// [`IMAGE_ENV`], else the default image for `integration`.
fn image(integration: &str, configured: Option<&str>) -> anyhow::Result<String> {
    if let Some(image) = configured.map(str::trim).filter(|i| !i.is_empty()) {
        return Ok(image.to_string());
    }
    DEFAULT_IMAGES
        .iter()
        .find(|(id, _)| *id == integration)
        .map(|(_, image)| image.to_string())
        .with_context(|| {
            format!(
                "there is no default sandbox image for {integration}; set {IMAGE_ENV} to an \
                 image with {integration} installed"
            )
        })
}

fn is_loopback(url: &reqwest::Url) -> bool {
    url.host_str().is_some_and(crate::is_loopback_host)
}

/// `server` with a loopback host renamed `alias`; other hosts unchanged.
fn agent_server_for(server: &str, alias: Option<&str>) -> anyhow::Result<String> {
    let Some(alias) = alias else {
        return Ok(server.to_string());
    };
    let mut url = reqwest::Url::parse(server).with_context(|| format!("parse {server}"))?;
    if !is_loopback(&url) {
        return Ok(server.to_string());
    }
    anyhow::ensure!(
        url.scheme() != "https",
        "the sandbox reaches llmman serve at {alias}, a name its TLS certificate does not \
         carry; use plain http on loopback, or set LLMMAN_HOST to a name the certificate has"
    );
    url.set_host(Some(alias))
        .with_context(|| format!("set host {alias}"))?;
    Ok(url.origin().ascii_serialization())
}

/// The enclosing Git work tree, else the cwd; never `~` or above it (a
/// dotfiles repo in `~` falls back to the cwd).
fn workspace(cwd: &Path, home: &Path) -> anyhow::Result<PathBuf> {
    let git_root = cwd.ancestors().find(|dir| dir.join(".git").exists());
    git_root
        .into_iter()
        .chain([cwd])
        .find(|dir| !contains_home(dir, home))
        .map(Path::to_path_buf)
        .with_context(|| {
            format!(
                "--sandbox would let the integration write all of {}, which contains your home \
                 directory; run it from a project directory",
                cwd.display()
            )
        })
}

/// `env` less `PATH`: a launcher's (qwen sets one) names host directories.
fn without_path(env: &[(String, String)]) -> Vec<(String, String)> {
    env.iter().filter(|(k, _)| k != "PATH").cloned().collect()
}

fn cwd_and_home() -> anyhow::Result<(PathBuf, PathBuf)> {
    Ok((
        std::env::current_dir().context("current directory")?,
        dirs::home_dir().context("no home directory")?,
    ))
}

/// Whether writing all of `dir` would include the home directory.
fn contains_home(dir: &Path, home: &Path) -> bool {
    real_path(home).starts_with(real_path(dir))
}

fn interactive() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

fn utf8(path: &Path) -> anyhow::Result<&str> {
    path.to_str()
        .with_context(|| format!("{} is not UTF-8", path.display()))
}

/// The integration's command line inside an image: found on its `PATH`.
fn guest_command(bin: &Path, args: &[String]) -> anyhow::Result<Vec<String>> {
    let program = bin.file_name().map(Path::new).unwrap_or(bin);
    let mut command = vec![utf8(program)?.to_string()];
    command.extend_from_slice(args);
    Ok(command)
}

/// `-e` and `--env` cannot unset a variable the image sets itself.
fn unsetting(remove_env: &[&str], command: Vec<String>) -> Vec<String> {
    if remove_env.is_empty() {
        return command;
    }
    let mut unset = vec!["env".to_string()];
    for name in remove_env {
        unset.extend(["-u".to_string(), name.to_string()]);
    }
    unset.extend(command);
    unset
}

// ---------------------------------------------------------------------------
// seatbelt
// ---------------------------------------------------------------------------

fn run_seatbelt(
    active: &Active,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
) -> anyhow::Result<i32> {
    let cmd = seatbelt_command(active, bin, args, env, remove_env)?;
    status_code(cmd, SANDBOX_EXEC)
}

fn seatbelt_command(
    active: &Active,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
) -> anyhow::Result<Command> {
    let (dirs, files) = seatbelt_writable(active);
    let workspace = real_path(&active.workspace);
    let mut cmd = Command::new(SANDBOX_EXEC);
    cmd.arg("-p")
        .arg(seatbelt_profile(&dirs, &files, &workspace)?)
        .arg(bin)
        .args(args);
    cmd.envs(env.iter().map(|(k, v)| (k, v)));
    for name in remove_env {
        cmd.env_remove(name);
    }
    Ok(cmd)
}

/// Real paths, which seatbelt matches (`/tmp` and `/var` are symlinks).
fn seatbelt_writable(active: &Active) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let home = &active.home;
    let mut dirs = vec![
        active.workspace.clone(),
        PathBuf::from("/private/tmp"),
        home.join("Library").join("Caches"),
        home.join(".cache"),
        home.join(".npm"),
    ];
    if let Some(tmp) = std::env::var_os("TMPDIR").map(|t| real_path(Path::new(&t))) {
        // `/private/var/folders/<xx>/<id>/T`: its parent holds the user's
        // cache dir (`C`) too.
        match tmp.parent() {
            Some(parent) if tmp.ends_with("T") => dirs.push(parent.to_path_buf()),
            _ => dirs.push(tmp),
        }
    }
    let mut files = Vec::new();
    for state in &active.state {
        match state {
            State::Dir(dir) => dirs.push(dir.clone()),
            State::Files(file) => files.push(file.clone()),
        }
    }
    let real = |paths: Vec<PathBuf>| paths.iter().map(|p| real_path(p)).collect();
    (real(dirs), real(files))
}

/// `path` with its deepest existing ancestor resolved.
fn real_path(path: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut existing = path;
    loop {
        if let Ok(real) = existing.canonicalize() {
            return rest.iter().rev().fold(real, |acc, part| acc.join(part));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Everything readable; writes only to `dirs`, `files` (and names
/// extending them) and terminal devices, never to a `.git` in
/// `workspace`: Git runs hooks and config settings (`core.fsmonitor`)
/// from there on the host. The later rule wins.
fn seatbelt_profile(
    dirs: &[PathBuf],
    files: &[PathBuf],
    workspace: &Path,
) -> anyhow::Result<String> {
    let mut profile = String::from(
        "(version 1)\n\
         (allow default)\n\
         (deny file-write*)\n\
         (allow file-write*\n\
         \x20   (literal \"/dev/null\")\n\
         \x20   (literal \"/dev/zero\")\n\
         \x20   (literal \"/dev/tty\")\n\
         \x20   (literal \"/dev/ptmx\")\n\
         \x20   (literal \"/dev/dtracehelper\")\n\
         \x20   (regex #\"^/dev/ttys[0-9]+$\")\n\
         \x20   (regex #\"^/dev/fd/\")\n",
    );
    for dir in dirs {
        profile.push_str(&format!("    (subpath \"{}\")\n", sbpl_path(dir)?));
    }
    for file in files {
        let path = regex_escape(sbpl_path(file)?);
        profile.push_str(&format!("    (regex #\"^{path}\")\n"));
    }
    profile.push_str(")\n");
    let workspace = regex_escape(sbpl_path(workspace)?);
    profile.push_str(&format!(
        "(deny file-write* (regex #\"^{workspace}/(.*/)?\\.git(/|$)\"))\n"
    ));
    Ok(profile)
}

/// Refuses quotes, backslashes and control characters rather than
/// escaping them: SBPL string and regex literals escape differently.
fn sbpl_path(path: &Path) -> anyhow::Result<&str> {
    let text = utf8(path)?;
    anyhow::ensure!(
        !text
            .chars()
            .any(|c| c == '"' || c == '\\' || c.is_control()),
        "--sandbox seatbelt cannot express the path {text:?}"
    );
    Ok(text)
}

fn regex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if ".^$|?*+()[]{}".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

// ---------------------------------------------------------------------------
// docker, podman, apple-container, microsandbox
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Mount {
    host: String,
    guest: String,
    read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Plan {
    image: String,
    /// Parents first.
    mounts: Vec<Mount>,
    workdir: String,
    env: BTreeMap<String, String>,
    command: Vec<String>,
}

/// Mounts the workspace and state dirs at their host paths over a `HOME`
/// llmman keeps per integration, pre-creating what an engine would
/// otherwise create as root.
fn plan(
    active: &Active,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
) -> anyhow::Result<Plan> {
    let home = &active.home;
    let sandbox_home = crate::data_root()?
        .join("sandbox")
        .join(&active.integration);
    let create = |dir: &Path| {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))
    };
    // Resolved: microsandbox refuses a source reached through a symlink.
    let source = |dir: &Path| -> anyhow::Result<String> {
        mount_path(
            &dir.canonicalize()
                .with_context(|| format!("resolve {}", dir.display()))?,
        )
    };
    create(&sandbox_home)?;
    let mount = |host: &Path, guest: &Path, read_only| -> anyhow::Result<Mount> {
        Ok(Mount {
            host: source(host)?,
            guest: mount_path(guest)?,
            read_only,
        })
    };
    let mut mounts = vec![mount(&sandbox_home, home, false)?];
    let state_dirs = active.state.iter().filter_map(|s| match s {
        State::Dir(dir) => Some(dir),
        State::Files(_) => None,
    });
    for dir in std::iter::once(&active.workspace).chain(state_dirs) {
        create(dir)?;
        if let Ok(rel) = dir.strip_prefix(home) {
            create(&sandbox_home.join(rel))?;
        }
        let next = mount(dir, dir, false)?;
        if !mounts.iter().any(|m| m.guest == next.guest) {
            mounts.push(next);
        }
    }
    // Git runs hooks and config settings (`core.fsmonitor`) from here on
    // the host. A mount point also can't be renamed away. A linked worktree
    // has a `.git` file instead of a directory; its gitdir and commondir are
    // outside the workspace and must be mounted too for read-only Git access.
    for (host, guest) in git_metadata_paths(&active.workspace)? {
        let next = mount(&host, &guest, true)?;
        if !mounts.iter().any(|m| m.guest == next.guest) {
            mounts.push(next);
        }
    }
    let mut env = guest_env(home, env, |name| std::env::var(name).ok())?;
    if active.sandbox == Sandbox::Microsandbox {
        // Its agent is PID 1, so the image's `tini` must be a subreaper.
        env.insert("TINI_SUBREAPER".to_string(), "1".to_string());
    }
    Ok(Plan {
        image: active.image.clone().context("no sandbox image")?,
        mounts,
        workdir: mount_path(&std::env::current_dir()?)?,
        env,
        command: guest_command(bin, args)?,
    })
}

/// A path every engine's `-v host:guest` can take.
fn mount_path(path: &Path) -> anyhow::Result<String> {
    let text = utf8(path)?;
    anyhow::ensure!(
        !text.contains([':', ',']),
        "--sandbox cannot mount {text}: it contains ':' or ','"
    );
    Ok(text.to_string())
}

/// Paths Git needs to read repository metadata in `workspace`. Normal
/// repositories have a `.git` directory. Linked worktrees and submodules
/// instead have a `.git` file pointing at a gitdir; linked worktrees also
/// have a `commondir` file pointing at the shared object database and refs.
fn git_metadata_paths(workspace: &Path) -> anyhow::Result<Vec<(PathBuf, PathBuf)>> {
    let dot_git = workspace.join(".git");
    let dot_git_metadata = match std::fs::symlink_metadata(&dot_git) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspect Git metadata path {}", dot_git.display()));
        }
    };
    // The workspace itself is mounted writable into the sandbox. Never follow
    // a workspace-controlled `.git` symlink into an arbitrary host directory.
    anyhow::ensure!(
        !dot_git_metadata.file_type().is_symlink(),
        "Git metadata path {} must not be a symlink",
        dot_git.display()
    );
    let mut paths = vec![(dot_git.clone(), dot_git.clone())];
    if !dot_git_metadata.is_file() {
        return Ok(paths);
    }

    let contents = std::fs::read_to_string(&dot_git)
        .with_context(|| format!("read Git worktree pointer {}", dot_git.display()))?;
    let Some(target) = contents.trim().strip_prefix("gitdir: ") else {
        return Ok(paths);
    };
    let target = Path::new(target);
    let git_guest = if target.is_absolute() {
        target.to_path_buf()
    } else {
        workspace.join(target)
    };
    let git_dir = git_guest
        .canonicalize()
        .with_context(|| format!("resolve Git metadata directory {}", git_guest.display()))?;
    anyhow::ensure!(
        git_dir.is_dir(),
        "Git metadata directory {} referenced by {} does not exist",
        git_guest.display(),
        dot_git.display()
    );
    let workspace_real = workspace.canonicalize()?;
    let dot_git_real = dot_git.canonicalize()?;
    let git_inside_workspace = git_dir.starts_with(&workspace_real);
    if !git_inside_workspace {
        // A writable workspace can replace `.git` with an arbitrary pointer.
        // Only accept an external gitdir that proves it is a real linked
        // worktree by pointing back to this workspace's `.git` file.
        let backlink_file = git_dir.join("gitdir");
        anyhow::ensure!(backlink_file.is_file(), "Git metadata directory {} is outside the workspace and has no linked-worktree backlink", git_dir.display());
        let backlink = std::fs::read_to_string(&backlink_file)?;
        let backlink = Path::new(backlink.trim());
        let backlink = if backlink.is_absolute() {
            backlink.to_path_buf()
        } else {
            git_dir.join(backlink)
        };
        anyhow::ensure!(
            backlink.canonicalize()? == dot_git_real,
            "Git metadata directory {} does not point back to this workspace",
            git_dir.display()
        );
        let worktrees_dir = git_dir
            .parent()
            .context("Git metadata directory has no parent")?;
        anyhow::ensure!(
            worktrees_dir
                .file_name()
                .is_some_and(|name| name == "worktrees"),
            "Git metadata directory {} is not below a Git worktrees directory",
            git_dir.display()
        );
        let common_dir = worktrees_dir
            .parent()
            .context("Git worktrees directory has no common directory")?;
        anyhow::ensure!(
            common_dir.join("objects").is_dir(),
            "Git metadata directory {} is not below a Git common directory",
            git_dir.display()
        );
    }
    paths.push((git_dir.clone(), git_guest.clone()));

    let common_file = git_dir.join("commondir");
    if common_file.is_file() {
        let common = std::fs::read_to_string(&common_file)
            .with_context(|| format!("read Git common directory {}", common_file.display()))?;
        let common = Path::new(common.trim());
        let common_guest = if common.is_absolute() {
            common.to_path_buf()
        } else {
            // Reject symlinks only on the relative traversal from git_guest
            // to common_guest. A symlink shared by both paths is harmless:
            // the container mounts both destinations in the same alias tree.
            let mut path = git_guest.clone();
            for component in common.components() {
                match component {
                    std::path::Component::CurDir => {}
                    std::path::Component::ParentDir => {
                        anyhow::ensure!(
                            !std::fs::symlink_metadata(&path)?.file_type().is_symlink(),
                            "cannot safely mount relative Git common directory through symlinked gitdir path {}",
                            git_guest.display()
                        );
                        path.pop();
                    }
                    std::path::Component::Normal(name) => {
                        anyhow::ensure!(
                            !std::fs::symlink_metadata(&path)?.file_type().is_symlink(),
                            "cannot safely mount relative Git common directory through symlinked gitdir path {}",
                            git_guest.display()
                        );
                        path.push(name);
                    }
                    std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                        anyhow::bail!("relative Git common directory has an absolute component")
                    }
                }
            }
            anyhow::ensure!(
                !std::fs::symlink_metadata(&path)?.file_type().is_symlink(),
                "cannot safely mount relative Git common directory through symlinked gitdir path {}",
                git_guest.display()
            );
            git_guest.join(common)
        };
        anyhow::ensure!(
            common_guest.is_dir(),
            "Git common directory {} referenced by {} does not exist",
            common_guest.display(),
            common_file.display()
        );
        let common_real = common_guest
            .canonicalize()
            .with_context(|| format!("resolve Git common directory {}", common_guest.display()))?;
        let trusted_common = if git_inside_workspace {
            common_real.starts_with(&workspace_real)
        } else {
            let worktrees_dir = git_dir.parent();
            worktrees_dir.is_some_and(|worktrees| {
                worktrees
                    .file_name()
                    .is_some_and(|name| name == "worktrees")
                    && worktrees.parent() == Some(common_real.as_path())
                    && common_real.join("objects").is_dir()
            })
        };
        anyhow::ensure!(
            trusted_common,
            "Git common directory {} is not trusted metadata for {}",
            common_real.display(),
            git_dir.display()
        );
        paths.push((common_real, common_guest));
    }
    Ok(paths)
}

fn guest_env(
    home: &Path,
    env: &[(String, String)],
    host: impl Fn(&str) -> Option<String>,
) -> anyhow::Result<BTreeMap<String, String>> {
    let mut out: BTreeMap<String, String> = PASSTHROUGH_ENV
        .iter()
        .filter_map(|name| Some((name.to_string(), host(name)?)))
        .collect();
    out.insert("HOME".to_string(), mount_path(home)?);
    out.extend(env.iter().cloned());
    Ok(out)
}

/// [`Identity`] for `sandbox`: the shared rule applies to the docker and
/// podman sandboxes; the others run as the image's user.
fn identity(sandbox: Sandbox, linux: bool) -> Identity {
    crate::container::identity::identity(sandbox.container_manager(), linux)
}

/// On Linux, docker/podman also get the host network and no SELinux
/// labelling, which would deny writes to unrelabelled mounts (and
/// relabelling would change the user's own files).
fn image_args(
    sandbox: Sandbox,
    plan: &Plan,
    tty: bool,
    linux: bool,
    identity: &Identity,
) -> Vec<String> {
    let mut args: Vec<String> = vec!["run".into()];
    if sandbox == Sandbox::Microsandbox {
        // Unnamed, so removed on exit; attaches when stdin is a terminal.
        args.extend(["--net".into(), "public,host".into()]);
    } else {
        args.extend(["--rm".into(), "-i".into()]);
        if tty {
            args.push("-t".into());
        }
    }
    if matches!(sandbox, Sandbox::Docker | Sandbox::Podman) && linux {
        args.extend(["--network".into(), "host".into()]);
        args.extend(["--security-opt".into(), "label=disable".into()]);
    }
    match identity {
        Identity::Image => {}
        Identity::User { uid, gid } => {
            args.extend(["--user".into(), Identity::user_arg(*uid, *gid)])
        }
        Identity::KeepId => args.push("--userns=keep-id".into()),
    }
    for Mount {
        host,
        guest,
        read_only,
    } in &plan.mounts
    {
        let volume = match (sandbox, read_only) {
            // `-v` has no documented read-only option for `container`.
            (Sandbox::AppleContainer, true) => {
                args.extend([
                    "--mount".into(),
                    format!("type=bind,source={host},target={guest},readonly"),
                ]);
                continue;
            }
            (_, true) => format!("{host}:{guest}:ro"),
            // microsandbox otherwise creates host files owner-only.
            (Sandbox::Microsandbox, false) => format!("{host}:{guest}:host-perms=mirror"),
            (_, false) => format!("{host}:{guest}"),
        };
        args.extend(["-v".into(), volume]);
    }
    args.extend(["-w".into(), plan.workdir.clone()]);
    for name in plan.env.keys() {
        args.extend(["-e".into(), name.clone()]);
    }
    args.push(plan.image.clone());
    if sandbox == Sandbox::Microsandbox {
        args.push("--".into());
    }
    args.extend(plan.command.iter().cloned());
    args
}

// ---------------------------------------------------------------------------
// openshell
// ---------------------------------------------------------------------------

/// OpenShell can't upload and start a command in one step: create the
/// sandbox detached with the workspace uploaded, allow the daemon in its
/// policy, then exec where the workspace landed. It is kept afterwards,
/// since the changes are only in there.
fn run_openshell(
    active: &Active,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
) -> anyhow::Result<i32> {
    // Kept sandboxes outlive the PID, which gets reused.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let name = openshell_sandbox_name(now, std::process::id());
    let workspace = utf8(&active.workspace)?;
    // `--upload` splits at the first ':'.
    anyhow::ensure!(
        !workspace.contains(':'),
        "--sandbox openshell cannot upload {workspace}: it contains ':'"
    );
    let image = active.image.as_deref().context("no sandbox image")?;
    let endpoint = openshell_endpoint(&agent_server())?;
    let openshell = |args: Vec<String>, what: &str| -> anyhow::Result<()> {
        let mut cmd = Command::new("openshell");
        cmd.args(args);
        anyhow::ensure!(
            status_code(cmd, "openshell")? == 0,
            "openshell {what} failed"
        );
        Ok(())
    };

    // Fixed at creation: `policy update` only reaches the network rules.
    let policy_file = std::env::temp_dir().join(format!("{name}.policy.yaml"));
    {
        use std::io::Write as _;
        crate::llama_release::create_new_file(&policy_file)?
            .write_all(OPENSHELL_FILESYSTEM_POLICY.as_bytes())
            .with_context(|| format!("write {}", policy_file.display()))?;
    }
    let created = openshell(
        openshell_create_args(&name, image, workspace, utf8(&policy_file)?),
        "sandbox create",
    );
    let _ = std::fs::remove_file(&policy_file);
    created?;
    let workdir = (|| {
        openshell(openshell_policy_args(&name, &endpoint), "policy update")?;
        let root = output(
            "openshell",
            &[
                "sandbox", "exec", "-n", &name, "--no-tty", "--", "pwd", "-P",
            ],
        )?;
        let root = root
            .lines()
            .map(str::trim)
            .rfind(|line| line.starts_with('/'))
            .context("openshell sandbox exec printed no directory")?;
        let base = active
            .workspace
            .file_name()
            .and_then(|n| n.to_str())
            .context("workspace has no name")?;
        anyhow::Ok(format!("{}/{base}", root.trim_end_matches('/')))
    })()
    .inspect_err(|_| {
        let _ = Command::new("openshell")
            .args(["sandbox", "delete", &name])
            .status();
    })?;

    let command = unsetting(remove_env, guest_command(bin, args)?);
    let mut exec = Command::new("openshell");
    exec.args(openshell_exec_args(
        &name,
        &workdir,
        interactive(),
        env,
        &command,
    ));
    let code = status_code(exec, "openshell")?;
    eprintln!(
        "[llmman] The changes are in OpenShell sandbox {name}, at {workdir}.\n\
         [llmman] Copy them back:  openshell sandbox download {name} {workdir} {workspace}\n\
         [llmman] Remove it:       openshell sandbox delete {name}"
    );
    Ok(code)
}

/// The longest sandbox name OpenShell's Docker driver accepts.
const OPENSHELL_NAME_MAX: usize = 19;

/// `llm-<epoch>-<pid>` in hex: 4 + 8 + 1 + 6 characters at most.
fn openshell_sandbox_name(epoch_secs: u64, pid: u32) -> String {
    let name = format!("llm-{epoch_secs:x}-{pid:x}");
    debug_assert!(name.len() <= OPENSHELL_NAME_MAX, "{name}");
    name
}

/// `host:port` of the daemon as the sandbox reaches it.
fn openshell_endpoint(server: &str) -> anyhow::Result<String> {
    let url = reqwest::Url::parse(server).with_context(|| format!("parse {server}"))?;
    let host = url.host_str().context("llmman serve has no host")?;
    let port = url
        .port_or_known_default()
        .context("llmman serve has no port")?;
    Ok(format!("{host}:{port}"))
}

/// OpenShell's default filesystem policy plus a writable `/home/agent`: the
/// default hides the integration the template images keep in `~/.local/bin`.
const OPENSHELL_FILESYSTEM_POLICY: &str = "\
version: 1
filesystem_policy:
  include_workdir: true
  read_only:
    - /bin
    - /usr
    - /lib
    - /proc
    - /dev/urandom
    - /etc
    - /var/log
  read_write:
    - /tmp
    - /dev/null
    - /home/agent
landlock:
  compatibility: best_effort
";

fn openshell_create_args(name: &str, image: &str, workspace: &str, policy: &str) -> Vec<String> {
    [
        "sandbox", "create", "--name", name, "--from", image, "--policy", policy, "--upload",
        workspace, "--detach",
    ]
    .map(String::from)
    .to_vec()
}

/// Every binary (`/**`): rules match real paths, and an npm-installed
/// agent's is `node`.
fn openshell_policy_args(name: &str, endpoint: &str) -> Vec<String> {
    [
        "policy",
        "update",
        name,
        "--rule-name",
        "llmman",
        "--binary",
        "/**",
        "--add-endpoint",
        endpoint,
        "--wait",
    ]
    .map(String::from)
    .to_vec()
}

fn openshell_exec_args(
    name: &str,
    workdir: &str,
    tty: bool,
    env: &[(String, String)],
    command: &[String],
) -> Vec<String> {
    let tty = if tty { "--tty" } else { "--no-tty" };
    let mut args: Vec<String> = ["sandbox", "exec", "-n", name, tty, "--workdir", workdir]
        .map(String::from)
        .to_vec();
    let env: BTreeMap<&str, &str> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    for (name, value) in env {
        args.extend(["--env".into(), format!("{name}={value}")]);
    }
    args.push("--".into());
    args.extend(command.iter().cloned());
    args
}

// ---------------------------------------------------------------------------
// nvx
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct NvxStateDir {
    host: PathBuf,
    guest: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NvxMounts {
    guest_home: &'static str,
    mounts: Vec<Mount>,
    deny_git: Vec<PathBuf>,
    mounted_state: Vec<(usize, String)>,
}

fn nvx_config_from_env() -> anyhow::Result<NvxConfig> {
    let raw = std::env::var(NVX_LAYER_ENV).with_context(|| {
        format!(
            "--sandbox nvx uses an EROFS or GPT Linux layer rather than OCI images; set {NVX_LAYER_ENV}=<path>,<uuid>"
        )
    })?;
    let (layer_path, layer_uuid) = parse_nvx_layer(&raw)?;
    anyhow::ensure!(
        layer_path.is_file(),
        "{NVX_LAYER_ENV} layer {} does not exist or is not a file",
        layer_path.display()
    );
    let scratch = match std::env::var(NVX_SCRATCH_ENV) {
        Ok(val) if !val.trim().is_empty() => {
            let path = PathBuf::from(val.trim());
            anyhow::ensure!(
                path.is_file(),
                "{NVX_SCRATCH_ENV} scratch {} does not exist or is not a file",
                path.display()
            );
            Some(path)
        }
        _ => None,
    };
    let workload_user = match std::env::var(NVX_WORKLOAD_USER_ENV) {
        Ok(val) if !val.trim().is_empty() => parse_nvx_workload_user(&val)?,
        _ => NVX_WORKLOAD_USER.to_string(),
    };
    let memory_mib = match std::env::var(NVX_MEMORY_ENV) {
        Ok(val) if !val.trim().is_empty() => Some(parse_nvx_memory_mib(&val)?),
        _ => None,
    };
    let timeout = match std::env::var(NVX_TIMEOUT_ENV) {
        Ok(val) if !val.trim().is_empty() => parse_nvx_timeout(&val)?,
        _ => NVX_DEFAULT_TIMEOUT.to_string(),
    };
    let layer_format = match std::env::var(NVX_LAYER_FORMAT_ENV) {
        Ok(val) if !val.trim().is_empty() => parse_nvx_layer_format(&val)?,
        _ => NvxLayerFormat::Erofs,
    };
    Ok(NvxConfig {
        layer_path,
        layer_uuid,
        layer_format,
        scratch,
        workload_user,
        memory_mib,
        timeout,
        hypervisor: nvx_hypervisor(
            Path::new("/dev/kvm").exists(),
            Path::new("/dev/mshv").exists(),
        ),
    })
}

/// nvx's `auto` means KVM on Linux, so an MSHV-only host has to name it.
fn nvx_hypervisor(kvm: bool, mshv: bool) -> &'static str {
    if !kvm && mshv {
        "mshv"
    } else {
        "auto"
    }
}

fn parse_nvx_layer_format(raw: &str) -> anyhow::Result<NvxLayerFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "erofs" => Ok(NvxLayerFormat::Erofs),
        "gpt" => Ok(NvxLayerFormat::Gpt),
        other => anyhow::bail!("{NVX_LAYER_FORMAT_ENV} must be 'erofs' or 'gpt', not {other:?}"),
    }
}

fn parse_nvx_memory_mib(raw: &str) -> anyhow::Result<u32> {
    let mib: u32 = raw
        .trim()
        .parse()
        .with_context(|| format!("{NVX_MEMORY_ENV} {raw:?} must be a positive integer (MiB)"))?;
    anyhow::ensure!(mib >= 1, "{NVX_MEMORY_ENV} must be at least 1 MiB");
    Ok(mib)
}

fn parse_nvx_timeout(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    trimmed
        .parse()
        .ok()
        .filter(|s: &f64| s.is_finite() && *s > 0.0 && *s <= NVX_MAX_TIMEOUT_SECS)
        .with_context(|| {
            format!(
                "{NVX_TIMEOUT_ENV} {trimmed:?} must be finite seconds in (0, {NVX_MAX_TIMEOUT_SECS}]"
            )
        })?;
    Ok(trimmed.to_string())
}

fn parse_nvx_workload_user(raw: &str) -> anyhow::Result<String> {
    let raw = raw.trim();
    let (uid_s, gid_s) = raw
        .split_once(':')
        .with_context(|| format!("{NVX_WORKLOAD_USER_ENV} must be <uid>:<gid>"))?;
    let parse_id = |label: &str, part: &str| -> anyhow::Result<u32> {
        anyhow::ensure!(
            !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()),
            "{NVX_WORKLOAD_USER_ENV} {label} {part:?} must be decimal digits"
        );
        let id: u32 = part
            .parse()
            .with_context(|| format!("{NVX_WORKLOAD_USER_ENV} {label} {part:?} out of range"))?;
        anyhow::ensure!(
            id != 0 && id != u32::MAX,
            "{NVX_WORKLOAD_USER_ENV} {label} must be between 1 and {}",
            u32::MAX - 1
        );
        Ok(id)
    };
    let uid = parse_id("UID", uid_s)?;
    let gid = parse_id("GID", gid_s)?;
    Ok(format!("{uid}:{gid}"))
}

fn parse_nvx_layer(raw: &str) -> anyhow::Result<(PathBuf, String)> {
    let (path, uuid) = raw
        .trim()
        .rsplit_once(',')
        .with_context(|| format!("{NVX_LAYER_ENV} must be <path>,<uuid>"))?;
    let path = path.trim();
    let uuid = uuid.trim().to_ascii_lowercase();
    anyhow::ensure!(!path.is_empty(), "{NVX_LAYER_ENV} path must not be empty");
    // nvx splits `--layer` on every comma.
    anyhow::ensure!(
        !path.contains(','),
        "{NVX_LAYER_ENV} path {path:?} must not contain a comma"
    );
    anyhow::ensure!(
        is_hyphenated_uuid(&uuid),
        "{NVX_LAYER_ENV} UUID {uuid:?} must be hyphenated 8-4-4-4-12 hex"
    );
    Ok((PathBuf::from(path), uuid))
}

fn is_hyphenated_uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

/// Whether the Unix mode bits let `user` (`<uid>:<gid>`) write a directory
/// owned by `uid`:`gid`. ACLs are not considered.
#[cfg(unix)]
fn nvx_can_write(user: &str, uid: u32, gid: u32, mode: u32) -> bool {
    let Some((user_uid, user_gid)) = user.split_once(':') else {
        return false;
    };
    let needed = if user_uid.parse() == Ok(uid) {
        0o300
    } else if user_gid.parse() == Ok(gid) {
        0o030
    } else {
        0o003
    };
    mode & needed == needed
}

/// Warns, rather than leaving the integration to fail with `Permission
/// denied` inside the guest.
#[cfg(unix)]
fn nvx_warn_unwritable(user: &str, dir: &Path) {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::metadata(dir) else {
        return;
    };
    if !nvx_can_write(user, meta.uid(), meta.gid(), meta.mode()) {
        eprintln!(
            "[llmman] nvx workload user {user} may not be able to write {}; \
             see {NVX_WORKLOAD_USER_ENV}",
            dir.display()
        );
    }
}

/// SQLite in WAL mode hangs on `nvx`'s `virtio-fs` mounts, so opencode's
/// and Kilo's databases go to the guest's own `/tmp` (session history ends with
/// the VM). Preserves a variable already placed in the guest environment map
/// (neither is in `PASSTHROUGH_ENV`).
fn nvx_redirect_db(bin: &Path, env: &mut BTreeMap<String, String>) {
    let (var, db) = match bin.file_name().and_then(|name| name.to_str()) {
        Some("opencode") => ("OPENCODE_DB", "/tmp/opencode.db"),
        Some("kilo") => ("KILO_DB", "/tmp/kilo.db"),
        _ => return,
    };
    env.entry(var.to_string()).or_insert_with(|| db.to_string());
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn nvx_guest_home(workspace: &Path, state: &[NvxStateDir]) -> anyhow::Result<&'static str> {
    let candidates = [NVX_GUEST_HOME, NVX_GUEST_HOME_FALLBACK];
    if let Some(home) = candidates.into_iter().find(|home| {
        let p = Path::new(home);
        !paths_overlap(workspace, p) && state.iter().all(|s| !paths_overlap(&s.guest, p))
    }) {
        return Ok(home);
    }
    candidates
        .into_iter()
        .find(|home| !paths_overlap(workspace, Path::new(home)))
        .with_context(|| {
            format!(
                "--sandbox nvx workspace {} overlaps both {NVX_GUEST_HOME} and {NVX_GUEST_HOME_FALLBACK}",
                workspace.display()
            )
        })
}

fn nvx_state_env_var(integration: &str, dir_index: usize) -> Option<&'static str> {
    match (integration, dir_index) {
        ("claude", 0) => Some("CLAUDE_CONFIG_DIR"),
        ("codex", 0) => Some("CODEX_HOME"),
        ("pi" | "omp", 0) => Some("PI_CODING_AGENT_DIR"),
        ("cline", 0) => Some("CLINE_DIR"),
        ("copilot", 0) => Some("COPILOT_HOME"),
        ("copilot", 1) => Some("GH_CONFIG_DIR"),
        ("kimi", 0) => Some("KIMI_SHARE_DIR"),
        ("kimi", 1) => Some("KIMI_CODE_HOME"),
        ("vibe", 0) => Some("VIBE_HOME"),
        ("hermes", 0) => Some("HERMES_HOME"),
        ("openclaw", 0) => Some("OPENCLAW_STATE_DIR"),
        ("qwen", 0) => Some("QWEN_HOME"),
        ("grok", 0) => Some("GROK_HOME"),
        _ => None,
    }
}

fn nvx_apply_state_env(
    integration: &str,
    mounted_state: &[(usize, String)],
    env: &mut BTreeMap<String, String>,
) {
    for (idx, guest) in mounted_state {
        if let Some(var) = nvx_state_env_var(integration, *idx) {
            env.entry(var.to_string()).or_insert_with(|| guest.clone());
        }
    }
}

/// Makes `$HOME/<rel>` in the guest resolve to `target`, where the state dir
/// is mounted: integrations look under `HOME`, and nvx refuses nested mounts.
///
/// The guest can write `sandbox_home`, so never create anything through a
/// symlink already there: it could point anywhere on the host.
#[cfg(unix)]
fn nvx_link_state(sandbox_home: &Path, rel: &Path, target: &Path) -> anyhow::Result<()> {
    let link = sandbox_home.join(rel);
    // The agent would read the guest's own copy instead of llmman's.
    let refuse = |why: &str| {
        Err(anyhow::anyhow!(
            "--sandbox nvx cannot link {}: {why}; move it aside and retry",
            link.display()
        ))
    };
    let mut parent = sandbox_home.to_path_buf();
    for component in rel.parent().into_iter().flat_map(Path::components) {
        let std::path::Component::Normal(name) = component else {
            return refuse("not a plain path under the home directory");
        };
        parent.push(name);
        match std::fs::symlink_metadata(&parent) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return refuse("a parent is not a directory"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir(&parent)
                .with_context(|| format!("create {}", parent.display()))?,
            Err(e) => return Err(e).with_context(|| format!("inspect {}", parent.display())),
        }
    }
    match std::fs::symlink_metadata(&link) {
        Ok(meta) if meta.file_type().is_symlink() => {
            std::fs::remove_file(&link).with_context(|| format!("remove {}", link.display()))?
        }
        // Only an empty directory is ours to replace.
        Ok(meta) if meta.is_dir() => {
            if std::fs::remove_dir(&link).is_err() {
                return refuse("a non-empty directory is already there");
            }
        }
        Ok(_) => return refuse("a file is already there"),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e).with_context(|| format!("inspect {}", link.display())),
    }
    std::os::unix::fs::symlink(target, &link).with_context(|| format!("link {}", link.display()))
}

#[cfg(not(unix))]
fn nvx_link_state(_: &Path, _: &Path, _: &Path) -> anyhow::Result<()> {
    anyhow::bail!("--sandbox nvx is supported on Linux only")
}

fn nvx_mounts(
    integration: &str,
    workspace: &Path,
    sandbox_home: &Path,
    state: &[NvxStateDir],
    git_paths: &[PathBuf],
) -> anyhow::Result<NvxMounts> {
    anyhow::ensure!(
        !paths_overlap(workspace, sandbox_home),
        "--sandbox nvx cannot share overlapping workspace {} and sandbox home {}",
        workspace.display(),
        sandbox_home.display()
    );
    let guest_home = nvx_guest_home(workspace, state)?;
    let mut mounts = vec![
        Mount {
            host: utf8(sandbox_home)?.to_string(),
            guest: guest_home.to_string(),
            read_only: false,
        },
        Mount {
            host: utf8(workspace)?.to_string(),
            guest: utf8(workspace)?.to_string(),
            read_only: false,
        },
    ];
    let mut mounted_state = Vec::with_capacity(state.len());
    for (idx, entry) in state.iter().enumerate() {
        let host_str = utf8(&entry.host)?;
        let guest_str = utf8(&entry.guest)?;
        let overlaps = mounts.iter().any(|existing| {
            paths_overlap(&entry.host, Path::new(&existing.host))
                || paths_overlap(&entry.guest, Path::new(&existing.guest))
        });
        if overlaps {
            // Already visible at the same path through an earlier mount.
            // Same relative offset under both guest target and canonical host
            // source handles symlinked parents (macOS /var -> /private/var,
            // Silverblue /home -> /var/home) while rejecting cross-target links.
            let visible = mounts.iter().any(|m| {
                entry
                    .guest
                    .strip_prefix(&m.guest)
                    .ok()
                    .is_some_and(|rel| entry.host.strip_prefix(&m.host).ok() == Some(rel))
            });
            if visible {
                mounted_state.push((idx, guest_str.to_string()));
                continue;
            }
            anyhow::bail!(
                "--sandbox nvx cannot mount {integration} state directory {} ({}) without overlapping an existing mount",
                entry.guest.display(),
                entry.host.display()
            );
        }
        mounts.push(Mount {
            host: host_str.to_string(),
            guest: guest_str.to_string(),
            read_only: false,
        });
        mounted_state.push((idx, guest_str.to_string()));
    }
    // Git metadata the writable workspace mount would expose. Sorted, so a
    // path follows its parent: nvx refuses overlapping deny rules.
    let mut inside: Vec<&PathBuf> = git_paths
        .iter()
        .filter(|p| p.as_path() != workspace && p.starts_with(workspace))
        .collect();
    inside.sort_unstable();
    let mut deny_git: Vec<PathBuf> = Vec::new();
    for path in inside {
        if !deny_git.iter().any(|d| path.starts_with(d)) {
            deny_git.push(path.clone());
        }
    }
    Ok(NvxMounts {
        guest_home,
        mounts,
        deny_git,
        mounted_state,
    })
}

fn nvx_mount_spec(guest: &Path, host: &Path, read_only: bool) -> anyhow::Result<String> {
    let guest = utf8(guest)?;
    let host = utf8(host)?;
    anyhow::ensure!(
        !guest
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || ",=\"\\".contains(c)),
        "--sandbox nvx cannot mount at guest target {guest:?}"
    );
    anyhow::ensure!(
        !host.chars().any(char::is_control),
        "--sandbox nvx cannot mount host path {host:?}"
    );
    let mode = if read_only { "ro" } else { "rw" };
    Ok(format!("{guest},{host},{mode}"))
}

fn nvx_env_json(env: &BTreeMap<String, String>) -> anyhow::Result<String> {
    anyhow::ensure!(
        env.len() <= NVX_MAX_ENV_ENTRIES,
        "nvx takes at most {NVX_MAX_ENV_ENTRIES} environment variables"
    );
    let mut entries = Vec::with_capacity(env.len());
    for (k, v) in env {
        anyhow::ensure!(
            !k.is_empty() && !k.contains(['=', '\0']),
            "invalid nvx environment variable name {k:?}"
        );
        anyhow::ensure!(
            !v.contains('\0'),
            "invalid nvx environment variable value for {k:?}"
        );
        let entry = format!("{k}={v}");
        anyhow::ensure!(
            entry.len() <= NVX_MAX_ARGUMENT_BYTES,
            "nvx environment variable {k:?} exceeds {NVX_MAX_ARGUMENT_BYTES} bytes"
        );
        entries.push(entry);
    }
    let json = serde_json::to_string(&entries)?;
    anyhow::ensure!(
        json.len() <= NVX_ENV_FILE_MAX_BYTES,
        "nvx environment file exceeds {} bytes",
        NVX_ENV_FILE_MAX_BYTES
    );
    Ok(json)
}

fn nvx_args(
    config: &NvxConfig,
    mounts: &NvxMounts,
    env_file: &Path,
    workdir: &str,
    remove_env: &[&str],
    command: &[String],
) -> anyhow::Result<Vec<String>> {
    anyhow::ensure!(
        !command.is_empty(),
        "nvx sandbox requires an entrypoint command"
    );
    let mut args = vec![
        "sandbox".into(),
        "run".into(),
        "--hypervisor".into(),
        config.hypervisor.into(),
        "--timeout".into(),
        config.timeout.clone(),
        "--layer".into(),
        format!("distro,{},{}", utf8(&config.layer_path)?, config.layer_uuid),
        "--layer-format".into(),
        config.layer_format.as_str().into(),
    ];
    match &config.scratch {
        Some(scratch) => args.extend([
            "--upper".into(),
            "scratch".into(),
            "--scratch".into(),
            utf8(scratch)?.to_string(),
        ]),
        None => args.extend(["--upper".into(), "ram".into()]),
    }
    args.extend(["--workload-user".into(), config.workload_user.clone()]);
    if let Some(mib) = config.memory_mib {
        args.extend(["--memory-mib".into(), mib.to_string()]);
    }
    args.extend([
        "--mount-owner".into(),
        "vmm".into(),
        "--net".into(),
        NVX_NET.into(),
        "--network-profile".into(),
        "portable".into(),
        "--network-egress".into(),
        "allow".into(),
        "--network-ingress".into(),
        "deny".into(),
    ]);
    let workspace_guest = mounts.mounts.get(1).map(|m| m.guest.as_str());
    for m in &mounts.mounts {
        args.extend([
            "--mount".into(),
            nvx_mount_spec(Path::new(&m.guest), Path::new(&m.host), m.read_only)?,
        ]);
        // A deny rule applies to the `--mount` before it.
        if Some(m.guest.as_str()) == workspace_guest {
            for deny in &mounts.deny_git {
                args.extend(["--mount-deny".into(), utf8(deny)?.to_string()]);
            }
        }
    }
    args.extend([
        "--environment-file".into(),
        utf8(env_file)?.to_string(),
        "--inherit-default-environment".into(),
        "--cwd".into(),
        {
            anyhow::ensure!(
                workdir.starts_with('/')
                    && workdir.len() <= NVX_MAX_ARGUMENT_BYTES
                    && !workdir.contains('\0'),
                "nvx working directory must be an absolute path of at most {NVX_MAX_ARGUMENT_BYTES} bytes without NUL"
            );
            workdir.to_string()
        },
        "--entrypoint".into(),
        "/usr/bin/env".into(),
    ]);
    let mut workload = Vec::new();
    for var in remove_env {
        workload.extend(["-u", var]);
    }
    workload.push("--");
    workload.extend(command.iter().map(String::as_str));
    // The entrypoint counts towards nvx's limit.
    anyhow::ensure!(
        workload.len() < NVX_MAX_ARGUMENTS,
        "nvx takes at most {NVX_MAX_ARGUMENTS} workload arguments; pass fewer after `--`"
    );
    for arg in workload {
        anyhow::ensure!(
            !arg.is_empty() && arg.len() <= NVX_MAX_ARGUMENT_BYTES && !arg.contains('\0'),
            "nvx arguments must be 1 to {NVX_MAX_ARGUMENT_BYTES} bytes without NUL"
        );
        args.push(format!("--arg={arg}"));
    }
    Ok(args)
}

fn run_nvx(
    active: &Active,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
) -> anyhow::Result<i32> {
    let sandbox_home = crate::data_root()?
        .join("sandbox")
        // Apart from the image sandboxes' homes: this one holds symlinks.
        .join("nvx")
        .join(&active.integration);
    let workdir = std::env::current_dir()?;
    let _lock = nvx_lock_home(&sandbox_home)?;
    run_nvx_with(
        active,
        Path::new(Sandbox::Nvx.cli()),
        &sandbox_home,
        &workdir,
        bin,
        args,
        env,
        remove_env,
        |cmd| nvx_status_code(cmd, std::io::stdin().is_terminal()),
    )
}

/// Another guest writing the same home could swap a directory for a symlink
/// while `nvx_link_state` walks it. Held until the returned file drops.
fn nvx_lock_home(sandbox_home: &Path) -> anyhow::Result<std::fs::File> {
    // Beside the home, where no guest can reach it.
    let path = sandbox_home.with_extension("lock");
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    file.try_lock().map_err(|e| {
        anyhow::anyhow!(
            "cannot lock {} (is this integration already running under --sandbox nvx?): {e}",
            path.display()
        )
    })?;
    Ok(file)
}

#[allow(clippy::too_many_arguments)]
fn run_nvx_with(
    active: &Active,
    nvx_bin: &Path,
    sandbox_home: &Path,
    workdir: &Path,
    bin: &Path,
    args: &[String],
    env: &[(String, String)],
    remove_env: &[&str],
    runner: impl FnOnce(Command) -> anyhow::Result<i32>,
) -> anyhow::Result<i32> {
    let config = active.nvx.as_ref().context("no nvx config prepared")?;
    std::fs::create_dir_all(sandbox_home)
        .with_context(|| format!("create {}", sandbox_home.display()))?;
    let sandbox_home = sandbox_home
        .canonicalize()
        .with_context(|| format!("resolve {}", sandbox_home.display()))?;
    let workspace = active
        .workspace
        .canonicalize()
        .with_context(|| format!("resolve {}", active.workspace.display()))?;

    let git_paths = git_metadata_paths(&workspace)?
        .into_iter()
        .map(|(host, _)| host)
        .collect::<Vec<_>>();

    let mut state_dirs = Vec::with_capacity(active.state.len());
    for entry in &active.state {
        if let State::Dir(dir) = entry {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
            state_dirs.push(NvxStateDir {
                host: dir
                    .canonicalize()
                    .with_context(|| format!("resolve {}", dir.display()))?,
                guest: dir.clone(),
            });
        }
    }

    let mounts = nvx_mounts(
        &active.integration,
        &workspace,
        &sandbox_home,
        &state_dirs,
        &git_paths,
    )?;
    #[cfg(unix)]
    for mount in &mounts.mounts {
        nvx_warn_unwritable(&config.workload_user, Path::new(&mount.host));
    }
    let mut env_map = guest_env(Path::new(mounts.guest_home), env, |name| {
        std::env::var(name).ok()
    })?;
    let mut linked: Vec<&Path> = Vec::new();
    for (_, guest) in &mounts.mounted_state {
        let Ok(rel) = Path::new(guest).strip_prefix(&active.home) else {
            continue;
        };
        // A parent's link already reaches it.
        if !linked.iter().any(|parent| rel.starts_with(parent)) {
            nvx_link_state(&sandbox_home, rel, Path::new(guest))?;
            linked.push(rel);
        }
    }
    // Under HOME too: a custom location is not the agent's default.
    nvx_apply_state_env(&active.integration, &mounts.mounted_state, &mut env_map);
    nvx_redirect_db(bin, &mut env_map);
    let json = nvx_env_json(&env_map)?;
    let env_file = super::models::write_in_private_dir("nvx-env", "json", &json)?;
    let workdir = workdir
        .canonicalize()
        .with_context(|| format!("resolve {}", workdir.display()))?;
    let command = guest_command(bin, args)?;
    let argv = nvx_args(
        config,
        &mounts,
        &env_file,
        utf8(&workdir)?,
        remove_env,
        &command,
    )?;

    let mut cmd = Command::new(nvx_bin);
    cmd.args(argv);
    runner(cmd)
}

/// nvx streams stdin to the workload, which has no TTY. A terminal never
/// ends, so an agent reading to EOF would hang until the timeout.
fn nvx_stdin_is_null(stdin_is_terminal: bool) -> bool {
    stdin_is_terminal
}

fn nvx_status_code(cmd: Command, stdin_is_terminal: bool) -> anyhow::Result<i32> {
    let stdin = if nvx_stdin_is_null(stdin_is_terminal) {
        eprintln!("[llmman] --sandbox nvx has no TTY: only headless runs work");
        Stdio::null()
    } else {
        Stdio::inherit()
    };
    status_code_with_stdin(cmd, "nvx", stdin)
}

fn status_code(cmd: Command, what: &str) -> anyhow::Result<i32> {
    status_code_with_stdin(cmd, what, Stdio::inherit())
}

fn status_code_with_stdin(mut cmd: Command, what: &str, stdin: Stdio) -> anyhow::Result<i32> {
    cmd.stdin(stdin)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    let status =
        super::wait_for_agent(&mut cmd).with_context(|| format!("failed to run {what}"))?;
    Ok(status.code().unwrap_or(1))
}

#[cfg(test)]
mod tests {
    use super::super::test_temp_dir;
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_missing_sbx_is_explained_and_docker_offered_where_it_will_do() {
        let plain = sbx_missing("claude", false, false);
        assert!(plain.contains("Docker Sandboxes"), "{plain}");
        assert!(
            plain.contains("https://docs.docker.com/sandboxes-cli/install/"),
            "{plain}"
        );
        assert!(plain.contains("docs/sandbox.md"), "{plain}");
        assert!(!plain.contains("--sandbox docker"), "{plain}");
        let offers = |name, windows| sbx_missing(name, true, windows).contains("--sandbox docker");
        assert!(offers("claude", false));
        assert!(offers("Claude", false));
        assert!(!offers("claude", true));
        // Has no default image.
        assert!(!offers("qwen", false));
    }

    #[test]
    fn a_missing_program_comes_with_its_install_page() {
        for sandbox in <Sandbox as clap::ValueEnum>::value_variants() {
            let message = not_installed(*sandbox);
            assert!(message.contains(sandbox.name()), "{message}");
            assert_eq!(
                message.contains("https://"),
                *sandbox != Sandbox::Seatbelt,
                "{message}"
            );
        }
    }

    #[test]
    fn windows_is_pointed_to_sbx_when_it_runs_the_integration() {
        assert_eq!(
            on_windows(Sandbox::Docker, "claude"),
            "--sandbox docker is not supported on Windows; use --sandbox sbx"
        );
        assert_eq!(
            on_windows(Sandbox::Podman, "aider"),
            "--sandbox podman is not supported on Windows"
        );
    }

    #[test]
    fn every_sandbox_parses_under_its_documented_name() {
        for (value, sandbox) in [
            ("sbx", Sandbox::Sbx),
            ("seatbelt", Sandbox::Seatbelt),
            ("docker", Sandbox::Docker),
            ("podman", Sandbox::Podman),
            ("apple-container", Sandbox::AppleContainer),
            ("microsandbox", Sandbox::Microsandbox),
            ("openshell", Sandbox::Openshell),
            ("nvx", Sandbox::Nvx),
        ] {
            assert_eq!(Sandbox::from_str(value, false).unwrap(), sandbox);
            assert_eq!(sandbox.name(), value);
        }
    }

    #[test]
    fn sbx_gets_the_model_flags_and_the_forwarded_arguments() {
        assert_eq!(
            sbx_args(
                "claude",
                Some("qwen3.8"),
                Some("openrouter"),
                None,
                Some("thinking"),
                &strings(&["--continue"])
            ),
            strings(&[
                "run",
                "claude",
                "--model",
                "qwen3.8",
                "--provider",
                "openrouter",
                "--variant",
                "thinking",
                "--",
                "--continue"
            ])
        );
        assert_eq!(
            sbx_args(
                "opencode",
                Some("gemma4"),
                None,
                Some(("anthropic", "claude-sonnet-5")),
                None,
                &[]
            ),
            strings(&[
                "run",
                "opencode",
                "--model",
                "gemma4",
                "--overflow-provider",
                "anthropic",
                "--overflow-model",
                "claude-sonnet-5"
            ])
        );
        // No model: sbx's own default, not an empty flag.
        assert_eq!(
            sbx_args("codex", Some("  "), None, None, None, &[]),
            strings(&["run", "codex"])
        );
    }

    /// A table entry for a name `launch` does not dispatch is dead, and
    /// hides that the real name is missing.
    #[test]
    fn every_integration_named_here_is_a_real_one() {
        for (id, _) in SBX_AGENTS.iter().chain(DEFAULT_IMAGES) {
            assert!(
                super::super::integration(id).is_some(),
                "{id} is not an integration"
            );
        }
    }

    #[test]
    fn sbx_maps_integrations_to_its_agents_and_refuses_the_rest() {
        assert_eq!(sbx_agent("Claude").unwrap(), "claude");
        assert_eq!(sbx_agent("copilot").unwrap(), "copilot");
        let err = sbx_agent("aider").unwrap_err().to_string();
        assert!(err.contains("sbx has no aider agent"), "{err}");
        let err = sbx_agent("gemini").unwrap_err().to_string();
        assert!(err.contains("sbx has no gemini agent"), "{err}");
        let (_, supported) = err.split_once("--sandbox sbx runs ").unwrap();
        assert!(
            !supported.lines().next().unwrap().contains("gemini"),
            "{err}"
        );
        assert_eq!(
            err.contains("Try --sandbox docker, which has an image for gemini."),
            !cfg!(target_os = "windows"),
            "{err}"
        );
        let err = sbx_agent("hermes").unwrap_err().to_string();
        assert!(err.contains("sbx has no hermes agent"), "{err}");
        assert!(!err.contains("--sandbox docker"), "{err}");
    }

    #[test]
    fn images_default_to_the_sbx_images_and_can_be_overridden() {
        assert_eq!(
            image("claude", None).unwrap(),
            "docker.io/sbx/claude-image:latest"
        );
        assert_eq!(
            image("agy", None).unwrap(),
            "docker.io/sbx/antigravity-image:latest"
        );
        assert_eq!(image("aider", Some(" my/aider:1 ")).unwrap(), "my/aider:1");
        let err = image("qwen", Some("")).unwrap_err().to_string();
        assert!(err.contains(IMAGE_ENV), "{err}");
    }

    #[test]
    fn a_loopback_daemon_is_renamed_for_the_guest() {
        let alias = Some("host.docker.internal");
        for server in [
            "http://127.0.0.1:17434",
            "http://localhost:17434",
            "http://[::1]:17434",
        ] {
            assert_eq!(
                agent_server_for(server, alias).unwrap(),
                "http://host.docker.internal:17434"
            );
        }
        // No alias: the guest shares this machine's loopback.
        assert_eq!(
            agent_server_for("http://127.0.0.1:17434", None).unwrap(),
            "http://127.0.0.1:17434"
        );
        // A daemon elsewhere is reached as it is.
        assert_eq!(
            agent_server_for("https://inferencebox:443", alias).unwrap(),
            "https://inferencebox:443"
        );
        // Its certificate would not name the alias.
        assert!(agent_server_for("https://127.0.0.1:17434", alias).is_err());
    }

    #[test]
    fn linux_containers_share_the_host_network_and_other_hosts_use_an_alias() {
        assert_eq!(Sandbox::Docker.host_alias(true), None);
        assert_eq!(Sandbox::Podman.host_alias(true), None);
        assert_eq!(
            Sandbox::Docker.host_alias(false),
            Some("host.docker.internal")
        );
        assert_eq!(
            Sandbox::Podman.host_alias(false),
            Some("host.containers.internal")
        );
        for linux in [true, false] {
            assert_eq!(Sandbox::Seatbelt.host_alias(linux), None);
            assert_eq!(
                Sandbox::Microsandbox.host_alias(linux),
                Some("host.microsandbox.internal")
            );
            assert_eq!(
                Sandbox::AppleContainer.host_alias(linux),
                Some(APPLE_HOST_DOMAIN)
            );
            assert_eq!(Sandbox::Openshell.host_alias(linux), Some(OPENSHELL_HOST));
            assert_eq!(Sandbox::Nvx.host_alias(linux), Some(NVX_GATEWAY));
            assert!(!Sandbox::Nvx.uses_image());
            assert!(Sandbox::Nvx.runs_in_guest());
        }
    }

    #[test]
    fn the_workspace_is_the_git_work_tree_but_never_the_home_directory() {
        let root = test_temp_dir("sandbox-workspace");
        let home = root.join("home");
        let repo = home.join("src").join("repo");
        let sub = repo.join("crate");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();
        assert_eq!(workspace(&sub, &home).unwrap(), repo);

        let plain = home.join("scratch");
        std::fs::create_dir_all(&plain).unwrap();
        assert_eq!(workspace(&plain, &home).unwrap(), plain);

        // Not the home directory, nor anything above it.
        assert!(workspace(&home, &home).is_err());
        assert!(workspace(&root, &home).is_err());

        // A home directory under Git falls back to the current one.
        std::fs::create_dir_all(home.join(".git")).unwrap();
        assert_eq!(workspace(&plain, &home).unwrap(), plain);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn container_plan_mounts_linked_worktree_git_metadata_read_only() {
        let root = test_temp_dir("sandbox-linked-worktree");
        let repo = root.join("repo");
        let worktree = root.join("worktree");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(cwd)
                .args(args)
                .output()
                .expect("git should be installed for this test");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&repo, &["init", "-q"]);
        std::fs::write(repo.join("README.md"), "worktree").unwrap();
        git(&repo, &["add", "README.md"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=llmman test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
                "--quiet",
            ],
        );
        git(
            &repo,
            &["worktree", "add", "-b", "linked", "../worktree", "--quiet"],
        );

        let git_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-dir"],
        ));
        let common_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        ));

        // Windows drive letters are rejected by the existing `mount_path` contract
        // before a container plan can be built. Still check real Git worktree
        // pointers there; assert the resulting read-only mounts on Unix.
        let metadata_paths = git_metadata_paths(&worktree).unwrap();
        assert_eq!(metadata_paths[0].0, worktree.join(".git"));
        assert_eq!(metadata_paths[0].1, worktree.join(".git"));
        for metadata in [git_dir, common_dir] {
            let metadata = metadata.canonicalize().unwrap();
            assert!(
                metadata_paths.iter().any(|(host, _)| host == &metadata),
                "missing Git metadata path {}: {metadata_paths:?}",
                metadata.display()
            );
        }

        #[cfg(not(windows))]
        {
            let home = dirs::home_dir().unwrap();
            let workspace = workspace(&worktree, &home).unwrap();
            let active = Active {
                sandbox: Sandbox::Docker,
                integration: format!("worktree-test-{}", std::process::id()),
                workspace,
                home,
                image: Some("test/image".into()),
                nvx: None,
                state: vec![],
            };
            let plan = plan(&active, Path::new("codex"), &[], &[]).unwrap();
            for (metadata, guest) in metadata_paths {
                let metadata_host = metadata.canonicalize().unwrap();
                let metadata_guest = if metadata == worktree.join(".git") {
                    metadata.clone()
                } else {
                    guest
                };
                assert!(
                    plan.mounts.iter().any(|mount| {
                        mount.host == metadata_host.to_string_lossy()
                            && mount.guest == metadata_guest.to_string_lossy()
                            && mount.read_only
                    }),
                    "missing read-only git metadata mount for {}: {:?}",
                    metadata.display(),
                    plan.mounts
                        .iter()
                        .map(|m| (&m.host, &m.guest, m.read_only))
                        .collect::<Vec<_>>()
                );
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_preserves_symlinked_git_metadata_guest_paths() {
        use std::os::unix::fs::symlink;

        let root = test_temp_dir("sandbox-linked-worktree-symlink");
        let repo = root.join("repo");
        let worktree = root.join("worktree");
        let git_dir_alias = root.join("gitdir-alias");
        let common_dir_alias = root.join("common-alias");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(cwd)
                .args(args)
                .output()
                .expect("git should be installed for this test");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&repo, &["init", "-q"]);
        std::fs::write(repo.join("README.md"), "worktree").unwrap();
        git(&repo, &["add", "README.md"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=llmman test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
                "--quiet",
            ],
        );
        git(
            &repo,
            &["worktree", "add", "-b", "linked", "../worktree", "--quiet"],
        );

        let git_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-dir"],
        ))
        .canonicalize()
        .unwrap();
        let common_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        ))
        .canonicalize()
        .unwrap();
        symlink(&git_dir, &git_dir_alias).unwrap();
        symlink(&common_dir, &common_dir_alias).unwrap();
        std::fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", git_dir_alias.display()),
        )
        .unwrap();
        // Git follows both aliases on the host, so the container must mount
        // the canonical source at each pointer-resolved guest path. A
        // relative commondir cannot safely survive an aliased gitdir mount:
        // `..` inside the guest is relative to the alias location.
        assert_eq!(
            git(&worktree, &["rev-parse", "--show-toplevel"]),
            worktree.canonicalize().unwrap().display().to_string()
        );
        let home = dirs::home_dir().unwrap();
        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("worktree-symlink-test-{}", std::process::id()),
            workspace: worktree.clone(),
            home,
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };
        assert!(
            plan(&active, Path::new("codex"), &[], &[]).is_err(),
            "a relative commondir through a symlinked gitdir must fail closed"
        );
        std::fs::write(
            git_dir.join("commondir"),
            format!("{}\n", common_dir_alias.display()),
        )
        .unwrap();
        let plan = plan(&active, Path::new("codex"), &[], &[]).unwrap();
        for (host, guest) in [(&git_dir, &git_dir_alias), (&common_dir, &common_dir_alias)] {
            assert!(
                plan.mounts.iter().any(|mount| {
                    mount.host == host.to_string_lossy()
                        && mount.guest == guest.to_string_lossy()
                        && mount.read_only
                }),
                "missing host {} mounted at guest {}: {:?}",
                host.display(),
                guest.display(),
                plan.mounts
                    .iter()
                    .map(|m| (&m.host, &m.guest, m.read_only))
                    .collect::<Vec<_>>()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_allows_shared_symlinked_ancestor_for_relative_commondir() {
        use std::os::unix::fs::symlink;

        let root = test_temp_dir("sandbox-linked-worktree-shared-ancestor-symlink");
        let repo = root.join("repo");
        let worktree = root.join("worktree");
        let root_alias = root.with_file_name(format!(
            "{}-alias",
            root.file_name().unwrap().to_string_lossy()
        ));
        std::fs::create_dir_all(&repo).unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(cwd)
                .args(args)
                .output()
                .expect("git should be installed for this test");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&repo, &["init", "-q"]);
        std::fs::write(repo.join("README.md"), "worktree").unwrap();
        git(&repo, &["add", "README.md"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=llmman test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
                "--quiet",
            ],
        );
        git(
            &repo,
            &[
                "worktree",
                "add",
                "-b",
                "linked",
                worktree.to_str().unwrap(),
                "--quiet",
            ],
        );
        symlink(&root, &root_alias).unwrap();
        let git_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-dir"],
        ))
        .canonicalize()
        .unwrap();
        let git_guest = root_alias
            .join("repo")
            .join(".git/worktrees")
            .join(git_dir.file_name().unwrap());
        std::fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", git_guest.display()),
        )
        .unwrap();
        assert_eq!(
            git(&worktree, &["rev-parse", "--show-toplevel"]),
            worktree.canonicalize().unwrap().display().to_string()
        );

        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("worktree-shared-ancestor-test-{}", std::process::id()),
            workspace: worktree,
            home: dirs::home_dir().unwrap(),
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };
        let plan = plan(&active, Path::new("codex"), &[], &[])
            .expect("a shared symlinked ancestor must not invalidate relative commondir");
        let common = git_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .canonicalize()
            .unwrap();
        let common_guest = git_guest.join("../..");
        assert!(
            plan.mounts.iter().any(|mount| {
                mount.host == git_dir.to_string_lossy()
                    && mount.guest == git_guest.to_string_lossy()
                    && mount.read_only
            }),
            "missing read-only gitdir mount at alias: {:?}",
            plan.mounts
                .iter()
                .map(|m| (&m.host, &m.guest, m.read_only))
                .collect::<Vec<_>>()
        );
        assert!(
            plan.mounts.iter().any(|mount| {
                mount.host == common.to_string_lossy()
                    && mount.guest == common_guest.to_string_lossy()
                    && mount.read_only
            }),
            "missing read-only common metadata mount at alias-relative path: {:?}",
            plan.mounts
                .iter()
                .map(|m| (&m.host, &m.guest, m.read_only))
                .collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&root_alias);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_rejects_relative_commondir_through_symlinked_gitdir_ancestor() {
        use std::os::unix::fs::symlink;

        let root = test_temp_dir("sandbox-linked-worktree-ancestor-symlink");
        let repo = root.join("repo");
        let worktree = root.join("worktree");
        let gitdir_parent_alias = root.join("gitdir-parent-alias");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(cwd)
                .args(args)
                .output()
                .expect("git should be installed for this test");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&repo, &["init", "-q"]);
        std::fs::write(repo.join("README.md"), "worktree").unwrap();
        git(&repo, &["add", "README.md"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=llmman test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
                "--quiet",
            ],
        );
        git(
            &repo,
            &["worktree", "add", "-b", "linked", "../worktree", "--quiet"],
        );

        let git_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-dir"],
        ))
        .canonicalize()
        .unwrap();
        symlink(git_dir.parent().unwrap(), &gitdir_parent_alias).unwrap();
        let git_guest = gitdir_parent_alias.join(git_dir.file_name().unwrap());
        std::fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", git_guest.display()),
        )
        .unwrap();
        assert_eq!(
            git(&worktree, &["rev-parse", "--show-toplevel"]),
            worktree.canonicalize().unwrap().display().to_string()
        );

        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("worktree-ancestor-symlink-test-{}", std::process::id()),
            workspace: worktree,
            home: dirs::home_dir().unwrap(),
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };
        assert!(
            plan(&active, Path::new("codex"), &[], &[]).is_err(),
            "relative commondir through a symlinked gitdir ancestor must fail closed"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_rejects_a_git_pointer_to_host_ssh() {
        let root = test_temp_dir("sandbox-untrusted-git-pointer");
        let workspace = root.join("workspace");
        let home = root.join("home");
        let ssh = home.join(".ssh");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&ssh).unwrap();
        std::fs::write(ssh.join("id_ed25519"), "private key").unwrap();

        // A sandboxed integration can write this file into its RW workspace.
        // On the next launch the host must not turn its pointer into a mount.
        std::fs::write(
            workspace.join(".git"),
            format!("gitdir: {}\n", ssh.display()),
        )
        .unwrap();
        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("untrusted-git-pointer-test-{}", std::process::id()),
            workspace,
            home,
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };

        assert!(plan(&active, Path::new("codex"), &[], &[]).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_rejects_a_symlinked_git_directory_to_host_ssh() {
        use std::os::unix::fs::symlink;

        let root = test_temp_dir("sandbox-symlinked-git-directory");
        let workspace = root.join("workspace");
        let home = root.join("home");
        let ssh = home.join(".ssh");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&ssh).unwrap();
        std::fs::write(ssh.join("id_ed25519"), "private key").unwrap();
        symlink(&ssh, workspace.join(".git")).unwrap();

        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("symlinked-git-directory-test-{}", std::process::id()),
            workspace,
            home,
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };

        assert!(
            plan(&active, Path::new("codex"), &[], &[]).is_err(),
            "a symlinked .git directory must not expose host metadata to the sandbox"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_rejects_an_internal_gitdir_with_external_commondir() {
        let root = test_temp_dir("sandbox-untrusted-commondir");
        let workspace = root.join("workspace");
        let home = root.join("home");
        let ssh = home.join(".ssh");
        let git_dir = workspace.join(".git-metadata").join("repo");
        std::fs::create_dir_all(&git_dir).unwrap();
        std::fs::create_dir_all(&ssh).unwrap();
        std::fs::write(ssh.join("id_ed25519"), "private key").unwrap();
        std::fs::write(workspace.join(".git"), "gitdir: .git-metadata/repo\n").unwrap();
        std::fs::write(git_dir.join("commondir"), format!("{}\n", ssh.display())).unwrap();

        let active = Active {
            sandbox: Sandbox::Docker,
            integration: format!("untrusted-commondir-test-{}", std::process::id()),
            workspace,
            home,
            image: Some("test/image".into()),
            nvx: None,
            state: vec![],
        };

        assert!(plan(&active, Path::new("codex"), &[], &[]).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn container_plan_rejects_external_gitdir_outside_worktrees_without_commondir() {
        let root = test_temp_dir("sandbox-external-gitdir-outside-worktrees");
        let workspace = root.join("workspace");
        let git_dir = root.join("host/metadata/arbitrary/gitdir");
        let dot_git = workspace.join(".git");
        std::fs::create_dir_all(&git_dir).unwrap();
        std::fs::create_dir_all(root.join("host/metadata/objects")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(&dot_git, format!("gitdir: {}\n", git_dir.display())).unwrap();
        std::fs::write(git_dir.join("gitdir"), format!("{}\n", dot_git.display())).unwrap();

        assert!(
            git_metadata_paths(&workspace).is_err(),
            "external Git metadata without the common/worktrees/name layout must be rejected"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn container_plan_rejects_symlinked_final_component_of_relative_commondir() {
        use std::os::unix::fs::symlink;

        let root = test_temp_dir("sandbox-linked-worktree-final-commondir-symlink");
        let repo = root.join("repo");
        let worktree = root.join("worktree");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(cwd)
                .args(args)
                .output()
                .expect("git should be installed for this test");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&repo, &["init", "-q"]);
        std::fs::write(repo.join("README.md"), "worktree").unwrap();
        git(&repo, &["add", "README.md"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=llmman test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
                "--quiet",
            ],
        );
        git(
            &repo,
            &["worktree", "add", "-b", "linked", "../worktree", "--quiet"],
        );

        let git_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-dir"],
        ));
        let common_dir = PathBuf::from(git(
            &worktree,
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        ));
        let worktrees = git_dir.parent().unwrap();
        let common_alias = worktrees.join("common-alias");
        symlink(&common_dir, &common_alias).unwrap();
        std::fs::write(git_dir.join("commondir"), "../common-alias\n").unwrap();

        assert!(
            git_metadata_paths(&worktree).is_err(),
            "a relative commondir whose final component is a symlink must fail closed"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn seatbelt_confines_writes_to_the_listed_paths() {
        let profile = seatbelt_profile(
            &[PathBuf::from("/Users/me/src/app")],
            &[PathBuf::from("/Users/me/.claude.json")],
            Path::new("/Users/me/src/app"),
        )
        .unwrap();
        // Order matters: the later rule wins.
        let deny = profile.find("(deny file-write*)").unwrap();
        let allow = profile.find("(allow file-write*").unwrap();
        let protect = profile.rfind("(deny file-write* (regex").unwrap();
        assert!(profile.contains("(allow default)"));
        assert!(deny < allow && allow < protect, "{profile}");
        assert!(profile.contains("(subpath \"/Users/me/src/app\")"));
        assert!(profile.contains(r#"(regex #"^/Users/me/\.claude\.json")"#));
        assert!(profile[protect..].contains(r#"(regex #"^/Users/me/src/app/(.*/)?\.git(/|$)"))"#));
        assert!(profile.trim_end().ends_with(')'));
        // A quote would end the string early.
        assert!(seatbelt_profile(&[PathBuf::from("/tmp/a\"b")], &[], Path::new("/tmp")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn seatbelt_removes_inherited_environment_before_launch() {
        let root = test_temp_dir("sandbox-seatbelt-env");
        let active = Active {
            sandbox: Sandbox::Seatbelt,
            integration: "copilot".into(),
            workspace: root.clone(),
            home: root.join("home"),
            image: None,
            nvx: None,
            state: vec![],
        };
        let remove = [
            "COPILOT_PROVIDER_API_KEY_COMMAND",
            "COPILOT_PROVIDER_BEARER_TOKEN",
        ];
        let cmd = seatbelt_command(
            &active,
            Path::new("copilot"),
            &[],
            &[("COPILOT_PROVIDER_API_KEY".into(), "llmman".into())],
            &remove,
        )
        .unwrap();
        let env: Vec<_> = cmd.get_envs().collect();
        assert!(env.iter().any(|(key, value)| {
            *key == "COPILOT_PROVIDER_API_KEY" && value.is_some_and(|v| v == "llmman")
        }));
        for name in remove {
            assert!(
                env.iter()
                    .any(|(key, value)| *key == name && value.is_none()),
                "{name} was not removed: {env:?}"
            );
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn real_path_resolves_the_existing_part_of_a_missing_path() {
        let root = test_temp_dir("sandbox-realpath");
        let missing = root.join("not").join("yet");
        assert_eq!(
            real_path(&missing),
            root.canonicalize().unwrap().join("not").join("yet")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn sample_plan() -> Plan {
        Plan {
            image: "docker.io/sbx/codex-image:latest".into(),
            mounts: [
                ("/data/sandbox/codex", "/home/me", false),
                ("/home/me/src/app", "/home/me/src/app", false),
                ("/home/me/.codex", "/home/me/.codex", false),
                ("/home/me/src/app/.git", "/home/me/src/app/.git", true),
            ]
            .map(|(host, guest, read_only)| Mount {
                host: host.into(),
                guest: guest.into(),
                read_only,
            })
            .to_vec(),
            workdir: "/home/me/src/app".into(),
            env: BTreeMap::from([
                ("HOME".to_string(), "/home/me".to_string()),
                ("OPENAI_API_KEY".to_string(), "secret".to_string()),
            ]),
            command: strings(&["codex", "--profile", "llmman"]),
        }
    }

    #[test]
    fn docker_on_linux_runs_as_the_user_on_the_host_network() {
        let args = image_args(
            Sandbox::Docker,
            &sample_plan(),
            true,
            true,
            &Identity::User {
                uid: 1000,
                gid: 1000,
            },
        );
        assert_eq!(
            args,
            strings(&[
                "run",
                "--rm",
                "-i",
                "-t",
                "--network",
                "host",
                "--security-opt",
                "label=disable",
                "--user",
                "1000:1000",
                "-v",
                "/data/sandbox/codex:/home/me",
                "-v",
                "/home/me/src/app:/home/me/src/app",
                "-v",
                "/home/me/.codex:/home/me/.codex",
                "-v",
                "/home/me/src/app/.git:/home/me/src/app/.git:ro",
                "-w",
                "/home/me/src/app",
                "-e",
                "HOME",
                "-e",
                "OPENAI_API_KEY",
                "docker.io/sbx/codex-image:latest",
                "codex",
                "--profile",
                "llmman"
            ])
        );
        // The key's value is never on the command line.
        assert!(!args.iter().any(|a| a.contains("secret")));
    }

    #[test]
    fn podman_keeps_the_users_id_and_macos_engines_keep_their_network() {
        let linux = image_args(
            Sandbox::Podman,
            &sample_plan(),
            false,
            true,
            &Identity::KeepId,
        );
        assert!(linux.contains(&"--userns=keep-id".to_string()));
        assert!(!linux.contains(&"-t".to_string()));
        assert!(linux.windows(2).any(|w| w == ["--network", "host"]));

        let mac = image_args(
            Sandbox::Podman,
            &sample_plan(),
            true,
            false,
            &Identity::Image,
        );
        assert!(!mac.contains(&"--network".to_string()));
        assert!(!mac.contains(&"--security-opt".to_string()));
    }

    #[test]
    fn apple_container_and_microsandbox_take_the_same_mounts() {
        let apple = image_args(
            Sandbox::AppleContainer,
            &sample_plan(),
            true,
            false,
            &Identity::Image,
        );
        assert_eq!(&apple[..4], &strings(&["run", "--rm", "-i", "-t"])[..]);
        assert!(apple.ends_with(&strings(&[
            "docker.io/sbx/codex-image:latest",
            "codex",
            "--profile",
            "llmman"
        ])));

        let msb = image_args(
            Sandbox::Microsandbox,
            &sample_plan(),
            true,
            false,
            &Identity::Image,
        );
        assert_eq!(&msb[..3], &strings(&["run", "--net", "public,host"])[..]);
        assert!(!msb.contains(&"--rm".to_string()));
        assert!(msb.ends_with(&strings(&[
            "docker.io/sbx/codex-image:latest",
            "--",
            "codex",
            "--profile",
            "llmman"
        ])));
        assert!(msb
            .windows(2)
            .any(|w| w == ["-v", "/home/me/.codex:/home/me/.codex:host-perms=mirror"]));
        assert!(apple
            .windows(2)
            .any(|w| w == ["-v", "/home/me/.codex:/home/me/.codex"]));
    }

    #[test]
    fn the_guest_env_is_home_the_passthrough_and_the_launchers_last_word() {
        let host = |name: &str| match name {
            "TERM" => Some("xterm-256color".to_string()),
            "COPILOT_HOME" => Some("/home/me/copilot-state".to_string()),
            "CODEX_HOME" => Some("/home/me/codex-state".to_string()),
            "KIMI_CODE_HOME" => Some("/home/me/kimi-code-state".to_string()),
            "KIMI_SHARE_DIR" => Some("/home/me/kimi-state".to_string()),
            "PATH" => Some("/usr/bin".to_string()),
            _ => None,
        };
        let env = guest_env(
            Path::new("/home/me"),
            &[
                ("OLLAMA_HOST".into(), "http://127.0.0.1:17434".into()),
                (
                    "OLLAMA_HOST".into(),
                    "http://host.docker.internal:17434".into(),
                ),
            ],
            host,
        )
        .unwrap();
        assert_eq!(env["HOME"], "/home/me");
        assert_eq!(env["TERM"], "xterm-256color");
        assert_eq!(env["COPILOT_HOME"], "/home/me/copilot-state");
        assert_eq!(env["CODEX_HOME"], "/home/me/codex-state");
        assert_eq!(env["KIMI_CODE_HOME"], "/home/me/kimi-code-state");
        assert_eq!(env["KIMI_SHARE_DIR"], "/home/me/kimi-state");
        assert_eq!(env["OLLAMA_HOST"], "http://host.docker.internal:17434");
        // The host's PATH would name directories the image does not have.
        assert!(!env.contains_key("PATH"));
    }

    #[test]
    fn mount_paths_refuse_the_engines_separators() {
        assert!(mount_path(Path::new("/home/me/src/a:b")).is_err());
        assert!(mount_path(Path::new("/home/me/src/a,b")).is_err());
        assert_eq!(mount_path(Path::new("/home/me")).unwrap(), "/home/me");
    }

    #[test]
    fn openshell_filesystem_policy_makes_the_agents_home_writable() {
        assert!(OPENSHELL_FILESYSTEM_POLICY.contains("    - /home/agent\n"));
    }

    #[test]
    fn openshell_sandbox_names_fit_the_docker_drivers_limit() {
        let name = openshell_sandbox_name(1_793_872_735, 473_650);
        assert_eq!(name, "llm-6aec535f-73a32");
        let longest = openshell_sandbox_name(0xffff_ffff, 1 << 22);
        assert!(longest.len() <= OPENSHELL_NAME_MAX, "{longest}");
    }

    #[test]
    fn apple_dns_listing_is_matched_by_whole_domain() {
        let table = "DOMAIN\nhost.container.internal.\n";
        assert!(lists_domain(table, APPLE_HOST_DOMAIN));
        assert!(lists_domain("host.container.internal\n", APPLE_HOST_DOMAIN));
        assert!(!lists_domain(
            "myhost.container.internal.example\n",
            APPLE_HOST_DOMAIN
        ));
    }

    #[test]
    fn openshell_opens_the_daemons_port_to_every_program_and_execs_in_the_workspace() {
        assert_eq!(
            openshell_create_args("llmman-claude-1", "img", "/src/app", "/tmp/p.yaml"),
            strings(&[
                "sandbox",
                "create",
                "--name",
                "llmman-claude-1",
                "--from",
                "img",
                "--policy",
                "/tmp/p.yaml",
                "--upload",
                "/src/app",
                "--detach"
            ])
        );
        assert_eq!(
            openshell_policy_args(
                "llmman-claude-1",
                &openshell_endpoint("http://host.openshell.internal:17434").unwrap()
            ),
            strings(&[
                "policy",
                "update",
                "llmman-claude-1",
                "--rule-name",
                "llmman",
                "--binary",
                "/**",
                "--add-endpoint",
                "host.openshell.internal:17434",
                "--wait"
            ])
        );
        assert_eq!(
            openshell_exec_args(
                "llmman-claude-1",
                "/sandbox/app",
                true,
                &[
                    ("B".into(), "2".into()),
                    ("A".into(), "1".into()),
                    ("B".into(), "3".into())
                ],
                &strings(&["claude", "--model", "m"])
            ),
            strings(&[
                "sandbox",
                "exec",
                "-n",
                "llmman-claude-1",
                "--tty",
                "--workdir",
                "/sandbox/app",
                "--env",
                "A=1",
                "--env",
                "B=3",
                "--",
                "claude",
                "--model",
                "m"
            ])
        );
    }

    #[test]
    fn openshell_allows_the_daemon_where_the_sandbox_reaches_it() {
        assert_eq!(
            openshell_endpoint("http://host.openshell.internal:17434").unwrap(),
            "host.openshell.internal:17434"
        );
        // A daemon elsewhere keeps its own name, so policy must name it.
        assert_eq!(
            openshell_endpoint("https://inferencebox").unwrap(),
            "inferencebox:443"
        );
        // `host_str` keeps an IPv6 address bracketed.
        assert_eq!(
            openshell_endpoint("http://[2001:db8::1]:17434").unwrap(),
            "[2001:db8::1]:17434"
        );
    }

    #[test]
    fn openshell_needs_a_grpc_gateway_on_this_machine_for_a_loopback_daemon() {
        let local = r#"{"status":"connected","server":"https://127.0.0.1:17670"}"#;
        let remote = r#"{"status":"connected","server":"https://gw.example:17670"}"#;
        assert!(check_openshell_status(local, true).is_ok());
        assert!(check_openshell_status(remote, true).is_err());
        // A daemon the remote gateway can reach itself is fine.
        assert!(check_openshell_status(remote, false).is_ok());
        let http_only = r#"{"status":"connected_http","server":"https://127.0.0.1:17670"}"#;
        assert!(check_openshell_status(http_only, true).is_err());
        assert!(check_openshell_status("not json", true).is_err());
    }

    #[test]
    fn state_or_workspace_containing_home_is_refused() {
        let home = Path::new("/home/me");
        assert!(contains_home(Path::new("/"), home));
        assert!(contains_home(home, home));
        assert!(!contains_home(Path::new("/home/me/.claude"), home));
    }

    #[test]
    fn read_only_mounts_use_each_engines_syntax() {
        let git = "/home/me/src/app/.git";
        let apple = image_args(
            Sandbox::AppleContainer,
            &sample_plan(),
            false,
            false,
            &Identity::Image,
        );
        let readonly = format!("type=bind,source={git},target={git},readonly");
        assert!(apple
            .windows(2)
            .any(|w| w == ["--mount", readonly.as_str()]));
        let msb = image_args(
            Sandbox::Microsandbox,
            &sample_plan(),
            false,
            false,
            &Identity::Image,
        );
        let ro = format!("{git}:{git}:ro");
        assert!(msb.windows(2).any(|w| w == ["-v", ro.as_str()]));
    }

    #[test]
    fn an_image_keeps_its_own_path() {
        let env = [
            ("PATH".to_string(), ":/host/bin".to_string()),
            ("OPENAI_API_KEY".to_string(), "k".to_string()),
        ];
        assert_eq!(without_path(&env), env[1..].to_vec());
    }

    #[test]
    fn a_guest_command_runs_under_env_only_to_unset_something() {
        let command = strings(&["pool", "exec", "-p", "hi"]);
        assert_eq!(unsetting(&[], command.clone()), command);
        assert_eq!(
            unsetting(&["POOLSIDE_API_URL", "POOLSIDE_TOKEN"], command),
            strings(&[
                "env",
                "-u",
                "POOLSIDE_API_URL",
                "-u",
                "POOLSIDE_TOKEN",
                "pool",
                "exec",
                "-p",
                "hi"
            ])
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvx_can_write_follows_owner_group_and_other_bits() {
        assert!(nvx_can_write("1000:1000", 1000, 1000, 0o755));
        assert!(!nvx_can_write("65534:65534", 1000, 1000, 0o755));
        assert!(nvx_can_write("65534:1000", 1000, 1000, 0o775));
        assert!(nvx_can_write("65534:65534", 1000, 1000, 0o757));
        // The owner's bits apply even when others have more.
        assert!(!nvx_can_write("1000:1000", 1000, 1000, 0o577));
    }

    #[test]
    fn nvx_redirects_only_opencode_and_kilo_dbs_and_keeps_an_override() {
        let mut env = BTreeMap::new();
        nvx_redirect_db(Path::new("/usr/bin/claude"), &mut env);
        nvx_redirect_db(Path::new("/usr/bin/opencode.sh"), &mut env);
        assert!(env.is_empty());
        nvx_redirect_db(Path::new("/usr/bin/opencode"), &mut env);
        assert_eq!(env["OPENCODE_DB"], "/tmp/opencode.db");
        env.insert("OPENCODE_DB".to_string(), "/x.db".to_string());
        nvx_redirect_db(Path::new("opencode"), &mut env);
        assert_eq!(env["OPENCODE_DB"], "/x.db");
        assert!(!env.contains_key("KILO_DB"));
        nvx_redirect_db(Path::new("/usr/bin/kilo"), &mut env);
        assert_eq!(env["KILO_DB"], "/tmp/kilo.db");
    }

    #[test]
    fn nvx_parses_layers_and_rejects_bad_paths_and_uuids() {
        assert_eq!(
            parse_nvx_layer("build/ubuntu.erofs,f44a5d68-23d4-61bd-a100-d5349270aa59").unwrap(),
            (
                PathBuf::from("build/ubuntu.erofs"),
                "f44a5d68-23d4-61bd-a100-d5349270aa59".to_string()
            )
        );
        assert_eq!(
            parse_nvx_layer(" /tmp/a b/ubuntu.erofs , F44A5D68-23D4-61BD-A100-D5349270AA59 ")
                .unwrap(),
            (
                PathBuf::from("/tmp/a b/ubuntu.erofs"),
                "f44a5d68-23d4-61bd-a100-d5349270aa59".to_string()
            )
        );
        for bad in [
            "",
            "no-comma",
            ",f44a5d68-23d4-61bd-a100-d5349270aa59",
            "/tmp/a,b/ubuntu.erofs,f44a5d68-23d4-61bd-a100-d5349270aa59",
            "ubuntu.erofs,not-a-uuid",
            "ubuntu.erofs,f44a5d6823d461bda100d5349270aa59",
            "ubuntu.erofs,zzzzzzzz-23d4-61bd-a100-d5349270aa59",
        ] {
            assert!(parse_nvx_layer(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn nvx_mounts_avoid_overlaps_and_deny_git() {
        let sandbox_home = PathBuf::from("/data/llmman/sandbox/claude");
        let workspace = PathBuf::from("/home/me/src/repo");
        let state = [
            NvxStateDir {
                host: PathBuf::from("/mnt/claude-real"),
                guest: PathBuf::from("/home/me/.claude"),
            },
            // Overlaps workspace -> must be skipped
            NvxStateDir {
                host: PathBuf::from("/home/me/src/repo/subdir"),
                guest: PathBuf::from("/home/me/src/repo/subdir"),
            },
        ];

        let plan = nvx_mounts(
            "claude",
            &workspace,
            &sandbox_home,
            &state,
            &["/home/me/src/repo/.git".into()],
        )
        .unwrap();
        assert_eq!(plan.guest_home, NVX_GUEST_HOME);
        assert_eq!(
            plan.mounted_state,
            vec![
                (0, "/home/me/.claude".to_string()),
                // Visible through the workspace mount.
                (1, "/home/me/src/repo/subdir".to_string()),
            ]
        );
        assert_eq!(
            plan.mounts,
            vec![
                Mount {
                    host: "/data/llmman/sandbox/claude".into(),
                    guest: NVX_GUEST_HOME.into(),
                    read_only: false,
                },
                Mount {
                    host: "/home/me/src/repo".into(),
                    guest: "/home/me/src/repo".into(),
                    read_only: false,
                },
                Mount {
                    host: "/mnt/claude-real".into(),
                    guest: "/home/me/.claude".into(),
                    read_only: false,
                },
            ]
        );
        assert_eq!(plan.deny_git, vec![PathBuf::from("/home/me/src/repo/.git")]);

        // An overlapping symlink whose guest target is NOT visible fails closed.
        let symlink_overlap = [NvxStateDir {
            host: PathBuf::from("/home/me/src/repo/.claude"),
            guest: PathBuf::from("/home/me/claude-link"),
        }];
        assert!(nvx_mounts("claude", &workspace, &sandbox_home, &symlink_overlap, &[]).is_err());
    }

    #[test]
    fn nvx_mount_spec_supports_commas_in_host_path_but_not_guest_target() {
        assert_eq!(
            nvx_mount_spec(Path::new("/workspace"), Path::new("/tmp/a,b/ws"), false).unwrap(),
            "/workspace,/tmp/a,b/ws,rw"
        );
        assert!(nvx_mount_spec(Path::new("/bad,guest"), Path::new("/tmp/ws"), true).is_err());
    }

    #[test]
    fn nvx_args_build_expected_flags_for_ram_and_scratch_uppers() {
        let mounts = NvxMounts {
            guest_home: NVX_GUEST_HOME,
            mounts: vec![
                Mount {
                    host: "/data/sandbox/claude".into(),
                    guest: NVX_GUEST_HOME.into(),
                    read_only: false,
                },
                Mount {
                    host: "/home/me/app".into(),
                    guest: "/home/me/app".into(),
                    read_only: false,
                },
            ],
            deny_git: vec!["/home/me/app/.git".into()],
            mounted_state: vec![],
        };
        let ram_args = nvx_args(
            &NvxConfig {
                layer_path: PathBuf::from("/opt/ubuntu.erofs"),
                layer_uuid: "f44a5d68-23d4-61bd-a100-d5349270aa59".into(),
                layer_format: NvxLayerFormat::Erofs,
                scratch: None,
                workload_user: NVX_WORKLOAD_USER.into(),
                memory_mib: None,
                timeout: NVX_DEFAULT_TIMEOUT.into(),
                hypervisor: "auto",
            },
            &mounts,
            Path::new("/tmp/env.json"),
            "/home/me/app",
            &["TOKEN"],
            &strings(&["claude", "-p", "--help"]),
        )
        .unwrap();

        assert_eq!(
            ram_args,
            strings(&[
                "sandbox",
                "run",
                "--hypervisor",
                "auto",
                "--timeout",
                "86400",
                "--layer",
                "distro,/opt/ubuntu.erofs,f44a5d68-23d4-61bd-a100-d5349270aa59",
                "--layer-format",
                "erofs",
                "--upper",
                "ram",
                "--workload-user",
                "65534:65534",
                "--mount-owner",
                "vmm",
                "--net",
                "192.0.2.2/24",
                "--network-profile",
                "portable",
                "--network-egress",
                "allow",
                "--network-ingress",
                "deny",
                "--mount",
                "/home/llmman,/data/sandbox/claude,rw",
                "--mount",
                "/home/me/app,/home/me/app,rw",
                "--mount-deny",
                "/home/me/app/.git",
                "--environment-file",
                "/tmp/env.json",
                "--inherit-default-environment",
                "--cwd",
                "/home/me/app",
                "--entrypoint",
                "/usr/bin/env",
                "--arg=-u",
                "--arg=TOKEN",
                "--arg=--",
                "--arg=claude",
                "--arg=-p",
                "--arg=--help",
            ])
        );
        assert!(!ram_args.contains(&"--host-loopback".to_string()));

        let scratch_args = nvx_args(
            &NvxConfig {
                layer_path: PathBuf::from("/opt/ubuntu.erofs"),
                layer_uuid: "f44a5d68-23d4-61bd-a100-d5349270aa59".into(),
                layer_format: NvxLayerFormat::Gpt,
                scratch: Some(PathBuf::from("/opt/scratch.ext4")),
                workload_user: "1000:1000".into(),
                memory_mib: Some(1024),
                timeout: "180".into(),
                hypervisor: "auto",
            },
            &mounts,
            Path::new("/tmp/env.json"),
            "/home/me/app",
            &[],
            &strings(&["claude"]),
        )
        .unwrap();
        assert!(scratch_args
            .windows(4)
            .any(|w| { w == ["--upper", "scratch", "--scratch", "/opt/scratch.ext4"] }));
        assert!(scratch_args
            .windows(2)
            .any(|w| w == ["--workload-user", "1000:1000"]));
        assert!(scratch_args
            .windows(2)
            .any(|w| w == ["--memory-mib", "1024"]));
        assert!(scratch_args.windows(2).any(|w| w == ["--timeout", "180"]));
        assert!(scratch_args
            .windows(2)
            .any(|w| w == ["--layer-format", "gpt"]));
    }

    #[test]
    fn nvx_parses_layer_format_and_rejects_unknown() {
        assert_eq!(
            parse_nvx_layer_format("erofs").unwrap(),
            NvxLayerFormat::Erofs
        );
        assert_eq!(
            parse_nvx_layer_format(" GPT ").unwrap(),
            NvxLayerFormat::Gpt
        );
        for bad in ["", "ext4", "qcow2"] {
            assert!(parse_nvx_layer_format(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn nvx_guest_home_avoids_workspace_overlap_and_dsh_refuses_skipped_state() {
        let sandbox_home = PathBuf::from("/data/llmman/sandbox/dsh");
        let workspace = PathBuf::from("/home/llmman/project");
        let dsh_state = [NvxStateDir {
            host: PathBuf::from("/home/llmman/.config/llmman/launch/dsh"),
            guest: PathBuf::from("/home/llmman/.config/llmman/launch/dsh"),
        }];
        let plan = nvx_mounts("dsh", &workspace, &sandbox_home, &dsh_state, &[]).unwrap();
        assert_eq!(plan.guest_home, NVX_GUEST_HOME_FALLBACK);
        assert_eq!(plan.mounts[0].guest, NVX_GUEST_HOME_FALLBACK);

        let overlapping_dsh = [NvxStateDir {
            host: PathBuf::from("/data/llmman/sandbox/dsh/nested"),
            guest: PathBuf::from("/data/llmman/sandbox/dsh/nested"),
        }];
        assert!(nvx_mounts("dsh", &workspace, &sandbox_home, &overlapping_dsh, &[]).is_err());
    }

    #[test]
    fn nvx_apply_state_env_sets_missing_vars_and_preserves_overrides() {
        let mut env = BTreeMap::new();
        nvx_apply_state_env("openclaw", &[(0, "/home/me/.openclaw".into())], &mut env);
        assert_eq!(env["OPENCLAW_STATE_DIR"], "/home/me/.openclaw");

        let mut hermes = BTreeMap::new();
        nvx_apply_state_env("hermes", &[(0, "/home/me/.hermes".into())], &mut hermes);
        assert_eq!(hermes["HERMES_HOME"], "/home/me/.hermes");

        let mut pi = BTreeMap::new();
        pi.insert("PI_CODING_AGENT_DIR".into(), "/custom/pi".into());
        nvx_apply_state_env("pi", &[(0, "/home/me/.pi/agent".into())], &mut pi);
        assert_eq!(pi["PI_CODING_AGENT_DIR"], "/custom/pi");

        let mut kimi = BTreeMap::new();
        nvx_apply_state_env(
            "kimi",
            &[
                (0, "/home/me/.kimi".into()),
                (1, "/home/me/.kimi-code".into()),
            ],
            &mut kimi,
        );
        assert_eq!(kimi["KIMI_SHARE_DIR"], "/home/me/.kimi");
        assert_eq!(kimi["KIMI_CODE_HOME"], "/home/me/.kimi-code");
    }

    #[test]
    fn nvx_parses_memory_mib_and_timeout_and_rejects_invalid() {
        assert_eq!(parse_nvx_memory_mib("1024").unwrap(), 1024);
        assert_eq!(parse_nvx_memory_mib(" 512 ").unwrap(), 512);
        for bad in ["", "0", "-1", "1024m", "999999999999"] {
            assert!(parse_nvx_memory_mib(bad).is_err(), "{bad:?}");
        }

        assert_eq!(parse_nvx_timeout("300").unwrap(), "300");
        assert_eq!(parse_nvx_timeout(" 0.5 ").unwrap(), "0.5");
        for bad in ["", "0", "-5", "nan", "inf", "1e400", "99999999", "abc"] {
            assert!(parse_nvx_timeout(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn nvx_parses_workload_user_and_rejects_root_or_invalid() {
        assert_eq!(parse_nvx_workload_user("1000:1000").unwrap(), "1000:1000");
        assert_eq!(
            parse_nvx_workload_user(" 65534:65534 ").unwrap(),
            "65534:65534"
        );
        for bad in [
            "",
            "1000",
            "0:1000",
            "1000:0",
            "4294967295:1000",
            "1000:4294967295",
            "4294967296:1000",
            "+1000:1000",
            "root:root",
            "1000:1000:1000",
        ] {
            assert!(
                parse_nvx_workload_user(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_nvx_passes_private_env_file_rejects_symlink_git_and_returns_exit_code() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let sbx_home = tmp.path().join("sbx-home");
        let state_real = tmp.path().join("state-real");
        let state_dir = tmp.path().join("state-link");
        let trace_args = tmp.path().join("args.txt");
        let trace_env = tmp.path().join("env.json");
        let trace_mode = tmp.path().join("mode.txt");
        let trace_err = tmp.path().join("err.txt");
        let fake_nvx = tmp.path().join("fake-nvx");
        std::fs::create_dir_all(ws.join(".git")).unwrap();
        std::fs::create_dir_all(&state_real).unwrap();
        symlink(&state_real, &state_dir).unwrap();

        let script = format!(
            "#!/bin/sh\nexec 2>\"{err}\"\nset -eu\nprintf '%s\\n' \"$@\" > \"{args}\"\nenv_file=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--environment-file\" ]; then shift; env_file=\"$1\"; fi\n  shift || true\ndone\nls -la \"$env_file\" >&2\ncp \"$env_file\" \"{env}\"\nprintf '%s' \"$env_file\" > \"{mode}\"\nexit 42\n",
            err = trace_err.display(),
            args = trace_args.display(),
            env = trace_env.display(),
            mode = trace_mode.display(),
        );
        std::fs::write(&fake_nvx, script).unwrap();
        std::fs::set_permissions(&fake_nvx, std::fs::Permissions::from_mode(0o755)).unwrap();

        let active = Active {
            sandbox: Sandbox::Nvx,
            integration: "claude".into(),
            workspace: ws.clone(),
            home: tmp.path().join("host-home"),
            image: None,
            nvx: Some(NvxConfig {
                layer_path: tmp.path().join("ubuntu.erofs"),
                layer_uuid: "f44a5d68-23d4-61bd-a100-d5349270aa59".into(),
                layer_format: NvxLayerFormat::Erofs,
                scratch: None,
                workload_user: "1000:1000".into(),
                memory_mib: Some(1024),
                timeout: "180".into(),
                hypervisor: "auto",
            }),
            state: vec![
                State::Dir(state_dir),
                State::Dir(tmp.path().join("host-home/.factory")),
                // Nested: reached through the link above.
                State::Dir(tmp.path().join("host-home/.factory/sessions")),
            ],
        };

        let run_direct = |mut cmd: Command| Ok(cmd.status()?.code().unwrap_or(1));
        let code = run_nvx_with(
            &active,
            &fake_nvx,
            &sbx_home,
            &ws,
            Path::new("/usr/local/bin/claude"),
            &strings(&["-p", "hi"]),
            &[("OPENAI_API_KEY".into(), "sk-run-nvx-secret".into())],
            &["CLEAR_ME"],
            run_direct,
        )
        .unwrap();
        assert_eq!(
            code,
            42,
            "fake-nvx stderr: {}",
            std::fs::read_to_string(&trace_err).unwrap_or_default()
        );

        let args_text = std::fs::read_to_string(&trace_args).unwrap();
        assert!(args_text.contains("--entrypoint\n/usr/bin/env\n"));
        assert!(args_text.contains("--arg=-u\n--arg=CLEAR_ME\n--arg=--\n--arg=claude\n"));
        assert!(args_text.contains("--workload-user\n1000:1000\n"));
        assert!(args_text.contains("--memory-mib\n1024\n"));
        assert!(args_text.contains("--timeout\n180\n"));
        assert!(args_text.contains("--mount-deny\n"));
        assert!(args_text.contains("--layer-format\nerofs\n"));
        let state_mount = format!(
            "{},{},rw\n",
            tmp.path().join("state-link").display(),
            tmp.path()
                .join("state-real")
                .canonicalize()
                .unwrap()
                .display()
        );
        assert!(
            args_text.contains(&state_mount),
            "missing {state_mount:?} in {args_text}"
        );
        assert!(!args_text.contains("sk-run-nvx-secret"));

        let env_json = std::fs::read_to_string(&trace_env).unwrap();
        assert!(env_json.contains("OPENAI_API_KEY=sk-run-nvx-secret"));
        assert!(env_json.contains("HOME=/home/llmman"));
        assert_eq!(
            std::fs::read_link(sbx_home.join(".factory")).unwrap(),
            tmp.path().join("host-home/.factory")
        );
        // A value in the developer's own environment wins.
        let config_dir = std::env::var("CLAUDE_CONFIG_DIR")
            .unwrap_or_else(|_| tmp.path().join("state-link").display().to_string());
        assert!(env_json.contains(&format!("CLAUDE_CONFIG_DIR={config_dir}")));
        let env_file_path = std::fs::read_to_string(&trace_mode).unwrap();
        let mode = std::fs::metadata(env_file_path.trim())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        // Replace .git with a symlink and confirm fail-closed refusal
        let target = tmp.path().join("outside");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::remove_dir_all(ws.join(".git")).unwrap();
        symlink(&target, ws.join(".git")).unwrap();
        let err = run_nvx_with(
            &active,
            &fake_nvx,
            &sbx_home,
            &ws,
            Path::new("/usr/local/bin/claude"),
            &[],
            &[],
            &[],
            run_direct,
        )
        .unwrap_err();
        assert!(err.to_string().contains("must not be a symlink"), "{err}");
    }

    #[test]
    fn nvx_runs_one_launch_per_home() {
        let tmp = test_temp_dir("nvx-lock");
        let home = tmp.join("nvx/claude");
        let held = nvx_lock_home(&home).unwrap();
        assert!(nvx_lock_home(&home).is_err());
        // Not `drop`: a child another test is spawning may still share the
        // descriptor, which would keep the lock.
        held.unlock().unwrap();
        assert!(nvx_lock_home(&home).is_ok());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn nvx_names_mshv_only_when_kvm_is_missing() {
        assert_eq!(nvx_hypervisor(true, true), "auto");
        assert_eq!(nvx_hypervisor(true, false), "auto");
        assert_eq!(nvx_hypervisor(false, true), "mshv");
    }

    #[test]
    fn nvx_nulls_stdin_only_for_a_terminal() {
        assert!(nvx_stdin_is_null(true));
        assert!(!nvx_stdin_is_null(false));
    }

    #[test]
    fn nvx_denies_git_metadata_inside_the_workspace_once() {
        let mounts = nvx_mounts(
            "claude",
            Path::new("/w"),
            Path::new("/s"),
            &[],
            &[
                "/w/.git".into(),
                "/w/meta/worktrees/a".into(),
                "/w/meta".into(),
                "/elsewhere/git".into(),
            ],
        )
        .unwrap();
        assert_eq!(
            mounts.deny_git,
            vec![PathBuf::from("/w/.git"), PathBuf::from("/w/meta")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvx_links_state_under_home_without_following_guest_links() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("sandbox-home");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let target = Path::new("/host/.config/goose");

        nvx_link_state(&home, Path::new(".config/goose"), target).unwrap();
        nvx_link_state(&home, Path::new(".config/goose"), target).unwrap();
        assert_eq!(
            std::fs::read_link(home.join(".config/goose")).unwrap(),
            target
        );

        // A directory in the way fails rather than leaving config unread.
        std::fs::create_dir_all(home.join(".hermes/data")).unwrap();
        assert!(nvx_link_state(&home, Path::new(".hermes"), target).is_err());

        // A parent the guest swapped for a symlink is not written through.
        std::os::unix::fs::symlink(&outside, home.join(".local")).unwrap();
        assert!(nvx_link_state(&home, Path::new(".local/share/goose"), target).is_err());
        assert!(std::fs::read_dir(&outside).unwrap().next().is_none());
    }

    #[test]
    fn nvx_allows_nested_and_duplicate_state_through_symlinked_parents() {
        let sandbox_home = PathBuf::from("/private/var/sandbox/nvx/droid");
        let workspace = PathBuf::from("/private/var/ws");
        let state = [
            NvxStateDir {
                guest: PathBuf::from("/var/folders/me/.factory"),
                host: PathBuf::from("/private/var/folders/me/.factory"),
            },
            // Nested under symlinked parent -> visible at same relative offset.
            NvxStateDir {
                guest: PathBuf::from("/var/folders/me/.factory/sessions"),
                host: PathBuf::from("/private/var/folders/me/.factory/sessions"),
            },
            // Duplicate symlinked dir -> visible at offset "".
            NvxStateDir {
                guest: PathBuf::from("/var/folders/me/.factory"),
                host: PathBuf::from("/private/var/folders/me/.factory"),
            },
        ];
        let plan = nvx_mounts("droid", &workspace, &sandbox_home, &state, &[]).unwrap();
        assert_eq!(plan.mounts.len(), 3);
        assert_eq!(
            plan.mounted_state,
            vec![
                (0, "/var/folders/me/.factory".to_string()),
                (1, "/var/folders/me/.factory/sessions".to_string()),
                (2, "/var/folders/me/.factory".to_string()),
            ]
        );

        // Symlink inside .factory pointing somewhere else must still fail closed.
        let escaped = [
            state[0].clone(),
            NvxStateDir {
                guest: PathBuf::from("/var/folders/me/.factory/sub"),
                host: PathBuf::from("/other/target"),
            },
        ];
        assert!(nvx_mounts("droid", &workspace, &sandbox_home, &escaped, &[]).is_err());
    }

    #[test]
    fn nvx_env_json_serializes_entries_and_rejects_bad_keys() {
        let env = BTreeMap::from([
            ("HOME".to_string(), NVX_GUEST_HOME.to_string()),
            ("OPENAI_API_KEY".to_string(), "sk-secret".to_string()),
        ]);
        let json = nvx_env_json(&env).unwrap();
        let parsed: Vec<String> = serde_json::from_str(&json).unwrap();
        assert_eq!(
            parsed,
            vec!["HOME=/home/llmman", "OPENAI_API_KEY=sk-secret"]
        );

        let bad = BTreeMap::from([("BAD=KEY".to_string(), "v".to_string())]);
        assert!(nvx_env_json(&bad).is_err());

        let long = BTreeMap::from([("K".to_string(), "v".repeat(NVX_MAX_ARGUMENT_BYTES))]);
        assert!(nvx_env_json(&long).is_err());
        let many = (0..=NVX_MAX_ENV_ENTRIES)
            .map(|i| (format!("K{i}"), String::new()))
            .collect();
        assert!(nvx_env_json(&many).is_err());
    }

    #[test]
    fn guest_commands_run_the_programs_name_from_the_images_path() {
        assert_eq!(
            guest_command(Path::new("/usr/local/bin/claude"), &strings(&["-p", "hi"])).unwrap(),
            strings(&["claude", "-p", "hi"])
        );
        assert_eq!(
            guest_command(Path::new("aider"), &[]).unwrap(),
            strings(&["aider"])
        );
    }
}
