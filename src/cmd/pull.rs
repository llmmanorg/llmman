use std::io::IsTerminal;

use clap::Args;

use crate::daemon::{PullEnd, ShowResponse};
use crate::modelpack::{CAPABILITY_COMPLETION, CAPABILITY_TOOLS};
use crate::sources::torrent::reference::redact;

#[derive(Args, Debug)]
pub struct PullArgs {
    /// Registry reference to pull (e.g. registry.example.com/mymodel:latest);
    /// for Hugging Face, owner/repo[:quant][@commit-or-branch] pins a revision;
    /// or a model on another machine that runs llmman, over ssh
    /// (user@host:gemma4 or ssh://user@host:2222/gemma4); or a BitTorrent
    /// source (a magnet link, an https .torrent URL or the absolute path of a
    /// .torrent file): peers and trackers see your IP address
    #[arg(value_name = "REFERENCE", required = true, num_args = 1..)]
    pub references: Vec<String>,

    /// From an ssh remote: store the model under this name locally
    #[arg(long = "as", value_name = "NAME", help_heading = "SSH remotes")]
    pub as_name: Option<String>,

    #[command(flatten)]
    pub ssh: super::sshxfer::SshArgs,

    #[command(flatten)]
    pub xfer: super::sshxfer::XferArgs,

    #[command(flatten)]
    pub hf_token: super::hf_token::HfTokenArgs,
}

/// `llmman pull` is a thin client of the local daemon's Ollama-protocol
/// /api/pull (starting one, left running afterwards, if none is running
/// yet — see daemon::ensure_server) — the same wire protocol `sbx` and any
/// other Ollama-API client use, so bare-name resolution (shortnames::
/// resolve) and the model store are always the daemon's.
///
/// No store override of its own: set `LLMMAN_MODELS` before starting
/// `llmman serve` to change the daemon's store for every client.
pub fn run(args: &PullArgs) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.as_name.is_none() || args.references.len() == 1,
        "--as names one model: pull the references one at a time"
    );
    // One model keeps today's output, error text and exit code — a pull over
    // ssh has its own exit codes, read off the error itself — so it takes the
    // same path it always did.
    let [reference] = args.references.as_slice() else {
        return pull_each(args);
    };
    pull_one(args, reference)
}

/// `pull a b c`: check every name first, so a typo in the last one shows before
/// the first model is transferred, then pull the rest one after the other. One
/// failure does not stop the others, as `rm` does; the exit code says one failed.
fn pull_each(args: &PullArgs) -> anyhow::Result<()> {
    let mut checked = Vec::with_capacity(args.references.len());
    let mut any_err = false;
    for reference in &args.references {
        match check_reference(args, reference) {
            Ok(remote) => checked.push((reference, remote)),
            Err(e) => {
                eprintln!("Error pulling {reference}: {e}");
                any_err = true;
            }
        }
    }
    for (reference, remote) in checked {
        if let Err(e) = pull_checked(args, reference, remote) {
            eprintln!("Error pulling {reference}: {e}");
            any_err = true;
        }
    }
    anyhow::ensure!(!any_err, "one or more pulls failed");
    Ok(())
}

/// Everything a pull settles before it moves any bytes: where the reference
/// points, and whether it is a usable one.
fn check_reference(
    args: &PullArgs,
    reference: &str,
) -> anyhow::Result<Option<crate::hub::ssh::remote::Remote>> {
    let remote = super::sshxfer::remote_of(reference)?;
    if remote.is_none() {
        args.ssh
            .refuse_for_registry(&args.xfer, args.as_name.as_ref(), false)?;
        crate::shortnames::validate_reference(reference)?;
    }
    Ok(remote)
}

fn pull_one(args: &PullArgs, reference: &str) -> anyhow::Result<()> {
    let remote = check_reference(args, reference)?;
    pull_checked(args, reference, remote)
}

fn pull_checked(
    args: &PullArgs,
    reference: &str,
    remote: Option<crate::hub::ssh::remote::Remote>,
) -> anyhow::Result<()> {
    if let Some(remote) = remote {
        return super::sshxfer::pull(&remote, args.as_name.as_deref(), &args.ssh, &args.xfer);
    }
    crate::daemon::ensure_data_server()?;
    let end = args.hf_token.pull(reference)?;
    let shown = redact(reference);
    match end {
        None | Some(PullEnd::Unknown) => println!("Pulled {shown}"),
        Some(PullEnd::Updated) => println!("Updated {shown}"),
        Some(PullEnd::UpToDate) => println!("{shown} is already up to date"),
        Some(PullEnd::Kept) => println!("Kept the stored {shown}"),
    }
    if std::io::stdout().is_terminal() && std::io::stderr().is_terminal() {
        // The pull itself was fine, so a failed lookup only skips the hint.
        if let Ok(Some(details)) = crate::daemon::show(reference) {
            if let Some(hint) = next_steps(reference, &details) {
                eprintln!("{hint}");
            }
        }
    }
    Ok(())
}

/// The commands that use the model `name` just pulled. `None` when there are
/// none to show, when [`redact`] changes the name, or when it is not safe to paste.
fn next_steps(name: &str, details: &ShowResponse) -> Option<String> {
    if redact(name) != name {
        return None;
    }
    // A path or an object key can hold characters that a shell acts on, and
    // each shell quotes them in its own way. Double quotes around spaces work
    // in all of them.
    let plain = |c: char| c.is_alphanumeric() || "-_./:@+ ".contains(c);
    if !name.chars().all(plain) {
        return None;
    }
    let name = if name.contains(' ') {
        format!("\"{name}\"")
    } else {
        name.to_owned()
    };
    let can = |capability| details.capabilities.iter().any(|c| c == capability);
    if can(CAPABILITY_COMPLETION) {
        let mut hint = format!("Chat with it:        llmman run {name}");
        if can(CAPABILITY_TOOLS) {
            hint += &format!("\nUse it in an agent:  llmman launch opencode --model {name}");
        }
        return Some(hint);
    }
    (details.image() || details.decision()).then(|| format!("Try it:  llmman run {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(name: &str, capabilities: &[&str]) -> Option<String> {
        let details = serde_json::json!({ "capabilities": capabilities });
        next_steps(name, &serde_json::from_value(details).unwrap())
    }

    #[test]
    fn next_steps_fit_what_the_model_can_do() {
        assert_eq!(
            hint("qwen3.8", &["completion", "tools"]).unwrap(),
            "Chat with it:        llmman run qwen3.8\n\
             Use it in an agent:  llmman launch opencode --model qwen3.8"
        );
        assert_eq!(
            hint("gemma4", &["completion"]).unwrap(),
            "Chat with it:        llmman run gemma4"
        );
        for generates_or_decides in ["image", "decision"] {
            assert_eq!(
                hint("m", &[generates_or_decides]).unwrap(),
                "Try it:  llmman run m"
            );
        }
        assert_eq!(hint("m", &["embedding"]), None);
        assert_eq!(hint("m", &[]), None);
    }

    #[test]
    fn next_steps_are_safe_to_paste() {
        assert_eq!(
            hint("/models/My Model/x.gguf", &["completion"]).unwrap(),
            "Chat with it:        llmman run \"/models/My Model/x.gguf\""
        );
        assert_eq!(
            hint("hf.co/org/model:Q4_K_M@main", &["image"]).unwrap(),
            "Try it:  llmman run hf.co/org/model:Q4_K_M@main"
        );
        for name in [
            "s3://b/a';x;'b",
            "s3://b/a&x",
            "/m/$(x)",
            "/m/%x%",
            "/m/a\"b",
        ] {
            assert_eq!(hint(name, &["completion"]), None, "{name}");
        }
    }

    #[test]
    fn next_steps_skip_a_redacted_name() {
        let capabilities = &["completion", "tools"];
        let magnet = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567";
        assert_eq!(hint(magnet, capabilities), None);
        assert_eq!(hint("https://h/a.torrent?key=s", capabilities), None);
        assert!(hint("https://h/a.torrent", capabilities).is_some());
    }
}
