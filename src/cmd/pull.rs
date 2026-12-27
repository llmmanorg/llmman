use clap::Args;

#[derive(Args, Debug)]
pub struct PullArgs {
    /// Registry reference to pull (e.g. registry.example.com/mymodel:latest);
    /// for Hugging Face, owner/repo[:quant][@commit-or-branch] pins a revision;
    /// or a model on another machine that runs llmman, over ssh
    /// (user@host:gemma4 or ssh://user@host:2222/gemma4); or a BitTorrent
    /// source (a magnet link, an https .torrent URL or the absolute path of a
    /// .torrent file): peers and trackers see your IP address
    #[arg(value_name = "REFERENCE")]
    pub reference: String,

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
    if let Some(remote) = super::sshxfer::remote_of(&args.reference)? {
        return super::sshxfer::pull(&remote, args.as_name.as_deref(), &args.ssh, &args.xfer);
    }
    args.ssh
        .refuse_for_registry(&args.xfer, args.as_name.as_ref(), false)?;
    crate::shortnames::validate_reference(&args.reference)?;
    crate::daemon::ensure_data_server()?;
    args.hf_token.pull(&args.reference)?;
    println!(
        "Pulled {}",
        crate::sources::torrent::reference::redact(&args.reference)
    );
    Ok(())
}
