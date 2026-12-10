use clap::Args;

#[derive(Args, Debug)]
pub struct PullArgs {
    /// Registry reference to pull (e.g. registry.example.com/mymodel:latest);
    /// for Hugging Face, owner/repo[:quant][@commit-or-branch] pins a revision
    #[arg(value_name = "REFERENCE")]
    pub reference: String,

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
    crate::shortnames::validate_reference(&args.reference)?;
    crate::daemon::ensure_data_server()?;
    args.hf_token.pull(&args.reference)?;
    println!("Pulled {}", args.reference);
    Ok(())
}
