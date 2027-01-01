use clap::Args;

#[derive(Args, Debug)]
pub struct StopArgs {
    /// Model(s) to unload
    #[arg(value_name = "MODEL", required = true, num_args = 1..)]
    pub models: Vec<String>,
}

/// `llmman stop MODEL...` — unload running models immediately, mirroring
/// `ollama stop` (`cmd/cmd.go`'s `StopHandler`/`loadOrUnloadModel`), which
/// posts `{"model": ..., "keep_alive": 0}` (empty prompt) to
/// `/api/generate` — the exact sentinel `cmd::serve::ollama::handle_ollama_generate`
/// already reads as an immediate-unload request. See `daemon::unload`.
pub fn run(args: &StopArgs) -> anyhow::Result<()> {
    if !crate::daemon::server_answers()? {
        anyhow::bail!("llmman serve is not running (nothing is loaded) — nothing to stop");
    }

    // One model fails as the command's own error.
    if let [model] = args.models.as_slice() {
        return stop(model);
    }
    let mut any_err = false;
    for model in &args.models {
        if let Err(e) = stop(model) {
            eprintln!("Error stopping {model}: {e:#}");
            any_err = true;
        }
    }
    if any_err {
        anyhow::bail!("one or more models could not be stopped");
    }
    Ok(())
}

/// Unloads `model` and says so. `Stopped` also covers a model that was not
/// loaded: `daemon::unload` does not tell the two apart.
fn stop(model: &str) -> anyhow::Result<()> {
    // The reference goes to the daemon as the caller typed it: resolving
    // it is `unload_model`'s job, and doing it here as well only invites the
    // two spellings to disagree. The daemon's 404 is what distinguishes a
    // model llmman does not have from one it simply has not loaded, so
    // there is no `ps` snapshot to consult first — which also closes the
    // window where a model could be loaded or reaped between that call and
    // this one.
    if !crate::daemon::unload(model)? {
        anyhow::bail!("couldn't find model \"{model}\" to stop");
    }
    println!("Stopped {model}");
    Ok(())
}
