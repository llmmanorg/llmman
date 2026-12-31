//! `llmman completion` - a script that completes llmman's commands and flags
//! in a shell.

use std::io::Write;

use clap::{Args, Command};
use clap_complete::{generate, Shell};

#[derive(Args, Debug)]
pub struct CompletionArgs {
    /// The shell to print the script for
    pub shell: Shell,
}

pub fn run(args: &CompletionArgs, cli: &Command) -> anyhow::Result<()> {
    // `generate` also offers hidden commands, so leave them out.
    let mut visible = Command::new("llmman")
        .version(env!("LLMMAN_VERSION"))
        .propagate_version(true)
        .subcommands(cli.get_subcommands().filter(|c| !c.is_hide_set()).cloned());
    // `generate` panics when it cannot write, for example to a closed pipe.
    let mut script = Vec::new();
    generate(args.shell, &mut visible, "llmman", &mut script);
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(&script)?;
    stdout.flush()?;
    Ok(())
}
