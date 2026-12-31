//! `llmman man` - man pages for llmman and its commands, for packagers.

use std::path::PathBuf;

use anyhow::Context;
use clap::{Arg, Args, Command};

#[derive(Args, Debug)]
pub struct ManArgs {
    /// Directory to write the pages to, created if missing
    #[arg(long, value_name = "DIR")]
    pub out_dir: PathBuf,
}

pub fn run(args: &ManArgs, cli: Command) -> anyhow::Result<()> {
    let dir = &args.out_dir;
    let mut cli = cli.disable_help_subcommand(true);
    cli.build();
    std::fs::create_dir_all(dir)
        .and_then(|()| clap_mangen::generate_to(keep_separator(cli), dir))
        .with_context(|| format!("write man pages to {}", dir.display()))
}

/// Give each command with arguments after `--` its `--help` usage line, because
/// clap_mangen leaves the `--` out of the synopsis.
fn keep_separator(mut cmd: Command) -> Command {
    if cmd.get_positionals().any(Arg::is_last_set) {
        let usage = cmd.render_usage().to_string();
        cmd = cmd.override_usage(usage.trim_start_matches("Usage: ").to_owned());
    }
    cmd.mut_subcommands(keep_separator)
}
