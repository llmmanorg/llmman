//! `llmman push|pull|list user@host:...` over ssh, and the hidden
//! `store-serve --stdio` the remote end runs. The work is in
//! [`crate::hub::ssh`]; see docs/ssh.md.

use anyhow::{bail, Result};
use clap::Args;

use crate::fmt::human_size;
use crate::hub::ssh::client::{self, Report, TransferOpts};
use crate::hub::ssh::engine::{short_digest, ProgressMode};
use crate::hub::ssh::launch::{self, SshFlags, SshOpts};
use crate::hub::ssh::Remote;

/// Flags that tune how ssh is run. They apply to ssh remotes only.
#[derive(Args, Debug, Default, Clone)]
pub struct SshArgs {
    /// The ssh program to run instead of `ssh`, without a shell (env
    /// LLMMAN_SSH). Only for ssh remotes (user@host:model, ssh://host/model)
    #[arg(long = "ssh", value_name = "PROGRAM", help_heading = "SSH remotes")]
    pub program: Option<String>,

    /// A command line to run instead of `ssh`, through the shell, with the
    /// host and the remote command appended (env LLMMAN_SSH_COMMAND, config
    /// ssh.command). Beats --ssh
    #[arg(
        long = "ssh-command",
        value_name = "COMMAND",
        help_heading = "SSH remotes"
    )]
    pub command: Option<String>,

    /// How to pass options to the ssh program: auto (from its name), ssh,
    /// plink, putty, tortoiseplink or simple (env LLMMAN_SSH_VARIANT, config
    /// ssh.variant)
    #[arg(
        long = "ssh-variant",
        value_name = "VARIANT",
        help_heading = "SSH remotes"
    )]
    pub variant: Option<String>,

    /// An extra argument for ssh, passed as given and before the defaults;
    /// repeat for several, e.g. --ssh-arg=-J --ssh-arg=bastion (env
    /// LLMMAN_SSH_ARGS, split on whitespace; config ssh.args)
    #[arg(
        long = "ssh-arg",
        value_name = "ARG",
        help_heading = "SSH remotes",
        allow_hyphen_values = true
    )]
    pub args: Vec<String>,

    /// Let ssh compress the link. Off by default: model weights do not
    /// compress (env LLMMAN_SSH_COMPRESSION=1, config ssh.compression)
    #[arg(long = "ssh-compression", help_heading = "SSH remotes")]
    pub compression: bool,

    /// Path of llmman on the remote machine when it is not on the
    /// non-interactive PATH or in a usual install directory (env
    /// LLMMAN_REMOTE_LLMMAN, config ssh.remote_llmman)
    #[arg(
        long = "remote-llmman",
        value_name = "PATH",
        help_heading = "SSH remotes"
    )]
    pub remote_llmman: Option<String>,

    /// Use IPv4 only for the ssh connection
    #[arg(short = '4', long = "ipv4", help_heading = "SSH remotes")]
    pub ipv4: bool,

    /// Use IPv6 only for the ssh connection
    #[arg(short = '6', long = "ipv6", help_heading = "SSH remotes")]
    pub ipv6: bool,
}

/// What a push or a pull over ssh shows and whether it changes anything.
#[derive(Args, Debug, Default, Clone)]
pub struct XferArgs {
    /// To or from an ssh remote: work out what would be moved and move
    /// nothing
    #[arg(short = 'n', long = "dry-run", help_heading = "SSH remotes")]
    pub dry_run: bool,

    /// To or from an ssh remote: print only errors and warnings
    #[arg(short = 'q', long, help_heading = "SSH remotes")]
    pub quiet: bool,

    /// To or from an ssh remote: show progress even when stderr is not a
    /// terminal
    #[arg(long, conflicts_with_all = ["quiet", "no_progress"], help_heading = "SSH remotes")]
    pub progress: bool,

    /// To or from an ssh remote: show no progress, even on a terminal
    #[arg(long, conflicts_with = "quiet", help_heading = "SSH remotes")]
    pub no_progress: bool,
}

impl XferArgs {
    fn is_set(&self) -> bool {
        self.dry_run || self.quiet || self.progress || self.no_progress
    }

    fn mode(&self) -> ProgressMode {
        if self.quiet || self.no_progress {
            ProgressMode::Never
        } else if self.progress {
            ProgressMode::Always
        } else {
            ProgressMode::Auto
        }
    }

    fn opts(&self, as_name: Option<&str>, force: bool) -> TransferOpts {
        TransferOpts {
            as_name: as_name.map(str::to_string),
            force,
            dry_run: self.dry_run,
            progress: self.mode(),
        }
    }
}

impl SshArgs {
    /// The options the flags, the environment and llmman.conf give together.
    pub fn opts(&self) -> Result<SshOpts> {
        launch::ensure_allowed()?;
        SshOpts::from_environment(SshFlags {
            command: self.command.clone(),
            program: self.program.clone(),
            variant: self.variant.clone(),
            args: self.args.clone(),
            compression: self.compression,
            remote_llmman: self.remote_llmman.clone(),
            ipv4: self.ipv4,
            ipv6: self.ipv6,
        })
    }

    fn is_set(&self) -> bool {
        self.program.is_some()
            || self.command.is_some()
            || self.variant.is_some()
            || !self.args.is_empty()
            || self.compression
            || self.remote_llmman.is_some()
            || self.ipv4
            || self.ipv6
    }

    /// The flags that only mean something for an ssh remote, refused when the
    /// reference is a registry one rather than silently ignored.
    pub fn refuse_for_registry(
        &self,
        xfer: &XferArgs,
        as_name: Option<&String>,
        force: bool,
    ) -> Result<()> {
        if self.is_set() || xfer.is_set() || as_name.is_some() || force {
            bail!(
                "the ssh options (--ssh*, --remote-llmman, -4, -6), --dry-run, --quiet, --progress, --no-progress, --as and --force \
                 apply to ssh remotes (user@host:model or ssh://host/model); this reference is a registry reference"
            );
        }
        Ok(())
    }
}

/// `Some` when `reference` is spelled as an ssh remote. An error when it looks
/// like one but is unsafe (a host starting with `-`, whitespace, ...).
pub fn remote_of(reference: &str) -> Result<Option<Remote>> {
    crate::hub::ssh::remote::parse(reference)
}

/// The exit status for a failed ssh transfer; 1 for everything else.
pub fn exit_code(e: &anyhow::Error) -> i32 {
    client::exit_code(e)
}

fn show_notices(r: &Report) {
    for n in &r.result.notices {
        eprintln!("[llmman] {n}");
    }
}

fn sent(r: &Report, on_wire: u64) -> String {
    let mut s = format!("{} of blob data", human_size(r.payload_bytes));
    if r.chunks > 0 {
        s.push_str(&format!(" in {} chunks", r.chunks));
    }
    s.push_str(&format!(", {} through ssh", human_size(on_wire)));
    s
}

fn dry_run_line(verb: &str, r: &Report, remote: &Remote) -> String {
    let (blobs, bytes) = r.dry_run.unwrap_or((0, 0));
    let to = if verb == "push" { "to" } else { "from" };
    format!(
        "Would {verb} {} {to} {}: {blobs} blob(s) missing, {} to send at most (a chunk exchange may send less of the large ones); nothing was transferred",
        r.result.reference,
        remote.display(),
        human_size(bytes)
    )
}

const UP_TO_DATE: &str = "already up to date";

pub fn push(
    remote: &Remote,
    as_name: Option<&str>,
    force: bool,
    ssh: &SshArgs,
    xfer: &XferArgs,
) -> Result<()> {
    let r = client::push(remote, &ssh.opts()?, &xfer.opts(as_name, force))?;
    show_notices(&r);
    if xfer.quiet {
        return Ok(());
    }
    let up_to_date = r.result.detail == UP_TO_DATE;
    if r.dry_run.is_some() && !up_to_date {
        println!("{}", dry_run_line("push", &r, remote));
    } else if up_to_date {
        println!(
            "Everything up-to-date ({} on {})",
            r.result.reference,
            remote.display()
        );
    } else {
        let moved = if r.result.detail.is_empty() {
            "new tag".to_string()
        } else {
            r.result.detail.clone()
        };
        println!(
            "Pushed {} to {}: {} ({moved}); {}",
            r.result.reference,
            remote.display(),
            short_digest(&r.result.digest),
            sent(&r, r.wire_bytes.0)
        );
    }
    Ok(())
}

pub fn pull(remote: &Remote, as_name: Option<&str>, ssh: &SshArgs, xfer: &XferArgs) -> Result<()> {
    let r = client::pull(remote, &ssh.opts()?, &xfer.opts(as_name, false))?;
    show_notices(&r);
    if xfer.quiet {
        return Ok(());
    }
    let up_to_date = r.result.detail == UP_TO_DATE;
    if r.dry_run.is_some() && !up_to_date {
        println!("{}", dry_run_line("pull", &r, remote));
    } else if up_to_date {
        println!("Everything up-to-date ({})", r.result.reference);
    } else {
        let moved = match &r.previous {
            Some(old) => format!("tag moved from {}", short_digest(old)),
            None => "new tag".to_string(),
        };
        println!(
            "Pulled {} from {}: {} ({moved}); {}",
            r.result.reference,
            remote.display(),
            short_digest(&r.result.digest),
            sent(&r, r.wire_bytes.1)
        );
    }
    Ok(())
}

pub fn list(remote: &Remote, ssh: &SshArgs, format: Option<&str>, json: bool) -> Result<()> {
    let images = client::listing_images(client::list(remote, &ssh.opts()?)?);
    if json {
        return crate::pager::emit("list", &super::list::render_json(&images)?, false);
    }
    if !images.is_empty() {
        print!("{}", super::list::render_images(&images, format)?);
    }
    Ok(())
}

#[derive(Args, Debug)]
pub struct StoreServeArgs {
    /// Speak the transfer protocol on stdin and stdout
    #[arg(long)]
    pub stdio: bool,
}

/// The remote end of an ssh transfer: the protocol on stdin and stdout, the
/// store of the user this runs as.
pub fn store_serve(args: &StoreServeArgs) -> Result<()> {
    if !args.stdio {
        bail!("store-serve speaks the transfer protocol on stdin and stdout; it needs --stdio (it is run by `llmman push|pull user@host:model`, not by hand)");
    }
    let root = crate::default_store()?;
    crate::hub::ssh::server::serve(
        Box::new(std::io::stdin()),
        Box::new(std::io::stdout()),
        &root,
    )
}
