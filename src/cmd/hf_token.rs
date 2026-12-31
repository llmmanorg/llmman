//! `--hf-token` and `--hf-token-file`, shared by the commands that fetch
//! from Hugging Face (`pull`, `run`, `launch`, `transfer`). The daemon does
//! the pull, so the token travels in the `/api/pull` request.

use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::Context;
use clap::Args;

use crate::hf::RequestToken;

#[derive(Args, Debug, Clone, Default)]
pub struct HfTokenArgs {
    /// Hugging Face access token for this command only, for a gated or
    /// private repository. `-` reads it from stdin. A value typed here is
    /// visible in `ps` and shell history: prefer --hf-token-file, `-`, or
    /// HF_TOKEN, which is also read from this command's environment.
    #[arg(long, value_name = "TOKEN", conflicts_with = "hf_token_file")]
    pub hf_token: Option<RequestToken>,

    /// Read the Hugging Face access token for this command only from PATH
    /// (owner-only), as an alternative to --hf-token.
    #[arg(long, value_name = "PATH")]
    pub hf_token_file: Option<PathBuf>,

    /// The token read from stdin for `--hf-token -`, so it is read once.
    #[arg(skip)]
    from_stdin: OnceLock<RequestToken>,
}

impl HfTokenArgs {
    /// The token the flags give, if either was used.
    pub fn explicit(&self) -> anyhow::Result<Option<RequestToken>> {
        self.explicit_from(std::io::stdin(), std::io::stdin().is_terminal())
    }

    fn explicit_from(
        &self,
        stdin: impl Read,
        terminal: bool,
    ) -> anyhow::Result<Option<RequestToken>> {
        match (&self.hf_token, &self.hf_token_file) {
            (Some(token), _) if token.as_str() == "-" => {
                if let Some(read) = self.from_stdin.get() {
                    return Ok(Some(read.clone()));
                }
                let text = read_line(stdin, terminal)?;
                let token = one_line(&text, "--hf-token")?;
                Ok(Some(self.from_stdin.get_or_init(|| token).clone()))
            }
            (Some(token), _) => one_line(token.as_str(), "--hf-token").map(Some),
            (None, Some(path)) => {
                one_line(&read_private_file(path)?, &path.display().to_string()).map(Some)
            }
            (None, None) => Ok(None),
        }
    }

    /// Reads `--hf-token -` from piped stdin now. Whether a pull is needed is
    /// not known yet, and what is left on stdin would be taken as the chat.
    /// A terminal is prompted only when [`Self::for_daemon`] needs the token.
    pub(super) fn consume_piped_stdin(
        &self,
        stdin: impl Read,
        terminal: bool,
    ) -> anyhow::Result<()> {
        if self.hf_token.as_ref().is_some_and(|t| t.as_str() == "-") && !terminal {
            self.explicit_from(stdin, terminal)?;
        }
        Ok(())
    }

    /// The token to put in a pull request to the daemon: the flags', else
    /// this process's `HF_TOKEN`. A flag's token is refused where it would
    /// cross the network in cleartext. `HF_TOKEN` is ambient, so it goes only
    /// to a llmman daemon on this computer. Call it with the daemon running,
    /// so that is known.
    pub fn for_daemon(&self) -> anyhow::Result<Option<RequestToken>> {
        if let Some(token) = self.explicit()? {
            anyhow::ensure!(
                crate::daemon::connects_securely(),
                "the Hugging Face token would go to {} over plain http; use a local llmman serve \
                 or one behind TLS",
                crate::daemon::server()
            );
            return Ok(Some(token));
        }
        let env = crate::hf::env_token().filter(|_| {
            crate::daemon::connects_over_loopback() && !crate::daemon::server_is_foreign()
        });
        Ok(env.map(RequestToken::from))
    }

    /// `llmman pull`: always pulls, with this command's token.
    pub fn pull(&self, reference: &str) -> anyhow::Result<Option<crate::daemon::PullEnd>> {
        let token = self.for_daemon()?;
        crate::daemon::stream_progress("/api/pull", reference, token.as_ref(), false)
            .map(|end| end.pull)
    }

    /// `run` and `launch`: pulls `reference` only when it is not stored,
    /// and only if it can run there unless `hosted_half`: a hybrid pair still
    /// has the hosted model.
    pub fn ensure_pulled(
        &self,
        reference: &str,
        hosted_half: bool,
    ) -> anyhow::Result<crate::daemon::ShowResponse> {
        self.consume_piped_stdin(std::io::stdin(), std::io::stdin().is_terminal())?;
        crate::daemon::ensure_model_pulled(reference, !hosted_half, || self.for_daemon())
    }
}

/// A token is one nonblank line.
fn one_line(text: &str, source: &str) -> anyhow::Result<RequestToken> {
    let text = text.trim();
    anyhow::ensure!(!text.is_empty(), "{source}: no Hugging Face token given");
    anyhow::ensure!(
        !text.contains(['\n', '\r']),
        "{source}: a Hugging Face token is one line"
    );
    Ok(text.to_string().into())
}

/// The first line of `input`, or a hidden prompt on a terminal.
fn read_line(mut input: impl Read, terminal: bool) -> anyhow::Result<String> {
    if terminal {
        return crate::logins::prompt("Hugging Face token: ", true);
    }
    let mut text = String::new();
    input
        .read_to_string(&mut text)
        .context("read the Hugging Face token from stdin")?;
    Ok(text.lines().next().unwrap_or_default().to_string())
}

/// The file's text, refused when other users can read it.
fn read_private_file(path: &std::path::Path) -> anyhow::Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .with_context(|| format!("--hf-token-file {}", path.display()))?
            .permissions()
            .mode();
        anyhow::ensure!(
            mode & 0o077 == 0,
            "--hf-token-file {} is readable by other users; run `chmod 600` on it",
            path.display()
        );
    }
    std::fs::read_to_string(path).with_context(|| format!("--hf-token-file {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(clap::Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        token: HfTokenArgs,
    }

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        clap::Parser::try_parse_from(std::iter::once("t").chain(args.iter().copied()))
    }

    fn flag(token: &str) -> HfTokenArgs {
        parse(&["--hf-token", token]).unwrap().token
    }

    #[test]
    fn the_flags_exclude_each_other_and_never_show_the_token() {
        assert!(parse(&["--hf-token", "a", "--hf-token-file", "/x"]).is_err());
        let cli = parse(&["--hf-token", "hf_secret_value"]).unwrap();
        assert_eq!(
            cli.token.explicit().unwrap().unwrap().as_str(),
            "hf_secret_value"
        );
        assert!(parse(&[]).unwrap().token.explicit().unwrap().is_none());
        let shown = format!("{cli:?}");
        assert!(!shown.contains("hf_secret_value"), "{shown}");
        assert!(shown.contains("<redacted>"), "{shown}");
    }

    #[test]
    fn a_token_is_one_trimmed_nonblank_line() {
        assert_eq!(one_line(" hf_a \n", "x").unwrap().as_str(), "hf_a");
        assert!(one_line("  \n", "x").is_err());
        assert!(one_line("a\nb", "x").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_token_file_must_be_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        std::fs::write(&path, "hf_from_file\n").unwrap();
        let args = parse(&["--hf-token-file", path.to_str().unwrap()])
            .unwrap()
            .token;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let err = args.explicit().unwrap_err().to_string();
        assert!(err.contains("readable by other users"), "{err}");
        assert!(!err.contains("hf_from_file"));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(args.explicit().unwrap().unwrap().as_str(), "hf_from_file");
    }

    /// A piped `--hf-token -` is read before anyone knows whether a pull is
    /// needed (all of stdin, once), so none of it can become the chat; a
    /// terminal is left alone until the token is asked for.
    #[test]
    fn a_piped_stdin_token_is_consumed_up_front_once() {
        let args = flag("-");
        let mut piped = std::io::Cursor::new(b"hf_piped\nhello\n".to_vec());
        args.consume_piped_stdin(&mut piped, false).unwrap();
        assert_eq!(piped.position(), 15, "stdin was drained");
        let mut again = std::io::Cursor::new(b"hf_other\n".to_vec());
        assert_eq!(
            args.explicit_from(&mut again, false)
                .unwrap()
                .unwrap()
                .as_str(),
            "hf_piped"
        );
        assert_eq!(again.position(), 0, "and not read again");

        let mut tty = std::io::Cursor::new(b"hf_typed\n".to_vec());
        flag("-").consume_piped_stdin(&mut tty, true).unwrap();
        flag("hf_flag")
            .consume_piped_stdin(&mut tty, false)
            .unwrap();
        assert_eq!(tty.position(), 0);

        let empty = flag("-").consume_piped_stdin(std::io::empty(), false);
        assert!(empty
            .unwrap_err()
            .to_string()
            .contains("no Hugging Face token"));
    }
}
