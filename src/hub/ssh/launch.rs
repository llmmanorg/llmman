//! Choosing and invoking the ssh program, and the command it runs remotely, the way git picks its
//! ssh transport. Precedence, highest first: `--ssh-command`, `--ssh`, `LLMMAN_SSH_COMMAND`,
//! `[ssh] command`, `LLMMAN_SSH`, `ssh` on `PATH`. A user-typed remote is never part of a shell
//! string: the host is one argv element after `--`.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};

use super::remote::Remote;
use crate::config::SshConf;

/// The families of command line options an ssh-like program understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// OpenSSH and compatibles: `-p`, `-4`, `-6`, `-o`, `--`.
    Ssh,
    /// PuTTY's `plink` (and `putty`): `-P`, `-4`, `-6`, `-C`, `-batch`.
    Plink,
    /// TortoisePlink: as plink, and always `-batch`.
    TortoisePlink,
    /// Only a host and a command: no port, no IP version, no options.
    Simple,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::Ssh => "ssh",
            Variant::Plink => "plink",
            Variant::TortoisePlink => "tortoiseplink",
            Variant::Simple => "simple",
        }
    }
}

/// `Ok(None)` for `auto`.
pub fn parse_variant(s: &str) -> Result<Option<Variant>> {
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        "auto" => None,
        "ssh" | "openssh" => Some(Variant::Ssh),
        "plink" | "putty" => Some(Variant::Plink),
        "tortoiseplink" => Some(Variant::TortoisePlink),
        "simple" => Some(Variant::Simple),
        other => bail!(
            "unknown ssh variant {other:?}: expected auto, ssh, plink, putty, tortoiseplink or simple"
        ),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpVersion {
    V4,
    V6,
}

/// What the command line said; the environment and the config fill in the rest.
#[derive(Debug, Clone, Default)]
pub struct SshFlags {
    pub command: Option<String>,
    pub program: Option<String>,
    pub variant: Option<String>,
    pub args: Vec<String>,
    pub compression: bool,
    pub remote_llmman: Option<String>,
    pub ipv4: bool,
    pub ipv6: bool,
}

/// How the system ssh is run. Every field has an environment variable.
#[derive(Debug, Clone, Default)]
pub struct SshOpts {
    /// A program run without a shell (`--ssh`, `LLMMAN_SSH`); `ssh` when neither this nor `command` is set.
    pub program: Option<String>,
    /// A command line run through the shell with the destination and the remote
    /// command appended (`--ssh-command`, `LLMMAN_SSH_COMMAND`, `[ssh] command`).
    pub command: Option<String>,
    /// The option family; found from the program's name when unset.
    pub variant: Option<Variant>,
    /// Extra arguments for it, passed verbatim before the defaults (`LLMMAN_SSH_ARGS`, split on whitespace).
    pub args: Vec<String>,
    /// Let ssh compress (`LLMMAN_SSH_COMPRESSION=1`). Weights do not compress, so the default is off.
    pub compression: bool,
    /// The remote llmman (`LLMMAN_REMOTE_LLMMAN`); searched for when unset.
    pub remote_llmman: Option<String>,
    pub ip: Option<IpVersion>,
    /// Ask the program not to prompt (`LLMMAN_TERMINAL_PROMPT=0`).
    pub batch: bool,
}

fn truthy(v: &str) -> bool {
    !matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "no" | "off"
    )
}

impl SshOpts {
    /// The flags, then the environment, then the config, per the precedence
    /// in the module docs. `env` is a lookup so tests need no process
    /// environment.
    pub fn resolve(
        flags: SshFlags,
        env: &dyn Fn(&str) -> Option<String>,
        conf: &SshConf,
    ) -> Result<SshOpts> {
        let env = |k: &str| env(k).filter(|v| !v.trim().is_empty());
        let conf_str = |v: &Option<String>| v.clone().filter(|v| !v.trim().is_empty());
        if flags.ipv4 && flags.ipv6 {
            bail!("--ipv4 and --ipv6 cannot be combined");
        }
        let (program, command) = if let Some(c) = flags.command {
            (None, Some(c))
        } else if let Some(p) = flags.program {
            (Some(p), None)
        } else if let Some(c) = env("LLMMAN_SSH_COMMAND") {
            (None, Some(c))
        } else if let Some(c) = conf_str(&conf.command) {
            (None, Some(c))
        } else {
            (env("LLMMAN_SSH"), None)
        };
        let variant = match flags
            .variant
            .or_else(|| env("LLMMAN_SSH_VARIANT"))
            .or_else(|| conf_str(&conf.variant))
        {
            Some(v) => parse_variant(&v)?,
            None => None,
        };
        let args = if !flags.args.is_empty() {
            flags.args
        } else if let Some(v) = env("LLMMAN_SSH_ARGS").or_else(|| conf_str(&conf.args)) {
            v.split_whitespace().map(str::to_string).collect()
        } else {
            Vec::new()
        };
        let compression = flags.compression
            || match env("LLMMAN_SSH_COMPRESSION") {
                Some(v) => truthy(&v),
                None => conf_str(&conf.compression).is_some_and(|v| truthy(&v)),
            };
        let batch = env("LLMMAN_TERMINAL_PROMPT").is_some_and(|v| !truthy(&v));
        Ok(SshOpts {
            program,
            command,
            variant,
            args,
            compression,
            remote_llmman: flags
                .remote_llmman
                .or_else(|| env("LLMMAN_REMOTE_LLMMAN"))
                .or_else(|| conf_str(&conf.remote_llmman)),
            ip: match (flags.ipv4, flags.ipv6) {
                (true, _) => Some(IpVersion::V4),
                (_, true) => Some(IpVersion::V6),
                _ => None,
            },
            batch,
        })
    }

    /// [`SshOpts::resolve`] against the process environment and llmman.conf.
    pub fn from_environment(flags: SshFlags) -> Result<SshOpts> {
        let conf = crate::config::ssh().map_err(|e| anyhow!("read llmman.conf: {e}"))?;
        SshOpts::resolve(flags, &|k| std::env::var(k).ok(), &conf)
    }
}

/// Whether ssh transfers may run: `LLMMAN_SSH_ALLOW`, else `[ssh] allow`, else
/// yes. The analogue of git's protocol allow list, for a machine where moving
/// models over ssh is to be switched off.
pub fn check_allowed(env: Option<String>, conf: &SshConf) -> Result<()> {
    let (value, from) = match env.filter(|v| !v.trim().is_empty()) {
        Some(v) => (v, "LLMMAN_SSH_ALLOW"),
        None => match conf.allow.clone().filter(|v| !v.trim().is_empty()) {
            Some(v) => (v, "ssh.allow in llmman.conf"),
            None => return Ok(()),
        },
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "always" | "allow" | "yes" | "true" | "1" => Ok(()),
        "never" | "deny" | "no" | "false" | "0" => bail!(
            "ssh transfers are switched off here ({from} is {value:?}); \
             set it to \"always\" to push, pull or list over ssh"
        ),
        other => bail!("{from} is {other:?}: expected \"always\" or \"never\""),
    }
}

/// [`check_allowed`] against the process environment and llmman.conf.
pub fn ensure_allowed() -> Result<()> {
    let conf = crate::config::ssh().map_err(|e| anyhow!("read llmman.conf: {e}"))?;
    check_allowed(std::env::var("LLMMAN_SSH_ALLOW").ok(), &conf)
}

/// Where a remote llmman is looked for when no path is given: `PATH` first,
/// then the places installers use.
pub const REMOTE_SEARCH: &[&str] = &[
    "llmman",
    "$HOME/.local/bin/llmman",
    "/usr/local/bin/llmman",
    "/opt/homebrew/bin/llmman",
    "/home/linuxbrew/.linuxbrew/bin/llmman",
    "$HOME/.cargo/bin/llmman",
    "/usr/bin/llmman",
];

/// `s` as one word for a POSIX-like remote shell: single quotes around it, a
/// quote inside it written `'\''`, and a `!` written `'\!'` so a shell with
/// history expansion (csh, tcsh) does not read it. A leading `~/` stays outside
/// the quotes so the remote shell expands it to the remote home directory.
pub fn sq_quote(s: &str) -> String {
    let (home, rest) = match s.strip_prefix("~/") {
        Some(rest) => ("~/", rest),
        None => ("", s),
    };
    let mut out = String::with_capacity(s.len() + 4);
    out.push_str(home);
    out.push('\'');
    for c in rest.chars() {
        match c {
            '\'' => out.push_str("'\\''"),
            '!' => out.push_str("'\\!'"),
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// The command ssh runs on the remote. The text is fixed apart from an
/// explicitly given path, which is quoted.
pub fn remote_command(opts: &SshOpts) -> String {
    if let Some(path) = &opts.remote_llmman {
        return format!("{} store-serve --stdio", sq_quote(path));
    }
    let list: Vec<String> = REMOTE_SEARCH
        .iter()
        .map(|p| {
            if p.contains('$') {
                format!("\"{p}\"")
            } else {
                (*p).to_string()
            }
        })
        .collect();
    format!(
        "sh -c 'for c in {}; do if command -v \"$c\" >/dev/null 2>&1; then exec \"$c\" store-serve --stdio; fi; done; \
         echo \"llmman: command not found\" >&2; exit 127'",
        list.join(" ")
    )
}

/// The first word of a shell command line, with quotes and backslashes
/// resolved: what names the program, for variant detection. An unbalanced
/// quote is an error, not a guess.
pub fn first_word(cmd: &str) -> Result<Option<String>> {
    let mut word = String::new();
    let mut started = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() && !started => continue,
            c if c.is_whitespace() => break,
            '\'' => {
                started = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => word.push(c),
                        None => {
                            bail!("broken quoting in the ssh command {cmd:?}: a ' is not closed")
                        }
                    }
                }
            }
            '"' => {
                started = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        #[cfg(not(windows))]
                        Some('\\') if matches!(chars.peek(), Some('"' | '\\' | '$' | '`')) => {
                            word.push(chars.next().expect("peeked"));
                        }
                        Some(c) => word.push(c),
                        None => {
                            bail!("broken quoting in the ssh command {cmd:?}: a \" is not closed")
                        }
                    }
                }
            }
            #[cfg(not(windows))]
            '\\' => {
                started = true;
                if let Some(n) = chars.next() {
                    word.push(n);
                }
            }
            c => {
                started = true;
                word.push(c);
            }
        }
    }
    Ok(started.then_some(word))
}

/// The family a program name belongs to, when its name says so.
pub fn variant_from_name(program: &str) -> Option<Variant> {
    let base = program
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(program)
        .to_ascii_lowercase();
    match base.strip_suffix(".exe").unwrap_or(&base) {
        "ssh" => Some(Variant::Ssh),
        "plink" => Some(Variant::Plink),
        "tortoiseplink" => Some(Variant::TortoisePlink),
        _ => None,
    }
}

/// A program to start and what to start it with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    pub program: String,
    pub args: Vec<String>,
}

/// How the program is started before any ssh option is added: directly, or as a
/// shell command line that the arguments are appended to (`"$@"`).
fn base(opts: &SshOpts) -> (String, Vec<String>) {
    match &opts.command {
        Some(cmd) => (
            "sh".to_string(),
            vec![
                "-c".to_string(),
                format!("{cmd} \"$@\""),
                "llmman-ssh".to_string(),
            ],
        ),
        None => (
            opts.program.clone().unwrap_or_else(|| "ssh".to_string()),
            Vec::new(),
        ),
    }
}

/// The options of `variant` for this remote, up to but not including the destination.
fn variant_options(variant: Variant, remote: &Remote, opts: &SshOpts) -> Result<Vec<String>> {
    let mut a: Vec<String> = Vec::new();
    let ip = match opts.ip {
        Some(IpVersion::V4) => Some("-4"),
        Some(IpVersion::V6) => Some("-6"),
        None => None,
    };
    let no = |what: &str| {
        anyhow!("ssh variant 'simple' does not support {what}; name another variant or use a program that does")
    };
    match variant {
        Variant::Ssh => {
            a.extend(opts.args.iter().cloned());
            // User options come first: for a repeated -o, ssh keeps the first.
            for d in [
                "ServerAliveInterval=15",
                "ServerAliveCountMax=4",
                "ClearAllForwardings=yes",
                "ForwardX11=no",
                if opts.compression {
                    "Compression=yes"
                } else {
                    "Compression=no"
                },
            ] {
                a.push("-o".into());
                a.push(d.into());
            }
            if opts.batch {
                a.push("-o".into());
                a.push("BatchMode=yes".into());
            }
            a.push("-T".into());
            if let Some(f) = ip {
                a.push(f.into());
            }
            if let Some(p) = remote.port {
                a.push("-p".into());
                a.push(p.to_string());
            }
            a.push("--".into());
        }
        Variant::Plink | Variant::TortoisePlink => {
            a.extend(opts.args.iter().cloned());
            if opts.compression {
                a.push("-C".into());
            }
            if let Some(f) = ip {
                a.push(f.into());
            }
            if opts.batch || variant == Variant::TortoisePlink {
                a.push("-batch".into());
            }
            if let Some(p) = remote.port {
                a.push("-P".into());
                a.push(p.to_string());
            }
        }
        Variant::Simple => {
            if ip.is_some() {
                return Err(no("-4 or -6"));
            }
            if remote.port.is_some() {
                return Err(no("setting a port"));
            }
            if opts.compression {
                return Err(no("compression"));
            }
            a.extend(opts.args.iter().cloned());
        }
    }
    Ok(a)
}

/// Runs `<ssh> -G <host>`, which an OpenSSH-like program answers with its
/// configuration and exits 0 and which anything else rejects: git's way of
/// telling the two apart when a program's name does not say.
fn answers_dash_g(opts: &SshOpts, remote: &Remote) -> bool {
    let (program, mut args) = base(opts);
    if let Some(p) = remote.port {
        args.push("-p".into());
        args.push(p.to_string());
    }
    args.push("-G".into());
    args.push("--".into());
    args.push(remote.destination());
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    super::reap::watch(child.id());
    let deadline = Instant::now() + Duration::from_secs(10);
    let answered = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.success(),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };
    super::reap::unwatch(child.id());
    answered
}

/// The variant to use: the setting, else the program's name, else (for an
/// unrecognised name) whether it answers `-G`.
pub fn variant_for(opts: &SshOpts, remote: &Remote) -> Result<Variant> {
    if let Some(v) = opts.variant {
        return Ok(v);
    }
    let named = match &opts.command {
        Some(cmd) => first_word(cmd)?.ok_or_else(|| anyhow!("the ssh command is empty"))?,
        None => opts.program.clone().unwrap_or_else(|| "ssh".to_string()),
    };
    if let Some(v) = variant_from_name(&named) {
        return Ok(v);
    }
    Ok(if answers_dash_g(opts, remote) {
        Variant::Ssh
    } else {
        Variant::Simple
    })
}

/// The program and argument vector for `remote`, for a known variant.
pub fn invocation(remote: &Remote, opts: &SshOpts, variant: Variant) -> Result<Invocation> {
    let (program, mut args) = base(opts);
    args.extend(variant_options(variant, remote, opts)?);
    args.push(remote.destination());
    args.push(remote_command(opts));
    Ok(Invocation { program, args })
}

/// [`variant_for`] then [`invocation`].
pub fn ssh_invocation(remote: &Remote, opts: &SshOpts) -> Result<Invocation> {
    let variant = variant_for(opts, remote)?;
    invocation(remote, opts, variant)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote(s: &str) -> Remote {
        super::super::remote::parse(s).unwrap().unwrap()
    }

    fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    fn conf(command: Option<&str>) -> SshConf {
        SshConf {
            command: command.map(str::to_string),
            ..Default::default()
        }
    }

    fn resolve(flags: SshFlags, env: &[(&str, &str)], conf: &SshConf) -> SshOpts {
        SshOpts::resolve(flags, &env_of(env), conf).unwrap()
    }

    type Row<'a> = (
        SshFlags,
        &'a [(&'a str, &'a str)],
        &'a SshConf,
        Option<&'a str>,
        Option<&'a str>,
    );

    /// Who wins, row by row: (flags, environment, config) -> (program, command).
    #[test]
    fn program_precedence_table() {
        let none = SshConf::default();
        let cfg = conf(Some("cfg-ssh -F c"));
        let flag_cmd = SshFlags {
            command: Some("flag-cmd".into()),
            program: Some("flag-prog".into()),
            ..Default::default()
        };
        let flag_prog = SshFlags {
            program: Some("flag-prog".into()),
            ..Default::default()
        };
        let all_env: &[(&str, &str)] = &[
            ("LLMMAN_SSH_COMMAND", "env-cmd -x"),
            ("LLMMAN_SSH", "env-prog"),
        ];
        let rows: Vec<Row> = vec![
            // nothing set: plain ssh
            (SshFlags::default(), &[], &none, None, None),
            // LLMMAN_SSH names a program
            (
                SshFlags::default(),
                &[("LLMMAN_SSH", "env-prog")],
                &none,
                Some("env-prog"),
                None,
            ),
            // the config's command beats LLMMAN_SSH, as core.sshCommand beats GIT_SSH
            (
                SshFlags::default(),
                &[("LLMMAN_SSH", "env-prog")],
                &cfg,
                None,
                Some("cfg-ssh -F c"),
            ),
            // LLMMAN_SSH_COMMAND beats the config and LLMMAN_SSH
            (SshFlags::default(), all_env, &cfg, None, Some("env-cmd -x")),
            // a flag beats the environment: --ssh-command, then --ssh
            (flag_prog, all_env, &cfg, Some("flag-prog"), None),
            (flag_cmd, all_env, &cfg, None, Some("flag-cmd")),
            // an empty variable is unset
            (
                SshFlags::default(),
                &[("LLMMAN_SSH_COMMAND", ""), ("LLMMAN_SSH", "env-prog")],
                &none,
                Some("env-prog"),
                None,
            ),
        ];
        for (i, (flags, env, conf, program, command)) in rows.into_iter().enumerate() {
            let o = resolve(flags, env, conf);
            assert_eq!(
                (o.program.as_deref(), o.command.as_deref()),
                (program, command),
                "row {i}"
            );
        }
    }

    #[test]
    fn variant_arguments_extras_and_remote_llmman_precedence() {
        let c = SshConf {
            variant: Some("plink".into()),
            args: Some("-i /cfg/key".into()),
            remote_llmman: Some("/cfg/llmman".into()),
            compression: Some("true".into()),
            ..Default::default()
        };
        let o = resolve(SshFlags::default(), &[], &c);
        assert_eq!(o.variant, Some(Variant::Plink));
        assert_eq!(o.args, ["-i", "/cfg/key"]);
        assert_eq!(o.remote_llmman.as_deref(), Some("/cfg/llmman"));
        assert!(o.compression);
        // environment over config
        let env = [
            ("LLMMAN_SSH_VARIANT", "simple"),
            ("LLMMAN_SSH_ARGS", "-F /env/cfg"),
            ("LLMMAN_REMOTE_LLMMAN", "/env/llmman"),
            ("LLMMAN_SSH_COMPRESSION", "0"),
        ];
        let o = resolve(SshFlags::default(), &env, &c);
        assert_eq!(o.variant, Some(Variant::Simple));
        assert_eq!(o.args, ["-F", "/env/cfg"]);
        assert_eq!(o.remote_llmman.as_deref(), Some("/env/llmman"));
        assert!(!o.compression);
        // flag over environment
        let flags = SshFlags {
            variant: Some("tortoiseplink".into()),
            args: vec!["-J".into(), "bastion".into()],
            remote_llmman: Some("/flag/llmman".into()),
            ..Default::default()
        };
        let o = resolve(flags, &env, &c);
        assert_eq!(o.variant, Some(Variant::TortoisePlink));
        assert_eq!(o.args, ["-J", "bastion"]);
        assert_eq!(o.remote_llmman.as_deref(), Some("/flag/llmman"));
        // `auto` means detect
        let auto = resolve(SshFlags::default(), &[("LLMMAN_SSH_VARIANT", "auto")], &c);
        assert_eq!(auto.variant, None);
        let bad = SshOpts::resolve(
            SshFlags::default(),
            &env_of(&[("LLMMAN_SSH_VARIANT", "dropbear")]),
            &c,
        );
        assert!(bad.is_err());
        let both = SshOpts::resolve(
            SshFlags {
                ipv4: true,
                ipv6: true,
                ..Default::default()
            },
            &env_of(&[]),
            &c,
        );
        assert!(both.is_err());
        // a prompt-free run
        let none = SshConf::default();
        let o = resolve(
            SshFlags::default(),
            &[("LLMMAN_TERMINAL_PROMPT", "0")],
            &none,
        );
        assert!(o.batch);
        let o = resolve(
            SshFlags::default(),
            &[("LLMMAN_TERMINAL_PROMPT", "1")],
            &none,
        );
        assert!(!o.batch);
    }

    #[test]
    fn the_variant_comes_from_the_program_name() {
        for (name, want) in [
            ("ssh", Some(Variant::Ssh)),
            ("/usr/bin/ssh", Some(Variant::Ssh)),
            ("SSH.EXE", Some(Variant::Ssh)),
            ("C:\\Program Files\\PuTTY\\plink.exe", Some(Variant::Plink)),
            ("/opt/TortoisePlink", Some(Variant::TortoisePlink)),
            ("tortoiseplink.exe", Some(Variant::TortoisePlink)),
            ("my-ssh-wrapper", None),
            ("putty", None),
            ("", None),
        ] {
            assert_eq!(variant_from_name(name), want, "{name}");
        }
        assert_eq!(parse_variant("PuTTY").unwrap(), Some(Variant::Plink));
        assert_eq!(parse_variant("auto").unwrap(), None);
    }

    #[test]
    fn first_word_unquotes_and_refuses_broken_quoting() {
        assert_eq!(first_word("ssh -v").unwrap().as_deref(), Some("ssh"));
        assert_eq!(
            first_word("  /usr/bin/ssh").unwrap().as_deref(),
            Some("/usr/bin/ssh")
        );
        assert_eq!(
            first_word("'plink.exe' -v").unwrap().as_deref(),
            Some("plink.exe")
        );
        assert_eq!(
            first_word("\"my dir/plink\" -v").unwrap().as_deref(),
            Some("my dir/plink")
        );
        #[cfg(not(windows))]
        assert_eq!(
            first_word("my\\ dir/ssh").unwrap().as_deref(),
            Some("my dir/ssh")
        );
        assert_eq!(first_word("   ").unwrap(), None);
        assert!(first_word("'plink.exe -v").is_err());
        assert!(first_word("\"plink.exe -v").is_err());
    }

    fn strings(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    fn build(v: Variant, input: &str, f: &dyn Fn(&mut SshOpts)) -> Vec<String> {
        let mut o = SshOpts::default();
        f(&mut o);
        invocation(&remote(input), &o, v).unwrap().args
    }

    /// The exact arguments each variant produces, host and command last.
    #[test]
    fn variant_argv_table() {
        let cmd = remote_command(&SshOpts::default());
        let defaults = [
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=4",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ForwardX11=no",
            "-o",
            "Compression=no",
            "-T",
        ];
        let expect = |head: &[&str], tail: &[&str]| -> Vec<String> {
            let mut v = strings(head);
            v.extend(strings(tail));
            v.push(cmd.clone());
            v
        };
        let with_defaults = |tail: &[&str]| -> Vec<String> {
            let mut head = defaults.to_vec();
            head.extend_from_slice(tail);
            expect(&head, &[])
        };

        // OpenSSH: -p, -4/-6 before the port, -- before the host
        assert_eq!(
            build(Variant::Ssh, "alice@gpubox:m", &|_| {}),
            with_defaults(&["--", "alice@gpubox"])
        );
        assert_eq!(
            build(Variant::Ssh, "ssh://alice@gpubox:2222/m", &|o| o.ip =
                Some(IpVersion::V6)),
            with_defaults(&["-6", "-p", "2222", "--", "alice@gpubox"])
        );
        assert_eq!(
            build(Variant::Ssh, "u@[::1]:m", &|o| {
                o.ip = Some(IpVersion::V4);
                o.batch = true;
                o.compression = true;
                o.args = strings(&["-F", "/c"]);
            }),
            expect(
                &[
                    "-F",
                    "/c",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=4",
                    "-o",
                    "ClearAllForwardings=yes",
                    "-o",
                    "ForwardX11=no",
                    "-o",
                    "Compression=yes",
                    "-o",
                    "BatchMode=yes",
                    "-T",
                    "-4",
                    "--",
                    "u@::1"
                ],
                &[]
            )
        );
        // plink and putty: -P, no `--`, no -o, -C only when asked
        assert_eq!(
            build(Variant::Plink, "ssh://alice@gpubox:2222/m", &|_| {}),
            expect(&["-P", "2222", "alice@gpubox"], &[])
        );
        assert_eq!(
            build(Variant::Plink, "alice@gpubox:m", &|o| {
                o.ip = Some(IpVersion::V4);
                o.compression = true;
                o.batch = true;
            }),
            expect(&["-C", "-4", "-batch", "alice@gpubox"], &[])
        );
        // tortoiseplink: -batch always, then the port
        assert_eq!(
            build(Variant::TortoisePlink, "ssh://gpubox:22/m", &|_| {}),
            expect(&["-batch", "-P", "22", "gpubox"], &[])
        );
        // simple: the host and the command only
        assert_eq!(
            build(Variant::Simple, "alice@gpubox:m", &|_| {}),
            expect(&["alice@gpubox"], &[])
        );
    }

    #[test]
    fn simple_refuses_what_it_cannot_pass() {
        let simple = |o: &SshOpts, r: &str| invocation(&remote(r), o, Variant::Simple);
        let e = simple(&SshOpts::default(), "ssh://h:22/m")
            .unwrap_err()
            .to_string();
        assert!(e.contains("'simple'") && e.contains("port"), "{e}");
        let o = SshOpts {
            ip: Some(IpVersion::V4),
            ..Default::default()
        };
        assert!(simple(&o, "u@h:m")
            .unwrap_err()
            .to_string()
            .contains("-4 or -6"));
        let o = SshOpts {
            compression: true,
            ..Default::default()
        };
        assert!(simple(&o, "u@h:m")
            .unwrap_err()
            .to_string()
            .contains("compression"));
        assert!(simple(&SshOpts::default(), "u@h:m").is_ok());
    }

    #[test]
    fn a_command_line_runs_through_the_shell_with_the_arguments_appended() {
        let o = SshOpts {
            command: Some("ssh -F '/my dir/cfg'".into()),
            ..Default::default()
        };
        let inv = ssh_invocation(&remote("u@h:m"), &o).unwrap();
        assert_eq!(inv.program, "sh");
        assert_eq!(&inv.args[..2], ["-c", "ssh -F '/my dir/cfg' \"$@\""]);
        assert_eq!(inv.args[2], "llmman-ssh");
        // The destination is one more argument after `--`, never part of the shell text.
        let dd = inv.args.iter().position(|a| a == "--").unwrap();
        assert_eq!(inv.args[dd + 1], "u@h");
        assert!(!inv.args[1].contains("u@h"));
        // and the variant came from the first word of the command line
        let plink = SshOpts {
            command: Some("\"C:/PuTTY/plink.exe\" -v".into()),
            ..Default::default()
        };
        assert_eq!(
            variant_for(&plink, &remote("u@h:m")).unwrap(),
            Variant::Plink
        );
        let broken = SshOpts {
            command: Some("'plink.exe -v".into()),
            ..Default::default()
        };
        assert!(variant_for(&broken, &remote("u@h:m")).is_err());
    }

    #[test]
    fn the_quoting_of_a_remote_path() {
        assert_eq!(sq_quote("/usr/bin/llmman"), "'/usr/bin/llmman'");
        assert_eq!(sq_quote("it's"), "'it'\\''s'");
        assert_eq!(sq_quote("a b"), "'a b'");
        assert_eq!(sq_quote("a!b"), "'a'\\!'b'");
        assert_eq!(sq_quote("~/bin/llmman"), "~/'bin/llmman'");
        assert_eq!(sq_quote("~other/x"), "'~other/x'");
        assert_eq!(sq_quote(""), "''");
        assert_eq!(sq_quote("a\nb"), "'a\nb'");
        // The default command has nothing a history-expanding or fish-like shell trips on.
        let d = remote_command(&SshOpts::default());
        assert!(
            !d.contains('!') && d.matches('\'').count() == 2 && !d.contains('\\'),
            "{d}"
        );
    }

    /// The quoting is checked by the one shell this machine has: every awkward
    /// path must come back from `sh` as exactly the bytes that went in.
    #[cfg(unix)]
    #[test]
    fn a_quoted_path_survives_a_posix_shell_byte_for_byte() {
        for path in [
            "/opt/llm man/llmman",
            "it's",
            "'",
            "''",
            "a\"b",
            "$(id)",
            "`id`",
            "a;b|c&d",
            "a\nb",
            "a\\b",
            "a!b",
            "-x",
            "*",
            "back\\slash'quote\"double$dollar`tick!bang\nnewline",
        ] {
            let script = format!("printf %s {}", sq_quote(path));
            let out = Command::new("sh").arg("-c").arg(&script).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&out.stdout), path, "{script}");
        }
        // a leading ~/ is expanded by the remote shell
        let out = Command::new("sh")
            .arg("-c")
            .arg(format!("printf %s {}", sq_quote("~/bin/llmman")))
            .env("HOME", "/home/x")
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), "/home/x/bin/llmman");
    }

    #[test]
    fn the_remote_command_is_fixed_or_a_quoted_override() {
        let d = remote_command(&SshOpts::default());
        assert!(d.starts_with("sh -c '"));
        assert!(d.contains("store-serve --stdio"));
        for place in REMOTE_SEARCH {
            assert!(d.contains(place), "{place}");
        }
        assert_eq!(
            remote_command(&SshOpts {
                remote_llmman: Some("/opt/llm man/llmman".into()),
                ..Default::default()
            }),
            "'/opt/llm man/llmman' store-serve --stdio"
        );
        // A model name is never part of the remote command: one with quotes
        // is a model name, whitespace is refused before ssh is involved.
        let opts = SshOpts {
            variant: Some(Variant::Ssh),
            ..Default::default()
        };
        let inv = ssh_invocation(&remote("u@h:it's\"m"), &opts).unwrap();
        assert!(!inv.args.iter().any(|a| a.contains("it's")));
        assert!(super::super::remote::parse("u@h:it's a \"model\"").is_err());
    }

    #[test]
    fn the_allow_policy_reads_the_environment_before_the_config() {
        let never = SshConf {
            allow: Some("never".into()),
            ..Default::default()
        };
        let always = SshConf {
            allow: Some("always".into()),
            ..Default::default()
        };
        assert!(check_allowed(None, &SshConf::default()).is_ok());
        assert!(check_allowed(None, &always).is_ok());
        let e = check_allowed(None, &never).unwrap_err().to_string();
        assert!(e.contains("switched off") && e.contains("ssh.allow"), "{e}");
        assert!(check_allowed(Some("always".into()), &never).is_ok());
        let e = check_allowed(Some("never".into()), &always)
            .unwrap_err()
            .to_string();
        assert!(e.contains("LLMMAN_SSH_ALLOW"), "{e}");
        assert!(check_allowed(Some("sometimes".into()), &always).is_err());
        assert!(check_allowed(Some(String::new()), &never).is_err());
    }
}
