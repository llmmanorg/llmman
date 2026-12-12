//! Parsing ssh remotes: `user@host:model[:tag]` and `ssh://[user@]host[:port]/model[:tag]`. A bare
//! `host:thing` is never a remote (it is ambiguous with `name:tag` and `host:port/repo`): the text
//! before the first colon needs an `@` and no `/`. Differences from git's URLs are in docs/ssh.md.

use anyhow::{anyhow, bail, Result};

/// The most bytes a remote model name may have.
pub const MAX_NAME_LEN: usize = 512;

/// Hostnames are at most 255 bytes in DNS; users are bounded alike.
const MAX_WORD_LEN: usize = 255;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remote {
    pub user: Option<String>,
    /// As written: an IPv6 literal keeps its brackets.
    pub host: String,
    pub port: Option<u16>,
    /// The model reference after the separator, tag included; empty for a
    /// whole-store spelling such as `user@host:` (used by `llmman list`).
    pub model: String,
}

impl Remote {
    /// The host without the brackets of an IPv6 literal, the form ssh and
    /// its relatives take.
    pub fn bare_host(&self) -> &str {
        self.host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(&self.host)
    }

    /// The `[user@]host` argument handed to ssh.
    pub fn destination(&self) -> String {
        match &self.user {
            Some(u) => format!("{u}@{}", self.bare_host()),
            None => self.bare_host().to_string(),
        }
    }

    /// `user@host` for messages.
    pub fn display(&self) -> String {
        let dest = match &self.user {
            Some(u) => format!("{u}@{}", self.host),
            None => self.host.clone(),
        };
        match self.port {
            Some(p) => format!("{dest}:{p}"),
            None => dest,
        }
    }

    /// The same remote naming `model`.
    pub fn with_model(&self, model: &str) -> Remote {
        Remote {
            model: model.to_string(),
            ..self.clone()
        }
    }
}

const DIGEST_ALGOS: [&str; 3] = ["sha256", "sha384", "sha512"];

/// `Ok(None)` when `s` is not an ssh remote (a registry reference, a local
/// path, a plain name); `Err` when it is spelled like one but unsafe or
/// malformed.
pub fn parse(s: &str) -> Result<Option<Remote>> {
    if let Some(rest) = s.strip_prefix("ssh://") {
        return parse_url(rest).map(Some);
    }
    parse_scp(s)
}

/// A user, host or model text that must never reach the ssh command line or the
/// wire as it is: control characters, whitespace, an option-looking start.
fn check_safe_word(what: &str, v: &str) -> Result<()> {
    if v.is_empty() {
        bail!("empty {what} in the ssh remote");
    }
    if v.starts_with('-') {
        bail!("{what} {v:?} starts with '-' (it would be read as an ssh option)");
    }
    if v.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("{what} {v:?} contains whitespace or a control character");
    }
    if v.len() > MAX_WORD_LEN {
        bail!("{what} is longer than {MAX_WORD_LEN} bytes");
    }
    Ok(())
}

fn check_user(user: &str) -> Result<()> {
    check_safe_word("user", user)?;
    if !user
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
    {
        bail!("user {user:?} has characters other than letters, digits and . _ - +");
    }
    Ok(())
}

fn check_host(host: &str) -> Result<()> {
    check_safe_word("host", host)?;
    if let Some(v6) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        let (addr, zone) = v6.split_once('%').unwrap_or((v6, "x"));
        if addr.is_empty()
            || addr.starts_with('-')
            || !addr
                .chars()
                .all(|c| c.is_ascii_hexdigit() || matches!(c, ':' | '.'))
            || zone.is_empty()
            || !zone
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            bail!("host {host:?} is not a valid bracketed IPv6 address");
        }
        return Ok(());
    }
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        bail!("host {host:?} has characters other than letters, digits and . _ -");
    }
    Ok(())
}

fn check_model(model: &str) -> Result<()> {
    if model.len() > MAX_NAME_LEN {
        bail!("the model name is longer than {MAX_NAME_LEN} bytes");
    }
    if model.starts_with('-') {
        bail!("the model name {model:?} starts with '-' and is blocked");
    }
    if model.chars().any(|c| c.is_control()) {
        bail!("the model name contains a control character");
    }
    if model.chars().any(char::is_whitespace) {
        bail!("the model name {model:?} contains whitespace");
    }
    Ok(())
}

fn parse_port(p: &str) -> Result<Option<u16>> {
    if p.is_empty() {
        // `ssh://host:/model`: a trailing colon names no port.
        return Ok(None);
    }
    if p.len() > 5 || !p.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid ssh port {p:?}");
    }
    match p.parse::<u16>() {
        Ok(n) if n != 0 => Ok(Some(n)),
        _ => bail!("invalid ssh port {p:?}"),
    }
}

/// `%XX` escapes decoded. A malformed escape or bytes that are not UTF-8 are an
/// error, not passed along as they are. Decoding happens per component, after
/// the URL was split, and the result is checked like any other text, so an
/// escaped `-`, newline or `/` cannot change what a component means.
pub fn percent_decode(s: &str) -> Result<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = b
                .get(i + 1..i + 3)
                .and_then(|h| std::str::from_utf8(h).ok())
                .filter(|h| h.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| anyhow!("malformed percent escape in {s:?}"))?;
            out.push(u8::from_str_radix(hex, 16).expect("two hex digits"));
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| anyhow!("percent escapes in {s:?} are not valid UTF-8"))
}

fn parse_url(rest: &str) -> Result<Remote> {
    let (authority, model) = match rest.split_once('/') {
        Some((a, m)) => (a, m),
        None => (rest, ""),
    };
    let (user, hostport) = match authority.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, authority),
    };
    let (host, port) = if hostport.starts_with('[') {
        let end = hostport
            .find(']')
            .ok_or_else(|| anyhow!("unterminated [ in ssh://{authority}"))?;
        let host = &hostport[..=end];
        let tail = &hostport[end + 1..];
        let port = match tail.strip_prefix(':') {
            Some(p) => p,
            None if tail.is_empty() => "",
            None => bail!("unexpected text after the host in ssh://{authority}"),
        };
        (host, port)
    } else {
        hostport.split_once(':').unwrap_or((hostport, ""))
    };
    let port = parse_port(port)?;
    let user = user.map(percent_decode).transpose()?;
    let host = percent_decode(host)?;
    let model = percent_decode(model)?;
    if let Some(u) = &user {
        check_user(u)?;
    }
    check_host(&host)?;
    check_model(&model)?;
    Ok(Remote {
        user,
        host,
        port,
        model,
    })
}

fn parse_scp(s: &str) -> Result<Option<Remote>> {
    // The first colon outside brackets separates the host from the model.
    let at = match s.find('@') {
        Some(i) => i,
        None => return Ok(None),
    };
    let after_at = &s[at + 1..];
    let (host_len, sep) = if after_at.starts_with('[') {
        match after_at.find("]:") {
            Some(i) => (i + 1, at + 1 + i + 1),
            None => return Ok(None),
        }
    } else {
        match after_at.find(':') {
            Some(i) => (i, at + 1 + i),
            None => return Ok(None),
        }
    };
    let user = &s[..at];
    let host = &after_at[..host_len];
    // `@` must come before the first colon, and nothing before the separator
    // may be a path.
    if s[..at].contains(':') || s[..sep].contains('/') {
        return Ok(None);
    }
    // `name@sha256:...` is a digest reference whatever follows it, never a host.
    if DIGEST_ALGOS.iter().any(|a| a.eq_ignore_ascii_case(host)) {
        return Ok(None);
    }
    let model = &s[sep + 1..];
    // `[host:22]` carries a port; an IPv6 literal has more than one colon.
    let (host, port) = match host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .and_then(|h| h.split_once(':'))
    {
        Some((h, p)) if !p.contains(':') && !h.is_empty() => (h.to_string(), parse_port(p)?),
        _ => (host.to_string(), None),
    };
    check_user(user)?;
    check_host(&host)?;
    check_model(model)?;
    Ok(Some(Remote {
        user: Some(user.to_string()),
        host,
        port,
        model: model.to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> Remote {
        parse(s)
            .unwrap()
            .unwrap_or_else(|| panic!("{s} is not a remote"))
    }

    fn parts(r: &Remote) -> (Option<&str>, &str, Option<u16>, &str) {
        (r.user.as_deref(), r.host.as_str(), r.port, r.model.as_str())
    }

    /// Every spelling that is a remote, and what it means.
    #[test]
    fn the_url_forms_table() {
        type Row<'a> = (&'a str, Option<&'a str>, &'a str, Option<u16>, &'a str);
        let rows: &[Row] = &[
            // scp-like: user@host:model
            (
                "alice@gpubox:gemma4",
                Some("alice"),
                "gpubox",
                None,
                "gemma4",
            ),
            (
                "alice@gpubox:gemma4:q4",
                Some("alice"),
                "gpubox",
                None,
                "gemma4:q4",
            ),
            ("alice@gpubox:", Some("alice"), "gpubox", None, ""),
            (
                "a.b@10.0.0.7:hf.co/owner/repo:Q4_K_M",
                Some("a.b"),
                "10.0.0.7",
                None,
                "hf.co/owner/repo:Q4_K_M",
            ),
            ("bob@[::1]:m", Some("bob"), "[::1]", None, "m"),
            (
                "bob@[2001:db8::1]:m:q4",
                Some("bob"),
                "[2001:db8::1]",
                None,
                "m:q4",
            ),
            ("bob@[myhost:123]:m", Some("bob"), "myhost", Some(123), "m"),
            (
                "alice@sha257:gemma4",
                Some("alice"),
                "sha257",
                None,
                "gemma4",
            ),
            // ssh://[user@]host[:port]/model
            (
                "ssh://alice@gpubox:2222/gemma4",
                Some("alice"),
                "gpubox",
                Some(2222),
                "gemma4",
            ),
            ("ssh://gpubox/gemma4:q4", None, "gpubox", None, "gemma4:q4"),
            ("ssh://gpubox", None, "gpubox", None, ""),
            ("ssh://gpubox/", None, "gpubox", None, ""),
            ("ssh://gpubox:/gemma4", None, "gpubox", None, "gemma4"),
            (
                "ssh://u@[2001:db8::1]:22/hf.co/o/r",
                Some("u"),
                "[2001:db8::1]",
                Some(22),
                "hf.co/o/r",
            ),
            ("ssh://[::1]/m", None, "[::1]", None, "m"),
            ("ssh://[::1]:2200/m", None, "[::1]", Some(2200), "m"),
            ("ssh://u@[::1]:/m", Some("u"), "[::1]", None, "m"),
            // percent escapes decode in the model, and in user and host once split
            (
                "ssh://gpubox/gemma4%3Aq4",
                None,
                "gpubox",
                None,
                "gemma4:q4",
            ),
            (
                "ssh://gpubox/owner%2Frepo",
                None,
                "gpubox",
                None,
                "owner/repo",
            ),
            (
                "ssh://al%69ce@gpu%62ox/m",
                Some("alice"),
                "gpubox",
                None,
                "m",
            ),
            ("ssh://gpubox/h%C3%A9", None, "gpubox", None, "h\u{e9}"),
        ];
        for (input, user, host, port, model) in rows {
            assert_eq!(parts(&ok(input)), (*user, *host, *port, *model), "{input}");
        }
        let zone = ok("bob@[fe80::1%eth0]:m");
        assert_eq!(
            (zone.host.as_str(), zone.model.as_str()),
            ("[fe80::1%eth0]", "m")
        );
    }

    #[test]
    fn the_destination_handed_to_ssh_has_no_brackets_and_messages_keep_them() {
        let r = ok("bob@[::1]:m");
        assert_eq!(r.destination(), "bob@::1");
        assert_eq!(r.display(), "bob@[::1]");
        let r = ok("ssh://[2001:db8::1]:22/m");
        assert_eq!(r.destination(), "2001:db8::1");
        assert_eq!(r.display(), "[2001:db8::1]:22");
        let r = ok("alice@gpubox:m");
        assert_eq!(
            (r.destination(), r.display()),
            ("alice@gpubox".into(), "alice@gpubox".into())
        );
    }

    /// Spellings that are not ssh remotes: registry references (with `@` and
    /// `:`), local paths that merely contain a colon, other schemes.
    #[test]
    fn not_remotes_table() {
        let d = format!("sha256:{}", "ab".repeat(32));
        let rows = [
            "gemma4",
            "gemma4:q4",
            "docker.io/ai/gemma4:latest",
            "localhost:5000/x",
            "localhost:5000/team/model:v1",
            "registry.example.com:5000/m",
            "127.0.0.1:5000/m@sha256:00",
            "host:5000/repo:tag",
            "hf.co/owner/repo",
            "owner/repo:Q4_K_M@main",
            "owner/repo@abc123",
            "hf.co/owner/repo:Q4_K_M@refs/pr/1",
            &format!("name@{d}"),
            &format!("docker.io/ai/name@{d}"),
            &format!("name:v1@{d}"),
            &format!("host:5000/repo@{d}"),
            &format!("name@sha512:{}", "0f".repeat(64)),
            "name@sha256:abc",
            "name@SHA256:abc",
            // a path with a slash before the colon is local, as in git
            "./u@h:m",
            "../u@h:m",
            "/models/some@dir:file.gguf",
            "dir/u@h:m",
            "foo/bar:baz",
            "[foo]bar/baz:qux",
            "u@[foo/bar]:baz",
            // drive letters and URLs of other schemes
            "C:\\models\\m.gguf",
            "C:\\models\\u@h:m",
            "C:/models/u@h:m",
            "file:///tmp/x@y:z",
            "http://u@h:80/m",
            "https://u@h/m",
            "s3://bucket/key@x:y",
            "hf://owner/repo",
            "git+ssh://u@h/m",
            // no @ before the first colon
            "host:model",
            "[::1]:model",
            "",
        ];
        for s in rows {
            assert_eq!(parse(s).unwrap(), None, "{s:?}");
        }
    }

    #[test]
    fn a_digest_algorithm_name_is_never_a_host() {
        // Even when the tail is not a digest: the registry gets to say it is invalid.
        assert_eq!(parse("name@sha256:gemma4").unwrap(), None);
        let r = ok("alice@sha256x:gemma4");
        assert_eq!(r.host, "sha256x");
    }

    /// Hostile inputs and what each must do. Rows marked `Err` are spelled like
    /// a remote and refused with an error; rows marked `None` are not remotes
    /// at all, so they can never reach ssh.
    #[test]
    fn hostile_inputs_table() {
        enum Want {
            Refused(&'static str),
            NotRemote,
        }
        use Want::{NotRemote, Refused};
        let rows: &[(&str, Want)] = &[
            // a host or user that ssh would read as an option
            ("u@-oProxyCommand=sh:m", Refused("starts with '-'")),
            ("-oProxyCommand=sh@h:m", Refused("starts with '-'")),
            ("-x@host:m", Refused("starts with '-'")),
            ("ssh://-oProxyCommand=sh/m", Refused("starts with '-'")),
            ("ssh://u@-host/m", Refused("starts with '-'")),
            ("ssh://-u@host/m", Refused("starts with '-'")),
            ("ssh://-/m", Refused("starts with '-'")),
            ("ssh://u@[-::1]/m", Refused("IPv6")),
            // the same hidden behind percent escapes
            ("ssh://%2DoProxyCommand=sh/m", Refused("starts with '-'")),
            ("ssh://%2dhost/m", Refused("starts with '-'")),
            ("ssh://%2Du@host/m", Refused("starts with '-'")),
            // newlines, whitespace and other control characters, raw and escaped
            (
                "u@host\n-oProxyCommand=sh:m",
                Refused("whitespace or a control"),
            ),
            ("u@ho st:m", Refused("whitespace or a control")),
            ("al ice@host:m", Refused("whitespace or a control")),
            ("al\tice@host:m", Refused("whitespace or a control")),
            (
                "ssh://host%0a-oProxyCommand=sh/m",
                Refused("whitespace or a control"),
            ),
            ("ssh://u%0a@host/m", Refused("whitespace or a control")),
            ("ssh://host%00/m", Refused("whitespace or a control")),
            ("ssh://host%20x/m", Refused("whitespace or a control")),
            ("ssh://host\n/m", Refused("whitespace or a control")),
            // shell and ssh metacharacters in a host or user
            ("alice@host;id:m", Refused("characters other than")),
            ("alice@$(id):m", Refused("characters other than")),
            ("alice@ho`id`st:m", Refused("characters other than")),
            ("alice@host|id:m", Refused("characters other than")),
            ("alice@host&id:m", Refused("characters other than")),
            ("alice@host'x:m", Refused("characters other than")),
            ("alice@host\"x:m", Refused("characters other than")),
            ("alice@host\\x:m", Refused("characters other than")),
            ("ssh://host$IFS/m", Refused("characters other than")),
            ("ssh://ho%3Bst/m", Refused("characters other than")),
            ("ssh://u%40v@host/m", Refused("characters other than")),
            ("ssh://u@v@host/m", Refused("characters other than")),
            // structure
            ("@host:m", Refused("empty user")),
            ("alice@:m", Refused("empty host")),
            ("ssh://u@/m", Refused("empty host")),
            ("ssh:///m", Refused("empty host")),
            ("ssh://", Refused("empty host")),
            ("alice@[::1:m", NotRemote),
            ("ssh://[::1/m", Refused("unterminated")),
            ("ssh://[::1]x/m", Refused("unexpected text")),
            ("ssh://[]/m", Refused("IPv6")),
            // ports
            ("ssh://h:0/m", Refused("port")),
            ("ssh://h:99999/m", Refused("port")),
            ("ssh://h:65536/m", Refused("port")),
            ("ssh://h:+22/m", Refused("port")),
            ("ssh://h:-22/m", Refused("port")),
            ("ssh://h:x/m", Refused("port")),
            ("ssh://h:22:23/m", Refused("port")),
            ("alice@[h:0]:m", Refused("port")),
            // the model name: dashes, whitespace, control characters, escapes, length
            ("u@h:-oProxyCommand=sh", Refused("starts with '-'")),
            ("ssh://h/-x", Refused("starts with '-'")),
            ("ssh://h/%2Dx", Refused("starts with '-'")),
            ("u@h:m\nx", Refused("control character")),
            ("u@h:m\0x", Refused("control character")),
            ("ssh://h/m%00x", Refused("control character")),
            ("ssh://h/m%0Ax", Refused("control character")),
            ("u@h:my model", Refused("whitespace")),
            ("ssh://h/m%20x", Refused("whitespace")),
            ("ssh://h/m%zz", Refused("percent escape")),
            ("ssh://h/m%4", Refused("percent escape")),
            ("ssh://h/m%ff", Refused("UTF-8")),
            // not remotes: they never start ssh
            ("alice@host", NotRemote),
            ("//u@h:m", NotRemote),
        ];
        for (input, want) in rows {
            match (parse(input), want) {
                (Err(e), Refused(needle)) => {
                    let e = format!("{e:#}");
                    assert!(e.contains(needle), "{input:?}: {e:?} lacks {needle:?}");
                }
                (Ok(None), NotRemote) => {}
                (got, _) => panic!(
                    "{input:?}: expected {}, got {got:?}",
                    match want {
                        Refused(n) => format!("an error about {n:?}"),
                        NotRemote => "not a remote".to_string(),
                    }
                ),
            }
        }
        let long_host = "h".repeat(MAX_WORD_LEN + 1);
        assert!(parse(&format!("u@{long_host}:m")).is_err());
        assert!(parse(&format!("ssh://{long_host}/m")).is_err());
    }

    #[test]
    fn long_names_are_refused() {
        let long = "a".repeat(MAX_NAME_LEN + 1);
        assert!(parse(&format!("u@h:{long}")).is_err());
        assert!(parse(&format!("u@h:{}", "a".repeat(MAX_NAME_LEN))).is_ok());
    }
}
