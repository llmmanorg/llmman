//! Torrent references: what a user types, and the one name a torrent is
//! stored under. Nothing here touches the network or the disk.
//!
//! | You type | It names |
//! |---|---|
//! | `magnet:?xt=urn:btih:<hash>[&dn=<name>][&tr=<tracker>]…` | a swarm |
//! | `torrent://<hash>[/<name>]` | a swarm, as [`canonical`] spells it |
//! | `https://host/path/model.torrent` | a metainfo file to fetch |
//! | `/absolute/path/model.torrent` | a metainfo file on this machine |
//! | `C:\dir\model.torrent`, `C:/dir/model.torrent` | the same, on Windows |
//!
//! A swarm is stored as `torrent://<40 lowercase hex>/<name>`: the info
//! hash says which torrent it is, `<name>` is the display name made safe
//! for a file name and cut to [`MAX_SLUG`] bytes. [`crate::shortnames::resolve`]
//! rewrites a magnet to that form, because the daemon looks a pulled model
//! up under the string `resolve` returned. A metainfo file is stored under
//! the URL or path it was given, like a local directory.
//!
//! The trackers and peer addresses of a magnet are not part of its name
//! (a name with a tracker passkey in it would be listed and logged). They
//! are remembered in memory for the pull that follows, see [`remember`].

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Mutex;

use anyhow::{bail, Result};

pub(crate) const SCHEME: &str = "torrent://";

/// The longest a magnet reference may be, in bytes.
const MAX_REFERENCE_LEN: usize = 16 * 1024;
/// Trackers and peers kept from one magnet; the rest are ignored.
const MAX_TRACKERS: usize = 32;
const MAX_PEERS: usize = 16;
const MAX_TRACKER_LEN: usize = 512;
/// Longest display name kept in a stored reference.
pub(crate) const MAX_SLUG: usize = 80;
/// How many swarms' hints are kept in memory.
const MAX_HINTS: usize = 64;

/// A BitTorrent v1 info hash (SHA-1 of the `info` dictionary).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct InfoHash(pub(crate) [u8; 20]);

impl InfoHash {
    pub(crate) fn hex(&self) -> String {
        hex::encode(self.0)
    }

    /// 40 hex digits or 32 base32 characters, either case.
    fn parse(text: &str) -> Result<Self> {
        let bytes = match text.len() {
            40 => hex::decode(text).ok(),
            32 => base32_decode(text),
            _ => None,
        };
        match bytes.and_then(|b| <[u8; 20]>::try_from(b).ok()) {
            Some(hash) => Ok(Self(hash)),
            None => bail!("the info hash must be 40 hex digits or 32 base32 characters"),
        }
    }
}

/// RFC 4648 base32 without padding, as old magnets spell a hash.
fn base32_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 5 / 8);
    let (mut buffer, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let value = match c.to_ascii_uppercase() {
            c @ b'A'..=b'Z' => c - b'A',
            c @ b'2'..=b'7' => c - b'2' + 26,
            _ => return None,
        };
        buffer = (buffer << 5) | u32::from(value);
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    (bits < 5 && buffer == 0).then_some(out)
}

/// What a magnet or `torrent://` reference says about a swarm.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Swarm {
    pub(crate) hash: InfoHash,
    /// The display name as given (`dn`), not yet made safe.
    pub(crate) name: Option<String>,
    pub(crate) trackers: Vec<String>,
    pub(crate) peers: Vec<SocketAddr>,
}

/// A metainfo (`.torrent`) file to read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Metainfo {
    Url(String),
    Path(String),
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Parsed {
    Swarm(Swarm),
    Metainfo(Metainfo),
}

fn strip_prefix_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let head = text.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &text[prefix.len()..])
}

fn is_magnet(reference: &str) -> bool {
    strip_prefix_ci(reference, "magnet:").is_some()
}

/// The part of a URL before any query or fragment.
fn url_path(rest: &str) -> &str {
    rest.split(['?', '#']).next().unwrap_or(rest)
}

fn ends_with_torrent(path: &str) -> bool {
    let (path, suffix) = (path.as_bytes(), ".torrent".as_bytes());
    path.len() >= suffix.len() && path[path.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

fn is_https_torrent(reference: &str) -> bool {
    strip_prefix_ci(reference, "https://").is_some_and(|rest| ends_with_torrent(url_path(rest)))
}

pub(crate) fn is_http_torrent(reference: &str) -> bool {
    strip_prefix_ci(reference, "http://").is_some_and(|rest| ends_with_torrent(url_path(rest)))
}

/// Whether `reference` is spelled as a torrent source, judged by its text
/// alone. An absolute path to a `.torrent` is a path first; see
/// [`is_metainfo_path`].
pub(crate) fn is_ref(reference: &str) -> bool {
    is_magnet(reference) || reference.starts_with(SCHEME) || is_https_torrent(reference)
}

/// `path` starts with a drive letter, a colon and a separator (`C:\dir`,
/// `C:/dir`).
fn is_windows_absolute(path: &str) -> bool {
    matches!(path.as_bytes(), [drive, b':', b'\\' | b'/', ..] if drive.is_ascii_alphabetic())
}

/// [`is_metainfo_path`] for a given kind of host: `windows` also takes a
/// drive-letter path, which on any other host is a relative name.
fn names_metainfo_path(reference: &str, windows: bool) -> bool {
    (reference.starts_with('/') || (windows && is_windows_absolute(reference)))
        && ends_with_torrent(reference)
}

/// Whether the absolute path `reference` is named like a metainfo file: on
/// Windows with a drive letter and either separator, on every host with a
/// leading `/`.
pub(crate) fn is_metainfo_path(reference: &str) -> bool {
    names_metainfo_path(reference, cfg!(windows))
}

/// The file name of the metainfo path `path`, without its `.torrent`.
fn metainfo_stem(path: &str, windows: bool) -> &str {
    let name = if windows {
        path.rsplit(['/', '\\']).next()
    } else {
        path.rsplit('/').next()
    };
    name.and_then(|f| f.strip_suffix(".torrent")).unwrap_or("")
}

/// [`metainfo_stem`] for this host.
pub(crate) fn metainfo_path_stem(path: &str) -> &str {
    metainfo_stem(path, cfg!(windows))
}

/// Parses `reference`. `Ok(None)` when it is not a torrent source.
pub(crate) fn parse(reference: &str) -> Result<Option<Parsed>> {
    if reference.len() > MAX_REFERENCE_LEN {
        bail!("the reference is longer than {MAX_REFERENCE_LEN} bytes");
    }
    if reference.chars().any(|c| c.is_control()) {
        bail!("the reference contains a control character");
    }
    if let Some(query) = strip_prefix_ci(reference, "magnet:") {
        return parse_magnet(query).map(|s| Some(Parsed::Swarm(s)));
    }
    if let Some(rest) = reference.strip_prefix(SCHEME) {
        return parse_scheme(rest).map(|s| Some(Parsed::Swarm(s)));
    }
    if is_http_torrent(reference) {
        bail!("a .torrent file is fetched over https only, not http");
    }
    if is_https_torrent(reference) {
        return Ok(Some(Parsed::Metainfo(Metainfo::Url(reference.to_string()))));
    }
    if is_metainfo_path(reference) {
        return Ok(Some(Parsed::Metainfo(Metainfo::Path(
            reference.to_string(),
        ))));
    }
    Ok(None)
}

fn parse_magnet(rest: &str) -> Result<Swarm> {
    let Some(query) = rest.strip_prefix('?') else {
        bail!("a magnet link is magnet:?xt=urn:btih:<info hash>");
    };
    let (mut v1, mut v2) = (None, false);
    let mut swarm = Swarm {
        hash: InfoHash([0; 20]),
        name: None,
        trackers: Vec::new(),
        peers: Vec::new(),
    };
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        match key.to_ascii_lowercase().as_str() {
            "xt" => {
                if let Some(hash) = strip_prefix_ci(&value, "urn:btih:") {
                    if v1.is_none() {
                        v1 = Some(InfoHash::parse(hash)?);
                    }
                } else if strip_prefix_ci(&value, "urn:btmh:").is_some() {
                    v2 = true;
                }
            }
            "dn" if swarm.name.is_none() && !value.is_empty() => {
                swarm.name = Some(value.into_owned());
            }
            "tr" if swarm.trackers.len() < MAX_TRACKERS => {
                if let Some(tracker) = tracker_url(&value) {
                    if !swarm.trackers.contains(&tracker) {
                        swarm.trackers.push(tracker);
                    }
                }
            }
            "x.pe" if swarm.peers.len() < MAX_PEERS => {
                if let Ok(peer) = SocketAddr::from_str(&value) {
                    if !swarm.peers.contains(&peer) {
                        swarm.peers.push(peer);
                    }
                }
            }
            _ => {}
        }
    }
    match v1 {
        Some(hash) => {
            swarm.hash = hash;
            Ok(swarm)
        }
        None if v2 => bail!(
            "this magnet link names a BitTorrent v2 info hash only (urn:btmh:), which llmman \
             cannot pull; use a link that also carries a v1 hash (urn:btih:)"
        ),
        None => bail!("this magnet link has no info hash (xt=urn:btih:<hash>)"),
    }
}

/// A tracker llmman will announce to: an `udp`, `http` or `https` URL.
fn tracker_url(value: &str) -> Option<String> {
    if value.len() > MAX_TRACKER_LEN {
        return None;
    }
    let url = url::Url::parse(value).ok()?;
    (matches!(url.scheme(), "udp" | "http" | "https") && url.has_host()).then(|| value.to_string())
}

fn parse_scheme(rest: &str) -> Result<Swarm> {
    let (hash, name) = match rest.split_once('/') {
        Some((hash, name)) => (hash, Some(name)),
        None => (rest, None),
    };
    if hash.contains(['?', '#', '@', ':']) || name.is_some_and(|n| n.contains(['?', '#'])) {
        bail!("a torrent reference is torrent://<info hash>[/<name>]");
    }
    Ok(Swarm {
        hash: InfoHash::parse(hash)?,
        name: name.filter(|n| !n.is_empty()).map(str::to_string),
        trackers: Vec::new(),
        peers: Vec::new(),
    })
}

/// `name` as a part of a stored reference: ASCII letters, digits, `.`, `_`
/// and `-` only, no leading or trailing `-` or `.`, at most [`MAX_SLUG`]
/// bytes. Empty when nothing is left.
pub(crate) fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_') {
            out.push(c);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.');
    trimmed
        .get(..trimmed.len().min(MAX_SLUG))
        .unwrap_or(trimmed)
        .trim_end_matches(['-', '.'])
        .to_string()
}

/// The name a swarm is stored and listed under.
pub(crate) fn canonical(swarm: &Swarm) -> String {
    let slug = swarm.name.as_deref().map(slug).unwrap_or_default();
    if slug.is_empty() {
        format!("{SCHEME}{}", swarm.hash.hex())
    } else {
        format!("{SCHEME}{}/{slug}", swarm.hash.hex())
    }
}

/// What `reference` becomes in [`crate::shortnames::resolve`]: a magnet or
/// `torrent://` reference in its [`canonical`] form, with the magnet's
/// trackers and peers [remembered](remember). `Ok(None)` for anything else
/// (a metainfo URL or path is kept as it is).
pub(crate) fn normalize(reference: &str) -> Result<Option<String>> {
    Ok(match parse(reference)? {
        Some(Parsed::Swarm(swarm)) => {
            remember(&swarm);
            Some(canonical(&swarm))
        }
        _ => None,
    })
}

/// A torrent's own name made fit for a message or a manifest: no control
/// characters, at most 128 characters.
pub(crate) fn clean_name(name: &str) -> String {
    name.chars().filter(|c| !c.is_control()).take(128).collect()
}

/// `reference` made fit for an error message or a log: no trackers, no
/// peers, bounded.
pub(crate) fn display(reference: &str) -> String {
    match parse(reference) {
        Ok(Some(Parsed::Swarm(swarm))) => canonical(&swarm),
        _ => {
            let shown: String = reference
                .chars()
                .filter(|c| !c.is_control())
                .take(120)
                .collect();
            match shown.find(['?', '#']) {
                Some(end) => format!("{}{}…", &shown[..end], &shown[end..=end]),
                None => shown,
            }
        }
    }
}

/// Why `reference`, which [`is_ref`] accepted by its text, cannot be used.
pub(crate) fn validate(reference: &str) -> Result<()> {
    parse(reference).map(drop)
}

static HINTS: Mutex<VecDeque<Swarm>> = Mutex::new(VecDeque::new());

/// Keeps the trackers and peers a magnet carried, for the pull of that
/// info hash that follows in this process. Bounded: the oldest swarm goes
/// first.
pub(crate) fn remember(swarm: &Swarm) {
    if swarm.trackers.is_empty() && swarm.peers.is_empty() {
        return;
    }
    let mut hints = HINTS.lock().unwrap_or_else(|e| e.into_inner());
    let index = hints.iter().position(|h| h.hash == swarm.hash);
    let mut entry = match index {
        Some(i) => hints.remove(i).expect("position is in range"),
        None => Swarm {
            name: None,
            trackers: Vec::new(),
            peers: Vec::new(),
            ..swarm.clone()
        },
    };
    for tracker in &swarm.trackers {
        if entry.trackers.len() < MAX_TRACKERS && !entry.trackers.contains(tracker) {
            entry.trackers.push(tracker.clone());
        }
    }
    for peer in &swarm.peers {
        if entry.peers.len() < MAX_PEERS && !entry.peers.contains(peer) {
            entry.peers.push(*peer);
        }
    }
    hints.push_back(entry);
    while hints.len() > MAX_HINTS {
        hints.pop_front();
    }
}

/// What a `run` or `launch` sends the daemon to pull `reference`: a
/// `torrent://` name becomes a magnet link again when this process
/// [remembers](remember) trackers or peers for it, since the daemon cannot
/// see them. Anything else is returned as it is.
pub(crate) fn pull_reference(reference: &str) -> String {
    let Ok(Some(Parsed::Swarm(swarm))) = parse(reference) else {
        return reference.to_string();
    };
    let swarm = with_hints(swarm);
    if swarm.trackers.is_empty() && swarm.peers.is_empty() {
        return reference.to_string();
    }
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    query.append_pair("xt", &format!("urn:btih:{}", swarm.hash.hex()));
    if let Some(name) = &swarm.name {
        query.append_pair("dn", name);
    }
    for tracker in &swarm.trackers {
        query.append_pair("tr", tracker);
    }
    for peer in &swarm.peers {
        query.append_pair("x.pe", &peer.to_string());
    }
    format!("magnet:?{}", query.finish())
}

/// `swarm` with the trackers and peers [remembered](remember) for its hash.
pub(crate) fn with_hints(mut swarm: Swarm) -> Swarm {
    let hints = HINTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hint) = hints.iter().find(|h| h.hash == swarm.hash) {
        for tracker in &hint.trackers {
            if swarm.trackers.len() < MAX_TRACKERS && !swarm.trackers.contains(tracker) {
                swarm.trackers.push(tracker.clone());
            }
        }
        for peer in &hint.peers {
            if swarm.peers.len() < MAX_PEERS && !swarm.peers.contains(peer) {
                swarm.peers.push(*peer);
            }
        }
    }
    swarm
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "0123456789abcdef0123456789abcdef01234567";

    fn swarm(reference: &str) -> Swarm {
        match parse(reference).unwrap() {
            Some(Parsed::Swarm(s)) => s,
            other => panic!("{reference}: {other:?}"),
        }
    }

    #[test]
    fn a_magnet_gives_the_hash_name_trackers_and_peers() {
        let s = swarm(&format!(
            "magnet:?xt=urn:btih:{HASH}&dn=Example+Model%202026&tr=udp%3A%2F%2Ftracker.example%3A1337%2Fannounce\
             &tr=udp%3A%2F%2Ftracker.example%3A1337%2Fannounce&tr=ftp%3A%2F%2Fno&x.pe=127.0.0.1:6881&x.pe=nope"
        ));
        assert_eq!(s.hash.hex(), HASH);
        assert_eq!(s.name.as_deref(), Some("Example Model 2026"));
        assert_eq!(s.trackers, ["udp://tracker.example:1337/announce"]);
        assert_eq!(s.peers, ["127.0.0.1:6881".parse::<SocketAddr>().unwrap()]);
        assert_eq!(
            canonical(&s),
            format!("torrent://{HASH}/Example-Model-2026")
        );
    }

    #[test]
    fn upper_case_hex_and_base32_name_the_same_hash() {
        let base32 = "AERUKZ4JVPG66AJDIVTYTK6N54ASGRLH";
        let upper = HASH.to_ascii_uppercase();
        for spelling in [HASH, upper.as_str(), base32] {
            let s = swarm(&format!("magnet:?xt=urn:btih:{spelling}"));
            assert_eq!(s.hash.hex(), HASH, "{spelling}");
        }
        assert_eq!(
            canonical(&swarm(&format!("MAGNET:?XT=URN:BTIH:{base32}"))),
            format!("torrent://{HASH}")
        );
    }

    #[test]
    fn a_hybrid_magnet_uses_its_v1_hash_and_a_v2_only_one_is_refused() {
        let v2 = format!("urn:btmh:1220{}", "ab".repeat(32));
        let hybrid = swarm(&format!("magnet:?xt={v2}&xt=urn:btih:{HASH}"));
        assert_eq!(hybrid.hash.hex(), HASH);
        let err = parse(&format!("magnet:?xt={v2}")).unwrap_err().to_string();
        assert!(err.contains("v2"), "{err}");
        assert!(parse("magnet:?dn=x")
            .unwrap_err()
            .to_string()
            .contains("no info hash"));
        assert!(parse("magnet:?xt=urn:btih:abc").is_err());
        assert!(parse(&format!("magnet:?xt=urn:btih:{}", "g".repeat(40))).is_err());
        assert!(parse("magnet:xt=urn:btih:abc").is_err());
    }

    #[test]
    fn the_scheme_form_round_trips_through_canonical() {
        let canonical_ref = format!("torrent://{HASH}/Example-Model-2026");
        let s = swarm(&canonical_ref);
        assert_eq!(canonical(&s), canonical_ref);
        assert_eq!(
            canonical(&swarm(&format!("torrent://{HASH}"))),
            format!("torrent://{HASH}")
        );
        assert!(parse(&format!("torrent://{HASH}?tr=x")).is_err());
        assert!(parse("torrent://nothash").is_err());
    }

    #[test]
    fn slug_keeps_a_file_name_safe_and_bounded() {
        assert_eq!(
            slug("Example Model (2026) [MXFP4]"),
            "Example-Model-2026-MXFP4"
        );
        assert_eq!(slug("../../etc/passwd"), "etc-passwd");
        assert_eq!(slug("..."), "");
        assert_eq!(slug("日本語"), "");
        assert_eq!(slug(&"a".repeat(500)).len(), MAX_SLUG);
        assert_eq!(slug("a b?c&d=e%2F"), "a-b-c-d-e-2F");
    }

    #[test]
    fn metainfo_references_are_https_urls_and_absolute_paths_only() {
        assert_eq!(
            parse("https://host.example/models/m.torrent?x=1").unwrap(),
            Some(Parsed::Metainfo(Metainfo::Url(
                "https://host.example/models/m.torrent?x=1".into()
            )))
        );
        assert_eq!(
            parse("/srv/models/M.TORRENT").unwrap(),
            Some(Parsed::Metainfo(Metainfo::Path(
                "/srv/models/M.TORRENT".into()
            )))
        );
        let err = parse("http://host.example/m.torrent")
            .unwrap_err()
            .to_string();
        assert!(err.contains("https"), "{err}");
        for other in [
            "https://host.example/model.gguf",
            "hf://owner/repo",
            "docker.io/ai/gemma4",
            "/srv/models/dir",
            "m.torrent",
        ] {
            assert_eq!(parse(other).unwrap(), None, "{other}");
            assert!(!is_ref(other), "{other}");
        }
        for torrent in [
            "magnet:?xt=urn:btih:abc",
            "torrent://x",
            "https://h/a.torrent",
        ] {
            assert!(is_ref(torrent), "{torrent}");
        }
    }

    #[test]
    fn control_characters_and_oversized_references_are_refused() {
        assert!(parse(&format!("magnet:?xt=urn:btih:{HASH}\n")).is_err());
        assert!(parse(&format!(
            "magnet:?xt=urn:btih:{HASH}&dn={}",
            "a".repeat(20_000)
        ))
        .is_err());
    }

    #[test]
    fn display_never_shows_trackers() {
        let shown = display(&format!(
            "magnet:?xt=urn:btih:{HASH}&dn=m&tr=https%3A%2F%2Ftracker.example%2Fannounce%3Fpasskey%3Dsecret"
        ));
        assert_eq!(shown, format!("torrent://{HASH}/m"));
        assert_eq!(
            display("https://h/a.torrent?token=secret"),
            "https://h/a.torrent?…"
        );
        assert_eq!(display("magnet:?dn=x&tr=secret"), "magnet:?…");
    }

    #[test]
    fn normalize_remembers_trackers_for_the_pull_and_leaves_other_references_alone() {
        let hash = "00112233445566778899aabbccddeeff00112233";
        let reference = format!(
            "magnet:?xt=urn:btih:{hash}&dn=remembered&tr=udp%3A%2F%2Ft.example%3A1%2Fannounce&x.pe=127.0.0.1:9"
        );
        assert_eq!(
            normalize(&reference).unwrap().as_deref(),
            Some(format!("torrent://{hash}/remembered").as_str())
        );
        let bare = swarm(&format!("torrent://{hash}/remembered"));
        assert!(bare.trackers.is_empty());
        let hinted = with_hints(bare);
        assert_eq!(hinted.trackers, ["udp://t.example:1/announce"]);
        assert_eq!(hinted.peers, ["127.0.0.1:9".parse::<SocketAddr>().unwrap()]);
        assert_eq!(normalize("hf://owner/repo").unwrap(), None);
        assert_eq!(normalize("/srv/m.torrent").unwrap(), None);
    }

    #[test]
    fn a_pull_sends_the_daemon_the_hints_this_process_holds() {
        let hash = "ffeeddccbbaa99887766554433221100ffeeddcc";
        let bare = format!("torrent://{hash}/pulled");
        assert_eq!(pull_reference(&bare), bare);
        normalize(&format!(
            "magnet:?xt=urn:btih:{hash}&dn=pulled&tr=udp%3A%2F%2Ft.example%3A1%2Fannounce&x.pe=127.0.0.1:9"
        ))
        .unwrap();
        let sent = pull_reference(&bare);
        let again = swarm(&sent);
        assert_eq!(canonical(&again), bare);
        assert_eq!(again.trackers, ["udp://t.example:1/announce"]);
        assert_eq!(again.peers, ["127.0.0.1:9".parse::<SocketAddr>().unwrap()]);
        assert_eq!(pull_reference("hf://owner/repo"), "hf://owner/repo");
    }

    #[test]
    fn a_metainfo_path_is_told_by_its_form_on_every_host() {
        for path in ["/srv/m.torrent", "/srv/M.TORRENT", "/m.torrent"] {
            for windows in [false, true] {
                assert!(names_metainfo_path(path, windows), "{path} {windows}");
            }
        }
        for path in [
            "C:\\Users\\me\\m.torrent",
            "c:/Users/me/m.torrent",
            "D:\\m.TORRENT",
            "Z:/m.torrent",
        ] {
            assert!(names_metainfo_path(path, true), "{path}");
            // not a path of this host: a relative name, as before
            assert!(!names_metainfo_path(path, false), "{path}");
        }
        for path in [
            "m.torrent",
            "dir/m.torrent",
            "dir\\m.torrent",
            "C:m.torrent",
            "C:\\models\\m",
            "C:\\models\\m.torrent.bak",
            "1:\\m.torrent",
            "\\\\server\\share\\m.torrent",
            "C:",
            "",
            "/\u{6a21}\u{578b}abc",
            "/\u{e9}1234567",
        ] {
            for windows in [false, true] {
                assert!(!names_metainfo_path(path, windows), "{path} {windows}");
            }
        }
    }

    #[test]
    fn a_metainfo_path_gives_its_file_name_with_the_hosts_separators() {
        assert_eq!(metainfo_stem("/srv/models/m.torrent", false), "m");
        assert_eq!(metainfo_stem("/srv/models/m.torrent", true), "m");
        assert_eq!(metainfo_stem("C:/srv/m.torrent", true), "m");
        assert_eq!(metainfo_stem("C:\\srv\\m.torrent", true), "m");
        assert_eq!(metainfo_stem("C:\\srv/models\\m.torrent", true), "m");
        // a backslash is an ordinary character in a Unix file name
        assert_eq!(metainfo_stem("/srv/a\\b.torrent", false), "a\\b");
        assert_eq!(metainfo_stem("/srv/a\\b.torrent", true), "b");
    }
}
