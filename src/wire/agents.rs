//! Which coding agent sent a request, and the conversation it belongs to, read
//! from the request's headers.
//!
//! [`identify`] names the one [`Agent`] whose session id a request carries.
//! [`Agent::matches`] says whether a request claims to come from an agent, with
//! or without a session id, and [`Agent::session`] reads one agent's id.
//!
//! An id is usable when its header appears exactly once and is visible ASCII
//! text that, trimmed, is not empty, has no comma and is at most
//! [`MAX_SESSION_BYTES`] long. Anything else is no identity, never an error.
//!
//! # An id proves nothing
//!
//! Every header here is the client's own claim. It authenticates nobody: any
//! client can send any id, another's included. Scope an id to an
//! authenticated caller before using it as a key, and do not log it as it is.
//!
//! ```
//! use http::HeaderMap;
//! use llmman::wire::agents::{identify, Agent};
//! use llmman::wire::Dialect;
//!
//! let mut headers = HeaderMap::new();
//! headers.insert("originator", "codex_cli_rs".parse().unwrap());
//! headers.insert("session-id", "0199-a1".parse().unwrap());
//!
//! let session = identify(&headers, Some(Dialect::Responses)).unwrap();
//! assert_eq!(session.agent, Agent::Codex);
//! // `caller` is whoever the program itself authenticated.
//! let caller = "team-7";
//! let key = (caller, session.agent, session.id);
//! assert_eq!(key, ("team-7", Agent::Codex, "0199-a1"));
//! ```

use http::{HeaderMap, HeaderValue};

use super::Dialect;

/// The longest usable session id, in bytes, once trimmed.
pub const MAX_SESSION_BYTES: usize = 128;

pub(crate) const CLAUDE_CODE_SESSION_HEADER: &str = "x-claude-code-session-id";
/// OpenCode's Go gateway routes a conversation by it.
pub(crate) const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";
pub(crate) const SESSION_AFFINITY_HEADER: &str = "x-session-affinity";
pub(crate) const CODEX_SESSION_HEADER: &str = "session-id";
const SESSION_ID_HEADER: &str = "x-session-id";
const ORIGINATOR_HEADER: &str = "originator";
const USER_AGENT_HEADER: &str = "user-agent";
const OPENCODE_PRODUCT: &str = "opencode/";

/// The `originator`s of Codex's own clients. One that starts with
/// [`CODEX_ORIGINATOR_PREFIX`] is Codex too.
const CODEX_ORIGINATORS: [&str; 7] = [
    "codex_cli_rs",
    "codex_exec",
    "codex-tui",
    "codex_vscode",
    "codex_atlas",
    "codex_chatgpt_desktop",
    "codex_sdk_ts",
];
const CODEX_ORIGINATOR_PREFIX: &str = "Codex ";

/// A coding agent known by the headers it sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Agent {
    /// Codex: a known `originator`; its session is `session-id`.
    Codex,
    /// Claude Code: `x-claude-code-session-id` is both marker and session.
    ClaudeCode,
    /// OpenCode: an `opencode/` user agent, or equal `x-session-affinity` and
    /// `x-session-id`; its session is `x-session-affinity` or, with the user
    /// agent, `x-opencode-session`. Two that differ are no session.
    OpenCode,
    /// Pi: a `pi/` user agent; its session is `x-session-affinity`, on chat
    /// completions alone.
    Pi,
}

impl Agent {
    /// Every agent. A later version may know more.
    pub const ALL: &'static [Self] = &[Self::Codex, Self::ClaudeCode, Self::OpenCode, Self::Pi];

    /// A stable name, for logs and configuration.
    pub fn name(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::ClaudeCode => "claude_code",
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
        }
    }

    /// The names, in lower case, of the headers this agent's rules read: for
    /// documentation and logs. Their values may hold a session id.
    pub fn headers(self) -> &'static [&'static str] {
        match self {
            Self::Codex => &[ORIGINATOR_HEADER, CODEX_SESSION_HEADER],
            Self::ClaudeCode => &[CLAUDE_CODE_SESSION_HEADER],
            Self::OpenCode => &[
                USER_AGENT_HEADER,
                OPENCODE_SESSION_HEADER,
                SESSION_AFFINITY_HEADER,
                SESSION_ID_HEADER,
            ],
            Self::Pi => &[USER_AGENT_HEADER, SESSION_AFFINITY_HEADER],
        }
    }

    /// Whether the request claims to come from this agent, with or without a
    /// usable session id. More than one agent can match a request.
    pub fn matches(self, headers: &HeaderMap) -> bool {
        match self {
            Self::Codex => single(headers, ORIGINATOR_HEADER).is_some_and(|sent| {
                sent.as_bytes()
                    .starts_with(CODEX_ORIGINATOR_PREFIX.as_bytes())
                    || CODEX_ORIGINATORS.iter().any(|o| sent == o)
            }),
            Self::ClaudeCode => usable(headers, CLAUDE_CODE_SESSION_HEADER).is_some(),
            Self::OpenCode => {
                user_agent_starts(headers, OPENCODE_PRODUCT)
                    || usable(headers, SESSION_AFFINITY_HEADER)
                        .is_some_and(|id| usable(headers, SESSION_ID_HEADER) == Some(id))
            }
            Self::Pi => user_agent_starts(headers, "pi/"),
        }
    }

    /// This agent's session id, when the request [matches](Self::matches) it
    /// and carries a usable one. It is the client's claim: see the
    /// [module](self).
    ///
    /// `dialect` is the API the request came in on. Pass `None` for one that
    /// has no [`Dialect`], such as legacy Completions, embeddings or a model
    /// listing. [`Dialect::OpenAi`] here means chat completions alone, so the
    /// wider [`Dialect::of_route`] is not the value to pass.
    pub fn session(self, headers: &HeaderMap, dialect: Option<Dialect>) -> Option<&str> {
        if !self.matches(headers) {
            return None;
        }
        match self {
            Self::Codex => usable(headers, CODEX_SESSION_HEADER),
            Self::ClaudeCode => usable(headers, CLAUDE_CODE_SESSION_HEADER),
            Self::OpenCode => {
                let affinity = usable(headers, SESSION_AFFINITY_HEADER);
                // Other programs send this header too.
                let own = user_agent_starts(headers, OPENCODE_PRODUCT)
                    .then(|| usable(headers, OPENCODE_SESSION_HEADER))
                    .flatten();
                match (own, affinity) {
                    (Some(a), Some(b)) if a != b => None,
                    _ => own.or(affinity),
                }
            }
            Self::Pi if dialect == Some(Dialect::OpenAi) => {
                usable(headers, SESSION_AFFINITY_HEADER)
            }
            Self::Pi => None,
        }
    }
}

/// The agent that sent a request and the session id it gave. `Debug` leaves
/// the id out.
#[derive(Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AgentSession<'a> {
    /// The agent the request claims to come from.
    pub agent: Agent,
    /// The client's own name for the conversation, trimmed. It authenticates
    /// nobody, is a key only together with an authenticated caller, and is not
    /// to be logged as it is.
    pub id: &'a str,
}

impl std::fmt::Debug for AgentSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentSession")
            .field("agent", &self.agent)
            .field("id", &"<redacted>")
            .finish()
    }
}

/// The one agent with a usable session id in `headers`, and that id. `dialect`
/// is as in [`Agent::session`].
///
/// `None` when no agent has one and, rather than a guess, when several do. An
/// agent that matches without a usable id does not void another's, except
/// that a `pi/` user agent beside OpenCode's equal pair of headers is
/// ambiguous in every dialect.
pub fn identify(headers: &HeaderMap, dialect: Option<Dialect>) -> Option<AgentSession<'_>> {
    let mut found = Agent::ALL.iter().filter_map(|&agent| {
        let id = agent.session(headers, dialect)?;
        Some(AgentSession { agent, id })
    });
    let session = found.next()?;
    if found.next().is_some() {
        return None;
    }
    // Both read `x-session-affinity`, so the id does not say whose it is.
    if session.agent == Agent::OpenCode && Agent::Pi.matches(headers) {
        return None;
    }
    Some(session)
}

/// The value of a header that appears exactly once.
fn single<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a HeaderValue> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

fn user_agent_starts(headers: &HeaderMap, product: &str) -> bool {
    single(headers, USER_AGENT_HEADER)
        .is_some_and(|sent| sent.as_bytes().starts_with(product.as_bytes()))
}

/// A header's value as a session id, if it is usable: see the [module](self).
fn usable<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let id = single(headers, name)?.to_str().ok()?.trim();
    // `to_str` lets a tab through.
    let refused = id.is_empty() || id.len() > MAX_SESSION_BYTES || id.contains([',', '\t']);
    (!refused).then_some(id)
}

#[cfg(test)]
mod tests {
    use http::HeaderName;

    use super::*;

    type Sent<'a, V = &'a str> = &'a [(&'a str, V)];

    const CHAT: Option<Dialect> = Some(Dialect::OpenAi);
    const RESPONSES: Option<Dialect> = Some(Dialect::Responses);
    /// Every kind of request, the one in no dialect included.
    const KINDS: [Option<Dialect>; 6] = [
        None,
        CHAT,
        RESPONSES,
        Some(Dialect::Anthropic),
        Some(Dialect::Gemini),
        Some(Dialect::Ollama),
    ];

    const CLAUDE: (&str, &str) = (CLAUDE_CODE_SESSION_HEADER, "cc");
    const CODEX: [(&str, &str); 2] = [("originator", "codex_exec"), ("session-id", "cx")];
    const OPENCODE: [(&str, &str); 2] = [
        ("user-agent", "opencode/1.19.6"),
        ("x-session-affinity", "oc"),
    ];
    const OPENCODE_OWN: [(&str, &str); 2] = [OPENCODE[0], ("x-opencode-session", "oc")];
    const PAIR: [(&str, &str); 2] = [("x-session-affinity", "oc"), ("x-session-id", "oc")];
    const PI: [(&str, &str); 2] = [("user-agent", "pi/1.12.0"), ("x-session-affinity", "pi")];

    fn map<V: AsRef<[u8]>>(sent: &[(&str, V)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in sent {
            headers.append(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_bytes(value.as_ref()).unwrap(),
            );
        }
        headers
    }

    fn found(headers: &HeaderMap, dialect: Option<Dialect>) -> Option<(Agent, &str)> {
        identify(headers, dialect).map(|s| (s.agent, s.id))
    }

    #[test]
    fn names_and_headers_are_stable() {
        let listed: Vec<_> = Agent::ALL.iter().map(|a| (a.name(), a.headers())).collect();
        let expected: [(&str, &[&str]); 4] = [
            ("codex", &["originator", "session-id"]),
            ("claude_code", &["x-claude-code-session-id"]),
            (
                "opencode",
                &[
                    "user-agent",
                    "x-opencode-session",
                    "x-session-affinity",
                    "x-session-id",
                ],
            ),
            ("pi", &["user-agent", "x-session-affinity"]),
        ];
        assert_eq!(listed, expected);
    }

    /// Which agents each request claims to be, with no session id needed.
    #[test]
    fn an_agent_is_known_by_its_marker() {
        use Agent::*;
        let table: &[(Sent, &[Agent])] = &[
            (&[], &[]),
            (&[("originator", "codex_cli_rs")], &[Codex]),
            (&[("originator", "codex_exec")], &[Codex]),
            (&[("originator", "codex-tui")], &[Codex]),
            (&[("originator", "codex_vscode")], &[Codex]),
            (&[("originator", "codex_atlas")], &[Codex]),
            (&[("originator", "codex_chatgpt_desktop")], &[Codex]),
            (&[("originator", "codex_sdk_ts")], &[Codex]),
            (&[("originator", "Codex Desktop")], &[Codex]),
            (&[("originator", "Codex ")], &[Codex]),
            (&[("originator", "Codex")], &[]),
            (&[("originator", "codex desktop")], &[]),
            (&[("originator", "CODEX Desktop")], &[]),
            (&[("originator", "Codex_cli_rs")], &[]),
            (&[("originator", "CODEX_EXEC")], &[]),
            (&[("originator", "codex_future")], &[]),
            (&[("originator", "codex_cli_rs2")], &[]),
            (&[("originator", "my codex_cli_rs")], &[]),
            (&[("originator", " codex_cli_rs")], &[]),
            (&[("originator", "")], &[]),
            (&[("originator", "llmman")], &[]),
            (
                &[("originator", "codex_exec"), ("originator", "codex_exec")],
                &[],
            ),
            (&[("user-agent", "codex_cli_rs/0.180.0")], &[]),
            (&[("session-id", "s")], &[]),
            (&[CLAUDE], &[ClaudeCode]),
            (&[(CLAUDE.0, " ")], &[]),
            (&[CLAUDE, CLAUDE], &[]),
            (&[("user-agent", "claude-cli/2.1.0")], &[]),
            (&[("user-agent", "opencode/1.19.6")], &[OpenCode]),
            (&[("user-agent", "opencode")], &[]),
            (&[("user-agent", "OpenCode/1.19.6")], &[]),
            (&[("user-agent", "x opencode/1.19.6")], &[]),
            (
                &[
                    ("user-agent", "opencode/1.19.6"),
                    ("user-agent", "opencode/1.19.6"),
                ],
                &[],
            ),
            (&PAIR, &[OpenCode]),
            (&[PAIR[0]], &[]),
            (&[PAIR[1]], &[]),
            (&[("x-session-affinity", "a"), ("x-session-id", "b")], &[]),
            (&[("x-session-affinity", ""), ("x-session-id", "")], &[]),
            (
                &[("x-session-affinity", "a,b"), ("x-session-id", "a,b")],
                &[],
            ),
            (&[PAIR[0], PAIR[1], PAIR[1]], &[]),
            (&[PAIR[0], PAIR[0], PAIR[1]], &[]),
            (&[("x-opencode-session", "s")], &[]),
            (&[("user-agent", "pi/1.12.0")], &[Pi]),
            (&[("user-agent", "pi")], &[]),
            (&[("user-agent", "Pi/1.12.0")], &[]),
            (&[("user-agent", "api/1.0")], &[]),
            (
                &[("user-agent", "pi/1.12.0"), ("user-agent", "opencode/1")],
                &[],
            ),
            (&[PI[0], PAIR[0], PAIR[1]], &[OpenCode, Pi]),
            (
                &[CODEX[0], CLAUDE, ("user-agent", "pi/1")],
                &[Codex, ClaudeCode, Pi],
            ),
        ];
        for (sent, expected) in table {
            let headers = map(sent);
            let matched: Vec<Agent> = Agent::ALL
                .iter()
                .copied()
                .filter(|a| a.matches(&headers))
                .collect();
            assert_eq!(&matched, expected, "{sent:?}");
            for agent in Agent::ALL.iter().filter(|a| !matched.contains(a)) {
                for kind in KINDS {
                    assert_eq!(agent.session(&headers, kind), None, "{agent:?} {sent:?}");
                }
            }
        }
    }

    #[test]
    fn a_marker_need_not_be_text() {
        let codex = map(&[("originator", b"Codex \xff")]);
        assert!(Agent::Codex.matches(&codex));
        let pi = map(&[("user-agent", b"pi/1 (\xe9)")]);
        assert!(Agent::Pi.matches(&pi));
        let other = map(&[("originator", b"codex_exec\xff")]);
        assert!(!Agent::Codex.matches(&other));
    }

    /// Each agent alone, in every kind of request.
    #[test]
    fn one_agents_session_is_found_in_the_dialects_it_speaks() {
        for kind in KINDS {
            let pi = (kind == CHAT).then_some((Agent::Pi, "pi"));
            let table: [(Sent, _); 9] = [
                (&CODEX, Some((Agent::Codex, "cx"))),
                (&[CLAUDE], Some((Agent::ClaudeCode, "cc"))),
                (&OPENCODE, Some((Agent::OpenCode, "oc"))),
                (&OPENCODE_OWN, Some((Agent::OpenCode, "oc"))),
                (&OPENCODE_OWN[1..], None),
                (&PAIR, Some((Agent::OpenCode, "oc"))),
                (&PI, pi),
                (&CODEX[..1], None),
                (&PI[..1], None),
            ];
            for (sent, expected) in table {
                assert_eq!(found(&map(sent), kind), expected, "{kind:?} {sent:?}");
            }
        }
    }

    /// The same rule for an id holds for every agent.
    #[test]
    fn an_id_is_usable_or_no_identity() {
        let longest = "a".repeat(MAX_SESSION_BYTES);
        let too_long = "a".repeat(MAX_SESSION_BYTES + 1);
        let padded = format!("  {longest}\t");
        let table: &[(&[&[u8]], Option<&str>)] = &[
            (&[b"s-1"], Some("s-1")),
            (&[b" s-1\t"], Some("s-1")),
            (&[b"s 1"], Some("s 1")),
            (&[longest.as_bytes()], Some(&longest)),
            (&[padded.as_bytes()], Some(&longest)),
            (&[too_long.as_bytes()], None),
            (&[], None),
            (&[b""], None),
            (&[b" \t "], None),
            (&[b"a,b"], None),
            (&[b","], None),
            (&[b"s-1", b"s-1"], None),
            (&[b"s-1", b"s-2"], None),
            (&[b"s-1", b""], None),
            (&[b"s\t1"], None),
            (&["s-é".as_bytes()], None),
            (&["\u{a0}s-1".as_bytes()], None),
            (&[b"s\xff"], None),
        ];
        let agents: [(Agent, Sent<&[u8]>, &str); 5] = [
            (
                Agent::Codex,
                &[("originator", b"codex_cli_rs")],
                "session-id",
            ),
            (Agent::ClaudeCode, &[], CLAUDE.0),
            (
                Agent::OpenCode,
                &[("user-agent", b"opencode/1")],
                "x-session-affinity",
            ),
            (
                Agent::OpenCode,
                &[("user-agent", b"opencode/1")],
                "x-opencode-session",
            ),
            (Agent::Pi, &[("user-agent", b"pi/1")], "x-session-affinity"),
        ];
        for (agent, marker, name) in agents {
            for (values, expected) in table {
                let mut sent = marker.to_vec();
                sent.extend(values.iter().map(|v| (name, *v)));
                let headers = map(&sent);
                assert_eq!(agent.session(&headers, CHAT), *expected, "{sent:?}");
                let both = expected.map(|id| (agent, id));
                assert_eq!(found(&headers, CHAT), both, "{sent:?}");
            }
        }
    }

    #[test]
    fn opencodes_pair_is_compared_trimmed_and_its_user_agent_needs_no_pair() {
        let pair = map(&[("x-session-affinity", " s "), ("x-session-id", "s")]);
        assert_eq!(found(&pair, None), Some((Agent::OpenCode, "s")));
        let named = map(&[OPENCODE[0], OPENCODE[1], ("x-session-id", "other")]);
        assert_eq!(found(&named, None), Some((Agent::OpenCode, "oc")));
        let id_alone = map(&[OPENCODE[0], ("x-session-id", "s")]);
        assert_eq!(found(&id_alone, None), None);
    }

    /// With its user agent OpenCode names the session in either header.
    #[test]
    fn opencodes_two_headers_must_not_disagree() {
        let (agent, own) = (OPENCODE[0], "x-opencode-session");
        let affinity = "x-session-affinity";
        let (a, b) = (Some((Agent::OpenCode, "a")), Some((Agent::OpenCode, "b")));
        let table: [(Sent, _); 11] = [
            (&[agent, (own, "a"), (affinity, "a")], a),
            (&[agent, (own, " a "), (affinity, "a")], a),
            (
                &[agent, (own, "a"), (affinity, "a"), ("x-session-id", "a")],
                a,
            ),
            (&[agent, (own, "a"), (affinity, "b")], None),
            (
                &[agent, (own, "a"), (affinity, "b"), ("x-session-id", "b")],
                None,
            ),
            // An unusable one is as good as absent.
            (&[agent, (own, "a,b"), (affinity, "b")], b),
            (&[agent, (own, "a"), (own, "a"), (affinity, "b")], b),
            (&[agent, (own, "a"), (affinity, "")], a),
            (&[agent, (own, ""), (affinity, "a,b")], None),
            // Without the user agent the pair alone counts.
            (&[(own, "a"), (affinity, "a")], None),
            (&[(own, "a"), (affinity, "b"), ("x-session-id", "b")], b),
        ];
        for (sent, expected) in table {
            for kind in KINDS {
                assert_eq!(found(&map(sent), kind), expected, "{kind:?} {sent:?}");
            }
        }
    }

    /// Two agents with a usable session each, in every pair that can occur.
    #[test]
    fn two_sessions_are_not_guessed_between() {
        let table: [&[Sent]; 11] = [
            &[&CODEX, &[CLAUDE]],
            &[&CODEX, &OPENCODE],
            &[&CODEX, &OPENCODE_OWN],
            &[&CODEX, &PAIR],
            &[&CODEX, &PI],
            &[&[CLAUDE], &OPENCODE],
            &[&[CLAUDE], &OPENCODE_OWN],
            &[&[CLAUDE], &PAIR],
            &[&[CLAUDE], &PI],
            &[&[PI[0]], &PAIR],
            &[&CODEX, &[CLAUDE], &OPENCODE],
        ];
        for parts in table {
            let headers = map(&parts.concat());
            assert_eq!(identify(&headers, CHAT), None, "{parts:?}");
        }
    }

    /// Pi has no session outside chat completions, and OpenCode's pair is
    /// still not OpenCode's for certain.
    #[test]
    fn a_pi_user_agent_with_opencodes_pair_is_ambiguous_in_every_dialect() {
        let headers = map(&[PI[0], PAIR[0], PAIR[1]]);
        for kind in KINDS {
            assert_eq!(identify(&headers, kind), None, "{kind:?}");
        }
        let unequal = map(&[PI[0], PI[1], ("x-session-id", "other")]);
        assert_eq!(found(&unequal, CHAT), Some((Agent::Pi, "pi")));
        assert_eq!(found(&unequal, RESPONSES), None);
    }

    #[test]
    fn an_agent_without_a_usable_session_does_not_void_anothers() {
        let codex = Some((Agent::Codex, "cx"));
        let claude = Some((Agent::ClaudeCode, "cc"));
        let table: [(Sent, _, _); 10] = [
            (&[CODEX[0], CLAUDE], CHAT, claude),
            (&[CODEX[0], ("session-id", "a,b"), CLAUDE], CHAT, claude),
            (&[OPENCODE[0], CLAUDE], CHAT, claude),
            (&[PI[0], PI[1], CLAUDE], RESPONSES, claude),
            (
                &[OPENCODE[0], ("x-opencode-session", ""), CLAUDE],
                CHAT,
                claude,
            ),
            (&[CODEX[0], CODEX[1], (CLAUDE.0, "")], CHAT, codex),
            (&[CODEX[0], CODEX[1], PI[0], PI[1]], RESPONSES, codex),
            // Another agent's headers, without its marker, say nothing.
            (&[CODEX[0], CODEX[1], PAIR[0]], CHAT, codex),
            (&[CODEX[0], CODEX[1], OPENCODE_OWN[1]], CHAT, codex),
            (&[CLAUDE, ("session-id", "stray")], CHAT, claude),
        ];
        for (sent, kind, expected) in table {
            assert_eq!(found(&map(sent), kind), expected, "{sent:?}");
        }
    }

    #[test]
    fn debug_leaves_the_id_out() {
        let headers = map(&[(CLAUDE.0, "secret-id")]);
        let shown = format!("{:?}", identify(&headers, None).unwrap());
        assert!(
            shown.contains("ClaudeCode") && !shown.contains("secret-id"),
            "{shown}"
        );
    }
}
