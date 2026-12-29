//! What an agent benchmark replays: multi-turn sessions whose every request
//! repeats the whole history, built in ([`Synthetic`]) or recorded
//! ([`read_sessions`]).

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::Rng;

/// One agent session: the messages of its last request, so every earlier
/// request is a prefix of them, and the tools it offered.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Session {
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Vec<Value>,
    /// An Anthropic request's, which this format has as a message.
    #[serde(default, rename = "system")]
    foreign_system: Option<Value>,
}

impl Session {
    pub fn new(messages: Vec<Value>, tools: Vec<Value>) -> Self {
        Self {
            messages,
            tools,
            foreign_system: None,
        }
    }

    /// How many messages each request sends: up to every assistant turn that
    /// answered something, and all of them when the last is still unanswered.
    pub fn turns(&self) -> Vec<usize> {
        let role = |i: usize| self.messages[i]["role"].as_str().unwrap_or_default();
        let Some(first) = (0..self.messages.len())
            .find(|&i| !matches!(role(i), "system" | "developer" | "assistant"))
        else {
            return Vec::new();
        };
        (first + 1..=self.messages.len())
            .filter(|&end| {
                role(end - 1) != "assistant"
                    && (end == self.messages.len() || role(end) == "assistant")
            })
            .collect()
    }

    /// Puts `tag` in front of message `index`, so no prompt cached before it
    /// matches from there on.
    fn mark(&mut self, index: usize, tag: &str) {
        prepend(&mut self.messages[index]["content"], tag);
    }

    /// Marks the start of the prompt. Chat templates differ in whether the
    /// tools or the system message come first, so both get the tag.
    fn mark_start(&mut self, tag: &str) {
        self.mark(0, tag);
        let function = self.tools.first_mut().and_then(|t| t.get_mut("function"));
        if let Some(function) = function.filter(|f| f.is_object()) {
            prepend(&mut function["description"], tag);
        }
    }
}

fn prepend(content: &mut Value, tag: &str) {
    match content {
        Value::Array(parts) => parts.insert(0, json!({"type": "text", "text": tag})),
        Value::String(text) => text.insert_str(0, &format!("{tag}\n")),
        _ => *content = tag.into(),
    }
}

/// Sessions from a file of OpenAI chat-completions request bodies, one per
/// session (JSON Lines, or any run of JSON objects): the last request an
/// agent sent holds its whole session. Fields but `messages` and `tools` are
/// ignored.
pub fn read_sessions(path: &Path) -> anyhow::Result<Vec<Session>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read sessions from {}", path.display()))?;
    let sessions = parse_sessions(&text)
        .with_context(|| format!("{}: not a sessions file", path.display()))?;
    if sessions.is_empty() {
        anyhow::bail!("{} holds no sessions", path.display());
    }
    Ok(sessions)
}

fn parse_sessions(text: &str) -> anyhow::Result<Vec<Session>> {
    let mut sessions = Vec::new();
    for session in serde_json::Deserializer::from_str(text).into_iter::<Session>() {
        let number = sessions.len() + 1;
        let session = session.with_context(|| format!("session {number}"))?;
        if session.foreign_system.is_some() {
            anyhow::bail!(
                "session {number} is an Anthropic Messages request; \
                 only OpenAI chat-completions requests are read"
            );
        }
        if !session.messages.iter().all(|m| m["role"].is_string()) {
            anyhow::bail!("session {number} has a message without a role");
        }
        if session.turns().is_empty() {
            anyhow::bail!("session {number} has no user message to answer");
        }
        sessions.push(session);
    }
    Ok(sessions)
}

/// The built-in coding-agent workload. The same values give the same bytes
/// on every machine. Token counts are targets: the real ones are the
/// server's to say.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Synthetic {
    pub seed: u64,
    /// Requests per session.
    pub turns: usize,
    /// The system prompt and tool definitions every session shares.
    pub system_tokens: usize,
    /// One tool result, on average.
    pub tool_tokens: usize,
}

impl Default for Synthetic {
    fn default() -> Self {
        Self {
            seed: 0,
            turns: 8,
            system_tokens: 4000,
            tool_tokens: 800,
        }
    }
}

/// Bytes per token of the system prompt and of the tool results, about what
/// Qwen's tokenizer makes of them.
const PROSE_BYTES_PER_TOKEN: usize = 4;
const CODE_BYTES_PER_TOKEN: usize = 3;

const NOUNS: &[&str] = &[
    "account", "batch", "buffer", "cache", "client", "config", "cursor", "digest", "event",
    "filter", "frame", "handle", "index", "invoice", "job", "journal", "layout", "ledger", "limit",
    "manifest", "metric", "node", "order", "packet", "parser", "payload", "policy", "queue",
    "record", "region", "report", "request", "route", "schema", "session", "shard", "snapshot",
    "stream", "table", "token", "topic", "trace", "upload", "worker",
];

const VERBS: &[&str] = &[
    "apply", "build", "check", "claim", "close", "commit", "decode", "drain", "encode", "expire",
    "fetch", "flush", "group", "insert", "load", "lock", "merge", "open", "parse", "prune",
    "publish", "read", "refresh", "release", "render", "replay", "resolve", "retry", "rotate",
    "scan", "send", "split", "store", "sync", "track", "update", "verify", "write",
];

impl Synthetic {
    /// `count` sessions with one system prompt and tool list in common, and a
    /// task and tool results of their own.
    pub fn sessions(&self, count: usize) -> Vec<Session> {
        let tools = tools();
        let tools_bytes = serde_json::to_string(&tools).map_or(0, |t| t.len());
        let system = self.system_prompt(tools_bytes);
        (0..count)
            .map(|i| self.session(i as u64, &system, tools.clone()))
            .collect()
    }

    fn system_prompt(&self, tools_bytes: usize) -> String {
        let mut text = Text::new(self.seed, 0);
        let mut out = String::from(
            "You are a coding agent working in the user's repository. Read the code before you \
             change it, make the smallest change that solves the task, run the tests, and keep \
             your answers short. Call one tool at a time and wait for its result.\n\n\
             # Project rules\n",
        );
        while out.len() + tools_bytes < self.system_tokens * PROSE_BYTES_PER_TOKEN {
            text.rule(&mut out);
        }
        out
    }

    fn session(&self, index: u64, system: &str, tools: Vec<Value>) -> Session {
        let mut text = Text::new(self.seed, index + 1);
        let mut messages = vec![
            json!({"role": "system", "content": system}),
            json!({"role": "user", "content": format!(
                "`{}` in {} loses a {} when two workers {} the same {}. Find the cause, fix it \
                 and add a regression test.",
                text.function(), text.path(), text.noun(), text.verb(), text.noun(),
            )}),
        ];
        for turn in 1..self.turns {
            // Some chat templates take only nine alphanumerics as an id.
            let id = format!("call{turn:05}");
            let (say, tool, arguments, output) = text.step(self.tool_tokens * CODE_BYTES_PER_TOKEN);
            messages.push(json!({
                "role": "assistant",
                "content": say,
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": {"name": tool, "arguments": arguments.to_string()},
                }],
            }));
            messages.push(json!({"role": "tool", "tool_call_id": id, "content": output}));
        }
        Session::new(messages, tools)
    }
}

/// Seeded text that reads like a repository.
struct Text(Rng);

impl Text {
    fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(stream));
        // The first few outputs of nearby seeds are alike.
        (0..16).for_each(|_| {
            rng.next_u64();
        });
        Self(rng)
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.0.next_u64() >> 32) % n.max(1) as u64) as usize
    }

    fn noun(&mut self) -> &'static str {
        NOUNS[self.below(NOUNS.len())]
    }

    fn verb(&mut self) -> &'static str {
        VERBS[self.below(VERBS.len())]
    }

    fn function(&mut self) -> String {
        format!("{}_{}_{}", self.verb(), self.noun(), self.noun())
    }

    fn path(&mut self) -> String {
        format!("src/{}/{}_{}.rs", self.noun(), self.noun(), self.noun())
    }

    fn rule(&mut self, out: &mut String) {
        let (path, function) = (self.path(), self.function());
        let (verb, noun, other) = (self.verb(), self.noun(), self.noun());
        let _ = match self.below(4) {
            0 => writeln!(out, "- `{function}` in {path} is the only place that may {verb} a {noun}; call it instead of touching the {other} directly."),
            1 => writeln!(out, "- After a change to {path}, run `cargo test {noun}::{other}` and check that `{function}` still passes."),
            2 => writeln!(out, "- Never {verb} a {noun} while the {other} lock is held: {path} documents the order in `{function}`."),
            _ => writeln!(out, "- Errors from `{function}` name the {noun} and the {other} they concern, and {path} must not {verb} them twice."),
        };
    }

    /// One agent step: what it says, the tool, its arguments and a result of
    /// about `bytes` (from half to one and a half times that).
    fn step(&mut self, bytes: usize) -> (String, &'static str, Value, String) {
        let bytes = bytes / 2 + self.below(bytes + 1);
        let (path, function) = (self.path(), self.function());
        let mut out = String::new();
        match self.below(3) {
            0 => {
                let mut line = 1 + self.below(400);
                let arguments = json!({"path": path, "offset": line, "limit": 400});
                while out.len() < bytes {
                    self.code(&mut out, line);
                    line += 1;
                }
                let say = format!("I'll read {path} to see how `{function}` is used.");
                (say, "read_file", arguments, out)
            }
            1 => {
                while out.len() < bytes {
                    let (file, line) = (self.path(), 1 + self.below(900));
                    let _ = write!(out, "{file}:");
                    self.code(&mut out, line);
                }
                let say = format!("Let me find every caller of `{function}`.");
                let arguments = json!({"pattern": function, "path": "src"});
                (say, "search", arguments, out)
            }
            _ => {
                while out.len() < bytes {
                    let (module, test) = (self.noun(), self.function());
                    let millis = self.below(4000);
                    let _ = writeln!(out, "test {module}::tests::{test} ... ok ({millis} ms)");
                }
                let say = format!("Running the tests around `{function}` now.");
                let arguments = json!({"command": format!("cargo test {function}")});
                (say, "run_command", arguments, out)
            }
        }
    }

    fn code(&mut self, out: &mut String, line: usize) {
        let (a, b, function) = (self.noun(), self.noun(), self.function());
        let n = self.below(4096);
        let _ = match self.below(5) {
            0 => writeln!(out, "{line}: let {a} = self.{b}.{function}({n})?;"),
            1 => writeln!(
                out,
                "{line}: if {a}.len() > {n} {{ return Err(Error::{function}({b})); }}"
            ),
            2 => writeln!(
                out,
                "{line}: pub fn {function}(&mut self, {a}: &str, {b}: usize) -> Result<()> {{"
            ),
            3 => writeln!(
                out,
                "{line}: // {function}: the {a} outlives its {b} by {n} ms"
            ),
            _ => writeln!(out, "{line}: self.{a}.{function}(&{b}, {n});"),
        };
    }
}

fn tools() -> Vec<Value> {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({"type": "function", "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})
    };
    let text = |description: &str| json!({"type": "string", "description": description});
    let number = |description: &str| json!({"type": "integer", "description": description});
    vec![
        tool(
            "read_file",
            "Read a text file from the repository. Lines come back numbered. Read a file before you edit it, and read a large one in ranges instead of whole.",
            json!({
                "path": text("Path of the file, relative to the repository root"),
                "offset": number("First line to return, counted from 1"),
                "limit": number("How many lines to return"),
            }),
            &["path"],
        ),
        tool(
            "edit_file",
            "Replace one exact piece of text in a file. The old text must occur exactly once: include the lines around it when it does not. Keep the file's own indentation.",
            json!({
                "path": text("Path of the file, relative to the repository root"),
                "old": text("The text to replace, exactly as it is in the file"),
                "new": text("The text to put in its place"),
            }),
            &["path", "old", "new"],
        ),
        tool(
            "write_file",
            "Create a file, or replace all of one. Prefer edit_file for a change to an existing file.",
            json!({
                "path": text("Path of the file, relative to the repository root"),
                "content": text("The whole content of the file"),
            }),
            &["path", "content"],
        ),
        tool(
            "search",
            "Search file contents with a regular expression. Results are `path:line: text`, in path order. Use it to find definitions and callers before reading files.",
            json!({
                "pattern": text("The regular expression to look for"),
                "path": text("Directory or file to search; the whole repository by default"),
                "limit": number("The most matches to return"),
            }),
            &["pattern"],
        ),
        tool(
            "list_files",
            "List the files under a directory that match a glob pattern, newest first. Ignored files are left out.",
            json!({
                "pattern": text("A glob pattern such as src/**/*.rs"),
                "path": text("Directory to list; the repository root by default"),
            }),
            &["pattern"],
        ),
        tool(
            "run_command",
            "Run a shell command in the repository root and return its output and exit status. Never start a server or anything that waits for input. Long output is cut in the middle.",
            json!({
                "command": text("The command line to run"),
                "timeout": number("Seconds to wait before the command is stopped"),
            }),
            &["command"],
        ),
    ]
}

/// Where a run's sessions come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Synthetic(Synthetic),
    Recorded(Vec<Session>),
}

impl Source {
    /// A source for one of a run's rounds, fixed by its number: with texts no
    /// other round has, or the next `most` recorded sessions, starting over
    /// after the last.
    pub fn round(&self, round: usize, most: usize) -> Self {
        match self {
            Self::Synthetic(synthetic) => Self::Synthetic(Synthetic {
                seed: synthetic.seed.wrapping_add(round as u64),
                ..synthetic.clone()
            }),
            Self::Recorded(recorded) => Self::Recorded(
                recorded
                    .iter()
                    .cycle()
                    .skip(round * most % recorded.len().max(1))
                    .take(most.min(recorded.len()))
                    .cloned()
                    .collect(),
            ),
        }
    }

    /// How many rounds [`Self::round`] has other texts for; `None` for any
    /// number.
    pub fn distinct_rounds(&self, most: usize) -> Option<usize> {
        match self {
            Self::Synthetic(_) => None,
            Self::Recorded(recorded) => Some(recorded.len() / most.max(1)),
        }
    }

    /// The sessions of one level: one per concurrent session, or every
    /// recorded one if there are more. `run` marks them, so a level never
    /// finds another's prompts in the cache. Recorded sessions repeat when
    /// there are too few; a repeat shares only the messages before its first
    /// user turn, as two sessions of one agent do.
    pub fn sessions(&self, concurrency: usize, run: &str) -> Vec<Session> {
        let mut sessions = match self {
            Self::Synthetic(synthetic) => synthetic.sessions(concurrency),
            Self::Recorded(recorded) => recorded
                .iter()
                .cycle()
                .take(concurrency.max(recorded.len()))
                .enumerate()
                .map(|(i, session)| {
                    let mut session = session.clone();
                    let copy = i / recorded.len();
                    if copy > 0 {
                        let user = session.messages.iter().position(|m| m["role"] == "user");
                        session.mark(user.unwrap_or(0), &format!("[copy {copy}]"));
                    }
                    session
                })
                .collect(),
        };
        for session in &mut sessions {
            session.mark_start(&format!("[run {run}]"));
        }
        sessions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(session: &Session, message: usize) -> &str {
        session.messages[message]["content"].as_str().unwrap()
    }

    fn recorded(lines: &str) -> Source {
        Source::Recorded(parse_sessions(lines).unwrap())
    }

    #[test]
    fn the_same_seed_gives_the_same_bytes_and_another_seed_others() {
        let synthetic = Synthetic::default();
        assert_eq!(synthetic.sessions(3), synthetic.sessions(3));
        // A session does not depend on how many run beside it.
        assert_eq!(synthetic.sessions(1)[0], synthetic.sessions(8)[0]);
        let other = Synthetic {
            seed: 1,
            ..synthetic.clone()
        };
        assert_ne!(
            text(&other.sessions(1)[0], 0),
            text(&synthetic.sessions(1)[0], 0)
        );
    }

    #[test]
    fn synthetic_sessions_share_the_system_prompt_and_tools_and_nothing_after() {
        let sessions = Synthetic::default().sessions(8);
        for (i, session) in sessions.iter().enumerate().skip(1) {
            assert_eq!(session.messages[0], sessions[0].messages[0]);
            assert_eq!(session.tools, sessions[0].tools);
            assert!(!sessions[..i]
                .iter()
                .any(|s| s.messages[1] == session.messages[1]));
        }
    }

    #[test]
    fn a_synthetic_session_has_the_turns_and_sizes_asked_for() {
        let synthetic = Synthetic {
            seed: 7,
            turns: 40,
            system_tokens: 3000,
            tool_tokens: 500,
        };
        let session = &synthetic.sessions(1)[0];
        let turns = session.turns();
        assert_eq!(turns.len(), 40);
        assert_eq!(turns[..3], [2, 4, 6]);
        assert_eq!(turns[39], session.messages.len());

        let shared = text(session, 0).len() + serde_json::to_string(&session.tools).unwrap().len();
        assert!((12000..12300).contains(&shared), "{shared}");
        let results: Vec<usize> = (3..session.messages.len())
            .step_by(2)
            .map(|i| text(session, i).len())
            .collect();
        assert!(
            results.iter().all(|n| (750..2450).contains(n)),
            "{results:?}"
        );
        let mean = results.iter().sum::<usize>() / results.len();
        assert!((1200..1900).contains(&mean), "{mean}");
        // Every kind of tool comes up.
        for tool in ["read_file", "search", "run_command"] {
            assert!(session
                .messages
                .iter()
                .any(|m| m["tool_calls"][0]["function"]["name"] == tool));
        }
    }

    #[test]
    fn turns_end_before_each_assistant_answer() {
        let ends = |roles: &[&str]| {
            let messages = roles.iter().map(|r| json!({"role": r, "content": ""}));
            Session::new(messages.collect(), Vec::new()).turns()
        };
        assert_eq!(ends(&["system", "user"]), [2]);
        assert_eq!(ends(&["user", "assistant"]), [1]);
        // Two parallel tool results are one request.
        assert_eq!(
            ends(&[
                "system",
                "user",
                "assistant",
                "tool",
                "tool",
                "assistant",
                "user"
            ]),
            [2, 5, 7]
        );
        // A greeting answers nothing, and two assistant messages are one answer.
        assert_eq!(
            ends(&[
                "system",
                "assistant",
                "user",
                "assistant",
                "assistant",
                "user"
            ]),
            [3, 6]
        );
        assert!(ends(&["system", "assistant"]).is_empty());
        assert!(ends(&[]).is_empty());
    }

    #[test]
    fn sessions_are_read_from_request_bodies() {
        let lines = r#"{"model":"m","stream":true,"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function"}]}

{
  "messages": [{"role": "user", "content": "b"}]
}"#;
        let sessions = parse_sessions(lines).unwrap();
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].tools.len(), 1);
        assert_eq!(text(&sessions[1], 0), "b");
    }

    #[test]
    fn a_bad_session_is_an_error_that_says_which() {
        let good = r#"{"messages":[{"role":"user","content":"a"}]}"#;
        for (bad, why) in [
            (r#"{"prompt":"from prompts.jsonl"}"#, "messages"),
            (r#"{"messages":[]}"#, "no user message"),
            (r#"{"messages":["a"]}"#, "without a role"),
            (
                r#"{"system":"s","messages":[{"role":"user","content":"a"}]}"#,
                "Anthropic",
            ),
            (r#"{"messages":[{"role":"#, "EOF"),
        ] {
            let error = format!(
                "{:#}",
                parse_sessions(&format!("{good}\n{bad}")).unwrap_err()
            );
            assert!(
                error.contains("session 2") && error.contains(why),
                "{error}"
            );
        }
    }

    #[test]
    fn a_missing_or_empty_file_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.jsonl");
        assert!(read_sessions(&path).is_err());
        std::fs::write(&path, "\n").unwrap();
        let error = read_sessions(&path).unwrap_err().to_string();
        assert!(error.contains("no sessions"), "{error}");
    }

    #[test]
    fn levels_never_share_a_prompt_and_sessions_of_one_do() {
        let source = Source::Synthetic(Synthetic::default());
        let (a, b) = (source.sessions(2, "0-0"), source.sessions(2, "0-1"));
        assert!(text(&a[0], 0).starts_with("[run 0-0]\n"));
        assert!(text(&b[0], 0).starts_with("[run 0-1]\n"));
        assert_eq!(a[0].messages[0], a[1].messages[0]);
        // Some templates put the tools before the system message.
        let first_tool = |s: &Session| s.tools[0]["function"]["description"].clone();
        assert!(first_tool(&b[0])
            .as_str()
            .unwrap()
            .starts_with("[run 0-1]\n"));
        assert_eq!(a[0].tools, a[1].tools);
    }

    #[test]
    fn every_round_has_texts_of_its_own() {
        let source = Source::Synthetic(Synthetic::default());
        let task = |round| {
            let sessions = source.round(round, 8).sessions(1, "r");
            text(&sessions[0], 1).to_string()
        };
        assert_eq!(task(3), task(3));
        let tasks: std::collections::HashSet<String> = (0..50).map(task).collect();
        assert_eq!(tasks.len(), 50);
        assert_eq!(source.distinct_rounds(8), None);

        let lines: Vec<String> = (0..5)
            .map(|i| format!(r#"{{"messages":[{{"role":"user","content":"{i}"}}]}}"#))
            .collect();
        let source = recorded(&lines.join("\n"));
        let texts = |round, most| -> Vec<String> {
            let sessions = source.round(round, most).sessions(1, "r");
            sessions
                .iter()
                .map(|s| text(s, 0).replace("[run r]\n", ""))
                .collect()
        };
        assert_eq!(texts(0, 2), ["0", "1"]);
        assert_eq!(texts(1, 2), ["2", "3"]);
        assert_eq!(texts(2, 2), ["4", "0"]);
        assert_eq!(source.distinct_rounds(2), Some(2));
        assert_eq!(texts(1, 8).len(), 5);
        assert_eq!(source.distinct_rounds(8), Some(0));
    }

    #[test]
    fn recorded_sessions_all_run_and_repeat_to_fill_a_level() {
        let source = recorded(
            r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"}]}]}
               {"messages":[{"role":"user","content":"b"}]}"#,
        );
        assert_eq!(source.sessions(1, "r").len(), 2);
        let sessions = source.sessions(4, "r");
        assert_eq!(sessions.len(), 4);
        // The copy keeps the system prompt and differs from the user turn on.
        assert_eq!(sessions[2].messages[0], sessions[0].messages[0]);
        assert_eq!(sessions[2].messages[1]["content"][0]["text"], "[copy 1]");
        assert_eq!(sessions[2].messages[1]["content"][1]["text"], "a");
        assert_eq!(text(&sessions[1], 0), "[run r]\nb");
        assert_eq!(text(&sessions[3], 0), "[run r]\n[copy 1]\nb");
        assert!(Source::Recorded(Vec::new()).sessions(4, "r").is_empty());
    }
}
