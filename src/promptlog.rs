//! The prompt log: `llmman serve` appends one JSON line per generation
//! request to `prompts.jsonl` beside the store; `llmman log` reads it.
//!
//! An entry is the prompt — the last user message's text — not the whole
//! transcript an agent re-sends every turn, so the file grows with what
//! was typed.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::OnceLock;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const FILE: &str = "prompts.jsonl";

/// A logged prompt's [`Entry::id`], left in the request's extensions for
/// `crate::usage`'s entry for the same request to carry.
#[derive(Clone, Debug)]
pub struct PromptId(pub String);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// 40 hex chars, git-commit width.
    pub id: String,
    /// RFC 3339, UTC.
    pub time: String,
    pub route: String,
    pub model: String,
    /// The request's `User-Agent`, when it sent one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub prompt: String,
}

/// `<store>/../prompts.jsonl`, honoring `LLMMAN_MODELS` like `serve.log`.
pub fn path() -> anyhow::Result<PathBuf> {
    beside_store(FILE)
}

/// `<store>/../<file>`: where the daemon's own logs live.
pub fn beside_store(file: &str) -> anyhow::Result<PathBuf> {
    let store = crate::default_store()?;
    Ok(store.parent().unwrap_or(&store).join(file))
}

/// Off under `LLMMAN_NOHISTORY` (as ollama's `OLLAMA_NOHISTORY`).
pub fn enabled_from_env() -> bool {
    !crate::env_flag_set("LLMMAN_NOHISTORY")
}

pub fn is_generation_route(route: &str) -> bool {
    matches!(
        route,
        "/api/chat"
            | "/api/generate"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/infill"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1beta/models/*path"
            | "/gemini/:model/*gemini_path"
    )
}

/// `None` for a body with no prompt text: ollama's empty-`messages`
/// load/unload requests, or non-JSON the handler will reject anyway.
pub fn entry(route: &str, body: &[u8], client: Option<&str>, time: String) -> Option<Entry> {
    let req: serde_json::Value = serde_json::from_slice(body).ok()?;
    let prompt = prompt_of(&req);
    if prompt.is_empty() {
        return None;
    }
    Some(Entry {
        id: new_id(&time, route, body),
        time,
        route: route.to_string(),
        model: req["model"].as_str().unwrap_or("").to_string(),
        client: client.map(str::to_string),
        prompt,
    })
}

/// A fresh 40-hex-char id for a request at `time`. Nanoseconds and a
/// counter too, so identical requests within the same displayed second
/// (or the same clock tick) still get distinct ids.
pub fn new_id(time: &str, route: &str, body: &[u8]) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(time.as_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    hasher.update(route.as_bytes());
    hasher.update(body);
    hex::encode(hasher.finalize())[..40].to_string()
}

/// The last user turn's text from `messages` (Ollama, OpenAI, Anthropic)
/// or the Responses API's `input` list — never another role's, nor an
/// older turn's when the last has no text; otherwise the bare
/// `prompt`/`input`. For `/infill`, the code around the cursor as the
/// editor has it: `input_prefix`, `prompt` and `input_suffix`.
fn prompt_of(req: &serde_json::Value) -> String {
    if req["input_prefix"].is_string() || req["input_suffix"].is_string() {
        let part = |key: &str| req[key].as_str().unwrap_or_default();
        let code = [part("input_prefix"), part("prompt"), part("input_suffix")].concat();
        return code.trim().to_string();
    }
    if let Some(messages) = req["messages"]
        .as_array()
        .or_else(|| req["input"].as_array())
    {
        return messages
            .iter()
            .rev()
            .find(|m| m["role"] == "user")
            .map(|m| text_of(&m["content"]))
            .unwrap_or_default();
    }
    if let Some(contents) = req["contents"].as_array() {
        return contents
            .iter()
            .rev()
            .find(|content| content["role"].as_str().unwrap_or("user") == "user")
            .map(|content| text_of(&content["parts"]))
            .unwrap_or_default();
    }
    let prompt = if req["prompt"].is_null() {
        &req["input"]
    } else {
        &req["prompt"]
    };
    text_of(prompt)
}

/// A string as is; a content-part list as its parts' `text` (OpenAI,
/// Anthropic, Responses all use that key) joined by newlines.
fn text_of(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.as_str().or_else(|| p["text"].as_str()))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Appends one entry as one line; see [`append_line`].
pub fn append(path: &Path, entry: &Entry) -> std::io::Result<()> {
    append_line(path, entry)
}

/// Every entry, oldest first; see [`read_lines`].
pub fn read(path: &Path) -> std::io::Result<Vec<Entry>> {
    read_lines(path)
}

/// Appends one JSON value (this log's entry or `crate::usage`'s) as one
/// line, to a file only its owner can read. A tail left unterminated by
/// a crash mid-write gets its newline first, so it costs only itself.
/// One append at a time: another's half-written line looks like such a tail.
pub fn append_line<T: Serialize>(path: &Path, entry: &T) -> std::io::Result<()> {
    append_json(path, &serde_json::to_vec(entry)?)
}

fn append_json(path: &Path, json: &[u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    static APPENDING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _appending = APPENDING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true).read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path)?;
    let mut line = Vec::with_capacity(json.len() + 2);
    if file.seek(SeekFrom::End(-1)).is_ok() {
        let mut last = [0u8];
        file.read_exact(&mut last)?;
        if last != *b"\n" {
            line.push(b'\n');
        }
    }
    line.extend_from_slice(json);
    line.push(b'\n');
    file.write_all(&line)
}

/// What the writer thread is sent.
enum Job {
    Append {
        name: &'static str,
        path: PathBuf,
        json: Vec<u8>,
    },
    /// Answered once everything queued before it is written.
    Flush(SyncSender<()>),
}

/// Lines, and bytes of them, that may wait for the disk before a request
/// waits for them.
const MAX_QUEUED: usize = 1024;
const MAX_QUEUED_BYTES: usize = 16 << 20;

static QUEUED_BYTES: AtomicUsize = AtomicUsize::new(0);
static WRITER: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();

/// [`append_line`] on a thread of its own, in order: a busy disk can hold up
/// even one line for over a second, and with it every request on the
/// caller's worker. A failure is a warning about `name`.
pub fn append_later<T: Serialize>(name: &'static str, path: &Path, entry: &T) {
    let json = match serde_json::to_vec(entry) {
        Ok(json) => json,
        Err(e) => return warn(name, path, &e.into()),
    };
    let writer = WRITER.get_or_init(|| {
        let (jobs, queue) = std::sync::mpsc::sync_channel(MAX_QUEUED);
        std::thread::Builder::new()
            .name("log-writer".to_string())
            .spawn(move || queue.into_iter().for_each(run))
            .ok()
            .map(|_| jobs)
    });
    let size = json.len();
    if QUEUED_BYTES.fetch_add(size, Ordering::Relaxed) + size > MAX_QUEUED_BYTES {
        flush();
    }
    let path = path.to_path_buf();
    let job = Job::Append { name, path, json };
    // Without its thread, written here.
    let unsent = match writer {
        Some(jobs) => jobs.send(job).err().map(|e| e.0),
        None => Some(job),
    };
    if let Some(job) = unsent {
        run(job);
    }
}

fn run(job: Job) {
    match job {
        Job::Append { name, path, json } => {
            if let Err(e) = append_json(&path, &json) {
                warn(name, &path, &e);
            }
            QUEUED_BYTES.fetch_sub(json.len(), Ordering::Relaxed);
        }
        Job::Flush(done) => {
            let _ = done.send(());
        }
    }
}

fn warn(name: &str, path: &Path, e: &std::io::Error) {
    // Not `eprintln!`: its panic on a closed stderr would end the writer.
    let _ = writeln!(
        std::io::stderr(),
        "[llmman] warning: {name} {}: {e}",
        path.display()
    );
}

/// Waits until every line given to [`append_later`] so far is written.
pub fn flush() {
    let Some(Some(jobs)) = WRITER.get() else {
        return;
    };
    let (done, written) = std::sync::mpsc::sync_channel(1);
    if jobs.send(Job::Flush(done)).is_ok() {
        let _ = written.recv();
    }
}

/// Every line, oldest first. A missing file is an empty log; a line
/// that doesn't parse (a torn write, a hand edit) is skipped. Includes
/// what this process still had queued.
pub fn read_lines<T: DeserializeOwned>(path: &Path) -> std::io::Result<Vec<T>> {
    flush();
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    Ok(bytes
        .split(|b| *b == b'\n')
        .filter_map(|line| serde_json::from_slice(line).ok())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An append that read another's half-written line as a torn one put a
    /// blank line in the log.
    #[test]
    fn appends_at_the_same_moment_leave_whole_lines_and_no_blank_ones() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.jsonl");
        let text = "x".repeat(20_000);
        std::thread::scope(|threads| {
            for _ in 0..8 {
                threads.spawn(|| {
                    for _ in 0..50 {
                        append_line(&path, &text).unwrap();
                    }
                });
            }
        });
        let log = std::fs::read_to_string(&path).unwrap();
        assert_eq!(log.lines().count(), 400);
        assert_eq!(read_lines::<String>(&path).unwrap(), vec![text; 400]);
    }

    /// A full pipe nobody reads holds up its writer, as a busy disk does.
    #[cfg(unix)]
    #[test]
    fn a_held_up_append_does_not_hold_up_its_caller() {
        let dir = tempfile::tempdir().unwrap();
        let (pipe, log) = (dir.path().join("pipe"), dir.path().join("log.jsonl"));
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let (queued, returned) = std::sync::mpsc::channel();
        let caller = std::thread::spawn({
            let (pipe, log) = (pipe.clone(), log.clone());
            move || {
                append_later("test log", &pipe, &"x".repeat(1 << 20));
                append_later("test log", &log, &1);
                append_later("test log", &log, &2);
                queued.send(()).unwrap();
            }
        });
        let waited = returned.recv_timeout(std::time::Duration::from_secs(10));
        let written_early = log.exists();
        assert_eq!(std::fs::read(&pipe).unwrap().len(), (1 << 20) + 3);
        caller.join().unwrap();
        assert!(waited.is_ok(), "the caller waited for the disk");
        assert!(!written_early, "the pipe did not hold up the writer");
        assert_eq!(read_lines::<u32>(&log).unwrap(), [1, 2]);
    }

    fn prompt(body: &str) -> String {
        prompt_of(&serde_json::from_str(body).unwrap())
    }

    #[test]
    fn an_infill_prompt_is_the_code_around_the_cursor() {
        let body =
            r#"{"input_prefix":"def add(a, b):\n    ","prompt":"return ","input_suffix":"\n"}"#;
        assert_eq!(prompt(body), "def add(a, b):\n    return");
        assert!(is_generation_route("/infill"));
    }

    #[test]
    fn the_last_user_message_is_the_prompt() {
        let body = r#"{"messages":[
            {"role":"system","content":"be terse"},
            {"role":"user","content":"first"},
            {"role":"assistant","content":"ok"},
            {"role":"user","content":"  second  "}]}"#;
        assert_eq!(prompt(body), "second");
    }

    #[test]
    fn a_trailing_tool_turn_does_not_hide_the_user_prompt() {
        let body = r#"{"messages":[
            {"role":"user","content":"list files"},
            {"role":"assistant","content":"","tool_calls":[{}]},
            {"role":"tool","content":"a.txt"}]}"#;
        assert_eq!(prompt(body), "list files");
    }

    #[test]
    fn without_text_in_the_last_user_turn_nothing_is_recorded() {
        let body = r#"{"messages":[{"role":"system","content":"sys"},{"role":"assistant","content":"hi"}]}"#;
        assert_eq!(prompt(body), "");
        // An image-only turn must not re-record the previous prompt.
        let body = r#"{"messages":[
            {"role":"user","content":"older"},
            {"role":"assistant","content":"hi"},
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:..."}}]}]}"#;
        assert_eq!(prompt(body), "");
    }

    #[test]
    fn content_parts_are_joined_and_images_skipped() {
        let body = r#"{"messages":[{"role":"user","content":[
            {"type":"text","text":"what is this"},
            {"type":"image_url","image_url":{"url":"data:..."}},
            {"type":"input_text","text":"in detail"}]}]}"#;
        assert_eq!(prompt(body), "what is this\nin detail");
    }

    #[test]
    fn generate_completions_and_responses_shapes_are_read() {
        assert_eq!(prompt(r#"{"prompt":"why"}"#), "why");
        assert_eq!(prompt(r#"{"prompt":["a","b"]}"#), "a\nb");
        assert_eq!(prompt(r#"{"input":"resp"}"#), "resp");
        assert_eq!(
            prompt(
                r#"{"input":[{"role":"user","content":[{"type":"input_text","text":"codex"}]}]}"#
            ),
            "codex"
        );
    }

    #[test]
    fn gemini_logs_only_the_last_user_turn_text() {
        assert_eq!(
            prompt(
                r#"{"contents":[
            {"role":"user","parts":[{"text":"older"}]},
            {"role":"model","parts":[{"text":"answer"}]},
            {"role":"user","parts":[{"text":" describe "},{"inlineData":{"data":"aGVsbG8="}},{"text":"this"}]}
        ]}"#
            ),
            "describe\nthis"
        );
        assert_eq!(
            prompt(r#"{"contents":[{"parts":[{"text":"hello"}]}]}"#),
            "hello"
        );
        for parts in [
            serde_json::json!([{"inlineData": {"data": "aGVsbG8="}}]),
            serde_json::json!([{"functionResponse": {"name": "lookup", "response": {"text": "result"}}}]),
        ] {
            assert_eq!(
                prompt_of(&serde_json::json!({"contents": [
                    {"role": "user", "parts": [{"text": "older"}]},
                    {"role": "user", "parts": parts}
                ]})),
                ""
            );
        }
        assert_eq!(
            prompt(r#"{"contents":[{"role":"model","parts":[{"text":"answer"}]}]}"#),
            ""
        );
    }

    #[test]
    fn empty_and_non_json_bodies_make_no_entry() {
        let t = || "2026-01-01T00:00:00Z".to_string();
        assert!(entry("/api/chat", br#"{"model":"m","messages":[]}"#, None, t()).is_none());
        assert!(entry("/api/generate", br#"{"model":"m","prompt":""}"#, None, t()).is_none());
        assert!(entry("/api/chat", b"not json", None, t()).is_none());
    }

    #[test]
    fn an_entry_carries_model_client_and_a_git_width_id() {
        let body = br#"{"model":"qwen3:8b","messages":[{"role":"user","content":"hi"}]}"#;
        let make = || {
            entry(
                "/v1/chat/completions",
                body,
                Some("claude-cli/1.0"),
                "2026-01-01T00:00:00Z".to_string(),
            )
            .unwrap()
        };
        let e = make();
        assert_eq!(e.model, "qwen3:8b");
        assert_eq!(e.client.as_deref(), Some("claude-cli/1.0"));
        assert_eq!(e.prompt, "hi");
        assert_eq!(e.id.len(), 40);
        assert!(e.id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(e.id, make().id, "the same request twice is two entries");
    }

    #[test]
    fn append_then_read_round_trips_and_skips_a_bad_line() {
        let dir = std::env::temp_dir().join(format!("llmman-promptlog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join(FILE);
        assert_eq!(read(&path).unwrap(), Vec::<Entry>::new());

        let e = |i: u8| Entry {
            id: format!("{i:040}"),
            time: "2026-01-01T00:00:00Z".into(),
            route: "/api/chat".into(),
            model: "m".into(),
            client: None,
            prompt: format!("p{i}"),
        };
        append(&path, &e(1)).unwrap();
        append(&path, &e(2)).unwrap();
        // A write torn inside a multibyte character, with no newline.
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"prompt\":\"\xC3")
            .unwrap();
        append(&path, &e(3)).unwrap();

        assert_eq!(read(&path).unwrap(), vec![e(1), e(2), e(3)]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "prompts are private to their owner");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_the_generation_routes_are_recorded() {
        for r in [
            "/api/chat",
            "/api/generate",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1beta/models/*path",
            "/gemini/:model/*gemini_path",
        ] {
            assert!(is_generation_route(r), "{r}");
        }
        for r in [
            "/api/embed",
            "/v1/embeddings",
            "/api/pull",
            "/v1/responses/input_tokens",
            "/v1/messages/count_tokens",
        ] {
            assert!(!is_generation_route(r), "{r}");
        }
    }
}
