//! What was typed at the prompt, for the up key of later chats: one JSON
//! string per line, beside the store like the prompt log.

use std::path::{Path, PathBuf};

use crate::promptlog;

const FILE: &str = "run_history.jsonl";
/// Past this the older half of the file goes.
const MAX_BYTES: u64 = 1 << 20;
/// A longer input, such as a pasted file, is not stored.
const MAX_ENTRY: usize = 64 << 10;

pub(super) struct History {
    /// `None` when nothing is kept.
    path: Option<PathBuf>,
}

impl History {
    /// Neither read nor written under `LLMMAN_NOHISTORY`.
    pub(super) fn open() -> Self {
        let path = promptlog::enabled_from_env().then(|| promptlog::beside_store(FILE).ok());
        Self {
            path: path.flatten(),
        }
    }

    /// Every entry, oldest first.
    pub(super) fn load(&mut self) -> Vec<String> {
        let read = self.path.as_deref().map(promptlog::read_lines);
        self.or_stop(read.transpose()).unwrap_or_default()
    }

    pub(super) fn add(&mut self, input: &str) {
        if input.len() <= MAX_ENTRY {
            let added = self.path.as_deref().map(|path| append(path, input));
            self.or_stop(added.transpose());
        }
    }

    /// A chat goes on without a history; it says so once.
    fn or_stop<T>(&mut self, result: std::io::Result<Option<T>>) -> Option<T> {
        result.unwrap_or_else(|e| {
            let path = self.path.take().unwrap_or_default();
            eprintln!("warning: no history is kept: {}: {e}", path.display());
            None
        })
    }
}

/// Adds `input` and keeps the file within [`MAX_BYTES`]. The lock is on a file
/// of its own, as shortening the history replaces it.
fn append(path: &Path, input: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_extension("lock"))?;
    lock.lock()?;
    promptlog::append_line(path, &input)?;
    if std::fs::metadata(path)?.len() <= MAX_BYTES {
        return Ok(());
    }
    let text = std::fs::read(path)?;
    let half = text.len() - (MAX_BYTES / 2) as usize;
    // From the first whole line of the newer half.
    let start = text[half..].iter().position(|b| *b == b'\n');
    let kept = start.map_or(&text[..0], |i| &text[half + i + 1..]);
    crate::fsutil::write_private(path, kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(path: &Path) -> History {
        History {
            path: Some(path.to_path_buf()),
        }
    }

    /// Two chats, each with a history of its own, while the file is
    /// shortened several times: no line is torn, each chat's entries stay in
    /// order, and none of the newest is lost.
    #[test]
    fn two_chats_at_once_keep_each_others_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new/history.jsonl");
        let entry = |chat: usize, i: usize| format!("{chat} {i:04}\n{}", "x".repeat(10_000));
        std::thread::scope(|threads| {
            for chat in 0..2 {
                let (path, entry) = (&path, &entry);
                threads.spawn(move || {
                    let mut history = at(path);
                    for i in 0..200 {
                        history.add(&entry(chat, i));
                    }
                    assert!(history.path.is_some(), "a write failed");
                });
            }
        });
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.len() as u64 <= MAX_BYTES);
        let entries = at(&path).load();
        assert_eq!(entries.len(), text.lines().count(), "a line is torn");
        assert!(entries.len() >= 50, "{}", entries.len());
        let mut kept = 0;
        for chat in 0..2 {
            let of_chat: Vec<_> = entries
                .iter()
                .filter(|e| e.starts_with(&chat.to_string()))
                .cloned()
                .collect();
            let newest: Vec<_> = (200 - of_chat.len()..200).map(|i| entry(chat, i)).collect();
            assert!(of_chat == newest, "chat {chat} lost an entry in between");
            kept += of_chat.len();
        }
        assert_eq!(kept, entries.len());
    }

    #[test]
    fn a_long_input_is_not_stored_and_a_damaged_line_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.jsonl");
        std::fs::write(&path, "\"one\"\nnot json\n\"torn").unwrap();
        let mut history = at(&path);
        history.add(&"x".repeat(MAX_ENTRY + 1));
        history.add("two\nlines");
        assert_eq!(history.load(), ["one", "two\nlines"]);
    }

    #[test]
    fn a_history_that_cannot_be_written_ends_and_the_chat_goes_on() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("file");
        std::fs::write(&file, "").unwrap();
        let mut history = at(&file.join("history.jsonl"));
        history.add("one");
        assert!(history.path.is_none());
        history.add("two");
        assert!(history.load().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_read_it() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.jsonl");
        let mode = || std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        at(&path).add("one");
        assert_eq!(mode(), 0o600);
        for _ in 0..20 {
            at(&path).add(&"x".repeat(MAX_ENTRY));
        }
        assert!(std::fs::metadata(&path).unwrap().len() <= MAX_BYTES);
        assert_eq!(mode(), 0o600, "after it was shortened");
    }
}
