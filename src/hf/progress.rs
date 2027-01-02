//! Byte-level progress snapshots for HF pulls/transfers now done in
//! Rust — the native equivalent of go-shim/progress_state.go, polled
//! the same way (`cmd::serve::ollama`'s `stream_ffi_progress`, every ~200ms) so
//! the daemon can relay real byte counts over its NDJSON stream.
//!
//! Keyed by model reference, like the Go version, so two concurrent
//! pulls never see each other's numbers.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;

#[derive(Default, Clone)]
struct Entry {
    status: String,
    total: i64,
    completed: i64,
    /// The part of `completed` credited without transferring bytes
    /// (a cached file, a blob already in the store); kept out of the
    /// client's speed and time-left estimate.
    skipped: i64,
    /// For the client; drained by [`take_notices`].
    notices: Vec<String>,
    last_notice: Option<Instant>,
    /// Whether the last notice was of an interruption, which holds back only
    /// other interruptions.
    last_was_interruption: bool,
    /// Pull over; kept only until its notices are taken.
    finished: bool,
}

/// Minimum gap between notices of one pull.
const NOTICE_INTERVAL: Duration = Duration::from_secs(10);

tokio::task_local! {
    static CURRENT: (String, bool);
}

static STATE: LazyLock<Mutex<HashMap<String, Entry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Mirrors `ffi::ProgressSnapshot`'s shape exactly, so `cmd::serve` can
/// treat a Rust-native and a Go-shim-polled snapshot identically.
#[derive(Serialize, Default)]
pub struct Snapshot {
    pub status: String,
    pub total: i64,
    pub completed: i64,
    pub skipped: i64,
}

/// Clears any leftover total/completed from a previous pull of the same
/// key and sets the initial status text. An empty key means "don't
/// track" (matches the Go side's convention for callers, like
/// `transfer`, that are polled a different way).
pub fn reset(key: &str, status: &str) {
    if key.is_empty() {
        return;
    }
    STATE.lock().unwrap().insert(
        key.to_string(),
        Entry {
            status: status.to_string(),
            ..Default::default()
        },
    );
}

pub fn set_status(key: &str, status: &str) {
    if key.is_empty() {
        return;
    }
    STATE
        .lock()
        .unwrap()
        .entry(key.to_string())
        .or_default()
        .status = status.to_string();
}

/// Adjusts key's running total by delta bytes — positive when a new
/// file's size becomes known, negative to undo that if it turns out to
/// already be cached and no bytes will move for it.
pub fn add_total(key: &str, delta: i64) {
    if key.is_empty() || delta == 0 {
        return;
    }
    STATE
        .lock()
        .unwrap()
        .entry(key.to_string())
        .or_default()
        .total += delta;
}

/// Adjusts key's completed bytes by delta; negative when a restart discards counted bytes.
pub fn add_completed(key: &str, delta: i64) {
    if key.is_empty() || delta == 0 {
        return;
    }
    STATE
        .lock()
        .unwrap()
        .entry(key.to_string())
        .or_default()
        .completed += delta;
}

/// Marks delta of key's completed bytes as already stored rather than
/// downloaded, so the client's speed and time-left estimate ignore them.
pub fn add_skipped(key: &str, delta: i64) {
    if key.is_empty() || delta <= 0 {
        return;
    }
    STATE
        .lock()
        .unwrap()
        .entry(key.to_string())
        .or_default()
        .skipped += delta;
}

/// Runs `fut` with `key` as the pull [`rate_limited`] reports to, and whether
/// that pull sends a token.
pub async fn scoped<F: std::future::Future>(key: &str, authenticated: bool, fut: F) -> F::Output {
    CURRENT.scope((key.to_string(), authenticated), fut).await
}

/// Queues `notice` for `key`, unless one was queued within [`NOTICE_INTERVAL`]
/// or `key` is untracked. A notice of an interruption does not count.
pub fn notify(key: &str, notice: String) {
    queue(key, notice, false);
}

fn queue(key: &str, notice: String, interruption: bool) {
    let mut state = STATE.lock().unwrap();
    let Some(entry) = state.get_mut(key) else {
        return;
    };
    let holds_back = interruption || !entry.last_was_interruption;
    if holds_back
        && entry
            .last_notice
            .is_some_and(|at| at.elapsed() < NOTICE_INTERVAL)
    {
        return;
    }
    entry.last_notice = Some(Instant::now());
    entry.last_was_interruption = interruption;
    entry.notices.push(notice);
}

/// Drains the notices queued for `key`, ending a finished pull's entry.
pub fn take_notices(key: &str) -> Vec<String> {
    let mut state = STATE.lock().unwrap();
    let Some(entry) = state.get_mut(key) else {
        return Vec::new();
    };
    let notices = std::mem::take(&mut entry.notices);
    if entry.finished {
        state.remove(key);
    }
    notices
}

/// Notices the pull of this task (see [`scoped`]) of a rate limit and retry
/// after `delay`.
pub fn rate_limited(delay: Duration) {
    let _ = CURRENT.try_with(|(key, authenticated)| {
        notify(key, rate_limit_notice(delay, *authenticated));
    });
}

/// Notices the pull of this task that the download `label` names broke off,
/// and that `attempt` starts after `delay`. A rate limit has just had its own
/// notice, which holds this one back, and not the other way round.
pub fn interrupted(label: &str, attempt: u32, delay: Duration) {
    let _ = CURRENT.try_with(|(key, _)| {
        queue(key, interrupted_notice(label, attempt, delay), true);
    });
}

fn interrupted_notice(label: &str, attempt: u32, delay: Duration) -> String {
    let file = label.strip_prefix("Pulling ").unwrap_or(label);
    let secs = delay.as_secs_f64().ceil() as u64;
    let when = match secs {
        0 => "now".to_string(),
        _ => format!("in {secs}s"),
    };
    let of = super::client::MAX_ATTEMPTS;
    format!("download of {file} was interrupted, trying again {when} (attempt {attempt} of {of})")
}

/// The wait and, for an anonymous client, how to authenticate.
fn rate_limit_notice(delay: Duration, authenticated: bool) -> String {
    let secs = delay.as_secs_f64().ceil() as u64;
    if authenticated {
        format!("huggingface.co rate limited this account, retrying in {secs}s")
    } else {
        format!(
            "huggingface.co rate limited this IP, retrying in {secs}s; pass --hf-token, set \
             HF_TOKEN or run `llmman login hf.co` for higher limits"
        )
    }
}

/// Ends key's pull (successful or not), keeping only undelivered notices
/// for [`take_notices`].
pub fn done(key: &str) {
    if key.is_empty() {
        return;
    }
    let mut state = STATE.lock().unwrap();
    if let Some(Entry { notices, .. }) = state.remove(key).filter(|e| !e.notices.is_empty()) {
        let entry = Entry {
            notices,
            finished: true,
            ..Default::default()
        };
        state.insert(key.to_string(), entry);
    }
}

/// Returns key's current snapshot, or a zero-value one if untracked (not
/// yet started, or already finished and cleaned up).
pub fn poll(key: &str) -> Snapshot {
    let state = STATE.lock().unwrap();
    match state.get(key) {
        Some(e) => Snapshot {
            status: e.status.clone(),
            total: e.total,
            completed: e.completed,
            skipped: e.skipped,
        },
        None => Snapshot::default(),
    }
}

/// RAII guard that calls [`done`] when dropped — covers every early
/// return (`?`) in a pull, not just its final success path, the same
/// guarantee Go's own `defer progressDone(key)` gave.
pub struct DoneGuard<'a>(pub &'a str);

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        done(self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_then_poll_round_trips() {
        let key = "test::reset_then_poll_round_trips";
        reset(key, "pulling");
        add_total(key, 100);
        add_completed(key, 40);
        add_skipped(key, 15);
        let snap = poll(key);
        assert_eq!(snap.status, "pulling");
        assert_eq!(snap.total, 100);
        assert_eq!(snap.completed, 40);
        assert_eq!(snap.skipped, 15);
        done(key);
    }

    #[test]
    fn a_rate_limit_notice_names_the_wait_and_the_way_to_authenticate() {
        let anonymous = rate_limit_notice(Duration::from_millis(60_400), false);
        assert_eq!(
            anonymous,
            "huggingface.co rate limited this IP, retrying in 61s; pass --hf-token, set \
             HF_TOKEN or run `llmman login hf.co` for higher limits"
        );
        assert_eq!(
            rate_limit_notice(Duration::from_secs(5), true),
            "huggingface.co rate limited this account, retrying in 5s"
        );
    }

    #[test]
    fn notices_reach_only_the_tracked_pull_they_belong_to_and_are_not_repeated() {
        let key = "test::notices_reach_only_the_tracked_pull";
        notify(key, "untracked".into());
        assert!(take_notices(key).is_empty());

        reset(key, "pulling");
        notify(key, "first".into());
        notify(key, "too soon".into());
        assert_eq!(take_notices(key), ["first"]);
        assert!(take_notices(key).is_empty());
        done(key);
    }

    #[test]
    fn a_finished_pull_keeps_its_notices_until_taken() {
        let key = "test::finished_pull_keeps_notices";
        reset(key, "pulling");
        notify(key, "late".into());
        done(key);
        assert_eq!(poll(key).status, "");
        assert_eq!(take_notices(key), ["late"]);
        assert!(take_notices(key).is_empty());

        reset(key, "pulling");
        done(key);
        assert!(take_notices(key).is_empty());
    }

    #[tokio::test]
    async fn rate_limited_reports_to_the_pull_the_task_is_scoped_to() {
        let (mine, other) = ("test::rate_limited_mine", "test::rate_limited_other");
        reset(mine, "pulling");
        reset(other, "pulling");
        rate_limited(Duration::from_secs(61)); // outside any pull: nobody hears it
        scoped(mine, false, async { rate_limited(Duration::from_secs(61)) }).await;
        let heard = take_notices(mine);
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert!(heard[0].contains("retrying in 61s"), "{heard:?}");
        assert!(take_notices(other).is_empty());
        done(mine);
        done(other);
    }

    #[tokio::test]
    async fn an_interrupted_download_reports_the_file_the_wait_and_the_attempt() {
        let key = "test::interrupted";
        reset(key, "pulling");
        scoped(key, true, async {
            interrupted("Pulling model.gguf", 2, Duration::from_millis(3_100));
            interrupted("Pulling model.gguf", 2, Duration::from_millis(3_200)); // another part
        })
        .await;
        assert_eq!(
            take_notices(key),
            ["download of model.gguf was interrupted, trying again in 4s (attempt 2 of 8)"]
        );
        done(key);
    }

    #[tokio::test]
    async fn a_rate_limit_is_not_also_called_an_interruption() {
        let key = "test::rate_limited_then_interrupted";
        reset(key, "pulling");
        scoped(key, true, async {
            rate_limited(Duration::from_secs(5));
            interrupted("Pulling model.gguf", 2, Duration::from_secs(5));
        })
        .await;
        let heard = take_notices(key);
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert!(heard[0].contains("rate limited"), "{heard:?}");
        done(key);
    }

    #[tokio::test]
    async fn an_interruption_does_not_hide_the_rate_limit_after_it() {
        let key = "test::interrupted_then_rate_limited";
        reset(key, "pulling");
        scoped(key, false, async {
            interrupted("Pulling model.gguf", 2, Duration::from_secs(1));
            rate_limited(Duration::from_secs(5));
            rate_limited(Duration::from_secs(5)); // another part
            interrupted("Pulling model.gguf", 3, Duration::from_secs(5));
        })
        .await;
        let heard = take_notices(key);
        assert_eq!(heard.len(), 2, "{heard:?}");
        assert!(heard[0].contains("interrupted"), "{heard:?}");
        assert!(heard[1].contains("llmman login hf.co"), "{heard:?}");
        done(key);
    }

    #[test]
    fn poll_of_untracked_key_is_zero_value() {
        let snap = poll("test::never-tracked-key");
        assert_eq!(snap.status, "");
        assert_eq!(snap.total, 0);
        assert_eq!(snap.completed, 0);
    }

    #[test]
    fn empty_key_is_a_no_op_everywhere() {
        reset("", "x");
        add_total("", 10);
        add_completed("", 10);
        add_skipped("", 10);
        set_status("", "y");
        // No panic, and nothing under "" ever gets created.
        assert_eq!(poll("").total, 0);
        assert_eq!(poll("").skipped, 0);
        done("");
    }

    #[test]
    fn done_guard_cleans_up_on_drop() {
        let key = "test::done_guard_cleans_up_on_drop";
        reset(key, "pulling");
        {
            let _guard = DoneGuard(key);
            add_total(key, 10);
        }
        assert_eq!(
            poll(key).total,
            0,
            "entry must be gone once the guard drops"
        );
    }
}
