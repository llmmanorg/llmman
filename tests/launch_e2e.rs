//! End-to-end tests for `llmman launch <integration> --model qwen3.5:0.8b`.
//!
//! These exercise the real launch path: a real, auto-started `llmman
//! serve`, a real pulled model (`docker.io/ai/qwen3.5:0.8b`, resolved
//! from the bare short name the same way `llmman launch`/`pull` always
//! resolve one, see `shortnames::resolve`), a real
//! `llama-server` backing it, and the real third-party CLI under test
//! (`claude`, `agy`, `opencode`, `kilo`, `pi`, `omp`, `codex`, `copilot`, `droid`, `cline`,
//! `grok`, `qwen`, `hermes`,
//! `openclaw`, `dsh`, `goose`, `vibe`, `muse`) — not mocks. The one exception is
//! [`launch_goose_desktop_env`]: Goose Desktop is a GUI with no headless
//! mode, so it stubs its binary.
//! That's the only way this actually verifies anything: every one of the
//! three bugs this file's tests were written to catch (see below) only
//! ever showed up against the real binaries, never in isolation.
//!
//! Each test prints a message and skips (rather than failing) when a
//! prerequisite isn't installed in the current environment, since none of
//! that is under this crate's control:
//!
//!   - `llama-server` on PATH — required by every one of these (llmman's
//!     daemon can't serve any model without it).
//!   - the specific integration binary under test on PATH.
//!
//! Network access to pull `docker.io/ai/qwen3.5:0.8b` (~740MB, on the
//! first run only — later runs reuse whatever's already in the daemon's
//! store) is assumed available and NOT treated as skippable: a pull
//! failure is a real failure here, not an environment-setup gap.
//!
//! [`serve_mlx_safetensors_model`], [`serve_vllm_safetensors_model`] and
//! [`serve_sglang_safetensors_model`] are the tests in this file that
//! aren't about a third-party integration at all: they exercise `llmman
//! serve`'s own safetensors backends — `mlx_lm.server` (see
//! `cmd::serve::backend::use_mlx_for_safetensors`), `vllm` and `sglang`
//! (`LLMMAN_SAFETENSORS_ENGINE`) — directly via `llmman run`, against a
//! real safetensors model. Like every other test here they skip
//! themselves — rather than failing — when their own prerequisite (the
//! engine on `PATH`; for mlx, Apple Silicon macOS too) isn't met. The
//! vllm and sglang ones run a daemon of their own on a fresh port (the
//! engine choice is daemon-wide environment) — see
//! `serve_with_engine`. So does [`serve_ds4_gguf_model`], for
//! `ds4-server`.
//!
//! `llmman serve` is a process-wide singleton bound to a single loopback
//! port (127.0.0.1:17434 by default, or wherever `LLMMAN_HOST` points —
//! see `daemon::server`/`daemon::bind_addr`), so these tests can't
//! isolate their own daemon instance from each other or from one already
//! running on the machine: `llmman launch` (via `daemon::ensure_server`)
//! just reuses whatever's already listening there, preloaded with
//! whichever model first asked for it. What each test *does* isolate is
//! `HOME` (and so each integration's own config directory), by pointing
//! its child process at a fresh temp directory. `SERIAL` below keeps
//! these tests from running concurrently regardless, both to avoid
//! racing to spawn that one shared daemon and to keep real model
//! launches from competing for the same GPU/CPU at once.
//!
//! Not run as part of `cargo build`, and not run by the `test` job in
//! `.github/workflows/ci.yml` (that job only runs the in-crate
//! `#[cfg(test)]` unit tests) — this file is its own separate `e2e` job
//! there instead. To run it locally, invoke it explicitly:
//!
//!   cargo test --release --test launch_e2e -- --nocapture --test-threads=1
//!
//! # Regressions this file guards against
//!
//! All three were found by actually running these exact commands against
//! a real model, not by inspection:
//!
//!   - `claude`: real Claude Code sessions inject a second `role:"system"`
//!     message later in the conversation (e.g. an available-agents/skills
//!     reminder) in addition to its leading system prompt. Qwen3.5's chat
//!     template raises a hard Jinja error ("System message must be at the
//!     beginning") the moment that happens, so every real multi-turn
//!     request 500'd and Claude Code retried in a loop until giving up —
//!     fixed in `cmd::serve::anthropic::handle_anthropic_messages` by
//!     folding every system-role turn into one leading message.
//!   - `codex`: the config an older llmman wrote (a `[profiles.llmman]`
//!     table in `config.toml`) is a format current codex (0.134+) refuses
//!     to load at all, fixed by stripping it (`codex::prepare_codex_config`)
//!     and passing the provider as `-c` overrides instead.
//!   - `codex`: real `codex exec` always includes Responses-API tool
//!     entries llama-server's `/v1/responses` rejects outright
//!     (`"'type' of tool must be 'function'"` for a `"namespace"`-typed
//!     sub-agent tool bundle, and for the bare `{"type":"web_search"}`
//!     entry). Real `codex exec` also always carries a `developer`-role
//!     item alongside its top-level `instructions`, which llama-server's
//!     own Responses conversion turns into a second, misplaced
//!     `system`-role chat message (a confirmed, unresolved upstream
//!     llama.cpp gap — see ggml-org/llama.cpp#20733/#23423). Both are
//!     fixed because llama-server never gets a Responses request:
//!     `wire::responses::from_responses_request` translates it to a chat
//!     completion, and `wire::openai::consolidate_chat_system_messages`
//!     merges its system messages into one.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The exact short name every `llmman launch ... --model` invocation in
/// this suite uses, resolves (via `resolve`, the same path
/// real CLI usage takes) to `docker.io/ai/qwen3.5:0.8b`, a ~740MB Q4_K_M
/// quantization small enough to pull and run within a normal test
/// timeout.
const MODEL: &str = "qwen3.5:0.8b";

/// A short, literal prompt every integration is asked to answer. Kept
/// deliberately simple: the small quantized model's answer quality isn't
/// what's under test here, the launch/env/config plumbing is.
const PROMPT: &str = "Reply with exactly the single word: pong";

/// How long a single command (an `llmman launch` invocation, or
/// `warm_model`'s `llmman run`) may run before these tests give up and
/// fail it as hung, rather than waiting forever. This has to comfortably
/// cover a cold pull of the ~740MB model plus llama-server startup, which
/// only happens once per fresh daemon (in `warm_model`, not in every
/// individual test) — but that one pull is a real download over
/// whatever network the daemon's machine has, so this is generous rather
/// than tight: a CI run has already hit the low end of plausible pull
/// times at 300s.
const TIMEOUT: Duration = Duration::from_secs(600);

/// Serializes the tests in this file: they'd otherwise run in parallel
/// threads (the default `cargo test` behavior) and race to spawn
/// `llmman serve` for the one shared daemon slot every `llmman launch`
/// invocation targets (see the module doc comment).
static SERIAL: Mutex<()> = Mutex::new(());

/// Locks [`SERIAL`], recovering from poisoning instead of panicking with
/// an opaque `PoisonError` (via the default `.lock().unwrap()`) — this
/// mutex only ever guards *ordering*, never any data an earlier panicking
/// test could have left inconsistent (its payload is `()`), so there's
/// nothing to actually protect against here. Without this, one test
/// legitimately failing (including via `launch_and_assert`'s own retries
/// being exhausted) poisons the lock for the remaining two, which then
/// fail with a meaningless `PoisonError` instead of ever getting to run
/// and report their own real result — exactly what happened live in CI:
/// a `launch_claude_with_model` failure took down `launch_codex_with_model`
/// and `launch_opencode_with_model` too, hiding whether either of *those*
/// would have actually passed on their own.
fn lock_serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `warm_model`'s outcome, kept so a failed warm-up reaches every later test: a
/// panic inside `Once::call_once` poisoned it (CI run 49661603335: 26 tests).
static WARM: Mutex<Option<Result<(), String>>> = Mutex::new(None);

/// The window `warm_model` loaded `MODEL` with; see [`restore_model_window`].
static DEFAULT_WINDOW: OnceLock<u64> = OnceLock::new();

/// The `llmman` binary every test in this file launches.
///
/// CI (see `.github/workflows/ci.yml`'s e2e job) installs the exact
/// binary `cargo build` just produced via the real `install.sh`/
/// `install.ps1` scripts (fetched from https://llmmanorg.github.io/)
/// before running this suite, then points
/// `LLMMAN_E2E_BIN` at the resulting installed copy (`~/.local/bin/llmman`
/// on Unix, `%LOCALAPPDATA%\Microsoft\WindowsApps\llmman.exe` on Windows)
/// — so what's actually under test is the same installed artifact a real
/// user's `curl ... | sh`/`irm ... | iex` produces, not just whatever
/// `cargo build` itself dropped in `target/`, closing the gap between
/// this suite and how llmman is actually obtained in practice.
///
/// Falls back to Cargo's own `CARGO_BIN_EXE_llmman` (the pre-existing
/// behavior) when that env var isn't set, so a plain local
/// `cargo test --release --test launch_e2e` (see this file's own module
/// doc comment) keeps working without requiring the installer to have
/// been run first.
fn llmman_bin() -> PathBuf {
    match std::env::var_os("LLMMAN_E2E_BIN") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env!("CARGO_BIN_EXE_llmman")),
    }
}

/// True if `bin` resolves on `PATH` — enough for test-skip purposes
/// without depending on llmman's own (private) `launch::find_on_path`.
/// Mirrors that function's own Windows handling (see its doc comment):
/// a bare name on Windows is checked against `.exe`/`.cmd`/`.bat`, not
/// just the bare file itself, since every integration under test here is
/// installed via `npm install -g` — which on Windows never produces a
/// bare, extension-less file — and this needs to agree with what
/// `find_on_path` can actually locate. A test skipping here despite the
/// CLI being on `PATH` (or, worse, not skipping and then hitting
/// `find_on_path`'s own "not installed" error inside `llmman launch`)
/// would both be this check silently drifting from that one.
fn on_path(bin: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    if cfg!(windows) {
        const EXTS: &[&str] = &["exe", "cmd", "bat"];
        std::env::split_paths(&path).any(|dir| {
            EXTS.iter()
                .any(|ext| dir.join(format!("{bin}.{ext}")).is_file())
        })
    } else {
        std::env::split_paths(&path).any(|dir| dir.join(bin).is_file())
    }
}

/// A fresh, unique temp `HOME` for one test's child process — isolates
/// each integration's own config directory (`~/.claude`, `~/.codex`,
/// `~/.config/opencode`) both from the real developer's and from the
/// other tests in this file.
fn fresh_home(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("llmman-e2e-{label}-{nanos}"));
    std::fs::create_dir_all(&dir).expect("create temp HOME");
    dir
}

/// `home`'s `XDG_DATA_HOME`, with llmman's folder in it: without one, on a
/// Windows machine whose own data folder holds data, every command prints a
/// note about the move, and a test that reads the agent's stderr sees it.
fn data_home(home: &Path) -> PathBuf {
    let dir = home.join(".local").join("share");
    std::fs::create_dir_all(dir.join("llmman")).expect("create llmman's data folder");
    dir
}

/// Returns the last `n` bytes of `buf` as a lossy string, prefixed with an
/// ellipsis marker when truncated — used by spawn_with_timeout's
/// heartbeat to show recent output without the printed heartbeat itself
/// growing unboundedly as a slow child produces more and more of it.
/// (The "bytes total" in that marker is really "bytes retained": the
/// buffer itself is capped — see [`READER_BUF_CAP`].)
fn tail_str(buf: &VecDeque<u8>, n: usize) -> String {
    let tail: Vec<u8> = buf
        .iter()
        .skip(buf.len().saturating_sub(n))
        .copied()
        .collect();
    if buf.len() > n {
        format!(
            "...<{} bytes total>...{}",
            buf.len(),
            String::from_utf8_lossy(&tail)
        )
    } else {
        String::from_utf8_lossy(&tail).into_owned()
    }
}

/// Kills `child` *and every descendant it spawned*, not just the direct
/// child process itself. `Child::kill` alone is not enough for any
/// command in this file: `llmman launch <integration>` execs a real
/// third-party CLI (which itself spawns more — codex runs a `node`
/// child), and `llmman run` auto-starts a daemon. Killing only the
/// direct child leaves those descendants running — and, worse, still
/// holding inherited handles to the stdout/stderr pipes this harness
/// reads, so the pipes never reach EOF (see `collect_reader`).
///
/// Directly observed in CI (x86_64 linux/docker, run 31772215140): a
/// `codex exec` whose small model degenerated into an endless agent loop
/// survived `child.kill()` of its `llmman launch` parent at the 600s
/// timeout, kept the pipe open, and the old unconditional
/// `stdout_thread.join()` then blocked forever — so the timeout panic
/// (and all its diagnostics) never fired and the whole job ran into the
/// workflow's 45-minute kill instead. Same failure class as the Windows
/// handle-inheritance hang documented at length in `src/daemon.rs`
/// (`disable_std_handle_inheritance`), new vector.
///
/// Unix: the child is spawned into its own process group (see
/// `spawn_with_timeout`), so one `kill(-pgid, SIGKILL)` takes out the
/// entire tree atomically — every descendant is in that group unless it
/// deliberately escaped (llmman's own daemon does, by design; it doesn't
/// inherit these pipes on any platform, so it can't wedge the readers).
/// Windows: `taskkill /T /F` walks and kills the tree by parent PID.
fn kill_process_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        // The child was put in its own process group via
        // `process_group(0)`, so its pgid == its pid.
        unsafe {
            libc::kill(-(child.id() as i32), libc::SIGKILL);
        }
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Upper bound on how many bytes of one stream's output a reader thread
/// retains — generous (a passing run of anything in this file produces
/// kilobytes, even with opencode's `--log-level DEBUG` on), but *finite*,
/// because a reader thread's lifetime isn't reliably bounded: when
/// `collect_reader` gives up on a thread still blocked in `read()`, that
/// thread is detached, not terminated (safe Rust has no way to kill it),
/// and it keeps appending for as long as some descendant that escaped
/// `kill_process_tree` keeps the pipe's write end open and keeps
/// writing. That was always true, but it used to not matter: a timeout
/// panicked, the test process died, and any detached reader died with
/// it. Now that `launch_and_assert` *retries* a timed-out attempt, a
/// detached reader from a previous attempt can outlive it (each attempt
/// gets fresh pipes/buffers/threads, so its output can never leak into a
/// later attempt's assertions — only this cap's worth of memory), so an
/// endlessly-writing zombie must be able to cost at most this much, not
/// grow without bound for the rest of the test binary's life.
const READER_BUF_CAP: usize = 4 * 1024 * 1024;

/// Appends `chunk` to `buf`, discarding the *oldest* bytes to stay under
/// [`READER_BUF_CAP`] — the newest output is what every consumer here
/// wants: the heartbeat and the timeout diagnostics print tails, and the
/// "pong" assertion looks for the model's final answer.
///
/// `buf` is a `VecDeque` precisely so this stays cheap once the cap is
/// hit: dropping bytes off a `VecDeque`'s front just advances its head
/// index (it's a ring buffer), where the equivalent `Vec::drain(..n)`
/// would memmove the entire ~4 MiB retained tail down on *every* append
/// — per 4 KiB read, a ~1000x write amplification handed to exactly the
/// endlessly-writing zombie descendant this cap exists to contain,
/// converting the unbounded-memory problem into a busy-CPU one.
fn append_capped(buf: &Mutex<VecDeque<u8>>, chunk: &[u8]) {
    let mut buf = buf.lock().unwrap();
    // A single chunk larger than the whole cap can't happen with the 4 KiB
    // reads below, but don't rely on that from here.
    let chunk = &chunk[chunk.len().saturating_sub(READER_BUF_CAP)..];
    let excess = (buf.len() + chunk.len()).saturating_sub(READER_BUF_CAP);
    buf.drain(..excess);
    buf.extend(chunk);
}

/// Spawns the background thread that drains one of the child's output
/// pipes into a shared (capped — see [`append_capped`]) buffer until EOF
/// or a read error. See the comment above the call sites in
/// `try_spawn_with_timeout` for why draining must happen live on a
/// thread rather than after the child exits.
fn spawn_reader(
    mut pipe: impl Read + Send + 'static,
    buf: Arc<Mutex<VecDeque<u8>>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => append_capped(&buf, &chunk[..n]),
                // A signal landing mid-read isn't EOF — retry, per the
                // standard EINTR contract.
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                // Any other error still ends draining (there's nothing
                // useful to do with a broken pipe from here, and the
                // output captured so far is worth returning either way),
                // but say so: a truncated capture that *looked* like a
                // clean EOF would send whoever reads the resulting
                // diagnostics down the wrong path.
                Err(e) => {
                    eprintln!("[spawn_reader] pipe read failed (treating as EOF): {e}");
                    break;
                }
            }
        }
    })
}

/// Collects one reader thread's buffer, waiting at most `grace` for the
/// thread to see EOF — never unboundedly, because EOF is only guaranteed
/// if *every* process holding the pipe's write end has exited, which is
/// exactly the invariant that has now failed twice in this suite's
/// history (the Windows daemon handle-inheritance leak in
/// `src/daemon.rs`, and the surviving-`codex`-descendant hang this
/// bounded wait was added for — see `kill_process_tree`). If the thread
/// hasn't finished within `grace`, it's left detached (it parks in a
/// blocking `read()` costing nothing) and whatever output made it into
/// the shared buffer so far is returned — losing at most the final
/// unflushed chunk from a process that's being killed anyway, instead of
/// losing the timeout panic (and the whole job) to an unkillable wait.
fn collect_reader(
    thread: std::thread::JoinHandle<()>,
    buf: &Arc<Mutex<VecDeque<u8>>>,
    grace: Duration,
) -> Vec<u8> {
    let deadline = Instant::now() + grace;
    while !thread.is_finished() {
        if Instant::now() >= deadline {
            eprintln!(
                "[collect_reader] reader thread still blocked after {grace:?} — \
                 a killed process's descendant is likely still holding the pipe's \
                 write end; proceeding with the output captured so far"
            );
            return buf.lock().unwrap().iter().copied().collect();
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    thread.join().expect("join reader thread");
    Vec::from(std::mem::take(&mut *buf.lock().unwrap()))
}

/// A launch attempt that hit its deadline and was killed — carries the
/// fully formatted diagnostics (description, timeout, and both output
/// tails) so the caller can either panic with them verbatim
/// ([`spawn_with_timeout`]) or print them and retry
/// ([`launch_and_assert`]).
struct TimedOut {
    message: String,
}

/// Runs `cmd`, waiting up to `timeout` and killing (then panicking with
/// `description` in the message) it — *and its entire process tree*, see
/// `kill_process_tree` — if it hasn't exited by then. Thin panicking
/// wrapper over [`try_spawn_with_timeout`], for callers (`warm_model`)
/// for which a timeout is immediately fatal rather than retryable.
fn spawn_with_timeout(cmd: Command, timeout: Duration, description: &str) -> std::process::Output {
    try_spawn_with_timeout(cmd, timeout, description)
        .unwrap_or_else(|timed_out| panic!("{}", timed_out.message))
}

/// Runs `cmd`, waiting up to `timeout` and killing it — *and its entire
/// process tree*, see `kill_process_tree` — if it hasn't exited by then,
/// returning `Err(TimedOut)` instead of panicking so the caller decides
/// whether a timeout is fatal or retryable. stdout/stderr are drained on
/// background threads while polling for exit, rather than read only
/// after the child finishes, so a chatty child can't deadlock on a full
/// pipe buffer before the timeout ever gets a chance to fire.
fn try_spawn_with_timeout(
    mut cmd: Command,
    timeout: Duration,
    description: &str,
) -> Result<std::process::Output, TimedOut> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group (Unix): makes the whole descendant tree killable
    // as one unit at the timeout — see kill_process_tree.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {description}: {e}"));
    // Kept permanently (not removed once the investigation that added it
    // concluded — see this repo's own git history): a real Windows/macOS
    // hang in this file once showed only a bare "still running" heartbeat
    // with no insight into what the child itself was doing at that point
    // — its own stdout/stderr used to only become visible once it exited
    // (or was killed at the timeout), by which point a forceful GH
    // Actions job cancellation (the outer timeout-minutes, not this
    // function's own) can lose the last several minutes of log output
    // entirely. Reading into shared buffers the heartbeat can peek at
    // live (rather than only handing them back once each reader thread's
    // `read_to_end` finally returns) means a hung/slow child's progress
    // up to the very last heartbeat before that happens stays visible
    // even if everything after it is lost — useful for whatever the next
    // one of these turns out to be, not just the one this was built for.
    eprintln!(
        "[spawn_with_timeout] pid={} spawned: {description}",
        child.id()
    );
    let stdout_pipe = child.stdout.take().expect("child stdout");
    let stderr_pipe = child.stderr.take().expect("child stderr");
    let stdout_buf = Arc::new(Mutex::new(VecDeque::new()));
    let stderr_buf = Arc::new(Mutex::new(VecDeque::new()));
    let stdout_thread = spawn_reader(stdout_pipe, Arc::clone(&stdout_buf));
    let stderr_thread = spawn_reader(stderr_pipe, Arc::clone(&stderr_buf));

    let start = Instant::now();
    let mut last_heartbeat = start;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child status") {
            eprintln!(
                "[spawn_with_timeout] pid={} exited after {:?}: {description}",
                child.id(),
                start.elapsed()
            );
            break status;
        }
        if last_heartbeat.elapsed() > Duration::from_secs(30) {
            last_heartbeat = Instant::now();
            eprintln!(
                "[spawn_with_timeout] pid={} still running after {:?}: {description}\n  stdout tail: {:?}\n  stderr tail: {:?}",
                child.id(),
                start.elapsed(),
                tail_str(&stdout_buf.lock().unwrap(), 300),
                tail_str(&stderr_buf.lock().unwrap(), 300),
            );
        }
        if start.elapsed() > timeout {
            // Kill the *whole tree*, then collect (bounded — see
            // collect_reader) whatever both readers captured before
            // panicking: what the process printed before it got stuck is
            // exactly what's needed to tell "genuinely still downloading/
            // loading a large model" apart from "stuck in a real hang"
            // from the outside, instead of a bare timeout message that
            // can't distinguish either. Neither step here may block
            // unboundedly: this panic *is* the test's failure report, and
            // anything that can postpone it indefinitely turns a 10-minute
            // failure into a diagnostics-free 45-minute job cancellation
            // (which is precisely what the old unconditional join did —
            // see kill_process_tree).
            kill_process_tree(&mut child);
            let stdout = String::from_utf8_lossy(&collect_reader(
                stdout_thread,
                &stdout_buf,
                Duration::from_secs(5),
            ))
            .into_owned();
            let stderr = String::from_utf8_lossy(&collect_reader(
                stderr_thread,
                &stderr_buf,
                Duration::from_secs(5),
            ))
            .into_owned();
            return Err(TimedOut {
                message: format!(
                    "{description} did not finish within {timeout:?} — likely a hang\n\
                     --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
                ),
            });
        }
        std::thread::sleep(Duration::from_millis(200));
    };

    // Bounded here too (generously — the child has already *exited*, so
    // EOF is normally immediate): a well-behaved run must not lose output
    // to a tight grace period, but a leaked write end from some surviving
    // grandchild must not be able to wedge a *successful* run either.
    let stdout = collect_reader(stdout_thread, &stdout_buf, Duration::from_secs(30));
    let stderr = collect_reader(stderr_thread, &stderr_buf, Duration::from_secs(30));
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

/// Forces `MODEL` to be pulled and fully loaded — via `llmman run`, our
/// own trusted client, never a third-party CLI — before any of this
/// file's tests hand off to one. Real third-party AI-SDK-based clients
/// (opencode's included) have been observed to retry a failed connection
/// indefinitely rather than giving up on it, so if one of them happens to
/// be the first to reach the daemon while `MODEL` is still on its way in
/// (a cold pull of ~740MB, plus llama-server startup), any transient
/// connection hiccup during that window risks wedging that client forever
/// — a failure this suite can only detect (via each test's own `TIMEOUT`),
/// never recover from. Paying that cold-start cost here first, against
/// code this suite controls, removes the window entirely: by the time any
/// test execs a real integration, `MODEL` has already answered a real
/// prompt successfully at least once.
///
/// `--think false`: qwen3.5's thinking mode has been observed (directly,
/// against a real windows-2025/macos-15 run — see this repo's own git
/// history) to occasionally degenerate into repeating the same handful of
/// reasoning sentences indefinitely instead of ever reaching an answer,
/// hanging this warm-up for the full `TIMEOUT` and failing `WARM` for
/// every other test in the same run. That failure mode lives entirely
/// inside the "Thinking:" block this flag skips outright.
///
/// `--num-predict 64`: disabling thinking alone turned out not to be
/// enough — a *second*, real windows-2025 run (this one with `--think
/// false` already in effect) still hung the full `TIMEOUT`, this time
/// repeating a single token in the actual answer instead of inside a
/// thinking block. Nothing about *why* a small quantized model's sampling
/// might degenerate is reliably preventable from here; a hard ceiling on
/// how many tokens it's even allowed to generate is. 64 is generous for
/// this file's own PROMPT (a literal one-word answer) while still capping
/// a worst-case degenerate run at a few seconds, not `TIMEOUT`'s full 600.
///
/// Neither flag is used for the three real per-integration launches
/// below: they exercise real third-party clients exactly as a real user
/// would run them, unable to pass either flag those clients don't
/// themselves expose.
fn warm_model() {
    if let Err(why) = warmed(&WARM, run_warm_up) {
        panic!("the model warm-up failed (the first test to need it reported it first): {why}");
    }
    restore_model_window();
}

/// `work`'s result, from the first call: later calls get that same result
/// without running `work` again, a failure included.
fn warmed(
    state: &Mutex<Option<Result<(), String>>>,
    work: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get_or_insert_with(work)
        .clone()
}

/// The work behind [`warm_model`]. It reports a failure instead of
/// panicking, so [`WARM`] can keep it for every test that follows.
fn run_warm_up() -> Result<(), String> {
    eprintln!("[warm_model] starting");
    let output = reload_model("llmman run (model warm-up)")?;
    eprintln!("[warm_model] done, status={:?}", output.status);
    if !output.status.success() {
        return Err(format!(
            "llmman run {MODEL} {PROMPT:?} (model warm-up) failed (status: {:?})\n\
             --- stdout ---\n{}\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        ));
    }
    // Only a measured window is a baseline, so a transient miss is retried.
    let window = (0..3).find_map(|attempt| {
        if attempt > 0 {
            std::thread::sleep(Duration::from_secs(1));
        }
        llmman::daemon::running_context_length(&model_reference())
    });
    match window {
        Some(window) => {
            let _ = DEFAULT_WINDOW.set(window);
        }
        None => eprintln!("[warm_model] no context window reported; not restoring it"),
    }
    Ok(())
}

/// `MODEL` as the daemon names it, which is how `/api/ps` lists it.
fn model_reference() -> String {
    llmman::shortnames::resolve(MODEL).expect("MODEL resolves")
}

/// Unloads `MODEL` and loads it again with `llmman run`, at the daemon's
/// own window. A live daemon that will not unload it would hand back the
/// old window, so that is an error; no daemon yet is fine, the run starts one.
fn reload_model(description: &str) -> Result<std::process::Output, String> {
    if llmman::daemon::server_alive() {
        llmman::daemon::unload(&model_reference())
            .map_err(|error| format!("unloading {MODEL} failed: {error:#}"))?;
    }
    retry_registry_flake(description, registry_retry_delay, || {
        run_model_prompt(TIMEOUT, description, true).map_err(|timed_out| timed_out.message)
    })
}

/// Tries of a `llmman run` that pulls from Docker Hub; see [`registry_pull_flake`].
const REGISTRY_ATTEMPTS: u32 = 4;

/// The wait after the `attempt`th refusal: 30 s, 60 s, 120 s (no `Retry-After` reaches us).
fn registry_retry_delay(attempt: u32) -> Duration {
    Duration::from_secs(30 << (attempt - 1))
}

/// Whether `stderr` shows the registry refusing a pull before any layer came
/// down (a 403 from its token endpoint, `toomanyrequests`). A bare "too many
/// requests" counts only beside a pull stage in the same stderr, so a 429 from
/// the llmman daemon is not retried.
fn registry_pull_flake(stderr: &str) -> bool {
    const PULL_STAGES: [&str; 6] = [
        ": resolve: ",
        ": create fetcher: ",
        ": fetch manifest: ",
        ": fetch config: ",
        ": fetch layer ",
        "unexpected status from ",
    ];
    let stderr = stderr.to_lowercase();
    let registry_reply = [
        "failed to fetch oauth token",
        "toomanyrequests",
        "too many failed login attempts",
    ]
    .iter()
    .any(|shape| stderr.contains(shape));
    registry_reply
        || (stderr.contains("too many requests")
            && PULL_STAGES.iter().any(|stage| stderr.contains(stage)))
}

/// Runs `run` again after `delay(attempt)` while it fails with a
/// [`registry_pull_flake`], up to [`REGISTRY_ATTEMPTS`] runs. Any other failure,
/// a timeout, and the last refusal are returned as they came.
fn retry_registry_flake<E>(
    description: &str,
    delay: impl Fn(u32) -> Duration,
    mut run: impl FnMut() -> Result<std::process::Output, E>,
) -> Result<std::process::Output, E> {
    let mut attempt = 1;
    loop {
        let output = run()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        if output.status.success() || attempt >= REGISTRY_ATTEMPTS || !registry_pull_flake(&stderr)
        {
            return Ok(output);
        }
        let wait = delay(attempt);
        eprintln!(
            "[test] {description}: the registry refused the pull (attempt {attempt}/\
             {REGISTRY_ATTEMPTS}); retrying in {wait:?}\n{stderr}"
        );
        std::thread::sleep(wait);
        attempt += 1;
    }
}

/// Reloads `MODEL` unless it has at least the window `warm_model` gave it.
///
/// The daemon is shared, and a request that names `num_ctx` reloads the
/// model at that window for every later request too (#684). Cline's Ollama
/// provider sends 32768, so later tests ran at an eighth of the warmed
/// 262144: Hermes refuses a window under 64K, and the qwen test's prompts
/// overflow it. A failed reload is logged and left for the test to hit.
fn restore_model_window() {
    let Some(&default) = DEFAULT_WINDOW.get() else {
        return;
    };
    let model = model_reference();
    // Read-only. An unknown window (idle, or `/api/ps` failed) reloads too,
    // which loads an idle model at the default.
    let window = llmman::daemon::running_context_length(&model);
    if window.is_some_and(|window| window >= default) {
        return;
    }
    eprintln!(
        "[restore_model_window] {model} has a window of {window:?}, want {default}+; reloading"
    );
    match reload_model("llmman run (model window restore)") {
        Ok(output) if output.status.success() => {}
        Ok(output) => eprintln!(
            "[restore_model_window] reload failed (status: {:?})\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(message) => eprintln!("[restore_model_window] {message}"),
    }
    eprintln!(
        "[restore_model_window] window is now {:?}",
        llmman::daemon::running_context_length(&model)
    );
}

/// `llmman run MODEL PROMPT` with `warm_model`'s guard flags, bounded by
/// `timeout`. Without `autostart` it only talks to a running daemon.
fn run_model_prompt(
    timeout: Duration,
    description: &str,
    autostart: bool,
) -> Result<std::process::Output, TimedOut> {
    let mut cmd = Command::new(llmman_bin());
    cmd.arg("run")
        .arg(MODEL)
        .arg("--think")
        .arg("false")
        .arg("--num-predict")
        .arg("64")
        .arg(PROMPT);
    if !autostart {
        cmd.env(llmman::daemon::NO_AUTOSTART_VAR, "1");
    }
    try_spawn_with_timeout(cmd, timeout, description)
}

/// Does the daemon that is running answer our own client? Yes means the
/// third-party CLI was the slow or failing party; no means a daemon stall
/// or death, which a test must report. It never starts a daemon, or a dead
/// one would look alive; `warm_model`'s run is the one that starts it.
fn daemon_still_answers(integration: &str) -> bool {
    match run_model_prompt(
        Duration::from_secs(180),
        &format!("llmman run (daemon probe after {integration} failed or timed out)"),
        false,
    ) {
        Ok(output) if output.status.success() => true,
        Ok(output) => {
            eprintln!(
                "[test] {integration}: daemon probe failed (status: {:?})\n--- stderr ---\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            false
        }
        Err(timed_out) => {
            eprintln!(
                "[test] {integration}: daemon probe hung\n{}",
                timed_out.message
            );
            false
        }
    }
}

/// Unloads [`MODEL`] after a client was killed at its timeout: its request keeps
/// running in llama-server and slowed the next test (CI run 49786854012).
/// Best effort; the next `warm_model` loads the model again.
fn stop_abandoned_requests(integration: &str) {
    if !llmman::daemon::server_alive() {
        return;
    }
    let reference = model_reference();
    match llmman::daemon::unload(&reference) {
        Err(error) => {
            eprintln!(
                "[test] {integration}: unloading {MODEL} after the timeout failed: {error:#}"
            );
            return;
        }
        Ok(false) => {
            eprintln!("[test] {integration}: {MODEL} was not loaded after the timeout");
            return;
        }
        Ok(true) => {}
    }
    let start = Instant::now();
    let mut listed = llmman::daemon::running_context_length(&reference).is_some();
    while listed && start.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(500));
        listed = llmman::daemon::running_context_length(&reference).is_some();
    }
    let outcome = if listed {
        "is still listed as loaded"
    } else {
        "is no longer listed as loaded"
    };
    eprintln!(
        "[test] {integration}: unload sent after the timeout; {MODEL} {outcome} after {:?}",
        start.elapsed()
    );
}

/// The shared daemon's output from one launch attempt on: its llama-server
/// timings, the only record of why a launch was slow. Each attempt runs
/// under a fresh `HOME`, but the daemon does not: on Linux CI it is the
/// install script's systemd user unit (`llmman.service`), whose output
/// goes to the journal; elsewhere it is whatever `ensure_server` spawned,
/// writing `serve.log` under this process's own data directory.
struct DaemonLog {
    /// `journalctl --since` for the systemd unit, when it is active.
    journal_since: Option<String>,
    /// `serve.log`, its length and its first bytes when the attempt began.
    serve_log: Option<(PathBuf, u64, Vec<u8>)>,
}

impl DaemonLog {
    fn mark() -> Self {
        let journal_since = (cfg!(target_os = "linux")
            && Command::new("systemctl")
                .args(["--user", "is-active", "--quiet", "llmman.service"])
                .status()
                .is_ok_and(|s| s.success()))
        .then(|| {
            // Microseconds, since a retry starts right after the attempt
            // before it.
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            format!("@{}.{:06}", now.as_secs(), now.subsec_micros())
        });
        // Where `ensure_server` puts it: next to the store.
        let serve_log = llmman::promptlog::beside_store("serve.log")
            .ok()
            .map(|path| {
                let bytes = std::fs::read(&path).unwrap_or_default();
                let head = bytes[..bytes.len().min(256)].to_vec();
                (path, bytes.len() as u64, head)
            });
        Self {
            journal_since,
            serve_log,
        }
    }

    /// What the daemon wrote since [`DaemonLog::mark`].
    fn since(&self) -> String {
        let mut text = String::new();
        if let Some(since) = &self.journal_since {
            if let Ok(out) = Command::new("journalctl")
                .args(["--user", "-u", "llmman.service", "--no-pager", "-o", "cat"])
                .args(["--since", since])
                .output()
            {
                text.push_str(&String::from_utf8_lossy(&out.stdout));
            }
        }
        if let Some((path, start, head)) = &self.serve_log {
            if let Ok(bytes) = std::fs::read(path) {
                // A new daemon rotates serve.log before it starts, so a file
                // that no longer begins as it did at the mark (or is shorter)
                // is a replacement, all of it written during the attempt.
                let start = if (bytes.len() as u64) < *start || !bytes.starts_with(head) {
                    0
                } else {
                    *start as usize
                };
                text.push_str(&String::from_utf8_lossy(&bytes[start..]));
            }
        }
        text
    }
}

/// One line totalling llama-server's per-request `print_timing` lines:
/// how much prompt it prefilled, and how fast. `None` without any.
fn timing_summary(log: &str) -> Option<String> {
    // "... | prompt eval time =   20.78 ms /    47 tokens (...)"
    let parse = |line: &str, key: &str| -> Option<(f64, u64)> {
        let rest = line.split_once(key)?.1.trim_start().strip_prefix('=')?;
        let (ms, rest) = rest.split_once("ms /")?;
        let tokens = rest.split_whitespace().next()?;
        Some((ms.trim().parse().ok()?, tokens.parse().ok()?))
    };
    let (mut requests, mut prompt, mut generated) = (0, (0.0, 0), (0.0, 0));
    for line in log.lines() {
        if let Some((ms, n)) = parse(line, "prompt eval time") {
            requests += 1;
            prompt = (prompt.0 + ms, prompt.1 + n);
        } else if let Some((ms, n)) = parse(line, "eval time") {
            generated = (generated.0 + ms, generated.1 + n);
        }
    }
    if requests == 0 {
        return None;
    }
    let rate = |(ms, n): (f64, u64)| {
        if ms > 0.0 {
            n as f64 / (ms / 1000.0)
        } else {
            0.0
        }
    };
    Some(format!(
        "{requests} request(s); prompt eval {} tokens in {:.1}s ({:.0} tok/s); \
         generated {} tokens in {:.1}s ({:.0} tok/s)",
        prompt.1,
        prompt.0 / 1000.0,
        rate(prompt),
        generated.1,
        generated.0 / 1000.0,
        rate(generated),
    ))
}

/// A bounded excerpt of the daemon's output for a log that must stay
/// readable: the last 40 llama-server timing and slot lines, then the last
/// 50 lines of all, each cut at 300 characters.
fn daemon_log_excerpt(log: &str) -> String {
    const MARKERS: &[&str] = &[
        "print_timing",
        "launch_slot_",
        "release:",
        "cancel task",
        "prompt processing",
        "n_ctx_slot",
    ];
    let lines: Vec<&str> = log.lines().collect();
    let tail_start = lines.len().saturating_sub(50);
    let timing: Vec<&str> = lines[..tail_start]
        .iter()
        .filter(|l| MARKERS.iter().any(|m| l.contains(m)))
        .copied()
        .collect();
    let mut out = String::new();
    for line in timing[timing.len().saturating_sub(40)..]
        .iter()
        .chain(&lines[tail_start..])
    {
        let cut: String = line.chars().take(300).collect();
        out.push_str(&cut);
        out.push('\n');
    }
    out
}

/// The one-line llama-server timing summary for a launch that passed.
fn print_timing_summary(integration: &str, log: &DaemonLog) {
    if let Some(summary) = timing_summary(&log.since()) {
        eprintln!("[test] {integration}: llama-server: {summary}");
    }
}

/// Prints what the daemon wrote during an attempt that did not pass.
fn report_daemon_log(integration: &str, log: &DaemonLog) {
    let text = log.since();
    if text.trim().is_empty() {
        eprintln!("[test] {integration}: the daemon wrote nothing during this attempt");
        return;
    }
    if let Some(summary) = timing_summary(&text) {
        eprintln!("[test] {integration}: llama-server: {summary}");
    }
    eprintln!(
        "[test] {integration}: daemon output during this attempt (excerpt):\n{}",
        daemon_log_excerpt(&text)
    );
}

/// `llmman launch <integration> --model qwen3.5:0.8b <launch_flags> --
/// <extra_args>` with `home` as its `HOME`, and every directory an
/// integration keeps its state in under it.
fn launch_command(
    home: &Path,
    integration: &str,
    launch_flags: &[&str],
    extra_args: &[&str],
) -> Command {
    let mut cmd = Command::new(llmman_bin());
    cmd.arg("launch")
        .arg(integration)
        .arg("--model")
        .arg(MODEL)
        .args(launch_flags);
    if !extra_args.is_empty() {
        cmd.arg("--").args(extra_args);
    }
    cmd.env("HOME", home)
        .env("USERPROFILE", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", data_home(home))
        .env("XDG_STATE_HOME", home.join(".local/state"))
        // Set, not cleared: a `QWEN_HOME` (or `GROK_HOME`, `CLINE_DIR`) in
        // the developer's shell would send the settings a launch writes
        // past this `HOME`, and on Windows `dirs::home_dir` reads neither
        // `HOME` nor `USERPROFILE`.
        .env("QWEN_HOME", home.join(".qwen"))
        .env("GROK_HOME", home.join(".grok"))
        .env("CLINE_DIR", home.join(".cline"))
        .env("COPILOT_HOME", home.join(".copilot"))
        .env("VIBE_HOME", home.join(".vibe"))
        .env("PI_CODING_AGENT_DIR", home.join(".pi").join("agent"))
        // goose asks before each tool call otherwise, and a headless run
        // has nobody to answer. Granted here, not by `launch goose`:
        // auto-approving an agent's writes is the user's call.
        .env("GOOSE_MODE", "auto")
        // AGY's background updater replaces its binary in place (seen
        // within a minute of a first run), so without this a retry would
        // run a different AGY than the one CI installed and checksummed.
        .env("AGY_CLI_DISABLE_AUTO_UPDATE", "true")
        // Cline likewise reinstalls itself as `latest` (CI's pinned 2.18.0
        // became 3.0.x within ~20s), so a retry ran a different Cline.
        .env("CLINE_NO_AUTO_UPDATE", "1")
        // Muse Code's `muse` script updates its binary in the background,
        // so a retry could run a different one.
        .env("MUSE_NO_AUTO_UPDATE", "1")
        // uv's cache lives under `$HOME`, so a fresh `HOME` meant a cold one.
        .env("UV_CACHE_DIR", shared_uv_cache());
    cmd
}

/// The uv package cache every launch shares: `UV_CACHE_DIR` if set, else a
/// fixed directory under the temp dir.
fn shared_uv_cache() -> PathBuf {
    let dir = std::env::var_os("UV_CACHE_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir()
                .join("llmman-e2e-shared-cache")
                .join("uv")
        });
    std::fs::create_dir_all(&dir).expect("create the shared uv cache");
    dir
}

/// Hermes builds an isolated Python runtime for each fresh data root. This
/// runs it once, before the first attempt, under a throwaway `HOME`, so the
/// download lands in `shared_uv_cache` and not in an attempt's `TIMEOUT`.
/// The outcome is logged and ignored.
fn warm_integration_runtime(integration: &str, extra_args: &[&str]) {
    static HERMES: Once = Once::new();
    if integration != "hermes" {
        return;
    }
    warm_model();
    HERMES.call_once(|| {
        let home = fresh_home(&format!("{integration}-warmup"));
        let started = Instant::now();
        match run_launch(&home, integration, extra_args) {
            Ok(output) => eprintln!(
                "[test] {integration}: runtime warm-up took {:?} (status {:?})",
                started.elapsed(),
                output.status
            ),
            Err(timed_out) => {
                eprintln!(
                    "[test] {integration}: runtime warm-up timed out\n{}",
                    timed_out.message
                );
                stop_abandoned_requests(integration);
            }
        }
        let _ = std::fs::remove_dir_all(&home);
    });
}

/// Runs `llmman launch <integration> --model qwen3.5:0.8b -- <extra_args>`
/// with `home` as its `HOME`, returning `Err(TimedOut)` (rather than
/// panicking) if it had to be killed at `TIMEOUT` — see
/// `try_spawn_with_timeout` and `launch_and_assert` for who retries that
/// and why. The caller warms the model first (`warm_model`).
fn run_launch(
    home: &Path,
    integration: &str,
    extra_args: &[&str],
) -> Result<std::process::Output, TimedOut> {
    try_spawn_with_timeout(
        launch_command(home, integration, &[], extra_args),
        TIMEOUT,
        &format!("`llmman launch {integration} --model {MODEL} -- {extra_args:?}`"),
    )
}

/// Max retries for the "missing pong" shape (see [`launch_and_assert`]).
/// A *timeout* never retries, regardless of this constant — see below.
///
/// Previously bumped to 4 for `opencode` after CI run 32376290299, then
/// reverted once CI run 32633829292 showed the bump didn't help: a
/// degenerate sampling loop isn't fixed by more retries of the same 600s
/// budget, only delayed. That's also why timeouts no longer retry at all
/// (CI run 32726299596: two back-to-back 600s timeouts before a 11s
/// third attempt landed on the same non-failing outcome one immediate
/// timeout would have, 1200s slower).
const MAX_ATTEMPTS: u32 = 3;

/// Runs `llmman launch <integration> --model qwen3.5:0.8b -- <extra_args>`
/// (via [`run_launch`], fresh `HOME` per attempt) and asserts success and
/// that the reply contains "pong". Small-model sampling variance can
/// produce two failure shapes, handled differently:
///
///   - succeeded, but didn't say "pong" — retried up to [`MAX_ATTEMPTS`]:
///     cheap (a completed run, just wrong content) and retrying has a
///     real chance of a different, correct answer.
///   - killed at `TIMEOUT` — an endless agent loop (small-model sampling
///     degenerating under real concurrent batching, observed decoding
///     thousands of tokens at ~14 t/s on a CPU-only runner), or a slow
///     runner: aarch64 Linux prefills the same ~10k-token system prompt
///     at ~44 t/s where x86_64 does ~200 t/s (CI run 35602511987), so a
///     CLI needing several such requests per answer can't fit in
///     `TIMEOUT` there. NOT retried: a fresh `HOME` doesn't fix a slow
///     runner or the model's own sampling, and CI run 32633829292
///     already showed retrying this shape doesn't reliably help — only
///     costs more CI time.
///
/// A real regression (non-zero exit: a crash, a rejected request, a 500)
/// is never retried — it panics immediately via the `assert!` below, on
/// the first attempt, so a deterministic bug can't be masked or slowed
/// down by retries. The exception is a known agent-side failure the
/// daemon's output shows llmman did not cause (`known_agent_flake`), which
/// is retried like a missing "pong".
///
/// Exhausting attempts via only the two shapes above (never the
/// `assert!`) is logged loudly but does not panic: it's the model's own
/// sampling variance, not an llmman regression, so it must not turn CI
/// red on its own. The `strict` variants fail on the first shape (a CLI
/// that *completed* without saying "pong"); on a timeout they fail only
/// if `daemon_still_answers` finds the daemon stalled. CI run
/// 35602511987 went red on all six E2E targets through the two strict
/// tests timing out on these very shapes (cline on five, grok on one).
enum NonzeroDisposition {
    Reject,
    Retry,
    Accept,
}

fn launch_and_assert(integration: &str, extra_args: &[&str]) {
    launch_and_assert_with(
        integration,
        extra_args,
        |_stdout, _stderr| NonzeroDisposition::Reject,
        |_stdout| false,
        reply_contains_pong,
        false,
        |_home| {},
    );
}

/// [`launch_and_assert`], but a *completed* run that never said `pong`
/// is a test failure, and a timeout is one unless the daemon still
/// answers afterwards. Used where the integration is expected to be
/// deterministic enough that a zero exit without inference is not success.
fn launch_and_assert_strict(integration: &str, extra_args: &[&str]) {
    launch_and_assert_with(
        integration,
        extra_args,
        |_stdout, _stderr| NonzeroDisposition::Reject,
        |_stdout| false,
        reply_contains_pong,
        true,
        |_home| {},
    );
}

/// Strict inference plus assertions over the fresh HOME after the real CLI
/// exits. This catches launchers that infer correctly but leak credentials or
/// mutate user-owned state while doing it.
fn launch_and_assert_strict_inspecting(
    integration: &str,
    extra_args: &[&str],
    accept_nonzero: impl Fn(&str, &str) -> bool,
    accept_stdout: impl Fn(&str) -> bool,
    inspect_home: impl Fn(&Path),
) {
    launch_and_assert_with(
        integration,
        extra_args,
        |stdout, stderr| {
            if accept_nonzero(stdout, stderr) {
                NonzeroDisposition::Accept
            } else {
                NonzeroDisposition::Reject
            }
        },
        |_stdout| false,
        accept_stdout,
        true,
        inspect_home,
    );
}

/// [`launch_and_assert`], for a CLI that reports failure without a
/// non-zero exit: stdout matching `reject_stdout` panics instead of being
/// retried as sampling variance — see `goose_request_failed`.
fn launch_and_assert_rejecting(
    integration: &str,
    extra_args: &[&str],
    reject_stdout: impl Fn(&str) -> bool,
) {
    launch_and_assert_with(
        integration,
        extra_args,
        |_stdout, _stderr| NonzeroDisposition::Reject,
        reject_stdout,
        reply_contains_pong,
        false,
        |_home| {},
    );
}

/// [`launch_and_assert`], generalized with an extra tolerated failure
/// shape: a nonzero exit whose stderr matches `tolerate_stderr` is
/// treated the same as a timeout or a missing "pong" (logged, retried,
/// never panics) instead of the deterministic-bug path. Only meant for
/// an integration with its own independently-verified, non-llmman-caused
/// failure mode — see `openclaw_pull_registry_flake`'s own doc comment
/// for the one real case this exists for. `launch_and_assert` itself is
/// just this with `|_| false`: no additional shape tolerated, unchanged
/// behavior for every other integration.
fn launch_and_assert_tolerating(
    integration: &str,
    extra_args: &[&str],
    tolerate_stderr: impl Fn(&str) -> bool,
) {
    launch_and_assert_with(
        integration,
        extra_args,
        retry_on_stderr(tolerate_stderr),
        |_stdout| false,
        reply_contains_pong,
        false,
        |_home| {},
    );
}

/// A nonzero-exit disposition that retries when `tolerate_stderr` matches
/// and rejects anything else.
fn retry_on_stderr(
    tolerate_stderr: impl Fn(&str) -> bool,
) -> impl Fn(&str, &str) -> NonzeroDisposition {
    move |_stdout, stderr| {
        if tolerate_stderr(stderr) {
            NonzeroDisposition::Retry
        } else {
            NonzeroDisposition::Reject
        }
    }
}

/// A nonzero exit that is the agent's own failure, not llmman's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AgentFlake {
    /// Hermes could not reach its own gateway and has no local fallback.
    GatewayUnreachable,
    /// The agent says the provider returned "an empty or unparsable
    /// response" (Cline, on tool calls it cannot process).
    UnparsableReply,
    /// The model answered with a tool call and Pool, which cannot ask for
    /// approval without a terminal, exits 1 instead of saying "pong".
    ApprovalRequired,
}

impl AgentFlake {
    fn label(self) -> &'static str {
        match self {
            Self::GatewayUnreachable => "the agent's own gateway connection failed",
            Self::UnparsableReply => "the agent could not parse the model's reply",
            Self::ApprovalRequired => "the model called a tool the agent will not run unattended",
        }
    }
}

/// Which known agent-side failure `stdout` and `stderr` show, if any.
fn agent_flake_shape(stdout: &str, stderr: &str) -> Option<AgentFlake> {
    if stderr.contains("Gateway connection failed; no local fallback") {
        return Some(AgentFlake::GatewayUnreachable);
    }
    let unparsable = |text: &str| {
        text.contains("Invalid API Response") && text.contains("empty or unparsable response")
    };
    if unparsable(stdout) || unparsable(stderr) {
        return Some(AgentFlake::UnparsableReply);
    }
    stderr
        .contains("approval required in non-interactive mode")
        .then_some(AgentFlake::ApprovalRequired)
}

/// Whether the daemon's output shows llmman failing: a backend exit, a failed
/// pre-load, a panic, or an error from llama-server or llmman.
fn daemon_reported_failure(log: &str) -> bool {
    log.lines().any(|line| {
        let llmman = line.trim_start().starts_with("[llmman]");
        line.contains("panicked at")
            || line.contains(" E srv ")
            || line.contains(" E slot ")
            || (llmman
                && ["failed", "error", "exited"]
                    .iter()
                    .any(|word| line.to_lowercase().contains(word)))
    })
}

/// `Some(why)` when a nonzero exit its test would reject is a known
/// [`AgentFlake`] and the daemon's output shows llmman was not the cause: no
/// failure of its own, and either llama-server served a request or, for the
/// gateway shape only, `daemon_answers` finds the daemon up.
fn known_agent_flake(
    stdout: &str,
    stderr: &str,
    daemon_log: &str,
    daemon_answers: impl FnOnce() -> bool,
) -> Option<&'static str> {
    let shape = agent_flake_shape(stdout, stderr)?;
    if daemon_reported_failure(daemon_log) {
        return None;
    }
    let served = timing_summary(daemon_log).is_some();
    let proven = match shape {
        AgentFlake::UnparsableReply | AgentFlake::ApprovalRequired => served,
        AgentFlake::GatewayUnreachable => served || daemon_answers(),
    };
    proven.then(|| shape.label())
}

fn reply_contains_pong(stdout: &str) -> bool {
    stdout.to_lowercase().contains("pong")
}

/// The shared body: `nonzero_disposition` rejects, retries, or conditionally
/// accepts a nonzero exit, `reject_stdout` narrows what a zero exit may be,
/// `accept_stdout` defines a successful model reply, and `strict` makes
/// exhausting the sampling attempts a test failure — for a timeout, only
/// when the daemon has stopped answering (see [`launch_and_assert`]).
fn launch_and_assert_with(
    integration: &str,
    extra_args: &[&str],
    nonzero_disposition: impl Fn(&str, &str) -> NonzeroDisposition,
    reject_stdout: impl Fn(&str) -> bool,
    accept_stdout: impl Fn(&str) -> bool,
    strict: bool,
    inspect_home: impl Fn(&Path),
) {
    warm_integration_runtime(integration, extra_args);
    let mut last_failure = None;
    // Set when the loop gives up on a timeout (not retried) rather than
    // exhausting MAX_ATTEMPTS via "missing pong"/a tolerated nonzero
    // exit — picks the right WARNING message below.
    let mut gave_up_after_timeout = None;
    for attempt in 1..=MAX_ATTEMPTS {
        let home = fresh_home(integration);
        // Warmed first, so this attempt's timings are the launch's own.
        warm_model();
        let daemon_log = DaemonLog::mark();
        let output = match run_launch(&home, integration, extra_args) {
            Ok(output) => output,
            Err(timed_out) => {
                eprintln!(
                    "[test] {integration}: attempt {attempt}/{MAX_ATTEMPTS} timed out \
                     (see launch_and_assert's doc comment); not retried, giving up\n{}",
                    timed_out.message
                );
                report_daemon_log(integration, &daemon_log);
                last_failure = Some(timed_out.message);
                gave_up_after_timeout = Some(attempt);
                break;
            }
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !output.status.success() {
            let mut disposition = nonzero_disposition(&stdout, &stderr);
            if matches!(disposition, NonzeroDisposition::Reject) {
                if let Some(why) = known_agent_flake(&stdout, &stderr, &daemon_log.since(), || {
                    daemon_still_answers(integration)
                }) {
                    eprintln!(
                        "[test] {integration}: the nonzero exit is a known agent-side failure \
                         ({why}) and the daemon's output shows llmman was not the cause"
                    );
                    disposition = NonzeroDisposition::Retry;
                }
            }
            match disposition {
                NonzeroDisposition::Accept if accept_stdout(&stdout) => {
                    print_timing_summary(integration, &daemon_log);
                    inspect_home(&home);
                    return;
                }
                NonzeroDisposition::Accept | NonzeroDisposition::Retry => {
                    report_daemon_log(integration, &daemon_log)
                }
                NonzeroDisposition::Reject => {
                    report_daemon_log(integration, &daemon_log);
                    panic!(
                        "`llmman launch {integration} --model {MODEL} -- {extra_args:?}` failed \
                         (status: {:?})\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
                        output.status
                    )
                }
            }
            eprintln!(
                "[test] {integration}: attempt {attempt}/{MAX_ATTEMPTS} failed via its own \
                 known non-llmman-caused failure shape; {}",
                if attempt < MAX_ATTEMPTS {
                    "retrying with a fresh HOME"
                } else {
                    "giving up"
                }
            );
            last_failure = Some(format!(
                "known non-llmman-caused failure (status: {:?})\n\
                 --- stdout (last attempt) ---\n{stdout}\n--- stderr (last attempt) ---\n{stderr}",
                output.status
            ));
            continue;
        }
        // A zero exit isn't proof the launch worked for every CLI: a
        // self-reported failure is a bug, not sampling variance.
        if reject_stdout(&stdout) {
            report_daemon_log(integration, &daemon_log);
            panic!(
                "`llmman launch {integration} --model {MODEL} -- {extra_args:?}` exited 0 but \
                 reported a failure of its own\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
            );
        }
        if accept_stdout(&stdout) {
            print_timing_summary(integration, &daemon_log);
            inspect_home(&home);
            return;
        }
        report_daemon_log(integration, &daemon_log);
        eprintln!(
            "[test] {integration}: attempt {attempt}/{MAX_ATTEMPTS} succeeded but the reply \
             didn't satisfy the output assertion; {}",
            if attempt < MAX_ATTEMPTS {
                "retrying with a fresh HOME"
            } else {
                "giving up"
            }
        );
        last_failure = Some(format!(
            "expected {integration}'s reply to satisfy its output assertion\n\
             --- stdout (last attempt) ---\n{stdout}\n--- stderr (last attempt) ---\n{stderr}"
        ));
    }
    let last_failure = last_failure.expect("loop runs at least once, so this is always set");
    let timed_out = gave_up_after_timeout.is_some();
    let why = if timed_out {
        "a timeout"
    } else {
        "an unexpected model reply (or a known non-llmman-caused failure)"
    };
    // A strict timeout is tolerated only once the daemon is shown to be
    // fine: then the CLI, not llmman, was the slow party.
    let tolerated = !strict || (timed_out && daemon_still_answers(integration));
    if timed_out {
        stop_abandoned_requests(integration);
    }
    assert!(
        tolerated,
        "`llmman launch {integration} --model {MODEL} -- {extra_args:?}` gave up via {why}\n\
         {last_failure}"
    );
    eprintln!(
        "[test] {integration}: WARNING — gave up via {why} only (sampling variance, not an \
         llmman regression — see launch_and_assert's doc comment); does not fail this test. \
         Last failure, for investigation:\n{last_failure}"
    );
}

#[test]
fn launch_claude_with_model() {
    eprintln!("[test] launch_claude_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_claude_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("claude") {
        eprintln!("skipping: claude not on PATH — https://code.claude.com/docs/en/quickstart");
        return;
    }

    // `-p`/`--print`: Claude Code's non-interactive one-shot mode — the
    // scriptable equivalent of typing a message into the interactive TUI
    // `llmman launch claude --model qwen3.5:0.8b` would otherwise open.
    launch_and_assert("claude", &["-p", PROMPT]);
}

#[test]
fn launch_agy_with_model() {
    eprintln!("[test] launch_agy_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_agy_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("agy") {
        eprintln!("skipping: agy not on PATH — https://antigravity.google/docs/cli/install/");
        return;
    }

    // Real AGY print mode. Its built-in title and main-agent requests use
    // different Google model names; the llmman route must pin both to MODEL.
    //
    // AGY's own `--print-timeout` (default 5m) is kept past TIMEOUT so the
    // harness decides when a run is hung: AGY firing first is a nonzero
    // exit `launch_and_assert` treats as a bug, though the cause (a CPU
    // runner needing 83s to 300s+ just to prefill AGY's ~12k-token system
    // prompt, per CI runs 34698882471..34703049223) is the timeout shape
    // it already tolerates.
    let print_timeout = format!("{}s", TIMEOUT.as_secs() * 2);
    launch_and_assert(
        "agy",
        &[
            "-p",
            PROMPT,
            "--output-format",
            "text",
            "--print-timeout",
            &print_timeout,
            "--disable-slash-commands",
        ],
    );
}

#[test]
fn launch_opencode_with_model() {
    eprintln!("[test] launch_opencode_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_opencode_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("opencode") {
        eprintln!("skipping: opencode not on PATH — https://opencode.ai");
        return;
    }

    // `run <message>`: opencode's non-interactive one-shot mode.
    // --print-logs --log-level DEBUG: opencode's provider (configured via
    // OPENCODE_CONFIG_CONTENT's "npm" field — see launch::opencode::opencode_config)
    // is installed on demand into ~/.config/opencode/node_modules the
    // first time a fresh HOME uses it, which showed up as a slow/hanging
    // step in one environment during development; keep this on so a CI
    // failure's logs show exactly what opencode was doing right up to a
    // timeout, instead of just the banner and silence.
    launch_and_assert(
        "opencode",
        &["run", PROMPT, "--print-logs", "--log-level", "DEBUG"],
    );
}

#[test]
fn launch_kilo_with_model() {
    eprintln!("[test] launch_kilo_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_kilo_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("kilo") {
        eprintln!("skipping: kilo not on PATH — npm install -g @kilocode/cli");
        return;
    }

    // `run <message>`: Kilo's non-interactive one-shot mode, as opencode's.
    launch_and_assert_strict("kilo", &["run", PROMPT]);
}

#[test]
fn launch_codex_with_model() {
    eprintln!("[test] launch_codex_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_codex_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("codex") {
        eprintln!("skipping: codex not on PATH — npm install -g @openai/codex");
        return;
    }

    // `exec <prompt>`: codex's non-interactive one-shot mode.
    launch_and_assert("codex", &["exec", PROMPT]);
}

#[test]
fn launch_copilot_with_model() {
    eprintln!("[test] launch_copilot_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_copilot_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("copilot") {
        eprintln!("skipping: copilot not on PATH — npm install -g @github/copilot");
        return;
    }

    // `-p` is Copilot CLI's non-interactive prompt mode. run_launch's
    // fresh HOME proves BYOK mode does not depend on a prior GitHub
    // login or Copilot configuration. `--silent` leaves only the model's
    // reply. Copilot exits 0 on "Failed to get response", so that panics. Any
    // other reply passes: the 0.8b model answered with a tool name on three
    // attempts, which is sampling. Strict, so a timeout still needs the
    // daemon to answer.
    launch_and_assert_with(
        "copilot",
        &["--silent", "-p", PROMPT],
        |_stdout, _stderr| NonzeroDisposition::Reject,
        |stdout| stdout.contains("Failed to get response"),
        |stdout| !stdout.trim().is_empty(),
        true,
        |_home| {},
    );
}

#[test]
fn launch_droid_with_model() {
    eprintln!("[test] launch_droid_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_droid_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("droid") {
        eprintln!(
            "skipping: droid not on PATH — https://docs.factory.ai/cli/getting-started/quickstart"
        );
        return;
    }

    // `exec` is Droid's non-interactive mode. The fresh HOME verifies that
    // launch creates a usable custom-model entry without prior setup/login.
    launch_and_assert_strict_inspecting(
        "droid",
        &["exec", "--output-format", "text", PROMPT],
        |_stdout, _stderr| false,
        reply_contains_pong,
        |home| {
            let path = home.join(".factory/settings.json");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            let settings: serde_json::Value = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
            let model = model_reference();
            let entry = settings["customModels"]
                .as_array()
                .and_then(|models| models.iter().find(|entry| entry["model"] == model))
                .unwrap_or_else(|| panic!("Droid model missing from {}: {text}", path.display()));
            assert_eq!(entry["baseUrl"], format!("{}/v1", llmman::daemon::server()));
            assert_eq!(entry["apiKey"], "${LLMMAN_API_KEY}");
            assert_eq!(entry["provider"], "generic-chat-completion-api");
            // Droid's id is its display name and the entry's place: the
            // shared list's plain id (the reference less its registry
            // path), with no `[llmman]` suffix.
            assert_eq!(entry["displayName"], MODEL);
            assert_eq!(entry["id"], format!("custom:{MODEL}-0"));
            assert_eq!(entry["index"], 0);
            assert_eq!(settings["sessionDefaultSettings"]["model"], entry["id"]);
            assert_eq!(
                settings["sessionDefaultSettings"]["reasoningEffort"],
                "none"
            );
        },
    );
}

/// `launch codex --sandbox docker|podman`: codex from Docker Sandboxes'
/// image, reading the profile the launcher wrote on the host. That needs
/// both halves of the container plumbing: the state directory mounted at
/// its host path, and the daemon reachable from inside. codex need not be
/// installed here. Opt-in, since it pulls a multi-GB image:
///
///   LLMMAN_E2E_SANDBOX=docker cargo test --release --test launch_e2e \
///     launch_codex_in_a_container_sandbox -- --nocapture
#[test]
fn launch_codex_in_a_container_sandbox() {
    let _guard = lock_serial();
    let Some(engine) = std::env::var("LLMMAN_E2E_SANDBOX")
        .ok()
        .filter(|e| e == "docker" || e == "podman")
    else {
        eprintln!("skipping: set LLMMAN_E2E_SANDBOX=docker or podman (pulls a multi-GB image)");
        return;
    };
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path(&engine) {
        eprintln!("skipping: {engine} not on PATH");
        return;
    }
    warm_model();

    let home = fresh_home("codex-sandbox");
    let mut cmd = Command::new(llmman_bin());
    cmd.args(["launch", "codex", "--model", MODEL, "--sandbox", &engine])
        .args(["--", "exec", "--skip-git-repo-check", PROMPT])
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", data_home(&home));
    let output = spawn_with_timeout(cmd, TIMEOUT, "`llmman launch codex --sandbox`");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "`llmman launch codex --sandbox {engine}` failed (status: {:?})\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status
    );
    // The sandbox's home is llmman's own, under this HOME, not HOME itself.
    assert!(
        home.join(".local/share/llmman/sandbox/codex").is_dir(),
        "no sandbox home under {}",
        home.display()
    );
    if !reply_contains_pong(&stdout) {
        eprintln!(
            "[test] codex --sandbox: WARNING — exited 0 without saying pong (sampling \
             variance, see launch_and_assert)\n--- stdout ---\n{stdout}"
        );
    }
}

// ---------------------------------------------------------------------------
// `--variant`
// ---------------------------------------------------------------------------

/// `MODEL` offers `none` and `thinking`; claude and codex take `thinking`
/// as `medium`.
const VARIANT: &str = "thinking";
const SPELLED: &str = "medium";
/// An effort the tool saved itself, for the launch to outrank. Its
/// background requests (claude's session title) send it regardless, so
/// only that the variant's effort is sent can be checked.
const SAVED: &str = "high";

/// A TCP relay in front of the daemon, keeping what clients send: the
/// tools don't print their effort, so their requests are where to look.
struct Relay {
    addr: String,
    sent: Arc<Mutex<Vec<u8>>>,
}

fn relay_to_daemon() -> Relay {
    let upstream = llmman::daemon::server()
        .trim_start_matches("http://")
        .to_string();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind the relay");
    let addr = listener.local_addr().expect("relay address").to_string();
    let sent = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&sent);
    std::thread::spawn(move || {
        for client in listener.incoming().flatten() {
            let Ok(server) = std::net::TcpStream::connect(&upstream) else {
                continue;
            };
            let (Ok(from_client), Ok(to_server)) = (client.try_clone(), server.try_clone()) else {
                continue;
            };
            let record = Arc::clone(&record);
            std::thread::spawn(move || relay_bytes(from_client, to_server, Some(record)));
            std::thread::spawn(move || relay_bytes(server, client, None));
        }
    });
    Relay { addr, sent }
}

/// Copies `from` to `to` until either ends, keeping a copy in `record`.
fn relay_bytes(
    mut from: std::net::TcpStream,
    mut to: std::net::TcpStream,
    record: Option<Arc<Mutex<Vec<u8>>>>,
) {
    let mut buf = [0u8; 16 * 1024];
    while let Ok(n) = from.read(&mut buf) {
        if n == 0 {
            break;
        }
        if let Some(record) = &record {
            record.lock().unwrap().extend_from_slice(&buf[..n]);
        }
        if to.write_all(&buf[..n]).is_err() {
            break;
        }
    }
    let _ = to.shutdown(std::net::Shutdown::Write);
}

/// What a real integration sent the daemon when launched at [`VARIANT`].
struct VariantLaunch {
    home: PathBuf,
    sent: String,
    output: String,
}

impl VariantLaunch {
    /// The values of the string field `key` in what was sent.
    fn sent_values(&self, key: &str) -> Vec<&str> {
        let needle = format!("\"{key}\":\"");
        self.sent
            .match_indices(&needle)
            .map(|(at, _)| {
                let rest = &self.sent[at + needle.len()..];
                &rest[..rest.find('"').unwrap_or(rest.len())]
            })
            .collect()
    }
}

/// Launches `integration` at [`VARIANT`] behind a [`Relay`], after `saved`
/// has set up its fresh `HOME`. The request is what is checked, not the
/// reply, and a run killed at `TIMEOUT` has sent it already.
fn launch_at_variant(
    integration: &str,
    extra_args: &[&str],
    saved: impl FnOnce(&Path),
) -> VariantLaunch {
    warm_model();
    let home = fresh_home(integration);
    saved(&home);
    let relay = relay_to_daemon();
    let mut cmd = launch_command(&home, integration, &["--variant", VARIANT], extra_args);
    cmd.env("LLMMAN_HOST", &relay.addr);
    let description =
        format!("`llmman launch {integration} --variant {VARIANT} -- {extra_args:?}`");
    let output = match try_spawn_with_timeout(cmd, TIMEOUT, &description) {
        Ok(output) => format!(
            "--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(timed_out) => {
            stop_abandoned_requests(integration);
            timed_out.message
        }
    };
    let sent = String::from_utf8_lossy(&relay.sent.lock().unwrap()).into_owned();
    VariantLaunch { home, sent, output }
}

fn write_saved(home: &Path, file: &str, contents: &str) {
    let path = home.join(file);
    std::fs::create_dir_all(path.parent().unwrap()).expect("create the saved file's directory");
    std::fs::write(path, contents).expect("write the saved file");
}

/// False, with a note, unless llama-server and `tool` are installed.
fn installed(tool: &str, hint: &str) -> bool {
    let found = on_path("llama-server") && on_path(tool);
    if !found {
        eprintln!("skipping: needs llama-server and {tool} on PATH ({hint})");
    }
    found
}

/// claude and codex send the launch's effort, not the one in their own
/// settings (`saved_file`).
fn variant_outranks_saved_effort(
    tool: &str,
    hint: &str,
    args: &[&str],
    saved_file: &str,
    saved: &str,
) {
    let _guard = lock_serial();
    if !installed(tool, hint) {
        return;
    }
    let launch = launch_at_variant(tool, args, |home| write_saved(home, saved_file, saved));
    let sent = launch.sent_values("effort");
    assert!(
        sent.contains(&SPELLED),
        "{tool} should send effort {SPELLED:?}, not just its saved {SAVED:?}; it sent {sent:?}\n{}",
        launch.output
    );
}

#[test]
fn launch_claude_variant_outranks_the_saved_effort() {
    variant_outranks_saved_effort(
        "claude",
        "https://code.claude.com/docs/en/quickstart",
        &["-p", PROMPT],
        ".claude/settings.json",
        &format!(r#"{{"effortLevel":"{SAVED}"}}"#),
    );
}

#[test]
fn launch_codex_variant_outranks_the_saved_effort() {
    variant_outranks_saved_effort(
        "codex",
        "npm install -g @openai/codex",
        &["exec", PROMPT],
        ".codex/config.toml",
        &format!("model_reasoning_effort = \"{SAVED}\"\n"),
    );
}

/// `opencode run` sends the model's options; its UI sends the selection
/// in `model.json`, which the launch has to replace.
#[test]
fn launch_opencode_variant_outranks_the_saved_selection() {
    let _guard = lock_serial();
    if !installed("opencode", "https://opencode.ai") {
        return;
    }
    let model = format!("ollama/{}", model_reference());
    let state = ".local/state/opencode/model.json";
    let launch = launch_at_variant("opencode", &["run", PROMPT], |home| {
        let saved = serde_json::json!({ "variant": { &model: "none" } });
        write_saved(home, state, &saved.to_string());
    });

    let sent = launch.sent_values("reasoning_effort");
    assert!(
        sent.contains(&SPELLED) && launch.sent.contains(r#""enable_thinking":true"#),
        "opencode should send effort {SPELLED:?} with thinking on; it sent {sent:?}\n{}",
        launch.output
    );
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(launch.home.join(state)).unwrap()).unwrap();
    assert_eq!(
        saved["variant"][&model], VARIANT,
        "opencode's saved selection: {saved}\n{}",
        launch.output
    );
}

#[test]
fn launch_pi_with_model() {
    eprintln!("[test] launch_pi_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_pi_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("pi") {
        eprintln!("skipping: pi not on PATH — npm install -g @earendil-works/pi-coding-agent");
        return;
    }

    // `-p <prompt>`: pi's own print-and-exit mode. `run_launch` gives it a
    // fresh HOME and PI_CODING_AGENT_DIR, so this exercises writing
    // models.json and settings.json from nothing as well as the request.
    launch_and_assert("pi", &["-p", PROMPT]);
}

#[test]
fn launch_omp_with_model() {
    eprintln!("[test] launch_omp_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_omp_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("omp") {
        eprintln!("skipping: omp not on PATH — https://omp.sh/");
        return;
    }

    // `-p <prompt>` is OMP's print-and-exit mode. The launcher selects
    // `ollama/<model>` while run_launch's fresh HOME ensures the test does
    // not succeed because of a developer's pre-existing OMP configuration.
    // The 0.8B model can say any word ("Rust" x3 in run 36833820219): any reply counts.
    launch_and_assert_strict_inspecting(
        "omp",
        &["-p", PROMPT],
        |_stdout, _stderr| false,
        |stdout| !stdout.trim().is_empty(),
        |_home| {},
    );
}

#[test]
fn launch_cline_with_model() {
    eprintln!("[test] launch_cline_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_cline_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("cline") {
        eprintln!("skipping: cline not on PATH — npm install -g cline");
        return;
    }

    // `--json` selects NDJSON output and `--yolo` prevents interactive tool
    // approval. Parse only the final assistant text so an echoed prompt or a
    // question containing "pong" cannot satisfy the assertion. qwen3.5:0.8b
    // may answer correctly but never make a well-formed tool call, which
    // Cline requires to finish, or keep acting after answering; accept those
    // nonzero shapes only with this exact reply.
    launch_and_assert_strict_inspecting(
        "cline",
        &["--json", "--yolo", PROMPT],
        cline_nonzero_follows_a_pong_reply,
        cline_json_reply_is_exact_pong,
        |home| {
            let path = home.join(".cline/data/settings/providers.json");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            let settings: serde_json::Value = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
            let provider = &settings["providers"]["ollama"]["settings"];
            assert_eq!(settings["lastUsedProvider"], "ollama");
            assert_eq!(provider["provider"], "ollama");
            assert_eq!(provider["model"], "docker.io/ai/qwen3.5:0.8b");
            assert_eq!(
                provider["baseUrl"],
                format!("{}/v1", llmman::daemon::server())
            );
            // See CLINE_RESPONSE_START_TIMEOUT_MS in launch/cline.rs.
            assert!(
                provider["timeout"].as_u64().is_some_and(|ms| ms > 300_000),
                "expected `llmman launch cline` to raise Cline's response-start timeout: {text}"
            );
            assert!(
                provider.get("apiKey").is_none(),
                "Cline persisted the launch credential in {}: {text}",
                path.display()
            );

            let global_path = home.join(".cline/data/globalState.json");
            let global_text = std::fs::read_to_string(&global_path)
                .unwrap_or_else(|error| panic!("read {}: {error}", global_path.display()));
            let global: serde_json::Value = serde_json::from_str(&global_text)
                .unwrap_or_else(|error| panic!("parse {}: {error}", global_path.display()));
            assert_eq!(global["actModeApiProvider"], "ollama");
            assert_eq!(global["planModeApiProvider"], "ollama");
            assert_eq!(global["actModeOllamaModelId"], "docker.io/ai/qwen3.5:0.8b");
            assert_eq!(global["planModeOllamaModelId"], "docker.io/ai/qwen3.5:0.8b");
            assert_eq!(global["welcomeViewCompleted"], true);
            // Cline 2.18 reads its timeout from here, not providers.json.
            assert!(
                global["requestTimeoutMs"]
                    .as_u64()
                    .is_some_and(|ms| ms > 300_000),
                "expected `llmman launch cline` to raise Cline's requestTimeoutMs: {global_text}"
            );
        },
    );
}

fn cline_json_reply_is_exact_pong(stdout: &str) -> bool {
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["type"] == "say" && event["say"] == "text")
        .filter_map(|event| event["text"].as_str().map(str::to_owned))
        .next_back()
        .is_some_and(|text| text.trim() == "pong")
}

/// Cline ends a `--yolo` run with exit 1 when the model's tool call is
/// malformed: it gives up after "Too many consecutive mistakes", or reports
/// "Cline tried to use <tool> without value for required parameter '<name>'".
/// Cline takes its tool calls from the model's text, so this is the model's
/// sampling and not llmman. qwen3.5:0.8b has hit it on `attempt_completion`
/// and `ask_followup_question`, so match the shape and not the tool name.
fn cline_nonzero_is_a_malformed_tool_call(stdout: &str, stderr: &str) -> bool {
    stderr.trim().is_empty()
        && stdout.lines().any(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .ok()
                .is_some_and(|event| {
                    event["type"] == "error"
                        && event["message"].as_str().is_some_and(|message| {
                            message.contains("Too many consecutive mistakes")
                                || (message.starts_with("Cline tried to use ")
                                    && message.contains(" without value for required parameter "))
                        })
                })
        })
}

/// Cline can exit 1 after the exact `pong`: the model keeps acting (CI run
/// 42993570211 read README.md, overflowing the 32768 context). The reply
/// proves the launch worked, and the fresh HOME is still inspected.
fn cline_nonzero_follows_a_pong_reply(stdout: &str, stderr: &str) -> bool {
    cline_json_reply_is_exact_pong(stdout) || cline_nonzero_is_a_malformed_tool_call(stdout, stderr)
}

const HERMES_GATEWAY_STDERR: &str = "hermes: preparing dependencies for this data root\n\
Preparing the isolated Hermes runtime\u{2026}\nError: Gateway connection failed; no local \
fallback\n";

const HERMES_DAEMON_LOG: &str = "[llmman] /api/show model=\"docker.io/ai/qwen3.5:0.8b\"\n";

const POOL_APPROVAL_STDERR: &str = "\nUnexpected error: approval required in non-interactive \
mode: encountered unexpected error\n";

const CLINE_UNPARSABLE_STDOUT: &str = r#"{"type":"error","message":"Invalid API Response: The provider returned an empty or unparsable response. This is a provider-side issue."}
"#;

const CLINE_DAEMON_LOG: &str = "\
[llmman] /api/chat model=\"docker.io/ai/qwen3.5:0.8b\" messages=10
1.41.667.686 I slot print_timing: id  0 | task 349 | prompt eval time =    3077.76 ms /   329 tokens (    9.35 ms per token,   106.90 tokens per second)
1.41.667.690 I slot print_timing: id  0 | task 349 |        eval time =    6122.52 ms /    97 tokens (   63.78 ms per token,    15.68 tokens per second)
";

#[test]
fn the_ci_failure_shapes_are_recognized_as_agent_side() {
    assert_eq!(
        agent_flake_shape("", HERMES_GATEWAY_STDERR),
        Some(AgentFlake::GatewayUnreachable)
    );
    assert_eq!(
        agent_flake_shape(CLINE_UNPARSABLE_STDOUT, ""),
        Some(AgentFlake::UnparsableReply)
    );
    assert_eq!(
        agent_flake_shape("", POOL_APPROVAL_STDERR),
        Some(AgentFlake::ApprovalRequired)
    );
    for (stdout, stderr) in [
        ("", ""),
        ("", "Error: Gateway connection failed"),
        ("", "Unexpected error: approval required"),
        (
            "",
            "Error: 500 Internal Server Error from http://127.0.0.1:17434/v1",
        ),
        (
            r#"{"type":"error","message":"Invalid API Response: HTTP 500"}"#,
            "",
        ),
    ] {
        assert_eq!(agent_flake_shape(stdout, stderr), None, "{stdout} {stderr}");
    }
}

#[test]
fn a_known_flake_is_retried_only_when_the_daemon_is_shown_not_to_be_the_cause() {
    let never = || -> bool { panic!("the probe is for the gateway shape only") };
    // Cline: llama-server finished a request through llmman.
    assert!(known_agent_flake(CLINE_UNPARSABLE_STDOUT, "", CLINE_DAEMON_LOG, never).is_some());
    assert!(known_agent_flake(CLINE_UNPARSABLE_STDOUT, "", HERMES_DAEMON_LOG, never).is_none());

    // Pool: the model's tool call was served, so the daemon did its part.
    assert!(known_agent_flake("", POOL_APPROVAL_STDERR, CLINE_DAEMON_LOG, never).is_some());
    assert!(known_agent_flake("", POOL_APPROVAL_STDERR, HERMES_DAEMON_LOG, never).is_none());

    // Hermes: nothing served, so the daemon must answer the probe.
    assert!(known_agent_flake("", HERMES_GATEWAY_STDERR, HERMES_DAEMON_LOG, || true).is_some());
    assert!(known_agent_flake("", HERMES_GATEWAY_STDERR, HERMES_DAEMON_LOG, || false).is_none());
    assert!(known_agent_flake("", HERMES_GATEWAY_STDERR, CLINE_DAEMON_LOG, never).is_some());

    // A failure the daemon itself logged withdraws it.
    for failure in [
        "[llmman] inference server on port 8081 exited: exit status: 1\n",
        "thread 'tokio-runtime-worker' panicked at src/cmd/serve.rs:1:1:\n",
        "0.01.000.000 E srv  send_error: task id = 1, error: request exceeds the context\n",
    ] {
        let log = format!("{CLINE_DAEMON_LOG}{failure}");
        assert!(daemon_reported_failure(&log), "{failure}");
        assert!(known_agent_flake(CLINE_UNPARSABLE_STDOUT, "", &log, never).is_none());
        assert!(known_agent_flake("", HERMES_GATEWAY_STDERR, &log, || true).is_none());
        assert!(known_agent_flake("", POOL_APPROVAL_STDERR, &log, never).is_none());
    }
    assert!(!daemon_reported_failure(CLINE_DAEMON_LOG));
    assert!(known_agent_flake("", "Error: model not found", CLINE_DAEMON_LOG, never).is_none());
}

/// A finished process's output, for the registry retry tests.
fn finished(code: i32, stderr: &str) -> std::process::Output {
    #[cfg(unix)]
    use std::os::unix::process::ExitStatusExt;
    #[cfg(windows)]
    use std::os::windows::process::ExitStatusExt;
    #[cfg(unix)]
    let status = std::process::ExitStatus::from_raw(code << 8);
    #[cfg(windows)]
    let status = std::process::ExitStatus::from_raw(code as u32);
    std::process::Output {
        status,
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
    }
}

const DOCKER_HUB_REFUSAL: &str = "Error: docker.io/ai/qwen3.5:0.8b: resolve: failed to authorize: \
    failed to fetch oauth token: unexpected status from POST request to \
    https://auth.docker.io/token: 403 Forbidden";

#[test]
fn only_a_registry_refusing_the_pull_counts_as_a_registry_flake() {
    assert!(registry_pull_flake(DOCKER_HUB_REFUSAL));
    assert!(registry_pull_flake(
        "toomanyrequests: too many failed login attempts for username or IP address"
    ));
    // What llmman prints when the registry answers a pull with a 429.
    assert!(registry_pull_flake(
        "Error: docker.io/ai/qwen3.5:0.8b: resolve: unexpected status from HEAD request to \
         https://registry-1.docker.io/v2/ai/qwen3.5/manifests/0.8b: 429 Too Many Requests"
    ));
    assert!(registry_pull_flake(
        "Error: pulling docker.io/ai/qwen3.5:0.8b: fetch layer sha256:abc: unexpected status \
         from GET request to https://registry-1.docker.io/v2/ai/qwen3.5/blobs/sha256:abc: \
         429 Too Many Requests"
    ));
    // A 429 with no registry in it, e.g. from the daemon's own API, is a
    // product problem and must reach the assertion at once.
    assert!(!registry_pull_flake(
        "Error: request to http://127.0.0.1:8080/v1/chat/completions failed: 429 Too Many Requests"
    ));
    assert!(!registry_pull_flake("429 Too Many Requests"));
    assert!(!registry_pull_flake(
        "Error: too many requests, retry shortly"
    ));
    assert!(!registry_pull_flake("Error: model not found"));
    assert!(!registry_pull_flake(
        "Error: docker.io/ai/nope: manifest unknown"
    ));
    assert!(!registry_pull_flake(""));
    // openclaw's own pull shapes stay its own; it also takes the registry's.
    assert!(openclaw_pull_registry_flake(
        "pull failed: copy image: denied"
    ));
    assert!(openclaw_pull_registry_flake(
        "FailoverError: all models failed"
    ));
    assert!(openclaw_pull_registry_flake(DOCKER_HUB_REFUSAL));
    assert!(!openclaw_pull_registry_flake("Error: model not found"));
    assert!(!registry_pull_flake("pull failed: copy image: denied"));
}

#[test]
fn a_refused_pull_is_retried_with_a_growing_wait_and_a_different_failure_is_not() {
    let none = |_attempt: u32| Duration::ZERO;
    let waits = std::cell::RefCell::new(Vec::new());
    let growing = |attempt: u32| {
        let wait = registry_retry_delay(attempt);
        waits.borrow_mut().push(wait);
        Duration::ZERO
    };
    let runs = std::cell::Cell::new(0);

    // Refused twice, then served: the run that succeeds is the answer.
    let output = retry_registry_flake("test", growing, || {
        runs.set(runs.get() + 1);
        Ok::<_, String>(if runs.get() < 3 {
            finished(1, DOCKER_HUB_REFUSAL)
        } else {
            finished(0, "")
        })
    })
    .unwrap();
    assert!(output.status.success());
    assert_eq!(runs.get(), 3);
    assert_eq!(
        *waits.borrow(),
        [Duration::from_secs(30), Duration::from_secs(60)]
    );

    // Refused every time: bounded, and the last refusal is handed back as it came.
    runs.set(0);
    let output = retry_registry_flake("test", none, || {
        runs.set(runs.get() + 1);
        Ok::<_, String>(finished(1, DOCKER_HUB_REFUSAL))
    })
    .unwrap();
    assert!(!output.status.success());
    assert_eq!(runs.get(), REGISTRY_ATTEMPTS);
    assert!(String::from_utf8_lossy(&output.stderr).contains("403 Forbidden"));

    // Any other failure ends at once, and so does a timeout.
    runs.set(0);
    let output = retry_registry_flake("test", none, || {
        runs.set(runs.get() + 1);
        Ok::<_, String>(finished(1, "Error: model not found"))
    })
    .unwrap();
    assert!(!output.status.success());
    assert_eq!(runs.get(), 1);
    runs.set(0);
    let timed_out = retry_registry_flake("test", none, || {
        runs.set(runs.get() + 1);
        Err("did not finish".to_string())
    });
    assert_eq!(timed_out.unwrap_err(), "did not finish");
    assert_eq!(runs.get(), 1);
}

#[test]
fn a_failed_warm_up_is_kept_for_the_tests_after_it_and_poisons_nothing() {
    let state = Mutex::new(None);
    let runs = std::cell::Cell::new(0);
    let work = || {
        runs.set(runs.get() + 1);
        Err("registry refused".to_string())
    };
    // The first test to need the warm-up panics on its failure, as `warm_model` does.
    let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Err(why) = warmed(&state, work) {
            panic!("the model warm-up failed: {why}");
        }
    }));
    assert!(first.is_err());
    // The next one reads the same error; it does not run the work again, and
    // a panic in the first did not poison what it reads.
    assert_eq!(
        warmed(&state, || Ok(())),
        Err("registry refused".to_string())
    );
    assert_eq!(runs.get(), 1);
    assert!(state.lock().is_ok());
    // A warm-up that worked is kept the same way.
    let ok = Mutex::new(None);
    assert_eq!(warmed(&ok, || Ok(())), Ok(()));
    assert_eq!(warmed(&ok, || Err("not run".to_string())), Ok(()));
}

/// CI run 52170925511, Windows: the note on stderr hid the shape
/// `cline_nonzero_is_a_malformed_tool_call` knows, which wants none.
#[test]
fn a_launch_prints_no_note_about_a_moved_data_folder() {
    let home = fresh_home("data-home");
    // An empty provider is refused before the daemon starts.
    let output = launch_command(&home, "cline", &["--provider", ""], &[])
        .output()
        .expect("run llmman");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let _ = std::fs::remove_dir_all(&home);
    assert!(!output.status.success());
    assert!(stderr.contains("--provider needs"), "{stderr}");
    assert!(!stderr.contains("XDG_DATA_HOME"), "{stderr}");
}

#[test]
fn the_uv_cache_is_shared_and_outside_the_fresh_home() {
    let home = fresh_home("uv-cache-test");
    let cmd = launch_command(&home, "hermes", &[], &[]);
    let cache = cmd
        .get_envs()
        .find(|(name, _)| *name == "UV_CACHE_DIR")
        .and_then(|(_, value)| value)
        .expect("UV_CACHE_DIR is set");
    assert!(!Path::new(cache).starts_with(&home), "{cache:?}");
    assert_eq!(Path::new(cache), shared_uv_cache());
    let _ = std::fs::remove_dir_all(&home);
}

/// Real llama-server b11429 lines: two finished requests are totalled, the
/// generation progress line is not a request, and the excerpt stays bounded.
#[test]
fn daemon_timings_are_summarized_and_the_excerpt_is_bounded() {
    let log = "\
0.00.482.322 I slot launch_slot_: id  3 | task 0 | processing task, is_child = 0
0.00.616.768 I slot print_timing: id  3 | task 0 | prompt eval time =   20000.00 ms /  1000 tokens (   20.00 ms per token,    50.00 tokens per second)
0.00.616.771 I slot print_timing: id  3 | task 0 |        eval time =     113.61 ms /    33 tokens (    3.55 ms per token,   281.66 tokens per second)
0.00.616.772 I slot print_timing: id  3 | task 0 |       total time =   20113.61 ms /  1033 tokens
1.02.457.226 I slot print_timing: id  3 | task 39 | n_gen =    894, tg = 297.44 t/s, tg_3s = 297.78 t/s
1.03.671.356 W srv          stop: cancel task, id_task = 39
1.04.616.768 I slot print_timing: id  3 | task 40 | prompt eval time =   10000.00 ms /   500 tokens (   20.00 ms per token,    50.00 tokens per second)
1.04.616.771 I slot print_timing: id  3 | task 40 |        eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)
";
    assert_eq!(
        timing_summary(log).as_deref(),
        Some(
            "2 request(s); prompt eval 1500 tokens in 30.0s (50 tok/s); \
             generated 43 tokens in 0.2s (201 tok/s)"
        )
    );
    assert_eq!(timing_summary("no timings here"), None);

    let noisy: String = (0..1000)
        .map(|i| format!("{i} {}\n", "x".repeat(400)))
        .chain(std::iter::once(log.to_string()))
        .collect();
    let excerpt = daemon_log_excerpt(&noisy);
    assert!(excerpt.lines().count() <= 90, "{}", excerpt.lines().count());
    assert!(excerpt.lines().all(|l| l.chars().count() <= 300));
    assert!(excerpt.contains("cancel task"), "{excerpt}");
}

#[test]
fn cline_json_reply_requires_the_final_result_to_be_exactly_pong() {
    assert!(cline_json_reply_is_exact_pong(
        "{\"type\":\"say\",\"say\":\"task\",\"text\":\"Reply with exactly the single word: pong\"}\n\
         {\"type\":\"say\",\"say\":\"text\",\"text\":\"  pong\\n\"}\n"
    ));
    assert!(!cline_json_reply_is_exact_pong(
        "{\"type\":\"say\",\"say\":\"task\",\"text\":\"Reply with exactly the single word: pong\"}\n\
         {\"type\":\"ask\",\"ask\":\"followup\",\"text\":\"Which teammate should I play in the pong game?\"}\n"
    ));
    assert!(!cline_json_reply_is_exact_pong(
        "{\"type\":\"say\",\"say\":\"text\",\"text\":\"pong\"}\n\
         {\"type\":\"say\",\"say\":\"text\",\"text\":\"not pong\"}\n"
    ));
    assert!(cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"error\",\"message\":\"[YOLO MODE] Task failed: Too many consecutive mistakes (3).\"}\n",
        ""
    ));
    // The same failure on whichever tool the model botched (CI run
    // 36698710059 was `attempt_completion`, 36712104327 this one).
    assert!(cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"error\",\"message\":\"Cline tried to use attempt_completion without value for required parameter 'result'. Retrying...\"}\n",
        ""
    ));
    assert!(cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"error\",\"message\":\"Cline tried to use ask_followup_question without value for required parameter 'question'. Retrying...\"}\n",
        ""
    ));
    // CI run 36712104327, condensed: the model said `pong` as plain text
    // each turn, never made a valid tool call, and Cline exited 1.
    let botched = "{\"type\":\"say\",\"say\":\"task\",\"text\":\"Reply with exactly the single word: pong\"}\n\
         {\"type\":\"say\",\"say\":\"text\",\"text\":\"pong\",\"partial\":false}\n\
         {\"type\":\"say\",\"say\":\"text\",\"text\":\"pong\",\"partial\":false}\n\
         {\"type\":\"say\",\"say\":\"error\",\"text\":\"Cline tried to use ask_followup_question without value for required parameter 'question'. Retrying...\"}\n\
         {\"type\":\"error\",\"message\":\"Cline tried to use ask_followup_question without value for required parameter 'question'. Retrying...\"}\n";
    assert!(cline_nonzero_is_a_malformed_tool_call(botched, ""));
    assert!(cline_json_reply_is_exact_pong(botched));
    // Anything else, or anything on stderr, is not the model's tool call.
    assert!(!cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"error\",\"message\":\"connection refused\"}\n",
        ""
    ));
    assert!(!cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"error\",\"message\":\"Cline tried to use ask_followup_question without value for required parameter 'question'. Retrying...\"}\n",
        "Error: cline is not installed\n"
    ));
    assert!(!cline_nonzero_is_a_malformed_tool_call(
        "{\"type\":\"say\",\"say\":\"text\",\"text\":\"Cline tried to use x without value for required parameter 'y'\"}\n",
        ""
    ));
}

#[test]
fn cline_nonzero_exit_is_tolerated_only_after_the_exact_pong_reply() {
    // CI run 42993570211, condensed.
    let wandered = "{\"type\":\"say\",\"say\":\"task\",\"text\":\"Reply with exactly the single word: pong\"}\n\
         {\"type\":\"say\",\"say\":\"text\",\"text\":\"pong\",\"partial\":false}\n\
         {\"type\":\"say\",\"say\":\"tool\",\"text\":\"{\\\"tool\\\":\\\"readFile\\\",\\\"path\\\":\\\"README.md\\\"}\"}\n\
         {\"type\":\"say\",\"say\":\"api_req_started\",\"text\":\"{}\"}\n";
    assert!(!cline_nonzero_is_a_malformed_tool_call(wandered, ""));
    assert!(cline_nonzero_follows_a_pong_reply(wandered, ""));
    // No reply, so no proof the launch worked.
    assert!(!cline_nonzero_follows_a_pong_reply(
        "{\"type\":\"error\",\"message\":\"connection refused\"}\n",
        ""
    ));
    assert!(!cline_nonzero_follows_a_pong_reply("", "Error: crashed\n"));
}

#[test]
fn launch_grok_with_model() {
    eprintln!("[test] launch_grok_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_grok_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("grok") {
        eprintln!("skipping: grok not on PATH — https://x.ai/cli");
        return;
    }

    // `-p <prompt>` is Grok Build's headless, single-turn mode. This
    // exercises its real model-catalog fetch and Chat Completions request
    // against llmman's `/v1` endpoint, using the model table llmman writes
    // into Grok's config.
    launch_and_assert_strict("grok", &["-p", PROMPT]);
}

#[test]
fn launch_docker_agent_with_model() {
    eprintln!("[test] launch_docker_agent_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_docker_agent_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    // `on_path` alone, though `find_docker_agent` also looks in
    // `~/.docker/cli-plugins`: `run_launch` replaces `HOME` with a fresh
    // temp directory, so that fallback can never fire under this
    // harness. CI installs the binary onto `PATH` for that reason.
    if !on_path("docker-agent") {
        eprintln!(
            "skipping: docker-agent not on PATH — https://github.com/docker/docker-agent/releases"
        );
        return;
    }

    // These arguments land after the `run <agent file>` that
    // `docker_agent_args` prepends, which is why neither appears here.
    // `--exec` is docker-agent's non-interactive mode. No `--yolo`,
    // though the generated agent carries the shell and filesystem
    // toolsets: a one-word reply calls neither, and granting an agent's
    // writes stays the caller's decision.
    //
    // Strict: `inspect_home` runs only after the reply assertion
    // passes, so a tolerated miss would skip the config checks below
    // and leave the test asserting nothing. A timeout is still
    // forgiven when the daemon is shown to be alive.
    //
    // Only docker-agent's own loop guard is retried; any other nonzero
    // exit still fails at once.
    //
    // The agent file exists while docker-agent runs and is removed when it
    // exits, so a watcher reads it during the run and the checks below
    // run on what it saw.
    let watch = DockerAgentFileWatch::start();
    launch_and_assert_with(
        "docker-agent",
        &["--exec", PROMPT],
        retry_on_stderr(docker_agent_stopped_a_degenerate_loop),
        |_stdout| false,
        docker_agent_reply_is_pong,
        true,
        |home| docker_agent_left_the_users_own_config_alone(home, watch.seen().as_ref()),
    );
}

/// Whether docker-agent's own loop guard ended the run (`Error: Agent
/// terminated: detected 5 consecutive identical calls to write_file. This
/// indicates a degenerate loop where the model is not making progress.`):
/// model sampling variance, not an llmman failure.
fn docker_agent_stopped_a_degenerate_loop(stderr: &str) -> bool {
    stderr.contains("degenerate loop where the model is not making progress")
}

#[test]
fn docker_agent_retries_only_its_own_degenerate_loop_guard() {
    assert!(docker_agent_stopped_a_degenerate_loop(
        "Error: Agent terminated: detected 5 consecutive identical calls to write_file. \
         This indicates a degenerate loop where the model is not making progress.\n"
    ));
    assert!(!docker_agent_stopped_a_degenerate_loop(
        "Error: failed to create runtime: connection refused\n"
    ));
    assert!(!docker_agent_stopped_a_degenerate_loop(""));
}

/// Whether the model's *reply* was "pong", not just reasoning that
/// mentions it. docker-agent streams reasoning and reply with no
/// separator, so a reply is the last line alone or glued onto the end of
/// the reasoning's last sentence (`...no extra text.pong`).
fn docker_agent_reply_is_pong(stdout: &str) -> bool {
    let Some(last) = stdout.lines().map(str::trim).rev().find(|l| !l.is_empty()) else {
        return false;
    };
    let alone = last.trim_matches(|c: char| !c.is_alphanumeric());
    let tail = last.len().saturating_sub("pong".len());
    alone.eq_ignore_ascii_case("pong")
        || (last
            .get(tail..)
            .is_some_and(|t| t.eq_ignore_ascii_case("pong"))
            && last[..tail].ends_with(['.', '!', '?']))
}

#[test]
fn docker_agent_reply_is_pong_tells_a_reply_from_reasoning() {
    for reply in [
        "pong\n",
        "Pong.\n",
        "Thinking.\n\npong\n",
        "I just need to output \"pong\".pong\n",
        "no extra text or punctuation.pong",
    ] {
        assert!(docker_agent_reply_is_pong(reply), "{reply:?}");
    }
    for reasoning in [
        "",
        "po",
        "The word is pong.\n",
        "They said \"say the word: pong\"\n",
        "I should say pong",
        "I should say \"pong\"",
        "I should avoid saying pingpong",
        "I should say &#39;pong",
    ] {
        assert!(!docker_agent_reply_is_pong(reasoning), "{reasoning:?}");
    }
}

/// The agent file as docker-agent had it while it ran.
struct SeenAgentFile {
    name: String,
    text: String,
    #[cfg(unix)]
    mode: u32,
}

/// Reads the agent file `launch docker-agent` writes, while the launch
/// runs: it is removed when docker-agent exits, so nothing is left to read
/// afterwards. Looks in the fresh homes [`fresh_home`] makes for this
/// integration from the moment it starts, which are the only ones this
/// test's launches use.
struct DockerAgentFileWatch {
    seen: Arc<Mutex<Option<SeenAgentFile>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl DockerAgentFileWatch {
    fn start() -> Self {
        use std::sync::atomic::Ordering::SeqCst;
        const HOME_PREFIX: &str = "llmman-e2e-docker-agent-";
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before epoch")
            .as_nanos();
        let seen = Arc::new(Mutex::new(None));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread = {
            let (seen, stop) = (Arc::clone(&seen), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(SeqCst) {
                    let homes = std::fs::read_dir(std::env::temp_dir())
                        .into_iter()
                        .flatten()
                        .flatten()
                        .filter(|e| {
                            e.file_name()
                                .to_string_lossy()
                                .strip_prefix(HOME_PREFIX)
                                .and_then(|nanos| nanos.parse::<u128>().ok())
                                .is_some_and(|nanos| nanos >= started)
                        });
                    for home in homes {
                        let dir = docker_agent_state_dir(&home.path());
                        for file in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                            let name = file.file_name().to_string_lossy().into_owned();
                            if !(name.starts_with("llmman-agent-") && name.ends_with(".yaml")) {
                                continue;
                            }
                            if let Ok(text) = std::fs::read_to_string(file.path()) {
                                #[cfg(unix)]
                                let mode = {
                                    use std::os::unix::fs::PermissionsExt;
                                    let Ok(meta) = file.metadata() else {
                                        continue;
                                    };
                                    meta.permissions().mode() & 0o777
                                };
                                *seen.lock().unwrap() = Some(SeenAgentFile {
                                    name,
                                    text,
                                    #[cfg(unix)]
                                    mode,
                                });
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        };
        Self {
            seen,
            stop,
            thread: Some(thread),
        }
    }

    /// What the watcher read, which a launch that ran leaves it.
    fn seen(&self) -> std::sync::MutexGuard<'_, Option<SeenAgentFile>> {
        self.seen.lock().unwrap()
    }
}

impl Drop for DockerAgentFileWatch {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Where the launch writes its agent file: llmman's own state directory.
fn docker_agent_state_dir(home: &Path) -> PathBuf {
    home.join(".config/llmman/launch/docker-agent")
}

/// Checks what `launch_docker_agent` promises: it writes its own agent
/// file under `~/.config/llmman`, private to the user, removes it when
/// docker-agent exits, and puts nothing in docker-agent's own
/// `~/.config/cagent`. The last is asserted as "no llmman settings in
/// that file" rather than "that directory is absent", because
/// docker-agent creates it itself on first run.
///
/// Runs on every platform: `docker_agent_config_dir` hangs off
/// `llmman.conf`'s directory, which resolves `~` through
/// `HOME`/`USERPROFILE`, so Windows writes into this temp home too.
fn docker_agent_left_the_users_own_config_alone(home: &Path, seen: Option<&SeenAgentFile>) {
    let generated = seen.unwrap_or_else(|| {
        panic!(
            "no agent file was seen in {} while docker-agent ran",
            docker_agent_state_dir(home).display()
        )
    });
    // One per process, named after it, so concurrent launches never read
    // each other's.
    let pid = generated
        .name
        .strip_prefix("llmman-agent-")
        .and_then(|rest| rest.strip_suffix(".yaml"));
    assert!(
        pid.is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit())),
        "unexpected agent file name {}",
        generated.name
    );
    #[cfg(unix)]
    assert_eq!(
        generated.mode, 0o600,
        "the agent file is readable by others"
    );
    let text = &generated.text;
    assert!(
        text.contains(&format!("base_url: \"{}/v1\"", llmman::daemon::server())),
        "generated agent does not route at the daemon: {text}"
    );
    assert!(
        // MODEL as `launch` resolves it before the launcher sees it,
        // spelled out the way `launch_cline_with_model` does.
        text.contains("model: \"docker.io/ai/qwen3.5:0.8b\""),
        "generated agent does not name the resolved model: {text}"
    );
    // Version 11 only for a document that carries `capabilities`; the
    // text-only version 2 is what Docker Desktop's docker-agent reads.
    let version = if text.contains("capabilities:") {
        "version: \"11\""
    } else {
        "version: \"2\""
    };
    assert!(
        text.lines().any(|line| line == version),
        "generated agent has the wrong config version for its models (want {version}): {text}"
    );
    // The key is named, not written, so a `--provider` launch cannot
    // leave a real credential in this file.
    assert!(
        text.contains("token_key: LLMMAN_API_KEY"),
        "generated agent does not read its key from the environment: {text}"
    );
    assert!(
        !text.contains("api_key"),
        "generated agent persisted a credential: {text}"
    );

    // Removed with docker-agent: the directory holds nothing of the launch.
    let dir = docker_agent_state_dir(home);
    let left: Vec<String> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        left.is_empty(),
        "launch docker-agent left {left:?} in {}",
        dir.display()
    );

    let theirs = home.join(".config/cagent/config.yaml");
    if let Ok(text) = std::fs::read_to_string(&theirs) {
        assert!(
            !text.contains("llmman"),
            "llmman wrote into docker-agent's own config at {}: {text}",
            theirs.display()
        );
    }
}

#[test]
fn launch_hermes_with_model() {
    eprintln!("[test] launch_hermes_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_hermes_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("hermes") {
        eprintln!(
            "skipping: hermes not on PATH — https://hermes-agent.nousresearch.com/install.sh"
        );
        return;
    }

    // `-z <prompt>`: hermes's own "purest one-shot" mode — single prompt
    // in, final reply text out, nothing else on stdout/stderr (see
    // hermes-agent.nousresearch.com/docs/reference/cli-commands).
    launch_and_assert("hermes", &["-z", PROMPT]);
}

#[test]
fn launch_openclaw_with_model() {
    eprintln!("[test] launch_openclaw_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_openclaw_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("openclaw") {
        eprintln!("skipping: openclaw not on PATH — npm install -g openclaw");
        return;
    }

    // `agent --local --message <prompt> --agent main`: one embedded turn,
    // no Gateway/TUI. Verified directly against the real published
    // `openclaw` npm package (2026.7.1-2) — its `--help` doesn't actually
    // have an `exec` subcommand despite docs.openclaw.ai/cli/agent
    // describing one; `--local` still requires an explicit session
    // selector (`--agent main`, the default agent onboarding creates).
    launch_and_assert_with(
        "openclaw",
        &["agent", "--local", "--message", PROMPT, "--agent", "main"],
        retry_on_stderr(openclaw_pull_registry_flake),
        |_stdout| false,
        reply_contains_pong,
        false,
        assert_openclaw_declares_the_served_window,
    );
}

fn assert_openclaw_declares_the_served_window(home: &Path) {
    let path = home.join(".openclaw").join("openclaw.json");
    let config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .expect("openclaw.json is JSON");
    let entry = config["models"]["providers"]["ollama"]["models"]
        .as_array()
        .and_then(|models| {
            models
                .iter()
                .find(|m| m["id"] == model_reference().as_str())
        })
        .unwrap_or_else(|| panic!("no {} entry in {}", model_reference(), path.display()));
    let served = llmman::daemon::running_context_length(&model_reference())
        .expect("the daemon reports the window it serves");
    assert_eq!(entry["contextWindow"], served, "{entry}");
    assert_eq!(entry["contextTokens"], served, "{entry}");
}

/// Posts `body` to `route` and asserts the reply stopped with an answer;
/// `finish` and `answer` are JSON pointers into it. Without a thinking
/// budget, MODEL's `low` thinking used all 120 tokens at temperature 0 (#703).
fn assert_low_effort_answers(route: &str, body: serde_json::Value, finish: &str, answer: &str) {
    let _guard = lock_serial();
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    warm_model();

    let reply: serde_json::Value = reqwest::blocking::Client::builder()
        .timeout(TIMEOUT)
        .build()
        .expect("build client")
        .post(format!("{}{route}", llmman::daemon::server()))
        .json(&body)
        .send()
        .expect("send the request")
        .json()
        .expect("a JSON reply");
    assert_eq!(
        reply.pointer(finish),
        Some(&"stop".into()),
        "{route}: {reply}"
    );
    let answer = reply
        .pointer(answer)
        .and_then(|a| a.as_str())
        .unwrap_or_default();
    assert!(!answer.trim().is_empty(), "{route}: {reply}");
}

#[test]
fn low_reasoning_effort_leaves_room_for_the_answer() {
    assert_low_effort_answers(
        "/v1/chat/completions",
        serde_json::json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "Summarize: the sky is blue." }],
            "max_tokens": 120,
            "temperature": 0,
            "reasoning_effort": "low",
        }),
        "/choices/0/finish_reason",
        "/choices/0/message/content",
    );
}

#[test]
fn ollama_think_low_leaves_room_for_the_answer() {
    assert_low_effort_answers(
        "/api/chat",
        serde_json::json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "Summarize: the sky is blue." }],
            "stream": false,
            "think": "low",
            "options": { "num_predict": 120, "temperature": 0 },
        }),
        "/done_reason",
        "/message/content",
    );
}

#[test]
fn ollama_generate_think_low_leaves_room_for_the_answer() {
    assert_low_effort_answers(
        "/api/generate",
        serde_json::json!({
            "model": MODEL,
            "prompt": "Summarize: the sky is blue.",
            "stream": false,
            "think": "low",
            "options": { "num_predict": 120, "temperature": 0 },
        }),
        "/done_reason",
        "/response",
    );
}

#[test]
fn launch_qwen_with_model() {
    eprintln!("[test] launch_qwen_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_qwen_with_model: acquired SERIAL");

    // No on_path skips: ci.yml's install_cli already fails the job when
    // qwen did not become a working binary, and a skip here would hide
    // exactly that (the ask on #332). Only a qwen that runs but lacks
    // `--safe-mode` (an older install) is skipped.
    if let Ok(help) = std::process::Command::new("qwen").arg("--help").output() {
        let shown = [help.stdout, help.stderr].concat();
        if help.status.success() && !String::from_utf8_lossy(&shown).contains("--safe-mode") {
            eprintln!("skipping: the installed qwen has no --safe-mode");
            return;
        }
    }
    //
    // Positional prompt, and first: `-p` is deprecated in 0.22.3, and
    // `--exclude-tools` is an array option that would swallow a prompt
    // placed after it. `--safe-mode` trims Qwen Code's eager tool set from
    // 23 to 10, but its `tool_search` can add the rest back on a later
    // turn, so `report_findings` is excluded by name as well: that tool's
    // `summary` field carries `maxLength: 2000`, which llama.cpp's
    // json-schema-to-grammar renders as `char{0,2000}` and its grammar
    // parser refuses at exactly that repetition count, for any model whose
    // template constrains tool calls with a grammar — MODEL's does. The
    // request then fails with a 400 before generating (issue #352).
    launch_and_assert_tolerating(
        "qwen",
        &[PROMPT, "--safe-mode", "--exclude-tools", "report_findings"],
        qwen_loop_detection,
    );
}

/// Qwen Code's own loop detector stops a run and exits 1 when a small
/// model repeats a tool call — a property of MODEL's sampling, not of
/// llmman, so tolerated the same way a timeout or a missing "pong" already
/// are (see `openclaw_pull_registry_flake` for the same shape).
fn qwen_loop_detection(stderr: &str) -> bool {
    stderr.contains("Loop detection halted the run")
}

#[test]
fn launch_dsh_with_model() {
    eprintln!("[test] launch_dsh_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_dsh_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("dsh") {
        eprintln!("skipping: dsh not on PATH — npm install -g @deepseek-ai/dsh");
        return;
    }

    // `--profile headless <prompt>`: dsh's own one-shot mode — answers
    // one task, prints the final assistant message, and exits. The
    // default `web` profile `llmman launch dsh` execs otherwise boots a
    // persistent server with no text reply, so it alone wouldn't fit
    // this file's launch_and_assert/"pong" pattern at all; a caller-
    // supplied `--profile` overrides it (see `dsh_args` in
    // `cmd::launch`) for exactly this case.
    launch_and_assert("dsh", &["--profile", "headless", PROMPT]);
}

#[test]
fn launch_goose_with_model() {
    eprintln!("[test] launch_goose_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_goose_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    // Skipped rather than failed, unlike the npm CLIs: ci.yml can't
    // install goose on aarch64-pc-windows (no asset at v1.50.0) or on a
    // Windows runner whose bash has no `unzip` — see its own comment.
    if !on_path("goose") {
        eprintln!("skipping: goose not on PATH — https://github.com/aaif-goose/goose");
        return;
    }

    // `run -t <prompt> --no-session`: goose's own headless mode — one
    // instruction in, reply out, no session file left behind.
    launch_and_assert_rejecting(
        "goose",
        &["run", "-t", PROMPT, "--no-session"],
        goose_request_failed,
    );
}

#[test]
fn launch_vibe_with_model() {
    eprintln!("[test] launch_vibe_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_vibe_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("vibe") {
        eprintln!("skipping: vibe not on PATH — https://github.com/mistralai/mistral-vibe");
        return;
    }

    // `-p`: vibe's headless mode, one prompt in, reply out.
    launch_and_assert("vibe", &["-p", PROMPT]);
}

#[test]
fn launch_muse_with_model() {
    eprintln!("[test] launch_muse_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_muse_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("muse") {
        eprintln!("skipping: muse not on PATH — https://dev.meta.ai/docs/muse-code");
        return;
    }

    // Muse Code's reminder agents keep `exec` open until each makes a tool
    // call, which the test model does not reliably do. `launch muse` leaves
    // them as the user has them.
    launch_and_assert_strict("muse", &["exec", "--disable-reminders", PROMPT]);
}

#[test]
fn launch_pool_with_model() {
    eprintln!("[test] launch_pool_with_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] launch_pool_with_model: acquired SERIAL");
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    if !on_path("pool") {
        eprintln!("skipping: pool not on PATH — https://github.com/poolsideai/pool");
        return;
    }

    // `exec -p` is Pool's one-shot mode.
    launch_and_assert_strict("pool", &["exec", "-p", PROMPT]);
}

/// goose exits 0 even when no request reached a model — verified against
/// 1.50.0 at a dead port ("Network error: ...") and at a 500 ("Ran into
/// this error: ..."). Without this a broken `goose_env` would read as the
/// model not saying "pong": retried, warned, green. Its third zero-exit
/// shape, "The model returned an empty response", stays retried — a 0.8b
/// model can legitimately produce one.
fn goose_request_failed(stdout: &str) -> bool {
    stdout.contains("Network error:") || stdout.contains("Ran into this error:")
}

/// `launch goose-desktop` hands the desktop app the same provider, model
/// and key as the CLI, and leaves the user's goose config alone. The list
/// of models goose switches among is a provider file in goose's
/// `custom_providers` directory, which exists while the app runs and is
/// removed when it exits; the provider is `llmman`, which reads its key from
/// `LLMMAN_API_KEY` and its endpoint from that file. The only `OPENAI_*`
/// variables set are `OPENAI_API_KEY` and `OPENAI_HOST`, for the desktop
/// app's separate dictation provider; chat stays on the provider file.
///
/// The one test here that stubs its binary: Goose Desktop is a GUI with
/// no headless mode, so a real launch could only ever skip on a CI
/// runner. The shim records the environment it was given and the provider
/// file as it stands while it runs, which is what the desktop path
/// actually risks getting wrong.
#[test]
fn launch_goose_desktop_env() {
    let _guard = lock_serial();
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH (required to serve any model)");
        return;
    }
    warm_model();

    let home = fresh_home("goose-desktop");
    let shim_dir = home.join("shim");
    std::fs::create_dir_all(&shim_dir).expect("create shim dir");
    let dump = home.join("env.txt");
    let provider_copy = home.join("provider.json");
    // goose's `custom_providers` directory: under the config directory,
    // which Windows takes from `%APPDATA%` (not set by `HOME`), so there it
    // is moved under `GOOSE_PATH_ROOT`.
    let goose_root = home.join("goose-root");
    let provider_dir = if cfg!(windows) {
        goose_root.join("config").join("custom_providers")
    } else {
        home.join(".config/goose/custom_providers")
    };

    // Only the variables under test are recorded, never the whole
    // environment: this inherits the runner's, and a failing assertion
    // below prints what it read. The dump path is hardcoded into the
    // script, so the shim needs nothing from the environment it records.
    let shim = if cfg!(windows) {
        let path = shim_dir.join("goose-desktop.cmd");
        let d = dump.display();
        let (p, c) = (provider_dir.display(), provider_copy.display());
        std::fs::write(
            &path,
            format!(
                "@echo off\r\n\
                 set GOOSE_ > \"{d}\" 2>nul\r\n\
                 set OPENAI_ >> \"{d}\" 2>nul\r\n\
                 set OLLAMA_HOST >> \"{d}\" 2>nul\r\n\
                 set LLMMAN_API_KEY >> \"{d}\" 2>nul\r\n\
                 type \"{p}\\*.json\" > \"{c}\" 2>nul\r\n\
                 exit /b 0\r\n"
            ),
        )
        .expect("write shim");
        path
    } else {
        let path = shim_dir.join("goose-desktop");
        std::fs::write(
            &path,
            format!(
                "#!/bin/sh\n\
                 env | grep -E '^(GOOSE_|OPENAI_|OLLAMA_HOST=|LLMMAN_API_KEY=)' > '{}'\n\
                 cat '{}'/*.json > '{}'\n\
                 exit 0\n",
                dump.display(),
                provider_dir.display(),
                provider_copy.display()
            ),
        )
        .expect("write shim");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod shim");
        }
        path
    };
    assert!(shim.is_file());

    // A configuration the user already has. Seeded rather than left
    // absent: an empty home only proves nothing was created, not that an
    // existing provider survives, which is what this target promises.
    let goose_config = home.join(".config").join("goose");
    std::fs::create_dir_all(&goose_config).expect("create goose config dir");
    std::fs::write(goose_config.join("config.yaml"), GOOSE_CONFIG_SENTINEL)
        .expect("seed goose config");

    // Prepended, so `find_on_path("goose-desktop")` reaches the shim
    // before any real install on this machine.
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![shim_dir.clone()];
    dirs.extend(std::env::split_paths(&path_var));
    let new_path = std::env::join_paths(dirs).expect("join PATH");

    let mut cmd = Command::new(llmman_bin());
    cmd.arg("launch")
        .arg("goose-desktop")
        .arg("--model")
        .arg(MODEL)
        .env("PATH", new_path)
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", data_home(&home));
    if cfg!(windows) {
        cmd.env("GOOSE_PATH_ROOT", &goose_root);
    }
    let output = try_spawn_with_timeout(
        cmd,
        TIMEOUT,
        &format!("`llmman launch goose-desktop --model {MODEL}`"),
    )
    .unwrap_or_else(|timed_out| panic!("{}", timed_out.message));
    assert!(
        output.status.success(),
        "launch goose-desktop failed (status: {:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let dumped = std::fs::read_to_string(&dump).expect("shim did not record its environment");
    // The provider file as the app saw it while it ran.
    let provider = std::fs::read_to_string(&provider_copy)
        .expect("the shim found no provider file in goose's custom_providers directory");
    // Read before the assertions, so a failing one cannot leave the
    // recorded values on disk.
    let config_after = std::fs::read_to_string(goose_config.join("config.yaml")).ok();
    let mut left_in_config: Vec<String> = std::fs::read_dir(&goose_config)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    left_in_config.sort();
    let left_in_providers: Vec<String> = std::fs::read_dir(&provider_dir)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    let _ = std::fs::remove_dir_all(&home);

    let get = |key: &str| {
        dumped
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{key}=")))
            .map(str::trim)
    };
    // What a failure is allowed to print: the key's value is llmman's to
    // hand out, not this log's to carry.
    let shown = dumped
        .lines()
        .map(|l| match l.split_once('=') {
            Some((k, _)) if k.ends_with("API_KEY") => format!("{k}=<redacted>"),
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Per launch: `llmman-<launcher pid>`, digits only after the prefix.
    let provider_name = get("GOOSE_PROVIDER").unwrap_or_default();
    assert!(
        provider_name
            .strip_prefix("llmman-")
            .is_some_and(|pid| !pid.is_empty() && pid.chars().all(|c| c.is_ascii_digit())),
        "GOOSE_PROVIDER is not llmman-<pid> in:\n{shown}"
    );
    let key = get("LLMMAN_API_KEY").unwrap_or_default();
    assert!(!key.is_empty(), "no LLMMAN_API_KEY in:\n{shown}");
    // Exactly two `OPENAI_*` variables are expected: Goose Desktop's
    // separate dictation provider reads them to reach llmman, with the same
    // key and the daemon's origin. Chat stays on `GOOSE_PROVIDER` and the
    // provider file, so nothing else may be set that could point goose's
    // `openai` provider anywhere (OPENAI_BASE_PATH, OPENAI_MODEL, ...).
    assert!(
        get("OPENAI_API_KEY") == Some(key),
        "OPENAI_API_KEY is missing or is not the LLMMAN_API_KEY value in:\n{shown}"
    );
    assert!(
        get("OPENAI_HOST").is_some_and(|h| h.trim_end_matches('/') == llmman::daemon::server()),
        "OPENAI_HOST is missing or is not the daemon's origin in:\n{shown}"
    );
    assert!(
        dumped
            .lines()
            .filter(|l| l.starts_with("OPENAI_"))
            .all(|l| l.starts_with("OPENAI_API_KEY=") || l.starts_with("OPENAI_HOST=")),
        "an unexpected OPENAI_* variable is set in:\n{shown}"
    );
    // llmman resolves the short name before launching (see
    // `shortnames::resolve`), so this is the resolved
    // reference, not necessarily MODEL verbatim.
    let model = get("GOOSE_MODEL").unwrap_or_default();
    assert!(
        model.contains(MODEL),
        "GOOSE_MODEL does not name {MODEL} in:\n{shown}"
    );

    let document: serde_json::Value =
        serde_json::from_str(&provider).expect("the provider file is JSON");
    assert_eq!(document["name"], provider_name);
    assert_eq!(document["engine"], "openai");
    assert_eq!(document["base_path"], "v1/chat/completions");
    assert_eq!(document["dynamic_models"], false);
    assert_eq!(document["api_key_env"], "LLMMAN_API_KEY");
    // Named, never written: the file is on disk while the app runs.
    assert!(document.get("api_key").is_none());
    assert_provider_file_holds_no_credential(&provider, &document, key);
    assert!(
        document["models"]
            .as_array()
            .is_some_and(|models| models.iter().any(|m| m["name"] == model)),
        "the provider file does not list the starting model {model}"
    );
    // Scheme and authority only: goose appends `base_path`, so a `/v1`
    // here would request `/v1/v1/chat/completions`, and any other path,
    // query or fragment lands somewhere the daemon does not serve.
    // Checked structurally — rejecting `/v1` alone lets the rest past.
    let host = document["base_url"].as_str().expect("no base_url");
    let authority = host
        .strip_prefix("http://")
        .or_else(|| host.strip_prefix("https://"))
        .unwrap_or_else(|| panic!("base_url is not an http(s) URL: {host}"));
    assert!(
        // A lone trailing slash still names the origin; anything after
        // it does not.
        !authority.trim_end_matches('/').contains(['/', '?', '#']),
        "base_url is not a bare origin: {host}"
    );
    assert_eq!(host.trim_end_matches('/'), llmman::daemon::server());

    // Byte-identical, and alone: a launch that rewrote, replaced or
    // deleted the provider the user configured — or left a `.bak` beside
    // it, as the file-configured targets do — fails here.
    assert_eq!(
        config_after.as_deref(),
        Some(GOOSE_CONFIG_SENTINEL),
        "launch goose-desktop changed the user's config.yaml"
    );
    // The provider file is gone with the app; the directory it was written
    // to is goose's own, which launch created and leaves empty.
    assert!(
        left_in_providers.is_empty(),
        "launch goose-desktop left {left_in_providers:?} in goose's custom_providers"
    );
    let expected: &[&str] = if cfg!(windows) {
        &["config.yaml"]
    } else {
        &["config.yaml", "custom_providers"]
    };
    assert_eq!(
        left_in_config, expected,
        "launch goose-desktop left files in ~/.config/goose"
    );
}

/// The provider file is on disk while the app runs, so it must hold no
/// credential. What `key` (the `LLMMAN_API_KEY` the app was handed) lets this
/// check say depends on what it is:
///
///   - a session token or the daemon's own key is a secret and long and
///     random: the file must not contain it anywhere;
///   - [`llmman::providers::PLACEHOLDER_API_KEY`], what a launch is handed
///     when this shell holds no provider key (as on CI), is public and is
///     also the provider's own name (`name`, `display_name`), so a substring
///     test trips on the file's own label. It may stand only in those two
///     fields, and nowhere else, not even as a whole value.
///
/// Either way the file must hold the value of no credential-looking variable
/// of this environment (a provider key set in the shell, a CI token), which is
/// what a real leak into it would be. Failures name the variable, not the
/// value.
fn assert_provider_file_holds_no_credential(
    provider: &str,
    document: &serde_json::Value,
    key: &str,
) {
    if key == llmman::providers::PLACEHOLDER_API_KEY {
        let fields = document
            .as_object()
            .expect("the provider file is an object");
        for (field, value) in fields {
            assert!(
                value.as_str() != Some(key) || matches!(field.as_str(), "name" | "display_name"),
                "the provider file holds the placeholder key in `{field}`"
            );
        }
        let models = document["models"].as_array().expect("models");
        assert!(
            models.iter().all(|m| m["name"] != key),
            "a listed model is named like the placeholder key"
        );
    } else {
        assert!(!provider.contains(key), "the provider file holds the key");
    }
    for (name, value) in std::env::vars() {
        let credential = ["_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"]
            .iter()
            .any(|suffix| name.to_uppercase().ends_with(suffix));
        // Short values are no secret worth the false alarms a substring
        // of a model name would raise.
        if credential && value.len() >= 12 && value != key {
            assert!(
                !provider.contains(&value),
                "the provider file holds the value of ${name}"
            );
        }
    }
}

/// Seeded into the test's `~/.config/goose/config.yaml`: a provider that
/// is not llmman, so a launch that honored the file instead of the
/// environment would also be visible in `GOOSE_PROVIDER`.
const GOOSE_CONFIG_SENTINEL: &str = "GOOSE_PROVIDER: anthropic\nGOOSE_MODEL: claude-sonnet-4\n";

/// Verifies `daemon::ensure_server`'s fast-fail path end to end: when the
/// auto-spawned `llmman serve` dies during startup, the client command
/// must report the daemon's exit within seconds (via the poll loop's
/// try_wait) instead of polling a dead port for the full 60s, and its
/// error must carry the exit status plus the daemon log's tail.
///
/// The daemon is made to die instantly and deterministically, with no
/// network and no interference with any real daemon on the machine:
///
///   - `LLMMAN_HOST` points at a loopback port nothing listens on, so
///     the client never reuses (or stops) the developer's real daemon;
///   - `LLMMAN_RUNTIME=path` with a fake `llama-server` first on `PATH`,
///     so serve's runtime resolution returns immediately without probing
///     a container engine or downloading anything (it is found but never
///     executed: serve dies before launching it);
///   - `LLMMAN_MODELS` points at `<tmp>/store` while `<tmp>/cache`
///     already exists as a regular FILE, so `serve_async`'s
///     `create_dir_all(cache)` fails right after resolving llama-server,
///     before the listener ever binds. `<tmp>/serve.log` itself stays
///     writable, so the failure reaches the log and the client's error
///     can quote its tail.
///
/// Unlike the launch tests above, this needs neither `SERIAL` (its
/// daemon slot is its own unused port), `warm_model`, nor any binary on
/// the real `PATH`.
#[test]
fn ensure_server_fails_fast_when_daemon_dies_at_startup() {
    let (dir, port, path) = dead_daemon_setup("dead-daemon");

    let mut cmd = Command::new(llmman_bin());
    cmd.arg("pull").arg(MODEL);
    cmd.env("LLMMAN_HOST", format!("127.0.0.1:{port}"))
        .env("LLMMAN_MODELS", dir.join("store"))
        .env("LLMMAN_RUNTIME", "path")
        .env("PATH", path);

    let start = Instant::now();
    // 45s: comfortably above the few seconds a fast-fail takes, but below
    // ensure_server's own 60s poll, so a regression to the old
    // wait-out-the-timeout behavior fails here as a timeout rather than
    // passing slowly.
    let output = spawn_with_timeout(
        cmd,
        Duration::from_secs(45),
        "`llmman pull` against a daemon that dies at startup",
    );
    let elapsed = start.elapsed();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "pull against a dead daemon unexpectedly succeeded\n--- stderr ---\n{stderr}"
    );
    assert!(
        stderr.contains("exited during startup"),
        "expected the daemon's startup exit to be reported\n--- stderr ---\n{stderr}"
    );
    assert!(
        stderr.contains("last lines of"),
        "expected the error to quote the daemon log's tail\n--- stderr ---\n{stderr}"
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "fast-fail took {elapsed:?}; it should report within seconds, \
         not wait out ensure_server's 60s poll"
    );
}

#[cfg(unix)]
#[test]
fn serve_detach_concurrent_starts_reuse_a_daemon_that_outlives_its_callers() {
    fn version(host: &str) -> Result<serde_json::Value, reqwest::Error> {
        reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(1))
            .build()?
            .get(format!("http://{host}/api/version"))
            .send()?
            .error_for_status()?
            .json()
    }

    struct StopDaemon {
        host: String,
        pid: Option<u32>,
    }
    impl Drop for StopDaemon {
        fn drop(&mut self) {
            // A failed caller can leave its detached child initializing.
            // Give it time to bind before looking up the PID for cleanup.
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut pid = self.pid;
            while pid.is_none() {
                pid = version(&self.host)
                    .ok()
                    .and_then(|body| body["pid"].as_u64().and_then(|pid| u32::try_from(pid).ok()));
                if pid.is_some() || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if let Some(pid) = pid.filter(|pid| *pid > 1 && *pid != std::process::id()) {
                unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let host = format!("127.0.0.1:{}", free_loopback_port());
    let start = || {
        let mut cmd = Command::new(llmman_bin());
        cmd.args(["serve", "--detach", "--runtime", "path"])
            .env("LLMMAN_HOST", &host)
            .env("LLMMAN_MODELS", dir.path().join("store"))
            .env("LLMMAN_SAFETENSORS_ENGINE", "vllm")
            .env("LLMMAN_AUTH", "off")
            .env_remove("LLMMAN_TLS_CERT")
            .env_remove("LLMMAN_TLS_KEY");
        let out = spawn_with_timeout(cmd, Duration::from_secs(30), "llmman serve --detach");
        assert!(
            out.status.success(),
            "serve --detach failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    let mut daemon = StopDaemon {
        host: host.clone(),
        pid: None,
    };
    // Start both clients together against an initially empty port. They may
    // both spawn: the port bind picks the winner. The deterministic daemon
    // unit test separately covers the exited child's listener recheck.
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let callers: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    gate.wait();
                    start();
                })
            })
            .collect();
        for caller in callers {
            caller.join().unwrap();
        }
    });
    let pid = version(&host).unwrap()["pid"].as_u64().unwrap() as u32;
    assert!(pid > 1 && pid != std::process::id());
    daemon.pid = Some(pid);
    start();
    assert_eq!(
        version(&host).unwrap()["pid"].as_u64(),
        Some(u64::from(pid))
    );
}

#[test]
fn serve_detach_rejects_an_unrelated_listener() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = listener.local_addr().unwrap().to_string();
    listener.set_nonblocking(true).unwrap();
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let responder = std::thread::spawn(move || loop {
        if !matches!(
            stopped.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ) {
            break;
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                // Read the whole request, and close only after the client has:
                // closing with unread bytes sends a reset on Windows (os error
                // 10053), which the client reports instead of the reply.
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let (mut request, mut buf) = (Vec::new(), [0u8; 512]);
                while !request.ends_with(b"\r\n\r\n") {
                    match stream.read(&mut buf) {
                        Ok(n) if n > 0 => request.extend_from_slice(&buf[..n]),
                        _ => break,
                    }
                }
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"version\":\"other\"}",
                );
                let _ = stream.shutdown(std::net::Shutdown::Write);
                while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => panic!("accept fake listener: {err}"),
        }
    });

    let mut cmd = Command::new(llmman_bin());
    cmd.args(["serve", "--detach"]).env("LLMMAN_HOST", &host);
    let out = spawn_with_timeout(
        cmd,
        Duration::from_secs(10),
        "serve --detach at non-llmman port",
    );
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("did not return a llmman daemon identity"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    drop(stop);
    responder.join().unwrap();
}

/// `llmman launch qwen` with no `--model` is no longer refused on the flag:
/// the model is picked once the daemon answers. Under the dead-daemon setup
/// it is the daemon's startup exit that is reported, quickly, and never "qwen
/// needs a model".
#[test]
fn launch_qwen_without_a_model_goes_on_to_the_daemon() {
    let (dir, port, path) = dead_daemon_setup("qwen-no-model");

    let mut cmd = Command::new(llmman_bin());
    cmd.arg("launch").arg("qwen");
    cmd.env("HOME", &dir)
        .env("USERPROFILE", &dir)
        .env("QWEN_HOME", dir.join(".qwen"))
        .env("LLMMAN_HOST", format!("127.0.0.1:{port}"))
        .env("LLMMAN_MODELS", dir.join("store"))
        .env("LLMMAN_RUNTIME", "path")
        .env("PATH", path);

    let start = Instant::now();
    let output = spawn_with_timeout(
        cmd,
        Duration::from_secs(45),
        "`llmman launch qwen` with no --model",
    );
    let elapsed = start.elapsed();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "launch with a dead daemon succeeded\n{stderr}"
    );
    assert!(!stderr.contains("needs a model"), "{stderr}");
    assert!(
        stderr.contains("exited during startup") || stderr.contains("qwen is not installed"),
        "{stderr}"
    );
    // 30s, like the dead-daemon test: a runner busy with the model tests
    // beside it is slow, not wrong.
    assert!(elapsed < Duration::from_secs(30), "took {elapsed:?}");
}

/// `--provider` with no `--model` is accepted by the flags (it starts on the
/// provider's default), a blank one is still refused, and the help no longer
/// says a model is required.
#[test]
fn launch_help_and_flags_describe_a_provider_that_needs_no_model() {
    let help = Command::new(llmman_bin())
        .args(["launch", "--help"])
        .output()
        .expect("llmman launch --help");
    let help = String::from_utf8_lossy(&help.stdout);
    assert!(!help.contains("Requires --model"), "{help}");
    assert!(help.contains("default"), "{help}");
    // Said plainly: which agents take one model and which read their own.
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        help.contains("except in Gemini CLI, which takes one model"),
        "{help}"
    );
    assert!(
        help.contains("claude, codex, opencode, hermes and openclaw only"),
        "{help}"
    );

    let blank = Command::new(llmman_bin())
        .args(["launch", "claude", "--provider", " "])
        .output()
        .expect("llmman launch claude --provider ' '");
    assert!(!blank.status.success());
    assert!(
        String::from_utf8_lossy(&blank.stderr).contains("--provider needs a provider id"),
        "{}",
        String::from_utf8_lossy(&blank.stderr)
    );
}

/// A fresh `HOME` in which any daemon `llmman` spawns dies at startup, a
/// port nothing answers on for `LLMMAN_HOST`, and the `PATH` that makes
/// it so; see `ensure_server_fails_fast_when_daemon_dies_at_startup`.
fn dead_daemon_setup(label: &str) -> (PathBuf, u16, std::ffi::OsString) {
    let dir = fresh_home(label);
    let bin_dir = dir.join("bin");
    std::fs::create_dir_all(&bin_dir).expect("create fake bin dir");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let fake = bin_dir.join("llama-server");
        std::fs::write(&fake, "#!/bin/sh\nexit 0\n").expect("write fake llama-server");
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake llama-server");
    }
    // find_on_path probes `.exe`, `.cmd` and `.bat` on Windows; `.exe` is
    // the natural fake, and any content works: it is found, not executed.
    #[cfg(windows)]
    std::fs::write(bin_dir.join("llama-server.exe"), "not a real executable")
        .expect("write fake llama-server");

    std::fs::write(dir.join("cache"), "a file where serve expects a directory")
        .expect("write cache blocker file");

    // Bound once to reserve a definitely-free port number, then dropped:
    // the port must NOT stay listening, or ensure_server would take a
    // successful connect as "a daemon is already running" and never spawn
    // the one under test.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind probe listener")
        .local_addr()
        .expect("probe listener addr")
        .port();

    let path = std::env::join_paths(std::iter::once(bin_dir).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("join PATH");
    (dir, port, path)
}

/// True for the one openclaw-specific failure shape confirmed live in
/// CI that isn't an llmman bug: its own onboarding independently
/// re-verifies whatever model it's given against a real public Docker
/// Hub registry path (`docker.io/ai/<name>`) — unrelated to our own
/// server, since it happens even for a model our server already has —
/// and that registry lookup is itself flaky/rate-limited: "pull failed:
/// copy image: docker.io/ai/... requested access to the resource is
/// denied". A real external dependency outside llmman's control, so
/// tolerated the same way a timeout or a missing "pong" already are. A
/// refusal [`registry_pull_flake`] knows is that same registry's.
fn openclaw_pull_registry_flake(stderr: &str) -> bool {
    stderr.contains("pull failed: copy image")
        || stderr.contains("FailoverError")
        || registry_pull_flake(stderr)
}

/// A tiny (135M-parameter, 8-bit-quantized) real safetensors model
/// already published in `mlx-community`'s own MLX-converted form —
/// small enough to pull quickly in CI, unlike [`MODEL`] (a ~740MB GGUF,
/// llama-server's own territory, never this file's own concern for the
/// SafeTensors/mlx path this test exercises instead). Deliberately not
/// added to [`MODEL`]/[`PROMPT`]'s own constants: those are shared by
/// every `llmman launch <integration>` test in this file, none of which
/// have anything to do with safetensors or mlx.
const MLX_MODEL: &str = "mlx-community/SmolLM2-135M-Instruct-8bit";

/// Exercises `llmman serve`'s `mlx_lm.server` backend
/// (`cmd::serve::backend::use_mlx_for_safetensors`/`spawn_mlx_server`) end to end:
/// a real `llmman run` against [`MLX_MODEL`], pulled fresh from
/// HuggingFace, served locally by a real `mlx_lm.server` process — not a
/// third-party integration launch like every other test in this file
/// (there's no "MLX" CLI to launch; this is purely about `llmman serve`'s
/// own backend selection).
///
/// Skips itself (rather than failing) on anything other than Apple
/// Silicon macOS, or when the `mlx_lm.server` the daemon would run is
/// missing: under `LLMMAN_RUNTIME=path` (CI's setting) the one on `PATH`,
/// otherwise llmman's own install (`crate::mlx_release`), which must be
/// complete already — the download is not what this measures. CI
/// installs `mlx-lm` onto `PATH` before this suite, on the two macOS
/// aarch64 legs, since the shared daemon's PATH is fixed at its spawn.
///
/// Unlike `launch_and_assert`'s small-model sampling-variance tolerance
/// (this file's other tests, talking to real third-party agentic CLIs
/// that can spin into a degenerate loop), this only asserts that
/// `llmman run` itself succeeds — a real non-zero exit here is always a
/// deterministic llmman bug (a bad spawn, a backend that never became
/// ready, a wire-model mismatch — see `cmd::serve::backend_wire_model`'s
/// own doc comment for the specific bug class this exists to catch)
/// worth failing loudly on immediately, not sampling noise worth
/// retrying — [`MLX_MODEL`]'s own reply content is never asserted on for
/// the same reason `warm_model` doesn't either.
///
/// Then confirms via `llmman ps` that [`MLX_MODEL`] is actually reported
/// as running under `mlx (local)` — not silently falling back to `vllm`
/// (which would also happen to answer this request successfully, since
/// vllm's own CPU backend can serve any plain safetensors model too, and
/// so could mask a real `use_mlx_for_safetensors` regression instead of
/// catching it).
#[test]
fn serve_mlx_safetensors_model() {
    eprintln!("[test] serve_mlx_safetensors_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] serve_mlx_safetensors_model: acquired SERIAL");

    if !(cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")) {
        eprintln!("skipping: mlx_lm.server only runs on Apple Silicon macOS");
        return;
    }
    let runtime_path = std::env::var("LLMMAN_RUNTIME").is_ok_and(|r| r == "path");
    if runtime_path && !on_path("mlx_lm.server") {
        eprintln!(
            "skipping: LLMMAN_RUNTIME=path and mlx_lm.server not on PATH — pip install mlx-lm"
        );
        return;
    }
    if !runtime_path && !llmman::mlx_release::installed() {
        eprintln!("skipping: llmman's mlx-lm is not installed — run `llmman serve --pull-only`");
        return;
    }

    let mut cmd = Command::new(llmman_bin());
    cmd.arg("run")
        .arg(MLX_MODEL)
        .arg("--think")
        .arg("false")
        .arg("--num-predict")
        .arg("64")
        .arg(PROMPT);
    let output = spawn_with_timeout(cmd, TIMEOUT, "llmman run (mlx safetensors model)");
    assert!(
        output.status.success(),
        "llmman run {MLX_MODEL} {PROMPT:?} failed (status: {:?})\n\
         --- stdout ---\n{}\n--- stderr ---\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let ps = Command::new(llmman_bin())
        .arg("ps")
        .output()
        .expect("spawn `llmman ps`");
    let ps_stdout = String::from_utf8_lossy(&ps.stdout);
    assert!(
        ps.status.success(),
        "llmman ps failed (status: {:?})\n--- stdout ---\n{ps_stdout}\n--- stderr ---\n{}",
        ps.status,
        String::from_utf8_lossy(&ps.stderr),
    );
    let model_row = ps_stdout
        .lines()
        .find(|line| line.contains("SmolLM2-135M-Instruct-8bit"))
        .unwrap_or_else(|| panic!("{MLX_MODEL} missing from `llmman ps` output:\n{ps_stdout}"));
    assert!(
        model_row.contains("mlx (local)"),
        "{MLX_MODEL} was not served by mlx_lm.server (use_mlx_for_safetensors regression?) \
         — `llmman ps` row: {model_row:?}"
    );
}

/// [`MODEL`]'s safetensors twin (`ai/qwen3.5:0.8b-safetensors`, ~1.7GB),
/// which vllm-plugin/tests/test_e2e.py also pulls into the same store.
#[cfg(unix)]
const VLLM_MODEL: &str = "qwen3.5:0.8b-safetensors";

/// A small dense model for [`serve_sglang_safetensors_model`], not
/// [`VLLM_MODEL`]: Qwen3.5's SGLang model code binds the Intel AMX CPU
/// kernels at import, and the MLX runtime has no Gated DeltaNet.
#[cfg(unix)]
const SGLANG_MODEL: &str = "hf.co/HuggingFaceTB/SmolLM2-135M-Instruct";

/// A cold ~1.7GB pull plus the daemon's 15m load deadline (see
/// `serve_with_engine`).
#[cfg(unix)]
const ENGINE_TIMEOUT: Duration = Duration::from_secs(1200);

/// A loopback port nothing is listening on right now, for a test's own
/// daemon (see [`serve_with_engine`]).
#[cfg(unix)]
fn free_loopback_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind an ephemeral loopback port")
        .local_addr()
        .expect("local_addr of the ephemeral listener")
        .port()
}

/// SGLang compiles its CPU kernel library `-march=x86-64-v4` (plus AMX)
/// and it SIGILLs at import without AVX-512 — which GitHub's mixed
/// AMD/Intel x86_64 fleet does not guarantee. Always true elsewhere
/// (aarch64 builds `-march=native`; macOS uses MLX).
#[cfg(unix)]
fn host_can_run_sglang_cpu_kernels() -> bool {
    if !(cfg!(target_os = "linux") && cfg!(target_arch = "x86_64")) {
        return true;
    }
    std::fs::read_to_string("/proc/cpuinfo")
        .map(|s| s.contains(" avx512f") && s.contains(" avx512bw"))
        .unwrap_or(false)
}

/// SIGTERMs the `daemon`'s process group (the engine shares it), SIGKILL
/// after 30s. Reaps the daemon as it goes: a zombie still counts for
/// `kill(pgid, 0)`.
#[cfg(unix)]
fn terminate_daemon(daemon: &mut std::process::Child) {
    let pgid = -(daemon.id() as i32);
    unsafe {
        libc::kill(pgid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        let _ = daemon.try_wait();
        // ESRCH once the group is empty.
        if unsafe { libc::kill(pgid, 0) } != 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    eprintln!(
        "[test] process group of daemon {} still alive 30s after SIGTERM; sending SIGKILL",
        daemon.id()
    );
    unsafe {
        libc::kill(pgid, libc::SIGKILL);
    }
    let _ = daemon.wait();
}

/// A `llmman serve` of the test's own on `host` with `env` added, in its
/// own process group, returned once it accepts TCP connections — so
/// its log is the test's to report and a slow start can't race
/// `ensure_server` into a second, doomed spawn.
#[cfg(unix)]
fn spawn_test_daemon(host: &str, env: &[(&str, &str)]) -> std::process::Child {
    use std::os::unix::process::CommandExt;
    let mut cmd = Command::new(llmman_bin());
    cmd.arg("serve")
        .env("LLMMAN_HOST", host)
        // As CI's job env: `auto` would pull a llama.cpp image first.
        .env(
            "LLMMAN_RUNTIME",
            std::env::var_os("LLMMAN_RUNTIME").unwrap_or_else(|| "path".into()),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .process_group(0);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn `llmman serve`");
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if std::net::TcpStream::connect(host).is_ok() {
            return child;
        }
        if let Ok(Some(status)) = child.try_wait() {
            panic!("`llmman serve` on {host} exited before listening: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "`llmman serve` on {host} did not start listening within 120s"
        );
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// The store lists a tagless build verbatim, but the front daemon routes
/// the canonical name. Exercise both cold placement and reuse over HTTP.
#[cfg(unix)]
#[test]
fn serve_routes_latest_to_a_tagless_peer() {
    use llmman::storage::OciStore;
    use serde_json::{json, Value};

    let _guard = lock_serial();
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH");
        return;
    }

    // Reuse the suite's GGUF without adding a tag to the shared store.
    let store = llmman::default_store().unwrap();
    let reference = model_reference();
    if OciStore::open(&store).unwrap().find(&reference).is_err() {
        warm_model();
    }
    unload_model_and_wait();
    let model =
        llmman::modelpack::resolve_model(&store, &llmman::default_cache().unwrap(), &reference)
            .unwrap();
    let src = tempfile::tempdir().unwrap();
    let weights = src.path().join("model.gguf");
    if std::fs::hard_link(model.path(), &weights).is_err() {
        std::fs::copy(model.path(), &weights).unwrap();
    }
    // A missed route must fail locally, never pull from a real registry.
    let name = "127.0.0.1:1/test/pooled";
    let latest = format!("{name}:latest");
    let peer = tempfile::tempdir().unwrap();
    let front = tempfile::tempdir().unwrap();
    OciStore::open(peer.path().join("store"))
        .unwrap()
        .build(src.path(), name, &Default::default(), true)
        .unwrap();

    struct Daemon(std::process::Child);
    impl Drop for Daemon {
        fn drop(&mut self) {
            terminate_daemon(&mut self.0);
        }
    }
    // Keep the loopback pair independent of the user's daemon and peer keys.
    let key = llmman::auth::random_hex(16).unwrap();
    let start = |home: &Path, peers: &str| {
        let host = format!("127.0.0.1:{}", free_loopback_port());
        let daemon = spawn_test_daemon(
            &host,
            &[
                ("HOME", home.to_str().unwrap()),
                ("XDG_DATA_HOME", data_home(home).to_str().unwrap()),
                ("LLMMAN_MODELS", home.join("store").to_str().unwrap()),
                ("LLMMAN_RUNTIME", "path"),
                ("LLMMAN_AUTH", "on"),
                ("LLMMAN_API_KEYS", &key),
                ("LLMMAN_API_KEY", &key),
                ("LLMMAN_PEER_API_KEY", &key),
                ("LLMMAN_TLS_CERT", ""),
                ("LLMMAN_TLS_KEY", ""),
                ("LLMMAN_PEERS", peers),
                ("LLMMAN_KEEP_ALIVE", "5m"),
                ("LLMMAN_MAX_REPLICAS", "1"),
                ("LLMMAN_CONTEXT_LENGTH", "2048"),
                ("LLMMAN_METRICS", "1"),
                ("LLMMAN_SHELL", "off"),
            ],
        );
        (Daemon(daemon), format!("http://{host}"))
    };
    let (_peer, backend) = start(peer.path(), "");
    let (_front, entry) = start(front.path(), &backend);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(TIMEOUT)
        .build()
        .unwrap();
    let node = |base: &str| -> Value {
        client
            .get(format!("{base}/llmman/node"))
            .bearer_auth(&key)
            .send()
            .unwrap()
            .json()
            .unwrap()
    };
    let cold = node(&backend);
    assert!(cold["stored"].get(name).is_some(), "{cold}");
    assert!(cold["stored"].get(&latest).is_none(), "{cold}");
    for request in [latest.as_str(), name] {
        let response = client
            .post(format!("{entry}/v1/chat/completions"))
            .bearer_auth(&key)
            .json(&json!({
                "model": request,
                "messages": [{"role":"user", "content":"Hello"}],
                "max_tokens": 1
            }))
            .send()
            .unwrap();
        let status = response.status();
        let reply: Value = response.json().unwrap();
        assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
        assert!(reply["choices"][0].is_object(), "{reply}");
        let peer_node = node(&backend);
        assert!(peer_node["loaded"].get(name).is_some(), "{peer_node}");
        let front_node = node(&entry);
        assert_eq!(front_node["loaded"], json!({}), "{front_node}");
        assert_eq!(front_node["stored"], json!({}), "{front_node}");
    }

    // A second cold placement could also give us two good completions.
    let metrics = client
        .get(format!("{entry}/metrics"))
        .bearer_auth(&key)
        .send()
        .unwrap()
        .text()
        .unwrap();
    for reason in ["placed", "loaded"] {
        let expected =
            format!(r#"llmman_requests_forwarded_total{{model="{latest}",reason="{reason}"}} 1"#);
        assert!(
            metrics.lines().any(|line| line == expected),
            "missing {expected}"
        );
    }
}

/// `llmman run <model>` against a daemon of its own (fresh port,
/// `<engine_var>=<engine>` plus `env`), asserting `llmman ps` reports
/// `<engine> (local)`: the daemon's default engine could also answer
/// the prompt and mask a selection regression. `--host 0.0.0.0` is
/// appended to `args_var`, and the engine must still listen only on
/// loopback ([`assert_engine_listens_only_on_loopback`]). The daemon is
/// torn down afterwards. The shared daemon's [`MODEL`] is
/// unloaded first, and its memory waited for ([`unload_model_and_wait`]):
/// its 256k context is several GiB a CPU engine start on a 16GB runner
/// cannot spare. `--think false --num-predict 32`: see
/// `warm_model`.
#[cfg(unix)]
fn serve_with_engine(
    engine_var: &str,
    engine: &str,
    args_var: &str,
    model: &str,
    env: &[(&str, &str)],
) {
    unload_model_and_wait();

    log_available_memory(&format!("before {engine}"));
    let host = format!("127.0.0.1:{}", free_loopback_port());
    let args = format!(
        "{} --host 0.0.0.0",
        std::env::var(args_var).unwrap_or_default()
    );
    // 15m: what vllm-plugin's e2e allows a CPU `vllm serve` to become
    // healthy in; llmman's 10m default gave up first on slow runners.
    let mut daemon_env = vec![(engine_var, engine), ("LLMMAN_LOAD_TIMEOUT", "15m")];
    daemon_env.extend_from_slice(env);
    daemon_env.push((args_var, &args));
    let mut daemon = spawn_test_daemon(&host, &daemon_env);
    eprintln!("[test] {engine}: daemon pid {} on {host}", daemon.id());

    let result = std::panic::catch_unwind(|| {
        let description = format!("llmman run ({engine})");
        let output = retry_registry_flake(&description, registry_retry_delay, || {
            let mut cmd = Command::new(llmman_bin());
            cmd.env("LLMMAN_HOST", &host)
                .arg("run")
                .arg(model)
                .arg("--think")
                .arg("false")
                .arg("--num-predict")
                .arg("32")
                .arg(PROMPT);
            Ok::<_, std::convert::Infallible>(spawn_with_timeout(cmd, ENGINE_TIMEOUT, &description))
        })
        .unwrap_or_else(|never| match never {});
        assert!(
            output.status.success(),
            "llmman run {model} {PROMPT:?} via {engine} failed (status: {:?})\n\
             --- stdout ---\n{}\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        eprintln!(
            "[test] {engine}: reply: {}",
            String::from_utf8_lossy(&output.stdout).trim()
        );

        let ps = Command::new(llmman_bin())
            .env("LLMMAN_HOST", &host)
            .arg("ps")
            .output()
            .expect("spawn `llmman ps`");
        let ps_stdout = String::from_utf8_lossy(&ps.stdout);
        assert!(
            ps.status.success(),
            "llmman ps failed (status: {:?})\n--- stdout ---\n{ps_stdout}\n--- stderr ---\n{}",
            ps.status,
            String::from_utf8_lossy(&ps.stderr),
        );
        // `ps` prints the canonical reference; match on the repo name,
        // which every spelling of `model` contains.
        let needle = model
            .trim_start_matches("hf.co/")
            .split(':')
            .next()
            .unwrap_or(model);
        let model_row = ps_stdout
            .lines()
            .find(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("{model} missing from `llmman ps` output:\n{ps_stdout}"));
        let expected = format!("{engine} (local)");
        assert!(
            model_row.contains(&expected),
            "{model} was not served by {engine} ({engine_var} regression?) \
             — `llmman ps` row: {model_row:?}"
        );
        assert_engine_listens_only_on_loopback(&host);
    });

    terminate_daemon(&mut daemon);
    log_available_memory(&format!("after {engine}"));
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}

/// `MemAvailable` in kB: `None` where there is no `/proc/meminfo` (macOS).
#[cfg(unix)]
fn mem_available_kb() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse()
        .ok()
}

/// Logs `MemAvailable` and the three largest processes (Linux): a runner out
/// of memory dies without a failure to say so.
#[cfg(unix)]
fn log_available_memory(when: &str) {
    if let Some(kb) = mem_available_kb() {
        eprintln!("[test] {when}: MemAvailable: {kb} kB");
        // Only reached with /proc/meminfo: macOS `ps` has no `--sort`.
        let ps = Command::new("ps")
            .args(["-eo", "rss=,comm=", "--sort=-rss"])
            .output();
        if let Ok(ps) = ps {
            let ps = String::from_utf8_lossy(&ps.stdout);
            let top: Vec<&str> = ps.lines().take(3).map(str::trim).collect();
            eprintln!("[test] {when}: largest by RSS (kB): {}", top.join("; "));
        }
    }
}

/// Unloads [`MODEL`] from the shared daemon and waits, at most 60s, until
/// `/api/ps` no longer lists it and `MemAvailable` has stopped rising. The
/// unload only signals llama-server; its memory is back once the kernel has
/// torn the process down.
#[cfg(unix)]
fn unload_model_and_wait() {
    if !llmman::daemon::server_alive() {
        return;
    }
    let reference = model_reference();
    if let Err(error) = llmman::daemon::unload(&reference) {
        eprintln!("[test] unloading {MODEL} failed: {error:#}");
    }
    let start = Instant::now();
    let mut last = mem_available_kb();
    let settled = loop {
        std::thread::sleep(Duration::from_millis(500));
        let now = mem_available_kb();
        // Over 64 MiB gained since the last poll: still being freed.
        let rising = matches!((last, now), (Some(last), Some(now)) if now >= last + 65536);
        last = now;
        let gone = llmman::daemon::running_context_length(&reference).is_none();
        if gone && !rising {
            break true;
        }
        if start.elapsed() >= Duration::from_secs(60) {
            break false;
        }
    };
    let outcome = if settled {
        "unloaded"
    } else {
        "still loaded or being freed"
    };
    eprintln!("[test] {MODEL} {outcome} after {:?}", start.elapsed());
}

/// `llmman serve`'s `vllm` backend end to end, wherever CI installs vLLM
/// (Linux: CPU wheel; macOS: vllm-metal). `LLMMAN_SAFETENSORS_ENGINE=vllm`
/// is what makes the macOS leg deterministic, where mlx_lm.server is also
/// installed. Platform flags (`--dtype bfloat16 --enforce-eager`,
/// `--max-num-seqs 1`, `VLLM_*`) come from the CI step's environment as
/// `LLMMAN_VLLM_ARGS`/`VLLM_*`; `LLMMAN_CONTEXT_LENGTH=1024` bounds the
/// KV cache.
#[cfg(unix)]
#[test]
fn serve_vllm_safetensors_model() {
    eprintln!("[test] serve_vllm_safetensors_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] serve_vllm_safetensors_model: acquired SERIAL");

    if !on_path("vllm") {
        eprintln!("skipping: vllm not on PATH — see ci.yml's \"Install vLLM (e2e)\" step");
        return;
    }
    serve_with_engine(
        "LLMMAN_SAFETENSORS_ENGINE",
        "vllm",
        "LLMMAN_VLLM_ARGS",
        VLLM_MODEL,
        &[("LLMMAN_CONTEXT_LENGTH", "1024")],
    );
}

#[cfg(unix)]
fn assert_engine_listens_only_on_loopback(host: &str) {
    let ps: serde_json::Value = llmman::daemon::client()
        .expect("HTTP client")
        .get(format!("http://{host}/api/ps"))
        .send()
        .and_then(|resp| resp.error_for_status())
        .and_then(|resp| resp.json())
        .expect("GET /api/ps");
    let models = ps["models"].as_array().expect("/api/ps models");
    assert_eq!(models.len(), 1, "expected one loaded model: {ps}");
    let port = u16::try_from(models[0]["port"].as_u64().expect("engine port")).unwrap();
    let connect = |ip: std::net::IpAddr| {
        std::net::TcpStream::connect_timeout(&(ip, port).into(), Duration::from_secs(5))
    };
    connect(std::net::Ipv4Addr::LOCALHOST.into())
        .unwrap_or_else(|e| panic!("engine is not listening on 127.0.0.1:{port}: {e}"));
    let Some(ip) = non_loopback_ipv4() else {
        eprintln!("[test] no non-loopback IPv4 address; skipping the reachability check");
        return;
    };
    // Only an HTTP reply proves the engine answers here: a self-connect
    // echoes, and CI has seen an accept that stays silent. The path has no
    // handler (sglang's /health runs a generation and outlasts the timeout).
    let Ok(mut stream) = connect(ip) else { return };
    let mut head = [0u8; 5];
    let answered = stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .and_then(|()| stream.write_all(b"GET /llmman-loopback-probe HTTP/1.0\r\n\r\n"))
        .and_then(|()| stream.read_exact(&mut head))
        .is_ok()
        && &head == b"HTTP/";
    assert!(
        !answered,
        "engine answers on {ip}:{port}: an LLMMAN_*_ARGS --host overrode llmman's loopback"
    );
}

/// An up, non-loopback IPv4 address of this machine, if it has one.
#[cfg(unix)]
fn non_loopback_ipv4() -> Option<std::net::IpAddr> {
    let mut list = std::ptr::null_mut();
    // SAFETY: the list is only read until freed below.
    assert_eq!(
        unsafe { libc::getifaddrs(&mut list) },
        0,
        "getifaddrs failed"
    );
    let mut found = None;
    let mut cur = list;
    while let Some(ifa) = unsafe { cur.as_ref() } {
        cur = ifa.ifa_next;
        let up = ifa.ifa_flags & libc::IFF_UP as libc::c_uint != 0;
        if !up
            || ifa.ifa_addr.is_null()
            || i32::from(unsafe { (*ifa.ifa_addr).sa_family }) != libc::AF_INET
        {
            continue;
        }
        let sin = unsafe { &*ifa.ifa_addr.cast::<libc::sockaddr_in>() };
        let ip = std::net::Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
        if !ip.is_loopback() && !ip.is_unspecified() {
            found = Some(ip.into());
            break;
        }
    }
    unsafe { libc::freeifaddrs(list) };
    found
}

/// `llmman serve`'s `sglang` backend end to end, wherever CI installs
/// SGLang (Linux: its CPU engine; macOS: its MLX runtime). Platform
/// variables (`SGLANG_USE_CPU_ENGINE`/`SGLANG_USE_MLX`,
/// `LLMMAN_SGLANG_ARGS=--disable-cuda-graph`) come from the CI step.
/// Skips on x86_64 without AVX-512 ([`host_can_run_sglang_cpu_kernels`]).
#[cfg(unix)]
#[test]
fn serve_sglang_safetensors_model() {
    eprintln!("[test] serve_sglang_safetensors_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] serve_sglang_safetensors_model: acquired SERIAL");

    if !on_path("sglang") {
        eprintln!("skipping: sglang not on PATH — see ci.yml's \"Install SGLang (e2e)\" step");
        return;
    }
    if !host_can_run_sglang_cpu_kernels() {
        eprintln!(
            "skipping: this x86_64 CPU has no AVX-512, which SGLang's CPU kernel library \
             is compiled for (it SIGILLs at import)"
        );
        return;
    }
    serve_with_engine(
        "LLMMAN_SAFETENSORS_ENGINE",
        "sglang",
        "LLMMAN_SGLANG_ARGS",
        SGLANG_MODEL,
        &[("LLMMAN_CONTEXT_LENGTH", "1024")],
    );
}

/// `llmman serve`'s `ds4` backend end to end, on the ds4 model
/// `LLMMAN_E2E_DS4_MODEL` names; it skips, rather than pulls, a model
/// that is not already in the store. CI skips it: ds4-server needs Metal
/// or CUDA and a ds4 GGUF too large for a runner.
#[cfg(unix)]
#[test]
fn serve_ds4_gguf_model() {
    eprintln!("[test] serve_ds4_gguf_model: acquiring SERIAL");
    let _guard = lock_serial();
    eprintln!("[test] serve_ds4_gguf_model: acquired SERIAL");

    if !on_path("ds4-server") {
        eprintln!("skipping: ds4-server not on PATH");
        return;
    }
    let Some(model) = std::env::var("LLMMAN_E2E_DS4_MODEL")
        .ok()
        .filter(|m| !m.trim().is_empty())
    else {
        eprintln!("skipping: LLMMAN_E2E_DS4_MODEL is not set to a ds4 model ref");
        return;
    };
    // `llmman run` pulls a missing model; `show` only reads the local store,
    // so a model that is not there skips instead of starting a huge download.
    let in_store = Command::new(llmman_bin())
        .args(["show", "--parameters", &model])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !in_store {
        eprintln!("skipping: {model} is not in the local store; pull it first");
        return;
    }
    serve_with_engine("LLMMAN_GGUF_ENGINE", "ds4", "LLMMAN_DS4_ARGS", &model, &[]);
}

/// llmman never links against llama.cpp: `mediagen::ffi` dlopens the
/// ggml/llama libraries next to `llama-server` and mirrors two of its
/// structs. Checked here against the release CI pins (on `PATH`), not
/// only when a diffusion model loads: a dropped symbol fails `Api::load`,
/// a moved struct `check_layout`.
#[test]
fn mediagen_ffi_binds_the_llama_cpp_on_path() {
    let Some(dir) = llama_libs_on_path() else {
        return;
    };
    eprintln!("binding the ggml/llama libraries in {}", dir.display());
    let api = llmman::mediagen::ffi::Api::load(&dir).unwrap();
    api.check_layout().unwrap();
}

/// The abort flag [`Backend::set_abort_flag`] registers reaches the CPU
/// backend through the registry: a set flag turns a one-node compute into
/// "graph compute cancelled", a cleared one lets the same graph finish.
#[test]
fn mediagen_backend_abort_flag_cancels_compute() {
    use llmman::mediagen::backend::{Backend, Graph};
    use llmman::mediagen::ffi::Api;
    use std::sync::atomic::{AtomicBool, Ordering};

    let Some(dir) = llama_libs_on_path() else {
        return;
    };
    // ggml registers backend modules without a lock; see the canary tests.
    let _guard = lock_serial();
    let api: &'static Api = Box::leak(Box::new(Api::load(&dir).unwrap()));
    let mut be = Backend::new(api, false, 1, 64).unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    be.set_abort_flag(flag.clone());

    let g = Graph::new(api, 64).unwrap();
    let a = g.input_f32(&[4], &[1.0, 2.0, 3.0, 4.0], "a");
    let b = g.input_f32(&[4], &[10.0, 20.0, 30.0, 40.0], "b");
    let sum = g.add(a, b);
    g.mark_output(sum);

    let err = g.compute(&be).unwrap_err().to_string();
    assert_eq!(err, "graph compute cancelled");

    flag.store(false, Ordering::Relaxed);
    g.compute(&be).unwrap();
    assert_eq!(g.output_f32(sum), vec![11.0, 22.0, 33.0, 44.0]);
    assert_eq!(be.read_f32(sum), vec![11.0, 22.0, 33.0, 44.0]);
}

/// A graph built once recomputes on new data: [`Graph::update_input`]
/// overwrites a registered input in place and
/// [`Graph::output_f32`] reads the new result.
#[test]
fn mediagen_graph_recomputes_on_updated_inputs() {
    use llmman::mediagen::backend::{Backend, Graph};
    use llmman::mediagen::ffi::Api;

    let Some(dir) = llama_libs_on_path() else {
        return;
    };
    // ggml registers backend modules without a lock; see the canary tests.
    let _guard = lock_serial();
    let api: &'static Api = Box::leak(Box::new(Api::load(&dir).unwrap()));
    let be = Backend::new(api, false, 1, 64).unwrap();
    assert!(!be.cancelled());

    let g = Graph::new(api, 64).unwrap();
    let a = g.input_f32(&[4], &[1.0, 2.0, 3.0, 4.0], "a");
    let b = g.input_f32(&[4], &[10.0, 20.0, 30.0, 40.0], "b");
    // Inputs are numbered in the order added: `a` is 0, `b` is 1, and
    // `Graph::input` hands the same tensors back.
    assert_eq!(g.input(0), a);
    assert_eq!(g.input(1), b);
    let sum = g.add(a, b);
    g.mark_output(sum);
    g.compute(&be).unwrap();
    assert_eq!(g.output_f32(sum), vec![11.0, 22.0, 33.0, 44.0]);

    g.update_input_f32(1, &[100.0, 200.0, 300.0, 400.0]);
    g.compute(&be).unwrap();
    let out = g.output_f32(sum);
    assert_eq!(out, vec![101.0, 202.0, 303.0, 404.0]);

    let bytes: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    g.update_input(0, &bytes);
    g.compute(&be).unwrap();
    let out = g.output_f32(sum);
    assert_eq!(out, vec![105.0, 206.0, 307.0, 408.0]);

    // An I32 input drives `get_rows`, as the decoder's token and position
    // ids do each step.
    let g = Graph::new(api, 64).unwrap();
    let table = g.input_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0], "table");
    let ids = g.input_i32(&[2], &[0, 3], "ids");
    let rows = g.get_rows(table, ids);
    g.mark_output(rows);
    g.compute(&be).unwrap();
    assert_eq!(g.output_f32(rows), vec![1.0, 4.0]);
    g.update_input_i32(1, &[1, 2]);
    g.compute(&be).unwrap();
    assert_eq!(g.output_f32(rows), vec![2.0, 3.0]);
}

/// A GGUF metadata value on one line: strings bare, arrays joined,
/// numbers with their type.
fn gguf_value_text(v: &llmman::gguf::Value) -> String {
    use llmman::gguf::Value;
    match v {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(gguf_value_text).collect();
            format!("[{}]", parts.join(", "))
        }
        other => format!("{other:?}"),
    }
}

/// Shared setup of the two ignored Canary tests: the serial lock and the
/// three GGUFs of `LLMMAN_CANARY_GGUF_DIR`, the acceptance list of issue
/// #714, as `(label, path)`.
struct CanaryFixture {
    // ggml registers backend modules without a lock; two `Api::load`
    // calls on parallel test threads race on that registry.
    _guard: std::sync::MutexGuard<'static, ()>,
    files: [(&'static str, PathBuf); 3],
}

/// The directory `key` names, or None when it is unset or empty.
fn env_dir(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .filter(|d| !d.as_os_str().is_empty())
}

/// Takes the serial lock and resolves the three required files. Skips
/// (None) when `LLMMAN_CANARY_GGUF_DIR` is unset or empty; a missing
/// file fails.
fn canary_fixture() -> Option<CanaryFixture> {
    let guard = lock_serial();
    let Some(dir) = env_dir("LLMMAN_CANARY_GGUF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_GGUF_DIR is not set");
        return None;
    };
    let files = [
        ("Q8_0", "canary-1b-v2-Q8_0.gguf"),
        ("F16", "canary-1b-v2-F16.gguf"),
        ("Q6_K", "canary-1b-v2-Q6_K.gguf"),
    ]
    .map(|(label, file)| {
        let path = dir.join(file);
        assert!(path.is_file(), "{file}: missing in {}", dir.display());
        (label, path)
    });
    Some(CanaryFixture {
        _guard: guard,
        files,
    })
}

/// The ggml/llama library directory of the `llama-server` on `PATH`, or
/// None (skip) when there is none.
fn llama_libs_on_path() -> Option<PathBuf> {
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH");
        return None;
    }
    let (_, dir) = llmman::cmd::serve::llama_libs(
        llmman::cmd::serve::Runtime::Path,
        &llmman::llama_release::LlamaPin::Latest,
    )
    .unwrap();
    Some(dir)
}

/// Canary 1B v2 (handy-computer/canary-1b-v2-gguf): each GGUF in
/// `LLMMAN_CANARY_GGUF_DIR` meets the transcribe.cpp tensor contract
/// (`src/arch/canary/weights.cpp` at db678a0, kept in `speech::model`)
/// through the loader's own index, and a quantized tensor survives a
/// byte round-trip through the same `ggml_backend_tensor_set` the loader
/// uses. All three files are required: Q8_0, F16 and Q6_K, the
/// acceptance list of issue #714. Run by hand:
/// `LLMMAN_CANARY_GGUF_DIR=<dir> cargo test --release --test launch_e2e
/// canary -- --ignored --nocapture`.
#[test]
#[ignore]
fn canary_gguf_loads_through_mediagen_weights() {
    use llmman::mediagen::ffi;
    use llmman::speech::model::{check_index, contract_names, CanaryHParams};
    use std::collections::BTreeMap;
    use std::io::Seek;

    let Some(fixture) = canary_fixture() else {
        return;
    };

    // Every GGUF stays open for the byte round-trip below. Candidates per
    // ggml type: (index into `opened`, tensor).
    let mut opened: Vec<(PathBuf, std::fs::File)> = Vec::new();
    let mut q8_0: Option<(usize, llmman::mediagen::weights::TensorDesc)> = None;
    let mut q6_k: Option<(usize, llmman::mediagen::weights::TensorDesc)> = None;
    for (_, path) in fixture.files {
        let file = path.file_name().unwrap().to_string_lossy();
        eprintln!("== {}", path.display());

        // Read as `speech::model::load` does: every array in full.
        let info = llmman::gguf::read_info_full(&path).unwrap();
        assert_eq!(info.architecture(), Some("canary"), "{file}");
        let mut keys: Vec<&String> = info
            .metadata
            .keys()
            .filter(|k| {
                k.starts_with("stt.canary.")
                    || k.starts_with("stt.frontend.")
                    || *k == "general.languages"
                    || *k == "stt.translation.pairs"
            })
            .collect();
        keys.sort();
        for k in keys {
            eprintln!("  {k} = {}", gguf_value_text(&info.metadata[k]));
        }
        let hp = CanaryHParams::from_info(&info)
            .unwrap_or_else(|e| panic!("{file}: hyperparameters: {e:#}"));

        let mut file_h = std::fs::File::open(&path).unwrap();
        let idx = llmman::mediagen::weights::read_index_from(&mut file_h, &path).unwrap();
        let mut histogram: BTreeMap<u32, usize> = BTreeMap::new();
        for t in &idx.tensors {
            *histogram.entry(t.ty).or_default() += 1;
        }
        eprintln!(
            "  tensors: {}, types {{ggml type id: count}}: {histogram:?}",
            idx.tensors.len()
        );

        // `check_index` lists every unmapped, missing and misshapen name.
        check_index(&idx, &hp).unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let expected = contract_names(hp.enc_n_layers, hp.dec_n_layers, hp.encoder_decoder_proj);
        eprintln!(
            "  contract: {} names, all mapped (encoder_decoder_proj = {})",
            expected.len(),
            hp.encoder_decoder_proj
        );
        eprintln!("  shapes: every tensor matches the hyperparameters");

        for t in &idx.tensors {
            let slot = match t.ty {
                ffi::ty::Q8_0 => &mut q8_0,
                ffi::ty::Q6_K => &mut q6_k,
                _ => continue,
            };
            if slot.is_none() {
                *slot = Some((opened.len(), t.clone()));
            }
        }
        opened.push((path, file_h));
    }

    // All three files are required, so both quantized types must turn up.
    let picks: Vec<_> = [("Q8_0", q8_0), ("Q6_K", q6_k)]
        .into_iter()
        .map(|(label, pick)| {
            let pick = pick.unwrap_or_else(|| panic!("round-trip: no {label} tensor in any file"));
            (label, pick)
        })
        .collect();

    // The metadata and contract checks above need no libraries; only the
    // round-trip does, so an opted-in run never passes without them.
    let Some(lib_dir) = llama_libs_on_path() else {
        return;
    };
    eprintln!(
        "== round-trip through the ggml CPU backend in {}",
        lib_dir.display()
    );
    let api = ffi::Api::load(&lib_dir).unwrap();
    // SAFETY: plain ggml calls on handles this block creates and frees.
    // The backend, context, tensor and buffer pointers are null-checked
    // before use; `buft` is the backend's default buffer type and is not.
    unsafe {
        let backend =
            (api.ggml_backend_init_by_type)(ffi::GGML_BACKEND_DEVICE_TYPE_CPU, std::ptr::null());
        assert!(!backend.is_null(), "no ggml CPU backend");
        let buft = (api.ggml_backend_get_default_buffer_type)(backend);
        for (label, (i, desc)) in picks {
            let (path, file) = &mut opened[i];
            let ctx = (api.ggml_init)(ffi::GgmlInitParams {
                mem_size: (api.ggml_tensor_overhead)(),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            });
            assert!(!ctx.is_null(), "ggml_init");
            let t = (api.ggml_new_tensor)(
                ctx,
                desc.ty,
                desc.ne.len() as std::ffi::c_int,
                desc.ne.as_ptr(),
            );
            assert!(!t.is_null(), "ggml_new_tensor {}", desc.name);
            let buf = (api.ggml_backend_alloc_ctx_tensors_from_buft)(ctx, buft);
            assert!(!buf.is_null(), "alloc {}", desc.name);
            // `read_gguf` leaves `nbytes` at 0; the loader sizes the read
            // with `ggml_row_size` (weights.rs `load_files`), as here.
            let elems: i64 = desc.ne.iter().product();
            let nbytes = (api.ggml_row_size)(desc.ty, elems);
            assert_eq!((api.ggml_nbytes)(t), nbytes, "{}: ggml_nbytes", desc.name);
            let file_len = file.metadata().unwrap().len();
            assert!(
                desc.offset + nbytes as u64 <= file_len,
                "{}: offset {} + {nbytes} past the end of {}",
                desc.name,
                desc.offset,
                path.display()
            );
            file.seek(std::io::SeekFrom::Start(desc.offset)).unwrap();
            let mut src = vec![0u8; nbytes];
            file.read_exact(&mut src).unwrap();
            (api.ggml_backend_tensor_set)(t, src.as_ptr() as *const _, 0, nbytes);
            let mut back = vec![0u8; nbytes];
            (api.ggml_backend_tensor_get)(t, back.as_mut_ptr() as *mut _, 0, nbytes);
            assert!(
                src == back,
                "{}: bytes differ after the round-trip",
                desc.name
            );
            eprintln!(
                "  {label} {} ne={:?} ty={} offset={} {nbytes} bytes: identical",
                desc.name, desc.ne, desc.ty, desc.offset
            );
            (api.ggml_backend_buffer_free)(buf);
            (api.ggml_free)(ctx);
        }
        (api.ggml_backend_free)(backend);
    }
}

/// Canary 1B v2 (handy-computer/canary-1b-v2-gguf) through
/// `speech::model::load` on the ggml CPU backend of the llama.cpp on
/// `PATH`: each GGUF in `LLMMAN_CANARY_GGUF_DIR` comes back as a
/// `CanaryModel` with its hyperparameters, vocabulary and every contract
/// tensor in one weight buffer. All three files are required: Q8_0, F16
/// and Q6_K, the acceptance list of issue #714. Run by hand:
/// `LLMMAN_CANARY_GGUF_DIR=<dir> cargo test --release --test launch_e2e
/// canary -- --ignored --nocapture`.
#[test]
#[ignore]
fn canary_model_loads_on_cpu_backend() {
    use llmman::mediagen::backend::Backend;
    use llmman::mediagen::ffi::{ty, Api, Tensor};
    use std::collections::BTreeMap;
    use std::io::Seek;

    let Some(fixture) = canary_fixture() else {
        return;
    };
    let Some(lib_dir) = llama_libs_on_path() else {
        return;
    };
    eprintln!("== CPU backend from {}", lib_dir.display());
    // the weight contexts hold `&'static Api`, as in `mediagen_backend`
    let api: &'static Api = Box::leak(Box::new(Api::load(&lib_dir).unwrap()));
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
    let be = Backend::new(api, false, n_threads, 1024).unwrap();

    let mut weight_bytes: BTreeMap<&str, usize> = BTreeMap::new();
    for (label, path) in &fixture.files {
        let file = path.file_name().unwrap().to_string_lossy();
        eprintln!("== {}", path.display());
        let model = llmman::speech::model::load(path, &be).unwrap();
        eprintln!("  tensors: {}", model.tensor_count());
        eprintln!("  hparams: {:?}", model.hp());
        eprintln!(
            "  weights: {} bytes ({:.1} MiB)",
            model.weight_bytes(),
            model.weight_bytes() as f64 / 1024.0 / 1024.0
        );
        assert_eq!(model.tensor_count(), 1476, "{file}");
        let tensors = model.tensors().unwrap();
        assert_eq!(tensors.enc_blocks.len(), 32, "{file}");
        assert_eq!(tensors.dec_layers.len(), 8, "{file}");
        let hp = model.hp();
        assert_eq!(
            (
                hp.enc_n_layers,
                hp.enc_d_model,
                hp.enc_n_heads,
                hp.enc_d_ff,
                hp.enc_conv_kernel,
                hp.enc_subsampling_factor,
                hp.enc_subsampling_channels,
                hp.enc_pos_emb_max_len,
            ),
            (32, 1024, 8, 4096, 9, 8, 256, 5000),
            "{file}: encoder"
        );
        assert_eq!(
            (hp.dec_n_layers, hp.dec_max_position, hp.dec_vocab_size),
            (8, 1024, 16384),
            "{file}: decoder"
        );
        assert_eq!(model.vocab.pieces.len(), 16384, "{file}: vocab");
        assert_eq!(
            (hp.eos, hp.bos, hp.pad, hp.startofcontext),
            (3, 4, 2, 7),
            "{file}: special tokens"
        );
        // The bytes `load` uploaded against the file: one conv kernel,
        // one quantized (or F16) linear, one F32 vector and the stored
        // position table. `read_index_from` offsets are absolute in the file.
        let mut file_h = std::fs::File::open(path).unwrap();
        let idx = llmman::mediagen::weights::read_index_from(&mut file_h, path).unwrap();
        let samples: [(&str, Tensor); 4] = [
            ("enc.pre_encode.conv.0.weight", tensors.pre_encode.conv0),
            (
                "enc.blocks.0.ff1.linear1.weight",
                tensors.enc_blocks[0].ff1_linear1,
            ),
            (
                "enc.blocks.0.norm_ff1.weight",
                tensors.enc_blocks[0].norm_ff1,
            ),
            ("dec.embed.pos_enc", tensors.dec_embed.pos_enc),
        ];
        for (name, t) in samples {
            let desc = idx
                .tensors
                .iter()
                .find(|d| d.name == name)
                .unwrap_or_else(|| panic!("{file}: {name}: not in the index"));
            // BF16 is the one type `Weights` converts; these files carry none.
            assert_ne!(desc.ty, ty::BF16, "{file}: {name}: BF16 in the file");
            let loaded_ty = t.dtype();
            assert_eq!(loaded_ty, desc.ty, "{file}: {name}: type");
            // SAFETY: the handle came from `Weights`, whose context and
            // backing buffer `model` keeps alive; `back` has `ggml_nbytes`
            // writable bytes.
            let back = unsafe {
                let nbytes = (api.ggml_nbytes)(t.as_ptr());
                let mut back = vec![0u8; nbytes];
                (api.ggml_backend_tensor_get)(t.as_ptr(), back.as_mut_ptr() as *mut _, 0, nbytes);
                back
            };
            let elems: i64 = desc.ne.iter().product();
            // SAFETY: a pure size computation on a ggml type id.
            let nbytes = unsafe { (api.ggml_row_size)(desc.ty, elems) };
            file_h.seek(std::io::SeekFrom::Start(desc.offset)).unwrap();
            let mut src = vec![0u8; nbytes];
            file_h.read_exact(&mut src).unwrap();
            assert_eq!(src.len(), back.len(), "{file}: {name}: size");
            let first_mismatch = src.iter().zip(&back).position(|(a, b)| a != b);
            assert!(
                src == back,
                "{file}: {name}: first mismatch at byte {}",
                first_mismatch.unwrap()
            );
            eprintln!("  {name} ty={loaded_ty} {} bytes: identical", back.len());
        }
        weight_bytes.insert(*label, model.weight_bytes());
        // the buffer goes before the backend it lives on
        drop(model);
    }
    assert!(
        weight_bytes["Q8_0"] < weight_bytes["F16"],
        "weight buffers: {weight_bytes:?}"
    );
    drop(be);
}

/// Per-stage comparison against a NeMo reference dump: `max`, `rms` and
/// `p99` of `|ours - ref|` over the compared rows in f64.
struct StageDiff {
    max: f64,
    rms: f64,
    p99: f64,
    /// `rms(diff)` over the rms of the compared reference rows: the
    /// magnitude-aware check that does not depend on the weight type.
    rel_rms: f64,
}

/// Compares `ours`, frame-major `[rows, cols]`, with the rows from
/// `ref_row0` on of `<ref_dir>/<name>.f32` (raw LE f32, row-major, shape
/// and statistics in `<name>.json`; a one-dimensional `[n]` sidecar is
/// the single row `[1, n]`) and prints the numbers next to the
/// sidecar's rms and p99_abs.
fn compare_stage(
    name: &str,
    ours: &[f32],
    rows: usize,
    ref_row0: usize,
    ref_dir: &Path,
) -> StageDiff {
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ref_dir.join(format!("{name}.json"))).unwrap())
            .unwrap();
    let shape: Vec<usize> = side["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let (ref_rows, cols) = match shape[..] {
        [n] => (1, n),
        [rows, cols] => (rows, cols),
        _ => panic!("{name}: sidecar shape {shape:?} is not 1-D or 2-D"),
    };
    let bytes = std::fs::read(ref_dir.join(format!("{name}.f32"))).unwrap();
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "{name}: dump size is not a multiple of 4");
    let reference: Vec<f32> = words.iter().map(|c| f32::from_le_bytes(*c)).collect();
    assert_eq!(
        reference.len(),
        ref_rows * cols,
        "{name}: dump size vs sidecar shape"
    );
    assert!(
        ref_row0 + rows <= ref_rows,
        "{name}: {rows} rows from {ref_row0} exceed {ref_rows}"
    );
    assert_eq!(
        ours.len(),
        rows * cols,
        "{name}: ours is not [{rows}, {cols}]"
    );

    let theirs = &reference[ref_row0 * cols..(ref_row0 + rows) * cols];
    let mut diffs: Vec<f64> = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .collect();
    let n = diffs.len() as f64;
    let max = diffs.iter().cloned().fold(0.0, f64::max);
    let rms = (diffs.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99 = diffs[((diffs.len() - 1) as f64 * 0.99).floor() as usize];
    let ours_rms = (ours.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n).sqrt();
    let theirs_rms = (theirs.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n).sqrt();
    let rel_rms = rms / theirs_rms;
    eprintln!(
        "  {name}: rows {rows} x {cols} (dump rows {ref_row0}..{}): max|diff| {max:.6e} rms(diff) {rms:.6e} \
         p99|diff| {p99:.6e} rel rms {rel_rms:.3e}; ours rms {ours_rms:.6}, dump rms {} p99_abs {}",
        ref_row0 + rows,
        side["rms"],
        side["p99_abs"]
    );
    StageDiff {
        max,
        rms,
        p99,
        rel_rms,
    }
}

/// One dump point of the encoder: the probe that produces it (`None`
/// is [`Run::out`]), the rows compared and where they start in the dump,
/// and the max|diff| bound for the F16 and the Q8_0 file. The bounds are
/// 1.5x the values measured on 2026-10-30 against the NeMo 2.7.3 dump
/// (the tolerance table's rule), recorded next to the table.
struct EncoderStage {
    name: &'static str,
    probe: Option<llmman::speech::encoder::Probe>,
    rows: usize,
    ref_row0: usize,
    f16_max: f64,
    q8_max: f64,
}

/// `rms(diff) / rms(reference)` bounds for every stage: F16 weights
/// round activations to F16 inside the CPU `mul_mat` (measured 4e-4 to
/// 1.2e-3), Q8_0 weights add quantization noise (measured up to 3.8e-2).
/// A graph defect moves these by orders of magnitude.
const F16_REL_RMS: f64 = 2e-3;
const Q8_REL_RMS: f64 = 6e-2;

/// Loads `file`, runs the encoder on `mel` and compares every stage,
/// returning its [`StageDiff`]s in `stages` order; the model is dropped
/// on return.
fn encoder_stage_diffs(
    file: &Path,
    be: &llmman::mediagen::backend::Backend,
    mel: &[f32],
    stages: &[EncoderStage],
    ref_dir: &Path,
) -> Vec<StageDiff> {
    use llmman::speech::encoder::{Encoder, Probe};

    eprintln!("== {}", file.display());
    let started = Instant::now();
    let model = llmman::speech::model::load(file, be).unwrap();
    let enc = Encoder::new(&model, be).unwrap();
    eprintln!("  loaded in {:.2?}", started.elapsed());
    let probes: Vec<Probe> = stages.iter().filter_map(|s| s.probe).collect();
    let started = Instant::now();
    let run = enc.run(&model, be, mel, &probes).unwrap();
    eprintln!(
        "  encoder: {} frames in {:.2?}",
        run.frames,
        started.elapsed()
    );
    assert_eq!(run.frames, 132);
    assert_eq!(run.out.len(), 132 * 1024);
    let last = model.hp().enc_n_layers as usize - 1;
    let mut probed = run.probes.iter();
    stages
        .iter()
        .map(|s| {
            let ours = match s.probe {
                Some(p) => {
                    let ours = probed.next().unwrap();
                    if p == Probe::Block(last) {
                        assert_eq!(*ours, run.out, "the last block's output is enc.final");
                    }
                    ours
                }
                None => &run.out,
            };
            compare_stage(s.name, ours, s.rows, s.ref_row0, ref_dir)
        })
        .collect()
}

/// `VmHWM` from `/proc/self/status`, the process's peak resident set.
fn peak_rss() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:").map(|v| v.trim().to_string()))
        })
        .unwrap_or_else(|| "unavailable".to_string())
}

/// The encoder graph against the NeMo dump of the fixture: the mel front
/// end on `fleurs-en.wav`, then `enc.pre_encode.out`, `enc.pos_emb`,
/// `enc.block.{0,15,31}.out` and `enc.final` from the Q8_0 and the F16
/// file on the CPU backend. Ours has 132 encoder frames for the dump's
/// 133 (the dump's extra column comes from the zeroed 1057th mel column
/// and NeMo masks it), so the first 132 rows are compared; the position
/// table has 263 rows against the dump's 265, its rows 1..=263. The
/// Q8_0 file runs first so the peak RSS printed after it is that pass
/// alone. Each file is held to its measured max bound and to the
/// relative rms bound. Every stage of both files is printed
/// before any bound fails, so one run reports every number. Run with
/// `cargo test --release --test launch_e2e speech_encoder -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn speech_encoder_matches_the_reference() {
    use llmman::mediagen::backend::Backend;
    use llmman::mediagen::ffi::Api;
    use llmman::speech::encoder::Probe;

    let Some(fixture) = canary_fixture() else {
        return;
    };
    let gguf = |label: &str| {
        let (_, path) = fixture.files.iter().find(|(l, _)| *l == label).unwrap();
        path.clone()
    };
    let Some(ref_dir) = env_dir("LLMMAN_CANARY_REF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_REF_DIR is not set");
        return;
    };
    if !on_path("llama-server") {
        eprintln!("skipping: llama-server not on PATH");
        return;
    }

    let wav = std::fs::read(ref_dir.join("fleurs-en.wav")).unwrap();
    let pcm = llmman::speech::wav::parse(&wav, 64 << 20).unwrap();
    let cfg = llmman::speech::mel::MelConfig::default();
    let mel = llmman::speech::mel::features(&pcm, &cfg).unwrap();
    let frames = mel.len() / cfg.n_mels;
    eprintln!("== mel: {frames} frames x {} bins", cfg.n_mels);
    assert_eq!(frames, 1056);

    let Some(lib_dir) = llama_libs_on_path() else {
        return;
    };
    let api: &'static Api = Box::leak(Box::new(Api::load(&lib_dir).unwrap()));
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
    let be = Backend::new(api, false, n_threads, 8192).unwrap();

    let stage = |name, probe, rows, ref_row0, f16_max, q8_max| EncoderStage {
        name,
        probe,
        rows,
        ref_row0,
        f16_max,
        q8_max,
    };
    // The host-built position table has no weights, so both files share
    // its bound (measured 8.3e-6).
    let stages = [
        stage(
            "enc.pre_encode.out",
            Some(Probe::PreEncode),
            132,
            0,
            3.9,
            16.5,
        ),
        stage("enc.pos_emb", Some(Probe::PosEmb), 263, 1, 1e-4, 1e-4),
        stage(
            "enc.block.0.out",
            Some(Probe::Block(0)),
            132,
            0,
            9.5e-2,
            0.77,
        ),
        stage(
            "enc.block.15.out",
            Some(Probe::Block(15)),
            132,
            0,
            0.38,
            43.0,
        ),
        stage(
            "enc.block.31.out",
            Some(Probe::Block(31)),
            132,
            0,
            1.3e-2,
            0.8,
        ),
        stage("enc.final", None, 132, 0, 1.3e-2, 0.8),
    ];

    let q8 = encoder_stage_diffs(&gguf("Q8_0"), &be, &mel, &stages, &ref_dir);
    eprintln!("  peak RSS after the Q8_0 pass: {}", peak_rss());
    let f16 = encoder_stage_diffs(&gguf("F16"), &be, &mel, &stages, &ref_dir);
    eprintln!("  peak RSS after the F16 pass: {}", peak_rss());

    let mut failures = Vec::new();
    for (s, d) in stages.iter().zip(&q8) {
        if d.max > s.q8_max || d.rel_rms > Q8_REL_RMS {
            failures.push(format!(
                "Q8_0 {}: max|diff| {:e} (bound {:e}), rel rms {:e} (bound {:e}), rms {:e}, p99 {:e}",
                s.name, d.max, s.q8_max, d.rel_rms, Q8_REL_RMS, d.rms, d.p99
            ));
        }
    }
    for (s, d) in stages.iter().zip(&f16) {
        if d.max > s.f16_max || d.rel_rms > F16_REL_RMS {
            failures.push(format!(
                "F16 {}: max|diff| {:e} (bound {:e}), rel rms {:e} (bound {:e}), rms {:e}, p99 {:e}",
                s.name, d.max, s.f16_max, d.rel_rms, F16_REL_RMS, d.rms, d.p99
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `rms(diff) / rms(reference)` bounds for the decoder prefill points:
/// the embedding and the nine sublayer outputs. F16 weights round inside
/// the CPU `mul_mat` as in the encoder; Q8_0 adds quantization noise
/// over nine matmuls per layer.
const DEC_F16_REL_RMS: f64 = 5e-3;
const DEC_Q8_REL_RMS: f64 = 1e-1;
/// max|diff| bounds on `dec.lm_head.logits.0`: 1.5x the values measured on
/// 2026-10-31 (8.9e-3 F16, 0.25 Q8_0).
const DEC_F16_LOGIT_MAX: f64 = 1.3e-2;
const DEC_Q8_LOGIT_MAX: f64 = 0.37;

/// One decoder run on `file` against the dump: every prefill point whose
/// sidecar exists is compared and printed, the rest skipped with a line,
/// then the greedy transcript.
struct DecoderRun {
    label: &'static str,
    /// `dec.prompt_ids` equal to ours, when the dump has them.
    prompt_ids_match: Option<bool>,
    /// The host argmax of the last prompt position.
    next: i32,
    /// `(name, diff)` for the embedding and the nine sublayer outputs
    /// that are in the dump.
    diffs: Vec<(String, StageDiff)>,
    /// The greedy token ids and their text from `transcribe`.
    ids: Vec<i32>,
    text: String,
}

/// Loads `file`, runs the mel through the encoder and the prompt through
/// [`Session::prefill`] with the embedding and the nine layer probes,
/// compares every dump point that exists, then runs `transcribe` and
/// prints its ids, text and timing; the model is dropped on return.
fn decoder_prefill_run(
    label: &'static str,
    file: &Path,
    be: &llmman::mediagen::backend::Backend,
    mel: &[f32],
    ref_dir: &Path,
) -> DecoderRun {
    use llmman::speech::decoder::{transcribe, Decoder, Probe, Session};
    use llmman::speech::encoder::Encoder;

    let present = |name: &str| {
        let found = ref_dir.join(format!("{name}.json")).is_file();
        if !found {
            eprintln!("  skipping {name}: not in the reference dir");
        }
        found
    };

    eprintln!("== {}", file.display());
    let started = Instant::now();
    let model = llmman::speech::model::load(file, be).unwrap();
    let enc = Encoder::new(&model, be).unwrap();
    let dec = Decoder::new(&model).unwrap();
    eprintln!("  loaded in {:.2?}", started.elapsed());
    let started = Instant::now();
    let run = enc.run(&model, be, mel, &[]).unwrap();
    eprintln!(
        "  encoder: {} frames in {:.2?}",
        run.frames,
        started.elapsed()
    );
    let ids = llmman::speech::prompt::build(model.hp(), &model.vocab, "en", true).unwrap();
    eprintln!("  prompt ids: {ids:?}");
    let prompt_ids_match = present("dec.prompt_ids").then(|| {
        let bytes = std::fs::read(ref_dir.join("dec.prompt_ids.f32")).unwrap();
        let theirs: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c) as i32)
            .collect();
        eprintln!("  dec.prompt_ids: dump {theirs:?}");
        theirs == ids
    });

    let started = Instant::now();
    let session = Session::new(&dec, &model, be, &run.out, run.frames, 1024).unwrap();
    eprintln!(
        "  cross KV for {} frames in {:.2?}",
        run.frames,
        started.elapsed()
    );
    let layers = [0usize, 3, 7];
    let mut probes = vec![Probe::EmbedIn];
    for l in layers {
        probes.extend([Probe::SelfAttn(l), Probe::CrossAttn(l), Probe::Ffn(l)]);
    }
    let started = Instant::now();
    let prefill = session.prefill(&ids, &probes).unwrap();
    eprintln!(
        "  prefill: {} tokens in {:.2?}, next token {}",
        ids.len(),
        started.elapsed(),
        prefill.next
    );
    assert_eq!(session.n_past(), ids.len());

    let mut names = vec!["dec.embed.in".to_string()];
    for l in layers {
        for sub in ["self_attn", "cross_attn", "ffn"] {
            names.push(format!("dec.layer.{l}.{sub}.out"));
        }
    }
    let mut diffs: Vec<(String, StageDiff)> = names
        .into_iter()
        .zip(&prefill.probes)
        .filter(|(name, _)| present(name))
        .map(|(name, ours)| {
            let diff = compare_stage(&name, ours, ids.len(), 0, ref_dir);
            (name, diff)
        })
        .collect();
    if present("dec.lm_head.logits.0") {
        let d = compare_stage("dec.lm_head.logits.0", &prefill.logits, 1, 0, ref_dir);
        eprintln!(
            "  {label} dec.lm_head.logits.0: max|diff| {:e}, top-1 {}",
            d.max, prefill.next
        );
        diffs.push(("dec.lm_head.logits.0".to_string(), d));
    }
    // the buffers go before the backend they live on
    drop(session);

    let started = Instant::now();
    let tr = transcribe(&dec, &model, be, &run.out, run.frames, "en", true).unwrap();
    eprintln!(
        "  transcribe: {} ids in {} steps, {:.2?} total, prefill {:.2?}, {:.2?} per step",
        tr.ids.len(),
        tr.n_steps,
        started.elapsed(),
        tr.prefill,
        tr.steps.checked_div(tr.n_steps as u32).unwrap_or_default()
    );
    eprintln!("  {label} ids: {:?}", tr.ids);
    eprintln!("  {label} text: {:?}", tr.text);
    drop(model);
    DecoderRun {
        label,
        prompt_ids_match,
        next: prefill.next,
        diffs,
        ids: tr.ids,
        text: tr.text,
    }
}

/// The decoder prefill against the NeMo dump of the fixture: the mel
/// front end and the encoder on `fleurs-en.wav`, the canary2 prompt,
/// then one prefill graph over the ten prompt tokens from the Q8_0 and
/// the F16 file on the CPU backend. `dec.prompt_ids` must match exactly,
/// the argmax of the last position must be `tokens[0]` of
/// `transcript.json`, and `dec.embed.in` plus the nine
/// `dec.layer.{0,3,7}.{self_attn,cross_attn,ffn}.out` sublayer outputs
/// (captured before their residual add) are held to the relative rms
/// bounds; `dec.lm_head.logits.0` is printed. A point whose sidecar is
/// absent is skipped with a line. Then `transcribe` runs the greedy loop
/// on each file: its ids must equal `tokens` and its text `text` of
/// `transcript.json`; the per-step time and the peak RSS are printed.
/// Every number of both files prints before any bound fails. Run with
/// `cargo test --release --test launch_e2e speech_decoder -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn speech_decoder_matches_the_reference() {
    use llmman::mediagen::backend::Backend;
    use llmman::mediagen::ffi::Api;

    // Same registry race as the canary tests above.
    let _guard = lock_serial();

    let env_dir = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|d| !d.as_os_str().is_empty())
    };
    let Some(gguf_dir) = env_dir("LLMMAN_CANARY_GGUF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_GGUF_DIR is not set");
        return;
    };
    let Some(ref_dir) = env_dir("LLMMAN_CANARY_REF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_REF_DIR is not set");
        return;
    };
    let Some(lib_dir) = llama_libs_on_path() else {
        return;
    };

    let transcript: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ref_dir.join("transcript.json")).unwrap()).unwrap();
    let tokens: Vec<i32> = transcript["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let text = transcript["text"].as_str().unwrap();
    let token0 = tokens[0];
    eprintln!(
        "== transcript.json: {} tokens, first {token0}",
        tokens.len()
    );
    eprintln!("== transcript.json: text {text:?}");

    let wav = std::fs::read(ref_dir.join("fleurs-en.wav")).unwrap();
    let pcm = llmman::speech::wav::parse(&wav, 64 << 20).unwrap();
    let cfg = llmman::speech::mel::MelConfig::default();
    let mel = llmman::speech::mel::features(&pcm, &cfg).unwrap();
    assert_eq!(mel.len() / cfg.n_mels, 1056);

    let api: &'static Api = Box::leak(Box::new(Api::load(&lib_dir).unwrap()));
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
    let be = Backend::new(api, false, n_threads, 8192).unwrap();

    let q8 = decoder_prefill_run(
        "Q8_0",
        &gguf_dir.join("canary-1b-v2-Q8_0.gguf"),
        &be,
        &mel,
        &ref_dir,
    );
    eprintln!("  peak RSS after the Q8_0 pass: {}", peak_rss());
    let f16 = decoder_prefill_run(
        "F16",
        &gguf_dir.join("canary-1b-v2-F16.gguf"),
        &be,
        &mel,
        &ref_dir,
    );
    eprintln!("  peak RSS after the F16 pass: {}", peak_rss());

    let mut failures = Vec::new();
    for (run, bound, logit_max) in [
        (&q8, DEC_Q8_REL_RMS, DEC_Q8_LOGIT_MAX),
        (&f16, DEC_F16_REL_RMS, DEC_F16_LOGIT_MAX),
    ] {
        if run.prompt_ids_match == Some(false) {
            failures.push(format!("{} dec.prompt_ids differ from the dump", run.label));
        }
        if run.next != token0 {
            failures.push(format!(
                "{} first token {} (transcript.json has {token0})",
                run.label, run.next
            ));
        }
        if run.ids != tokens {
            failures.push(format!(
                "{} ids {:?} (transcript.json has {tokens:?})",
                run.label, run.ids
            ));
        }
        if run.text != text {
            failures.push(format!(
                "{} text {:?} (transcript.json has {text:?})",
                run.label, run.text
            ));
        }
        for (name, d) in &run.diffs {
            let max_bound = if name == "dec.lm_head.logits.0" {
                logit_max
            } else {
                f64::INFINITY
            };
            if d.rel_rms > bound || d.max > max_bound {
                failures.push(format!(
                    "{} {name}: rel rms {:e} (bound {bound:e}), max|diff| {:e} (bound {max_bound:e}), rms {:e}, p99 {:e}",
                    run.label, d.rel_rms, d.max, d.rms, d.p99
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The reference the speech e2e tests tag the Q8_0 Canary GGUF as.
#[cfg(unix)]
const CANARY_MODEL_REF: &str = "docker.io/ai/canary:latest";

/// `transcript.json`'s text for `fleurs-en.wav`.
#[cfg(unix)]
const CANARY_TRANSCRIPT: &str = "However, due to the slow communication channels, styles in the \
                                 West could lag behind by 25 to 30 years.";

/// A fresh OCI store holding `<gguf_dir>/canary-1b-v2-Q8_0.gguf` as
/// [`CANARY_MODEL_REF`], seeded the way `store_one_model` in
/// `cmd::serve::tests` seeds one. The caller removes it.
#[cfg(unix)]
fn seed_canary_store(gguf_dir: &Path) -> PathBuf {
    use llmman::storage::oci::{Manifest, OciStore};

    let store_dir = fresh_home("speech-store");
    let store = OciStore::open(&store_dir).unwrap();
    let mut layer = store
        .write_blob_file(
            "application/vnd.docker.ai.gguf.v3",
            gguf_dir.join("canary-1b-v2-Q8_0.gguf"),
        )
        .unwrap();
    layer.annotations = Some(std::collections::HashMap::from([(
        "org.cncf.model.filepath".to_string(),
        "canary-1b-v2-Q8_0.gguf".to_string(),
    )]));
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
        .unwrap();
    let manifest = Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config,
        layers: vec![layer],
        annotations: None,
    };
    let mdesc = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    store.tag(mdesc, CANARY_MODEL_REF).unwrap();
    store_dir
}

/// `parts` posted as multipart to `<base>/v1/audio/transcriptions`, with
/// the status and the JSON reply.
#[cfg(unix)]
fn post_transcription(
    client: &reqwest::blocking::Client,
    base: &str,
    parts: &[(&str, Option<&str>, &[u8])],
) -> (reqwest::StatusCode, serde_json::Value) {
    let (content_type, body) = multipart_body(parts);
    let resp = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .header("content-type", content_type)
        .body(body)
        .send()
        .expect("send the transcription request");
    let status = resp.status();
    let json: serde_json::Value = resp.json().expect("a JSON reply");
    (status, json)
}

/// The speech worker end to end: a fresh OCI store holding the Q8_0
/// Canary GGUF as `docker.io/ai/canary:latest`, the built binary as
/// `llmman serve docker.io/ai/canary:latest --port PORT --runtime path`
/// (what the daemon spawns for [`Engine::Speech`]), `/health` polled
/// until the model is loaded, then `fleurs-en.wav` posted as the
/// OpenAI multipart. The text must equal `transcript.json`'s, once and
/// from two threads at the same time (the worker serializes them). A
/// client that closes its socket mid-decode must not delay the next
/// request by a whole decode: the abandoned one is cancelled. Three
/// copies of the fixture in one file are cut into two clips and come
/// back with the transcript twice. A body that is not a WAV gets 415
/// and `response_format=srt` gets 400.
/// Load, first-request and concurrent-pair timings are printed. Run
/// with `cargo test --release --test launch_e2e speech_worker --
/// --ignored --nocapture`.
#[test]
#[ignore]
#[cfg(unix)]
fn speech_worker_transcribes_the_fixture() {
    const MODEL_REF: &str = CANARY_MODEL_REF;
    const EXPECTED: &str = CANARY_TRANSCRIPT;

    // Same registry race as the canary tests above, and the load needs
    // the memory other tests would hold.
    let _guard = lock_serial();

    let env_dir = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|d| !d.as_os_str().is_empty())
    };
    let Some(gguf_dir) = env_dir("LLMMAN_CANARY_GGUF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_GGUF_DIR is not set");
        return;
    };
    let Some(ref_dir) = env_dir("LLMMAN_CANARY_REF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_REF_DIR is not set");
        return;
    };
    // `--runtime path` below needs the same llama-server.
    if llama_libs_on_path().is_none() {
        return;
    }
    let wav = std::fs::read(ref_dir.join("fleurs-en.wav")).unwrap();
    let store_dir = seed_canary_store(&gguf_dir);

    let worker = spawn_speech_worker(store_dir, "speech-home");
    let (client, base, port) = (&worker.client, &worker.base, worker.port);

    let post = |parts: &[(&str, Option<&str>, &[u8])]| post_transcription(client, base, parts);

    let t = Instant::now();
    let (status, reply) = post(&[
        ("file", Some("fleurs-en.wav"), &wav),
        ("model", None, MODEL_REF.as_bytes()),
        ("language", None, b"en"),
    ]);
    let first = t.elapsed();
    eprintln!("== first request: {status} in {first:.2?}: {reply}");
    assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
    assert_eq!(reply["text"].as_str(), Some(EXPECTED), "{reply}");

    // Two at once: the worker runs one and the other waits.
    let t = Instant::now();
    let results: Vec<(reqwest::StatusCode, serde_json::Value, Duration)> =
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let wav = &wav;
                    let base = &base;
                    s.spawn(move || {
                        let client = reqwest::blocking::Client::builder()
                            .timeout(Duration::from_secs(120))
                            .build()
                            .unwrap();
                        let t = Instant::now();
                        let (status, json) = post_transcription(
                            &client,
                            base,
                            &[
                                ("file", Some("fleurs-en.wav"), wav),
                                ("model", None, MODEL_REF.as_bytes()),
                                ("language", None, b"en"),
                            ],
                        );
                        (status, json, t.elapsed())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
    eprintln!("== concurrent pair done in {:.2?}", t.elapsed());
    for (i, (status, reply, took)) in results.iter().enumerate() {
        eprintln!("   request {i}: {status} in {took:.2?}: {reply}");
        assert_eq!(*status, reqwest::StatusCode::OK, "{reply}");
        assert_eq!(reply["text"].as_str(), Some(EXPECTED), "{reply}");
    }
    // One decode, as fast as this host has shown it.
    let single = results
        .iter()
        .map(|(_, _, took)| *took)
        .fold(first, Duration::min);

    // Three copies of the fixture, 31.7 s, above the 30 s clip cap: two
    // clips of 15.85 s. Used twice below: as the request a client
    // abandons, and as the long file transcribed whole.
    let samples = llmman::speech::wav::parse(&wav, usize::MAX).expect("the fixture is a PCM16 WAV");
    let long = pcm16_wav(&samples.repeat(3));

    // A client that leaves mid-decode: the whole POST of the three-copy
    // file goes out on a raw socket, which closes 300 ms later. Uncancelled,
    // that decode would hold the worker lock for several seconds (two
    // clips, about three decodes); cancelled in the mel stage it frees the
    // lock within a frame block. So the next request must finish within
    // one second of a single decode: the bound is the cancellation latency
    // plus the next request's own variance against `single`.
    {
        use std::io::Write;
        let (content_type, body) = multipart_body(&[
            ("file", Some("long.wav"), &long),
            ("model", None, MODEL_REF.as_bytes()),
            ("language", None, b"en"),
        ]);
        let mut sock = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(
            sock,
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
             Content-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        sock.write_all(&body).unwrap();
        sock.flush().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        drop(sock);
    }
    let t = Instant::now();
    let (status, reply) = post(&[
        ("file", Some("fleurs-en.wav"), &wav),
        ("model", None, MODEL_REF.as_bytes()),
        ("language", None, b"en"),
    ]);
    let after_leave = t.elapsed();
    let latency = after_leave.saturating_sub(single);
    eprintln!(
        "== after a client left mid-decode: {status} in {after_leave:.2?} (one decode {single:.2?}, \
         cancellation latency bound {latency:.2?}): {reply}"
    );
    assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
    assert_eq!(reply["text"].as_str(), Some(EXPECTED), "{reply}");
    assert!(
        after_leave < single + Duration::from_secs(1),
        "the abandoned decode held the lock: {after_leave:.2?} after it, one decode {single:.2?}"
    );

    // The three-copy file transcribed whole: the first and the third copy
    // each sit whole in a clip, so the text carries the transcript twice;
    // the second copy straddles the cut.
    let t = Instant::now();
    let (status, reply) = post(&[
        ("file", Some("long.wav"), &long),
        ("model", None, MODEL_REF.as_bytes()),
        ("language", None, b"en"),
    ]);
    eprintln!(
        "== three copies ({:.1} s): {status} in {:.2?}: {reply}",
        samples.len() as f64 * 3.0 / 16000.0,
        t.elapsed()
    );
    assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
    // Case-insensitive: with more context in a clip the model has
    // capitalised "Styles" after the comma.
    let text = reply["text"].as_str().unwrap_or_default().to_lowercase();
    assert!(
        text.matches(&EXPECTED.to_lowercase()).count() >= 2,
        "two whole copies should come back: {text}"
    );

    let (status, reply) = post(&[
        ("file", Some("not.wav"), b"RIFF but not a WAV file"),
        ("model", None, MODEL_REF.as_bytes()),
    ]);
    eprintln!("== non-WAV body: {status}: {reply}");
    assert_eq!(
        status,
        reqwest::StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "{reply}"
    );

    let (status, reply) = post(&[
        ("file", Some("fleurs-en.wav"), &wav),
        ("model", None, MODEL_REF.as_bytes()),
        ("response_format", None, b"srt"),
    ]);
    eprintln!("== response_format=srt: {status}: {reply}");
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{reply}");
}

/// The speech worker's `/v1/realtime` end to end, spawned and loaded as
/// [`speech_worker_transcribes_the_fixture`] does. The one-shot route's
/// text is taken first; then a WebSocket session gets `session.created`
/// advertising 16000 Hz, is fed `fleurs-en.wav` as PCM16 in 100 ms
/// `input_audio_buffer.append` frames and committed, and the
/// `conversation.item.input_audio_transcription.completed` transcript must
/// equal the one-shot text and `transcript.json`'s. A second session,
/// opened and committed while the first is in flight, must read the same
/// text: a two-session transcript check, which shows both are served and
/// not whether the second waited for the worker lock. Run with `cargo test
/// --release --test launch_e2e speech_worker_ -- --ignored --nocapture`.
#[test]
#[ignore]
#[cfg(unix)]
fn speech_worker_realtime_transcribes_the_fixture() {
    const MODEL_REF: &str = CANARY_MODEL_REF;
    const EXPECTED: &str = CANARY_TRANSCRIPT;
    /// 100 ms of 16 kHz PCM16 per append frame.
    const FRAME_SAMPLES: usize = 1600;

    let _guard = lock_serial();

    let env_dir = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|d| !d.as_os_str().is_empty())
    };
    let Some(gguf_dir) = env_dir("LLMMAN_CANARY_GGUF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_GGUF_DIR is not set");
        return;
    };
    let Some(ref_dir) = env_dir("LLMMAN_CANARY_REF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_REF_DIR is not set");
        return;
    };
    if llama_libs_on_path().is_none() {
        return;
    }
    let wav = std::fs::read(ref_dir.join("fleurs-en.wav")).unwrap();
    let samples = llmman::speech::wav::parse(&wav, usize::MAX).expect("the fixture is a PCM16 WAV");
    let store_dir = seed_canary_store(&gguf_dir);

    let worker = spawn_speech_worker(store_dir, "speech-realtime-home");
    let (client, base, port) = (&worker.client, &worker.base, worker.port);

    let t = Instant::now();
    let (status, reply) = post_transcription(
        client,
        base,
        &[
            ("file", Some("fleurs-en.wav"), &wav),
            ("model", None, MODEL_REF.as_bytes()),
            ("language", None, b"en"),
        ],
    );
    eprintln!("== one-shot: {status} in {:.2?}: {reply}", t.elapsed());
    assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
    let one_shot = reply["text"].as_str().expect("a text").to_string();
    assert_eq!(one_shot, EXPECTED);

    let ws_url = format!("ws://127.0.0.1:{port}/v1/realtime");
    let (first, second) = tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut first = RealtimeClient::connect(&ws_url).await;
        let t = Instant::now();
        first.send_fixture(&samples, FRAME_SAMPLES).await;
        // Opened while the first commit is in flight; both transcripts
        // are checked, the order they are served in is not.
        let mut second = RealtimeClient::connect(&ws_url).await;
        second.send_fixture(&samples, FRAME_SAMPLES).await;
        let first_text = first.read_transcript("item_0").await;
        eprintln!(
            "== first session transcript in {:.2?}: {first_text}",
            t.elapsed()
        );
        let second_text = second.read_transcript("item_0").await;
        eprintln!(
            "== second session transcript in {:.2?}: {second_text}",
            t.elapsed()
        );
        (first_text, second_text)
    });
    assert_eq!(first, one_shot);
    assert_eq!(first, EXPECTED);
    assert_eq!(second, one_shot);
}

/// A spawned speech worker, killed with its store and HOME on drop:
/// created before the spawn, the child registered right after it, so a
/// panic or a failed spawn still cleans up.
#[cfg(unix)]
struct SpeechWorker {
    child: Option<std::process::Child>,
    store_dir: PathBuf,
    home: PathBuf,
    port: u16,
    /// `http://127.0.0.1:{port}`.
    base: String,
    /// The client that polled `/health`, with a 120 s timeout.
    client: reqwest::blocking::Client,
}

#[cfg(unix)]
impl Drop for SpeechWorker {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            kill_process_tree(&mut child);
        }
        let _ = std::fs::remove_dir_all(&self.store_dir);
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// Spawns `llmman serve docker.io/ai/canary:latest --port PORT --runtime
/// path` over `store_dir` with a fresh HOME named `home`, polls `/health`
/// until the model is loaded.
#[cfg(unix)]
fn spawn_speech_worker(store_dir: PathBuf, home: &str) -> SpeechWorker {
    use std::os::unix::process::CommandExt;

    // Built first: nothing exists to leak if it panics.
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap();
    // Bound once for a free number, then released for the worker.
    let port = free_loopback_port();
    let base = format!("http://127.0.0.1:{port}");

    let home = fresh_home(home);
    let mut cmd = Command::new(llmman_bin());
    cmd.args([
        "serve",
        CANARY_MODEL_REF,
        "--port",
        &port.to_string(),
        "--runtime",
        "path",
    ])
    .env("HOME", &home)
    .env("LLMMAN_MODELS", &store_dir)
    .stdin(Stdio::null())
    .stdout(Stdio::inherit())
    .stderr(Stdio::inherit())
    .process_group(0);
    let mut worker = SpeechWorker {
        child: None,
        store_dir,
        home,
        port,
        base,
        client,
    };
    let started = Instant::now();
    worker.child = Some(cmd.spawn().expect("spawn the speech worker"));
    let (child, client, base) = (worker.child.as_mut().unwrap(), &worker.client, &worker.base);
    let deadline = started + Duration::from_secs(300);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            panic!("the speech worker exited before /health answered: {status}");
        }
        if client
            .get(format!("{base}/health"))
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            break;
        }
        if Instant::now() > deadline {
            panic!("the speech worker did not answer /health within 300s");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    eprintln!("== worker loaded in {:.2?}", started.elapsed());
    worker
}

/// A `/v1/realtime` client of the test above, past `session.created`.
#[cfg(unix)]
struct RealtimeClient {
    ws: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
}

#[cfg(unix)]
impl RealtimeClient {
    /// Connects and reads `session.created`, which must advertise
    /// `audio/pcm` at 16000 Hz.
    async fn connect(url: &str) -> Self {
        let (ws, _) = tokio_tungstenite::connect_async(url)
            .await
            .expect("connect to /v1/realtime");
        let mut client = RealtimeClient { ws };
        let created = client.next_event().await;
        assert_eq!(created["type"], "session.created", "{created}");
        let format = &created["session"]["audio"]["input"]["format"];
        assert_eq!(format["type"], "audio/pcm", "{created}");
        assert_eq!(format["rate"], 16000, "{created}");
        client
    }

    /// Sends one client event as a Text frame.
    async fn send(&mut self, event: serde_json::Value) {
        use futures::SinkExt as _;
        self.ws
            .send(tokio_tungstenite::tungstenite::Message::Text(
                event.to_string(),
            ))
            .await
            .expect("send a client event");
    }

    /// `samples` as `input_audio_buffer.append` frames of `frame` samples
    /// each, then `input_audio_buffer.commit`.
    async fn send_fixture(&mut self, samples: &[i16], frame: usize) {
        use base64::Engine as _;
        for chunk in samples.chunks(frame) {
            let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
            self.send(serde_json::json!({
                "type": "input_audio_buffer.append",
                "audio": base64::engine::general_purpose::STANDARD.encode(bytes),
            }))
            .await;
        }
        self.send(serde_json::json!({"type": "input_audio_buffer.commit"}))
            .await;
    }

    /// The next Text frame as JSON; a close, error or end of stream fails.
    async fn next_event(&mut self) -> serde_json::Value {
        use futures::StreamExt as _;
        use tokio_tungstenite::tungstenite::Message;
        let deadline = tokio::time::sleep(Duration::from_secs(120));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                _ = &mut deadline => panic!("no server event within 120s"),
                frame = self.ws.next() => match frame {
                    Some(Ok(Message::Text(text))) => {
                        return serde_json::from_str(&text).expect("a JSON server event");
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    other => panic!("the session ended before the event: {other:?}"),
                }
            }
        }
    }

    /// Reads `input_audio_buffer.committed` for `item` then the completed
    /// transcription of it.
    async fn read_transcript(&mut self, item: &str) -> String {
        let committed = self.next_event().await;
        assert_eq!(
            committed["type"], "input_audio_buffer.committed",
            "{committed}"
        );
        assert_eq!(committed["item_id"], item, "{committed}");
        let completed = self.next_event().await;
        assert_eq!(
            completed["type"], "conversation.item.input_audio_transcription.completed",
            "{completed}"
        );
        assert_eq!(completed["item_id"], item, "{completed}");
        completed["transcript"]
            .as_str()
            .expect("a transcript")
            .to_string()
    }
}

/// A PCM16 mono 16 kHz WAV of `samples`: the 44-byte header and the data.
#[cfg(unix)]
fn pcm16_wav(samples: &[i16]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// A `multipart/form-data` body of `parts` as `(name, filename, bytes)`,
/// with its content type. reqwest's multipart feature is not enabled.
#[cfg(unix)]
fn multipart_body(parts: &[(&str, Option<&str>, &[u8])]) -> (String, Vec<u8>) {
    const BOUNDARY: &str = "llmman-e2e-boundary-7f3a9c";
    let mut body = Vec::new();
    for (name, filename, bytes) in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match filename {
            Some(f) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n\
                     Content-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

/// The daemon routing a Canary GGUF end to end: `llmman serve` on a free
/// loopback port with the store of [`seed_canary_store`], `--runtime
/// path` and `LLMMAN_KEEP_ALIVE=5s`. The fixture posted to the daemon's
/// `/v1/audio/transcriptions` loads the speech worker and answers
/// `transcript.json`'s text; chat completions and embeddings for the
/// model get 400 naming `/v1/audio/transcriptions` and `/api/ps` shows
/// the model on `speech (local)`. Once keep-alive and the idle check
/// (15 s) pass, `/api/ps` is empty and the worker's pid is gone; a new
/// transcription reloads it and succeeds. Run with `cargo test --release
/// --test launch_e2e speech_daemon -- --ignored --nocapture`.
#[test]
#[ignore]
#[cfg(unix)]
fn speech_daemon_routes_the_fixture() {
    // Same registry race as the canary tests above, and the load needs
    // the memory other tests would hold.
    let _guard = lock_serial();

    let env_dir = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|d| !d.as_os_str().is_empty())
    };
    let Some(gguf_dir) = env_dir("LLMMAN_CANARY_GGUF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_GGUF_DIR is not set");
        return;
    };
    let Some(ref_dir) = env_dir("LLMMAN_CANARY_REF_DIR") else {
        eprintln!("skipping: LLMMAN_CANARY_REF_DIR is not set");
        return;
    };
    // The daemon spawns the worker with `--runtime path`.
    if llama_libs_on_path().is_none() {
        return;
    }
    let wav = std::fs::read(ref_dir.join("fleurs-en.wav")).unwrap();
    let store_dir = seed_canary_store(&gguf_dir);
    let home = fresh_home("speech-daemon-home");

    let host = format!("127.0.0.1:{}", free_loopback_port());
    let base = format!("http://{host}");
    let store = store_dir.to_string_lossy().into_owned();
    let home_str = home.to_string_lossy().into_owned();
    let mut daemon = spawn_test_daemon(
        &host,
        &[
            ("HOME", &home_str),
            ("LLMMAN_MODELS", &store),
            ("LLMMAN_KEEP_ALIVE", "5s"),
            // The local worker, whatever runtime the shell has set: the
            // `speech (local)` row and the worker pid below assume it.
            ("LLMMAN_RUNTIME", "path"),
        ],
    );
    eprintln!("[test] speech daemon pid {} on {host}", daemon.id());

    let result = std::panic::catch_unwind(|| {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .unwrap();
        let fixture: [(&str, Option<&str>, &[u8]); 3] = [
            ("file", Some("fleurs-en.wav"), &wav),
            ("model", None, CANARY_MODEL_REF.as_bytes()),
            ("language", None, b"en"),
        ];

        // Cold: the daemon spawns the worker and waits for its /health.
        let t = Instant::now();
        let (status, reply) = post_transcription(&client, &base, &fixture);
        eprintln!(
            "== cold transcription through the daemon: {status} in {:.2?}: {reply}",
            t.elapsed()
        );
        assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
        assert_eq!(reply["text"].as_str(), Some(CANARY_TRANSCRIPT), "{reply}");

        // Text and embeddings never reach the worker.
        for (route, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": CANARY_MODEL_REF,
                    "messages": [{"role": "user", "content": "ping"}],
                }),
            ),
            (
                "/v1/embeddings",
                serde_json::json!({"model": CANARY_MODEL_REF, "input": "ping"}),
            ),
        ] {
            let resp = client
                .post(format!("{base}{route}"))
                .json(&body)
                .send()
                .unwrap_or_else(|e| panic!("send {route}: {e}"));
            let status = resp.status();
            let reply: serde_json::Value = resp.json().expect("a JSON reply");
            eprintln!("== {route}: {status}: {reply}");
            assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{route}: {reply}");
            // Text on `/api/*`, an object on `/v1/*`.
            let error = &reply["error"];
            let message = error["message"].as_str().or(error.as_str());
            let message = message.unwrap_or_default();
            assert!(message.contains("is a speech model"), "{route}: {reply}");
            assert!(
                message.contains("/v1/audio/transcriptions"),
                "{route}: {reply}"
            );
        }

        let ps = |client: &reqwest::blocking::Client| -> serde_json::Value {
            client
                .get(format!("{base}/api/ps"))
                .send()
                .expect("GET /api/ps")
                .json()
                .expect("a JSON /api/ps")
        };
        let loaded = ps(&client);
        eprintln!("== /api/ps while loaded: {loaded}");
        let row = loaded["models"]
            .as_array()
            .and_then(|models| {
                models
                    .iter()
                    .find(|m| m["name"].as_str() == Some(CANARY_MODEL_REF))
            })
            .unwrap_or_else(|| panic!("{CANARY_MODEL_REF} missing from /api/ps: {loaded}"));
        assert_eq!(row["processor"].as_str(), Some("speech (local)"), "{row}");
        let pid = row["pid"]
            .as_u64()
            .unwrap_or_else(|| panic!("no worker pid in /api/ps: {row}")) as i32;

        // Keep-alive (5 s) plus the idle check interval (15 s), with slack.
        let t = Instant::now();
        let deadline = t + Duration::from_secs(90);
        loop {
            let now = ps(&client);
            let listed = now["models"]
                .as_array()
                .is_some_and(|models| !models.is_empty());
            // ESRCH once the daemon has killed and reaped the worker.
            let alive = unsafe { libc::kill(pid, 0) } == 0;
            if !listed && !alive {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the speech worker (pid {pid}) was not unloaded within 90s: listed={listed} alive={alive}: {now}"
            );
            std::thread::sleep(Duration::from_millis(500));
        }
        eprintln!(
            "== worker pid {pid} unloaded {:.2?} after the keep-alive check began",
            t.elapsed()
        );

        // Warm again: a new request reloads the worker.
        let t = Instant::now();
        let (status, reply) = post_transcription(&client, &base, &fixture);
        eprintln!(
            "== transcription after the unload: {status} in {:.2?}: {reply}",
            t.elapsed()
        );
        assert_eq!(status, reqwest::StatusCode::OK, "{reply}");
        assert_eq!(reply["text"].as_str(), Some(CANARY_TRANSCRIPT), "{reply}");
    });

    terminate_daemon(&mut daemon);
    let _ = std::fs::remove_dir_all(&store_dir);
    let _ = std::fs::remove_dir_all(&home);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}
