//! Runs candidates for real: a private `llmman serve` per load, driven with
//! the agent workload of [`crate::bench`].

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use tokio::sync::watch;

use super::search::{Failure, Rig, Sample};
use super::{Candidate, Engine, Key};
use crate::bench::workload::{Session, Source};
use crate::bench::{self, Endpoint, Generation};
use crate::fsutil::ScratchDir;

/// Fetching an engine comes before the server listens.
const START_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Longer than the server's own limit for a load.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const LONGEST_REASON: usize = 400;
/// How long to wait for a shortage of memory to pass before a turn.
const SHORTAGE_WAIT: Duration = Duration::from_secs(120);

/// What every measurement asks for.
pub struct Workload {
    pub model: String,
    pub source: Source,
    /// The most sessions any round takes from it.
    pub most_sessions: usize,
    pub generation: Generation,
    /// `llmman serve`'s flags, for the engines the user's own server runs.
    pub serve_flags: Vec<String>,
}

impl Workload {
    /// The texts of `concurrency` sessions in `round`, marked with `level` so
    /// that no two levels share a prompt.
    fn texts(&self, round: usize, level: &str, concurrency: usize) -> Vec<Session> {
        let mut texts = self
            .source
            .round(round, self.most_sessions)
            .sessions(concurrency, &format!("{round}-{level}"));
        texts.truncate(concurrency);
        texts
    }
}

pub struct ServeRig {
    workload: Workload,
    /// The user knows that the recorded sessions have started over.
    told_of_repeats: bool,
    runtime: tokio::runtime::Runtime,
    stopped: watch::Receiver<bool>,
    began: Instant,
    /// Dropped, and so stopped, before the directory it writes to.
    server: Option<Server>,
    loaded: Vec<(Candidate, Key)>,
    dir: ScratchDir,
}

impl ServeRig {
    pub fn new(workload: Workload) -> anyhow::Result<Self> {
        let runtime = tokio::runtime::Runtime::new().context("start tokio runtime")?;
        let (stop, stopped) = watch::channel(false);
        // From here on an interrupt ends the run at the next await instead
        // of killing it with an engine running.
        let signal = {
            let _guard = runtime.enter();
            crate::cmd::serve::stop_signal()
        };
        runtime.spawn(async move {
            signal.await;
            eprintln!("stopping");
            let _ = stop.send(true);
        });
        Ok(Self {
            workload,
            told_of_repeats: false,
            runtime,
            stopped,
            began: Instant::now(),
            server: None,
            loaded: Vec::new(),
            dir: ScratchDir::new("llmman-tune-")?,
        })
    }

    /// Fetches the engine of `candidate` if need be, which is no part of the
    /// time measured.
    pub fn prepare(&mut self, candidate: &Candidate) -> Result<(), Failure> {
        if candidate.engine == Engine::LlamaServer {
            let dir = self.dir.path().to_path_buf();
            let mut server = Server::start(candidate, dir, &self.workload.serve_flags)
                .map_err(candidate_failure)?;
            self.wait(server.listening())?.map_err(candidate_failure)?;
        } else {
            // Only a load fetches the image of another engine. It is not kept:
            // the first measurement shows how long one with a load takes.
            self.load(candidate)?;
            self.server = None;
        }
        self.began = Instant::now();
        Ok(())
    }

    /// Stops the engine. An interrupt still counts until it has ended.
    pub fn finish(mut self) -> Result<(), Failure> {
        self.server = None;
        self.wait(std::future::ready(()))
    }

    /// What `candidate` was loaded as.
    pub fn key(&self, candidate: &Candidate) -> Option<&Key> {
        self.loaded
            .iter()
            .find_map(|(c, key)| (c == candidate).then_some(key))
    }

    /// `work`, unless the user stops the run first.
    fn wait<T>(&self, work: impl std::future::Future<Output = T>) -> Result<T, Failure> {
        let mut stopped = self.stopped.clone();
        self.runtime.block_on(async {
            tokio::select! {
                biased;
                Ok(_) = stopped.wait_for(|stop| *stop) => Err(Failure::Stopped),
                done = work => Ok(done),
            }
        })
    }

    /// Loads `candidate` unless a server is left, which is its own.
    fn load(&mut self, candidate: &Candidate) -> Result<(), Failure> {
        if self.server.is_some() {
            return Ok(());
        }
        let dir = self.dir.path().to_path_buf();
        let mut server =
            Server::start(candidate, dir, &self.workload.serve_flags).map_err(candidate_failure)?;
        self.wait(server.listening())?.map_err(candidate_failure)?;
        let hello = [serde_json::json!({"role": "user", "content": "Hello"})];
        let one_token = Generation {
            max_tokens: 1,
            ..self.workload.generation
        };
        self.wait(bench::chat(
            &server.endpoint,
            &self.workload.model,
            &hello,
            &[],
            &one_token,
            |_| {},
        ))?
        .map_err(candidate_failure)?;
        let key = std::fs::read(server.dir.join(super::LOADED_FILE))
            .context("the engine that serves this model has no settings to tune")
            .and_then(|bytes| Ok(serde_json::from_slice(&bytes)?))
            .map_err(candidate_failure)?;
        self.loaded.retain(|(c, _)| c != candidate);
        self.loaded.push((candidate.clone(), key));
        self.server = Some(server);
        Ok(())
    }

    fn levels(&self, sessions: &[usize], round: usize) -> Result<Vec<Sample>, Failure> {
        let server = self.server.as_ref().expect("a candidate is loaded");
        let run = |concurrency: usize, level: &str, one_turn: bool| {
            let mut texts = self.workload.texts(round, level, concurrency);
            if one_turn {
                for session in &mut texts {
                    let first = session.turns().first().copied().unwrap_or(0);
                    session.messages.truncate(first);
                }
            }
            bench::run_level(
                &server.endpoint,
                &self.workload.model,
                texts,
                concurrency,
                &self.workload.generation,
                bench::Assistant::Recorded,
            )
        };
        let checked = |level: bench::Level| match level.first_error {
            None => Ok(Sample {
                toks_per_sec: level.output_toks_per_sec,
                ttft_p95_ms: level.ttft_p95_ms.unwrap_or(0.0),
                reply_p50_ms: level.reply_p50_ms.unwrap_or(0.0),
                reply_p95_ms: level.reply_p95_ms.unwrap_or(0.0),
            }),
            Some(e) => Err(Failure::Candidate(reason(&e))),
        };
        // First requests of a size pay for buffers and compiled graphs.
        let most = sessions.iter().copied().max().unwrap_or(1);
        checked(self.wait(run(most, "warm-up", true))?)?;
        sessions
            .iter()
            .map(|&n| checked(self.wait(run(n, &n.to_string(), false))?))
            .collect()
    }
}

impl Rig for ServeRig {
    fn measure(
        &mut self,
        candidate: &Candidate,
        sessions: &[usize],
        round: usize,
    ) -> Result<Vec<Sample>, Failure> {
        let most = self.workload.most_sessions;
        let distinct = self.workload.source.distinct_rounds(most);
        if !self.told_of_repeats && distinct.is_some_and(|n| round >= n) {
            self.told_of_repeats = true;
            self.report(&format!(
                "  too few recorded sessions for {most} new ones a round: from here on they \
                 repeat, and the spread says less about other texts"
            ));
        }
        // Two loads of one model may not fit side by side.
        if self.server.as_ref().is_some_and(|s| !s.is(candidate)) {
            self.server = None;
        }
        let samples = self
            .wait(shortage_passes(memory_shortage, SHORTAGE_WAIT))
            .and_then(|passed| passed.map_err(Failure::ShortOfMemory))
            .and_then(|()| self.load(candidate))
            .and_then(|()| self.levels(sessions, round))
            .and_then(|samples| match memory_shortage() {
                Some(why) => Err(Failure::ShortOfMemory(why)),
                None => Ok(samples),
            });
        if samples.is_err() {
            self.server = None;
        }
        samples
    }

    fn elapsed(&self) -> Duration {
        self.began.elapsed()
    }

    fn report(&mut self, line: &str) {
        let minutes = self.began.elapsed().as_secs() / 60;
        eprintln!("[{minutes:>3} min] {line}");
    }
}

fn candidate_failure(e: anyhow::Error) -> Failure {
    Failure::Candidate(reason(&format!("{e:#}")))
}

/// The message inside an error body, on one line of bounded length.
fn reason(error: &str) -> String {
    let message = error
        .find('{')
        .and_then(|start| crate::daemon::api_error(&error[start..]))
        .unwrap_or_else(|| error.to_string());
    let mut line = message.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((end, _)) = line.char_indices().nth(LONGEST_REASON) {
        line.truncate(end);
        line.push_str("...");
    }
    line
}

/// Why the machine is too short of memory to measure on. Linux only: nothing
/// is known elsewhere.
fn memory_shortage() -> Option<String> {
    let read = |path| std::fs::read_to_string(path).unwrap_or_default();
    shortage(&read("/proc/meminfo"), &read("/proc/pressure/memory"))
}

/// Waits up to `limit` until `shortage` has nothing to say, or returns what
/// it said last.
async fn shortage_passes(
    mut shortage: impl FnMut() -> Option<String>,
    limit: Duration,
) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + limit;
    while let Some(why) = shortage() {
        if tokio::time::Instant::now() >= deadline {
            return Err(why);
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    Ok(())
}

/// Swap in use alone is no shortage: it can be left from an earlier one. Nor
/// is waiting alone: a load that pushes files out of the cache waits too.
fn shortage(meminfo: &str, pressure: &str) -> Option<String> {
    const LEAST_AVAILABLE_PERCENT: u64 = 5;
    const LITTLE_AVAILABLE_PERCENT: u64 = 20;
    const MOST_STALLED_PERCENT: f64 = 10.0;
    let field = |name| crate::hostgpu::parse_meminfo(meminfo, name);
    let (total, available) = (field("MemTotal:")?, field("MemAvailable:")?);
    let less_than = |percent| available < total / 100 * percent;
    if less_than(LEAST_AVAILABLE_PERCENT) {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        return Some(format!(
            "only {:.1} of {:.0} GiB of memory are available",
            gib(available),
            gib(total)
        ));
    }
    let stalled: f64 = pressure
        .lines()
        .find_map(|l| l.strip_prefix("some "))?
        .split_whitespace()
        .find_map(|f| f.strip_prefix("avg60="))?
        .parse()
        .ok()?;
    (less_than(LITTLE_AVAILABLE_PERCENT) && stalled >= MOST_STALLED_PERCENT)
        .then(|| format!("programs waited for memory {stalled:.0}% of the last minute"))
}

/// The machine's one-minute load average, where it has one. Not on Android:
/// the `libc` crate has no `getloadavg` there.
pub fn load_average() -> Option<f64> {
    #[cfg(all(unix, not(target_os = "android")))]
    {
        let mut load = [0f64; 1];
        // SAFETY: `load` has room for the one sample asked for.
        let n = unsafe { libc::getloadavg(load.as_mut_ptr(), 1) };
        (n == 1).then_some(load[0])
    }
    #[cfg(any(not(unix), target_os = "android"))]
    None
}

/// One private `llmman serve`, stopped with its engine when dropped.
struct Server {
    candidate: Candidate,
    child: Child,
    port: u16,
    endpoint: Endpoint,
    dir: PathBuf,
}

impl Server {
    fn start(candidate: &Candidate, dir: PathBuf, flags: &[String]) -> anyhow::Result<Self> {
        std::fs::write(
            dir.join(super::CANDIDATE_FILE),
            serde_json::to_vec(candidate)?,
        )
        .context("write the candidate")?;
        let _ = std::fs::remove_file(dir.join(super::LOADED_FILE));
        let log = std::fs::File::create(dir.join(LOG_FILE)).context("create the server's log")?;
        let port = crate::cmd::serve::find_free_port()?;
        let key = crate::auth::random_hex(16)?;
        let url = format!("http://127.0.0.1:{port}");
        let endpoint = Endpoint::url(&url, Some(&key), REQUEST_TIMEOUT)?;
        let mut cmd = Command::new(std::env::current_exe().context("locate the llmman binary")?);
        cmd.arg("serve")
            .args(flags)
            .env("LLMMAN_HOST", format!("127.0.0.1:{port}"))
            .env("LLMMAN_API_KEYS", &key)
            .env(super::TUNE_DIR_VAR, &dir)
            // The user's own may unload the model between two requests.
            .env("LLMMAN_KEEP_ALIVE", "10m")
            .env("LLMMAN_PEERS", "")
            .env("LLMMAN_NOPRUNE", "1")
            .env("LLMMAN_NOHISTORY", "1")
            .env("LLMMAN_NOUSAGE", "1")
            .env_remove("LLMMAN_TLS_CERT")
            .env_remove("LLMMAN_TLS_KEY")
            // Closes with this process, which ends the server.
            .stdin(Stdio::piped())
            .stdout(log.try_clone().context("share the server's log")?)
            .stderr(log);
        // An interrupt is this process's to act on.
        crate::daemon::detach(&mut cmd);
        let child = cmd.spawn().context("start llmman serve")?;
        Ok(Self {
            candidate: candidate.clone(),
            child,
            port,
            endpoint,
            dir,
        })
    }

    fn is(&self, candidate: &Candidate) -> bool {
        self.candidate == *candidate
    }

    async fn listening(&mut self) -> anyhow::Result<()> {
        let deadline = Instant::now() + START_TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait().context("wait on llmman serve")? {
                bail!(
                    "llmman serve exited ({status}){}",
                    crate::daemon::log_tail(Some(&self.dir.join(LOG_FILE)))
                );
            }
            if tokio::net::TcpStream::connect(("127.0.0.1", self.port))
                .await
                .is_ok()
            {
                return Ok(());
            }
            if Instant::now() > deadline {
                bail!(
                    "llmman serve did not start in {} s",
                    START_TIMEOUT.as_secs()
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

const LOG_FILE: &str = "serve.log";

impl Drop for Server {
    fn drop(&mut self) {
        // As long as the server gives its engine to stop, and some more.
        let grace = crate::childproc::STOP_BUDGET + Duration::from_secs(10);
        let child = &mut self.child;
        crate::daemon::stop_group(child.id(), grace, || !matches!(child.try_wait(), Ok(None)));
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shortage_is_little_memory_left_or_waiting_for_it() {
        let meminfo = |available: u64| {
            format!("MemTotal: 104857600 kB\nMemAvailable: {available} kB\nSwapFree: 0 kB\n")
        };
        let pressure = |avg60: &str| {
            format!(
                "some avg10=0.00 avg60={avg60} avg300=50.00 total=1\n\
                 full avg10=0.00 avg60=0.00 avg300=0.00 total=1\n"
            )
        };
        assert_eq!(shortage(&meminfo(10485760), &pressure("9.99")), None);
        // Files leaving the cache as a model loads.
        assert_eq!(shortage(&meminfo(52428800), &pressure("42.40")), None);
        assert_eq!(
            shortage(&meminfo(1048576), &pressure("0.00")).unwrap(),
            "only 1.0 of 100 GiB of memory are available"
        );
        assert_eq!(
            shortage(&meminfo(10485760), &pressure("42.40")).unwrap(),
            "programs waited for memory 42% of the last minute"
        );
        // Another system, or a kernel without pressure figures.
        assert_eq!(shortage("", ""), None);
        assert_eq!(shortage(&meminfo(10485760), ""), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_shortage_may_pass_before_a_turn() {
        let mut said = 0;
        let passing = || {
            said += 1;
            (said < 4).then(|| "short".into())
        };
        assert_eq!(shortage_passes(passing, SHORTAGE_WAIT).await, Ok(()));
        assert_eq!(said, 4);
        let lasting = || Some("short".to_string());
        assert_eq!(
            shortage_passes(lasting, SHORTAGE_WAIT).await,
            Err("short".into())
        );
    }

    #[test]
    fn both_sides_of_a_round_get_the_same_texts_and_no_other_round_does() {
        let workload = Workload {
            model: "m".into(),
            source: Source::Synthetic(Default::default()),
            most_sessions: 8,
            generation: Generation {
                max_tokens: 1,
                temperature: 0.0,
                seed: None,
                ignore_eos: false,
                tool_calls: false,
            },
            serve_flags: Vec::new(),
        };
        let texts = |round| workload.texts(round, "4", 4);
        assert_eq!(texts(7).len(), 4);
        assert_eq!(texts(7), texts(7));
        // More than the mark in front differs.
        for i in 0..4 {
            assert_ne!(texts(7)[i].messages[1], texts(8)[i].messages[1]);
        }
        let sessions = vec![Session::new(Vec::new(), Vec::new()); 3];
        let workload = Workload {
            source: Source::Recorded(
                sessions
                    .into_iter()
                    .enumerate()
                    .map(|(i, mut s)| {
                        s.messages
                            .push(serde_json::json!({"role": "user", "content": i.to_string()}));
                        s
                    })
                    .collect(),
            ),
            most_sessions: 2,
            ..workload
        };
        // One session is one of the file's, not all of them.
        assert_eq!(workload.texts(1, "1", 1).len(), 1);
        assert_eq!(
            workload.texts(1, "1", 1)[0].messages[0]["content"],
            "[run 1-1]\n2"
        );
    }

    #[test]
    fn a_reason_is_one_bounded_line() {
        assert_eq!(
            reason(r#"m: server returned 500: {"error": "no\n  room"}"#),
            "no room"
        );
        assert_eq!(reason("connect to {nowhere}"), "connect to {nowhere}");
        let long = reason(&"é".repeat(LONGEST_REASON + 1));
        assert_eq!(long.chars().count(), LONGEST_REASON + 3);
    }
}
