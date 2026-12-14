//! Children `llmman serve` starts before it listens (probes, the image pull)
//! are ended with the daemon when it is told to stop.

use std::io;
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default)]
pub struct Registry {
    state: Mutex<State>,
    /// Off for callers that never terminate: Ctrl-C then reaches the children.
    isolate: AtomicBool,
    /// Cleanups under way that [`Registry::terminate`] waits for.
    cleanups: AtomicUsize,
}

/// Held while a cleanup that must outlive the stop signal runs.
pub struct Cleanup(Arc<Registry>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        self.0.cleanups.fetch_sub(1, Ordering::SeqCst);
    }
}

/// How long a stop waits for children to exit before SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(2);
/// How long a stop waits for [`Cleanup`]s to finish.
const CLEANUP_WAIT: Duration = Duration::from_secs(15);
/// What a parent gives a stopping daemon before it kills it.
pub(crate) const STOP_BUDGET: Duration = Duration::from_secs(17);

#[derive(Default)]
struct State {
    /// Group leader pids, kept while the group has a member, so a descendant
    /// outliving its leader is still ended.
    live: Vec<u32>,
    stopping: bool,
}

pub struct Guard {
    registry: Arc<Registry>,
    pid: u32,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.registry.lock().live.retain(|p| {
            if cfg!(unix) {
                group_exists(*p)
            } else {
                *p != self.pid
            }
        });
    }
}

pub struct Tracked {
    child: Child,
    _guard: Option<Guard>,
}

impl std::ops::Deref for Tracked {
    type Target = Child;
    fn deref(&self) -> &Child {
        &self.child
    }
}

impl std::ops::DerefMut for Tracked {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.child
    }
}

impl Tracked {
    pub fn wait_with_output(self) -> io::Result<Output> {
        self.child.wait_with_output()
    }
}

impl Registry {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn stopping(&self) -> bool {
        self.lock().stopping
    }

    /// Creates a child with `start` and registers the group `group` names. The
    /// lock is held throughout, so `terminate` cannot miss a child being started.
    fn launch<T, E: From<io::Error>>(
        self: &Arc<Self>,
        start: impl FnOnce() -> Result<T, E>,
        group: impl FnOnce(&T) -> Option<u32>,
    ) -> Result<(T, Option<Guard>), E> {
        let mut state = self.lock();
        if state.stopping {
            return Err(io::Error::other("llmman is stopping").into());
        }
        let child = start()?;
        let guard = group(&child).map(|pid| {
            state.live.push(pid);
            Guard {
                registry: self.clone(),
                pid,
            }
        });
        Ok((child, guard))
    }

    fn spawn(self: &Arc<Self>, cmd: &mut Command) -> io::Result<Tracked> {
        let isolate = !cfg!(unix) || self.isolate.load(Ordering::SeqCst);
        #[cfg(unix)]
        if isolate {
            std::os::unix::process::CommandExt::process_group(cmd, 0);
        }
        let (child, guard) = self.launch(|| cmd.spawn(), |c| isolate.then(|| c.id()))?;
        Ok(Tracked {
            child,
            _guard: guard,
        })
    }

    fn cleanup(self: &Arc<Self>) -> Cleanup {
        self.cleanups.fetch_add(1, Ordering::SeqCst);
        Cleanup(self.clone())
    }

    /// SIGTERM to every group, SIGKILL after `grace` to those left, then
    /// waits up to `cleanup_wait` for [`Cleanup`]s. Windows kills the tree
    /// at once.
    fn terminate(&self, grace: Duration, cleanup_wait: Duration) {
        self.lock().stopping = true;
        let live = || self.lock().live.clone();
        let signal_all = |force| {
            for pid in live() {
                signal_group(pid, force);
            }
        };
        #[cfg(unix)]
        {
            signal_all(false);
            let deadline = std::time::Instant::now() + grace;
            while live().into_iter().any(group_exists) && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        #[cfg(not(unix))]
        let _ = grace;
        signal_all(true);
        let deadline = std::time::Instant::now() + cleanup_wait;
        while self.cleanups.load(Ordering::SeqCst) > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[cfg(unix)]
use crate::daemon::kill_group;
use crate::daemon::signal_group;

#[cfg(unix)]
fn group_exists(pid: u32) -> bool {
    kill_group(pid, 0)
}

#[cfg(not(unix))]
fn group_exists(_: u32) -> bool {
    false
}

static GLOBAL: LazyLock<Arc<Registry>> = LazyLock::new(Arc::default);

/// For a child that is not a [`Command`] (a pty's).
pub fn launch<T, E: From<io::Error>>(
    start: impl FnOnce() -> Result<T, E>,
    group: impl FnOnce(&T) -> Option<u32>,
) -> Result<(T, Option<Guard>), E> {
    GLOBAL.launch(start, group)
}

pub fn spawn(cmd: &mut Command) -> io::Result<Tracked> {
    GLOBAL.spawn(cmd)
}

pub fn status(cmd: &mut Command) -> io::Result<ExitStatus> {
    spawn(cmd)?.wait()
}

pub fn output(cmd: &mut Command) -> io::Result<Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    spawn(cmd)?.wait_with_output()
}

/// From now on [`spawn`] puts each child in a group of its own.
pub fn isolate_children() {
    GLOBAL.isolate.store(true, Ordering::SeqCst);
}

pub fn stopping() -> bool {
    GLOBAL.stopping()
}

/// Ends every registered child and refuses new ones.
pub fn terminate_all() {
    GLOBAL.terminate(TERM_GRACE, CLEANUP_WAIT);
}

/// Makes [`terminate_all`] wait for the cleanup this guard covers, so start
/// it before the children it cleans up after.
pub fn cleanup() -> Cleanup {
    GLOBAL.cleanup()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::time::Instant;

    fn registry() -> Arc<Registry> {
        let registry = Arc::new(Registry::default());
        registry.isolate.store(true, Ordering::SeqCst);
        registry
    }

    /// Gone, or a zombie that may stay unreaped.
    fn ended(pid: i32) -> bool {
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            return stat
                .rsplit(')')
                .next()
                .is_some_and(|rest| rest.trim_start().starts_with('Z'));
        }
        // SAFETY: signal 0 only checks that the pid exists.
        unsafe { libc::kill(pid, 0) != 0 }
    }

    fn wait_ended(pid: i32) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ended(pid) {
            assert!(Instant::now() < deadline, "process {pid} still runs");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// `script` prints the pid to watch first.
    fn spawn_sh(registry: &Arc<Registry>, script: &str) -> (Tracked, i32) {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]).stdout(Stdio::piped());
        let mut child = registry.spawn(&mut cmd).unwrap();
        let mut line = String::new();
        let out = child.stdout.take().unwrap();
        io::BufRead::read_line(&mut io::BufReader::new(out), &mut line).unwrap();
        (child, line.trim().parse().unwrap())
    }

    /// How `child` ended, once `terminate` has run in the meantime.
    fn status_after(registry: &Arc<Registry>, grace: Duration, mut child: Tracked) -> ExitStatus {
        let waiter = std::thread::spawn(move || child.wait().unwrap());
        registry.terminate(grace, Duration::ZERO);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !waiter.is_finished() {
            assert!(Instant::now() < deadline, "the child was not ended");
            std::thread::sleep(Duration::from_millis(10));
        }
        waiter.join().unwrap()
    }

    /// Reaps `child` within a bound; the test's own child stays a zombie until then.
    fn reap(mut child: Child) -> ExitStatus {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("process {} still runs", child.id());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn terminate_ends_the_child_and_the_children_it_started() {
        let registry = registry();
        let (child, grandchild) = spawn_sh(&registry, "sleep 60 & echo $!; wait");
        let status = status_after(&registry, Duration::from_secs(5), child);
        assert_eq!(status.signal(), Some(libc::SIGTERM));
        wait_ended(grandchild);
    }

    #[test]
    fn a_child_that_ignores_sigterm_is_killed_after_the_grace_period() {
        let registry = registry();
        let (child, _) = spawn_sh(&registry, "trap '' TERM; echo $$; sleep 60");
        let status = status_after(&registry, Duration::from_millis(200), child);
        assert_eq!(status.signal(), Some(libc::SIGKILL));
    }

    #[test]
    fn a_descendant_that_ignores_sigterm_is_killed_after_its_leader_exits() {
        let registry = registry();
        let (child, descendant) = spawn_sh(
            &registry,
            r#"sh -c 'trap "" TERM; echo $$; exec sleep 60' & wait"#,
        );
        let status = status_after(&registry, Duration::from_millis(300), child);
        assert_eq!(status.signal(), Some(libc::SIGTERM));
        wait_ended(descendant);
    }

    #[test]
    fn a_descendant_outliving_its_exited_leader_is_still_ended() {
        let registry = registry();
        let (mut child, descendant) = spawn_sh(&registry, "sleep 60 & echo $!");
        child.wait().unwrap();
        drop(child);
        assert!(!registry.lock().live.is_empty());
        registry.terminate(Duration::from_secs(5), Duration::ZERO);
        wait_ended(descendant);
    }

    #[test]
    fn a_child_that_finished_is_unregistered() {
        let registry = registry();
        let mut child = registry.spawn(&mut Command::new("true")).unwrap();
        child.wait().unwrap();
        drop(child);
        assert!(registry.lock().live.is_empty());
    }

    #[test]
    fn nothing_starts_once_the_registry_is_terminated() {
        let registry = registry();
        registry.terminate(Duration::from_millis(10), Duration::ZERO);
        let err = registry.spawn(&mut Command::new("true")).err().unwrap();
        assert!(err.to_string().contains("stopping"), "{err}");
    }

    #[test]
    fn a_child_being_started_when_the_stop_comes_is_ended() {
        let registry = registry();
        let ((child, stopper), _guard) = registry
            .launch(
                || {
                    // The stop has to wait for the registration below.
                    let r = registry.clone();
                    let stopper = std::thread::spawn(move || {
                        r.terminate(Duration::from_millis(300), Duration::ZERO)
                    });
                    std::thread::sleep(Duration::from_millis(100));
                    let mut cmd = Command::new("sleep");
                    cmd.arg("60");
                    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
                    cmd.spawn().map(|child| (child, stopper))
                },
                |(child, _)| Some(child.id()),
            )
            .unwrap();
        stopper.join().unwrap();
        let status = reap(child);
        assert!(status.signal().is_some(), "{status}");
    }

    #[test]
    fn terminate_waits_for_a_cleanup_in_flight() {
        let registry = registry();
        let cleanup = registry.cleanup();
        let ended = Arc::new(AtomicBool::new(false));
        let stopper = std::thread::spawn({
            let (registry, ended) = (registry.clone(), ended.clone());
            move || {
                registry.terminate(Duration::from_millis(10), Duration::from_secs(30));
                ended.store(true, Ordering::SeqCst);
            }
        });
        std::thread::sleep(Duration::from_millis(300));
        assert!(!ended.load(Ordering::SeqCst), "did not wait");
        drop(cleanup);
        stopper.join().unwrap();
    }

    #[test]
    fn output_collects_what_the_child_wrote() {
        let out = output(Command::new("echo").arg("hi")).unwrap();
        assert_eq!(out.stdout, b"hi\n");
    }
}
