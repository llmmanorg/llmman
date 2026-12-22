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

/// Starts a backend of the daemon (`llama-server`, a media worker). On
/// Windows it joins a job that ends it with the daemon, however the daemon
/// ends, so a killed daemon leaves no backend holding its port. Nothing
/// else the daemon starts is in the job. Elsewhere this is `cmd.spawn()`:
/// a backend is ended through its process group ([`terminate_all`]).
pub fn spawn_backend(cmd: &mut tokio::process::Command) -> io::Result<tokio::process::Child> {
    #[cfg(windows)]
    {
        job::spawn_backend(cmd)
    }
    #[cfg(not(windows))]
    {
        cmd.spawn()
    }
}

/// A Windows job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: its
/// processes end when its last handle closes, as it does when its owner
/// dies. Declared by hand like the other kernel32 calls here
/// (`daemon::win_handles`), so no crate is added.
#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::io;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        per_process_user_time: i64,
        per_job_user_time: i64,
        flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io_counters: [u64; 6],
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
    }

    #[link(name = "ntdll")]
    extern "system" {
        /// Undoes `CREATE_SUSPENDED`; a negative `NTSTATUS` is a failure.
        /// Undocumented but stable since Windows XP; tokio gives no thread
        /// handle for `ResumeThread`.
        fn NtResumeProcess(process: Handle) -> i32;
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const CREATE_SUSPENDED: u32 = 0x0000_0004;

    /// Owns the job's only handle: dropping it ends what is in the job.
    pub(super) struct KillOnClose(Handle);

    // SAFETY: a job handle names a kernel object and may be used from any
    // thread; the only mutation, closing it, takes `&mut self` (drop).
    unsafe impl Send for KillOnClose {}
    unsafe impl Sync for KillOnClose {}

    impl KillOnClose {
        pub(super) fn new() -> io::Result<Self> {
            // SAFETY: no attributes (so the handle is not inheritable) and
            // no name; the result is checked before use.
            let handle = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let job = Self(handle);
            let mut limits = ExtendedLimits::default();
            limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: `limits` is the structure this class reads, and the
            // length passed is its size.
            let set = unsafe {
                SetInformationJobObject(
                    job.0,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    std::ptr::from_mut(&mut limits).cast(),
                    std::mem::size_of::<ExtendedLimits>() as u32,
                )
            };
            if set == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(job)
        }

        /// Puts the process `process` is a handle of into the job. Fails
        /// when the process is in a job that does not allow another.
        fn assign(&self, process: Handle) -> io::Result<()> {
            // SAFETY: both handles are valid for the call.
            if unsafe { AssignProcessToJobObject(self.0, process) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for KillOnClose {
        fn drop(&mut self) {
            // SAFETY: the handle is this value's own, closed once.
            unsafe { CloseHandle(self.0) };
        }
    }

    /// Starts `cmd` suspended, puts it in `job`, then resumes it, so it
    /// starts no child before it is in the job. A daemon killed in between
    /// leaves it suspended. If the system refuses the job (the daemon is in
    /// one that forbids another), it runs outside and the daemon warns once.
    fn spawn_into(
        job: &KillOnClose,
        cmd: &mut tokio::process::Command,
    ) -> io::Result<tokio::process::Child> {
        cmd.creation_flags(CREATE_SUSPENDED);
        let mut child = cmd.spawn()?;
        let Some(process) = child.raw_handle() else {
            let _ = child.start_kill();
            return Err(io::Error::other("the process has no handle"));
        };
        if let Err(e) = job.assign(process) {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::SeqCst) {
                eprintln!(
                    "[llmman] warning: could not tie a backend's lifetime to the daemon's ({e}); \
                     it would outlive a daemon that is killed"
                );
            }
        }
        // SAFETY: `process` is a handle of the child, which `child` keeps open.
        if unsafe { NtResumeProcess(process) } < 0 {
            let _ = child.start_kill();
            return Err(io::Error::other("could not resume the process"));
        }
        Ok(child)
    }

    /// The daemon's job for its backends, made on first use.
    fn backend_job() -> Option<&'static KillOnClose> {
        static JOB: OnceLock<Option<KillOnClose>> = OnceLock::new();
        JOB.get_or_init(|| {
            KillOnClose::new()
                .map_err(|e| {
                    eprintln!(
                        "[llmman] warning: could not make the job that ends the backends with \
                         the daemon ({e}); a backend would outlive a daemon that is killed"
                    );
                })
                .ok()
        })
        .as_ref()
    }

    pub(super) fn spawn_backend(
        cmd: &mut tokio::process::Command,
    ) -> io::Result<tokio::process::Child> {
        match backend_job() {
            Some(job) => spawn_into(job, cmd),
            None => cmd.spawn(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::{Duration, Instant};
        use tokio::process::{Child, Command};

        extern "system" {
            fn IsProcessInJob(process: Handle, job: Handle, result: *mut i32) -> i32;
            fn GetCurrentProcess() -> Handle;
        }

        fn in_job(process: Handle, job: &KillOnClose) -> bool {
            let mut result = 0;
            // SAFETY: both handles are valid, `result` is a BOOL to write.
            assert_ne!(unsafe { IsProcessInJob(process, job.0, &mut result) }, 0);
            result != 0
        }

        fn sleeper() -> Command {
            let mut cmd = Command::new("ping");
            cmd.args(["-n", "120", "127.0.0.1"])
                .stdout(std::process::Stdio::null())
                .kill_on_drop(true);
            cmd
        }

        /// Waits for `child` to end; only a broken job reaches the bound.
        async fn ends(child: &mut Child) -> bool {
            let deadline = Instant::now() + Duration::from_secs(60);
            while Instant::now() < deadline {
                if child.try_wait().unwrap().is_some() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            false
        }

        #[test]
        fn the_limits_structure_has_the_size_windows_reads() {
            let expected = if cfg!(target_pointer_width = "64") {
                144
            } else {
                112
            };
            assert_eq!(std::mem::size_of::<ExtendedLimits>(), expected);
        }

        #[tokio::test]
        async fn a_process_started_in_the_job_runs() {
            let job = KillOnClose::new().unwrap();
            let mut cmd = Command::new("cmd");
            let mut child = spawn_into(&job, cmd.args(["/C", "exit 7"])).unwrap();
            assert_eq!(child.wait().await.unwrap().code(), Some(7));
        }

        #[tokio::test]
        async fn a_process_in_the_job_ends_when_the_job_handle_closes() {
            let job = KillOnClose::new().unwrap();
            let mut child = spawn_into(&job, &mut sleeper()).unwrap();
            assert!(in_job(child.raw_handle().unwrap(), &job));
            drop(job);
            assert!(ends(&mut child).await);
        }

        #[tokio::test]
        async fn a_process_outside_the_job_is_left_alone() {
            let job = KillOnClose::new().unwrap();
            let mut inside = spawn_into(&job, &mut sleeper()).unwrap();
            let mut outside = sleeper().spawn().unwrap();
            assert!(in_job(inside.raw_handle().unwrap(), &job));
            assert!(!in_job(outside.raw_handle().unwrap(), &job));
            drop(job);
            assert!(ends(&mut inside).await);
            assert!(outside.try_wait().unwrap().is_none());
            outside.kill().await.unwrap();
        }

        #[tokio::test]
        async fn a_backend_is_in_the_daemons_job_and_the_daemon_and_other_children_are_not() {
            let mut backend = spawn_backend(&mut sleeper()).unwrap();
            let mut other = sleeper().spawn().unwrap();
            let job = backend_job().expect("the job is made");
            assert!(in_job(backend.raw_handle().unwrap(), job));
            assert!(!in_job(other.raw_handle().unwrap(), job));
            // SAFETY: the pseudo handle of the current process is always valid.
            assert!(!in_job(unsafe { GetCurrentProcess() }, job));
            backend.kill().await.unwrap();
            other.kill().await.unwrap();
        }
    }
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

    fn ended(pid: i32) -> bool {
        crate::container::fake_runtime::ended(pid as u32)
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
