//! When llmman is stopped by a signal while an ssh child runs, the child is
//! stopped with it: otherwise a hung connection would outlive the command that
//! started it.
#[cfg(unix)]
mod imp {
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Once;

    const SLOTS: usize = 16;
    static PIDS: [AtomicI32; SLOTS] = [const { AtomicI32::new(0) }; SLOTS];
    static INSTALL: Once = Once::new();

    extern "C" fn on_signal(sig: libc::c_int) {
        for slot in &PIDS {
            let pid = slot.load(Ordering::Relaxed);
            if pid > 0 {
                // SAFETY: kill(2) is async-signal-safe.
                unsafe {
                    libc::kill(pid, libc::SIGTERM);
                }
            }
        }
        // SAFETY: signal(2) and raise(2) are async-signal-safe; this hands the
        // signal back to its default action, so the process ends as it would have.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }

    pub fn watch(pid: u32) {
        INSTALL.call_once(|| {
            for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                // SAFETY: installs a handler that only calls async-signal-safe functions.
                unsafe {
                    libc::signal(sig, on_signal as extern "C" fn(libc::c_int) as usize);
                }
            }
        });
        for slot in &PIDS {
            if slot
                .compare_exchange(0, pid as i32, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    pub fn unwatch(pid: u32) {
        for slot in &PIDS {
            let _ = slot.compare_exchange(pid as i32, 0, Ordering::Relaxed, Ordering::Relaxed);
        }
    }
}

#[cfg(unix)]
pub use imp::{unwatch, watch};

#[cfg(not(unix))]
pub fn watch(_pid: u32) {}
#[cfg(not(unix))]
pub fn unwatch(_pid: u32) {}
