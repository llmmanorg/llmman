//! Signal handlers in a process that also runs Go.
//!
//! Go needs `SA_ONSTACK` on every handler that is not its own (os/signal,
//! "Non-Go programs that call Go code"): without it a handler can run on a
//! goroutine's stack of a few KB and overwrite Go's memory. The handlers of
//! tokio, which signal-hook-registry installs, and of rustyline lack it, so
//! it is added here.

use std::io;

#[cfg(unix)]
use tokio::signal::unix::{Signal, SignalKind};

/// Registers SIGCHLD before tokio does, which it does for a child it has to
/// reap. The registry installs a signal's handler once, so the flag stays.
/// Like Go's own start-up, this runs before `main`: Go also runs without a
/// call from us, and the test binaries have no `main`.
#[cfg(unix)]
#[used]
#[cfg_attr(target_vendor = "apple", link_section = "__DATA,__mod_init_func")]
#[cfg_attr(not(target_vendor = "apple"), link_section = ".init_array")]
static REGISTER_SIGCHLD: extern "C" fn() = {
    extern "C" fn register() {
        // SAFETY: the action does nothing.
        let _ = unsafe { signal_hook_registry::register(libc::SIGCHLD, || {}) };
        use_alt_stack(libc::SIGCHLD);
    }
    register
};

/// Adds `SA_ONSTACK` to the handler installed for `signal`, if there is one.
// TODO: only for the prompt once signal-hook-registry sets the flag (tokio-rs/tokio#3520).
#[cfg(unix)]
pub(crate) fn use_alt_stack(signal: libc::c_int) {
    // SAFETY: the pointers are valid, and only a flag of the action changes.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(signal, std::ptr::null(), &mut action) == 0
            && ![libc::SIG_DFL, libc::SIG_IGN].contains(&action.sa_sigaction)
            && action.sa_flags & libc::SA_ONSTACK == 0
        {
            action.sa_flags |= libc::SA_ONSTACK;
            libc::sigaction(signal, &action, std::ptr::null_mut());
        }
    }
}

/// [`tokio::signal::unix::signal`], off Go's stacks.
#[cfg(unix)]
pub(crate) fn listen(kind: SignalKind) -> io::Result<Signal> {
    let signal = tokio::signal::unix::signal(kind)?;
    use_alt_stack(kind.as_raw_value());
    Ok(signal)
}

/// [`tokio::signal::ctrl_c`], off Go's stacks.
pub(crate) async fn ctrl_c() -> io::Result<()> {
    #[cfg(unix)]
    {
        listen(SignalKind::interrupt())?.recv().await;
        Ok(())
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await
}

/// `signal(2)` for a handler, off Go's stacks.
///
/// # Safety
/// `handler` may only do what is async-signal-safe.
#[cfg(unix)]
pub(crate) unsafe fn handle(signal: libc::c_int, handler: extern "C" fn(libc::c_int)) {
    let mut action: libc::sigaction = std::mem::zeroed();
    action.sa_sigaction = handler as *const () as libc::sighandler_t;
    action.sa_flags = libc::SA_RESTART | libc::SA_ONSTACK;
    libc::sigemptyset(&mut action.sa_mask);
    libc::sigaction(signal, &action, std::ptr::null_mut());
}

#[cfg(all(test, unix))]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn action(signal: libc::c_int) -> libc::sigaction {
        // SAFETY: only reads the action into a valid pointer.
        unsafe {
            let mut action = std::mem::zeroed();
            assert_eq!(libc::sigaction(signal, std::ptr::null(), &mut action), 0);
            action
        }
    }

    #[test]
    fn sigchld_is_off_gos_stacks_whether_or_not_tokio_listens() {
        let check = || {
            let action = action(libc::SIGCHLD);
            assert!(![libc::SIG_DFL, libc::SIG_IGN].contains(&action.sa_sigaction));
            assert_ne!(action.sa_flags & libc::SA_ONSTACK, 0);
        };
        check();
        crate::ffi::ensure_runtime_init();
        crate::ffi::progress("none").unwrap();
        check();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _guard = rt.enter();
        let _child = tokio::signal::unix::signal(SignalKind::child()).unwrap();
        check();
    }

    extern "C" fn ignore(_: libc::c_int) {}

    /// How much of an alternate stack `signal` takes on this thread.
    fn stack_used(signal: libc::c_int) -> usize {
        const PAINT: u8 = 0xA5;
        let mut stack = vec![PAINT; 256 * 1024];
        // SAFETY: the thread has its own stack back before `stack` is freed.
        unsafe {
            let painted = libc::stack_t {
                ss_sp: stack.as_mut_ptr().cast(),
                ss_flags: 0,
                ss_size: stack.len(),
            };
            let mut own = std::mem::zeroed();
            assert_eq!(libc::sigaltstack(&painted, &mut own), 0);
            for _ in 0..20 {
                libc::raise(signal);
            }
            assert_eq!(libc::sigaltstack(&own, std::ptr::null_mut()), 0);
        }
        stack.len() - stack.iter().take_while(|byte| **byte == PAINT).count()
    }

    /// What the kernel saves for a handler depends on the processor and can
    /// fill most of a small stack. So that share is measured with a handler
    /// that does nothing, and the limit is half of what it leaves.
    #[test]
    fn the_handler_fits_the_alternate_stack_a_thread_has_in_go() {
        // SAFETY: the handler does nothing, and nothing else here uses SIGWINCH.
        unsafe { handle(libc::SIGWINCH, ignore) };
        let check = |thread: &str| {
            // Go gives the thread an alternate stack if it has none.
            crate::ffi::progress("none").unwrap();
            // SAFETY: only reads the thread's alternate stack into a valid pointer.
            let own = unsafe {
                let mut own: libc::stack_t = std::mem::zeroed();
                assert_eq!(libc::sigaltstack(std::ptr::null(), &mut own), 0);
                own
            };
            assert_eq!(own.ss_flags & libc::SS_DISABLE, 0, "{thread}");
            let (saved, used) = (stack_used(libc::SIGWINCH), stack_used(libc::SIGCHLD));
            let size = own.ss_size;
            println!("{thread}: {used} bytes of {size}, {saved} of them without the handler");
            assert!(saved > 0 && used > saved, "{thread}: {used}, {saved}");
            assert!(
                used - saved <= size.saturating_sub(saved) / 2,
                "{thread}: {used} bytes of {size}, {saved} of them without the handler"
            );
        };
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let _child = listen(SignalKind::child()).unwrap();
            tokio::spawn(async move { check("tokio worker") })
                .await
                .unwrap();
            tokio::task::spawn_blocking(move || check("tokio blocking thread"))
                .await
                .unwrap();
            std::thread::spawn(move || check("std thread"))
                .join()
                .unwrap();
        });
    }

    /// On SIGUSR1 and SIGUSR2, which nothing else here uses.
    #[test]
    fn only_the_flag_of_an_installed_handler_changes() {
        use_alt_stack(libc::SIGUSR1);
        let untouched = action(libc::SIGUSR1);
        assert_eq!(untouched.sa_sigaction, libc::SIG_DFL);
        assert_eq!(untouched.sa_flags & libc::SA_ONSTACK, 0);

        // SAFETY: the handler does nothing.
        unsafe {
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = ignore as *const () as libc::sighandler_t;
            new.sa_flags = libc::SA_RESTART | libc::SA_NODEFER;
            libc::sigaddset(&mut new.sa_mask, libc::SIGUSR1);
            libc::sigaction(libc::SIGUSR2, &new, std::ptr::null_mut());
        }
        let before = action(libc::SIGUSR2);
        // The second call finds the flag set.
        for _ in 0..2 {
            use_alt_stack(libc::SIGUSR2);
            let after = action(libc::SIGUSR2);
            assert_eq!(after.sa_sigaction, before.sa_sigaction);
            assert_eq!(after.sa_flags, before.sa_flags | libc::SA_ONSTACK);
            for signal in [libc::SIGUSR1, libc::SIGTERM] {
                // SAFETY: reads a valid set.
                let masked = unsafe { libc::sigismember(&after.sa_mask, signal) };
                assert_eq!(masked == 1, signal == libc::SIGUSR1);
            }
        }

        // SAFETY: as above.
        unsafe { handle(libc::SIGUSR2, ignore) };
        let handled = action(libc::SIGUSR2);
        assert_eq!(handled.sa_sigaction, before.sa_sigaction);
        let flags = libc::SA_RESTART | libc::SA_ONSTACK | libc::SA_NODEFER | libc::SA_RESETHAND;
        assert_eq!(
            handled.sa_flags & flags,
            libc::SA_RESTART | libc::SA_ONSTACK
        );
    }
}
