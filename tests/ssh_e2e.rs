//! Opt-in run of the ssh transfer against a real sshd, by way of
//! packaging/ssh-e2e.sh. It needs an ssh target, so it only runs with
//! `LLMMAN_SSH_E2E=1` (and `LLMMAN_E2E_TARGET=user@host`, or a target the
//! script can start itself); without it the test skips, loudly.
//!
//!   LLMMAN_SSH_E2E=1 LLMMAN_E2E_TARGET=me@localhost cargo test --test ssh_e2e -- --nocapture

use std::process::Command;

#[test]
fn real_sshd_round_trip() {
    if std::env::var_os("LLMMAN_SSH_E2E").is_none_or(|v| v != "1") {
        eprintln!(
            "SKIPPED real_sshd_round_trip: opt-in, set LLMMAN_SSH_E2E=1 and LLMMAN_E2E_TARGET=user@host \
             (a machine you can ssh to, with llmman on its non-interactive PATH); see packaging/ssh-e2e.sh"
        );
        return;
    }
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("packaging/ssh-e2e.sh");
    let out = Command::new("bash")
        .arg(&script)
        .env("LLMMAN", env!("CARGO_BIN_EXE_llmman"))
        .output()
        .expect("run packaging/ssh-e2e.sh");
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "packaging/ssh-e2e.sh failed");
}
