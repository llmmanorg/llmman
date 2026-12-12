//! Opt-in end to end runs of llmman-hub against the real tools (docker, the
//! OCI conformance suite, python `huggingface_hub`, skopeo, oras, cosign), by
//! way of packaging/hub-conformance.sh. They need those tools and the network,
//! so they only run with `LLMMAN_HUB_E2E=1`; without it they skip, loudly.
//!
//!   LLMMAN_HUB_E2E=1 cargo test --test hub_e2e -- --nocapture

use std::process::Command;

#[test]
fn external_conformance_matrix() {
    if std::env::var_os("LLMMAN_HUB_E2E").is_none_or(|v| v != "1") {
        eprintln!(
            "SKIPPED external_conformance_matrix: opt-in, set LLMMAN_HUB_E2E=1 \
             (needs docker, python3, and optionally skopeo, oras and cosign; see packaging/hub-conformance.sh)"
        );
        return;
    }
    let work = tempfile::tempdir().unwrap();
    let script =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("packaging/hub-conformance.sh");
    let out = Command::new("bash")
        .arg(&script)
        .arg(work.path())
        .env("LLMMAN", env!("CARGO_BIN_EXE_llmman"))
        .output()
        .expect("run packaging/hub-conformance.sh");
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{text}");
    assert!(
        out.status.success(),
        "the script failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.lines().any(|l| l.starts_with("== conformance matrix")),
        "the script printed no matrix"
    );
    for line in text
        .lines()
        .skip_while(|l| !l.starts_with("== conformance matrix"))
    {
        // One spec of the OCI suite counts referrers and sees the hub's own scan and signature
        // artifacts when scanning and signing are on; every other line must not fail.
        if line.contains("RAN WITH FAILURES") {
            panic!("{line}");
        }
    }
}
