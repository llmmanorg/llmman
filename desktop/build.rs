//! Downloads the manatee mark into OUT_DIR, pinned by sha256: no binaries live
//! in git.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::sleep;
use std::time::Duration;
use std::{env, fs};

use sha2::{Digest, Sha256};

const BASE: &str = "https://github.com/llmmanorg/llmman/releases/download/docs-assets/";

/// (release asset, sha256)
const MARK: (&str, &str) = (
    "llmman-mark.png",
    "c6036711a349dc8f8b2b4405be90b342b477dbcf4a7d95eb7d05b42702a241d5",
);

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fetch(MARK.0, MARK.1, &out_dir);
}

/// Fails the build on a download error or a hash mismatch: a tray icon that
/// is blank or wrong is worse than no build. `curl` is on every target, but
/// `--retry` skips dropped connections and `--retry-all-errors` needs curl
/// 7.71 (RHEL 8 has 7.61), so the retry is here.
fn fetch(asset: &str, sha256: &str, out_dir: &Path) {
    let dst = out_dir.join(asset);
    let hash_ok = |bytes: &[u8]| hex::encode(Sha256::digest(bytes)) == sha256;
    if fs::read(&dst).is_ok_and(|b| hash_ok(&b)) {
        return;
    }
    let url = format!("{BASE}{asset}");
    let tmp = dst.with_extension("part");
    let fetched = [0, 1, 2, 4].into_iter().any(|delay| {
        sleep(Duration::from_secs(delay));
        Command::new("curl")
            .args(["-fsSL", "--max-time", "60", "-o"])
            .arg(&tmp)
            .arg(&url)
            .status()
            .is_ok_and(|s| s.success())
    });
    let bytes = fetched.then(|| fs::read(&tmp).ok()).flatten();
    let _ = fs::remove_file(&tmp);
    let Some(bytes) = bytes else {
        panic!("could not download {url}; llmman-desktop's build needs network access and curl");
    };
    assert!(
        hash_ok(&bytes),
        "{url} does not match the sha256 pinned in desktop/build.rs ({sha256}); update the pin if it changed on purpose"
    );
    fs::write(&dst, bytes).unwrap_or_else(|e| panic!("write {}: {e}", dst.display()));
}
