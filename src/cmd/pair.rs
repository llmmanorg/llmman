use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::Args;
use serde::Deserialize;

#[derive(Args, Debug)]
pub struct PairArgs {
    /// List the paired devices instead
    #[arg(long, conflicts_with = "revoke")]
    pub list: bool,
    /// Revoke a paired device's token, by the id `--list` shows
    #[arg(long, value_name = "ID")]
    pub revoke: Option<String>,
}

#[derive(Deserialize)]
struct Connect {
    name: String,
    urls: Vec<String>,
    reachable: bool,
}

#[derive(Deserialize)]
struct Minted {
    code: String,
    uri: Option<String>,
    expires_at: String,
}

enum Outcome {
    Paired(Device),
    Expired,
    Interrupted,
}

/// The daemon's code lifetime, for a reply with no usable `expires_at`.
const FALLBACK_TTL: Duration = Duration::from_secs(5 * 60);
const TICK: Duration = Duration::from_millis(250);
const POLL: Duration = Duration::from_secs(2);

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Lets Ctrl+C void the code on show instead of killing the command.
#[cfg(unix)]
fn catch_interrupt() {
    extern "C" fn interrupted(_: libc::c_int) {
        INTERRUPTED.store(true, Ordering::SeqCst);
    }
    // SAFETY: the handler only stores to an atomic.
    unsafe { libc::signal(libc::SIGINT, interrupted as *const () as libc::sighandler_t) };
}

#[cfg(not(unix))]
fn catch_interrupt() {}

#[derive(Deserialize)]
struct Devices {
    devices: Vec<Device>,
}

#[derive(Deserialize, Clone)]
struct Device {
    id: String,
    name: String,
    created_at: String,
    last_seen: Option<String>,
}

/// `llmman pair`: a QR code a phone scans to get a device token of its
/// own (see `cmd::serve::pair`), so the daemon's API key never leaves
/// this computer.
pub fn run(args: &PairArgs) -> anyhow::Result<()> {
    crate::daemon::ensure_server("")?;
    if args.list {
        let devices = devices()?;
        if devices.is_empty() {
            println!("No paired devices.");
        }
        for d in devices {
            let seen = d.last_seen.as_deref().unwrap_or("never");
            println!(
                "{}  {}  paired {}, last seen {seen}",
                d.id, d.name, d.created_at
            );
        }
        return Ok(());
    }
    if let Some(id) = &args.revoke {
        return revoke(id);
    }
    let connect: Connect = crate::daemon::get_json("/llmman/connect")
        .context("this llmman serve cannot pair devices (is it an older version?)")?;
    anyhow::ensure!(
        connect.reachable,
        "llmman serve only listens on this computer, so a phone can't reach it. Restart it \
         on your network, with an API key: \
         LLMMAN_HOST=0.0.0.0 LLMMAN_API_KEYS=<a long random key> llmman serve"
    );

    // Before minting, so no code is left outstanding that nobody saw.
    anyhow::ensure!(
        !connect.urls.is_empty(),
        "couldn't work out this computer's network address; set LLMMAN_HOST to the \
         address a phone can reach it at"
    );

    let before: Vec<String> = devices()?.into_iter().map(|d| d.id).collect();
    catch_interrupt();
    let tty = std::io::stdout().is_terminal();
    let mut erase = String::new();
    loop {
        let minted: Minted = post_json("/llmman/pair/codes")?;
        let uri = minted
            .uri
            .clone()
            .context("llmman serve minted a code without an address to pair with")?;
        let block = block(&minted.code, &uri, &connect.name)?;
        let lines = block.matches('\n').count();
        print!("{erase}{block}");
        let left = time_left(&minted.expires_at, chrono::Utc::now());
        match wait(left, &before, tty) {
            Ok(Outcome::Paired(new)) => {
                println!(
                    "Paired {}. `llmman pair --revoke {}` revokes it.",
                    new.name, new.id
                );
                return Ok(());
            }
            Ok(Outcome::Expired) => {
                erase = if tty {
                    format!("\r\x1b[{lines}A\x1b[J")
                } else {
                    "\n".into()
                };
            }
            Ok(Outcome::Interrupted) => {
                void(&minted.code);
                println!("\nStopped; the code no longer works.");
                return Ok(());
            }
            Err(e) => {
                void(&minted.code);
                return Err(e);
            }
        }
    }
}

/// What a phone needs to pair: the QR code, the code to type and the link.
fn block(code: &str, uri: &str, name: &str) -> anyhow::Result<String> {
    Ok(format!(
        "{}\nScan this with the llmman app to pair with {name}, or enter the code by hand:\n\n    {}-{}\n\n  {uri}\n\n",
        qr_text(uri)?,
        &code[..4],
        &code[4..]
    ))
}

/// How long a code has left, or the usual lifetime when `expires_at`
/// does not parse or is not ahead of `now`.
fn time_left(expires_at: &str, now: chrono::DateTime<chrono::Utc>) -> Duration {
    chrono::DateTime::parse_from_rfc3339(expires_at)
        .ok()
        .and_then(|t| (t.with_timezone(&chrono::Utc) - now).to_std().ok())
        .filter(|d| !d.is_zero())
        .unwrap_or(FALLBACK_TTL)
}

fn countdown(left: Duration) -> String {
    let secs = left.as_secs();
    format!(
        "Code works once, expires in {}:{:02}. Ctrl+C to stop.",
        secs / 60,
        secs % 60
    )
}

/// Until a phone pairs, `left` runs out or Ctrl+C. On a terminal the
/// countdown line is rewritten every tick.
fn wait(left: Duration, before: &[String], tty: bool) -> anyhow::Result<Outcome> {
    let end = Instant::now() + left;
    let mut next_poll = Instant::now();
    if !tty {
        println!("{}", countdown(left));
    }
    let clear = |tty: bool| {
        if tty {
            print!("\r\x1b[2K");
        }
    };
    loop {
        let now = Instant::now();
        if INTERRUPTED.load(Ordering::SeqCst) {
            clear(tty);
            return Ok(Outcome::Interrupted);
        }
        if now >= next_poll {
            if let Some(new) = devices()?.into_iter().find(|d| !before.contains(&d.id)) {
                clear(tty);
                return Ok(Outcome::Paired(new));
            }
            next_poll = now + POLL;
        }
        if now >= end {
            clear(tty);
            return Ok(Outcome::Expired);
        }
        if tty {
            print!("\r\x1b[2K{}", countdown(end - now));
            std::io::stdout().flush().ok();
        }
        std::thread::sleep(TICK);
    }
}

/// Best effort: a code already used or expired is gone anyway.
fn void(code: &str) {
    let _ = delete(&format!("/llmman/pair/codes/{code}"));
}

fn devices() -> anyhow::Result<Vec<Device>> {
    Ok(crate::daemon::get_json::<Devices>("/llmman/devices")?.devices)
}

fn revoke(id: &str) -> anyhow::Result<()> {
    delete(&format!("/llmman/devices/{id}"))?;
    println!("Revoked {id}.");
    Ok(())
}

fn delete(path: &str) -> anyhow::Result<()> {
    succeeded(
        path,
        crate::daemon::client()?
            .delete(format!("{}{path}", crate::daemon::server()))
            .send()
            .with_context(|| format!("request {path}"))?,
    )?;
    Ok(())
}

/// `resp` if it succeeded, else the daemon's own message, which is
/// written for a person.
fn succeeded(
    path: &str,
    resp: reqwest::blocking::Response,
) -> anyhow::Result<reqwest::blocking::Response> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let body = resp.text().unwrap_or_default();
    anyhow::bail!(
        "{}",
        crate::daemon::api_error(&body).unwrap_or_else(|| format!("{path}: {body}"))
    )
}

fn post_json<T: serde::de::DeserializeOwned>(path: &str) -> anyhow::Result<T> {
    let resp = crate::daemon::client()?
        .post(format!("{}{path}", crate::daemon::server()))
        .json(&serde_json::json!({}))
        .send()
        .with_context(|| format!("request {path}"))?;
    succeeded(path, resp)?
        .json()
        .with_context(|| format!("parse response from {path}"))
}

/// Two modules per character cell (upper and lower half blocks), dark on
/// light whatever the terminal's colours, with the four-module quiet zone
/// a camera needs.
fn qr_text(text: &str) -> anyhow::Result<String> {
    let code = qrcode::QrCode::with_error_correction_level(text, qrcode::EcLevel::M)
        .context("encoding the QR code")?;
    let width = code.width();
    let colors = code.to_colors();
    let dark = |x: isize, y: isize| {
        x >= 0
            && y >= 0
            && (x as usize) < width
            && (y as usize) < width
            && colors[y as usize * width + x as usize] == qrcode::Color::Dark
    };
    let quiet = 4isize;
    let size = width as isize;
    let mut out = String::new();
    let mut y = -quiet;
    while y < size + quiet {
        // Black on white, set explicitly so a dark terminal still scans.
        out.push_str("\x1b[30;47m");
        for x in -quiet..size + quiet {
            out.push(match (dark(x, y), dark(x, y + 1)) {
                (true, true) => '█',
                (true, false) => '▀',
                (false, true) => '▄',
                (false, false) => ' ',
            });
        }
        out.push_str("\x1b[0m\n");
        y += 2;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_has_the_time_the_daemon_gave_it() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let left = |at: &str| time_left(at, now);
        assert_eq!(left("2026-01-01T00:02:30Z"), Duration::from_secs(150));
        assert_eq!(left("2025-12-31T23:00:00Z"), FALLBACK_TTL, "already past");
        assert_eq!(left("soon"), FALLBACK_TTL, "unparsable");
    }

    #[test]
    fn the_countdown_reads_minutes_and_seconds() {
        assert!(countdown(Duration::from_secs(247)).contains("4:07"));
        assert!(countdown(Duration::from_secs(60)).contains("1:00"));
    }

    #[test]
    fn the_qr_is_square_with_a_quiet_zone() {
        let qr = qr_text("llmman://pair?url=http%3A%2F%2F10.0.0.5%3A17434&code=ABCD2345&name=m")
            .unwrap();
        let rows: Vec<&str> = qr.lines().collect();
        let first = rows[0]
            .trim_start_matches("\x1b[30;47m")
            .trim_end_matches("\x1b[0m");
        assert!(
            first.chars().all(|c| c == ' '),
            "quiet zone on top: {first:?}"
        );
        let width = first.chars().count();
        // Half-height rows: about width / 2 of them.
        assert!(
            rows.len() * 2 >= width && rows.len() * 2 <= width + 2,
            "{} rows, {width} wide",
            rows.len()
        );
    }
}
