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
}

#[derive(Deserialize)]
struct Devices {
    devices: Vec<Device>,
}

#[derive(Deserialize)]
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
    let minted: Minted = post_json("/llmman/pair/codes")?;
    let uri = minted
        .uri
        .context("llmman serve minted a code without an address to pair with")?;
    print_qr(&uri)?;
    println!("Scan this with the llmman app, or enter the code by hand:");
    println!();
    println!("    {}-{}", &minted.code[..4], &minted.code[4..]);
    println!();
    println!("  {uri}");
    println!();
    println!(
        "The code works once, for 5 minutes. Waiting for a phone to pair with {}…",
        connect.name
    );

    let deadline = Instant::now() + Duration::from_secs(5 * 60);
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_secs(2));
        if let Some(new) = devices()?.into_iter().find(|d| !before.contains(&d.id)) {
            println!(
                "Paired {}. `llmman pair --revoke {}` revokes it.",
                new.name, new.id
            );
            return Ok(());
        }
    }
    anyhow::bail!("the code expired before a phone used it; run `llmman pair` again")
}

fn devices() -> anyhow::Result<Vec<Device>> {
    Ok(crate::daemon::get_json::<Devices>("/llmman/devices")?.devices)
}

fn revoke(id: &str) -> anyhow::Result<()> {
    let path = format!("/llmman/devices/{id}");
    succeeded(
        &path,
        crate::daemon::client()?
            .delete(format!("{}{path}", crate::daemon::server()))
            .send()
            .with_context(|| format!("request {path}"))?,
    )?;
    println!("Revoked {id}.");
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
fn print_qr(text: &str) -> anyhow::Result<()> {
    println!("{}", qr_text(text)?);
    Ok(())
}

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
