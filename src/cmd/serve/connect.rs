//! `GET /llmman/connect`: where another device on the network can reach
//! this daemon, for the pairing QR code (see `pair`). Behind the API key like every route, and it
//! never returns a key: the daemon holds only their digests.

use std::net::{IpAddr, Ipv4Addr, UdpSocket};
use std::sync::OnceLock;

use axum::extract::State;
use axum::Json;
use serde::Serialize;

use super::AppState;

#[derive(Serialize, Debug, PartialEq)]
pub(super) struct Connect {
    /// This machine's hostname, for a client's server list.
    pub(super) name: String,
    /// Base URLs (`scheme://host:port`, no trailing slash) another device
    /// could use; empty when the daemon listens on loopback only, or no
    /// address could be worked out for a wildcard bind.
    pub(super) urls: Vec<String>,
    /// Whether anything but this machine can reach the listener at all.
    reachable: bool,
    /// Whether a caller must present an API key.
    key_required: bool,
    /// Whether this daemon pairs devices (`/llmman/pair`; see `pair`).
    pairing: bool,
}

/// The listener's scheme and port, which port 0 leaves to the bind.
static LISTENER: OnceLock<(&'static str, u16)> = OnceLock::new();

/// Called once the daemon is listening.
pub(super) fn set_listener(tls: bool, port: u16) {
    let _ = LISTENER.set((if tls { "https" } else { "http" }, port));
}

/// What `/llmman/connect` reports; `pair` builds its URI from it too.
pub(super) fn info(state: &AppState) -> Connect {
    let (scheme, port) = LISTENER.get().copied().unwrap_or(("http", 0));
    Connect {
        name: display_name(&hostname()),
        urls: base_urls(scheme, crate::daemon::bind_host(), port, outbound_ipv4),
        reachable: !crate::daemon::reachable_only_locally(),
        key_required: state.0.auth.enforced(),
        pairing: true,
    }
}

pub(super) async fn handle_connect(State(state): State<AppState>) -> Json<Connect> {
    Json(info(&state))
}

/// The URLs a bind on `host` is reached at from elsewhere. A named host
/// or specific address is already one; a wildcard (`0.0.0.0`, `::`) is
/// every interface, so it stands for the address `probe` finds. Called
/// only for a wildcard, so a test can pass its own.
fn base_urls(
    scheme: &str,
    host: &str,
    port: u16,
    probe: impl FnOnce() -> Option<IpAddr>,
) -> Vec<String> {
    if crate::daemon::host_reachable_only_locally(host) {
        return Vec::new();
    }
    let host = match host.parse::<IpAddr>() {
        Ok(ip) if ip.is_unspecified() => match probe().filter(usable) {
            Some(ip) => ip.to_string(),
            None => return Vec::new(),
        },
        _ => host.to_string(),
    };
    vec![format!(
        "{scheme}://{}",
        crate::daemon::format_host_port(&host, port)
    )]
}

/// Whether another device could plausibly connect to `ip`.
fn usable(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !(v4.is_loopback() || v4.is_unspecified() || v4.is_link_local()),
        IpAddr::V6(v6) => !(v6.is_loopback() || v6.is_unspecified()),
    }
}

/// The IPv4 address this machine sends from on its default route. A UDP
/// `connect` only picks the route, so nothing is sent; `192.0.2.1` is
/// TEST-NET-1, never a real host. With a VPN owning the default route
/// this is the tunnel's address, which a client should let be edited.
fn outbound_ipv4() -> Option<IpAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    Some(socket.local_addr().ok()?.ip())
}

#[cfg(unix)]
fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: gethostname(3) writes at most `buf.len()` bytes into `buf`.
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } != 0 {
        return String::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(windows)]
fn hostname() -> String {
    std::env::var("COMPUTERNAME").unwrap_or_default()
}

/// A hostname as a person would name the machine: macOS reports
/// `name.local`, which says nothing a server list needs.
fn display_name(raw: &str) -> String {
    let name = raw.trim();
    let len = name.len();
    match name.get(len.saturating_sub(6)..) {
        Some(suffix) if len > 6 && suffix.eq_ignore_ascii_case(".local") => {
            name[..len - 6].to_string()
        }
        _ => name.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{serve_router, test_inner, test_state};
    use super::super::{auth, AppState};
    use super::*;

    const LAN: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20));

    fn urls(scheme: &str, host: &str, probed: Option<IpAddr>) -> Vec<String> {
        base_urls(scheme, host, 17434, || probed)
    }

    #[test]
    fn a_loopback_bind_has_no_urls_and_is_never_probed() {
        for host in ["127.0.0.1", "::1", "localhost", "LOCALHOST", "127.0.0.2"] {
            let probed = base_urls("http", host, 17434, || panic!("probed for {host}"));
            assert!(probed.is_empty(), "{host}");
        }
    }

    #[test]
    fn a_wildcard_bind_is_the_probed_address() {
        for host in ["0.0.0.0", "::", "0:0:0:0:0:0:0:0"] {
            assert_eq!(
                urls("http", host, Some(LAN)),
                ["http://192.168.1.20:17434"],
                "{host}"
            );
        }
        assert_eq!(
            urls("https", "0.0.0.0", Some(LAN)),
            ["https://192.168.1.20:17434"]
        );
    }

    /// No route, or one that only reaches this machine: no URL rather
    /// than one the phone cannot use.
    #[test]
    fn a_wildcard_bind_without_a_usable_address_has_no_urls() {
        for probed in [
            None,
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED)),
            Some(IpAddr::V4(Ipv4Addr::new(169, 254, 3, 4))),
        ] {
            assert!(urls("http", "0.0.0.0", probed).is_empty(), "{probed:?}");
        }
    }

    #[test]
    fn a_specific_bind_is_its_own_url() {
        let unprobed = |host| base_urls("http", host, 8080, || panic!("probed for {host}"));
        assert_eq!(unprobed("192.168.1.20"), ["http://192.168.1.20:8080"]);
        assert_eq!(unprobed("mybox.lan"), ["http://mybox.lan:8080"]);
        assert_eq!(unprobed("fd00::5"), ["http://[fd00::5]:8080"]);
    }

    #[test]
    fn a_hostname_loses_its_local_suffix() {
        assert_eq!(display_name("pat-mbp.local"), "pat-mbp");
        assert_eq!(display_name(" Studio.LOCAL\n"), "Studio");
        assert_eq!(display_name("spark.lan"), "spark.lan");
        assert_eq!(display_name(".local"), ".local");
        assert_eq!(display_name(""), "");
    }

    #[test]
    fn this_machine_has_a_hostname() {
        assert!(!hostname().trim().is_empty());
    }

    /// The test process binds nothing beyond loopback (`LLMMAN_HOST` is
    /// unset), so the route answers with no URLs, and an open daemon says
    /// no key is needed. The keyed case is in
    /// `a_keyed_daemon_refuses_everything_but_its_own_page_without_the_key`.
    #[tokio::test]
    async fn the_route_reports_this_daemon() {
        let url = serve_router(test_state()).await;
        let r = reqwest::get(format!("{url}/llmman/connect")).await.unwrap();
        assert_eq!(r.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = r.json().await.unwrap();
        assert_eq!(body["name"], display_name(&hostname()));
        assert_eq!(body["key_required"], false);
        assert_eq!(body["pairing"], true);
        let reachable = !crate::daemon::reachable_only_locally();
        assert_eq!(body["reachable"], reachable);
        if !reachable {
            assert_eq!(body["urls"], serde_json::json!([]));
        }
    }

    #[tokio::test]
    async fn a_keyed_daemon_says_a_key_is_required() {
        let mut inner = test_inner(std::env::temp_dir());
        inner.auth = auth::Policy::with_keys(["sk-pairing-test"]);
        let url = serve_router(AppState(std::sync::Arc::new(inner))).await;
        let body: serde_json::Value = reqwest::Client::new()
            .get(format!("{url}/llmman/connect"))
            .bearer_auth("sk-pairing-test")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(body["key_required"], true);
        assert!(!body.to_string().contains("sk-pairing-test"), "{body}");
    }
}
