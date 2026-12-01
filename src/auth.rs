//! API keys and TLS trust for talking to `llmman serve` — the client
//! half; enforcement is `cmd::serve::auth`.
//!
//! - `LLMMAN_API_KEYS` / `[auth] api_keys`: what the daemon requires
//!   ([`server_keys`]).
//! - `LLMMAN_API_KEY`: what this process presents ([`client_key`]);
//!   defaults to the first server key, since a CLI and the daemon it
//!   manages usually read the same file.
//! - `LLMMAN_PEER_API_KEY` / `[aggregation] api_key`: what the daemon
//!   presents to peers ([`peer_key`]); defaults to [`client_key`].
//! - `LLMMAN_TLS_CA`: a PEM bundle trusted alongside the bundled Mozilla
//!   roots and the OS store ([`tls_ca`]). The OS store (the macOS
//!   Keychain, `SSL_CERT_FILE`/`SSL_CERT_DIR`, the distro bundle) is what a
//!   TLS-intercepting proxy such as Zscaler installs its root into.

use anyhow::Context;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};

/// `LLMMAN_AUTH=off`: serve without keys even off loopback.
pub fn disabled_by_env() -> bool {
    std::env::var("LLMMAN_AUTH").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// The keys `llmman serve` accepts. Empty means the daemon is open.
pub fn server_keys() -> Vec<String> {
    crate::config::auth_api_keys()
}

/// The key this process sends to the daemon, if any. The server-key
/// default is skipped under `LLMMAN_AUTH=off`: an open daemon would not
/// strip it, and could relay it to a provider as the caller's own.
pub fn client_key() -> Option<String> {
    std::env::var("LLMMAN_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .or_else(|| (!disabled_by_env()).then(|| server_keys().into_iter().next())?)
}

/// The key the daemon sends to its peers, if any.
pub fn peer_key() -> Option<String> {
    crate::config::peer_api_key().or_else(client_key)
}

/// `Authorization: Bearer <key>`, sensitive so `Debug` cannot print it.
pub fn bearer(key: &str) -> anyhow::Result<HeaderValue> {
    let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
        .context("API key is not a valid HTTP header value")?;
    value.set_sensitive(true);
    Ok(value)
}

/// A daemon client's default headers: the bearer, when there is a key.
/// Warns once when it would cross the network in cleartext, as
/// `ProviderDetail::client_key` does for a provider key.
pub fn client_headers() -> anyhow::Result<HeaderMap> {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let mut headers = HeaderMap::new();
    if let Some(key) = client_key() {
        if !crate::daemon::connects_securely() {
            WARNED.call_once(|| {
                eprintln!(
                    "[llmman] warning: the API key for llmman serve goes to {} over plain http",
                    crate::daemon::server()
                );
            });
        }
        headers.insert(AUTHORIZATION, bearer(&key)?);
    }
    Ok(headers)
}

/// The extra roots `LLMMAN_TLS_CA` names, as `parse` reads them from the
/// PEM bundle; empty when unset.
fn read_tls_ca<T>(parse: impl FnOnce(&[u8]) -> anyhow::Result<Vec<T>>) -> anyhow::Result<Vec<T>> {
    let Some(path) = std::env::var_os("LLMMAN_TLS_CA").filter(|p| !p.is_empty()) else {
        return Ok(Vec::new());
    };
    let pem = std::fs::read(&path)
        .with_context(|| format!("LLMMAN_TLS_CA: read {}", path.to_string_lossy()))?;
    parse(&pem).with_context(|| format!("LLMMAN_TLS_CA: parse {}", path.to_string_lossy()))
}

/// [`read_tls_ca`] for reqwest.
pub fn tls_ca() -> anyhow::Result<Vec<reqwest::Certificate>> {
    read_tls_ca(|pem| Ok(reqwest::Certificate::from_pem_bundle(pem)?))
}

/// [`read_tls_ca`] for rustls, for a connection reqwest does not make.
pub fn tls_ca_der() -> anyhow::Result<Vec<rustls::pki_types::CertificateDer<'static>>> {
    use rustls::pki_types::{pem::PemObject, CertificateDer};
    read_tls_ca(|pem| Ok(CertificateDer::pem_slice_iter(pem).collect::<Result<_, _>>()?))
}

/// Whether the environment replaces the OS trust store. A client that must
/// not take its trust from the environment turns the OS store off when
/// this holds.
pub fn os_store_overridden_by_env() -> bool {
    os_store_overridden_by(|var| std::env::var_os(var))
}

/// [`os_store_overridden_by_env`] over `env`, by rustls-native-certs'
/// own rule (and so reqwest's `rustls-tls-native-roots`'): a set
/// `SSL_CERT_FILE`, even empty, or an `SSL_CERT_DIR` naming at least one
/// non-empty path is read in place of the platform's store; an
/// `SSL_CERT_DIR` of only empty entries is ignored.
fn os_store_overridden_by(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    env("SSL_CERT_FILE").is_some()
        || env("SSL_CERT_DIR")
            .is_some_and(|dirs| std::env::split_paths(&dirs).any(|p| !p.as_os_str().is_empty()))
}

/// Every root an outbound rustls connection trusts, for one reqwest does
/// not make: the bundled Mozilla roots and the OS store, as reqwest's own
/// `rustls-tls` + `rustls-tls-native-roots` features load them, plus
/// [`tls_ca`]'s. An OS certificate that fails to load or parse is skipped,
/// as reqwest skips it.
pub fn root_store() -> anyhow::Result<rustls::RootCertStore> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
    for cert in tls_ca_der()? {
        roots.add(cert)?;
    }
    Ok(roots)
}

/// An async client trusting [`tls_ca`]'s roots on top of the bundled and
/// OS ones, for every outbound connection the daemon or CLI makes.
pub fn trusted_client() -> anyhow::Result<reqwest::ClientBuilder> {
    let mut builder = reqwest::Client::builder();
    for cert in tls_ca()? {
        builder = builder.add_root_certificate(cert);
    }
    Ok(builder)
}

/// The blocking twin of [`trusted_client`].
pub fn trusted_blocking_client() -> anyhow::Result<reqwest::blocking::ClientBuilder> {
    let mut builder = reqwest::blocking::Client::builder();
    for cert in tls_ca()? {
        builder = builder.add_root_certificate(cert);
    }
    Ok(builder)
}

/// Fills `buf` from the OS's random source.
pub fn fill_random(buf: &mut [u8]) -> anyhow::Result<()> {
    getrandom::fill(buf).map_err(|e| anyhow::anyhow!("no randomness: {e}"))
}

/// `n` random bytes, hex-encoded.
pub fn random_hex(n: usize) -> anyhow::Result<String> {
    let mut bytes = vec![0u8; n];
    fill_random(&mut bytes)?;
    Ok(hex::encode(bytes))
}

/// The WebSocket subprotocol a browser presents its key in, since it
/// cannot set `Authorization` on an upgrade: `llmman.bearer.` plus the
/// key base64url-encoded unpadded, as `kubectl exec` does. The server
/// echoes it back.
pub const WS_PROTOCOL_PREFIX: &str = "llmman.bearer.";

/// The subprotocol carrying `key`.
pub fn ws_protocol(key: &str) -> String {
    use base64::Engine as _;
    format!(
        "{WS_PROTOCOL_PREFIX}{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key)
    )
}

/// The key inside a subprotocol [`ws_protocol`] built, if it is one.
pub fn ws_protocol_key(protocol: &str) -> Option<String> {
    use base64::Engine as _;
    let encoded = protocol.trim().strip_prefix(WS_PROTOCOL_PREFIX)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded)
        .ok()?;
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn random_hex_is_n_fresh_bytes_of_lowercase_hex() {
        let (a, b) = (random_hex(16).unwrap(), random_hex(16).unwrap());
        assert_eq!(a.len(), 32);
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(a, b);
    }

    #[test]
    fn the_ws_protocol_round_trips_any_key() {
        for key in ["abc", "sk-with/slashes+and=padding", "spaces are fine", ""] {
            let protocol = ws_protocol(key);
            assert!(protocol.starts_with(WS_PROTOCOL_PREFIX));
            // RFC 6455 subprotocol names are tokens: no separators.
            assert!(protocol
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)));
            assert_eq!(ws_protocol_key(&protocol).as_deref(), Some(key));
        }
        assert_eq!(ws_protocol_key("chat"), None);
        assert_eq!(ws_protocol_key("llmman.bearer.%%%"), None);
    }

    #[test]
    fn the_os_store_is_overridden_exactly_when_rustls_native_certs_would_substitute_it() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let cases: &[(&[(&str, &str)], bool)] = &[
            (&[], false),
            (&[("SSL_CERT_FILE", "/etc/ca.pem")], true),
            (&[("SSL_CERT_FILE", "")], true),
            (&[("SSL_CERT_DIR", "/etc/certs")], true),
            (&[("SSL_CERT_DIR", "")], false),
            (&[("SSL_CERT_DIR", sep)], false),
            (&[("SSL_CERT_DIR", &format!("{sep}/etc/certs"))], true),
            (&[("SSL_CERT_FILE", ""), ("SSL_CERT_DIR", "")], true),
            (&[("UNRELATED", "/etc/ca.pem")], false),
        ];
        for (vars, overridden) in cases {
            let env = |name: &str| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| std::ffi::OsString::from(v))
            };
            assert_eq!(os_store_overridden_by(env), *overridden, "{vars:?}");
        }
    }

    /// A self-signed CA's PEM and the key it signs with.
    pub(crate) fn test_ca(name: &str) -> (String, rcgen::Issuer<'static, rcgen::KeyPair>) {
        let key = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, name);
        let pem = params.self_signed(&key).unwrap().pem();
        (pem, rcgen::Issuer::new(params, key))
    }

    /// An HTTPS server on loopback whose `localhost` certificate `ca`
    /// signs, as a TLS-intercepting proxy re-signs every site; returns
    /// its port. It answers each connection's first read with `200 ok`.
    pub(crate) fn serve_signed_by(ca: &rcgen::Issuer<'_, rcgen::KeyPair>) -> u16 {
        use std::io::{Read, Write};
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(vec!["localhost".to_string()])
            .unwrap()
            .signed_by(&key, ca)
            .unwrap();
        let key = rustls::pki_types::PrivateKeyDer::try_from(key.serialize_der()).unwrap();
        let config = std::sync::Arc::new(
            rustls::ServerConfig::builder_with_provider(std::sync::Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.der().clone()], key)
            .unwrap(),
        );
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                let config = config.clone();
                std::thread::spawn(move || {
                    let conn = rustls::ServerConnection::new(config).unwrap();
                    let mut tls = rustls::StreamOwned::new(conn, tcp);
                    if tls.read(&mut [0; 4096]).is_ok() {
                        let _ = tls.write_all(
                            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                        );
                        tls.conn.send_close_notify();
                        let _ = tls.flush();
                    }
                });
            }
        });
        port
    }

    /// Runs the `#[ignore]`d test `child` (its path below the crate) in a
    /// fresh process whose OS store is `store` alone, via `SSL_CERT_FILE`,
    /// with `LLMMAN_TEST_TLS_PORT` and `LLMMAN_TEST_TLS_TRUSTED` set for it,
    /// and asserts it ran and passed. A child process, since the
    /// environment is process-wide.
    pub(crate) fn run_child_with_os_store(child: &str, store: &str, port: u16, trusted: bool) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), store).unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", child, "--nocapture"])
            .env("SSL_CERT_FILE", file.path())
            .env_remove("SSL_CERT_DIR")
            .env_remove("LLMMAN_TLS_CA")
            .env("LLMMAN_TEST_TLS_PORT", port.to_string())
            .env("LLMMAN_TEST_TLS_TRUSTED", if trusted { "1" } else { "0" })
            .output()
            .unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{child}, trusted={trusted}\n{stdout}\n{stderr}"
        );
    }

    /// A root that only the OS store holds — where Zscaler and its kind
    /// install theirs — is trusted by reqwest's clients and by
    /// [`root_store`]; a server signed by a CA it does not hold is not.
    /// `SSL_CERT_FILE` stands in for the OS store (rustls-native-certs
    /// reads it in place of the platform's on every OS).
    #[test]
    fn a_root_only_in_the_os_store_is_trusted() {
        let (intercepting_pem, intercepting) = test_ca("llmman test intercepting CA");
        let (unrelated_pem, _) = test_ca("llmman test unrelated CA");
        let port = serve_signed_by(&intercepting);
        let child = format!(
            "{}::os_store_child",
            module_path!().split_once("::").unwrap().1
        );
        for (store, trusted) in [(intercepting_pem, true), (unrelated_pem, false)] {
            run_child_with_os_store(&child, &store, port, trusted);
        }
    }

    #[test]
    #[ignore = "run by a_root_only_in_the_os_store_is_trusted"]
    fn os_store_child() {
        let Ok(port) = std::env::var("LLMMAN_TEST_TLS_PORT") else {
            return;
        };
        let port: u16 = port.parse().unwrap();
        let trusted = std::env::var("LLMMAN_TEST_TLS_TRUSTED").unwrap() == "1";

        let got = trusted_blocking_client()
            .unwrap()
            .no_proxy()
            .resolve("localhost", ([127, 0, 0, 1], port).into())
            .build()
            .unwrap()
            .get(format!("https://localhost:{port}/"))
            .send()
            .and_then(|r| r.error_for_status()?.text());
        match (&got, trusted) {
            (Ok(body), true) => assert_eq!(body, "ok"),
            (Err(_), false) => {}
            _ => panic!("reqwest, trusted={trusted}: {got:?}"),
        }

        let config = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(root_store().unwrap())
        .with_no_client_auth();
        let mut conn = rustls::ClientConnection::new(
            std::sync::Arc::new(config),
            "localhost".try_into().unwrap(),
        )
        .unwrap();
        let mut tcp = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let handshake = conn.complete_io(&mut tcp);
        assert_eq!(handshake.is_ok(), trusted, "root_store: {handshake:?}");
    }

    #[test]
    fn a_bearer_header_is_sensitive() {
        let value = bearer("k").unwrap();
        assert!(value.is_sensitive());
        assert_eq!(value.to_str().unwrap(), "Bearer k");
        assert!(bearer("line\nbreak").is_err());
    }
}
