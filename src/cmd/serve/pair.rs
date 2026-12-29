//! Device pairing: a phone (or any client) trades a one-time code for a
//! token of its own, instead of carrying the daemon's API key.
//!
//! - `POST /llmman/pair/codes` (operator): a code, valid [`CODE_TTL`],
//!   single use, held in memory only, so a restart voids it.
//!   `DELETE /llmman/pair/codes/{code}` (operator) voids one early.
//! - `POST /llmman/pair {code, device_name}` (no credential): the token,
//!   shown once. Only its SHA-256 is kept, in `devices-<host>-<port>.json`
//!   in llmman's data directory: one file per listener, as the shell's
//!   token, so two daemons never write over each other's devices.
//! - `GET /llmman/devices`, `DELETE /llmman/devices/{id}` (operator).
//!
//! A device token opens everything an API key does except these
//! operator routes; see `auth::require_key`. Anyone on the network can
//! guess at codes, so [`MAX_FAILURES`] wrong ones void every code and
//! refuse redemption for [`LOCKOUT`]: a stranger can make the operator
//! mint a new code, but cannot guess one.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use anyhow::Context;
use axum::extract::{Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Extension;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::apierror::{Checked, Json};
use super::auth::Caller;
use super::{AppError, AppState};

pub(super) const CODE_TTL: Duration = Duration::from_secs(5 * 60);
const MAX_CODES: usize = 5;
const MAX_FAILURES: usize = 10;
const FAILURE_WINDOW: Duration = Duration::from_secs(5 * 60);
const LOCKOUT: Duration = Duration::from_secs(5 * 60);
const LAST_SEEN_FLUSH: Duration = Duration::from_secs(60);
pub(super) const NAME_MAX: usize = 64;
/// Crockford's base32: no I, L, O or U to misread.
const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const TOKEN_PREFIX: &str = "llmd_";

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Device {
    id: String,
    name: String,
    /// Hex SHA-256 of the token; the token itself is never stored.
    digest: String,
    created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_seen: Option<String>,
}

struct Code {
    code: String,
    expires: Instant,
}

#[derive(Default)]
struct State_ {
    devices: Vec<Device>,
    codes: Vec<Code>,
    failures: VecDeque<Instant>,
    locked_until: Option<Instant>,
    flushed: Option<Instant>,
}

/// Paired devices and outstanding codes. `path: None` keeps everything
/// in memory (tests).
pub(super) struct Devices {
    path: Option<PathBuf>,
    state: Mutex<State_>,
}

#[derive(Debug)]
pub(super) enum MintError {
    LockedOut,
    Random(anyhow::Error),
}

#[derive(Debug, PartialEq)]
pub(super) enum RedeemError {
    Invalid,
    Expired,
    LockedOut,
    /// The code was right, but no token could be made or saved.
    Failed,
}

impl Devices {
    #[cfg(test)]
    pub(super) fn in_memory() -> Self {
        Self {
            path: None,
            state: Mutex::default(),
        }
    }

    /// Reads `path` if it exists; a missing file is no devices.
    pub(super) fn load(path: PathBuf) -> anyhow::Result<Self> {
        let devices = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing {}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        Ok(Self {
            path: Some(path),
            state: Mutex::new(State_ {
                devices,
                ..Default::default()
            }),
        })
    }

    /// `devices-<host>-<port>.json` in llmman's data directory, by the
    /// shell's token: only the daemon on `bind_addr` reads or writes it.
    pub(super) fn path_for(bind_addr: &str) -> anyhow::Result<PathBuf> {
        Ok(crate::data_root()?.join(format!(
            "devices-{}.json",
            crate::daemon::file_safe_addr(bind_addr)
        )))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State_> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.lock().devices.is_empty()
    }

    /// A fresh code, or `LockedOut` while redemption is refused. The
    /// oldest outstanding code makes room past [`MAX_CODES`].
    pub(super) fn mint(&self) -> Result<(String, SystemTime), MintError> {
        let mut s = self.lock();
        let now = Instant::now();
        if s.locked_until.is_some_and(|t| now < t) {
            return Err(MintError::LockedOut);
        }
        s.codes.retain(|c| c.expires > now);
        // Unique among those outstanding, so a redeem takes the only one.
        let code = loop {
            let code = random_code().map_err(MintError::Random)?;
            if s.codes.iter().all(|c| c.code != code) {
                break code;
            }
        };
        if s.codes.len() >= MAX_CODES {
            s.codes.remove(0);
        }
        s.codes.push(Code {
            code: code.clone(),
            expires: now + CODE_TTL,
        });
        Ok((code, SystemTime::now() + CODE_TTL))
    }

    /// Voids an outstanding code; whether there was one.
    pub(super) fn void(&self, code: &str) -> bool {
        let wanted = super::auth::digest(&normalize_code(code));
        let mut s = self.lock();
        let before = s.codes.len();
        s.codes
            .retain(|c| !super::auth::digests_match(&super::auth::digest(&c.code), &wanted));
        s.codes.len() != before
    }

    /// Trades a code for a new device's `(token, id)`.
    pub(super) fn redeem(&self, code: &str, name: &str) -> Result<(String, String), RedeemError> {
        let mut s = self.lock();
        let now = Instant::now();
        if s.locked_until.is_some_and(|t| now < t) {
            return Err(RedeemError::LockedOut);
        }
        let wanted = super::auth::digest(&normalize_code(code));
        // Every code compared in full, as auth::Policy::accepts does.
        let hit = s.codes.iter().enumerate().fold(None, |found, (i, c)| {
            if super::auth::digests_match(&super::auth::digest(&c.code), &wanted) {
                Some(i)
            } else {
                found
            }
        });
        let Some(i) = hit else {
            while s
                .failures
                .front()
                .is_some_and(|t| now - *t > FAILURE_WINDOW)
            {
                s.failures.pop_front();
            }
            s.failures.push_back(now);
            if s.failures.len() >= MAX_FAILURES {
                s.codes.clear();
                s.failures.clear();
                s.locked_until = Some(now + LOCKOUT);
                return Err(RedeemError::LockedOut);
            }
            return Err(RedeemError::Invalid);
        };
        if s.codes[i].expires <= now {
            s.codes.remove(i);
            return Err(RedeemError::Expired);
        }
        // The code stays until the device is issued, so a failure here
        // leaves it for the phone to retry.
        let issued = crate::logins::pkce::random_token(32).and_then(|token| {
            Ok((
                format!("{TOKEN_PREFIX}{token}"),
                crate::auth::random_hex(6)?,
            ))
        });
        let (token, id) = match issued {
            Ok(issued) => issued,
            Err(e) => {
                eprintln!("[llmman] pairing failed: {e:#}");
                return Err(RedeemError::Failed);
            }
        };
        s.devices.push(Device {
            id: id.clone(),
            name: clean_name(name),
            digest: hex::encode(Sha256::digest(token.as_bytes())),
            created_at: super::now_rfc3339(),
            last_seen: None,
        });
        // Not saved, not issued: a token the daemon forgets on restart
        // would fail with no explanation.
        if let Err(e) = save(self.path.as_deref(), &s.devices) {
            s.devices.pop();
            eprintln!("[llmman] pairing failed: {e:#}");
            return Err(RedeemError::Failed);
        }
        s.codes.remove(i);
        Ok((token, id))
    }

    /// The id of the device `key` belongs to, noting it as seen.
    pub(super) fn device_for(&self, key: &str) -> Option<String> {
        let key = key.trim();
        if !key.starts_with(TOKEN_PREFIX) {
            return None;
        }
        let digest = hex::encode(Sha256::digest(key.as_bytes()));
        let mut s = self.lock();
        let i = s.devices.iter().position(|d| d.digest == digest)?;
        s.devices[i].last_seen = Some(super::now_rfc3339());
        let now = Instant::now();
        if s.flushed.is_none_or(|t| now - t > LAST_SEEN_FLUSH) {
            s.flushed = Some(now);
            let _ = save(self.path.as_deref(), &s.devices);
        }
        Some(s.devices[i].id.clone())
    }

    fn list(&self) -> Vec<serde_json::Value> {
        self.lock()
            .devices
            .iter()
            .map(|d| {
                serde_json::json!({
                    "id": d.id,
                    "name": d.name,
                    "created_at": d.created_at,
                    "last_seen": d.last_seen,
                })
            })
            .collect()
    }

    fn revoke(&self, id: &str) -> anyhow::Result<bool> {
        let mut s = self.lock();
        let before = s.devices.len();
        let kept: Vec<Device> = s.devices.iter().filter(|d| d.id != id).cloned().collect();
        if kept.len() == before {
            return Ok(false);
        }
        save(self.path.as_deref(), &kept)?;
        s.devices = kept;
        Ok(true)
    }
}

/// Owner-only, and atomic: a crash never leaves half a file.
fn save(path: Option<&Path>, devices: &[Device]) -> anyhow::Result<()> {
    let Some(path) = path else { return Ok(()) };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    crate::fsutil::write_private(path, &serde_json::to_vec_pretty(devices)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Eight characters, 40 bits.
fn random_code() -> anyhow::Result<String> {
    let mut b = [0u8; 8];
    crate::auth::fill_random(&mut b[3..])?;
    let bits = u64::from_be_bytes(b);
    Ok((0..8)
        .rev()
        .map(|i| ALPHABET[((bits >> (i * 5)) & 31) as usize] as char)
        .collect())
}

/// As a person types it: any case, with dashes or spaces, and Crockford's
/// look-alikes (I and L for 1, O for 0).
pub(super) fn normalize_code(code: &str) -> String {
    code.chars()
        .filter(|c| !matches!(c, '-' | ' '))
        .map(|c| match c.to_ascii_uppercase() {
            'I' | 'L' => '1',
            'O' => '0',
            c => c,
        })
        .collect()
}

/// What the web UI and CLI show: trimmed, no control characters, at
/// most [`NAME_MAX`] characters.
pub(super) fn clean_name(name: &str) -> String {
    let name: String = name
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let name: String = name.chars().take(NAME_MAX).collect();
    if name.is_empty() {
        "Unnamed device".to_string()
    } else {
        name
    }
}

/// `llmman://pair?url=…&code=…&name=…`, each value percent-encoded.
pub(super) fn pair_uri(url: &str, code: &str, name: &str) -> String {
    // encodeURIComponent's set, so the web UI and CLI build the same URI.
    let enc = |s: &str| {
        s.bytes()
            .map(|b| match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' => (b as char).to_string(),
                b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')' => {
                    (b as char).to_string()
                }
                _ => format!("%{b:02X}"),
            })
            .collect::<String>()
    };
    format!(
        "llmman://pair?url={}&code={}&name={}",
        enc(url),
        enc(code),
        enc(name)
    )
}

fn operator_only(caller: &Caller) -> Result<(), AppError> {
    match caller {
        Caller::Operator => Ok(()),
        Caller::Device(_) => Err(AppError::status(
            StatusCode::FORBIDDEN,
            "a paired device cannot manage pairing; use the daemon's API key",
        )),
    }
}

fn locked_out() -> AppError {
    AppError::status(
        StatusCode::TOO_MANY_REQUESTS,
        "too many wrong pairing codes; pairing is paused for a few minutes, then mint a new code",
    )
}

pub(super) async fn handle_mint(
    State(state): State<AppState>,
    Extension(caller): Extension<Caller>,
) -> Result<Response, AppError> {
    operator_only(&caller)?;
    let (code, expires) = state.0.devices.mint().map_err(|e| match e {
        MintError::LockedOut => locked_out(),
        MintError::Random(e) => e.into(),
    })?;
    let info = super::connect::info(&state);
    let url = info.urls.first().cloned();
    let uri = url.as_deref().map(|u| pair_uri(u, &code, &info.name));
    let expires_at = chrono::DateTime::<chrono::Utc>::from(expires).to_rfc3339();
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "code": code,
            "expires_at": expires_at,
            "expires_in": CODE_TTL.as_secs(),
            "url": url,
            "name": info.name,
            "uri": uri,
        })),
    )
        .into_response())
}

pub(super) async fn handle_void(
    State(state): State<AppState>,
    Extension(caller): Extension<Caller>,
    Checked(UrlPath(code)): Checked<UrlPath<String>>,
) -> Result<Response, AppError> {
    operator_only(&caller)?;
    if state.0.devices.void(&code) {
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Err(AppError::status(
            StatusCode::NOT_FOUND,
            "no outstanding pairing code",
        ))
    }
}

#[derive(Deserialize)]
pub(super) struct RedeemRequest {
    #[serde(default)]
    code: String,
    #[serde(default)]
    device_name: String,
}

pub(super) async fn handle_redeem(
    State(state): State<AppState>,
    Json(req): Json<RedeemRequest>,
) -> Result<Response, AppError> {
    match state.0.devices.redeem(&req.code, &req.device_name) {
        Ok((token, id)) => {
            eprintln!(
                "[llmman] paired device {id} ({})",
                clean_name(&req.device_name)
            );
            Ok((
                StatusCode::CREATED,
                Json(serde_json::json!({"token": token, "device_id": id})),
            )
                .into_response())
        }
        Err(RedeemError::Invalid) => Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "that pairing code is not valid",
        )),
        Err(RedeemError::Expired) => Err(AppError::status(
            StatusCode::GONE,
            "that pairing code has expired; mint a new one",
        )),
        Err(RedeemError::LockedOut) => Err(locked_out()),
        Err(RedeemError::Failed) => Err(AppError::status(
            StatusCode::INTERNAL_SERVER_ERROR,
            "llmman serve could not save the paired device; see its log",
        )),
    }
}

pub(super) async fn handle_list(
    State(state): State<AppState>,
    Extension(caller): Extension<Caller>,
) -> Result<Json<serde_json::Value>, AppError> {
    operator_only(&caller)?;
    Ok(Json(serde_json::json!({"devices": state.0.devices.list()})))
}

pub(super) async fn handle_revoke(
    State(state): State<AppState>,
    Extension(caller): Extension<Caller>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
) -> Result<Response, AppError> {
    operator_only(&caller)?;
    if state.0.devices.revoke(&id)? {
        eprintln!("[llmman] revoked device {id}");
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("no paired device {id}"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_is_eight_unambiguous_characters() {
        for _ in 0..200 {
            let c = random_code().unwrap();
            assert_eq!(c.len(), 8, "{c}");
            assert!(c.bytes().all(|b| ALPHABET.contains(&b)), "{c}");
        }
    }

    #[test]
    fn a_typed_code_is_normalized() {
        assert_eq!(normalize_code("abcd-efgh"), "ABCDEFGH");
        assert_eq!(normalize_code(" 0o1l I "), "00111");
    }

    #[test]
    fn a_device_name_is_trimmed_cleaned_and_capped() {
        assert_eq!(clean_name("  Pat's\tiPhone\n "), "Pat's iPhone");
        assert_eq!(clean_name("a\u{0}b\u{1b}[31mc"), "a b [31mc");
        assert_eq!(clean_name(""), "Unnamed device");
        assert_eq!(clean_name(&"é".repeat(100)).chars().count(), NAME_MAX);
    }

    #[test]
    fn the_uri_encodes_every_value() {
        assert_eq!(
            pair_uri("http://10.0.0.5:17434", "ABCD2345", "Pat's Mac"),
            "llmman://pair?url=http%3A%2F%2F10.0.0.5%3A17434&code=ABCD2345&name=Pat's%20Mac"
        );
    }

    #[test]
    fn a_code_pairs_once_and_its_token_is_recognized() {
        let d = Devices::in_memory();
        let (code, _) = d.mint().unwrap();
        let (token, id) = d.redeem(&code.to_lowercase(), "phone").unwrap();
        assert!(token.starts_with(TOKEN_PREFIX));
        assert_eq!(d.device_for(&token), Some(id.clone()));
        assert_eq!(d.device_for(" wrong "), None);
        assert_eq!(
            d.redeem(&code, "again"),
            Err(RedeemError::Invalid),
            "single use"
        );
        assert!(d.revoke(&id).unwrap());
        assert_eq!(d.device_for(&token), None, "revoked");
        assert!(!d.revoke(&id).unwrap());
    }

    #[test]
    fn a_device_that_cannot_be_saved_leaves_its_code() {
        let dir =
            std::env::temp_dir().join(format!("llmman-devices-unsaved-{}", std::process::id()));
        let d = Devices::load(dir.join("devices.json")).unwrap();
        // Its directory is a file, so the save fails.
        std::fs::write(&dir, "").unwrap();
        let (code, _) = d.mint().unwrap();
        assert_eq!(d.redeem(&code, "p"), Err(RedeemError::Failed));
        assert!(d.is_empty());
        assert_eq!(d.lock().codes.len(), 1, "the phone can retry");
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn an_expired_code_is_gone() {
        let d = Devices::in_memory();
        let (code, _) = d.mint().unwrap();
        d.lock().codes[0].expires = Instant::now() - Duration::from_secs(1);
        assert_eq!(d.redeem(&code, "p"), Err(RedeemError::Expired));
    }

    #[test]
    fn a_voided_code_no_longer_pairs() {
        let d = Devices::in_memory();
        let (code, _) = d.mint().unwrap();
        let (other, _) = d.mint().unwrap();
        assert!(d.void(&code.to_lowercase()));
        assert!(!d.void(&code), "already gone");
        assert!(matches!(
            d.redeem(&code, "phone"),
            Err(RedeemError::Invalid)
        ));
        assert!(d.redeem(&other, "phone").is_ok(), "the other is untouched");
    }

    #[test]
    fn at_most_five_codes_are_outstanding() {
        let d = Devices::in_memory();
        let first = d.mint().unwrap().0;
        for _ in 0..MAX_CODES {
            d.mint().unwrap();
        }
        assert_eq!(d.lock().codes.len(), MAX_CODES);
        assert_eq!(d.redeem(&first, "p"), Err(RedeemError::Invalid));
    }

    #[test]
    fn ten_wrong_codes_void_every_code_and_lock_pairing() {
        let d = Devices::in_memory();
        let (good, _) = d.mint().unwrap();
        for i in 0..MAX_FAILURES - 1 {
            assert_eq!(d.redeem("WRONG000", "x"), Err(RedeemError::Invalid), "{i}");
        }
        assert_eq!(d.redeem("WRONG000", "x"), Err(RedeemError::LockedOut));
        assert_eq!(d.redeem(&good, "x"), Err(RedeemError::LockedOut));
        assert!(d.mint().is_err(), "no new codes while locked");
        d.lock().locked_until = Some(Instant::now() - Duration::from_secs(1));
        let (code, _) = d.mint().unwrap();
        assert!(
            d.redeem(&code, "x").is_ok(),
            "pairing resumes after the lockout"
        );
    }

    #[test]
    fn the_file_holds_digests_only_and_is_owner_only() {
        let dir = std::env::temp_dir().join(format!("llmman-devices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("devices.json");
        let d = Devices::load(path.clone()).unwrap();
        let (code, _) = d.mint().unwrap();
        let (token, id) = d.redeem(&code, "Pixel").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains(&token), "{text}");
        assert!(text.contains(&hex::encode(Sha256::digest(token.as_bytes()))));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let again = Devices::load(path).unwrap();
        assert_eq!(again.device_for(&token), Some(id));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The whole flow over HTTP on a keyed daemon: the operator mints, a
    /// phone redeems with no credential, its token opens normal routes but
    /// not the operator ones, and a revoke shuts it out.
    #[tokio::test]
    async fn a_paired_device_gets_in_until_revoked() {
        use super::super::test_support::{serve_router, test_inner};
        use super::super::{auth, AppState};
        let mut inner = test_inner(std::env::temp_dir());
        inner.auth = auth::Policy::with_keys(["operator-key"]);
        let url = serve_router(AppState(std::sync::Arc::new(inner))).await;
        let c = reqwest::Client::new();

        let minted: serde_json::Value = c
            .post(format!("{url}/llmman/pair/codes"))
            .bearer_auth("operator-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let code = minted["code"].as_str().unwrap().to_string();
        assert_eq!(minted["expires_in"], CODE_TTL.as_secs());

        let r = c
            .post(format!("{url}/llmman/pair"))
            .json(&serde_json::json!({"code": code, "device_name": "Test\u{7}Phone"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::CREATED);
        let paired: serde_json::Value = r.json().await.unwrap();
        let token = paired["token"].as_str().unwrap().to_string();
        let id = paired["device_id"].as_str().unwrap().to_string();

        let get = |path: &str, key: &str| {
            c.get(format!("{url}{path}"))
                .bearer_auth(key.to_string())
                .send()
        };
        assert_eq!(
            get("/llmman/connect", &token).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(
            get("/llmman/devices", &token).await.unwrap().status(),
            StatusCode::FORBIDDEN,
            "devices cannot manage devices"
        );
        let listed: serde_json::Value = get("/llmman/devices", "operator-key")
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listed["devices"][0]["name"], "Test Phone", "{listed}");
        assert!(!listed.to_string().contains(&token));

        let r = c
            .delete(format!("{url}/llmman/devices/{id}"))
            .bearer_auth("operator-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::NO_CONTENT);
        let r = get("/llmman/connect", &token).await.unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(r.headers()["www-authenticate"], "Bearer realm=\"llmman\"");
    }

    #[tokio::test]
    async fn redeeming_needs_no_key_but_a_real_code() {
        use super::super::test_support::{serve_router, test_inner};
        use super::super::{auth, AppState};
        let mut inner = test_inner(std::env::temp_dir());
        inner.auth = auth::Policy::with_keys(["operator-key"]);
        let url = serve_router(AppState(std::sync::Arc::new(inner))).await;
        let r = reqwest::Client::new()
            .post(format!("{url}/llmman/pair"))
            .json(&serde_json::json!({"code": "ZZZZZZZZ", "device_name": "x"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "not a 401");
    }

    #[tokio::test]
    async fn only_the_operator_voids_a_code() {
        use super::super::test_support::{serve_router, test_inner};
        use super::super::{auth, AppState};
        let mut inner = test_inner(std::env::temp_dir());
        inner.auth = auth::Policy::with_keys(["operator-key"]);
        let (code, _) = inner.devices.mint().unwrap();
        let url = serve_router(AppState(std::sync::Arc::new(inner))).await;
        let c = reqwest::Client::new();
        let path = format!("{url}/llmman/pair/codes/{code}");

        let r = c.delete(&path).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        let r = c
            .delete(&path)
            .bearer_auth("operator-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::NO_CONTENT);
        let r = c
            .delete(&path)
            .bearer_auth("operator-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
    }
}
