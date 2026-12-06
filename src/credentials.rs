//! What a request to a hosted provider is authenticated with. This file is the
//! part that needs nothing else: [`Secret`], the [`Resolved`] credential ready
//! to spend and the [`RequestSigner`] a signing scheme implements. The daemon
//! adds what is kept on disk (an API key, an OAuth login, a pasted token, an
//! external source or a cloud chain selection, in one owner-only
//! `credentials.json` beside `llmman.conf`) in the `daemon` feature.
//!
//! Nothing here prints a secret: [`Secret`] and every type holding one
//! implement `Debug` by hand.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// An access token is refreshed this long before it expires, as litellm
/// (`TOKEN_EXPIRY_SKEW_SECONDS`) and opencode (`credential.expires <=
/// Date.now() + 60_000`) do, so one does not expire in flight.
pub const EXPIRY_SKEW_MS: u64 = 60_000;

/// Milliseconds since the epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

// ---------------------------------------------------------------------------
// Secret
// ---------------------------------------------------------------------------

/// A string that must not reach a log: no `Display`, and `Debug` prints
/// nothing of it. [`Secret::expose`] is the one way out, and every call to
/// it is a place to check.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(<redacted>)")
    }
}

/// How a resolved credential is attached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Wherever the provider's own scheme says (see `crate::authscheme`).
    Key,
    /// `Authorization: Bearer`, whatever the provider's scheme: a login's
    /// token is not the provider's API key.
    Bearer,
}

/// A credential ready to spend: the secret, how to attach it, and the
/// extra headers that go with it.
#[derive(Clone)]
pub struct Resolved {
    pub secret: Secret,
    pub style: Style,
    /// Where it came from, as [`Status::kind`] spells it.
    pub kind: &'static str,
    /// The login behind it, if one is.
    pub flow: Option<String>,
    /// An OAuth login's metadata, for a stored login.
    pub metadata: BTreeMap<String, String>,
    /// Sent with it: ChatGPT's account id, Anthropic's OAuth beta.
    pub headers: Vec<(String, String)>,
    /// Set for a credential that signs each request instead of travelling
    /// in a header (AWS SigV4): the request is signed once its body is
    /// final, by the daemon's send. [`Resolved::secret`] is
    /// empty then. Present with the `client` feature, which has the request
    /// type it signs.
    #[cfg(feature = "client")]
    pub signer: Option<std::sync::Arc<dyn RequestSigner>>,
}

/// Signs a finished request: its URL, headers and exact body bytes.
#[cfg(feature = "client")]
pub trait RequestSigner: Send + Sync {
    fn sign(&self, request: &mut reqwest::Request) -> anyhow::Result<()>;
}

impl std::fmt::Debug for Resolved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut shown = f.debug_struct("Resolved");
        shown
            .field("kind", &self.kind)
            .field("flow", &self.flow)
            .field("style", &self.style)
            .field(
                "headers",
                &self.headers.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            );
        #[cfg(feature = "client")]
        shown.field("signed", &self.signer.is_some());
        shown.finish_non_exhaustive()
    }
}

impl Resolved {
    /// A plain key from `kind` (`request` for one a caller sent).
    pub fn from_key(secret: String, kind: &'static str) -> Self {
        Self::new(secret, kind, None)
    }

    fn new(secret: String, kind: &'static str, flow: Option<String>) -> Self {
        Self {
            secret: Secret::new(secret),
            style: Style::Key,
            kind,
            flow,
            metadata: BTreeMap::new(),
            headers: Vec::new(),
            #[cfg(feature = "client")]
            signer: None,
        }
    }
}
/// What a credential is and whether it works, for `llmman providers` and
/// `GET /llmman/providers`: no secret, and nothing that took the network
/// to learn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Status {
    /// `env`, `config`, `api_key`, `oauth`, `token`, `command`, `file` or
    /// `cli_login`.
    pub kind: &'static str,
    /// `ready`; `refresh` (an OAuth access token that has lapsed and will
    /// be renewed by the next request); `expired` (cannot be renewed:
    /// log in again).
    pub state: &'static str,
    /// When the access token stops working, if it does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
}

/// A [`Status`] plus whether the login store holds the credential. `kind` alone cannot
/// say: cloud kinds (`aws_sigv4`, `adc`) are also found on the machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Report {
    #[serde(flatten)]
    pub status: Status,
    pub stored: bool,
}

#[cfg(feature = "daemon")]
mod stored;
#[cfg(feature = "daemon")]
pub use stored::*;
