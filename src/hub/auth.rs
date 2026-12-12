//! Access control for both protocols: static tokens with per-repository grants from a TOML file
//! (docs/hub.md), the Docker token flow, and the Bearer or Basic credentials clients send.

use std::path::Path;

use anyhow::Context;
use base64::Engine as _;
use ring::hmac;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Access {
    Read,
    Write,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Grant {
    pub repo: String,
    pub access: Access,
}

#[derive(Debug, Clone, Deserialize)]
struct TokenEntry {
    name: String,
    token: String,
    #[serde(default)]
    admin: bool,
    #[serde(default)]
    grants: Vec<Grant>,
}

#[derive(Debug, Default, Deserialize)]
struct AuthFile {
    #[serde(default)]
    anonymous_pull: bool,
    #[serde(default)]
    tokens: Vec<TokenEntry>,
}

#[derive(Debug, Clone)]
pub struct Principal {
    pub name: String,
    pub admin: bool,
    grants: Vec<Grant>,
    anonymous: bool,
}

impl Principal {
    pub fn is_anonymous(&self) -> bool {
        self.anonymous
    }

    pub fn allows(&self, repo: &str, need: Access) -> bool {
        self.admin
            || self
                .grants
                .iter()
                .any(|g| g.access >= need && crate::verify::glob_match(&g.repo, repo))
    }

    /// The most this principal may do on `repo`.
    pub fn best(&self, repo: &str) -> Option<Access> {
        if self.allows(repo, Access::Write) {
            Some(Access::Write)
        } else if self.allows(repo, Access::Read) {
            Some(Access::Read)
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub enum AuthFailure {
    /// No or bad credentials: 401.
    Unauthenticated,
    /// Valid credentials without the grant: 403.
    Forbidden,
}

pub struct Auth {
    entries: Vec<(TokenEntry, [u8; 32])>,
    anonymous_pull: bool,
    open: bool,
    hmac_key: hmac::Key,
}

pub const TOKEN_TTL_SECS: u64 = 300;

fn token_hash(secret: &str) -> [u8; 32] {
    Sha256::digest(secret.as_bytes()).into()
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl Auth {
    /// No token file: every client reads and writes.
    pub fn open(hmac_secret: &[u8]) -> Auth {
        Auth {
            entries: Vec::new(),
            anonymous_pull: true,
            open: true,
            hmac_key: hmac::Key::new(hmac::HMAC_SHA256, hmac_secret),
        }
    }

    pub fn from_toml(
        text: &str,
        anonymous_pull_flag: bool,
        hmac_secret: &[u8],
    ) -> anyhow::Result<Auth> {
        // The parser's own message can quote the offending line, secret included.
        let file: AuthFile = toml::from_str(text).map_err(|e| {
            let at = e.span().map_or(0, |s| s.start).min(text.len());
            let line = text.as_bytes()[..at]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
                + 1;
            anyhow::anyhow!("parse the token file: invalid TOML at line {line}")
        })?;
        let mut entries = Vec::new();
        for e in file.tokens {
            anyhow::ensure!(
                !e.token.is_empty(),
                "token {:?} has an empty secret",
                e.name
            );
            let hash = match e.token.strip_prefix("sha256:") {
                Some(h) => hex::decode(h)
                    .ok()
                    .and_then(|v| <[u8; 32]>::try_from(v).ok())
                    .with_context(|| format!("token {:?}: sha256: is not 64 hex digits", e.name))?,
                None => token_hash(&e.token),
            };
            entries.push((e, hash));
        }
        Ok(Auth {
            entries,
            anonymous_pull: file.anonymous_pull || anonymous_pull_flag,
            open: false,
            hmac_key: hmac::Key::new(hmac::HMAC_SHA256, hmac_secret),
        })
    }

    pub fn load(path: &Path, anonymous_pull: bool, hmac_secret: &[u8]) -> anyhow::Result<Auth> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Auth::from_toml(&text, anonymous_pull, hmac_secret)
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn anonymous_pull(&self) -> bool {
        self.anonymous_pull
    }

    fn anonymous(&self) -> Option<Principal> {
        if self.open {
            Some(Principal {
                name: "anonymous".into(),
                admin: true,
                grants: Vec::new(),
                anonymous: true,
            })
        } else if self.anonymous_pull {
            Some(Principal {
                name: "anonymous".into(),
                admin: false,
                grants: vec![Grant {
                    repo: "**".into(),
                    access: Access::Read,
                }],
                anonymous: true,
            })
        } else {
            None
        }
    }

    fn by_secret(&self, secret: &str) -> Option<Principal> {
        let h = token_hash(secret);
        self.entries
            .iter()
            .find(|(_, eh)| ct_eq(eh, &h))
            .map(|(e, _)| Principal {
                name: e.name.clone(),
                admin: e.admin,
                grants: e.grants.clone(),
                anonymous: false,
            })
    }

    /// Resolves an `Authorization` header value (or none) to a principal.
    pub fn authenticate(&self, header: Option<&str>) -> Result<Principal, AuthFailure> {
        let Some(value) = header.map(str::trim).filter(|v| !v.is_empty()) else {
            return self.anonymous().ok_or(AuthFailure::Unauthenticated);
        };
        let (scheme, rest) = value.split_once(' ').unwrap_or((value, ""));
        let rest = rest.trim();
        match scheme.to_ascii_lowercase().as_str() {
            "bearer" => {
                if let Some(p) = self.by_secret(rest) {
                    return Ok(p);
                }
                if let Some(p) = self.verify_issued(rest) {
                    return Ok(p);
                }
                if self.open {
                    return Ok(self.anonymous().unwrap());
                }
                Err(AuthFailure::Unauthenticated)
            }
            "basic" => {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(rest)
                    .map_err(|_| AuthFailure::Unauthenticated)?;
                let text = String::from_utf8(raw).map_err(|_| AuthFailure::Unauthenticated)?;
                let (_, pass) = text.split_once(':').unwrap_or(("", &text));
                if let Some(p) = self.by_secret(pass) {
                    return Ok(p);
                }
                if self.open {
                    return Ok(self.anonymous().unwrap());
                }
                Err(AuthFailure::Unauthenticated)
            }
            _ => Err(AuthFailure::Unauthenticated),
        }
    }

    /// Checks `repo` access for a request's credentials.
    pub fn authorize(
        &self,
        header: Option<&str>,
        repo: &str,
        need: Access,
    ) -> Result<Principal, AuthFailure> {
        let p = self.authenticate(header)?;
        if p.allows(repo, need) {
            return Ok(p);
        }
        if p.is_anonymous() {
            Err(AuthFailure::Unauthenticated)
        } else {
            Err(AuthFailure::Forbidden)
        }
    }

    /// The Docker token flow: grants `scopes` (`repository:<name>:pull,push`) as far as the
    /// credentials allow and signs them.
    pub fn issue(
        &self,
        header: Option<&str>,
        scopes: &[String],
    ) -> Result<(String, u64), AuthFailure> {
        // A token this server issued must not mint the next one, or it would never expire.
        let bearer = header
            .and_then(|h| h.trim().split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, t)| t.trim());
        if bearer.is_some_and(|t| self.by_secret(t).is_none() && self.verify_issued(t).is_some()) {
            return Err(AuthFailure::Unauthenticated);
        }
        let p = self.authenticate(header)?;
        let mut access = Vec::new();
        for scope in scopes {
            let mut parts = scope.splitn(3, ':');
            let (Some("repository"), Some(repo), Some(actions)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            // Grants are globs once issued, so a scope must be a literal name.
            if !super::names::valid_repo(repo) {
                continue;
            }
            let granted: Vec<&str> = actions
                .split(',')
                .filter(|a| match *a {
                    "pull" => p.allows(repo, Access::Read),
                    "push" | "delete" => p.allows(repo, Access::Write),
                    _ => false,
                })
                .collect();
            if !granted.is_empty() {
                access.push(serde_json::json!({ "repo": repo, "actions": granted }));
            }
        }
        let exp = now() + TOKEN_TTL_SECS;
        let claims =
            serde_json::json!({ "sub": p.name, "admin": p.admin, "access": access, "exp": exp });
        let body = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&claims).unwrap());
        let sig = hmac::sign(&self.hmac_key, body.as_bytes());
        let sig = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sig.as_ref());
        Ok((format!("hub1.{body}.{sig}"), TOKEN_TTL_SECS))
    }

    /// A MAC over `message` for URLs that stand in for a credential (LFS part uploads carry no header).
    pub fn url_sig(&self, message: &str) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(hmac::sign(&self.hmac_key, message.as_bytes()).as_ref())
    }

    pub fn url_sig_ok(&self, message: &str, sig: &str) -> bool {
        base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(sig)
            .ok()
            .is_some_and(|raw| hmac::verify(&self.hmac_key, message.as_bytes(), &raw).is_ok())
    }

    pub fn now_secs() -> u64 {
        now()
    }

    fn verify_issued(&self, token: &str) -> Option<Principal> {
        let rest = token.strip_prefix("hub1.")?;
        let (body, sig) = rest.split_once('.')?;
        let sig = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(sig)
            .ok()?;
        hmac::verify(&self.hmac_key, body.as_bytes(), &sig).ok()?;
        let claims: serde_json::Value = serde_json::from_slice(
            &base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(body)
                .ok()?,
        )
        .ok()?;
        if claims["exp"].as_u64()? < now() {
            return None;
        }
        let mut grants = Vec::new();
        for a in claims["access"].as_array()? {
            let repo = a["repo"].as_str()?.to_string();
            let actions: Vec<&str> = a["actions"]
                .as_array()?
                .iter()
                .filter_map(|x| x.as_str())
                .collect();
            if actions.iter().any(|x| matches!(*x, "push" | "delete")) {
                grants.push(Grant {
                    repo: repo.clone(),
                    access: Access::Write,
                });
            } else if actions.contains(&"pull") {
                grants.push(Grant {
                    repo,
                    access: Access::Read,
                });
            }
        }
        Some(Principal {
            name: claims["sub"].as_str()?.to_string(),
            admin: false,
            grants,
            anonymous: claims["sub"] == "anonymous",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"
        [[tokens]]
        name = "alice"
        token = "hf_alice_secret"
        grants = [ { repo = "alice/*", access = "write" }, { repo = "**", access = "read" } ]
        [[tokens]]
        name = "root"
        token = "rootsecret"
        admin = true
    "#;

    fn auth(anon: bool) -> Auth {
        Auth::from_toml(FILE, anon, b"k").unwrap()
    }

    fn basic(user: &str, pass: &str) -> String {
        format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
        )
    }

    #[test]
    fn grants_are_per_repository_and_bearer_or_basic() {
        let a = auth(false);
        let bearer = Some("Bearer hf_alice_secret");
        assert!(a.authorize(bearer, "alice/m", Access::Write).is_ok());
        assert!(a.authorize(bearer, "bob/m", Access::Read).is_ok());
        assert!(matches!(
            a.authorize(bearer, "bob/m", Access::Write),
            Err(AuthFailure::Forbidden)
        ));
        assert!(a
            .authorize(
                Some(&basic("x", "hf_alice_secret")),
                "alice/m",
                Access::Write
            )
            .is_ok());
        assert!(a
            .authorize(Some("Bearer rootsecret"), "any/thing", Access::Write)
            .is_ok());
        assert!(matches!(
            a.authorize(Some("Bearer nope"), "a/b", Access::Read),
            Err(AuthFailure::Unauthenticated)
        ));
        assert!(matches!(
            a.authorize(None, "a/b", Access::Read),
            Err(AuthFailure::Unauthenticated)
        ));
    }

    #[test]
    fn anonymous_pull_toggle_never_allows_anonymous_push() {
        let a = auth(true);
        assert!(a.authorize(None, "a/b", Access::Read).is_ok());
        assert!(matches!(
            a.authorize(None, "a/b", Access::Write),
            Err(AuthFailure::Unauthenticated)
        ));
    }

    #[test]
    fn open_mode_without_a_token_file() {
        let a = Auth::open(b"k");
        assert!(a.authorize(None, "a/b", Access::Write).is_ok());
    }

    #[test]
    fn issued_tokens_carry_only_what_was_granted_and_cannot_be_forged() {
        let a = auth(false);
        let (tok, _) = a
            .issue(
                Some("Bearer hf_alice_secret"),
                &[
                    "repository:alice/m:pull,push".into(),
                    "repository:bob/m:pull,push".into(),
                ],
            )
            .unwrap();
        let h = format!("Bearer {tok}");
        assert!(a.authorize(Some(&h), "alice/m", Access::Write).is_ok());
        assert!(a.authorize(Some(&h), "bob/m", Access::Read).is_ok());
        assert!(a.authorize(Some(&h), "bob/m", Access::Write).is_err());
        assert!(a.authorize(Some(&h), "carol/m", Access::Read).is_err());
        let forged = format!("Bearer {}", tok.replace("hub1.", "hub1.x"));
        assert!(a.authorize(Some(&forged), "alice/m", Access::Read).is_err());
        let other = Auth::from_toml(FILE, false, b"other key").unwrap();
        assert!(other.authorize(Some(&h), "alice/m", Access::Read).is_err());
    }

    #[test]
    fn issued_scopes_are_literal_names_not_globs() {
        let a = auth(false);
        let (tok, _) = a
            .issue(
                Some("Bearer hf_alice_secret"),
                &["repository:alice/**:pull,push".into()],
            )
            .unwrap();
        let h = format!("Bearer {tok}");
        assert!(a
            .authorize(Some(&h), "alice/team/m", Access::Write)
            .is_err());
    }

    #[test]
    fn hashed_tokens_and_bad_files() {
        let hash = hex::encode(Sha256::digest(b"s3"));
        let a = Auth::from_toml(
            &format!("[[tokens]]\nname='h'\ntoken='sha256:{hash}'\nadmin=true"),
            false,
            b"k",
        )
        .unwrap();
        assert!(a.authorize(Some("Bearer s3"), "a/b", Access::Write).is_ok());
        assert!(Auth::from_toml("[[tokens]]\nname='x'\ntoken=''", false, b"k").is_err());
        assert!(Auth::from_toml("[[tokens]]\nname='x'\ntoken='sha256:zz'", false, b"k").is_err());
    }

    #[test]
    fn a_syntax_error_does_not_echo_the_secret() {
        let e = Auth::from_toml("[[tokens]]\nname='x'\ntoken='hunter2' oops", false, b"k")
            .err()
            .unwrap();
        let shown = format!("{e:#}");
        assert!(shown.contains("line 3"), "{shown}");
        assert!(!shown.contains("hunter2"), "{shown}");
    }
}
