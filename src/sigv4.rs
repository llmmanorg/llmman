//! AWS Signature Version 4: the headers that sign a request to an AWS service
//! such as Bedrock. The signature alone: credentials, renewal and sending are
//! the caller's. The daemon's AWS chain (`aws::SigV4`) signs through it too.
//!
//! ```
//! use std::time::{Duration, SystemTime};
//! use llmman::sigv4::{headers, Keys, Request, Scope};
//!
//! let keys = Keys {
//!     access_key_id: "AKIDEXAMPLE",
//!     secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
//!     session_token: None,
//! };
//! let scope = Scope {
//!     region: "us-east-1",
//!     service: "service",
//!     at: SystemTime::UNIX_EPOCH + Duration::from_secs(1_440_938_160),
//! };
//! let request = Request {
//!     method: "GET",
//!     url: "https://example.amazonaws.com/",
//!     signed: &[],
//!     body: b"",
//! };
//! let signed = headers(&keys, &scope, &request).unwrap();
//! assert!(signed.iter().any(|(name, _)| name == "authorization"));
//! ```

use std::time::SystemTime;

use aws_credential_types::Credentials;
use aws_sigv4::http_request::{sign, SignableBody, SignableRequest, SigningSettings};
use aws_sigv4::sign::v4;
use aws_smithy_runtime_api::client::identity::Identity;

/// The credentials that sign.
#[derive(Clone, Copy)]
pub struct Keys<'a> {
    pub access_key_id: &'a str,
    pub secret_access_key: &'a str,
    /// Present for temporary credentials; sent as `x-amz-security-token`.
    pub session_token: Option<&'a str>,
}

impl std::fmt::Debug for Keys<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Keys")
            .field("access_key_id", &self.access_key_id)
            .finish_non_exhaustive()
    }
}

/// Where and when a signature is valid.
#[derive(Clone, Copy, Debug)]
pub struct Scope<'a> {
    pub region: &'a str,
    /// The service's signing name, such as `bedrock`.
    pub service: &'a str,
    /// The signing time; the signature binds it.
    pub at: SystemTime,
}

/// The request a signature covers.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub method: &'a str,
    pub url: &'a str,
    /// The headers the signature covers. `host` is signed from the URL.
    pub signed: &'a [(&'a str, &'a str)],
    /// The exact body that will be sent.
    pub body: &'a [u8],
}

/// The step of signing that failed. The text never holds a credential or a
/// signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The region, service or time could not be used.
    Parameters(String),
    /// The method, URL or a header could not be signed.
    Request(String),
    /// The signature could not be computed.
    Signature(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parameters(detail) => write!(f, "SigV4 parameters: {detail}"),
            Self::Request(detail) => write!(f, "SigV4 cannot sign this request: {detail}"),
            Self::Signature(detail) => write!(f, "SigV4 signing failed: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

/// The headers that sign a request: `authorization`, `x-amz-date` and, for
/// temporary credentials, `x-amz-security-token`. The payload hash is of
/// exactly `request.body`, so the body must be final.
pub fn headers(
    keys: &Keys<'_>,
    scope: &Scope<'_>,
    request: &Request<'_>,
) -> Result<Vec<(String, String)>, Error> {
    let identity: Identity = Credentials::new(
        keys.access_key_id,
        keys.secret_access_key,
        keys.session_token.map(str::to_owned),
        None,
        "llmman",
    )
    .into();
    let params = v4::SigningParams::builder()
        .identity(&identity)
        .region(scope.region)
        .name(scope.service)
        .time(scope.at)
        .settings(SigningSettings::default())
        .build()
        .map_err(|e| Error::Parameters(e.to_string()))?
        .into();
    let signable = SignableRequest::new(
        request.method,
        request.url,
        request.signed.iter().copied(),
        SignableBody::Bytes(request.body),
    )
    .map_err(|e| Error::Request(e.to_string()))?;
    let (instructions, _) = sign(signable, &params)
        .map_err(|e| Error::Signature(e.to_string()))?
        .into_parts();
    Ok(instructions
        .headers()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The AWS SigV4 test suite's credentials and date (20150830T123600Z).
    fn keys(session_token: Option<&str>) -> Keys<'_> {
        Keys {
            access_key_id: "AKIDEXAMPLE",
            secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            session_token,
        }
    }

    fn scope(service: &str) -> Scope<'_> {
        Scope {
            region: "us-east-1",
            service,
            at: SystemTime::UNIX_EPOCH + Duration::from_secs(1_440_938_160),
        }
    }

    fn value<'a>(signed: &'a [(String, String)], name: &str) -> Option<&'a str> {
        signed
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, value)| value.as_str())
    }

    #[test]
    fn matches_the_aws_get_vanilla_vector() {
        let signed = headers(
            &keys(None),
            &scope("service"),
            &Request {
                method: "GET",
                url: "https://example.amazonaws.com/",
                signed: &[],
                body: b"",
            },
        )
        .unwrap();
        assert_eq!(value(&signed, "x-amz-date"), Some("20150830T123600Z"));
        assert_eq!(
            value(&signed, "authorization"),
            Some(
                "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
                 SignedHeaders=host;x-amz-date, \
                 Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
            )
        );
        assert_eq!(value(&signed, "x-amz-security-token"), None);
    }

    #[test]
    fn the_signature_covers_the_body_the_headers_and_the_session_token() {
        let sign = |body: &[u8]| {
            headers(
                &keys(Some("session-token")),
                &scope("bedrock"),
                &Request {
                    method: "POST",
                    url: "https://bedrock-runtime.us-east-1.amazonaws.com/v1/messages",
                    signed: &[("content-type", "application/json")],
                    body,
                },
            )
            .unwrap()
        };
        let first = sign(br#"{"a":1}"#);
        let other = sign(br#"{"a":2}"#);
        assert_eq!(value(&first, "x-amz-security-token"), Some("session-token"));
        let authorization = value(&first, "authorization").unwrap();
        assert!(authorization.contains("/us-east-1/bedrock/aws4_request"));
        assert!(authorization
            .contains("SignedHeaders=content-type;host;x-amz-date;x-amz-security-token"));
        assert_ne!(authorization, value(&other, "authorization").unwrap());
    }

    #[test]
    fn a_request_that_cannot_be_signed_is_an_error_that_names_the_step() {
        let error = headers(
            &keys(None),
            &scope("bedrock"),
            &Request {
                method: "GET",
                url: "not a url",
                signed: &[],
                body: b"",
            },
        )
        .unwrap_err();
        assert!(matches!(error, Error::Request(_)), "{error}");
        assert!(!error.to_string().contains("EXAMPLEKEY"));
        assert!(!format!("{:?}", keys(None)).contains("EXAMPLEKEY"));
    }
}
