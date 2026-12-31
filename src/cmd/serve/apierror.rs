//! The errors the daemon makes itself, each in the shape its route's clients
//! read: `{"error": "text"}` unless [`shape`] knows the path as another API's.
//! What a provider or an engine answered carries no [`Own`] and is left alone.

use axum::async_trait;
use axum::body::Body;
use axum::extract::{FromRequest, FromRequestParts, Request};
use axum::http::header::CONTENT_LENGTH;
use axum::http::request::Parts;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use super::AppError;

/// Marks a response as an [`AppError`]'s, with its text.
#[derive(Clone)]
pub(super) struct Own(pub(super) String);

/// The API whose error object a path's clients expect.
#[derive(Clone, Copy)]
enum Api {
    OpenAi,
    Anthropic,
    Gemini,
}

/// By path, not by route: a 401 or a 404 has no route.
fn api_of(path: &str) -> Option<Api> {
    // A wrong base URL has `/v1` twice, or not at all.
    let once = path.strip_prefix("/v1").filter(|p| p.starts_with("/v1/"));
    let mut segments = once.unwrap_or(path).trim_start_matches('/').split('/');
    match (segments.next()?, segments.next()) {
        ("v1", Some("messages")) | ("messages", _) => Some(Api::Anthropic),
        // `/audio/*` is `/v1/audio/*` under another name.
        ("v1" | "audio" | "chat" | "completions" | "embeddings" | "responses", _) => {
            Some(Api::OpenAi)
        }
        ("gemini" | "v1beta", _) => Some(Api::Gemini),
        _ => None,
    }
}

impl Api {
    fn error(self, status: StatusCode, message: &str) -> Value {
        match self {
            Self::OpenAi => json!({ "error": {
                "message": message, "type": self.kind(status), "param": null, "code": null
            } }),
            Self::Anthropic => json!({
                "type": "error", "error": { "type": self.kind(status), "message": message }
            }),
            Self::Gemini => json!({ "error": {
                "code": status.as_u16(), "message": message, "status": self.kind(status)
            } }),
        }
    }

    fn kind(self, status: StatusCode) -> &'static str {
        match (self, status.as_u16()) {
            (Self::Gemini, 401) => "UNAUTHENTICATED",
            (Self::Gemini, 403) => "PERMISSION_DENIED",
            (Self::Gemini, 404) => "NOT_FOUND",
            (Self::Gemini, 429) => "RESOURCE_EXHAUSTED",
            (Self::Gemini, 501) => "UNIMPLEMENTED",
            (Self::Gemini, 502 | 503) => "UNAVAILABLE",
            (Self::Gemini, 504) => "DEADLINE_EXCEEDED",
            (Self::Gemini, 400..=499) => "INVALID_ARGUMENT",
            (Self::Gemini, _) => "INTERNAL",
            (Self::Anthropic, 413) => "request_too_large",
            (Self::Anthropic, 503) => "overloaded_error",
            (_, 401) => "authentication_error",
            (_, 403) => "permission_error",
            (_, 404) => "not_found_error",
            (_, 429) => "rate_limit_error",
            (_, 400..=499) => "invalid_request_error",
            (Self::Anthropic, _) => "api_error",
            (Self::OpenAi, _) => "server_error",
        }
    }
}

/// Rewrites the body of a response marked [`Own`] for the API of its path.
pub(super) async fn shape(req: Request, next: Next) -> Response {
    let api = api_of(req.uri().path());
    let mut response = next.run(req).await;
    if let (Some(api), Some(Own(message))) = (api, response.extensions_mut().remove::<Own>()) {
        let body = api.error(response.status(), &message).to_string();
        response.headers_mut().remove(CONTENT_LENGTH);
        *response.body_mut() = Body::from(body);
    }
    response
}

/// An extractor's plain-text rejection as an [`AppError`]. A body of the
/// wrong shape is a 400, not axum's 422: no API served here answers 422.
pub(super) async fn rejected(rejection: impl IntoResponse) -> AppError {
    let response = rejection.into_response();
    let status = match response.status() {
        StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
        status => status,
    };
    let text = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    AppError::status(status, String::from_utf8_lossy(&text))
}

/// The extractor `E`, its rejection an [`AppError`].
pub(super) struct Checked<E>(pub(super) E);

#[async_trait]
impl<S: Send + Sync, E: FromRequest<S>> FromRequest<S> for Checked<E> {
    type Rejection = AppError;

    async fn from_request(req: Request, state: &S) -> Result<Self, AppError> {
        let rejection = match E::from_request(req, state).await {
            Ok(value) => return Ok(Self(value)),
            Err(rejection) => rejection.into_response(),
        };
        Err(rejected(rejection).await)
    }
}

#[async_trait]
impl<S: Send + Sync, E: FromRequestParts<S>> FromRequestParts<S> for Checked<E> {
    type Rejection = AppError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, AppError> {
        let rejection = match E::from_request_parts(parts, state).await {
            Ok(value) => return Ok(Self(value)),
            Err(rejection) => rejection.into_response(),
        };
        Err(rejected(rejection).await)
    }
}

/// `axum::Json`, its rejection an [`AppError`].
#[derive(Debug)]
pub(super) struct Json<T>(pub(super) T);

#[async_trait]
impl<S: Send + Sync, T: serde::de::DeserializeOwned> FromRequest<S> for Json<T> {
    type Rejection = AppError;

    async fn from_request(req: Request, state: &S) -> Result<Self, AppError> {
        let Checked(axum::Json(value)) = Checked::from_request(req, state).await?;
        Ok(Self(value))
    }
}

impl<T: serde::Serialize> IntoResponse for Json<T> {
    fn into_response(self) -> Response {
        axum::Json(self.0).into_response()
    }
}
